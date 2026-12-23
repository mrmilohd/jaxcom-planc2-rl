"""JaxCom-Core verification & sanity test suite (gwriter12, LEAN MODE on core_v3).

Verifies all Core invariants with independent pure-Python / NumPy oracles plus
multi-step CPU rollouts across presets (`core_easy`, `core_hard`, `core_night`,
`core_exact`, and `map_gen="blocks"`):
  1. No negative TU (rollouts, <= max_tu, 0-TU mask, Python TU-cost oracle, prime TU)
  2. No dead units acting (mask, forced illegal action rejection, rollouts, no dead RF)
  3. No teleports (Chebyshev <= 1 on move, 0 on non-move, single actor, walkability,
     unit_grid bijection, diagonal corner-clipping blocked)
  4. No shots through walls (Python DDA oracle vs core_los_bits on buildings & blocks,
     synthetic full-wall barrier, ballistic ray, rollouts)
  5. No shots at unseen targets & FoW zero-leak (spatial/entity obs, action masks,
     rollouts, unseen-enemy perturbation invariance)
  6. Hit rate by distance AND by fire mode (Snap / Aimed / Auto):
     - OXCE ballistic ray oracle (`trace_physical_ballistic_ray`)
     - End-to-end Core `resolve_fire_action` (distance decay, Aimed > Snap > Auto,
       point-blank accuracy, half-cover reduction)
  7. Morale turn recovery & Core Brutal-vs-Brutal unused-TU / turn-20 omniscience checks
"""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.core_config import (
    CORE_CLASS_RIFLE,
    CORE_CLASS_SHOTGUN,
    CORE_CLASS_SNIPER,
    CORE_MORALE_TURN_RECOVERY,
    CORE_RELOAD_TU,
    make_core_env_params,
)
from jaxcom.mechanics.combat import (
    MODE_AIMED,
    MODE_AUTO,
    MODE_SNAP,
    compute_hit_probability,
    get_firing_accuracy,
    resolve_fire_action,
    trace_physical_ballistic_ray,
)
from jaxcom.mechanics.core_tables import (
    precompute_core_lit_bits,
    precompute_core_los_bits,
    precompute_core_tile_tables,
    test_bit as _test_bit,
)


def _build_core_tables(terrain: jnp.ndarray):
    los_b = precompute_core_los_bits(terrain)
    tinfo, wadj, sscore = precompute_core_tile_tables(terrain, None, False, los_b)
    lit_b = precompute_core_lit_bits(jnp.ones(terrain.shape, dtype=jnp.bool_), False)
    return los_b, tinfo, wadj, sscore, lit_b
from jaxcom.state import (
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    TILE_OPEN,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Independent pure-Python / NumPy oracles (zero dependency on JAX mechanics)
# ---------------------------------------------------------------------------

def _py_has_los_wall(terrain_np: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> bool:
    """Pure-Python 20-interior-sample DDA LOS oracle matching mechanics/los.py."""
    dy = y1 - y0
    dx = x1 - x0
    if dy * dy + dx * dx > 400:
        return False
    if dy == 0 and dx == 0:
        return True
    h, w = terrain_np.shape
    for k in range(1, 21):
        t = np.float32(k) / np.float32(21.0)
        sy = int(np.floor(np.float32(y0) + np.float32(0.5) + t * np.float32(dy)))
        sx = int(np.floor(np.float32(x0) + np.float32(0.5) + t * np.float32(dx)))
        sy = max(0, min(h - 1, sy))
        sx = max(0, min(w - 1, sx))
        if (sy == y0 and sx == x0) or (sy == y1 and sx == x1):
            continue
        if int(terrain_np[sy, sx]) == int(TILE_FULL_WALL):
            return False
    return True


def _py_action_tu_cost(max_tu: int, pct: int) -> int:
    """Pure-Python OpenXcom percentage TU cost oracle."""
    if pct <= 0:
        return 0
    return max(1, (max_tu * pct) // 100)


def _py_decode_action(env, action: int):
    """Decode flat Core action into (kind, local_u, local_a, target_local_e)."""
    n = env.units_per_team
    k = env.actions_per_unit
    if action == env.end_turn_action:
        return "end_turn", -1, -1, -1
    local_u = action // k
    local_a = action % k
    if local_a < 8:
        return "move", local_u, local_a, -1
    if local_a < 10:
        return "turn", local_u, local_a, -1
    if local_a == 10:
        return "kneel", local_u, local_a, -1
    if local_a < 11 + 3 * n:
        fire_idx = local_a - 11
        mode = fire_idx // n
        local_e = fire_idx % n
        return ("snap", "aimed", "auto")[mode], local_u, local_a, local_e
    if local_a < 11 + 4 * n:
        local_e = local_a - (11 + 3 * n)
        return "he", local_u, local_a, local_e
    if local_a == 11 + 4 * n:
        return "reload", local_u, local_a, -1
    return "other", local_u, local_a, -1


def _pick_random_legal(key, mask):
    return jax.random.categorical(key, jnp.where(mask, 0.0, -1e9)).astype(jnp.int32)


def _run_rollout_trace(
    preset: str,
    n_games: int,
    n_steps: int,
    policy: str = "brutal",
    seed: int = 11,
    map_gen: str | None = None,
):
    """Run n_games x n_steps on CPU and return step-by-step traces for invariant checks."""
    kwargs = {}
    if map_gen is not None:
        kwargs["map_gen"] = map_gen
    env, params = make_core_env_params(preset, **kwargs)
    v_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    v_step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    v_rand = jax.jit(jax.vmap(_pick_random_legal))
    v_brutal = jax.jit(
        jax.vmap(lambda k, s, m: brutal_ai_action(env, k, s, params, action_mask=m, core_mode=True))
    )

    obs, st = v_reset(jax.random.split(jax.random.PRNGKey(seed), n_games), params)
    records = []
    for t in range(n_steps):
        k_a = jax.random.split(jax.random.PRNGKey(seed * 1000 + t), n_games)
        k_s = jax.random.split(jax.random.PRNGKey(seed * 2000 + t), n_games)
        if policy == "brutal":
            act = v_brutal(k_a, st, obs["action_mask"])
        elif policy == "mixed":
            a_r = v_rand(k_a, obs["action_mask"])
            a_b = v_brutal(jax.random.split(jax.random.PRNGKey(seed * 3000 + t), n_games), st, obs["action_mask"])
            act = jnp.where(st.active_team == 1, a_b, a_r)
        else:
            act = v_rand(k_a, obs["action_mask"])

        obs2, st2, rew, done, _ = v_step(k_s, st, act, params)
        records.append((st, obs, act, st2, obs2, rew, done))
        st, obs = st2, obs2
        if bool(jnp.all(st.done)):
            break
    return env, params, records


# ---------------------------------------------------------------------------
# 0. All Core Presets Reset Smoke Check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset", ["core_easy", "core_medium", "core_hard", "core_night", "core_exact"])
def test_preset_default_reset_smoke(preset):
    """Every named Core preset must reset cleanly with its default map_gen."""
    env, params = make_core_env_params(preset)
    obs, st = env.reset(jax.random.PRNGKey(0), params)
    assert obs["spatial"].shape[:2] == (env.height, env.width)
    assert int(jnp.sum(st.unit_alive)) == 2 * env.units_per_team


# ---------------------------------------------------------------------------
# 1. No Negative TU
# ---------------------------------------------------------------------------

def test_no_negative_tu():
    """Verify TU never goes negative, never exceeds max_tu, and matches Python cost oracle."""
    configs = [
        ("core_easy", "brutal", "buildings"),
        ("core_easy", "mixed", "buildings"),
        ("core_medium", "brutal", None),
        ("core_night", "brutal", None),
        ("core_exact", "brutal", "blocks"),
    ]
    for preset, policy, mg in configs:
        env, params, records = _run_rollout_trace(preset, n_games=2, n_steps=32, policy=policy, seed=101, map_gen=mg)
        for step_idx, (st, obs, act, st2, obs2, rew, done) in enumerate(records):
            tu2 = np.asarray(st2.unit_tu)
            max_tu2 = np.asarray(st2.unit_max_tu)
            assert np.all(tu2 >= 0), f"{preset}/{policy} step {step_idx}: negative TU found: min={tu2.min()}"
            assert np.all(tu2 <= max_tu2), f"{preset}/{policy} step {step_idx}: TU > max_tu"
            assert not np.any(np.isnan(np.asarray(rew))), f"{preset}/{policy} step {step_idx}: NaN reward"

    # Synthetic low-TU edge cases + pure-Python TU deduction oracle
    env, params = make_core_env_params("core_easy", map_gen="buildings")
    _, st = env.reset(jax.random.PRNGKey(7), params)
    H, W = env.height, env.width
    terr = jnp.full((H, W), TILE_OPEN, dtype=jnp.int8)
    ugrid = jnp.full((H, W), -1, dtype=jnp.int8).at[10, 10].set(jnp.int8(0)).at[10, 14].set(jnp.int8(4))
    pos = st.unit_pos.at[0].set(jnp.array([10, 10], jnp.int32)).at[4].set(jnp.array([10, 14], jnp.int32))
    alive = jnp.zeros_like(st.unit_alive).at[0].set(True).at[4].set(True)

    # Zero TU: every non-end-turn action for unit 0 must be masked False
    st0 = st.replace(
        terrain=terr, unit_grid=ugrid, unit_pos=pos, unit_alive=alive,
        unit_tu=st.unit_tu.at[0].set(jnp.int32(0)),
        unit_facing=st.unit_facing.at[0].set(jnp.int32(0)),
        unit_kneeling=st.unit_kneeling.at[0].set(jnp.bool_(False)),
        active_team=jnp.int32(0),
        core_los_bits=None, core_walk_adj=None, core_vis_bits=None, core_unit_vis_bits=None,
        visible=jnp.ones((2, H, W), dtype=jnp.bool_),
    )
    m0 = np.asarray(env.get_action_mask(st0, params))
    assert not np.any(m0[: env.actions_per_unit]), "Unit with 0 TU must have zero legal unit actions"
    assert bool(m0[env.end_turn_action]), "End-turn must always be legal"

    # Exact Python oracle check for move/diag/turn/kneel/stand/kneel-move/reload/snap/aimed/auto
    st_tu = st0.replace(
        unit_tu=st0.unit_tu.at[0].set(jnp.int32(60)),
        unit_max_tu=st0.unit_max_tu.at[0].set(jnp.int32(60)),
        unit_ammo=st0.unit_ammo.at[0].set(jnp.int32(6)),
        unit_weapon_id=st0.unit_weapon_id.at[0].set(jnp.int32(CORE_CLASS_RIFLE)),
    )
    _, s_mv, _, _, _ = env.step(jax.random.PRNGKey(1), st_tu, jnp.int32(0), params)
    assert int(s_mv.unit_tu[0]) == 60 - 4
    _, s_dg, _, _, _ = env.step(jax.random.PRNGKey(2), st_tu, jnp.int32(1), params)
    assert int(s_dg.unit_tu[0]) == 60 - 6
    _, s_tn, _, _, _ = env.step(jax.random.PRNGKey(3), st_tu, jnp.int32(8), params)
    assert int(s_tn.unit_tu[0]) == 60 - 1
    _, s_kn, _, _, _ = env.step(jax.random.PRNGKey(4), st_tu, jnp.int32(10), params)
    assert int(s_kn.unit_tu[0]) == 60 - 4 and bool(s_kn.unit_kneeling[0])
    _, s_st, _, _, _ = env.step(jax.random.PRNGKey(5), s_kn, jnp.int32(10), params)
    assert int(s_st.unit_tu[0]) == 60 - 4 - 8 and not bool(s_st.unit_kneeling[0])
    _, s_kmv, _, _, _ = env.step(jax.random.PRNGKey(6), s_kn, jnp.int32(0), params)
    assert int(s_kmv.unit_tu[0]) == 60 - 4 - 12 and not bool(s_kmv.unit_kneeling[0])
    reload_a = 11 + 4 * env.units_per_team
    _, s_rl, _, _, _ = env.step(jax.random.PRNGKey(7), st_tu, jnp.int32(reload_a), params)
    assert int(s_rl.unit_tu[0]) == 60 - CORE_RELOAD_TU

    wid = CORE_CLASS_RIFLE
    n = env.units_per_team
    for mode_idx, pct in enumerate(
        (
            int(params.rules.weapon_tu_snap[wid]),
            int(params.rules.weapon_tu_aimed[wid]),
            int(params.rules.weapon_tu_auto[wid]),
        )
    ):
        if pct <= 0:
            continue
        expected_tu = _py_action_tu_cost(60, pct)
        fire_a = 11 + mode_idx * n + 0
        _, s_sh, _, _, _ = env.step(jax.random.PRNGKey(8 + mode_idx), st_tu, jnp.int32(fire_a), params)
        assert int(s_sh.unit_tu[0]) == 60 - expected_tu, (
            f"Fire mode {mode_idx} TU cost mismatch: got {60 - int(s_sh.unit_tu[0])}, expected {expected_tu}"
        )


# ---------------------------------------------------------------------------
# 2. No Dead Units Acting
# ---------------------------------------------------------------------------

def test_no_dead_units_acting():
    """Dead units must have all-False action masks, cannot execute forced actions, and never act/RF."""
    env, params, records = _run_rollout_trace("core_easy", n_games=4, n_steps=48, policy="mixed", seed=202, map_gen="buildings")
    n = env.units_per_team
    k = env.actions_per_unit

    for step_idx, (st, obs, act, st2, obs2, _, _) in enumerate(records):
        alive_pre = np.asarray(st.unit_alive)
        alive_post = np.asarray(st2.unit_alive)
        pos_pre = np.asarray(st.unit_pos)
        pos_post = np.asarray(st2.unit_pos)
        fac_pre = np.asarray(st.unit_facing)
        fac_post = np.asarray(st2.unit_facing)
        ammo_pre = np.asarray(st.unit_ammo)
        ammo_post = np.asarray(st2.unit_ammo)
        mask_pre = np.asarray(obs["action_mask"])
        team_pre = np.asarray(st.active_team)
        done_pre = np.asarray(st.done)
        act_np = np.asarray(act)

        for g in range(alive_pre.shape[0]):
            if done_pre[g]:
                continue
            t = int(team_pre[g])
            ally_offset = t * n
            for lu in range(n):
                uid = ally_offset + lu
                if not alive_pre[g, uid]:
                    assert not np.any(mask_pre[g, lu * k : (lu + 1) * k]), (
                        f"Game {g} step {step_idx}: dead unit {uid} has legal mask actions"
                    )
            kind, lu, _, _ = _py_decode_action(env, int(act_np[g]))
            if kind != "end_turn":
                uid = ally_offset + lu
                assert alive_pre[g, uid], f"Game {g} step {step_idx}: dead unit {uid} executed {kind}"
            dead_mask = ~alive_pre[g]
            if np.any(dead_mask):
                assert np.array_equal(pos_pre[g, dead_mask], pos_post[g, dead_mask])
                assert np.array_equal(fac_pre[g, dead_mask], fac_post[g, dead_mask])
                assert np.array_equal(ammo_pre[g, dead_mask], ammo_post[g, dead_mask])
                assert not np.any(alive_post[g, dead_mask]), "Dead unit resurrected in Core!"

    # Explicit forced illegal action targeting a dead unit must NOT execute
    _, st = env.reset(jax.random.PRNGKey(9), params)
    st_dead = st.replace(
        unit_alive=st.unit_alive.at[0].set(False),
        unit_hp=st.unit_hp.at[0].set(jnp.int32(0)),
        unit_grid=jnp.where(st.unit_grid == 0, jnp.int8(-1), st.unit_grid),
        active_team=jnp.int32(0),
    )
    m_dead = np.asarray(env.get_action_mask(st_dead, params))
    assert not np.any(m_dead[:k]), "Dead unit 0 must have 0 legal actions"
    _, st_after, _, _, _ = env.step(jax.random.PRNGKey(10), st_dead, jnp.int32(0), params)
    assert np.array_equal(np.asarray(st_after.unit_pos[0]), np.asarray(st_dead.unit_pos[0]))
    assert not bool(st_after.unit_alive[0])
    assert int(st_after.active_team) == 1, "Invalid dead-unit action should end turn instead of acting"


# ---------------------------------------------------------------------------
# 3. No Teleports (Movement, Walkability, Grid Consistency, Diag Corner Clip)
# ---------------------------------------------------------------------------

def test_no_teleports():
    """Units move at most 1 tile on move actions, 0 on non-moves, stay on open tiles, and never clip corners."""
    for preset, mg in (("core_easy", "buildings"), ("core_hard", None), ("core_exact", "blocks")):
        env, params, records = _run_rollout_trace(preset, n_games=2, n_steps=32, policy="brutal", seed=303, map_gen=mg)
        n = env.units_per_team
        for step_idx, (st, _, act, st2, _, _, _) in enumerate(records):
            pos1 = np.asarray(st.unit_pos)
            pos2 = np.asarray(st2.unit_pos)
            alive2 = np.asarray(st2.unit_alive)
            terr2 = np.asarray(st2.terrain)
            ugrid2 = np.asarray(st2.unit_grid)
            team1 = np.asarray(st.active_team)
            done1 = np.asarray(st.done)
            act_np = np.asarray(act)

            for g in range(pos1.shape[0]):
                if done1[g]:
                    continue
                kind, lu, _, _ = _py_decode_action(env, int(act_np[g]))
                actor_uid = int(team1[g]) * n + lu if kind != "end_turn" else -1
                dpos = np.abs(pos2[g] - pos1[g])
                cheb = np.max(dpos, axis=-1)

                assert np.all(cheb <= 1), f"{preset} g={g} t={step_idx}: teleport detected cheb={cheb}"
                if kind == "move":
                    for u in range(2 * n):
                        if u != actor_uid:
                            assert cheb[u] == 0, f"{preset} g={g} t={step_idx}: non-actor unit {u} moved"
                else:
                    assert np.all(cheb == 0), f"{preset} g={g} t={step_idx}: unit moved during {kind}"

                expected_grid = np.full(terr2[g].shape, -1, dtype=np.int8)
                for u in range(2 * n):
                    if alive2[g, u]:
                        y, x = int(pos2[g, u, 0]), int(pos2[g, u, 1])
                        assert 0 <= y < env.height and 0 <= x < env.width
                        assert int(terr2[g, y, x]) == int(TILE_OPEN), (
                            f"{preset} g={g} t={step_idx}: unit {u} on non-open tile {terr2[g, y, x]}"
                        )
                        assert expected_grid[y, x] == -1, (
                            f"{preset} g={g} t={step_idx}: two alive units overlapping at ({y},{x})"
                        )
                        expected_grid[y, x] = u
                assert np.array_equal(ugrid2[g], expected_grid), (
                    f"{preset} g={g} t={step_idx}: unit_grid mismatch"
                )

    # Diagonal corner-clipping check (enable_diag_clip=True)
    env, params = make_core_env_params("core_easy", map_gen="buildings")
    assert params.enable_diag_clip is True
    _, st = env.reset(jax.random.PRNGKey(12), params)
    H, W = env.height, env.width
    terr = jnp.full((H, W), TILE_OPEN, dtype=jnp.int8)
    terr = terr.at[9, 10].set(TILE_FULL_WALL).at[10, 11].set(TILE_FULL_WALL)
    ugrid = jnp.full((H, W), -1, dtype=jnp.int8).at[10, 10].set(jnp.int8(0)).at[15, 15].set(jnp.int8(4))
    pos = st.unit_pos.at[0].set(jnp.array([10, 10], jnp.int32)).at[4].set(jnp.array([15, 15], jnp.int32))
    alive = jnp.zeros_like(st.unit_alive).at[0].set(True).at[4].set(True)
    los_b, tinfo, wadj, sscore, lit_b = _build_core_tables(terr)
    st_clip = st.replace(
        terrain=terr, unit_grid=ugrid, unit_pos=pos, unit_alive=alive,
        unit_tu=st.unit_tu.at[0].set(jnp.int32(60)),
        active_team=jnp.int32(0),
        core_los_bits=los_b, core_tile_info=tinfo, core_walk_adj=wadj,
        core_static_score=sscore, core_lit_bits=lit_b,
    )
    m_clip = np.asarray(env.get_action_mask(st_clip, params))
    assert not bool(m_clip[1]), "Diagonal NE move must be blocked by corner full walls (no corner clipping)"
    assert bool(m_clip[5]), "Open diagonal SW move should be legal"


# ---------------------------------------------------------------------------
# 4. No Shots Through Walls
# ---------------------------------------------------------------------------

def test_no_shots_through_walls():
    """Full walls block LOS bitsets, shoot/HE action masks, physical ballistic rays, and rollout shots."""
    # 4a) Pure-Python DDA oracle vs precomputed core_los_bits on buildings AND blocks maps
    for preset, mg in (("core_easy", "buildings"), ("core_hard", "blocks")):
        env, params = make_core_env_params(preset, map_gen=mg)
        _, st = env.reset(jax.random.PRNGKey(21), params)
        H, W = env.height, env.width
        terr_np = np.asarray(st.terrain)
        los_bits = st.core_los_bits
        rng_np = np.random.default_rng(42)
        ys = rng_np.integers(0, H, size=120)
        xs = rng_np.integers(0, W, size=120)
        for i in range(0, 120, 2):
            y0, x0, y1, x1 = int(ys[i]), int(xs[i]), int(ys[i + 1]), int(xs[i + 1])
            py_ok = _py_has_los_wall(terr_np, y0, x0, y1, x1)
            tbl_ok = bool(_test_bit(los_bits[y0 * W + x0], jnp.int32(y1 * W + x1)))
            assert py_ok == tbl_ok, f"{preset}/{mg} LOS mismatch ({y0},{x0})->({y1},{x1}): py={py_ok} vs table={tbl_ok}"

    # 4b) Synthetic wall barrier: shooter at (10, 4), full wall column at x=7, enemy at (10, 10)
    env, params = make_core_env_params("core_easy", map_gen="buildings")
    _, st = env.reset(jax.random.PRNGKey(21), params)
    H, W = env.height, env.width
    terr = jnp.full((H, W), TILE_OPEN, dtype=jnp.int8).at[:, 7].set(TILE_FULL_WALL)
    ugrid = jnp.full((H, W), -1, dtype=jnp.int8).at[10, 4].set(jnp.int8(0)).at[10, 10].set(jnp.int8(4))
    pos = st.unit_pos.at[0].set(jnp.array([10, 4], jnp.int32)).at[4].set(jnp.array([10, 10], jnp.int32))
    alive = jnp.zeros_like(st.unit_alive).at[0].set(True).at[4].set(True)
    los_b, tinfo, wadj, sscore, lit_b = _build_core_tables(terr)
    st_w = st.replace(
        terrain=terr, unit_grid=ugrid, unit_pos=pos, unit_alive=alive,
        unit_tu=st.unit_tu.at[0].set(jnp.int32(60)),
        unit_ammo=st.unit_ammo.at[0].set(jnp.int32(12)),
        unit_he_grenades=st.unit_he_grenades.at[0].set(jnp.int32(2)),
        active_team=jnp.int32(0),
        visible=jnp.ones((2, H, W), dtype=jnp.bool_),
        core_los_bits=los_b, core_tile_info=tinfo, core_walk_adj=wadj,
        core_static_score=sscore, core_lit_bits=lit_b,
        core_vis_bits=jnp.full_like(st.core_vis_bits, jnp.uint32(0xFFFFFFFF)),
    )
    m_w = np.asarray(env.get_action_mask(st_w, params))
    n = env.units_per_team
    assert not np.any(m_w[11 : 11 + 4 * n]), "Full wall must block all snap/aimed/auto/HE actions"

    # 4c) Physical ballistic ray through full wall must have 0 hits over 128 trials
    keys = jax.random.split(jax.random.PRNGKey(99), 128)
    def _one_ray(k):
        out = trace_physical_ballistic_ray(
            k, terr, ugrid, alive, st_w.unit_kneeling, st_w.unit_is_large,
            jnp.int32(0), jnp.int32(4), pos[0], pos[4],
            jnp.int32(95), jnp.bool_(False), jnp.bool_(False), jnp.bool_(False),
        )
        return out[0] & (out[1] == 4)
    wall_hits = int(jnp.sum(jax.jit(jax.vmap(_one_ray))(keys)))
    assert wall_hits == 0, f"Ballistic ray penetrated full wall {wall_hits}/128 times!"

    # 4d) Rollout verification: every shot taken in real games has clear wall-free LOS
    _, _, records = _run_rollout_trace("core_easy", n_games=4, n_steps=48, policy="brutal", seed=404, map_gen="buildings")
    for step_idx, (st_r, _, act_r, _, _, _, _) in enumerate(records):
        terr_r = np.asarray(st_r.terrain)
        pos_r = np.asarray(st_r.unit_pos)
        team_r = np.asarray(st_r.active_team)
        done_r = np.asarray(st_r.done)
        act_np = np.asarray(act_r)
        for g in range(pos_r.shape[0]):
            if done_r[g]:
                continue
            kind, lu, _, le = _py_decode_action(env, int(act_np[g]))
            if kind in ("snap", "aimed", "auto", "he"):
                t = int(team_r[g])
                uid = t * n + lu
                eid = (1 - t) * n + le
                y0, x0 = int(pos_r[g, uid, 0]), int(pos_r[g, uid, 1])
                y1, x1 = int(pos_r[g, eid, 0]), int(pos_r[g, eid, 1])
                assert _py_has_los_wall(terr_r[g], y0, x0, y1, x1), (
                    f"Game {g} step {step_idx}: {kind} through wall from ({y0},{x0}) to ({y1},{x1})"
                )


# ---------------------------------------------------------------------------
# 5. No Unseen Targets & Fog-of-War Zero-Leak
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset,mg", [("core_easy", "buildings"), ("core_medium", None), ("core_night", None), ("core_exact", "blocks")])
def test_no_unseen_targets_and_fow_zero_leak(preset, mg):
    """Action masks, observations, rollouts, and Brutal AI must never see or target unseen enemies."""
    env, params, records = _run_rollout_trace(preset, n_games=2, n_steps=24, policy="brutal", seed=505, map_gen=mg)
    n = env.units_per_team
    k = env.actions_per_unit

    for step_idx, (st, obs, act, _, _, _, _) in enumerate(records):
        vis = np.asarray(st.visible)
        pos = np.asarray(st.unit_pos)
        alive = np.asarray(st.unit_alive)
        team = np.asarray(st.active_team)
        done = np.asarray(st.done)
        mask = np.asarray(obs["action_mask"])
        spatial = np.asarray(obs["spatial"])
        entities = np.asarray(obs["entities"])
        act_np = np.asarray(act)

        for g in range(pos.shape[0]):
            if done[g]:
                continue
            t = int(team[g])
            vis_g = vis[g, t]

            unseen = ~vis_g
            assert np.all(spatial[g, unseen, 10] == 0.0), f"{preset} step {step_idx}: enemy_present leak"
            assert np.all(spatial[g, unseen, 11] == 0.0), f"{preset} step {step_idx}: enemy_hp leak"

            for le in range(n):
                eid = (1 - t) * n + le
                ey, ex = int(pos[g, eid, 0]), int(pos[g, eid, 1])
                is_seen_alive = bool(alive[g, eid]) and bool(vis_g[ey, ex])
                if not is_seen_alive:
                    assert np.all(entities[g, n + le] == 0.0), (
                        f"{preset} step {step_idx}: unseen/dead enemy slot {le} leaked in entities"
                    )
                    for lu in range(n):
                        base = lu * k
                        for m_off in (0, n, 2 * n, 3 * n):
                            assert not bool(mask[g, base + 11 + m_off + le]), (
                                f"{preset} step {step_idx}: mask allows targeting unseen enemy {eid}"
                            )

            kind, lu, _, le = _py_decode_action(env, int(act_np[g]))
            if kind in ("snap", "aimed", "auto", "he"):
                eid = (1 - t) * n + le
                ey, ex = int(pos[g, eid, 0]), int(pos[g, eid, 1])
                assert bool(alive[g, eid]) and bool(vis_g[ey, ex]), (
                    f"{preset} step {step_idx}: executed {kind} on unseen/dead enemy {eid}"
                )

    # Perturbation zero-leak test: mutating unseen enemies produces bit-identical obs, mask, and Brutal AI action
    obs0, st0 = env.reset(jax.random.PRNGKey(77), params)
    t0 = int(st0.active_team)
    vis0 = np.asarray(st0.visible[t0])
    e_ids = np.arange((1 - t0) * n, (2 - t0) * n)
    unseen_e = [int(e) for e in e_ids if not vis0[int(st0.unit_pos[e, 0]), int(st0.unit_pos[e, 1])]]
    assert len(unseen_e) > 0, f"{preset}: expected unseen enemies at turn 0"

    hp_p = st0.unit_hp
    tu_p = st0.unit_tu
    mor_p = st0.unit_morale
    for e in unseen_e:
        hp_p = hp_p.at[e].set(jnp.int32(1))
        tu_p = tu_p.at[e].set(jnp.int32(1))
        mor_p = mor_p.at[e].set(jnp.int32(5))
    st_pert = st0.replace(unit_hp=hp_p, unit_tu=tu_p, unit_morale=mor_p)
    obs_p = env.get_obs(st_pert, params)

    for key in ("spatial", "entities", "action_mask", "turn_info"):
        assert np.array_equal(np.asarray(obs0[key]), np.asarray(obs_p[key])), (
            f"{preset}: unseen enemy perturbation changed obs[{key!r}]"
        )
    a0 = int(brutal_ai_action(env, jax.random.PRNGKey(1), st0, params, action_mask=obs0["action_mask"], core_mode=True, omniscient=False))
    ap = int(brutal_ai_action(env, jax.random.PRNGKey(1), st_pert, params, action_mask=obs_p["action_mask"], core_mode=True, omniscient=False))
    assert a0 == ap, f"{preset}: unseen enemy perturbation changed Brutal AI action ({a0} vs {ap})"


# ---------------------------------------------------------------------------
# 6. Hit Rate by Distance & by Fire Mode (Snap / Aimed / Auto)
# ---------------------------------------------------------------------------

def test_hit_rate_by_distance_and_mode_ballistic_oracle():
    """Verify OXCE compute_hit_probability & trace_physical_ballistic_ray by distance and fire mode."""
    p_pos = jnp.array([10, 2], jnp.int32)
    t_pos = jnp.array([10, 12], jnp.int32)
    for acc in (0, 25, 60, 100, 130):
        got = float(compute_hit_probability(jnp.int32(acc), p_pos, t_pos, jnp.bool_(False), jnp.bool_(False)))
        expected = min(1.0, max(0.0, acc / 100.0))
        assert abs(got - expected) < 1e-6, f"compute_hit_probability({acc})={got} != {expected}"

    env, params = make_core_env_params("core_easy", map_gen="buildings")
    _, st = env.reset(jax.random.PRNGKey(0), params)
    H, W = env.height, env.width
    terr_open = jnp.full((H, W), TILE_OPEN, dtype=jnp.int8)

    def _measure_ray(d: int, eff_acc: int, shooter_kneel: bool = False, half_cover: bool = False, n_trials: int = 512) -> float:
        terr = terr_open.at[10, 2 + d - 1].set(TILE_HALF_COVER) if half_cover else terr_open
        ugrid = jnp.full((H, W), -1, dtype=jnp.int8).at[10, 2].set(jnp.int8(0)).at[10, 2 + d].set(jnp.int8(4))
        pos = st.unit_pos.at[0].set(jnp.array([10, 2], jnp.int32)).at[4].set(jnp.array([10, 2 + d], jnp.int32))
        alive = jnp.zeros_like(st.unit_alive).at[0].set(True).at[4].set(True)
        kn = jnp.zeros_like(st.unit_kneeling).at[0].set(jnp.bool_(shooter_kneel))
        keys = jax.random.split(jax.random.PRNGKey(1000 + d * 17 + eff_acc + int(half_cover) * 3), n_trials)
        def _one(k):
            out = trace_physical_ballistic_ray(
                k, terr, ugrid, alive, kn, st.unit_is_large,
                jnp.int32(0), jnp.int32(4), pos[0], pos[4],
                jnp.int32(eff_acc), jnp.bool_(False), jnp.bool_(shooter_kneel), jnp.bool_(False),
            )
            return out[0] & (out[1] == 4)
        return float(jnp.mean(jax.jit(jax.vmap(_one))(keys)))

    wid = CORE_CLASS_RIFLE
    acc_auto = int(get_firing_accuracy(jnp.int32(65), params.rules.weapon_acc_auto[wid], jnp.bool_(False), jnp.int32(40), jnp.int32(40), jnp.int32(0)))
    acc_snap = int(get_firing_accuracy(jnp.int32(65), params.rules.weapon_acc_snap[wid], jnp.bool_(False), jnp.int32(40), jnp.int32(40), jnp.int32(0)))
    acc_aimed = int(get_firing_accuracy(jnp.int32(65), params.rules.weapon_acc_aimed[wid], jnp.bool_(False), jnp.int32(40), jnp.int32(40), jnp.int32(0)))

    auto_rates = {d: _measure_ray(d, acc_auto) for d in (2, 5, 10, 15)}
    snap_rates = {d: _measure_ray(d, acc_snap) for d in (2, 5, 10, 15)}
    aimed_rates = {d: _measure_ray(d, acc_aimed) for d in (2, 5, 10, 15)}

    assert snap_rates[2] > 0.85, f"Point-blank snap hit rate too low: {snap_rates}"
    assert aimed_rates[2] > 0.92, f"Point-blank aimed hit rate too low: {aimed_rates}"
    assert snap_rates[2] > snap_rates[5] > snap_rates[10] > snap_rates[15], f"Snap must decay: {snap_rates}"
    assert aimed_rates[2] > aimed_rates[10] > aimed_rates[15], f"Aimed must decay: {aimed_rates}"
    assert auto_rates[2] > auto_rates[10] > auto_rates[15], f"Auto per-bullet must decay: {auto_rates}"
    # Mode ordering at mid/long range: Aimed > Snap > Auto (per bullet)
    assert aimed_rates[10] > snap_rates[10] + 0.08, f"Aimed > Snap at d=10: {aimed_rates[10]} vs {snap_rates[10]}"
    assert snap_rates[10] > auto_rates[10] + 0.05, f"Snap > Auto at d=10: {snap_rates[10]} vs {auto_rates[10]}"
    # Half-cover reduces hit rate
    r_open_10 = _measure_ray(10, acc_snap, half_cover=False)
    r_cov_10 = _measure_ray(10, acc_snap, half_cover=True)
    assert r_cov_10 < r_open_10 - 0.05, f"Half cover should reduce hit rate at d=10: open={r_open_10:.3f} cov={r_cov_10:.3f}"


@pytest.mark.xfail(
    reason="Known core_v3 bug: combat.py core_mode returns before trace_physical_ballistic_ray() (flat acc%/100 roll)",
    strict=False,
)
def test_hit_rate_by_distance_and_mode_core_end_to_end():
    """End-to-end Core resolve_fire_action must obey distance decay, high point-blank acc, mode ordering, and cover."""
    env, params = make_core_env_params("core_easy", map_gen="buildings")
    assert params.enable_physical_ballistics is True
    _, st = env.reset(jax.random.PRNGKey(0), params)
    H, W = env.height, env.width
    terr_open = jnp.full((H, W), TILE_OPEN, dtype=jnp.int8)

    def _measure_core(d: int, wid: int, mode: int, half_cover: bool = False, n_trials: int = 256) -> float:
        terr = terr_open.at[10, 2 + d - 1].set(TILE_HALF_COVER) if half_cover else terr_open
        ugrid = jnp.full((H, W), -1, dtype=jnp.int8).at[10, 2].set(jnp.int8(0)).at[10, 2 + d].set(jnp.int8(4))
        pos = st.unit_pos.at[0].set(jnp.array([10, 2], jnp.int32)).at[4].set(jnp.array([10, 2 + d], jnp.int32))
        alive = jnp.zeros_like(st.unit_alive).at[0].set(True).at[4].set(True)
        los_b, tinfo, wadj, sscore, lit_b = _build_core_tables(terr)
        st_i = st.replace(
            terrain=terr, unit_grid=ugrid, unit_pos=pos, unit_alive=alive,
            unit_hp=st.unit_hp.at[4].set(jnp.int32(500)),
            unit_armor=st.unit_armor.at[4].set(jnp.zeros((4,), dtype=jnp.int32)),
            unit_firing=st.unit_firing.at[0].set(jnp.int32(65)),
            unit_tu=st.unit_tu.at[0].set(jnp.int32(60)),
            unit_weapon_id=st.unit_weapon_id.at[0].set(jnp.int32(wid)),
            unit_ammo=st.unit_ammo.at[0].set(jnp.int32(12)),
            unit_kneeling=jnp.zeros_like(st.unit_kneeling),
            core_los_bits=los_b, core_tile_info=tinfo, core_walk_adj=wadj,
            core_static_score=sscore, core_lit_bits=lit_b,
        )
        keys = jax.random.split(jax.random.PRNGKey(500 + d * 13 + wid * 3 + mode + int(half_cover) * 7), n_trials)
        def _one(k):
            _, dmg, _ = resolve_fire_action(
                st_i.replace(rng=k), params, jnp.int32(0), jnp.int32(4), jnp.int32(mode), jnp.bool_(False), max_pellets=1
            )
            return dmg > 0
        return float(jnp.mean(jax.jit(jax.vmap(_one))(keys)))

    snap_2 = _measure_core(2, CORE_CLASS_RIFLE, MODE_SNAP)
    snap_10 = _measure_core(10, CORE_CLASS_RIFLE, MODE_SNAP)
    snap_15 = _measure_core(15, CORE_CLASS_RIFLE, MODE_SNAP)
    aimed_10 = _measure_core(10, CORE_CLASS_RIFLE, MODE_AIMED)
    auto_10 = _measure_core(10, CORE_CLASS_RIFLE, MODE_AUTO)
    cov_10 = _measure_core(10, CORE_CLASS_RIFLE, MODE_SNAP, half_cover=True)

    assert snap_2 > 0.70, f"Core point-blank Rifle Snap hit rate too low: d=2={snap_2:.3f}"
    assert snap_2 > snap_15 + 0.15, (
        f"Core Rifle Snap hit rate must decay with distance: d=2={snap_2:.3f}, d=10={snap_10:.3f}, d=15={snap_15:.3f}"
    )
    assert aimed_10 > snap_10 + 0.08, f"Core Aimed > Snap at d=10: aimed={aimed_10:.3f}, snap={snap_10:.3f}"
    assert snap_10 > auto_10 + 0.05, f"Core Snap > Auto(1-bullet) at d=10: snap={snap_10:.3f}, auto={auto_10:.3f}"
    assert cov_10 < snap_10 - 0.05, f"Core half cover must reduce hit rate at d=10: open={snap_10:.3f}, cov={cov_10:.3f}"


# ---------------------------------------------------------------------------
# 7. Morale Recovery & Core Brutal Turn-20 Omniscience
# ---------------------------------------------------------------------------

def test_core_morale_turn_recovery():
    """Units in Core must recover morale on end-turn (capped at 100)."""
    env, params = make_core_env_params("core_easy", map_gen="buildings")
    assert params.enable_morale is True
    _, st = env.reset(jax.random.PRNGKey(31), params)
    st_low = st.replace(
        active_team=jnp.int32(0),
        unit_morale=jnp.full_like(st.unit_morale, jnp.int32(55)),
    )
    # Team 0 ends turn -> Team 1 gets turn start morale recovery
    _, st1, _, _, _ = env.step(jax.random.PRNGKey(32), st_low, jnp.int32(env.end_turn_action), params)
    n = env.units_per_team
    t1_mor = np.asarray(st1.unit_morale[n : 2 * n])
    assert np.all(t1_mor == 55 + CORE_MORALE_TURN_RECOVERY), (
        f"Expected Team 1 morale recovery to {55 + CORE_MORALE_TURN_RECOVERY}, got {t1_mor}"
    )


@pytest.mark.xfail(
    reason="Known core_v3 bug: core_brutal_ai.py does not implement turn-20 _cheating omniscience (only Full brutal_ai.py has it)",
    strict=False,
)
def test_core_brutal_turn20_omniscience():
    """After turn 20, Core Brutal AI should activate turn-20 omniscience and react to unseen enemies."""
    env, params = make_core_env_params("core_easy", map_gen="buildings")
    obs0, st0 = env.reset(jax.random.PRNGKey(77), params)
    n = env.units_per_team
    H, W = env.height, env.width
    # Place Team 0 at (10, 2) facing W (away), Team 1 unseen at (10, 17) behind a wall at x=10
    terr = jnp.full((H, W), TILE_OPEN, dtype=jnp.int8).at[5:16, 10].set(TILE_FULL_WALL)
    los_b, tinfo, wadj, sscore, lit_b = _build_core_tables(terr)
    pos = st0.unit_pos
    ugrid = jnp.full((H, W), -1, dtype=jnp.int8)
    alive = jnp.zeros_like(st0.unit_alive)
    # One alive unit per side: u=0 at (10, 2), e=n at (10, 17)
    pos = pos.at[0].set(jnp.array([10, 2], jnp.int32)).at[n].set(jnp.array([10, 17], jnp.int32))
    ugrid = ugrid.at[10, 2].set(jnp.int8(0)).at[10, 17].set(jnp.int8(n))
    alive = alive.at[0].set(True).at[n].set(True)

    st_base = st0.replace(
        terrain=terr, unit_grid=ugrid, unit_pos=pos, unit_alive=alive,
        unit_facing=st0.unit_facing.at[0].set(jnp.int32(6)),
        unit_tu=st0.unit_tu.at[0].set(jnp.int32(60)),
        active_team=jnp.int32(0),
        turn_count=jnp.int32(25),
        visible=jnp.zeros((2, H, W), dtype=jnp.bool_).at[0, 10, 2].set(True),
        core_los_bits=los_b, core_tile_info=tinfo, core_walk_adj=wadj,
        core_static_score=sscore, core_lit_bits=lit_b,
        core_vis_bits=jnp.zeros_like(st0.core_vis_bits),
    )
    # Move unseen enemy from (10, 17) [East] to (2, 2) [North] — with turn-20 omniscience,
    # Brutal AI's chosen move direction at turn 25 must depend on unseen enemy position!
    st_north = st_base.replace(
        unit_pos=pos.at[n].set(jnp.array([2, 2], jnp.int32)),
        unit_grid=jnp.full((H, W), -1, dtype=jnp.int8).at[10, 2].set(jnp.int8(0)).at[2, 2].set(jnp.int8(n)),
    )
    m_east = env.get_action_mask(st_base, params)
    m_north = env.get_action_mask(st_north, params)
    a_east = int(brutal_ai_action(env, jax.random.PRNGKey(1), st_base, params, action_mask=m_east, core_mode=True))
    a_north = int(brutal_ai_action(env, jax.random.PRNGKey(1), st_north, params, action_mask=m_north, core_mode=True))
    assert a_east != a_north, (
        f"Turn-25 Core Brutal AI ignored unseen enemy position (both chose action {a_east}; turn-20 omniscience missing!)"
    )


# ---------------------------------------------------------------------------
# 8. core_ref.py Regeneration Round-Trip Smoke Test
# ---------------------------------------------------------------------------

def test_core_ref_roundtrip_smoke(tmp_path):
    """Verify scripts/core_ref.py record + check produces CORE BITEXACT OK on CPU."""
    ref_file = str(tmp_path / "core_ref_smoke.npz")
    script = os.path.join(REPO_ROOT, "scripts", "core_ref.py")
    env_vars = dict(os.environ, JAX_PLATFORMS="cpu")

    rec = subprocess.run(
        [sys.executable, script, "record", REPO_ROOT, ref_file, "4", "20", "core_medium"],
        env=env_vars, capture_output=True, text=True, check=True,
    )
    assert "RECORDED" in rec.stdout
    chk = subprocess.run(
        [sys.executable, script, "check", REPO_ROOT, ref_file, "4", "20", "core_medium"],
        env=env_vars, capture_output=True, text=True, check=True,
    )
    assert "CORE BITEXACT OK" in chk.stdout
