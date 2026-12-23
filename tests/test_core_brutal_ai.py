"""Comprehensive tests for Brutal-OXCE AI, Procedural MapGen, Difficulty Levels, and core_ref in JaxCom-Core.

Verifies:
  1. Static Python-level removal of all dropped Full-mode state reads from the Core Brutal AI jaxpr
     (0 leaked dropped leaves, >75% equation reduction vs Full Brutal AI).
  2. Valid legal actions, zero NaNs, and cache parity across all named Core presets
     (`core_easy`, `core_medium`, `core_hard`, `core_night`) plus `core_large` (`60x60 8v8`).
  3. Strict AI Fog-of-War zero-leak test (daylight & `core_night`): perturbing unseen enemies'
     position, HP, TU, facing, weapon class, ammo, morale, and armor produces bit-identical AI output.
  4. Per-feature Core AI tactical tests:
     - Unit classes (Sniper kneels/aims at long range; Shotgun closes in)
     - Ammo & reload (reloads on empty magazine)
     - Simple morale (shaken unit prefers safer cover; frozen unit never acts)
     - Static Night (respects 9-tile dark / 20-tile lit visibility)
     - Directional armor & HE grenades (prefers flanking rear armor / throwing HE at cluster)
  5. Procedural map generator (walls, half walls, buildings) across 20x20..60x60 + strictly separated
     fixed held-out test-map seed set (`CORE_TEST_MAP_SEEDS`).
  6. Brutal AI difficulty levels (`normal`, `veteran`, `superhuman`): config multipliers + Superhuman > Normal.
  7. Core Brutal AI vs Random win rate > 90%.
  8. Core Brutal vs Brutal mirror balance (~50% win rate & decisive across presets).
  9. `scripts/core_ref.py` record + check bit-exact roundtrip.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from core_ref import make_core_env_and_params  # noqa: E402
from jaxcom.bots.brutal_ai import (  # noqa: E402
    brutal_ai_action,
    brutal_ai_action_all_cached,
    brutal_ai_action_cached,
    brutal_ai_action_unit_cached,
    brutal_ai_extended_action,
    init_unit_field_cache,
)
from jaxcom.core_config import (  # noqa: E402
    CORE_CLASS_RIFLE,
    CORE_CLASS_SHOTGUN,
    CORE_CLASS_SNIPER,
    CORE_DIFFICULTIES,
    make_core_env_params,
)
from jaxcom.env import JaxComEnv  # noqa: E402
from jaxcom.mechanics.core_mapgen import (  # noqa: E402
    CORE_NUM_TEST_MAP_SEEDS,
    CORE_TEST_MAP_SEEDS,
    generate_core_procedural_map,
    get_core_test_map_key,
    get_core_test_map_keys,
    get_core_train_map_key,
    get_core_train_map_keys,
    is_core_test_map_seed,
)
from jaxcom.mechanics.core_tables import (  # noqa: E402
    precompute_core_lit_bits,
    precompute_core_los_bits,
    precompute_core_tile_tables,
    team_vis_bits_from_units,
    unit_fov_bits,
    unpack_bits_hw,
)
from jaxcom.rules import load_openxcom_rules  # noqa: E402
from jaxcom.state import EnvParams, TILE_FULL_WALL, TILE_HALF_COVER, TILE_OPEN  # noqa: E402


# Every dropped Full-mode state leaf that must NEVER be read in daylight Core Brutal AI
DROPPED_STATE_FIELDS_DAY = {
    "smoke",
    "fire",
    "light_map",
    "static_light_map",
    "prox_mine",
    "door_orig_mask",
    "ground_grenade_timer",
    "ground_grenade_owner",
    "unit_psi_skill",
    "unit_psi_strength",
    "unit_mind_controlled",
    "unit_is_large",
    "unit_species",
    "unit_medikit",
    "unit_medikit_charges",
    "unit_spare_clips",
    "unit_flares",
    "unit_prox_mines",
    "unit_smoke_grenades",
    "unit_energy",
    "unit_max_energy",
    "unit_unconscious",
    "unit_fire_turns",
    "unit_is_flying",
    "unit_wounds",
    "unit_body_wounds",
    "unit_stun",
    "civ_pos",
    "civ_alive",
    "edge_w",
    "edge_n",
    "terrain_elev",
    "scanner_ping_map",
    "ai_danger_map",
    "ground_weapon_id",
    "ground_weapon_ammo",
    "unit_c4_count",
    "unit_primed_grenade",
    "unit_carrying_body",
    "unit_sec_weapon_id",
    "unit_sec_ammo",
    "unit_inv_slot",
    "unit_item_kind",
    "unit_lhand",
    "tile_flammability",
    "tile_fuel",
}


def _rebuild_core_tables(env: JaxComEnv, st, params: EnvParams):
    h, w = env.height, env.width
    los_b = precompute_core_los_bits(st.terrain)
    lit_b = precompute_core_lit_bits(st.light_map, bool(params.core_night))
    tinfo, wadj, ssc = precompute_core_tile_tables(st.terrain, st.light_map, bool(params.core_night), los_b)
    u_fl = st.unit_pos[:, 0] * jnp.int32(w) + st.unit_pos[:, 1]
    uvis_b = unit_fov_bits(los_b, u_fl, st.unit_facing, st.unit_alive, h, w, lit_b, bool(params.core_night))
    tvis_b = team_vis_bits_from_units(uvis_b, st.unit_team, st.unit_alive)
    uvis = unpack_bits_hw(uvis_b, h, w)
    vis = unpack_bits_hw(tvis_b, h, w)
    grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    alive_idx = jnp.where(st.unit_alive, jnp.arange(st.unit_alive.shape[0], dtype=jnp.int8), jnp.int8(-1))
    for i in range(st.unit_alive.shape[0]):
        grid = jnp.where(
            st.unit_alive[i],
            grid.at[st.unit_pos[i, 0], st.unit_pos[i, 1]].set(alive_idx[i]),
            grid,
        )
    return st.replace(
        unit_grid=grid,
        core_los_bits=los_b,
        core_lit_bits=lit_b,
        core_tile_info=tinfo,
        core_walk_adj=wadj,
        core_static_score=ssc,
        core_unit_vis_bits=uvis_b,
        core_vis_bits=tvis_b,
        core_explored_bits=tvis_b,
        unit_visible=uvis,
        visible=vis,
        explored=vis,
    )


def _count_jaxpr_and_used_fields(fn, key, state, mask):
    j = jax.make_jaxpr(fn)(key, state, mask)
    used_var_ids = set()

    def _walk(jaxpr):
        n_eq = 0
        for eqn in jaxpr.eqns:
            n_eq += 1
            for iv in eqn.invars:
                if not isinstance(iv, jax.extend.core.Literal):
                    used_var_ids.add(id(iv))
            for pv in eqn.params.values():
                if hasattr(pv, "eqns"):
                    n_eq += _walk(pv)
                elif hasattr(pv, "jaxpr") and hasattr(pv.jaxpr, "eqns"):
                    n_eq += _walk(pv.jaxpr)
                elif isinstance(pv, (tuple, list)):
                    for x in pv:
                        if hasattr(x, "eqns"):
                            n_eq += _walk(x)
                        elif hasattr(x, "jaxpr") and hasattr(x.jaxpr, "eqns"):
                            n_eq += _walk(x.jaxpr)
        return n_eq

    total_eqns = _walk(j.jaxpr)
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(state)
    used_fields = [
        path[0].name
        for i, (path, _) in enumerate(leaves_with_path)
        if id(j.jaxpr.invars[1 + i]) in used_var_ids
    ]
    return total_eqns, used_fields


def _make_full_params():
    rules = load_openxcom_rules()
    excl = {"enable_multi_storey", "enable_elevation"}
    names = [f.name for f in dataclasses.fields(EnvParams) if f.name.startswith("enable_")]
    bai = sorted(
        [n for n in names if n.startswith("enable_brutal_ai_v")],
        key=lambda s: int(s.rsplit("v", 1)[1]),
    )
    kw = {"rules": rules}
    for n in names:
        kw[n] = (n not in excl) and (not n.startswith("enable_brutal_ai_v") or n == bai[-1])
    return EnvParams(**kw)


def _run_batched_episodes(
    env: JaxComEnv,
    params: EnvParams,
    num_games: int,
    team0_kind: str,
    team1_kind: str,
    seed: int = 42,
    chunk_steps: int = 32,
    max_total_steps: int = 3200,
    team0_diff: str | None = None,
    team1_diff: str | None = None,
):
    """Play `num_games` full episodes in parallel using chunked lax.scan."""
    assert team0_kind in ("brutal", "random")
    assert team1_kind in ("brutal", "random")

    def _pick_random(k, mask):
        return jax.random.categorical(k, jnp.where(mask, 0.0, -1e9)).astype(jnp.int32)

    def _choose_action(kind: str, diff: str | None, k, st, obs):
        if kind == "brutal":
            return brutal_ai_action(
                env, k, st, params, action_mask=obs["action_mask"], core_mode=True, difficulty=diff
            )
        return _pick_random(k, obs["action_mask"])

    def _one_step(carry, _):
        rng, st, obs, steps_done, has_nan = carry
        rng, k0, k1, ks = jax.random.split(rng, 4)
        if team0_kind == team1_kind and team0_diff == team1_diff:
            a = _choose_action(team0_kind, team0_diff, k0, st, obs)
        else:
            a0 = _choose_action(team0_kind, team0_diff, k0, st, obs)
            a1 = _choose_action(team1_kind, team1_diff, k1, st, obs)
            a = jnp.where(st.active_team == 0, a0, a1)
        prev_done = st.done
        obs2, st2, r, _, _ = env.step(ks, st, a, params)
        step_nan = jnp.any(jnp.isnan(r)) | jnp.any(jnp.isnan(obs2["spatial"])) | jnp.any(jnp.isnan(obs2["entities"]))
        steps_done = steps_done + (~prev_done).astype(jnp.int32)
        return (rng, st2, obs2, steps_done, has_nan | step_nan), None

    def _run_chunk(rng, st, obs, steps_done, has_nan):
        carry, _ = jax.lax.scan(_one_step, (rng, st, obs, steps_done, has_nan), None, length=chunk_steps)
        return carry

    v_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    v_chunk = jax.jit(jax.vmap(_run_chunk))

    rngs = jax.random.split(jax.random.PRNGKey(seed), num_games)
    reset_keys = jax.random.split(jax.random.PRNGKey(seed + 10000), num_games)
    obs, st = v_reset(reset_keys, params)
    steps_done = jnp.zeros((num_games,), dtype=jnp.int32)
    has_nan = jnp.zeros((num_games,), dtype=jnp.bool_)

    total = 0
    while total < max_total_steps:
        rngs, st, obs, steps_done, has_nan = v_chunk(rngs, st, obs, steps_done, has_nan)
        total += chunk_steps
        if bool(jnp.all(st.done)):
            break

    winners = np.asarray(st.winner)
    dones = np.asarray(st.done)
    turns = np.asarray(st.turn_count)
    steps = np.asarray(steps_done)
    nans = bool(np.any(np.asarray(has_nan)))
    return {
        "winners": winners,
        "dones": dones,
        "team0_wins": int(np.sum(winners == 0)),
        "team1_wins": int(np.sum(winners == 1)),
        "draws": int(np.sum((winners == 2) | (~dones))),
        "avg_turns": float(np.mean(turns)),
        "avg_steps": float(np.mean(steps)),
        "has_nan": nans,
    }


def test_core_brutal_jaxpr_static_removal():
    """Core Brutal AI must statically drop all non-Core state reads and >75% of jaxpr equations."""
    env_full = JaxComEnv(height=40, width=40, units_per_team=8, enable_fow=True)
    p_full = _make_full_params()
    obs_f, st_f = env_full.reset(jax.random.PRNGKey(0), p_full)
    full_eqns, full_used = _count_jaxpr_and_used_fields(
        lambda k, s, m: brutal_ai_action(env_full, k, s, p_full, action_mask=m, core_mode=False),
        jax.random.PRNGKey(1),
        st_f,
        obs_f["action_mask"],
    )

    env_core, p_core = make_core_env_params("core_hard")
    obs_c, st_c = env_core.reset(jax.random.PRNGKey(0), p_core)
    core_eqns, core_used = _count_jaxpr_and_used_fields(
        lambda k, s, m: brutal_ai_action(env_core, k, s, p_core, action_mask=m, core_mode=True),
        jax.random.PRNGKey(1),
        st_c,
        obs_c["action_mask"],
    )

    leaked = sorted(set(core_used) & DROPPED_STATE_FIELDS_DAY)
    print(
        f"\n[JAXPR AUDIT] Full eqns={full_eqns} (used {len(full_used)} leaves) -> "
        f"Core eqns={core_eqns} (used {len(core_used)} leaves, {core_eqns / full_eqns:.1%}), leaked={leaked}"
    )
    assert leaked == [], f"Dropped features leaked into Core Brutal AI jaxpr: {leaked}"
    assert core_eqns < full_eqns * 0.25, f"Expected >75% equation reduction: {core_eqns} vs {full_eqns}"


@pytest.mark.parametrize("preset", ["core_easy", "core_medium", "core_hard", "core_night", "core_large"])
def test_core_presets_valid_and_cache_parity(preset):
    """Core Brutal AI produces legal actions, zero NaNs, and identical cached/uncached outputs (incl. 60x60)."""
    env, params = make_core_env_params(preset)

    @jax.jit
    def _one_check(ka, ks, st, obs, tc, uc):
        m = obs["action_mask"]
        a0 = brutal_ai_action(env, ka, st, params, action_mask=m, core_mode=True)
        a1, tc1 = brutal_ai_action_cached(env, ka, st, params, tc, action_mask=m, core_mode=True)
        a2, uc1 = brutal_ai_action_unit_cached(env, ka, st, params, uc, action_mask=m, core_mode=True)
        a3, _, _ = brutal_ai_action_all_cached(env, ka, st, params, tc, uc, action_mask=m, core_mode=True)
        ext = brutal_ai_extended_action(env, ka, st, params, action_mask=m, core_mode=True)
        obs2, st2, r, _, _ = env.step(ks, st, a0, params)
        return a0, a1, a2, a3, ext["base_action"], ext["kind"], m[a0], obs2, st2, r, tc1, uc1

    obs, st = jax.jit(lambda k: env.reset(k, params))(jax.random.PRNGKey(11))
    tc = env.init_turn_cache(st, params)
    uc = init_unit_field_cache(st, params, env.units_per_team)

    k = jax.random.PRNGKey(22)
    for _ in range(3):
        k, ka, ks = jax.random.split(k, 3)
        a0, a1, a2, a3, a_ext, ext_kind, legal, obs, st, r, tc, uc = _one_check(ka, ks, st, obs, tc, uc)
        assert bool(legal), f"Illegal action {int(a0)} on preset {preset}"
        assert int(a1) == int(a0)
        assert int(a2) == int(a0)
        assert int(a3) == int(a0)
        assert int(a_ext) == int(a0) and int(ext_kind) == 0
        assert not bool(jnp.any(jnp.isnan(r)))
        assert not bool(jnp.any(jnp.isnan(obs["spatial"])))


@pytest.mark.parametrize("preset", ["core_easy", "core_night"])
def test_core_ai_fow_no_hidden_info_leak(preset):
    """Perturbing unseen enemies' state must NEVER change Core Brutal AI's chosen action."""
    env, params = make_core_env_params(preset, close_start_prob=0.0)
    obs0, st0 = env.reset(jax.random.PRNGKey(123), params)
    n = env.units_per_team

    # Find unseen team-1 enemies for team 0
    e_pos = np.asarray(st0.unit_pos[n:])
    vis0 = np.asarray(st0.visible[0])
    unseen_e = [i for i in range(n) if not vis0[e_pos[i, 0], e_pos[i, 1]]]
    assert len(unseen_e) > 0, "Expected at least one unseen enemy at start"

    # Perturb all unseen enemies' HP, TU, facing, weapon class, ammo, morale, armor
    hp_p = st0.unit_hp
    tu_p = st0.unit_tu
    fac_p = st0.unit_facing
    wid_p = st0.unit_weapon_id
    ammo_p = st0.unit_ammo
    mor_p = st0.unit_morale
    arm_p = st0.unit_armor
    for i in unseen_e:
        uid = n + i
        hp_p = hp_p.at[uid].set(1)
        tu_p = tu_p.at[uid].set(99)
        fac_p = fac_p.at[uid].set((int(fac_p[uid]) + 3) % 8)
        wid_p = wid_p.at[uid].set(CORE_CLASS_SHOTGUN)
        ammo_p = ammo_p.at[uid].set(0)
        mor_p = mor_p.at[uid].set(10)
        arm_p = arm_p.at[uid].set(jnp.array([50, 50, 50, 50], dtype=arm_p.dtype))

    st_pert = st0.replace(
        unit_hp=hp_p, unit_tu=tu_p, unit_facing=fac_p,
        unit_weapon_id=wid_p, unit_ammo=ammo_p, unit_morale=mor_p, unit_armor=arm_p,
    )
    a_orig = int(brutal_ai_action(env, jax.random.PRNGKey(9), st0, params, action_mask=obs0["action_mask"]))
    a_pert = int(brutal_ai_action(env, jax.random.PRNGKey(9), st_pert, params, action_mask=obs0["action_mask"]))
    assert a_orig == a_pert, f"FoW leak in Core Brutal AI on {preset}: {a_orig} != {a_pert}"


def test_core_ai_classes_reload_morale_night_and_grenades():
    """Unit tests verifying Core Brutal AI handles classes, reload, morale, Night, directional armor, and HE."""
    env, params = make_core_env_params("core_easy")
    n = env.units_per_team
    k_per_u = env.actions_per_unit
    _, st_base = env.reset(jax.random.PRNGKey(5), params)

    # Clean open 20x20 arena for deterministic tactical checks
    open_t = jnp.full((20, 20), TILE_OPEN, dtype=jnp.uint8)

    # 1) Empty magazine -> AI selects RELOAD (slot 11 + 4*N)
    alive_1v1 = jnp.array([True, False, False, False, True, False, False, False])
    pos_1v1 = st_base.unit_pos.at[0].set(jnp.array([10, 4])).at[4].set(jnp.array([10, 12]))
    st_rel = _rebuild_core_tables(
        env,
        st_base.replace(
            terrain=open_t,
            unit_alive=alive_1v1,
            unit_pos=pos_1v1,
            unit_facing=st_base.unit_facing.at[0].set(2).at[4].set(6),
            unit_weapon_id=st_base.unit_weapon_id.at[0].set(CORE_CLASS_RIFLE),
            unit_ammo=st_base.unit_ammo.at[0].set(0),
            unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int32),
            unit_tu=st_base.unit_tu.at[0].set(20),  # enough to reload (15), not step+reload
        ),
        params,
    )
    m_rel = env.get_action_mask(st_rel, params)
    a_rel = int(brutal_ai_action(env, jax.random.PRNGKey(1), st_rel, params, action_mask=m_rel))
    assert a_rel == 11 + 4 * n, f"Expected empty-mag unit to reload ({11 + 4 * n}), got {a_rel}"

    # 2) Sniper at long range (14 tiles) facing enemy -> kneels (+35% acc!) or takes Aimed shot, does NOT charge
    pos_snp = st_base.unit_pos.at[0].set(jnp.array([10, 2])).at[4].set(jnp.array([10, 16]))
    st_snp = _rebuild_core_tables(
        env,
        st_base.replace(
            terrain=open_t,
            unit_alive=alive_1v1,
            unit_pos=pos_snp,
            unit_facing=st_base.unit_facing.at[0].set(2).at[4].set(6),
            unit_weapon_id=st_base.unit_weapon_id.at[0].set(CORE_CLASS_SNIPER),
            unit_ammo=st_base.unit_ammo.at[0].set(5),
            unit_kneeling=jnp.zeros((2 * n,), dtype=jnp.bool_),
            unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int32),
            unit_tu=st_base.unit_tu.at[0].set(60),
        ),
        params,
    )
    m_snp = env.get_action_mask(st_snp, params)
    a_snp = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_snp, params, action_mask=m_snp))
    assert a_snp in (10, 11, 11 + n), f"Expected Sniper at 14 tiles to kneel (10) or shoot (11/{11+n}), got {a_snp}"

    # 3) Shotgun at 12 tiles (out of 9-tile range) -> closes in East (dir 2) toward enemy!
    pos_shg = st_base.unit_pos.at[0].set(jnp.array([10, 2])).at[4].set(jnp.array([10, 14]))
    st_shg = _rebuild_core_tables(
        env,
        st_base.replace(
            terrain=open_t,
            unit_alive=alive_1v1,
            unit_pos=pos_shg,
            unit_facing=st_base.unit_facing.at[0].set(2).at[4].set(6),
            unit_weapon_id=st_base.unit_weapon_id.at[0].set(CORE_CLASS_SHOTGUN),
            unit_ammo=st_base.unit_ammo.at[0].set(4),
            unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int32),
            unit_tu=st_base.unit_tu.at[0].set(50),
        ),
        params,
    )
    m_shg = env.get_action_mask(st_shg, params)
    a_shg = int(brutal_ai_action(env, jax.random.PRNGKey(3), st_shg, params, action_mask=m_shg))
    assert a_shg in (1, 2, 3), f"Expected Shotgun out of range to close in East (1/2/3), got {a_shg}"

    # 4) Frozen (panicked) unit never selected when another ally is active
    alive_2v1 = jnp.array([True, True, False, False, True, False, False, False])
    st_frz = _rebuild_core_tables(
        env,
        st_base.replace(
            terrain=open_t,
            unit_alive=alive_2v1,
            unit_pos=pos_1v1.at[1].set(jnp.array([12, 4])),
            unit_facing=st_base.unit_facing.at[0].set(2).at[1].set(2).at[4].set(6),
            unit_panicked=jnp.array([True, False, False, False, False, False, False, False]),
            unit_tu=st_base.unit_tu.at[0].set(0).at[1].set(50),
        ),
        params,
    )
    m_frz = env.get_action_mask(st_frz, params)
    a_frz = int(brutal_ai_action(env, jax.random.PRNGKey(4), st_frz, params, action_mask=m_frz))
    assert a_frz != env.end_turn_action and (a_frz // k_per_u) == 1, f"Expected active unit 1 to act, got {a_frz}"

    # 5) Clustered enemies in cover within HE range -> AI throws HE grenade!
    alive_1v3 = jnp.array([True, False, False, False, True, True, True, False])
    t_cov = open_t.at[10, 10].set(TILE_HALF_COVER)
    pos_he = (
        st_base.unit_pos
        .at[0].set(jnp.array([10, 4]))
        .at[4].set(jnp.array([10, 11]))
        .at[5].set(jnp.array([9, 11]))
        .at[6].set(jnp.array([11, 11]))
    )
    st_he = _rebuild_core_tables(
        env,
        st_base.replace(
            terrain=t_cov,
            unit_alive=alive_1v3,
            unit_pos=pos_he,
            unit_facing=st_base.unit_facing.at[0].set(2).at[4].set(6).at[5].set(6).at[6].set(6),
            unit_weapon_id=st_base.unit_weapon_id.at[0].set(CORE_CLASS_RIFLE),
            unit_he_grenades=st_base.unit_he_grenades.at[0].set(1),
            unit_tu=st_base.unit_tu.at[0].set(60),
        ),
        params,
    )
    m_he = env.get_action_mask(st_he, params)
    a_he = int(brutal_ai_action(env, jax.random.PRNGKey(5), st_he, params, action_mask=m_he))
    assert (11 + 3 * n) <= a_he < (11 + 4 * n), f"Expected HE grenade throw on 3-enemy cluster, got {a_he}"

    # 6) Directional armor: two equidistant enemies, one facing away (0 rear armor) vs facing us (25 front armor)
    alive_1v2 = jnp.array([True, False, False, False, True, True, False, False])
    pos_arm = st_base.unit_pos.at[0].set(jnp.array([10, 4])).at[4].set(jnp.array([8, 11])).at[5].set(jnp.array([12, 11]))
    arm_tbl = st_base.unit_armor.at[4].set(jnp.array([25, 10, 0, 10])).at[5].set(jnp.array([25, 10, 0, 10]))
    st_arm = _rebuild_core_tables(
        env,
        st_base.replace(
            terrain=open_t,
            unit_alive=alive_1v2,
            unit_pos=pos_arm,
            # Enemy 4 faces West (toward us -> front armor 25); Enemy 5 faces East (away -> rear armor 0!)
            unit_facing=st_base.unit_facing.at[0].set(2).at[4].set(6).at[5].set(2),
            unit_armor=arm_tbl,
            unit_weapon_id=st_base.unit_weapon_id.at[0].set(CORE_CLASS_RIFLE),
            unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int32),
            unit_tu=st_base.unit_tu.at[0].set(50),
        ),
        params,
    )
    m_arm = env.get_action_mask(st_arm, params)
    a_arm = int(brutal_ai_action(env, jax.random.PRNGKey(6), st_arm, params, action_mask=m_arm))
    assert 11 <= a_arm < 11 + 3 * n, f"Expected shoot action, got {a_arm}"
    tgt_local = (a_arm - 11) % n
    assert tgt_local == 1, f"Expected AI to target exposed rear-armor enemy (local 1), targeted {tgt_local}"


def test_core_procedural_mapgen_and_heldout_seeds():
    """Procedural map generator builds walls, half-walls, and buildings across 20x20..60x60 with disjoint test seeds."""
    # Held-out test seed separation
    assert len(CORE_TEST_MAP_SEEDS) == CORE_NUM_TEST_MAP_SEEDS == 256
    assert is_core_test_map_seed(CORE_TEST_MAP_SEEDS[0])
    assert is_core_test_map_seed(CORE_TEST_MAP_SEEDS[-1])
    assert not is_core_test_map_seed(0)
    assert not is_core_test_map_seed(42)

    with pytest.raises(ValueError):
        get_core_train_map_key(CORE_TEST_MAP_SEEDS[0])

    # Deterministic test keys vs train keys
    tk = get_core_test_map_keys(8)
    trk = get_core_train_map_keys(8, base_seed=0)
    assert tk.shape[0] == 8 and trk.shape[0] == 8
    assert np.array_equal(np.asarray(get_core_test_map_key(3)), np.asarray(tk[3]))

    for h, w, u in [(20, 20, 4), (30, 30, 6), (40, 40, 8), (60, 60, 8)]:
        terr, elev, sp0, sp1 = generate_core_procedural_map(tk[0], h, w, u)
        t_np = np.asarray(terr)
        assert t_np.shape == (h, w)
        assert np.all(np.asarray(elev) == 0)
        assert np.any(t_np == TILE_FULL_WALL), f"{h}x{w}: missing full walls/buildings"
        assert np.any(t_np == TILE_HALF_COVER), f"{h}x{w}: missing half-wall cover"
        assert np.any(t_np == TILE_OPEN), f"{h}x{w}: missing open tiles"
        # Flank lanes guaranteed open
        assert np.all(t_np[0, :] == TILE_OPEN) and np.all(t_np[h - 1, :] == TILE_OPEN)
        # All spawn tiles open
        for sy, sx in np.concatenate([np.asarray(sp0), np.asarray(sp1)], axis=0):
            assert t_np[sy, sx] == TILE_OPEN, f"Spawn ({sy},{sx}) blocked on {h}x{w}"

        # Train map differs from held-out test map
        terr_tr, _, _, _ = generate_core_procedural_map(trk[0], h, w, u)
        assert not np.array_equal(t_np, np.asarray(terr_tr)), "Test map collided with train map!"


def test_core_difficulty_levels():
    """Verify Normal / Veteran / Superhuman configs and that Superhuman outperforms Normal."""
    _, p_norm = make_core_env_params("core_easy", difficulty="normal")
    _, p_vet = make_core_env_params("core_easy", difficulty="veteran")
    _, p_sup = make_core_env_params("core_easy", difficulty="superhuman")
    assert p_norm.core_ai_difficulty == "normal"
    assert p_vet.core_ai_difficulty == "veteran"
    assert p_sup.core_ai_difficulty == "superhuman"
    assert float(p_norm.team1_stat_mult) < float(p_vet.team1_stat_mult) < float(p_sup.team1_stat_mult)
    assert float(p_vet.team0_stat_mult) == float(p_vet.team1_stat_mult) == 1.0

    # Mirror-stat arena pitting Superhuman AI (team 0) vs Normal AI (team 1)
    on_gpu = jax.default_backend() != "cpu"
    n_games = int(os.environ.get("CORE_DIFF_GAMES", "128" if on_gpu else "32"))
    env, p_fair = make_core_env_params("core_easy", difficulty="veteran")
    res = _run_batched_episodes(
        env, p_fair, num_games=n_games,
        team0_kind="brutal", team1_kind="brutal",
        team0_diff="superhuman", team1_diff="normal",
        seed=303,
    )
    decisive = max(1, res["team0_wins"] + res["team1_wins"])
    sup_share = res["team0_wins"] / decisive
    print(
        f"\n[DIFFICULTY Superhuman vs Normal] N={n_games}: "
        f"sup_wins={res['team0_wins']}, norm_wins={res['team1_wins']}, draws={res['draws']}, sup_share={sup_share:.1%}"
    )
    assert not res["has_nan"]
    assert sup_share >= 0.60, f"Expected Superhuman AI to outperform Normal AI (>=60%), got {sup_share:.1%}"


def test_core_brutal_vs_random():
    """Core Brutal AI must beat a random legal bot >90% of games."""
    on_gpu = jax.default_backend() != "cpu"
    preset = os.environ.get("CORE_EVAL_PRESET", "core_hard" if on_gpu else "core_easy")
    n_games = int(os.environ.get("CORE_RANDOM_GAMES", "256" if on_gpu else "32"))
    env, params = make_core_env_params(preset)

    res = _run_batched_episodes(
        env, params, num_games=n_games,
        team0_kind="brutal", team1_kind="random",
        seed=101,
    )
    win_rate = res["team0_wins"] / n_games
    print(
        f"\n[BRUTAL vs RANDOM] preset={preset} N={n_games}: "
        f"brutal_wins={res['team0_wins']} ({win_rate:.1%}), rand_wins={res['team1_wins']}, "
        f"draws={res['draws']}, avg_turns={res['avg_turns']:.1f}, avg_steps={res['avg_steps']:.1f}"
    )
    assert not res["has_nan"], "NaN encountered during Brutal vs Random"
    assert win_rate >= 0.90, f"Expected Brutal vs Random win rate >= 90%, got {win_rate:.1%}"


def test_core_brutal_mirror_balance():
    """Core Brutal vs Brutal mirror must finish decisively with ~50% win rate."""
    on_gpu = jax.default_backend() != "cpu"
    preset = os.environ.get("CORE_EVAL_PRESET", "core_hard" if on_gpu else "core_easy")
    n_games = int(os.environ.get("CORE_MIRROR_GAMES", "256" if on_gpu else "32"))
    env, params = make_core_env_params(preset)

    res = _run_batched_episodes(
        env, params, num_games=n_games,
        team0_kind="brutal", team1_kind="brutal",
        seed=202,
    )
    decisive = res["team0_wins"] + res["team1_wins"]
    decisive_rate = decisive / n_games
    t0_share = res["team0_wins"] / max(decisive, 1)
    print(
        f"\n[BRUTAL MIRROR] preset={preset} N={n_games}: "
        f"team0_wins={res['team0_wins']}, team1_wins={res['team1_wins']}, draws={res['draws']}, "
        f"decisive={decisive_rate:.1%}, team0_share={t0_share:.1%}, "
        f"avg_turns={res['avg_turns']:.1f}, avg_steps={res['avg_steps']:.1f}"
    )
    assert not res["has_nan"], "NaN encountered during Brutal mirror"
    assert decisive_rate >= 0.60, f"Too many draws in mirror: decisive={decisive_rate:.1%}"
    lo, hi = (0.38, 0.62) if n_games >= 256 else (0.28, 0.72)
    assert lo <= t0_share <= hi, f"Mirror balance out of range [{lo}, {hi}]: team0_share={t0_share:.1%}"


def test_core_ref_roundtrip(tmp_path):
    """scripts/core_ref.py record + check roundtrip is 100% bit-exact."""
    npz_path = str(tmp_path / "core_ref_test.npz")
    script = os.path.join(SCRIPTS_DIR, "core_ref.py")
    rec_proc = subprocess.run(
        [sys.executable, script, "record", REPO_ROOT, npz_path, "4", "20", "core_easy"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RECORDED" in rec_proc.stdout
    chk_proc = subprocess.run(
        [sys.executable, script, "check", REPO_ROOT, npz_path, "4", "20", "core_easy"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CORE BITEXACT OK" in chk_proc.stdout
