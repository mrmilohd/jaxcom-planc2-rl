"""Tests for JaxCom-Core v4 Stun, Unconsciousness & Wake-up (`core_v4_stun`)."""

from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jaxcom.core_config import CORE_ENTITY_FEATURES, load_core_rules, make_core_env_params
from jaxcom.mechanics.core_stun import (
    apply_blast_stun,
    apply_bullet_stun,
    apply_turn_stun,
    apply_turn_stun_np,
)
from jaxcom.state import EnvParams, TILE_FULL_WALL, TILE_OPEN


def _make_small_core(core_stun: bool = True, **extra):
    env, params = make_core_env_params("core_easy")
    params = params.replace(core_stun=core_stun, **extra)
    obs, state = env.reset(jax.random.PRNGKey(42), params)
    return env, params, obs, state


def test_default_off_and_obs_channels():
    _, p_hard = make_core_env_params("core_hard")
    _, p_exact = make_core_env_params("core_exact")
    _, p_stun = make_core_env_params("core_v4_stun")
    assert EnvParams(rules=load_core_rules()).core_stun is False
    assert p_hard.core_stun is False
    assert p_exact.core_stun is False
    assert p_stun.core_stun is True

    env_off, p_off, obs_off, _ = _make_small_core(core_stun=False)
    env_on, p_on, obs_on, _ = _make_small_core(core_stun=True)
    assert obs_off["entities"].shape[-1] == CORE_ENTITY_FEATURES
    assert obs_on["entities"].shape[-1] == CORE_ENTITY_FEATURES + 2
    assert obs_on["priv_entities"].shape[-1] == CORE_ENTITY_FEATURES + 2


def test_bullet_incidental_stun_range_and_ko():
    _, params, _, state = _make_small_core(core_stun=True)
    tgt = jnp.int32(4)

    # Xilmi OXCE RuleDamageType.cpp:35,230,330: round(RNG(0, net_dmg) * 0.25) = (RNG(0, net_dmg) + 2) // 4
    # net_dmg == 1 -> stun_add == 0 always; net_dmg == 3 -> stun_add in {0, 1}
    for s in range(16):
        st = state.replace(rng=jax.random.PRNGKey(s), unit_stun=jnp.zeros_like(state.unit_stun))
        out1 = apply_bullet_stun(st, params, tgt, jnp.int32(0), jnp.int32(1), jnp.bool_(True))
        assert int(out1.unit_stun[tgt]) == 0
        out3 = apply_bullet_stun(st, params, tgt, jnp.int32(0), jnp.int32(3), jnp.bool_(True))
        assert int(out3.unit_stun[tgt]) in (0, 1)
        assert bool(out3.unit_alive[tgt]) is True
        assert bool(out3.unit_unconscious[tgt]) is False

    # net_dmg == 20 -> stun_add in [0, 5], empirically covers full range
    seen = set()
    for s in range(64):
        st = state.replace(rng=jax.random.PRNGKey(100 + s), unit_stun=jnp.zeros_like(state.unit_stun))
        out = apply_bullet_stun(st, params, tgt, jnp.int32(0), jnp.int32(20), jnp.bool_(True))
        v = int(out.unit_stun[tgt])
        assert 0 <= v <= 5
        seen.add(v)
    assert seen == {0, 1, 2, 3, 4, 5}

    # Miss or 0 damage -> no stun
    out_miss = apply_bullet_stun(state, params, tgt, jnp.int32(0), jnp.int32(20), jnp.bool_(False))
    assert int(out_miss.unit_stun[tgt]) == 0

    # Knockout when existing stun + incidental stun >= hp
    ty, tx = int(state.unit_pos[tgt, 0]), int(state.unit_pos[tgt, 1])
    st_ko = state.replace(
        unit_hp=state.unit_hp.at[tgt].set(10),
        unit_stun=state.unit_stun.at[tgt].set(10),
    )
    out_ko = apply_bullet_stun(st_ko, params, tgt, jnp.int32(0), jnp.int32(8), jnp.bool_(True))
    assert bool(out_ko.unit_alive[tgt]) is False
    assert bool(out_ko.unit_unconscious[tgt]) is True
    assert int(out_ko.unit_tu[tgt]) == 0
    assert int(out_ko.unit_grid[ty, tx]) == -1
    assert int(jnp.sum(out_ko.core_unit_vis_bits[tgt])) == 0


def test_blast_incidental_stun_and_ko():
    _, params, _, state = _make_small_core(core_stun=True)
    n_u = state.unit_hp.shape[0]
    u_in_blast = jnp.zeros((n_u,), dtype=jnp.bool_).at[4].set(True).at[5].set(True)
    net_dmg = jnp.zeros((n_u,), dtype=jnp.int32).at[4].set(16).at[5].set(12)
    st = state.replace(
        unit_hp=state.unit_hp.at[4].set(25).at[5].set(10),
        unit_stun=jnp.zeros((n_u,), dtype=jnp.int32).at[5].set(10),
    )
    out = apply_blast_stun(st, params, net_dmg, u_in_blast, jnp.int32(0))
    assert 0 <= int(out.unit_stun[4]) <= 4
    assert bool(out.unit_alive[4]) is True
    assert bool(out.unit_alive[5]) is False
    assert bool(out.unit_unconscious[5]) is True
    assert int(out.unit_stun[0]) == 0


def test_turn_recovery_and_wakeup_original_tile():
    _, params, _, state = _make_small_core(core_stun=True)
    u = 0  # team 0
    uy, ux = int(state.unit_pos[u, 0]), int(state.unit_pos[u, 1])
    # Knock u unconscious with stun == hp == 20, kneeling=True
    st = state.replace(
        unit_alive=state.unit_alive.at[u].set(False),
        unit_unconscious=state.unit_unconscious.at[u].set(True),
        unit_hp=state.unit_hp.at[u].set(20),
        unit_stun=state.unit_stun.at[u].set(20),
        unit_kneeling=state.unit_kneeling.at[u].set(True),
        unit_tu=state.unit_tu.at[u].set(0),
        unit_grid=state.unit_grid.at[uy, ux].set(-1),
        core_unit_vis_bits=state.core_unit_vis_bits.at[u].set(0),
    )
    # Turn switches to team 0 -> stun 20 -> 19 < 20 -> wakes up standing at (uy, ux)
    out = apply_turn_stun(st, params, jnp.int32(0))
    assert int(out.unit_stun[u]) == 19
    assert bool(out.unit_alive[u]) is True
    assert bool(out.unit_unconscious[u]) is False
    assert bool(out.unit_kneeling[u]) is False
    assert int(out.unit_pos[u, 0]) == uy and int(out.unit_pos[u, 1]) == ux
    assert int(out.unit_grid[uy, ux]) == u
    assert int(out.unit_tu[u]) == int(st.unit_max_tu[u])
    assert int(jnp.sum(out.core_unit_vis_bits[u])) > 0
    assert int(out.stats.unconscious_wakeups[0]) == 1


def test_wakeup_occupied_clockwise_and_two_units_no_collision():
    _, params, _, state = _make_small_core(core_stun=True)
    h, w = state.terrain.shape
    open_terr = jnp.full((h, w), TILE_OPEN, dtype=state.terrain.dtype)
    # Block North (9, 10) with a wall; put an alive unit (u=2) on (10, 10)
    open_terr = open_terr.at[9, 10].set(TILE_FULL_WALL)
    grid = jnp.full((h, w), -1, dtype=jnp.int8)
    pos = state.unit_pos
    pos = pos.at[0].set(jnp.array([10, 10], dtype=pos.dtype))
    pos = pos.at[1].set(jnp.array([10, 10], dtype=pos.dtype))
    pos = pos.at[2].set(jnp.array([10, 10], dtype=pos.dtype))
    grid = grid.at[10, 10].set(2)
    alive = jnp.zeros_like(state.unit_alive).at[2].set(True)
    unconc = jnp.zeros_like(state.unit_unconscious).at[0].set(True).at[1].set(True)
    hp = state.unit_hp.at[0].set(20).at[1].set(20)
    stun = jnp.zeros_like(state.unit_stun).at[0].set(10).at[1].set(10)

    st = state.replace(
        terrain=open_terr,
        unit_grid=grid,
        unit_pos=pos,
        unit_alive=alive,
        unit_unconscious=unconc,
        unit_hp=hp,
        unit_stun=stun,
    )
    out = apply_turn_stun(st, params, jnp.int32(0))
    # u=0: (10,10) occupied by 2, N(9,10) wall -> NE(9,11) diag corner-clipped (SavedBattleGame.cpp:2918) -> E(10,11)
    assert tuple(int(x) for x in out.unit_pos[0]) == (10, 11)
    # u=1: (10,10) occupied by 2, N(9,10) wall, NE(9,11) corner-clipped, E(10,11) taken by 0 -> SE(11,11)
    assert tuple(int(x) for x in out.unit_pos[1]) == (11, 11)
    assert int(out.unit_grid[10, 11]) == 0
    assert int(out.unit_grid[11, 11]) == 1
    assert int(out.unit_grid[10, 10]) == 2


def test_wakeup_completely_surrounded_stays_unconscious_and_dead_never_wakes():
    _, params, _, state = _make_small_core(core_stun=True)
    h, w = state.terrain.shape
    terr = jnp.full((h, w), TILE_FULL_WALL, dtype=state.terrain.dtype)
    # Only (0, 0) is open and occupied by u=2; u=0 is unconscious at (0, 0) -> no free neighbor
    terr = terr.at[0, 0].set(TILE_OPEN)
    grid = jnp.full((h, w), -1, dtype=jnp.int8).at[0, 0].set(2)
    pos = state.unit_pos.at[0].set(jnp.array([0, 0])).at[1].set(jnp.array([5, 5])).at[2].set(jnp.array([0, 0]))
    terr = terr.at[5, 5].set(TILE_OPEN)
    alive = jnp.zeros_like(state.unit_alive).at[2].set(True)
    # u=1 has hp=0 (dead) -> must NEVER wake even if unconc flag were set
    unconc = jnp.zeros_like(state.unit_unconscious).at[0].set(True).at[1].set(True)
    hp = state.unit_hp.at[0].set(20).at[1].set(0)
    stun = jnp.zeros_like(state.unit_stun).at[0].set(5).at[1].set(0)

    st = state.replace(
        terrain=terr,
        unit_grid=grid,
        unit_pos=pos,
        unit_alive=alive,
        unit_unconscious=unconc,
        unit_hp=hp,
        unit_stun=stun,
    )
    out = apply_turn_stun(st, params, jnp.int32(0))
    assert bool(out.unit_alive[0]) is False
    assert bool(out.unit_unconscious[0]) is True
    assert bool(out.unit_alive[1]) is False
    assert bool(out.unit_unconscious[1]) is True


def test_bleed_induced_ko_and_numpy_oracle_parity_vmap():
    _, params, _, base_state = _make_small_core(core_stun=True)
    h, w = base_state.terrain.shape
    n_u = base_state.unit_hp.shape[0]
    rng = np.random.default_rng(2026)

    states = []
    next_teams = []
    oracles = []

    for _ in range(32):
        terr = rng.choice([TILE_OPEN, TILE_FULL_WALL], size=(h, w), p=[0.75, 0.25]).astype(np.int32)
        pos = np.stack([rng.integers(0, h, size=n_u), rng.integers(0, w, size=n_u)], axis=-1).astype(np.int32)
        alive = rng.random(n_u) < 0.4
        unconc = (~alive) & (rng.random(n_u) < 0.6)
        hp = np.where(alive | unconc, rng.integers(1, 35, size=n_u), 0).astype(np.int32)
        stun = rng.integers(0, 40, size=n_u).astype(np.int32)
        kneel = rng.random(n_u) < 0.3
        tu = np.where(alive, rng.integers(0, 50, size=n_u), 0).astype(np.int32)
        grid = np.full((h, w), -1, dtype=np.int8)
        for u in range(n_u):
            if alive[u]:
                terr[pos[u, 0], pos[u, 1]] = TILE_OPEN
                if grid[pos[u, 0], pos[u, 1]] < 0:
                    grid[pos[u, 0], pos[u, 1]] = u
                else:
                    alive[u] = False
        nt = int(rng.integers(0, 2))

        st = base_state.replace(
            terrain=jnp.asarray(terr, dtype=base_state.terrain.dtype),
            unit_grid=jnp.asarray(grid, dtype=jnp.int8),
            unit_pos=jnp.asarray(pos, dtype=base_state.unit_pos.dtype),
            unit_alive=jnp.asarray(alive, dtype=jnp.bool_),
            unit_unconscious=jnp.asarray(unconc, dtype=jnp.bool_),
            unit_hp=jnp.asarray(hp, dtype=base_state.unit_hp.dtype),
            unit_stun=jnp.asarray(stun, dtype=base_state.unit_stun.dtype),
            unit_kneeling=jnp.asarray(kneel, dtype=jnp.bool_),
            unit_tu=jnp.asarray(tu, dtype=base_state.unit_tu.dtype),
        )
        states.append(st)
        next_teams.append(nt)
        oracles.append(
            apply_turn_stun_np(
                terr,
                grid,
                pos,
                np.asarray(base_state.unit_team),
                alive,
                unconc,
                np.asarray(base_state.unit_is_large),
                hp,
                stun,
                kneel,
                tu,
                np.asarray(base_state.unit_max_tu),
                nt,
            )
        )

    batch_state = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *states)
    batch_nt = jnp.array(next_teams, dtype=jnp.int32)
    batch_out = jax.jit(jax.vmap(lambda s, nt: apply_turn_stun(s, params, nt)))(batch_state, batch_nt)

    for i, ref in enumerate(oracles):
        np.testing.assert_array_equal(np.asarray(batch_out.unit_grid[i]), ref["unit_grid"])
        np.testing.assert_array_equal(np.asarray(batch_out.unit_pos[i]), ref["unit_pos"])
        np.testing.assert_array_equal(np.asarray(batch_out.unit_alive[i]), ref["unit_alive"])
        np.testing.assert_array_equal(np.asarray(batch_out.unit_unconscious[i]), ref["unit_unconscious"])
        np.testing.assert_array_equal(np.asarray(batch_out.unit_stun[i]), ref["unit_stun"])
        np.testing.assert_array_equal(np.asarray(batch_out.unit_kneeling[i]), ref["unit_kneeling"])
        np.testing.assert_array_equal(np.asarray(batch_out.unit_tu[i]), ref["unit_tu"])


def test_obs_no_fog_leak_and_cpu_smoke():
    env, params, _, state = _make_small_core(core_stun=True)
    # Give enemy unit 4 stun=15 & mark unseen
    st = state.replace(
        unit_stun=state.unit_stun.at[4].set(15),
        core_vis_bits=jnp.zeros_like(state.core_vis_bits),
        visible=jnp.zeros_like(state.visible),
    )
    obs = env.get_obs(st, params)
    # Enemy slots are rows 4..7 in entities; unseen enemies must be 0 in all channels incl. stun/unconc
    np.testing.assert_array_equal(np.asarray(obs["entities"][4:]), 0.0)
    # priv_entities still sees true stun_frac > 0 for enemy 4
    assert float(obs["priv_entities"][4, -2]) > 0.0

    # End-to-end CPU smoke on core_v4_stun (30 steps with random legal actions)
    env_h, params_h = make_core_env_params("core_v4_stun")
    obs_h, st_h = env_h.reset(jax.random.PRNGKey(7), params_h)
    step_fn = jax.jit(lambda k, s, a: env_h.step(k, s, a, params_h))
    rng = jax.random.PRNGKey(99)
    for _ in range(30):
        rng, k_a, k_s = jax.random.split(rng, 3)
        mask = np.asarray(obs_h["action_mask"])
        legal_idx = np.flatnonzero(mask)
        act = jnp.int32(legal_idx[int(jax.random.randint(k_a, (), 0, len(legal_idx)))])
        obs_h, st_h, rew, done, _ = step_fn(k_s, st_h, act)
        assert not bool(jnp.any(jnp.isnan(rew)))
        assert int(jnp.min(st_h.unit_tu)) >= 0
        assert int(jnp.min(st_h.unit_stun)) >= 0
