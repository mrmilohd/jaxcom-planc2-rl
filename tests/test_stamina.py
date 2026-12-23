"""Unit, OpenXcom-oracle, FoW, and CPU smoke tests for JaxCom-Core v4 Stamina (`core_v4_stamina`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_stamina import (
    move_energy_cost,
    recover_turn_energy,
)
from jaxcom.state import BODYPART_TORSO


def _oxc_recover_energy(energy: int, max_energy: int, max_tu: int, torso_wounds: int, is_out: bool) -> int:
    """Pure-Python OpenXcom oracle (SupSuper_OpenXcom BattleUnit.cpp:3136-3150)."""
    if is_out:
        return energy
    en_rec = max_tu // 3
    en_rec -= (energy * (torso_wounds * 10)) // 100
    return max(0, min(max_energy, energy + en_rec))


def test_default_flag_off_and_preset():
    _, p_hard = make_core_env_params("core_hard")
    _, p_stam = make_core_env_params("core_v4_stamina")
    assert p_hard.core_stamina is False
    assert p_stam.core_stamina is True


def test_move_energy_cost_oracle():
    assert int(move_energy_cost(4)) == 2
    assert int(move_energy_cost(6)) == 3
    assert int(move_energy_cost(5)) == 2


def test_mask_and_step_energy_spend():
    env, params = make_core_env_params("core_v4_stamina", height=20, width=20, units_per_team=4, map_gen="buildings")
    obs, state = env.reset(jax.random.PRNGKey(0), params)
    assert obs["entities"].shape == (8, 21)

    # Place unit 0 in an open 3x3 patch so all 8 directions are walkable
    cy, cx = 10, 10
    terrain = state.terrain.at[cy - 1 : cy + 2, cx - 1 : cx + 2].set(jnp.uint8(0))
    walk_adj = state.core_walk_adj.at[cy, cx].set(jnp.uint8(0xFF))
    # Clear unit_grid and place unit 0 at (cy, cx)
    ugrid = jnp.full_like(state.unit_grid, jnp.int8(-1))
    ugrid = ugrid.at[cy, cx].set(jnp.int8(0))
    upos = state.unit_pos.at[0].set(jnp.array([cy, cx], dtype=jnp.int32))
    # Move other units away from the 3x3 patch
    for i in range(1, 8):
        upos = upos.at[i].set(jnp.array([1, i], dtype=jnp.int32))
        ugrid = ugrid.at[1, i].set(jnp.int8(i))

    st = state.replace(terrain=terrain, core_walk_adj=walk_adj, unit_grid=ugrid, unit_pos=upos)

    # Energy = 2: orthogonal (0,2,4,6) legal, diagonal (1,3,5,7) blocked
    st_e2 = st.replace(unit_energy=st.unit_energy.at[0].set(jnp.int32(2)))
    m_e2 = np.asarray(env.get_action_mask(st_e2, params))[:10]
    assert all(m_e2[d] for d in (0, 2, 4, 6))
    assert not any(m_e2[d] for d in (1, 3, 5, 7))
    assert m_e2[8] and m_e2[9]  # turns still legal

    # Energy = 1: all 8 moves blocked, turns still legal
    st_e1 = st.replace(unit_energy=st.unit_energy.at[0].set(jnp.int32(1)))
    m_e1 = np.asarray(env.get_action_mask(st_e1, params))[:10]
    assert not any(m_e1[:8])
    assert m_e1[8] and m_e1[9]

    # Step orthogonal move (dir=0): -2 energy
    st_e10 = st.replace(unit_energy=st.unit_energy.at[0].set(jnp.int32(10)))
    _, st_after_ortho, _, _, _ = env.step(jax.random.PRNGKey(1), st_e10, jnp.int32(0), params)
    assert int(st_after_ortho.unit_energy[0]) == 8

    # Step diagonal move (dir=1): -3 energy
    _, st_after_diag, _, _, _ = env.step(jax.random.PRNGKey(2), st_e10, jnp.int32(1), params)
    assert int(st_after_diag.unit_energy[0]) == 7

    # Step turn (local_a=8): 0 energy cost
    _, st_after_turn, _, _, _ = env.step(jax.random.PRNGKey(3), st_e10, jnp.int32(8), params)
    assert int(st_after_turn.unit_energy[0]) == 10


def test_turn_energy_recovery_oracle():
    env, params = make_core_env_params("core_v4_stamina", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(7), params)

    # Team 0 units: [0]=normal low energy, [1]=near max clamp, [2]=unconscious, [3]=dead
    e_init = jnp.array([10, 55, 10, 10, 10, 10, 10, 10], dtype=jnp.int32)
    unc = jnp.array([False, False, True, False, False, False, False, False], dtype=jnp.bool_)
    alive = jnp.array([True, True, True, False, True, True, True, True], dtype=jnp.bool_)
    st = state.replace(unit_energy=e_init, unit_unconscious=unc, unit_alive=alive)

    st_rec = recover_turn_energy(st, jnp.int32(0))
    for i in range(4):
        exp = _oxc_recover_energy(
            int(e_init[i]),
            int(st.unit_max_energy[i]),
            int(st.unit_max_tu[i]),
            torso_wounds=0,
            is_out=bool((not alive[i]) or unc[i]),
        )
        assert int(st_rec.unit_energy[i]) == exp, f"unit {i}: got {int(st_rec.unit_energy[i])}, exp {exp}"
    # Team 1 untouched
    assert np.array_equal(np.asarray(st_rec.unit_energy[4:]), np.asarray(e_init[4:]))

    # With torso wounds (BattleUnit.cpp:3148): ENRecovery -= (energy * torso_w * 10) // 100
    bw = jnp.zeros((8, 6), dtype=jnp.int32).at[0, BODYPART_TORSO].set(jnp.int32(3))
    st_bw = st.replace(unit_energy=jnp.full((8,), 40, dtype=jnp.int32), unit_body_wounds=bw)
    st_bw_rec = recover_turn_energy(st_bw, jnp.int32(0))
    exp0 = _oxc_recover_energy(40, int(st_bw.unit_max_energy[0]), int(st_bw.unit_max_tu[0]), torso_wounds=3, is_out=False)
    assert int(st_bw_rec.unit_energy[0]) == exp0


def test_obs_channel_fow_no_leak():
    env, params = make_core_env_params("core_v4_stamina", height=20, width=20, units_per_team=4, map_gen="buildings")
    obs, state = env.reset(jax.random.PRNGKey(11), params)
    # Force all enemies unseen for team 0
    st = state.replace(visible=jnp.zeros_like(state.visible))
    obs_h = env.get_obs(st, params)
    assert obs_h["entities"].shape == (8, 21)
    # Unseen enemies must be strictly 0 across all 21 channels including energy_frac
    assert float(jnp.max(jnp.abs(obs_h["entities"][4:]))) == 0.0
    # Allies show energy_frac == 1.0 at reset
    assert np.allclose(np.asarray(obs_h["entities"][:4, 20]), 1.0)


def test_cpu_smoke_rollout():
    env, params = make_core_env_params("core_v4_stamina", height=20, width=20, units_per_team=4, map_gen="buildings")
    B = 4
    reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

    obs, st = reset(jax.random.split(jax.random.PRNGKey(42), B), params)
    min_e = 60
    for t in range(40):
        ks = jax.random.split(jax.random.PRNGKey(100 + t), B)
        mask = obs["action_mask"]
        acts = jax.vmap(lambda k, m: jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32))(ks, mask)
        obs, st, rew, done, _ = step(ks, st, acts, params)
        assert not bool(jnp.any(jnp.isnan(rew)))
        assert bool(jnp.all(st.unit_energy >= 0))
        assert bool(jnp.all(st.unit_energy <= st.unit_max_energy))
        min_e = min(min_e, int(jnp.min(st.unit_energy)))
    assert min_e < 60, "Expected movement to consume energy during smoke rollout"
