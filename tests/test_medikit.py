"""Unit, OpenXcom-oracle, FoW, and CPU smoke tests for JaxCom-Core v4 Medikit (`core_v4_medikit`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_medikit import medikit_slot
from jaxcom.state import BODYPART_TORSO


def _place_adjacent_medic_and_patient(state):
    """Place unit 0 (medic) at (10, 10) and unit 1 (patient) at (10, 11) in an open patch."""
    terrain = state.terrain.at[9:12, 9:13].set(jnp.uint8(0))
    ugrid = jnp.full_like(state.unit_grid, jnp.int8(-1))
    upos = state.unit_pos
    upos = upos.at[0].set(jnp.array([10, 10], dtype=jnp.int32))
    upos = upos.at[1].set(jnp.array([10, 11], dtype=jnp.int32))
    ugrid = ugrid.at[10, 10].set(jnp.int8(0)).at[10, 11].set(jnp.int8(1))
    for i in range(2, upos.shape[0]):
        upos = upos.at[i].set(jnp.array([1, i], dtype=jnp.int32))
        ugrid = ugrid.at[1, i].set(jnp.int8(i))
    return state.replace(terrain=terrain, unit_pos=upos, unit_grid=ugrid)


def test_default_flag_off_and_preset():
    env_h, p_hard = make_core_env_params("core_hard", height=20, width=20, units_per_team=4, map_gen="buildings")
    env_m, p_med = make_core_env_params("core_v4_medikit", height=20, width=20, units_per_team=4, map_gen="buildings")
    assert p_hard.core_medikit is False
    assert p_med.core_medikit is True

    obs_h, st_h = env_h.reset(jax.random.PRNGKey(0), p_hard)
    obs_m, st_m = env_m.reset(jax.random.PRNGKey(0), p_med)
    assert st_h.unit_medikit_charges is None
    assert st_h.unit_morale_restored is None
    assert obs_h["entities"].shape == (8, 20)
    assert st_m.unit_medikit_charges is not None and st_m.unit_medikit_charges.shape == (8, 3)
    assert np.all(np.asarray(st_m.unit_medikit_charges) == 10)
    assert obs_m["entities"].shape == (8, 23)


def test_no_self_heal_and_unwounded_blocked():
    env, params = make_core_env_params("core_v4_medikit", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(1), params)
    st = _place_adjacent_medic_and_patient(state)
    slot = medikit_slot(4)

    # Healthy adjacent ally, wounded SELF -> no self-heal (ActionMenuState.cpp:237-274)
    st_self = st.replace(unit_wounds=st.unit_wounds.at[0].set(3), unit_hp=st.unit_hp.at[0].set(10))
    mask = np.asarray(env.get_action_mask(st_self, params))
    assert not mask[slot], "Self-heal must be illegal"

    # Adjacent ally with lost HP ONLY (0 wounds, full morale, full energy, 0 stun) -> no free HP heal!
    st_hp = st.replace(unit_hp=st.unit_hp.at[1].set(10), unit_morale=st.unit_morale.at[1].set(100))
    mask_hp = np.asarray(env.get_action_mask(st_hp, params))
    assert not mask_hp[slot], "Unwounded ally with 100 morale and full energy must not be healable"


def test_heal_mode_oracle():
    env, params = make_core_env_params("core_v4_medikit", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(2), params)
    st = _place_adjacent_medic_and_patient(state)
    slot = medikit_slot(4)

    bw = jnp.zeros((8, 6), dtype=jnp.int32).at[1, BODYPART_TORSO].set(2)
    st_w = st.replace(
        unit_hp=st.unit_hp.at[1].set(15),
        unit_wounds=st.unit_wounds.at[1].set(2),
        unit_body_wounds=bw,
    )
    mask = np.asarray(env.get_action_mask(st_w, params))
    assert mask[slot]

    tu0 = int(st_w.unit_tu[0])
    _, st_after, _, _, _ = env.step(jax.random.PRNGKey(10), st_w, jnp.int32(slot), params)
    # BattleUnit.cpp:2350-2368: -1 wound, +3 HP, -1 heal charge, -10 TU
    assert int(st_after.unit_wounds[1]) == 1
    assert int(st_after.unit_body_wounds[1, BODYPART_TORSO]) == 1
    assert int(st_after.unit_hp[1]) == 18
    assert int(st_after.unit_medikit_charges[0, 0]) == 9
    assert int(st_after.unit_medikit_charges[0, 1]) == 10
    assert int(st_after.unit_medikit_charges[0, 2]) == 10
    assert int(st_after.unit_tu[0]) == tu0 - 10


def test_stimulant_mode_and_unconscious_revive_oracle():
    env, params = make_core_env_params("core_v4_medikit", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(3), params)
    st = _place_adjacent_medic_and_patient(state)
    slot = medikit_slot(4)

    # Stimulant on low-energy + stunned conscious ally
    st_s = st.replace(
        unit_energy=st.unit_energy.at[1].set(20),
        unit_stun=st.unit_stun.at[1].set(6),
    )
    _, st_after, _, _, _ = env.step(jax.random.PRNGKey(11), st_s, jnp.int32(slot), params)
    # BattleUnit.cpp:2388-2394: +10 energy, -4 stun, -1 stim charge
    assert int(st_after.unit_energy[1]) == 30
    assert int(st_after.unit_stun[1]) == 2
    assert int(st_after.unit_medikit_charges[0, 1]) == 9

    # Stimulant revives unconscious ally when new_stun < hp, setting woken unit TU=0 (MedikitState.cpp:286-288)
    st_unc = st.replace(
        unit_alive=st.unit_alive.at[1].set(False),
        unit_unconscious=st.unit_unconscious.at[1].set(True),
        unit_hp=st.unit_hp.at[1].set(20),
        unit_stun=st.unit_stun.at[1].set(22),  # 22 - 4 = 18 < 20 -> wakes up!
        unit_grid=st.unit_grid.at[10, 11].set(jnp.int8(-1)),
        unit_tu=st.unit_tu.at[1].set(50),
        core_unit_vis_bits=st.core_unit_vis_bits.at[1].set(jnp.uint32(0)),
    )
    assert bool(env.get_action_mask(st_unc, params)[slot])
    _, st_rev, _, _, _ = env.step(jax.random.PRNGKey(12), st_unc, jnp.int32(slot), params)
    assert bool(st_rev.unit_alive[1]) is True
    assert bool(st_rev.unit_unconscious[1]) is False
    assert int(st_rev.unit_stun[1]) == 18
    assert int(st_rev.unit_tu[1]) == 0
    assert int(jnp.sum(st_rev.core_unit_vis_bits[1] != 0)) > 0, "Revived ally FOV bitset must be refreshed"

    # Same-tile unconscious revival: medic stands ON unconscious body (ActionMenuState.cpp:244, SavedBattleGame.cpp:1541-1556)
    st_same = st_unc.replace(
        unit_pos=st_unc.unit_pos.at[1].set(jnp.array([10, 10], dtype=jnp.int32)),
    )
    assert bool(env.get_action_mask(st_same, params)[slot])
    _, st_rev_same, _, _, _ = env.step(jax.random.PRNGKey(14), st_same, jnp.int32(slot), params)
    assert bool(st_rev_same.unit_alive[1]) is True
    assert bool(st_rev_same.unit_unconscious[1]) is False
    # Must wake on a free adjacent open tile, not overwrite medic at (10, 10)
    assert tuple(int(v) for v in st_rev_same.unit_pos[0]) == (10, 10)
    p1 = tuple(int(v) for v in st_rev_same.unit_pos[1])
    assert p1 != (10, 10) and max(abs(p1[0] - 10), abs(p1[1] - 10)) == 1
    assert int(st_rev_same.unit_grid[10, 10]) == 0
    assert int(st_rev_same.unit_grid[p1[0], p1[1]]) == 1


def test_painkiller_mode_oracle():
    env, params = make_core_env_params("core_v4_medikit", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(4), params)
    st = _place_adjacent_medic_and_patient(state)
    slot = medikit_slot(4)

    # Lost 15 HP, morale=60, 0 wounds, full energy, 0 stun -> Painkiller restores +15 morale to 75
    max_hp1 = int(st.unit_max_hp[1])
    st_pk = st.replace(
        unit_hp=st.unit_hp.at[1].set(max_hp1 - 15),
        unit_morale=st.unit_morale.at[1].set(60),
    )
    assert bool(env.get_action_mask(st_pk, params)[slot])
    _, st_after, _, _, _ = env.step(jax.random.PRNGKey(13), st_pk, jnp.int32(slot), params)
    # BattleUnit.cpp:2373-2381
    assert int(st_after.unit_morale[1]) == 75
    assert int(st_after.unit_morale_restored[1]) == 15
    assert int(st_after.unit_medikit_charges[0, 2]) == 9
    # Second painkiller without further HP loss is blocked (lost_hp == morale_restored)
    assert not bool(env.get_action_mask(st_after, params)[slot])


def test_obs_fow_and_cpu_smoke():
    env, params = make_core_env_params("core_v4_medikit", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(5), params)
    st = state.replace(visible=jnp.zeros_like(state.visible))
    obs = env.get_obs(st, params)
    assert obs["entities"].shape == (8, 23)
    assert float(jnp.max(jnp.abs(obs["entities"][4:]))) == 0.0
    assert np.allclose(np.asarray(obs["entities"][:4, 20:23]), 1.0)

    # CPU smoke rollout B=4, 40 steps
    B = 4
    reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    obs, st = reset(jax.random.split(jax.random.PRNGKey(42), B), params)
    for t in range(40):
        ks = jax.random.split(jax.random.PRNGKey(300 + t), B)
        acts = jax.vmap(lambda k, m: jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32))(ks, obs["action_mask"])
        obs, st, rew, _, _ = step(ks, st, acts, params)
        assert not bool(jnp.any(jnp.isnan(rew)))
        assert bool(jnp.all(st.unit_medikit_charges >= 0))


def test_combined_stamina_wounds_medikit():
    """Verify stamina + wounds + medikit compose cleanly (obs channels, body wounds, energy restore)."""
    env, params = make_core_env_params("core_v4_medikit", height=20, width=20, units_per_team=4, map_gen="buildings")
    params = params.replace(core_stamina=True, core_wounds=True)
    obs, state = env.reset(jax.random.PRNGKey(7), params)
    # 20 base + 1 stamina + 1 wounds + 3 medikit = 25 entity features
    assert obs["entities"].shape == (8, 25)
    assert state.unit_body_wounds is not None and state.unit_medikit_charges is not None

    st = _place_adjacent_medic_and_patient(state)
    slot = medikit_slot(4)
    bw = jnp.zeros((8, 6), dtype=jnp.int32).at[1, BODYPART_TORSO].set(3)
    st = st.replace(
        unit_hp=st.unit_hp.at[1].set(12),
        unit_wounds=st.unit_wounds.at[1].set(3),
        unit_body_wounds=bw,
    )
    obs2, st2, _, _, _ = env.step(jax.random.PRNGKey(77), st, jnp.int32(slot), params)
    assert obs2["entities"].shape == (8, 25)
    assert int(st2.unit_wounds[1]) == 2
    assert int(st2.unit_body_wounds[1, BODYPART_TORSO]) == 2
    assert int(st2.unit_hp[1]) == 15
