"""Tests for Core v4 Real OpenXcom Weapon Set (jaxcom/mechanics/core_weapons.py)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.core_config import (
    CORE_WPN_ACC_AIMED,
    CORE_WPN_ACC_SNAP,
    CORE_WPN_CLIP_SIZE,
    CORE_WPN_POWER,
    make_core_env_params,
)
from jaxcom.mechanics.core_weapons import (
    CORE_WEAPON_SET_CLASSIC,
    CORE_WEAPON_SET_XCOM1,
    XCOM1_WPN_ACC_AIMED,
    XCOM1_WPN_ACC_AUTO,
    XCOM1_WPN_ACC_SNAP,
    XCOM1_WPN_AUTO_SHOTS,
    XCOM1_WPN_CLIP_SIZE,
    XCOM1_WPN_DMG_TYPE,
    XCOM1_WPN_LASER_RIFLE,
    XCOM1_WPN_POWER,
    XCOM1_WPN_RIFLE,
    XCOM1_WPN_TU_AIMED,
    XCOM1_WPN_TU_AUTO,
    XCOM1_WPN_TU_SNAP,
)


def test_classic_weapon_set_is_default():
    """Existing presets default to core_weapon_set='classic' (Rifle/Sniper/Shotgun) unchanged."""
    for preset in ("core_easy", "core_medium", "core_hard", "core_night", "core_exact"):
        _, params = make_core_env_params(preset)
        assert params.core_weapon_set == CORE_WEAPON_SET_CLASSIC
        assert tuple(int(x) for x in params.rules.weapon_power[:3]) == CORE_WPN_POWER
        assert tuple(int(x) for x in params.rules.weapon_acc_snap[:3]) == CORE_WPN_ACC_SNAP
        assert tuple(int(x) for x in params.rules.weapon_acc_aimed[:3]) == CORE_WPN_ACC_AIMED
        assert tuple(int(x) for x in params.rules.weapon_clip_size[:3]) == CORE_WPN_CLIP_SIZE


def test_xcom1_weapon_stats_exact_from_items_rul():
    """Verify exact OpenXcom xcom1/items.rul stats for all 7 weapons in core_v4_weapons."""
    env, params = make_core_env_params("core_v4_weapons")
    assert params.core_weapon_set == CORE_WEAPON_SET_XCOM1
    r = params.rules
    n_w = len(XCOM1_WPN_POWER)
    assert tuple(int(x) for x in r.weapon_power[:n_w]) == XCOM1_WPN_POWER
    assert tuple(int(x) for x in r.weapon_damage_type[:n_w]) == XCOM1_WPN_DMG_TYPE
    assert tuple(int(x) for x in r.weapon_acc_snap[:n_w]) == XCOM1_WPN_ACC_SNAP
    assert tuple(int(x) for x in r.weapon_acc_aimed[:n_w]) == XCOM1_WPN_ACC_AIMED
    assert tuple(int(x) for x in r.weapon_acc_auto[:n_w]) == XCOM1_WPN_ACC_AUTO
    assert tuple(int(x) for x in r.weapon_tu_snap[:n_w]) == XCOM1_WPN_TU_SNAP
    assert tuple(int(x) for x in r.weapon_tu_aimed[:n_w]) == XCOM1_WPN_TU_AIMED
    assert tuple(int(x) for x in r.weapon_tu_auto[:n_w]) == XCOM1_WPN_TU_AUTO
    assert tuple(int(x) for x in r.weapon_auto_shots[:n_w]) == XCOM1_WPN_AUTO_SHOTS
    assert tuple(int(x) for x in r.weapon_clip_size[:n_w]) == XCOM1_WPN_CLIP_SIZE


def test_laser_rifle_infinite_ammo_and_no_reload():
    """Laser Rifle (clipSize=-1) never runs out of ammo and never offers reload action."""
    env, params = make_core_env_params(
        "core_v4_weapons",
        height=20,
        width=20,
        units_per_team=4,
        map_gen="buildings",
        squad_team0=(XCOM1_WPN_LASER_RIFLE, XCOM1_WPN_RIFLE, XCOM1_WPN_LASER_RIFLE, XCOM1_WPN_RIFLE),
        squad_team1=(XCOM1_WPN_LASER_RIFLE, XCOM1_WPN_RIFLE, XCOM1_WPN_LASER_RIFLE, XCOM1_WPN_RIFLE),
    )
    obs, state = env.reset(jax.random.PRNGKey(3), params)
    # Force unit 0 (Laser Rifle) ammo to 0 -> still cannot reload, still has_ammo in mask & obs ammo_frac == 1.0
    state0 = state.replace(unit_ammo=state.unit_ammo.at[0].set(jnp.int32(0)))
    mask = env.get_action_mask(state0, params)
    reload_idx = 11 + 4 * 4
    assert not bool(mask[reload_idx]), "Laser Rifle (clipSize=-1) must not offer reload"
    obs0 = env.get_obs(state0, params)
    assert float(obs0["entities"][0, 16]) == 1.0, "Laser Rifle ammo_frac must be 1.0"


def test_core_v4_weapons_cpu_smoke_and_jaxpr():
    """CPU smoke test on 40x40 core_v4_weapons + measure jaxpr equation delta vs core_hard."""
    from jaxcom.bots.core_brutal_ai import core_brutal_ai_action

    env, params_wpn = make_core_env_params("core_v4_weapons")
    _, params_hard = make_core_env_params("core_hard")

    _, state = env.reset(jax.random.PRNGKey(17), params_wpn)
    step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, params_wpn))
    ai_fn = jax.jit(lambda k, s: core_brutal_ai_action(env, k, s, params_wpn))

    rng = jax.random.PRNGKey(55)
    for _ in range(30):
        rng, k_ai, k_st = jax.random.split(rng, 3)
        act = ai_fn(k_ai, state)
        _, state, rew, done, _ = step_fn(k_st, state, act)
        assert not bool(jnp.any(jnp.isnan(rew)))
        if bool(done):
            break

    _, st_h = env.reset(jax.random.PRNGKey(17), params_hard)
    _, st_w = env.reset(jax.random.PRNGKey(17), params_wpn)
    k0 = jax.random.PRNGKey(0)
    eq_hard = len(jax.make_jaxpr(lambda k, s, a: env.step(k, s, a, params_hard))(k0, st_h, jnp.int32(0)).jaxpr.eqns)
    eq_wpn = len(jax.make_jaxpr(lambda k, s, a: env.step(k, s, a, params_wpn))(k0, st_w, jnp.int32(0)).jaxpr.eqns)
    print(f"JAXPR_EQNS core_hard={eq_hard} core_v4_weapons={eq_wpn} delta={eq_wpn - eq_hard:+d}")
    assert eq_wpn > 0


def test_laser_rifle_rf_and_brutal_ai_high_slot_weapons():
    """Laser Rifle with unit_ammo=0 still triggers RF, and Brutal AI handles xcom1 slots 3..6."""
    from jaxcom.bots.core_brutal_ai import core_brutal_ai_action
    from jaxcom.mechanics.core_weapons import (
        XCOM1_WPN_AUTO_CANNON,
        XCOM1_WPN_HEAVY_PLASMA,
        XCOM1_WPN_PLASMA_RIFLE,
    )
    from jaxcom.mechanics.reaction import check_reaction_fire

    env, params = make_core_env_params(
        "core_v4_weapons",
        height=20,
        width=20,
        units_per_team=4,
        map_gen="buildings",
        squad_team0=(XCOM1_WPN_LASER_RIFLE, XCOM1_WPN_PLASMA_RIFLE, XCOM1_WPN_HEAVY_PLASMA, XCOM1_WPN_AUTO_CANNON),
        squad_team1=(XCOM1_WPN_LASER_RIFLE, XCOM1_WPN_PLASMA_RIFLE, XCOM1_WPN_HEAVY_PLASMA, XCOM1_WPN_AUTO_CANNON),
    )
    _, st = env.reset(jax.random.PRNGKey(9), params)
    # Place team-0 unit 0 at (10, 5) facing East and team-1 Laser Rifle unit 4 at (10, 8) facing West with ammo=0
    terrain = jnp.zeros((20, 20), dtype=jnp.uint8)
    from jaxcom.mechanics.core_tables import precompute_core_los_bits, unit_fov_bits
    los_bits = precompute_core_los_bits(terrain)
    u_pos = st.unit_pos.at[0].set(jnp.array([10, 5], dtype=jnp.int32)).at[4].set(jnp.array([10, 8], dtype=jnp.int32))
    u_fac = st.unit_facing.at[0].set(jnp.int32(2)).at[4].set(jnp.int32(6))
    u_tu = st.unit_tu.at[0].set(jnp.int32(10)).at[4].set(jnp.int32(60))
    u_react = st.unit_reactions.at[0].set(jnp.int32(20)).at[4].set(jnp.int32(90))
    u_ammo = st.unit_ammo.at[4].set(jnp.int32(0))
    u_flats = u_pos[:, 0] * 20 + u_pos[:, 1]
    uvis_bits = unit_fov_bits(los_bits, u_flats, u_fac, st.unit_alive, 20, 20)
    st_rf = st.replace(
        terrain=terrain,
        core_los_bits=los_bits,
        core_unit_vis_bits=uvis_bits,
        unit_pos=u_pos,
        unit_facing=u_fac,
        unit_tu=u_tu,
        unit_reactions=u_react,
        unit_ammo=u_ammo,
    )
    st_after, _, _ = check_reaction_fire(st_rf, params, jnp.int32(0), geom=env.geom, act=jnp.bool_(True))
    assert int(st_after.unit_tu[4]) < 60, "Laser Rifle (clipSize=-1) with unit_ammo=0 must still fire RF"

    # Brutal AI must select a valid action on squads with weapon IDs 3..6
    act = core_brutal_ai_action(env, jax.random.PRNGKey(1), st, params)
    mask = env.get_action_mask(st, params)
    assert bool(mask[int(act)]), "Brutal AI must pick a legal action with xcom1 weapons 3..6"
