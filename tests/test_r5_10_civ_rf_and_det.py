"""Bit-exact tests for R5.10: armed civilian RF optimization & detonate_primed_grenades."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.packed import pack_state
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.mechanics.explosives import detonate_primed_grenades


_RULES = load_openxcom_rules()


def test_armed_civ_rf_and_detonate_grenades_smoke_and_invariants():
    env = JaxComEnv(height=12, width=12, units_per_team=4, enable_fow=True)
    params = EnvParams(
        rules=_RULES,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_oxce_rf_overhaul=True,
        enable_oxce_sneak_and_rf_threshold=True,
        enable_civilians=True,
        enable_exact_civilians=True,
        enable_edge_walls=True,
        enable_large_unit_footprint=True,
        enable_fire_light=True,
        enable_personal_light=True,
        enable_oxce_vision_and_flammability=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_mind_probe_and_c4=True,
        enable_carry_and_unload=True,
        enable_grenade_throwback=True,
        enable_exact_aoe_weapons=True,
        enable_grenades=True,
        enable_psi_modes_and_grenade_fuse=True,
        world_shade=14,
    )
    B = 4
    _, st0 = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(jax.random.PRNGKey(5), B), params)

    # Set up civilians near actor 4 (Team 1 alien) in lanes 1 and 3, far in lanes 0 and 2
    civ_pos = np.asarray(st0.civ_pos).copy()
    civ_alive = np.asarray(st0.civ_alive).copy()
    unit_tu = np.asarray(st0.unit_tu).copy()
    a4_pos = np.asarray(st0.unit_pos[:, 4])
    # Clear terrain around actor 4 in lane 1 so civilian has clean LOS
    terrain = np.asarray(st0.terrain).copy()
    terrain[1, :, :] = 0
    civ_alive[:, :] = True
    civ_pos[0, :, :] = [0, 0]
    civ_pos[1, 0, :] = np.clip(a4_pos[1] + np.array([0, 2]), 0, 11)
    civ_pos[2, :, :] = [11, 11]
    civ_pos[3, 0, :] = np.clip(a4_pos[3] + np.array([1, 1]), 0, 11)
    # Give actor 4 low TU so civ_rf_sc (30.0) >= actor reaction_score
    unit_tu[:, 4] = 5

    st_rf = st0.replace(
        terrain=jnp.asarray(terrain),
        civ_pos=jnp.asarray(civ_pos),
        civ_alive=jnp.asarray(civ_alive),
        unit_tu=jnp.asarray(unit_tu),
    )
    actors = jnp.full((B,), 4, dtype=jnp.int32)
    out_rf, td, tk = jax.jit(jax.vmap(
        lambda s, a: (lambda r: (r[0].unpack(), r[1], r[2]))(check_reaction_fire(pack_state(s), params, a, geom=env.geom, act=jnp.bool_(True)))
    ))(st_rf, actors)
    assert out_rf.unit_hp.shape == st_rf.unit_hp.shape

    # Test detonate_primed_grenades with mixed act mask, hot ground grenades, in-hand fuse=0, and >0 fuses
    gt = np.asarray(st0.ground_grenade_timer).copy()
    go = np.asarray(st0.ground_grenade_owner).copy()
    pg = np.asarray(st0.unit_primed_grenade).copy()
    gt[0, 5, 5] = 0; go[0, 5, 5] = 0          # act=False: must NOT detonate!
    gt[1, 5, 5] = 0; go[1, 5, 5] = 0          # act=True: detonates!
    gt[1, 6, 6] = 2; go[1, 6, 6] = 1          # act=True: decrements 2 -> 1
    pg[2, 0] = 0                               # act=True: in-hand fuse=0 detonates!
    pg[3, 1] = 2                               # act=True: decrements 2 -> 1
    st_det = st0.replace(
        ground_grenade_timer=jnp.asarray(gt),
        ground_grenade_owner=jnp.asarray(go),
        unit_primed_grenade=jnp.asarray(pg),
    )
    act_m = jnp.array([False, True, True, True], dtype=jnp.bool_)
    st_out, rew = jax.jit(jax.vmap(
        lambda s, a: (lambda r: (r[0].unpack(), r[1]))(detonate_primed_grenades(pack_state(s), params, act=a))
    ))(st_det, act_m)
    # Lane 0 (act=False): hot grenade must NOT have detonated
    assert int(st_out.ground_grenade_timer[0, 5, 5]) == 0
    # Lane 1 (act=True): (5,5) detonated (-1), (6,6) decremented (2 -> 1)
    assert int(st_out.ground_grenade_timer[1, 5, 5]) == -1
    assert int(st_out.ground_grenade_timer[1, 6, 6]) == 1
    # Lane 2 (act=True): in-hand fuse=0 cleared (-1) and detonated
    assert int(st_out.unit_primed_grenade[2, 0]) == -1
    # Lane 3 (act=True): in-hand fuse=2 decremented -> 1
    assert int(st_out.unit_primed_grenade[3, 1]) == 1
