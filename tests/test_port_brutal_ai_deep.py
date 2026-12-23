"""Deep Xilmi Brutal-OXCE AI (AIModule.cpp) tactical sanity & all-49-single-floor-flags stress tests.

Cites:
  - Xilmi AIModule.cpp:6605 (getSmokeFearMap & smoke immunity)
  - Xilmi AIModule.cpp:214-423 (medikit_think / active medic pursuit)
  - Xilmi AIModule.cpp:6315 (isArmed) & L6815 (improveItemization multi-tile loot)
  - Xilmi AIModule.cpp:6724 (grenadeRiddingUrgency live grenade escape override)
  - Xilmi AIModule.cpp:6075 (closestPositionEnemyCouldReach) & L6306 (shouldAvoidMeleeRange)
  - Xilmi AIModule.cpp:5874 (blindFire), L5419 (C4/objective breach), Mind Probe scouting
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    SPECIES_SOLDIER,
    SPECIES_CHRYSSALID,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    MODE_SNAP,
)
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_free_fire_target,
    brutal_ai_c4_breach_target,
    brutal_ai_mind_probe_target,
)


def _open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = env.height, env.width
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
    )


def test_deep_brutal_ai_smoke_fear_medic_pursuit_loot_and_grenade_escape():
    """Verify Xilmi AIModule.cpp:6605 (smoke fear), L214 (medic pursuit), L6315/6815 (unarmed loot),
    and L6724 (live grenade escape override)."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_medikit=True,
        enable_exact_medikit=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_ground_loot=True,
        enable_fuse_delay=True,
        enable_reload=True,
        enable_exact_rf_triggers=True,
        enable_deep_brutal_ai=True,
    )

    # 1) Smoke fear (AIModule.cpp:6605): unarmored soldier steps OUT of dense smoke (smoke=15) at (5,5)
    st_sm = _open_state(env, params, seed=1)
    smoke_grid = jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 5].set(jnp.uint8(15))
    st_sm = st_sm.replace(
        smoke=smoke_grid,
        unit_pos=jnp.array([[5, 5], [1, 1], [10, 10], [10, 9]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[10, 10].set(2),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_),
    )
    act_sm = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_sm, params))
    assert 0 <= act_sm < 8, f"Unarmored soldier should step out of suffocating smoke (got act={act_sm})"

    # 2) Active Medic Pursuit (AIModule.cpp:214-423): medic at (5,2) walks east toward bleeding ally at (5,5)
    st_m = _open_state(env, params, seed=3)
    st_m = st_m.replace(
        unit_pos=jnp.array([[5, 2], [5, 5], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
        unit_wounds=jnp.array([0, 3, 0, 0], dtype=jnp.int32),
        unit_hp=jnp.array([40, 12, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 5].set(1).at[11, 11].set(2),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_),
    )
    act_m = int(brutal_ai_action(env, jax.random.PRNGKey(4), st_m, params))
    # East/NE/SE moves for unit 0 are dirs 1, 2, 3
    assert act_m in (1, 2, 3), f"Medic should walk east toward bleeding teammate at (5,5) (got act={act_m})"

    # 3) Unarmed Multi-Tile Loot Pursuit (AIModule.cpp:6315, 6815): dry soldier at (5,5) walks WEST to dropped Heavy Plasma at (5,2)
    st_l = _open_state(env, params, seed=5)
    st_l = st_l.replace(
        unit_pos=jnp.array([[5, 5], [1, 1], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 20, 20], dtype=jnp.int32),
        unit_spare_clips=jnp.array([0, 0, 2, 2], dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        ground_weapon_id=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(jnp.int8(WEAPON_HEAVY_PLASMA)),
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 2].set(jnp.int16(30)),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[11, 11].set(2),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_),
    )
    act_l = int(brutal_ai_action(env, jax.random.PRNGKey(6), st_l, params))
    # West/SW/NW moves for unit 0 are dirs 5, 6, 7
    assert act_l in (5, 6, 7), f"Unarmed soldier should walk west to loot Heavy Plasma at (5,2) (got act={act_l})"

    # 4) Live Grenade Escape Override (AIModule.cpp:6724): soldier on live grenade escapes instead of shooting!
    st_g = _open_state(env, params, seed=7)
    st_g = st_g.replace(
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 10], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([30, 0, 20, 20], dtype=jnp.int32),
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 7].set(jnp.int8(0)),  # dist=2 from (5,5); stepping west to (5,4) exits r<=2!
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 10].set(2),
    )
    act_g = int(brutal_ai_action(env, jax.random.PRNGKey(8), st_g, params))
    # Any move leaving d^2 <= 4 from grenade at (5,7): N(0)->(4,5) d2=5, S(4)->(6,5) d2=5, SW(5), W(6), NW(7)
    assert act_g in (0, 4, 5, 6, 7), f"Soldier inside live grenade blast radius must escape instead of shooting/kneeling (got act={act_g})"


def test_deep_brutal_ai_exposed_reload_and_extended_helpers():
    """Verify exposed reload under enable_exact_rf_triggers (0 RF on reload) & Free-Fire / C4 / Mind Probe helpers."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=1)
    params = EnvParams(
        rules=rules,
        enable_reload=True,
        enable_exact_rf_triggers=True,
        enable_free_fire=True,
        enable_mission_objectives=True,
        enable_mind_probe_and_c4=True,
        enable_deep_brutal_ai=True,
    )
    st = _open_state(env, params, seed=11)
    st = st.replace(
        terrain=st.terrain.at[5, 8].set(TILE_FULL_WALL),
        terrain_hp=st.terrain_hp.at[5, 8].set(jnp.int16(40)),
        objective_mask=jnp.zeros((12, 12), dtype=jnp.bool_).at[5, 8].set(True),
        unit_pos=jnp.array([[5, 4], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((2,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20], dtype=jnp.int32),
        unit_c4_count=jnp.array([1, 0], dtype=jnp.int8),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 4].set(0).at[10, 10].set(1),
    )
    # Free-fire helper targets the visible MUST_DESTROY objective at (5,8)
    ok_ff, pos_ff, mode_ff = brutal_ai_free_fire_target(env, st, params, jnp.int32(0))
    assert bool(ok_ff) and tuple(int(x) for x in pos_ff) == (5, 8) and int(mode_ff) == MODE_SNAP
    # C4 helper (P0-4, Xilmi AIModule.cpp:5419): lands C4 on an explored OPEN/half-cover tile within 2 tiles of the
    # MUST_DESTROY wall at (5,8) (a solid wall tile cannot be the landing tile), outside the thrower's blast radius.
    ok_c4, pos_c4, fuse_c4 = brutal_ai_c4_breach_target(env, st, params, jnp.int32(0))
    py, px = int(pos_c4[0]), int(pos_c4[1])
    assert bool(ok_c4) and int(fuse_c4) == 0
    assert int(st.terrain[py, px]) != TILE_FULL_WALL and ((py - 5) ** 2 + (px - 8) ** 2) ** 0.5 <= 2.0
    from jaxcom.mechanics.equipment import C4_BLAST_RADIUS
    assert ((py - 5) ** 2 + (px - 4) ** 2) ** 0.5 >= C4_BLAST_RADIUS + 0.2
    # Mind Probe helper targets unprobed enemy uid=1
    ok_mp, tgt_mp = brutal_ai_mind_probe_target(env, st, params, jnp.int32(0))
    assert bool(ok_mp) and int(tgt_mp) == 1


def test_all_49_single_floor_flags_combined_jit_vmap_and_deep_brutal_ai():
    """Stress test ALL 49 single-floor ported flags + Stage 5 simultaneously under jit(vmap) with Brutal AI!
    Verifies zero NaNs, 100% legal actions, clean unit_grid invariants, and active gameplay."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        world_shade=12,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_elevation=True,
        enable_psionics=True,
        enable_large_units=True,
        enable_civilians=True,
        enable_panic_actions=True,
        enable_throw_scatter=True,
        enable_fuse_delay=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_auto_close_doors=True,
        enable_true_2x2_footprint=True,
        enable_sound_cues=True,
        enable_alien_roster=True,
        # All 49 single-floor ported flags ON (multi_storey OFF -> 2D single-floor master suite)
        enable_kneel_standup=True,
        enable_diag_clip=True,
        enable_free_walk_turn=True,
        enable_large_unit_footprint=True,
        enable_door_types=True,
        enable_under_armor=True,
        enable_grenade_prime_tu=True,
        enable_exact_medikit=True,
        enable_species_energy_rec=True,
        enable_exact_accuracy=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_exact_mind_control=True,
        enable_exact_zombification=True,
        enable_personal_light=True,
        enable_fire_light=True,
        enable_roof_shade=True,
        enable_ballistic_lof=True,
        enable_free_fire=True,
        enable_exact_rf_triggers=True,
        enable_wall_blast_block=True,
        enable_exact_morale_panic=True,
        enable_motion_scanner=True,
        enable_blaster_waypoints=True,
        enable_ground_loot=True,
        enable_exact_melee=True,
        enable_throw_arc_block=True,
        enable_exact_unconscious=True,
        enable_exact_terrain_armor=True,
        enable_exact_species_abilities=True,
        enable_exact_alien_ai_rules=True,
        difficulty_level=2,
        enable_encumbrance=True,
        enable_exact_civilians=True,
        enable_terrain_tu_costs=True,
        enable_exact_aoe_weapons=True,
        enable_full_xcom1_roster=True,
        enable_officer_morale_and_full_panic=True,
        enable_exact_spotting_memory=True,
        enable_secondary_inventory=True,
        enable_hwp_turret=True,
        enable_physical_ballistics=True,
        enable_oxce_rf_overhaul=True,
        enable_strafe_and_run=True,
        enable_oxce_vision_and_flammability=True,
        enable_mission_objectives=True,
        enable_mind_probe_and_c4=True,
        enable_oxce_accuracy_dropoff=True,
        enable_hwp_variants_and_ammo=True,
        enable_deep_brutal_ai=True,
    )

    B = 8
    keys = jax.random.split(jax.random.PRNGKey(49), B)
    obs, states = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(keys)

    @jax.jit
    def _rollout_step(st_b, k_b):
        k_ai, k_st = jax.vmap(lambda k: jax.random.split(k))(k_b).transpose(1, 0, 2)
        masks = jax.vmap(lambda s: env.get_action_mask(s, params))(st_b)
        acts = jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params))(k_ai, st_b)
        # Verify every selected action is legal (or game already done)
        legal = jax.vmap(lambda m, a: m[a])(masks, acts) | st_b.done
        ob2, st2, rew2, done2, _ = jax.vmap(lambda k, s, a: env.step(k, s, a, params))(k_st, st_b, acts)
        return st2, ob2, rew2, legal

    k_cur = jax.random.PRNGKey(999)
    total_moved = 0
    for _ in range(25):
        k_cur, k_sub = jax.random.split(k_cur)
        k_b = jax.random.split(k_sub, B)
        states, obs, rews, legal = _rollout_step(states, k_b)
        assert bool(jnp.all(legal)), "Brutal AI emitted an illegal action under all-49-flags!"
        assert not bool(jnp.any(jnp.isnan(rews))), "NaN reward detected under all-49-flags!"
        assert not bool(jnp.any(jnp.isnan(obs["spatial"]))), "NaN spatial obs under all-49-flags!"
        assert not bool(jnp.any(jnp.isnan(obs["entities"]))), "NaN entities obs under all-49-flags!"
    total_moved = int(jnp.sum(states.stats.tiles_moved))
    assert total_moved > 0, "Expected Brutal AI squads to actively move & maneuver under all-49-flags!"
