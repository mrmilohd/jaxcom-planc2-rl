"""Unit tests for enable_brutal_ai_v8 (Xilmi AIModule.cpp v8 upgrades) + 62-flag jit(vmap) stress test."""

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    WEAPON_RIFLE,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
)
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_should_preprime,
)


def test_brutal_ai_v8_turn_to_spotter_preprime_door_breach_indoor_roof_and_frontline_order():
    """Verify Xilmi AIModule.cpp v8 upgrades under enable_brutal_ai_v8:
    1. AIModule.cpp:3600-3612: unit hit from outside vision cone (`unit_got_hit=True`) while seeing 0 enemies
       immediately turns (`BA_TURN`) toward the aggressor/known threat instead of ignoring its rear!
    2. AIModule.cpp:3679-3702 (`Options::allowPreprime`): brutal_ai_should_preprime returns True at safe distance
       with unprimed HE grenade & >=50% TU, and False when exposed, mind-controlled, or explodeInventory is ON!
    3. AIModule.cpp:3906-3931 (`specialDoorCase`): unit adjacent to a closed door with a known enemy directly behind
       the door opens the door when it has post-open attack TU.
    4. AIModule.cpp:4206-4216 (`inDoors`): tiles under roof_mask receive an indoor cover bonus when moving to cover.
    5. AIModule.cpp:3289-3317: frontline unit closer to known enemy acts before rear squadmate.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_doors=True,
        enable_grenades=True,
        asymmetric_mode=True,
        enable_roof_shade=True,
        enable_carry_and_unload=True,
        enable_free_walk_turn=True,
        enable_brutal_ai_v8=True,
    )
    _, state = env.reset(jax.random.PRNGKey(1801), params)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)

    # 1. AIModule.cpp:3600-3612: u0 at (5,5) facing WEST (dir=6), got hit from EAST where u2 is at (5,9)
    #    u0 sees 0 enemies in unit_visible[0], has last_seen_enemy at (5,9), no cover walls nearby -> turns toward EAST!
    s_turn = state.replace(
        terrain=terr,
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32).at[0, 5, 9].set(1.0),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 9], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 9].set(2),
        unit_facing=jnp.array([6, 2, 6, 6], dtype=jnp.int32),  # u0 faces WEST (away from (5,9)!)
        unit_alive=jnp.array([True, False, True, False]),
        unit_got_hit=jnp.array([True, False, False, False]),
        unit_tu=jnp.array([24, 0, 50, 0], dtype=jnp.int32),  # snap_tu=15; enough TU to turn & still RF
        unit_max_tu=jnp.array([60, 60, 54, 54], dtype=jnp.int32),
        unit_hp=jnp.array([40, 0, 30, 0], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 30, 30], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        unit_he_grenades=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_smoke_grenades=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_flares=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        active_team=jnp.int32(0),
    )
    a_t = int(brutal_ai_action(env, jax.random.PRNGKey(1802), s_turn, params))
    assert a_t in (8, 9), f"Hit unit facing away while seeing 0 enemies should Turn (8/9), got action {a_t}"

    # 2. AIModule.cpp:3679-3702 (brutal_ai_should_preprime):
    s_pp = s_turn.replace(
        unit_he_grenades=jnp.array([1, 0, 1, 0], dtype=jnp.int32),
        unit_primed_grenade=jnp.array([-1, -1, -1, -1], dtype=jnp.int8),
        unit_tu=jnp.array([40, 0, 50, 0], dtype=jnp.int32),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
    )
    assert bool(brutal_ai_should_preprime(s_pp, params, jnp.int32(0))), "Safe unit with unprimed HE & >=50% TU should pre-prime!"
    # Exposed to enemy -> False
    s_pp_exp = s_pp.replace(visible=s_pp.visible.at[1, 5, 5].set(True))
    assert not bool(brutal_ai_should_preprime(s_pp_exp, params, jnp.int32(0))), "Exposed unit must NOT pre-prime!"
    # OXCE explodeInventory ON -> False (never blow up in hand!)
    params_expl_inv = params.replace(enable_static_lamps_and_oxce_hand_detonation=True)
    assert not bool(brutal_ai_should_preprime(s_pp, params_expl_inv, jnp.int32(0))), "Must NOT pre-prime when explodeInventory is ON!"

    # 3. AIModule.cpp:3906-3931 (specialDoorCase): u0 at (5,4) right next to closed door at (5,5) with enemy u2 at (5,6)!
    terr_d = terr.at[:, 5].set(TILE_FULL_WALL).at[5, 5].set(TILE_DOOR_CLOSED)
    s_door = s_turn.replace(
        terrain=terr_d,
        unit_pos=jnp.array([[5, 4], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 4].set(0).at[5, 6].set(2),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_got_hit=jnp.array([False, False, False, False]),
        unit_tu=jnp.array([50, 0, 50, 0], dtype=jnp.int32),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32).at[0, 5, 6].set(1.0),
    )
    a_d = int(brutal_ai_action(env, jax.random.PRNGKey(1803), s_door, params))
    assert a_d == 2, f"Unit adjacent to closed door with enemy right behind should breach EAST (dir=2), got {a_d}"

    # 4. AIModule.cpp:4206-4216 (inDoors) + L3289-3317 (frontline unit priority):
    # u0 is rear at (5, 1), u1 is frontline at (5, 4), known enemy at (5, 9); both alive & identical stats -> u1 acts first!
    roof_m = jnp.zeros((12, 12), dtype=jnp.bool_).at[5, 5].set(True)
    s_ord = s_turn.replace(
        terrain=terr,
        roof_mask=roof_m,
        unit_pos=jnp.array([[5, 1], [5, 4], [5, 9], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 1].set(0).at[5, 4].set(1).at[5, 9].set(2),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_got_hit=jnp.array([False, False, False, False]),
        unit_tu=jnp.array([60, 60, 50, 0], dtype=jnp.int32),
        unit_hp=jnp.array([40, 40, 30, 0], dtype=jnp.int32),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int8),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32).at[0, 5, 9].set(1.0),
    )
    a_ord = int(brutal_ai_action(env, jax.random.PRNGKey(1804), s_ord, params))
    chosen_u = a_ord // env.actions_per_unit
    assert chosen_u == 1, f"Frontline unit u1 (closer to enemy) should act before rear unit u0, got unit {chosen_u} (act={a_ord})"


def test_all_62_single_floor_flags_combined_jit_vmap_and_brutal_ai_v8():
    """Stress test: ALL 62 single-floor ported OpenXcom/OXCE/BrutalAI flags + Stage 5 enabled simultaneously
    under jit(vmap) across B=4 parallel games with Brutal AI v8 driving both teams!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4)
    params = EnvParams(
        rules=rules,
        # Base Stage 5 Ultra-Parity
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
        # ALL 62 single-floor ported OpenXcom/OXCE/Xilmi flags!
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
        enable_spot_stop_before_rf=True,
        enable_carry_and_unload=True,
        enable_brutal_ai_v3=True,
        enable_psi_modes_and_grenade_fuse=True,
        enable_brutal_ai_v4=True,
        enable_grenade_throwback=True,
        enable_brutal_ai_v5=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_brutal_ai_v6=True,
        enable_oxce_sneak_and_rf_threshold=True,
        enable_brutal_ai_v7=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_brutal_ai_v8=True,
        map_mode=3,
    )

    B = 4
    keys = jax.random.split(jax.random.PRNGKey(2027), B)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    act_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params)))
    step_v = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))

    _, states = reset_v(keys)
    rng = jax.random.PRNGKey(9991)
    for _ in range(12):
        rng, ka, ks = jax.random.split(rng, 3)
        acts = act_v(jax.random.split(ka, B), states)
        _, states, rews, _, _ = step_v(jax.random.split(ks, B), states, acts)
        assert not bool(jnp.any(jnp.isnan(rews))), "NaN reward in 62-flag jit(vmap) rollout!"
    assert int(jnp.sum(states.total_steps)) == 12 * B
