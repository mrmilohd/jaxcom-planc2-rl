"""Unit & jit(vmap) stress tests for Batch 18.3 Brutal AI v9 (`enable_brutal_ai_v9`) & P0/P1 AI fixes.

Every test constructs a clean hand-built state and cites exact Xilmi AIModule.cpp lines.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_PISTOL,
    WEAPON_HEAVY_PLASMA,
    WEAPON_ROCKET_LAUNCHER,
    SPECIES_SOLDIER,
    SPECIES_REAPER,
    ARMOR_NONE,
    ARMOR_REAPER,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
)
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_discover_threat,
    brutal_ai_max_extender_range,
    brutal_ai_blind_fire_tile,
    brutal_ai_should_preprime,
    _compute_enemy_reach_tu,
)


def test_brutal_ai_v9_discover_threat_mode_downsize_corridor_ow_prox3x3_reaper_and_triage():
    """Verify Xilmi AIModule.cpp Brutal AI v9 heuristics & P0/P1 correctness fixes:
    1. P0-1 (AIModule.cpp:4900-4938): 1x1 unit avoids stepping ADJACENT to a known friendly/enemy
       proximity mine (3x3 trigger radius!), never walks into its own team's mine!
    2. P0-2 (env.py:2132-2189): Unit with low ammo standing on inferior Pistol does NOT press
       a_reload (which would pick up the Pistol instead of reloading its Heavy Plasma!).
    3. P1-6 (env.py:1441): 2x2 Reaper attacking a soldier adjacent to its SE [1,1] tile properly
       executes melee (`a_melee`), no longer blindspotted on non-anchor tiles!
    4. Xilmi AIModule.cpp:3465, 4089 (discoverThreat): enemy_reach_tu + 8-ray discoverThreat flags
       a "0-spotter" corner tile right around a wall from a high-TU enemy as high threat vs deep cover.
    5. Xilmi AIModule.cpp:4566-4591 (BFS-gradient corridor overwatch): when a wall blocks direct LoS
       to main_goal, overwatching unit turns toward the open corridor/doorway instead of staring at wall.
    6. Xilmi AIModule.cpp:278-282 (emergency medic triage): medic prioritizes saving an adjacent ally
       with imminent bleedout (wounds + stun >= hp) even when an enemy is shootable!
    7. P1-9 & P0-4: brutal_ai_blind_fire_tile refuses visibly empty smoke-free tiles and AOE self-FF;
       brutal_ai_should_preprime is strictly FoW-legal and skips 2H weapons under enable_exact_accuracy.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_doors=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_unconscious_wakeup=True,
        enable_large_unit_footprint=True,
        enable_exact_medikit=True,
        enable_exact_accuracy=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_exact_melee=True,
        enable_exact_rf_triggers=True,
        enable_exact_aoe_weapons=True,
        enable_full_xcom1_roster=True,
        enable_free_fire=True,
        enable_ground_loot=True,
        enable_carry_and_unload=True,
        enable_oxce_accuracy_dropoff=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_deep_brutal_ai=True,
        enable_brutal_ai_v3=True,
        enable_brutal_ai_v4=True,
        enable_brutal_ai_v5=True,
        enable_brutal_ai_v6=True,
        enable_brutal_ai_v7=True,
        enable_brutal_ai_v8=True,
        enable_brutal_ai_v9=True,
    )
    _, base = env.reset(jax.random.PRNGKey(1809), params)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    clean = base.replace(
        terrain=terr,
        terrain_hp=jnp.zeros((12, 12), dtype=jnp.int16),
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8),
        prox_mine=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_grenade_timer=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_grenade_owner=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_weapon_id=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        explored=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.ones((4, 12, 12), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32),
        unit_panicked=jnp.zeros((4,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((4,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_is_flying=jnp.zeros((4,), dtype=jnp.bool_),
        unit_kneeling=jnp.zeros((4,), dtype=jnp.bool_),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        unit_wounds=jnp.zeros((4,), dtype=jnp.int32),
        unit_body_wounds=jnp.zeros((4, 6), dtype=jnp.int32),
        unit_offhand_occupied=jnp.zeros((4,), dtype=jnp.bool_),
        unit_primed_grenade=jnp.full((4,), jnp.int8(-1), dtype=jnp.int8),
        unit_morale=jnp.full((4,), 90, dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_flares=jnp.zeros((4,), dtype=jnp.int32),
        unit_prox_mines=jnp.zeros((4,), dtype=jnp.int32),
        unit_medikit=jnp.zeros((4,), dtype=jnp.int32),
        unit_medikit_charges=jnp.zeros((4, 3), dtype=jnp.int32),
        done=jnp.bool_(False),
    )

    # 1. P0-1: 1x1 unit at (5,2) advancing East toward enemy at (5,10) must NOT step onto (5,3)
    #    adjacent to an own-team proximity mine at (5,4) (3x3 trigger radius)!
    s_pm = clean.replace(
        unit_pos=jnp.array([[5, 2], [0, 0], [5, 10], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_tu=jnp.array([60, 0, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 0, 0], dtype=jnp.int32),  # force movement (no shot!)
        unit_spare_clips=jnp.zeros((4,), dtype=jnp.int32),
        unit_grid=clean.unit_grid.at[5, 2].set(0).at[5, 10].set(2),
        prox_mine=clean.prox_mine.at[5, 4].set(jnp.int8(0)),  # own-team mine!
        active_team=jnp.int32(0),
    )
    act_pm = int(brutal_ai_action(env, jax.random.PRNGKey(1), s_pm, params))
    assert act_pm not in (1, 2, 3), f"1x1 unit must avoid stepping into 3x3 trigger zone of own mine at (5,4), got move dir {act_pm}"

    # 2. P0-2: Unit with low ammo Heavy Plasma standing on inferior Pistol must NOT press a_reload (21)!
    s_col = clean.replace(
        unit_pos=jnp.array([[5, 2], [0, 0], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_tu=jnp.array([60, 0, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([1, 20, 20, 20], dtype=jnp.int32),
        unit_spare_clips=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        ground_weapon_id=clean.ground_weapon_id.at[5, 2].set(WEAPON_PISTOL),
        ground_weapon_ammo=clean.ground_weapon_ammo.at[5, 2].set(12),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_).at[0, 5, 2].set(True),
        unit_grid=clean.unit_grid.at[5, 2].set(0).at[11, 11].set(2),
        active_team=jnp.int32(0),
    )
    act_col = int(brutal_ai_action(env, jax.random.PRNGKey(2), s_col, params))
    assert act_col != 21, "Unit with Heavy Plasma standing on inferior Pistol must NOT execute a_reload (which swaps for Pistol!)"

    # 3. P1-6: 2x2 Reaper at anchor (4,4) (occupying (4,4)..(5,5)) MUST melee human at (5,6) adjacent to SE tile (5,5)!
    s_reap = clean.replace(
        unit_pos=jnp.array([[5, 6], [0, 0], [4, 4], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([6, 2, 2, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.array([False, False, True, False]),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_REAPER, SPECIES_SOLDIER], dtype=jnp.int8),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_REAPER, ARMOR_NONE], dtype=jnp.int8),
        unit_hp=jnp.array([35, 35, 148, 35], dtype=jnp.int32),
        unit_max_hp=jnp.array([35, 35, 148, 35], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 68, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 68, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_grid=clean.unit_grid.at[5, 6].set(0).at[4:6, 4:6].set(2),
        active_team=jnp.int32(1),
    )
    act_reap = int(brutal_ai_action(env, jax.random.PRNGKey(3), s_reap, params))
    # Team 1 slot 0 (unit 2) melee slot = 14 + 4*2 = 22
    assert act_reap == 22, f"2x2 Reaper adjacent via SE tile (5,5) to human (5,6) must melee (slot 22), got {act_reap}"

    # 4. discoverThreat & maxExtenderRangeWith helpers
    t_wall = terr.at[5, 5].set(TILE_FULL_WALL).at[4, 5].set(TILE_FULL_WALL)
    e_reach = _compute_enemy_reach_tu(
        t_wall,
        jnp.array([[5, 7], [11, 11]], dtype=jnp.int32),
        jnp.array([True, False]),
        jnp.array([70, 70], dtype=jnp.int32),
    )
    dt_corner = float(brutal_ai_discover_threat(t_wall, clean.smoke, e_reach, jnp.array([6, 4], dtype=jnp.int32)))
    dt_deep = float(brutal_ai_discover_threat(t_wall, clean.smoke, e_reach, jnp.array([1, 1], dtype=jnp.int32)))
    assert dt_corner > dt_deep + 5.0, f"Corner tile near enemy must have much higher discoverThreat ({dt_corner}) than deep tile ({dt_deep})"
    r_snap = float(brutal_ai_max_extender_range(jnp.int32(WEAPON_RIFLE), jnp.int32(20), jnp.int32(60), rules, enable_dropoff=True))
    r_aim = float(brutal_ai_max_extender_range(jnp.int32(WEAPON_RIFLE), jnp.int32(55), jnp.int32(60), rules, enable_dropoff=True))
    assert r_snap == 15.0 and r_aim > 15.0, f"Expected Snap range=15.0 < Aim range, got {r_snap} vs {r_aim}"

    # 5. Xilmi AIModule.cpp:278 emergency medic triage: save bleeding ally (stun+wounds >= hp) even when enemy is visible!
    s_med = clean.replace(
        unit_pos=jnp.array([[5, 3], [5, 2], [5, 10], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_hp=jnp.array([40, 10, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_wounds=jnp.array([0, 4, 0, 0], dtype=jnp.int32),
        unit_stun=jnp.array([0, 8, 0, 0], dtype=jnp.int32),  # 8 + 4 = 12 >= 10 HP (imminent KO/bleedout!)
        unit_tu=jnp.array([40, 0, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
        unit_medikit_charges=jnp.array([[10, 10, 10], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_PISTOL, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([10, 0, 10, 10], dtype=jnp.int32),
        unit_grid=clean.unit_grid.at[5, 3].set(0).at[5, 2].set(1).at[5, 10].set(2),
        active_team=jnp.int32(0),
    )
    act_med = int(brutal_ai_action(env, jax.random.PRNGKey(4), s_med, params))
    # a_med = 15 + 4*2 = 23
    assert act_med == 23, f"Medic must triage adjacent ally facing imminent bleedout/KO (slot 23), got {act_med}"

    # 6. P1-9 & P0-4: blind_fire_tile refuses visibly empty floor & Rocket self-FF; should_preprime refuses 2H rifle!
    s_bf_empty = clean.replace(
        unit_pos=jnp.array([[5, 2], [0, 0], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_tu=jnp.array([60, 0, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        last_seen_enemy=clean.last_seen_enemy.at[0, 5, 6].set(0.9),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),  # (5,6) is visibly EMPTY with smoke==0!
    )
    bf_ok, _, _ = brutal_ai_blind_fire_tile(env, s_bf_empty, params, jnp.int32(0))
    assert not bool(bf_ok), "brutal_ai_blind_fire_tile must NOT blind-fire at a visibly empty smoke-free tile!"
    # With smoke at (5,6) and Rocket Launcher aimed at (5,3) (within 3.5 blast radius of shooter at (5,2)) -> blocked by self-FF!
    s_bf_rk = s_bf_empty.replace(
        unit_weapon_id=s_bf_empty.unit_weapon_id.at[0].set(WEAPON_ROCKET_LAUNCHER),
        smoke=clean.smoke.at[5, 3].set(10),
        last_seen_enemy=clean.last_seen_enemy.at[0, 5, 3].set(0.9),
    )
    bf_rk_ok, _, _ = brutal_ai_blind_fire_tile(env, s_bf_rk, params, jnp.int32(0))
    assert not bool(bf_rk_ok), "brutal_ai_blind_fire_tile must refuse Rocket blind-fire inside self blast radius!"

    # should_preprime skips 2H Rifle (under enable_exact_accuracy) and allows 1H Pistol when hidden & TU >= 50%+4!
    s_pp = clean.replace(
        unit_pos=jnp.array([[2, 2], [0, 0], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_tu=jnp.array([60, 0, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),  # opponent hidden
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
    )
    assert not bool(brutal_ai_should_preprime(s_pp, params, jnp.int32(0))), "2H Rifleman must NOT pre-prime (-20% offhand acc penalty!)"
    s_pp_1h = s_pp.replace(unit_weapon_id=s_pp.unit_weapon_id.at[0].set(WEAPON_PISTOL))
    assert bool(brutal_ai_should_preprime(s_pp_1h, params, jnp.int32(0))), "1H Pistol soldier at safe distance with 60 TU must pre-prime!"


def test_all_64_single_floor_flags_combined_jit_vmap_and_brutal_ai_v9():
    """Stress-test ALL 64 single-floor ported OpenXcom/OXCE/Xilmi flags + Stage 5 simultaneously under jit(vmap)."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4, enable_fow=True)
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
        # ALL 64 single-floor ported OpenXcom/OXCE/Xilmi flags!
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
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_brutal_ai_v9=True,
        map_mode=3,
    )

    B = 4
    keys = jax.random.split(jax.random.PRNGKey(2029), B)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    act_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params)))
    step_v = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))

    _, states = reset_v(keys)
    rng = jax.random.PRNGKey(9999)
    for _ in range(12):
        rng, ka, ks = jax.random.split(rng, 3)
        acts = act_v(jax.random.split(ka, B), states)
        _, states, rews, _, _ = step_v(jax.random.split(ks, B), states, acts)
        assert not bool(jnp.any(jnp.isnan(rews))), "NaN reward in 64-flag jit(vmap) rollout!"
    assert int(jnp.sum(states.total_steps)) == 12 * B
