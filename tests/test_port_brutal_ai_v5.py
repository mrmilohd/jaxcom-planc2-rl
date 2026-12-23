"""Tests for Brutal AI v5 (enable_brutal_ai_v5) & All-56-Single-Floor-Flags Combined jit(vmap) Stress Test.

Citations:
- Xilmi AIModule.cpp:4166-4220 (IAmMindControlled sabotage: seek hazards, leave Skyranger evac zone, disarm unload)
- Xilmi AIModule.cpp:4192-4204, 6800 (getCorpseTiles: avoid cover tiles with direct LoS to friendly corpse kill-zones)
- Xilmi AIModule.cpp:5589-5742 (brutalBlaster: BAM_MISSILE waypoint reachability & indirect ground-tile centroid search)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_BLASTER_LAUNCHER,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_mc_sabotage_unload,
    brutal_ai_blaster_tile_target,
)


def test_brutal_ai_v5_mc_sabotage_corpse_sightline_and_blaster_planner():
    """Verify MC sabotage, corpse kill-zone sightline avoidance, and exact brutalBlaster planner."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_fow=True,
        enable_fire=True,
        enable_psionics=True,
        enable_exact_mind_control=True,
        enable_mission_objectives=True,
        enable_carry_and_unload=True,
        enable_blaster_waypoints=True,
        enable_wall_blast_block=True,
        enable_exact_damage_types=True,
        enable_under_armor=True,
        enable_brutal_ai_v4=True,
        enable_brutal_ai_v5=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(30), params)
    open_t = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    vis_all = jnp.ones((2, 12, 12), dtype=jnp.bool_)

    # 1. MC Tactical Sabotage (AIModule.cpp:4166-4220):
    #    Team 1 mind-controls X-COM soldier 0 standing inside Skyranger evac_zone_mask at (5, 5) with no visible enemies.
    #    (a) brutal_ai_mc_sabotage_unload returns True to disarm soldier 0's loaded Rifle (8 TU)!
    #    (b) brutal_ai_action walks MC'd soldier 0 OUT of evac_zone_mask (and into fire if adjacent)!
    evac_m = jnp.zeros((12, 12), dtype=jnp.bool_).at[5, 5].set(True)
    fire_m = jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 6].set(jnp.uint8(3))
    st_mc = st0.replace(
        terrain=open_t,
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),  # no visible enemies to shoot
        fire=fire_m,
        evac_zone_mask=evac_m,
        active_team=jnp.int32(1),
        unit_pos=jnp.array([[5, 5], [1, 1], [10, 10], [11, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, False, False]),  # only MC'd soldier 0 acts for Team 1
        unit_team=jnp.array([1, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_mind_controlled=jnp.array([True, False, False, False]),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([50, 50, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(jnp.int8(0)).at[1, 1].set(jnp.int8(1)),
    )
    assert bool(brutal_ai_mc_sabotage_unload(st_mc, params, jnp.int32(0))), "MC'd loaded soldier with no visible target must be disarmed!"
    _, st_disarmed, _, _, info_un = env.step_unload_weapon(jax.random.PRNGKey(31), st_mc, jnp.int32(0), params)
    assert bool(info_un["legal"]) and int(st_disarmed.unit_ammo[0]) == 0
    # Movement test: MC'd unit steps OUT of evac_zone_mask (and favors stepping into fire at (5,6) -> dir 2 = East!)
    act_mc = int(brutal_ai_action(env, jax.random.PRNGKey(32), st_mc, params))
    local_a_mc = act_mc % env.actions_per_unit
    assert local_a_mc == 2, f"Expected MC'd unit to step East (dir=2) out of evac into fire (5,6), got local_a={local_a_mc}"

    # 2. Corpse / Kill-Zone Sightline Avoidance (AIModule.cpp:4192-4204, 6800):
    #    Friendly soldier 1 died at (5, 9). Wall at (4, 6) shields (4, 5) from sightline to corpse (5, 9),
    #    whereas (6, 5) has direct open LoS to corpse (5, 9). Soldier 0 at (5, 5) prefers shielded North (4, 5) over exposed South (6, 5)!
    t_corpse = open_t.at[4, 6].set(TILE_FULL_WALL).at[5, 6].set(TILE_FULL_WALL)
    st_corp = st0.replace(
        terrain=t_corpse,
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        explored=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32),
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 5], [5, 9], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True]),
        unit_unconscious=jnp.array([False, False, False, False]),
        unit_hp=jnp.array([40, 0, 40, 40], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_tu=jnp.array([50, 0, 50, 50], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(jnp.int8(0)).at[11, 11].set(jnp.int8(2)).at[11, 10].set(jnp.int8(3)),
    )
    act_c = int(brutal_ai_action(env, jax.random.PRNGKey(33), st_corp, params))
    # Stepping into (6, 5) = dir 4 (South) exposes directly to corpse (5, 9); must NOT pick South when shielded dirs exist!
    assert (act_c % env.actions_per_unit) != 4, f"Unit must avoid stepping into direct corpse LoS (South), got act={act_c}"

    # 3. Exact brutalBlaster Waypoint Reachability & Ground-Tile Centroid Planner (AIModule.cpp:5589-5742):
    #    (a) Completely sealed wall column at x=6 -> Blaster Launcher MUST NOT launch (unreachable)!
    t_sealed = open_t.at[:, 6].set(TILE_FULL_WALL)
    st_bl_seal = st0.replace(
        terrain=t_sealed,
        visible=vis_all,
        active_team=jnp.int32(0),
        turn_count=jnp.int32(8),
        unit_pos=jnp.array([[5, 2], [1, 1], [4, 9], [6, 9]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_weapon_id=jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 20, 20, 20], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(jnp.int8(0)).at[1, 1].set(jnp.int8(1)).at[4, 9].set(jnp.int8(2)).at[6, 9].set(jnp.int8(3)),
    )
    can_b_seal, _, _ = brutal_ai_blaster_tile_target(env, st_bl_seal, params, jnp.int32(0))
    assert not bool(can_b_seal), "Blaster Launcher must NOT fire when sealed walls block all waypoint routes!"

    #    (b) Open doorway gap at (1, 6) -> Blaster Launcher bends around the wall and hits the centroid (5, 9) between BOTH enemies (4,9) & (6,9)!
    t_gap = t_sealed.at[1, 6].set(TILE_OPEN)
    st_bl_open = st_bl_seal.replace(terrain=t_gap)
    can_b_open, bl_pos, bl_sc = brutal_ai_blaster_tile_target(env, st_bl_open, params, jnp.int32(0))
    assert bool(can_b_open) and float(bl_sc) > 100.0, "Blaster Launcher must launch through open doorway gap!"
    # Centroid must splash BOTH enemies at (4, 9) and (6, 9)
    d_e0 = float(jnp.sqrt(jnp.sum((bl_pos - jnp.array([4, 9])) ** 2)))
    d_e1 = float(jnp.sqrt(jnp.sum((bl_pos - jnp.array([6, 9])) ** 2)))
    assert d_e0 <= 4.0 and d_e1 <= 4.0, f"Blaster centroid {bl_pos} must splash both enemies (4,9) & (6,9)!"


def test_all_56_single_floor_flags_combined_jit_vmap_and_brutal_ai_v5():
    """Stress test: ALL 56 single-floor ported flags + Stage 5 simultaneously under jit(vmap) with Brutal AI v5."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=3)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        world_shade=12,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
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
        # All 56 single-floor ported flags ON (multi_storey stays OFF -> owned by Opus):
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
    )

    B = 8
    keys = jax.random.split(jax.random.PRNGKey(56), B)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    act_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params)))
    step_v = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))

    obs, st = reset_v(keys)
    assert st.unit_primed_grenade is not None
    assert not bool(jnp.any(jnp.isnan(obs["spatial"])))

    rng = jax.random.PRNGKey(57)
    for _ in range(10):
        rng, k_a, k_s = jax.random.split(rng, 3)
        acts = act_v(jax.random.split(k_a, B), st)
        obs, st, rews, dones, _ = step_v(jax.random.split(k_s, B), st, acts)
        assert not bool(jnp.any(jnp.isnan(rews)))
        assert not bool(jnp.any(jnp.isnan(obs["spatial"])))
    assert int(jnp.sum(st.total_steps)) > 0
