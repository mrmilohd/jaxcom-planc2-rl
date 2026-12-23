"""Tests for Batch 15 — Cross-Flag OpenXcom Fidelity Fixes, Static Map Lamps & OXCE In-Hand Detonation.

Citations:
- SupSuper BattlescapeGame.cpp:412-415 (end-of-turn fuse countdown on ALL primed items incl. in-hand)
- SupSuper BattlescapeGame.cpp:421 (checkForTerrainExplosions after _save->endTurn fire burn-down)
- SupSuper Tile.cpp:830-856 (2x2 large unit fire damage across all 4 occupied footprint tiles)
- SupSuper TileEngine.cpp:128-140 (calculateTerrainLighting: static map light sources / lamps)
- SupSuper TileEngine.cpp:1028 & OXCE TileEngine.cpp:1822-1860 (RF near-smoke halving, MC melee RF cap, 2x2 Reaper RF)
- OXCE BattlescapeGame.cpp:311 (AI stun wakeup pause) & L546-563 (explodeInventory in-hand fuse==0 detonation)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_HWP,
    SPECIES_REAPER,
    ARMOR_NONE,
    ARMOR_HWP,
    ARMOR_REAPER,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED, TILE_HALF_COVER
from jaxcom.mechanics.explosives import THROW_ITEM_HE
from jaxcom.mechanics.reaction import check_reaction_fire


def test_cross_flag_held_fuse_countdown_rf_guards_burn_chain_and_hwp_turret_endturn():
    """Verify Batch 15 cross-flag OpenXcom fixes: held fuse countdown, C4/door throwback guards,
    MC Sectoid RF cap, 2x2 Reaper RF, step_c4/throw_tile/move_ex guards, 2x2 fire tile & burn-down chain blast."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_melee=True,
        enable_large_units=True,
        enable_true_2x2_footprint=True,
        enable_large_unit_footprint=True,
        enable_exact_rf_triggers=True,
        enable_exact_melee=True,
        enable_exact_fire_smoke=True,
        enable_exact_damage_types=True,
        enable_exact_terrain_armor=True,
        enable_exact_mind_control=True,
        enable_full_xcom1_roster=True,
        enable_hwp_turret=True,
        enable_strafe_and_run=True,
        enable_mind_probe_and_c4=True,
        enable_carry_and_unload=True,
        enable_psi_modes_and_grenade_fuse=True,
        enable_grenade_throwback=True,
        enable_oxce_vision_and_flammability=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(150), params)
    open_t = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    vis_all = jnp.ones((2, 12, 12), dtype=jnp.bool_)

    # 1. Held primed grenade fuse countdown at end-of-turn (BattlescapeGame.cpp:412-415):
    #    Even with NO ground grenades, unit_primed_grenade == 2 ticks down to 1 on end-of-turn!
    st_pg = st0.replace(
        terrain=open_t,
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8),
        unit_primed_grenade=jnp.array([2, -1, -1, -1], dtype=jnp.int8),
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[2, 2], [2, 5], [9, 9], [9, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[2, 2].set(0).at[2, 5].set(1).at[9, 9].set(2).at[9, 10].set(3),
    )
    _, st_pg1, _, _, _ = env.step(jax.random.PRNGKey(151), st_pg, jnp.int32(env.end_turn_action), params)
    assert int(st_pg1.unit_primed_grenade[0]) == 1, f"Held primed grenade must tick 2->1 at end-of-turn, got {st_pg1.unit_primed_grenade[0]}"

    # 2. pickup_live_grenade refuses delayed C4 (owner >= 2), closed doors, and enemy units!
    st_tb = st_pg.replace(
        unit_primed_grenade=jnp.array([-1, -1, -1, -1], dtype=jnp.int8),
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8).at[2, 3].set(jnp.int8(1)),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8).at[2, 3].set(jnp.int8(2)),  # C4 (team 0 + 2)!
        unit_tu=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
    )
    _, _, _, _, info_c4_pick = env.step_pickup_grenade(jax.random.PRNGKey(152), st_tb, jnp.int32(0), params)
    assert not bool(info_c4_pick["legal"]), "pickup_live_grenade must NOT scoop delayed C4 (owner >= 2) into an HE grenade!"

    st_door_g = st_tb.replace(
        terrain=open_t.at[2, 3].set(TILE_DOOR_CLOSED),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8).at[2, 3].set(jnp.int8(1)),
    )
    _, _, _, _, info_door_pick = env.step_pickup_grenade(jax.random.PRNGKey(153), st_door_g, jnp.int32(0), params)
    assert not bool(info_door_pick["legal"]), "pickup_live_grenade must NOT reach through TILE_DOOR_CLOSED!"

    # Enemy unit guard on step_unload_weapon / step_pickup_grenade
    _, _, _, _, info_enemy_un = env.step_unload_weapon(jax.random.PRNGKey(154), st_pg, jnp.int32(2), params)
    assert not bool(info_enemy_un["legal"]), "Active Team 0 must NOT be able to unload Team 1 unit 2!"

    # 3. step_c4_throw illegal attempt (0 C4) must NOT trigger Reaction Fire!
    st_c4_no = st_pg.replace(
        visible=vis_all,
        unit_c4_count=jnp.array([0, 0, 0, 0], dtype=jnp.int8),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 7], [10, 10]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_reactions=jnp.array([10, 10, 99, 10], dtype=jnp.int32),
        unit_tu=jnp.array([50, 50, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
    )
    _, st_c4_after, _, _, _ = env.step_c4_throw(jax.random.PRNGKey(155), st_c4_no, jnp.int32(0), jnp.array([5, 6]), jnp.int32(0), params)
    assert int(st_c4_after.stats.reaction_shots[1]) == 0, "Illegal C4 throw (0 C4) must NOT trigger Reaction Fire!"

    # 4. step_throw_tile rejects 2x2 large unit (unit_is_large=True)
    st_lrg_th = st_pg.replace(
        unit_is_large=jnp.array([True, False, False, False]),
        unit_he_grenades=jnp.array([2, 2, 2, 2], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    _, _, _, _, info_lrg_th = env.step_throw_tile(
        jax.random.PRNGKey(156), st_lrg_th, jnp.int32(0), jnp.array([2, 4]), jnp.int32(THROW_ITEM_HE), jnp.int32(0), params
    )
    assert not bool(info_lrg_th["legal"]), "2x2 large unit must NOT be allowed to throw grenades via step_throw_tile!"

    # 5. MC'd Sectoid on Team 0 must NOT get fake Stun Rod melee RF when out of ammo!
    st_mc_rf = st_pg.replace(
        visible=vis_all,
        active_team=jnp.int32(1),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([1, 0, 1, 1], dtype=jnp.int32),  # unit 0 is MC'd Sectoid!
        unit_species=jnp.array([SPECIES_SECTOID, SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int8),
        unit_mind_controlled=jnp.array([True, False, False, False]),
        unit_ammo=jnp.array([0, 0, 10, 10], dtype=jnp.int32),  # 0 ammo -> only melee RF possible if wrongly allowed
        unit_reactions=jnp.array([99, 10, 10, 10], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 30, 30], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
    )
    st_mc_rf_after, _, _ = check_reaction_fire(st_mc_rf, params, jnp.int32(2), geom=env.geom)
    assert int(st_mc_rf_after.stats.melee_attacks[0]) == 0, "MC'd Sectoid on Team 0 must NOT gain fake Stun Rod melee RF!"

    # 6. 2x2 Reaper melee RF triggers from SE footprint tile (5, 6) when soldier is at (5, 7) East of SE tile!
    st_reap_rf = st_pg.replace(
        visible=vis_all,
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 7], [1, 1], [4, 5], [10, 10]], dtype=jnp.int32),  # Reaper at (4,5)..(5,6)
        unit_facing=jnp.array([6, 2, 2, 6], dtype=jnp.int32),  # Reaper facing East (2)
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_REAPER, SPECIES_SECTOID], dtype=jnp.int8),
        unit_is_large=jnp.array([False, False, True, False]),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_REAPER, ARMOR_NONE], dtype=jnp.int8),
        unit_reactions=jnp.array([10, 10, 99, 10], dtype=jnp.int32),
        unit_tu=jnp.array([30, 30, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 0, 0], dtype=jnp.int32),
    )
    st_reap_after, _, _ = check_reaction_fire(st_reap_rf, params, jnp.int32(0), geom=env.geom)
    assert int(st_reap_after.stats.melee_attacks[1]) >= 1, "2x2 Reaper must melee-RF an enemy adjacent to its SE tile (5,6)!"

    # 7. step_move_ex terminates episode when last Team 0 unit dies on a lethal proximity mine!
    st_mv_die = st_pg.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_hp=jnp.array([5, 0, 50, 0], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_under_armor=jnp.zeros((4,), dtype=jnp.int32),
        unit_pos=jnp.array([[5, 5], [1, 1], [10, 10], [10, 11]], dtype=jnp.int32),
        unit_tu=jnp.array([50, 0, 50, 0], dtype=jnp.int32),
        unit_energy=jnp.array([50, 0, 50, 0], dtype=jnp.int32),
        prox_mine=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 6].set(jnp.int8(1)),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[10, 10].set(2),
    )
    _, st_mv_after, _, done_mv, _ = env.step_move_ex(
        jax.random.PRNGKey(157), st_mv_die, jnp.int32(0), jnp.int32(2), jnp.bool_(True), jnp.bool_(False), params
    )
    assert bool(done_mv) and int(st_mv_after.winner) == 1, "step_move_ex must terminate with winner=1 when last Team 0 unit dies on mine!"

    # 8. 2x2 large unit takes fire damage on non-anchor SE tile (y+1, x+1) AND fire burn-down triggers chained explosive prop!
    st_f2 = st_pg.replace(
        active_team=jnp.int32(1),  # next_team = 0 -> is_new_round=True!
        terrain=open_t.at[8, 8].set(TILE_HALF_COVER),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 6].set(jnp.uint8(3)).at[8, 8].set(jnp.uint8(1)),
        explosive_terrain=jnp.zeros((12, 12), dtype=jnp.uint8).at[8, 8].set(jnp.uint8(120)),
        unit_pos=jnp.array([[4, 5], [8, 9], [10, 10], [10, 11]], dtype=jnp.int32),  # 2x2 unit 0 at (4,5)..(5,6); unit 1 at (8,9) next to burning prop!
        unit_is_large=jnp.array([True, False, False, False]),
        unit_species=jnp.array([SPECIES_HWP, SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int8),
        unit_armor_id=jnp.array([ARMOR_HWP, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_hp=jnp.array([90, 40, 40, 40], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_under_armor=jnp.zeros((4,), dtype=jnp.int32),
        unit_facing=jnp.array([0, 2, 6, 6], dtype=jnp.int32),  # HWP hull facing North (0)
        unit_turret_facing=jnp.array([4, 2, 6, 6], dtype=jnp.int8),  # HWP turret facing South (4)!
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[4:6, 5:7].set(0).at[8, 9].set(1).at[10, 10].set(2).at[10, 11].set(3),
    )
    _, st_f2_after, _, _, _ = env.step(jax.random.PRNGKey(158), st_f2, jnp.int32(env.end_turn_action), params)
    assert int(st_f2_after.unit_hp[0]) < 90, "2x2 HWP with fire on SE tile (5,6) must take fire damage at turn start!"
    assert int(st_f2_after.explosive_terrain[8, 8]) == 0 and int(st_f2_after.unit_hp[1]) < 40, (
        "Burning out fire on explosive_terrain prop (8,8) must trigger chained burn-down blast hitting unit 1 at (8,9)!"
    )
    # HWP turret facing South (4) must remain used in visibility after _apply_end_turn (sees South (7,5), NOT North (1,5))!
    assert bool(st_f2_after.unit_visible[0, 7, 5]) and not bool(st_f2_after.unit_visible[0, 1, 5]), (
        "HWP turret facing (South) must be preserved in vision cones across _apply_end_turn!"
    )


def test_static_lamps_oxce_hand_detonation_stun_pause_smoke_night_and_brutal_ai():
    """Verify enable_static_lamps_and_oxce_hand_detonation:
    - OpenXcom TileEngine.cpp:128-140: static street lamp / UFO light illuminates night tiles & goes out when destroyed
    - OXCE BattlescapeGame.cpp:546-563: holding fuse==0 grenade at end-of-turn detonates in-hand!
    - OXCE BattlescapeGame.cpp:311: naturally woken stunned unit gets 0 TU on wakeup turn!
    - OXCE TileEngine.cpp:1722-1860: smoke scales human night vision on small maps too!
    - Brutal AI: skips Electro-Flares near lit static lamps & urgently throws fuse==0 in-hand grenade!
    """
    from jaxcom.mechanics.lighting import compute_effective_shade_from_state
    from jaxcom.bots.brutal_ai import brutal_ai_action

    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        world_shade=15,
        enable_fow=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        enable_unconscious_wakeup=True,
        enable_exact_unconscious=True,
        enable_carry_and_unload=True,
        enable_grenade_prime_tu=True,
        enable_oxce_vision_and_flammability=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(160), params)
    assert st0.static_light_map is not None
    open_t = jnp.full((16, 16), TILE_OPEN, dtype=jnp.uint8)

    # 1. Static lamp illuminates night target at distance 11 (>9 human night cap) & goes out when blown up!
    #    Soldier 0 at (8, 1) facing East (2), Enemy at (8, 12) (dist=11 > 9), static lamp cover at (8, 11) (power=15).
    lamp_m = jnp.zeros((16, 16), dtype=jnp.uint8).at[8, 11].set(jnp.uint8(15))
    st_lamp = st0.replace(
        terrain=open_t.at[8, 11].set(TILE_HALF_COVER),
        terrain_hp=jnp.zeros((16, 16), dtype=jnp.int16).at[8, 11].set(jnp.int16(15)),
        static_light_map=lamp_m,
        light_map=jnp.zeros((16, 16), dtype=jnp.int16),
        smoke=jnp.zeros((16, 16), dtype=jnp.uint8),
        fire=jnp.zeros((16, 16), dtype=jnp.uint8),
        unit_pos=jnp.array([[8, 1], [1, 1], [8, 12], [14, 14]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_flares=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((16, 16), -1, dtype=jnp.int8).at[8, 1].set(0).at[1, 1].set(1).at[8, 12].set(2).at[14, 14].set(3),
    )
    sh_lit = compute_effective_shade_from_state(st_lamp, params)
    assert int(sh_lit[8, 12]) <= 1, f"Lamp at (8,11) must illuminate (8,12) to shade <= 1, got {sh_lit[8, 12]}"
    # Soldier 0 at (8, 1) must see enemy at (8, 12) (dist 11) thanks to lamp!
    uvis_l, vis_l = env._compute_full_vis(
        st_lamp.terrain, st_lamp.smoke, st_lamp.light_map, st_lamp.unit_pos, st_lamp.unit_facing,
        st_lamp.unit_team, st_lamp.unit_alive, params, eff_shade_override=sh_lit,
    )
    assert bool(vis_l[0, 8, 12]), "Human soldier at dist=11 must see enemy illuminated by static street lamp!"
    # Brutal AI must NOT throw an Electro-Flare at (8, 6) because (8, 6) is lit by lamp at (8, 11) (dist 5 -> shade 5 <= 9)!
    st_lamp_vis = st_lamp.replace(visible=vis_l, unit_visible=uvis_l)
    act_ai_lamp = int(brutal_ai_action(env, jax.random.PRNGKey(161), st_lamp_vis, params))
    flare_act0 = 12 + 4 * env.units_per_team
    assert act_ai_lamp != flare_act0, "Brutal AI must NOT waste an Electro-Flare onto a tile already lit by a static lamp!"

    # Destroying the lamp tile with free-fire extinguishes static_light_map[8, 11] -> shade returns to 15!
    st_lamp_sh = st_lamp_vis.replace(
        terrain_hp=jnp.zeros((16, 16), dtype=jnp.int16).at[8, 11].set(jnp.int16(1)),
        unit_pos=jnp.array([[8, 10], [1, 1], [14, 14], [14, 13]], dtype=jnp.int32),
        unit_firing=jnp.array([100, 100, 50, 50], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([35, 20, 20, 20], dtype=jnp.int32),
        unit_grid=jnp.full((16, 16), -1, dtype=jnp.int8).at[8, 10].set(0).at[1, 1].set(1).at[14, 14].set(2).at[14, 13].set(3),
    )
    _, st_lamp_dead, _, _, _ = env.step_free_fire(
        jax.random.PRNGKey(162), st_lamp_sh, jnp.int32(0), jnp.array([8, 11]), jnp.int32(1), params
    )
    assert int(st_lamp_dead.static_light_map[8, 11]) == 0, "Destroying a lamp tile must extinguish static_light_map!"
    sh_dark = compute_effective_shade_from_state(st_lamp_dead, params)
    assert int(sh_dark[8, 12]) == 15, f"After lamp destroyed, shade at (8,12) must return to 15, got {sh_dark[8, 12]}"

    # 2. OXCE Smoke scales human night vision on <=16x16 table maps (TileEngine.cpp:1722-1860):
    #    At dist=7 in pitch black (shade=15), clear air is visible (7 <= 9), but dense smoke (density 15 -> +5/tile)
    #    pushes eff_dist > 9 and blocks human night vision!
    smk_cloud = jnp.zeros((16, 16), dtype=jnp.uint8).at[8, 4].set(jnp.uint8(15)).at[8, 5].set(jnp.uint8(15))
    sh_pitch = jnp.full((16, 16), 15, dtype=jnp.int32)
    uvis_clr, _ = env._compute_full_vis(
        open_t, jnp.zeros((16, 16), dtype=jnp.uint8), st_lamp.light_map,
        jnp.array([[8, 1], [1, 1], [8, 8], [14, 14]], dtype=jnp.int32),
        jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        st_lamp.unit_team, st_lamp.unit_alive, params, eff_shade_override=sh_pitch,
    )
    uvis_smk, _ = env._compute_full_vis(
        open_t, smk_cloud, st_lamp.light_map,
        jnp.array([[8, 1], [1, 1], [8, 8], [14, 14]], dtype=jnp.int32),
        jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        st_lamp.unit_team, st_lamp.unit_alive, params, eff_shade_override=sh_pitch,
    )
    assert bool(uvis_clr[0, 8, 8]) and not bool(uvis_smk[0, 8, 8]), (
        "OXCE smoke must scale human night vision on table maps (visible at d=7 in clear dark, blocked by dense smoke)!"
    )

    # 3. OXCE In-hand fuse==0 grenade detonation (BattlescapeGame.cpp:546-563) & Brutal AI urgent throw!
    st_hand = st_lamp.replace(
        static_light_map=jnp.zeros((16, 16), dtype=jnp.uint8),
        visible=jnp.ones((2, 16, 16), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 10], [14, 14]], dtype=jnp.int32),
        unit_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_he_grenades=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        unit_primed_grenade=jnp.array([0, -1, -1, -1], dtype=jnp.int8),  # fuse==0 LIVE grenade in hand!
        unit_tu=jnp.array([30, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 5].set(0).at[1, 1].set(1).at[5, 10].set(2).at[14, 14].set(3),
    )
    # Brutal AI MUST urgently throw the fuse==0 in-hand grenade at enemy 0 (action = 11 + 3*n + 0)!
    act_hot = int(brutal_ai_action(env, jax.random.PRNGKey(163), st_hand, params))
    expected_he_act = 11 + 3 * env.units_per_team + 0
    assert act_hot == expected_he_act, f"Brutal AI holding fuse==0 grenade MUST throw it ({expected_he_act}), got {act_hot}"
    # If player ends turn STILL holding fuse==0 grenade, it explodes in-hand at (5,5) damaging/killing holder!
    _, st_hand_boom, _, _, _ = env.step(jax.random.PRNGKey(164), st_hand, jnp.int32(env.end_turn_action), params)
    assert int(st_hand_boom.unit_primed_grenade[0]) == -1 and int(st_hand_boom.unit_hp[0]) < 40, (
        f"Fuse==0 grenade held in hand MUST detonate at end-of-turn! hp={st_hand_boom.unit_hp[0]}, pg={st_hand_boom.unit_primed_grenade[0]}"
    )

    # 4. OXCE AI Stun Wakeup Pause (BattlescapeGame.cpp:311): naturally woken unit gets 0 TU on wakeup turn!
    st_wake = st_lamp.replace(
        active_team=jnp.int32(1),  # next_team = 0 -> unit 0 wakes up!
        unit_pos=jnp.array([[5, 5], [1, 1], [12, 12], [14, 14]], dtype=jnp.int32),
        unit_alive=jnp.array([False, True, True, True]),
        unit_unconscious=jnp.array([True, False, False, False]),
        unit_hp=jnp.array([30, 40, 40, 40], dtype=jnp.int32),
        unit_stun=jnp.array([30, 0, 0, 0], dtype=jnp.int32),  # stun 30 -> 29 < 30 -> wakes up!
        unit_tu=jnp.array([45, 45, 45, 45], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((16, 16), -1, dtype=jnp.int8).at[1, 1].set(1).at[12, 12].set(2).at[14, 14].set(3),
    )
    _, st_woken, _, _, _ = env.step(jax.random.PRNGKey(165), st_wake, jnp.int32(env.end_turn_action), params)
    assert bool(st_woken.unit_alive[0]) and not bool(st_woken.unit_unconscious[0]), "Unit 0 must wake up!"
    assert int(st_woken.unit_tu[0]) == 0, f"OXCE BattlescapeGame.cpp:311 wakeup pause must give 0 TU, got {st_woken.unit_tu[0]}"
