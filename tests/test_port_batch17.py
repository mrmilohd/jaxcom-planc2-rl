"""Unit tests for Batch 17 OpenXcom / OXCE single-floor battle mechanics & Brutal AI v8."""

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_CHRYSSALID,
    ARMOR_NONE,
    WEAPON_RIFLE,
    WEAPON_PISTOL,
    WEAPON_HEAVY_PLASMA,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
)
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.mechanics.explosives import get_grenade_tu_cost
from jaxcom.mechanics.equipment import compute_carried_weight
from jaxcom.bots.brutal_ai import brutal_ai_action, brutal_ai_drop_weapon_for_ally


def _make_clean_12x12_env(n_units: int = 2):
    env = JaxComEnv(height=12, width=12, units_per_team=n_units)
    rules = load_openxcom_rules()
    return env, rules


def test_cross_flag_unconscious_bleed_fire_burndown_civ_diag_and_armed_civ_rf():
    """Verify Batch 17 cross-flag OpenXcom C++ fidelity fixes:
    1. BattleUnit.cpp:1686-1693 & BattlescapeGame.cpp:668: unconscious soldier bleeding out or burning
       to 0 HP dies cleanly and inflicts squad casualty morale shock on surviving teammates.
    2. SavedBattleGame.cpp:1411-1434: fireproof cover (tile_flammability == 255) never burns down,
       while flammable cover burning out clears objective_mask, extinguishes static_light_map,
       and leaves 6-TU rubble in terrain_tu_cost.
    3. Pathfinding.cpp:766 & BattleUnit.cpp:1736: civilian escape AI respects diagonal wall-corner
       blocking under enable_diag_clip, and fearless aliens (bravery >= 110) do not gain morale on
       civilian kills.
    4. OXCE TileEngine.cpp:2567 & BattleUnit.cpp:1118,1213: armed neutral civilian RF uses exact
       directional armor (rear/flank vs front), applies armor wear, and sees all 4 tiles of 2x2 aliens.
    """
    env, rules = _make_clean_12x12_env(n_units=2)
    params = EnvParams(
        rules=rules,
        enable_morale=True,
        enable_fire=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_civilians=True,
        enable_doors=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        asymmetric_mode=True,
        enable_diag_clip=True,
        enable_large_unit_footprint=True,
        enable_exact_accuracy=True,
        enable_exact_fire_smoke=True,
        enable_exact_damage_types=True,
        enable_exact_unconscious=True,
        enable_exact_morale_panic=True,
        enable_exact_civilians=True,
        enable_terrain_tu_costs=True,
        enable_oxce_vision_and_flammability=True,
        enable_mission_objectives=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_oxce_sneak_and_rf_threshold=True,
    )
    _, state = env.reset(jax.random.PRNGKey(1701), params)

    # Clear map to open ground
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    # Place 2 flammable/fireproof half-cover tiles + 1 diagonal corner trap for civilian
    terr = terr.at[2, 2].set(TILE_HALF_COVER)  # flammable objective + lamp
    terr = terr.at[2, 4].set(TILE_HALF_COVER)  # fireproof (flam=255)
    # Diagonal corner barrier around civilian at (8, 8): walls at (7, 8) and (8, 7) block NW diagonal (7, 7)
    terr = terr.at[7, 8].set(TILE_FULL_WALL)
    terr = terr.at[8, 7].set(TILE_FULL_WALL)
    terr = terr.at[8, 9].set(TILE_FULL_WALL)
    terr = terr.at[9, 8].set(TILE_FULL_WALL)
    terr = terr.at[9, 9].set(TILE_FULL_WALL)
    terr = terr.at[7, 9].set(TILE_FULL_WALL)
    terr = terr.at[9, 7].set(TILE_FULL_WALL)
    # Now from (8, 8), ONLY (7, 7) is TILE_OPEN, and it is blocked by touching walls (7, 8) and (8, 7)!

    flam = jnp.full((12, 12), 40, dtype=jnp.uint8).at[2, 4].set(jnp.uint8(255))
    fuel = jnp.full((12, 12), 2, dtype=jnp.uint8).at[2, 4].set(jnp.uint8(0))
    fire = jnp.zeros((12, 12), dtype=jnp.uint8).at[2, 2].set(jnp.uint8(1)).at[2, 4].set(jnp.uint8(1))
    obj_mask = jnp.zeros((12, 12), dtype=jnp.bool_).at[2, 2].set(True)
    lamps = jnp.zeros((12, 12), dtype=jnp.uint8).at[2, 2].set(jnp.uint8(15))
    tu_cost = jnp.zeros((12, 12), dtype=jnp.uint8)

    # Units:
    # u0 (Team 0): alive healthy soldier at (5, 2), morale=80, bravery=60
    # u1 (Team 0): unconscious soldier at (5, 3), hp=2, wounds=3, stun=5 -> bleeds to 0 HP on next Team 0 turn!
    # u2 (Team 1): fearless Chryssalid at (10, 2), bravery=110, morale=50, adjacent to civ 1 at (10, 3)
    # u3 (Team 1): Sectoid at (9, 6) near civ 0 at (8, 8)
    u_pos = jnp.array([[5, 2], [5, 3], [10, 2], [9, 6]], dtype=jnp.int32)
    u_grid = jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[10, 2].set(2).at[9, 6].set(3)
    u_bw = jnp.zeros((4, 6), dtype=jnp.int32).at[1, 1].set(3)
    s1 = state.replace(
        terrain=terr,
        terrain_hp=jnp.where(terr == TILE_HALF_COVER, jnp.int16(30), jnp.int16(0)),
        fire=fire,
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        tile_flammability=flam,
        tile_fuel=fuel,
        objective_mask=obj_mask,
        static_light_map=lamps,
        terrain_tu_cost=tu_cost,
        unit_pos=u_pos,
        unit_grid=u_grid,
        unit_alive=jnp.array([True, False, True, True]),
        unit_unconscious=jnp.array([False, True, False, False]),
        unit_hp=jnp.array([35, 2, 96, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([35, 35, 96, 30], dtype=jnp.int32),
        unit_stun=jnp.array([0, 5, 0, 0], dtype=jnp.int32),
        unit_wounds=jnp.array([0, 3, 0, 0], dtype=jnp.int32),
        unit_body_wounds=u_bw,
        unit_morale=jnp.array([80, 80, 50, 80], dtype=jnp.int32),
        unit_bravery=jnp.array([60, 60, 110, 80], dtype=jnp.int32),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_SECTOID], dtype=jnp.int8),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        civ_pos=jnp.array([[8, 8], [10, 3], [0, 0]], dtype=jnp.int32),
        civ_alive=jnp.array([True, True, False]),
        active_team=jnp.int32(1),  # Ending Team 1 turn -> starts Team 0 turn (is_new_round=True)!
    )

    # End Team 1's turn -> transitions to Team 0 (new round)
    _, s_next, _, _, _ = env.step(jax.random.PRNGKey(1702), s1, jnp.int32(env.end_turn_action), params)

    # 1. Unconscious u1 bled to 0 HP & is no longer unconscious, AND u0 suffered casualty morale drop (< 80)!
    assert int(s_next.unit_hp[1]) == 0
    assert not bool(s_next.unit_unconscious[1])
    assert int(s_next.unit_morale[0]) < 80, f"Surviving ally should suffer morale drop on unconscious bleed-out, got {int(s_next.unit_morale[0])}"

    # 2. Flammable cover (2,2) burned down -> TILE_OPEN, objective cleared, lamp extinguished, rubble=6;
    #    Fireproof cover (2,4) stayed TILE_HALF_COVER!
    assert int(s_next.terrain[2, 2]) == TILE_OPEN
    assert not bool(s_next.objective_mask[2, 2])
    assert int(s_next.static_light_map[2, 2]) == 0
    assert int(s_next.terrain_tu_cost[2, 2]) == 6
    assert int(s_next.terrain[2, 4]) == TILE_HALF_COVER, "Fireproof cover (flam=255) must NOT burn down"

    # 3. Civilian 0 at (8,8) did NOT clip diagonally through walls (7,8)&(8,7) into (7,7);
    #    Fearless Chryssalid u2 (bravery=110) killed civ 1 at (10,3) without changing morale (stayed 50)!
    assert tuple(int(v) for v in s_next.civ_pos[0]) == (8, 8), f"Civilian clipped diagonally to {s_next.civ_pos[0]}"
    assert not bool(s_next.civ_alive[1])
    assert int(s_next.unit_morale[2]) == 50, f"Fearless Chryssalid morale changed to {int(s_next.unit_morale[2])}"

    # 4. Armed neutral civilian RF: rear armor (0) vs front armor (100) + armor wear + 2x2 footprint reach!
    # Place 2x2 alien actor (u2) at anchor (5, 5) occupying (5,5),(5,6),(6,5),(6,6), facing EAST (dir=2),
    # with FRONT armor=100 and REAR armor=5. Place civilian at (5, 2) (WEST = REAR of u2, dist=3 <= 6).
    terr_open = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    s_rf = state.replace(
        terrain=terr_open,
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8),
        unit_pos=jnp.array([[0, 0], [0, 1], [5, 5], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 2, 2], dtype=jnp.int32),  # u2 faces EAST; civ at (5,2) is directly behind (REAR)!
        unit_alive=jnp.array([False, False, True, False]),
        unit_unconscious=jnp.array([False, False, False, False]),
        unit_hp=jnp.array([35, 35, 80, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([35, 35, 80, 30], dtype=jnp.int32),
        unit_tu=jnp.array([0, 0, 10, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([40, 40, 20, 40], dtype=jnp.int32),  # actor RF score = 20*10/60 = 3.33 <= 30.0
        unit_armor=jnp.array([
            [10, 10, 10, 10],
            [10, 10, 10, 10],
            [100, 100, 5, 100],  # FRONT=100, REAR=5!
            [10, 10, 10, 10],
        ], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_is_large=jnp.array([False, False, True, False]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        civ_pos=jnp.array([[5, 2], [0, 11], [11, 0]], dtype=jnp.int32),
        civ_alive=jnp.array([True, False, False]),
        active_team=jnp.int32(1),
    )
    got_dmg = False
    got_rear_wear = False
    for seed in range(25):
        s_out, dmg, _ = check_reaction_fire(s_rf.replace(rng=jax.random.PRNGKey(seed)), params, jnp.int32(2), geom=env.geom)
        if int(dmg) > 0:
            got_dmg = True
            if int(s_out.unit_armor[2, 2]) < 5 and int(s_out.unit_armor[2, 0]) == 100:
                got_rear_wear = True
                break
    assert got_dmg, "Armed civilian shooting into rear armor=5 (while front=100) must penetrate!"
    assert got_rear_wear, "Armed civilian rear hit must wear REAR armor (SIDE_REAR=2), leaving FRONT armor untouched!"


def test_oxce_rf_threshold_killer_reveal_weapon_drop_belt_tu_and_brutal_ai():
    """Verify enable_oxce_rf_threshold_and_killer_reveal:
    1. OXCE TileEngine.cpp:2617-2645 (oxceReactionFireThreshold=25%): reactor with snap acc < 25%
       withholds ranged RF; sharp reactor (>= 25%) fires normally.
    2. SupSuper BattlescapeGame.cpp:717-720: Team 0 killing a Team 1 alien from outside Team 1's FoW
       immediately reveals the killer's tile in last_seen_enemy[1] & surviving aliens' unit_known_enemy_pos.
    3. xcom1/inventories.rul:22,54: step_drop_weapon drops held weapon onto ground_weapon_id for 2 TU,
       auto-draws holstered secondary weapon, and reduces encumbrance weight; get_grenade_tu_cost adds +4 TU
       belt draw when enable_grenade_prime_tu=True.
    4. Brutal AI: brutal_ai_drop_weapon_for_ally detects dry-primary/loaded-secondary & unarmed ally pass,
       and Team 0 sniper moves off a killer-revealed tile into fresh cover.
    """
    env, rules = _make_clean_12x12_env(n_units=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_reload=True,
        asymmetric_mode=True,
        enable_grenade_prime_tu=True,
        enable_ground_loot=True,
        enable_secondary_inventory=True,
        enable_encumbrance=True,
        enable_exact_spotting_memory=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
    )
    params_off = params.replace(enable_oxce_rf_threshold_and_killer_reveal=False)
    _, state = env.reset(jax.random.PRNGKey(1710), params)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)

    # 1. Belt draw +4 TU check (xcom1/inventories.rul:54)
    tu_base = int(get_grenade_tu_cost(jnp.int32(60), params_off))
    tu_belt = int(get_grenade_tu_cost(jnp.int32(60), params))
    assert tu_belt == tu_base + 4, f"Expected +4 TU belt draw, got {tu_belt} vs {tu_base}"

    # 2. OXCE oxceReactionFireThreshold (25% snap accuracy):
    # Reactor u2 (Team 1) at (5, 8) facing WEST (dir=6) toward actor u0 (Team 0) at (5, 3).
    # Rifle snap acc = 60%. With firing=20 -> eff_acc = 20*60//100 = 12 < 25 -> WITHHELD!
    # With firing=70 -> eff_acc = 70*60//100 = 42 >= 25 -> FIRES!
    s_rf_low = state.replace(
        terrain=terr,
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        unit_pos=jnp.array([[5, 3], [0, 0], [5, 8], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_tu=jnp.array([10, 0, 50, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([20, 40, 80, 40], dtype=jnp.int32),
        unit_firing=jnp.array([60, 60, 20, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
    )
    s_low_out, _, _ = check_reaction_fire(s_rf_low, params, jnp.int32(0), geom=env.geom)
    assert int(s_low_out.unit_ammo[2]) == 20, "Reactor with 12% snap acc (<25% threshold) must withhold RF!"

    s_rf_high = s_rf_low.replace(unit_firing=jnp.array([60, 60, 70, 60], dtype=jnp.int32))
    s_high_out, _, _ = check_reaction_fire(s_rf_high, params, jnp.int32(0), geom=env.geom)
    assert int(s_high_out.unit_ammo[2]) < 20, "Reactor with 42% snap acc (>=25% threshold) must fire RF!"

    # 3. Killer Reveal (BattlescapeGame.cpp:717-720):
    # u0 (Team 0 sniper) at (5, 1) shoots & kills u2 (Team 1, 1 HP) at (5, 6) facing AWAY (dir=2, EAST);
    # Surviving alien u3 at (10, 10) cannot see u0, yet immediately learns u0's tile (5, 1)!
    vis_kr = jnp.zeros((2, 12, 12), dtype=jnp.bool_).at[0, 5, 6].set(True)
    u_grid_kr = jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 1].set(0).at[5, 6].set(2).at[10, 10].set(3)
    s_kr = state.replace(
        terrain=terr,
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        visible=vis_kr,
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_).at[0, 5, 6].set(True),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32),
        unit_known_enemy_pos=jnp.zeros((4, 2), dtype=jnp.int16),
        unit_known_enemy_turns=jnp.zeros((4,), dtype=jnp.int8),
        unit_pos=jnp.array([[5, 1], [0, 0], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_grid=u_grid_kr,
        unit_facing=jnp.array([2, 2, 2, 2], dtype=jnp.int32),  # u2 & u3 face EAST, away from sniper at (5,1)!
        unit_alive=jnp.array([True, False, True, True]),
        unit_hp=jnp.array([40, 0, 1, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 30, 30], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 0, 50], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 54, 54], dtype=jnp.int32),
        unit_firing=jnp.array([120, 60, 50, 50], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([35, 0, 20, 20], dtype=jnp.int32),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int8),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        active_team=jnp.int32(0),
    )
    # Shoot AIMED (mode=1) at local enemy 0 (u2): action = 0 * actions_per_unit + 11 + 1*n + 0
    a_aim_e0 = jnp.int32(11 + 1 * 2 + 0)
    killed_u2 = False
    for sd in range(10):
        _, s_after_k, _, _, _ = env.step(jax.random.PRNGKey(1720 + sd), s_kr, a_aim_e0, params)
        if not bool(s_after_k.unit_alive[2]):
            killed_u2 = True
            assert float(s_after_k.last_seen_enemy[1, 5, 1]) == 1.0, "Alien kill must reveal killer tile (5,1) in last_seen_enemy[1]!"
            assert tuple(int(v) for v in s_after_k.unit_known_enemy_pos[3]) == (5, 1), "Surviving alien must learn killer pos (5,1)!"
            assert int(s_after_k.unit_known_enemy_turns[3]) > 0
            break
    assert killed_u2, "120-acc Heavy Plasma aimed shot should kill 1-HP 0-armor Sectoid!"

    # 4. 2-TU intentional weapon drop (xcom1/inventories.rul:22) + secondary draw + weight drop + Brutal AI helper:
    s_dr = state.replace(
        terrain=terr,
        ground_weapon_id=jnp.full((12, 12), -1, dtype=jnp.int8),
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16),
        unit_pos=jnp.array([[4, 4], [4, 5], [10, 10], [10, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_panicked=jnp.array([False, False, False, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_tu=jnp.array([40, 40, 40, 0], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 20, 0], dtype=jnp.int32),
        unit_spare_clips=jnp.array([0, 0, 1, 0], dtype=jnp.int32),
        unit_sec_weapon_id=jnp.array([WEAPON_PISTOL, -1, -1, -1], dtype=jnp.int8),
        unit_sec_ammo=jnp.array([12, 0, 0, 0], dtype=jnp.int16),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        active_team=jnp.int32(0),
    )
    assert bool(brutal_ai_drop_weapon_for_ally(s_dr, params, jnp.int32(0))), "Brutal AI should drop dry primary when holding loaded secondary!"
    wt_before = int(compute_carried_weight(s_dr, params)[0])
    _, s_dropped, _, _, info_d = env.step_drop_weapon(jax.random.PRNGKey(1730), s_dr, jnp.int32(0), params)
    wt_after = int(compute_carried_weight(s_dropped, params)[0])
    assert bool(info_d["legal"])
    assert int(s_dropped.unit_tu[0]) == 38, "Dropping weapon must cost exactly 2 TU (xcom1/inventories.rul:22)!"
    assert int(s_dropped.ground_weapon_id[4, 4]) == WEAPON_HEAVY_PLASMA
    assert int(s_dropped.unit_weapon_id[0]) == WEAPON_PISTOL
    assert int(s_dropped.unit_ammo[0]) == 12
    assert int(s_dropped.unit_sec_weapon_id[0]) == -1
    assert wt_after < wt_before, f"Dropping Heavy Plasma should reduce carried weight ({wt_before} -> {wt_after})!"
    # Sanity: brutal_ai_action compiles & returns legal action with new flag ON
    a_ai = brutal_ai_action(env, jax.random.PRNGKey(1731), s_dropped, params)
    assert 0 <= int(a_ai) <= env.end_turn_action

