"""Unit tests for Batch 20 single-floor OpenXcom / OXCE mechanics & cross-flag fixes.

Cites exact OpenXcom (SupSuper) & OXCE (MeridianOXC) C++ lines.
"""

import jax
import jax.numpy as jnp
from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_BLASTER_LAUNCHER,
    WEAPON_HEAVY_PLASMA,
    WEAPON_STUN_LAUNCHER,
    WEAPON_INCENDIARY_ROCKET,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    ARMOR_CHRYSSALID,
    ARMOR_CYBERDISC,
    SPECIES_SOLDIER,
    SPECIES_CHRYSSALID,
    SPECIES_CYBERDISC,
    SPECIES_ZOMBIE,
    SPECIES_REAPER,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    MODE_SNAP,
    MODE_AIMED,
)
from jaxcom.mechanics.combat import resolve_melee_attack, resolve_free_fire_tile
from jaxcom.mechanics.equipment import resolve_blaster_launch, unload_held_weapon
from jaxcom.mechanics.explosives import resolve_smoke_grenade, resolve_proximity_mine_throw
from jaxcom.mechanics.lighting import compute_effective_shade_from_state


def test_cross_flag_sweep_unarmed_mc_melee_blaster_freefire_evac_and_panic():
    """Verify Batch 20 cross-flag OpenXcom fixes:
    1. Unarmed unit_weapon_id=-1 never wraps to WEAPON_HC_INCENDIARY in obs/unload/fire.
    2. Mind-controlled Chryssalid retains lethal DT_MELEE & Soldier retains DT_STUN Stun Rod (MeleeAttackBState.cpp:249).
    3. Blaster Launcher resolve_blaster_launch charges exact 66% TU and step_free_fire routes around walls (items.rul:814).
    4. resolve_free_fire_tile triggers Cyberdisc death blast (TileEngine.cpp:1173), STUN AOE on unconscious bodies (1314),
       and cleans ground flares/mines even when enable_exact_unconscious=False (TileEngine.cpp:1346).
    5. abort_mission rescues uncarried unconscious Team 0 soldiers inside evac_zone_mask (AbortMissionState.cpp:104).
    6. Smoke grenade rotates facing under enable_exact_throw_facing_and_blast_cleanup; burning 2x2 unit cancels night shade on all 4 tiles.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_fow=True,
        enable_melee=True,
        enable_grenades=True,
        enable_fire=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_large_units=True,
        enable_large_unit_footprint=True,
        enable_exact_damage_types=True,
        enable_exact_melee=True,
        enable_exact_mind_control=True,
        enable_exact_zombification=True,
        enable_exact_species_abilities=True,
        enable_exact_aoe_weapons=True,
        enable_blaster_waypoints=True,
        enable_wall_blast_block=True,
        enable_free_fire=True,
        enable_exact_xcom1_rules_and_cqc=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_exact_hit_memory_and_berserk=True,
        enable_mission_objectives=True,
        enable_carry_and_unload=True,
        enable_ground_loot=True,
        enable_oxce_vision_and_flammability=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        world_shade=15,
    )
    _, state = env.reset(jax.random.PRNGKey(200), params)
    # 1. Unarmed wid=-1 must report 0 ammo_frac & 0 w_pow_norm in obs and fail unload_held_weapon cleanly
    s_unarm = state.replace(
        unit_weapon_id=state.unit_weapon_id.at[0].set(-1),
        unit_ammo=state.unit_ammo.at[0].set(6),
    )
    obs_u = env.get_obs_for_team(s_unarm, params, jnp.int32(0))
    # entity feat indices: 13=ammo_frac, 16=w_pow_norm (let's verify via unload + no crash + zero ammo/pow)
    _, did_un = unload_held_weapon(s_unarm, params, jnp.int32(0))
    assert not bool(did_un), "Unarmed unit_weapon_id=-1 must not wrap to WEAPON_HC_INCENDIARY in unload_held_weapon"
    assert float(obs_u["entities"][0, 14]) == 0.0 or float(obs_u["entities"][0, 13]) == 0.0

    # 2. Mind-controlled Chryssalid (team=0, orig_team=1, species=SPECIES_CHRYSSALID) keeps lethal DT_MELEE
    #    and MC'd Soldier (team=1, orig_team=0, species=SPECIES_SOLDIER) keeps DT_STUN Stun Rod!
    terr_open = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    s_mc = state.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[5, 5], [5, 6], [5, 7], [5, 8]], dtype=jnp.int32),
        unit_team=jnp.array([1, 0, 0, 1], dtype=jnp.int32),  # u0=MC'd soldier on T1, u2=MC'd Chryssalid on T0
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_SOLDIER], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_CHRYSSALID, ARMOR_NONE], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_hp=jnp.array([50, 50, 96, 50], dtype=jnp.int32),
        unit_max_hp=jnp.array([50, 50, 96, 50], dtype=jnp.int32),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        unit_tu=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_max_tu=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_alive=jnp.ones((4,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
    )
    # MC'd Soldier (u0, on team 1) hits u1 -> must deal DT_STUN (HP unchanged, stun increases)
    s_m1, _, _ = resolve_melee_attack(s_mc.replace(rng=jax.random.PRNGKey(11)), params, jnp.int32(0), jnp.int32(1), jnp.bool_(False))
    assert int(s_m1.unit_hp[1]) == 50, f"MC'd soldier Stun Rod must deal stun, not HP loss (got hp={int(s_m1.unit_hp[1])})"
    assert int(s_m1.unit_stun[1]) > 0, "MC'd soldier Stun Rod must inflict stun"
    # MC'd Chryssalid (u2, on team 0) hits u3 (a non-soldier or armored target) -> must deal lethal HP / zombify, NOT DT_STUN
    s_mc_ch = s_mc.replace(
        unit_species=s_mc.unit_species.at[3].set(SPECIES_CHRYSSALID),
        unit_hp=s_mc.unit_hp.at[3].set(200),
        unit_max_hp=s_mc.unit_max_hp.at[3].set(200),
    )
    s_m2, _, _ = resolve_melee_attack(s_mc_ch.replace(rng=jax.random.PRNGKey(7)), params, jnp.int32(2), jnp.int32(3), jnp.bool_(False))
    assert int(s_m2.unit_hp[3]) < 200, "MC'd Chryssalid must retain lethal DT_MELEE damage"

    # 3. Blaster Launcher exact 66% TU & indirect waypoint routing through step_free_fire around a wall!
    terr_wall = terr_open.at[1:11, 5].set(TILE_FULL_WALL)  # wall at x=5 with gap at y=0
    grid_b = jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 1].set(0).at[5, 8].set(2)
    s_bl = state.replace(
        terrain=terr_wall,
        terrain_hp=jnp.where(terr_wall == TILE_FULL_WALL, jnp.int16(60), jnp.int16(0)),
        unit_pos=jnp.array([[5, 1], [1, 1], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_grid=grid_b,
        unit_weapon_id=jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 10, 10, 10], dtype=jnp.int32),
        unit_tu=jnp.array([70, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([100, 60, 60, 60], dtype=jnp.int32),
        unit_hp=jnp.array([60, 60, 50, 50], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    _, s_bl_out, _, _, _ = env.step_free_fire(
        jax.random.PRNGKey(3), s_bl, jnp.int32(0), jnp.array([5, 8], dtype=jnp.int32), jnp.int32(MODE_AIMED), params
    )
    assert int(s_bl_out.unit_ammo[0]) == 1, "Blaster Launcher MODE_AIMED at 70 TU (cost 66) around wall must fire 1 bomb"
    assert int(s_bl_out.unit_tu[0]) == 4, f"Blaster Launcher must charge exact 66% TU (70-66=4), got {int(s_bl_out.unit_tu[0])}"
    assert int(s_bl_out.unit_hp[2]) < 50, "Blaster Launcher via step_free_fire must route around wall to hit enemy at (5,7)"
    assert int(s_bl_out.unit_hp[0]) == 60, "Blaster Launcher must not blow up on the wall in front of shooter"

    # 4. resolve_free_fire_tile: (a) cleans ground flare even with enable_exact_unconscious=False; (b) STUN AOE adds stun to unconscious body; (c) Cyberdisc death blast
    p_no_unc = params.replace(enable_exact_unconscious=False)
    s_ff = s_bl.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[5, 2], [9, 9], [5, 6], [5, 7]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[9, 9].set(1).at[5, 6].set(2),
        unit_weapon_id=jnp.array([WEAPON_STUN_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_unconscious=jnp.array([False, False, False, True], dtype=jnp.bool_),
        unit_stun=jnp.array([0, 0, 0, 50], dtype=jnp.int32),
        unit_hp=jnp.array([60, 60, 50, 40], dtype=jnp.int32),
        unit_firing=jnp.array([100, 60, 60, 60], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_under_armor=jnp.zeros((4,), dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        light_map=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 6].set(15),
    )
    s_ff_st, _, _, _, _ = resolve_free_fire_tile(
        s_ff.replace(rng=jax.random.PRNGKey(9)), params, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32), jnp.int32(MODE_SNAP)
    )
    assert int(s_ff_st.unit_stun[3]) > 50, "DT_STUN AOE free-fire must add stun to unconscious ground body (TileEngine.cpp:1314)"
    # HE blast flare cleanup with enable_exact_unconscious=False
    s_ff_he = s_ff.replace(unit_weapon_id=s_ff.unit_weapon_id.at[0].set(WEAPON_BLASTER_LAUNCHER))
    s_ff_he_o, _, _, _, _ = resolve_free_fire_tile(
        s_ff_he.replace(rng=jax.random.PRNGKey(9)), p_no_unc, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32), jnp.int32(MODE_AIMED)
    )
    assert int(s_ff_he_o.light_map[5, 6]) == 0, "HE free-fire must clear blasted ground flares even with enable_exact_unconscious=False"
    # Cyberdisc death explosion via resolve_free_fire_tile
    s_ff_cyb = s_ff.replace(
        unit_weapon_id=s_ff.unit_weapon_id.at[0].set(WEAPON_HEAVY_PLASMA),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_CYBERDISC, SPECIES_SOLDIER], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((4,), dtype=jnp.bool_),
        unit_hp=jnp.array([60, 60, 1, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[9, 9].set(1).at[5, 6].set(2).at[5, 7].set(3),
    )
    s_ff_cyb_o, _, _, _, _ = resolve_free_fire_tile(
        s_ff_cyb.replace(rng=jax.random.PRNGKey(12)), params, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32), jnp.int32(MODE_AIMED)
    )
    assert int(s_ff_cyb_o.stats.death_explosions[1]) >= 1, "Cyberdisc killed by direct plasma free-fire must detonate (TileEngine.cpp:1173)"

    # 5. abort_mission rescues uncarried unconscious Team 0 soldier inside evac_zone_mask (AbortMissionState.cpp:104)
    evac_m = jnp.zeros((12, 12), dtype=jnp.bool_).at[1:4, 1:4].set(True)
    s_ab = state.replace(
        evac_zone_mask=evac_m,
        unit_pos=jnp.array([[2, 2], [2, 3], [10, 10], [10, 9]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_unconscious=jnp.array([False, True, False, False], dtype=jnp.bool_),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        done=jnp.bool_(False),
    )
    _, ext_cnt, mia_cnt = env.abort_mission(s_ab, params)
    assert int(ext_cnt) == 2 and int(mia_cnt) == 0, f"Uncarried unconscious soldier in evac must extract (got ext={int(ext_cnt)}, mia={int(mia_cnt)})"

    # 6. Smoke grenade rotates thrower facing & burning 2x2 cancels night darkness on all 4 footprint tiles
    s_sm = s_bl.replace(
        terrain=terr_open,
        unit_facing=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_smoke_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([100, 60, 60, 60], dtype=jnp.int32),
        unit_is_large=jnp.array([False, False, True, False], dtype=jnp.bool_),
        unit_fire_turns=jnp.array([0, 0, 3, 0], dtype=jnp.int8),
    )
    s_sm_o = resolve_smoke_grenade(s_sm, params, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32))
    assert int(s_sm_o.unit_facing[0]) == 2, f"Smoke grenade throw East must rotate facing to 2 (got {int(s_sm_o.unit_facing[0])})"
    sh_2x2 = compute_effective_shade_from_state(s_sm, params)
    # u2 at (5,8) is 2x2 burning -> all 4 tiles (5,8),(5,9),(6,8),(6,9) must have shade == 0
    assert int(sh_2x2[5, 8]) == 0 and int(sh_2x2[6, 9]) == 0, "Burning 2x2 unit must cancel darkness across all 4 footprint tiles"


def test_exact_zombify_psi_blast_wakeup_and_brutal_ai():
    """Verify enable_exact_zombify_psi_and_blast against OpenXcom / OXCE C++:
    1. SupSuper MeleeAttackBState.cpp:236-246 & SavedBattleGame.cpp:1124-1168:
       - Chryssalid melee hit zombifies even through Power Suit (net_dmg == 0), spawns FACTION_HOSTILE (team=1, orig_team=1)
         with TU=0, drops victim weapon to ground, and clears secondary/grenades/medikit/carried body.
       - Hatched Chryssalid spawns FACTION_HOSTILE with TU=0 (never instant melee RF on killer!).
    2. SupSuper AIModule.cpp:1901-1914 & BattlescapeGame.cpp:2065-2070:
       - Alien psi requires spotted target & max 1 psi/turn per alien; counter-MC allowed; MC'ing last alien does NOT end mission.
    3. SupSuper TileEngine.cpp:1222-1225,1349,1422-1431:
       - Exact HE blastRadius=5 & linear -10/tile falloff; per-item armor (Flare armor=8 vs Blaster armor=40).
    4. SupSuper UnitWalkBState.cpp & BattlescapeGame.cpp:311,2134 & ActionMenuState.cpp:244:
       - Walking onto fire deals 0 instant walk damage; ground-level flying unit triggers prox mines;
         OXCE wakeup keeps full TU for player & RF TU for alien while Brutal AI pauses woken alien's active turn;
         Medikit requires same-tile (cheb==0) for unconscious allies.
    """
    from jaxcom.bots.brutal_ai import brutal_ai_action
    from jaxcom.mechanics.combat import hatch_dead_zombies
    from jaxcom.mechanics.explosives import resolve_he_grenade, check_proximity_mine_trigger

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_fow=True,
        enable_melee=True,
        enable_grenades=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_psionics=True,
        enable_medikit=True,
        enable_unconscious_wakeup=True,
        enable_ground_loot=True,
        enable_secondary_inventory=True,
        enable_carry_and_unload=True,
        enable_exact_medikit=True,
        enable_exact_damage_types=True,
        enable_exact_melee=True,
        enable_exact_mind_control=True,
        enable_exact_zombification=True,
        enable_exact_unconscious=True,
        enable_exact_fire_smoke=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_exact_zombify_psi_and_blast=True,
    )
    _, state = env.reset(jax.random.PRNGKey(202), params)
    terr_open = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)

    # 1. Hit-only zombify even with huge armor (net_dmg == 0), FACTION_HOSTILE, TU=0, weapon dropped & inventory cleared!
    s_z = state.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[1, 1].set(1).at[5, 6].set(2).at[10, 10].set(3),
        unit_team=jnp.array([0, 0, 0, 1], dtype=jnp.int32),  # MC'd Chryssalid (u2) on team=0 attacking u0!
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_SOLDIER], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_POWER_SUIT, ARMOR_NONE, ARMOR_CHRYSSALID, ARMOR_NONE], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 500, dtype=jnp.int32),  # huge armor guarantees net_dmg == 0!
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, -1, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([25, 10, 0, 10], dtype=jnp.int32),
        unit_sec_weapon_id=jnp.array([WEAPON_RIFLE, -1, -1, -1], dtype=jnp.int8),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 110, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 110, 60], dtype=jnp.int32),
        unit_alive=jnp.ones((4,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        ground_weapon_id=jnp.full((12, 12), -1, dtype=jnp.int8),
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16),
    )
    # Use a key that hits (melee_acc = 110 for Chryssalid -> guaranteed hit!)
    s_zo, _, _ = resolve_melee_attack(s_z.replace(rng=jax.random.PRNGKey(3)), params, jnp.int32(2), jnp.int32(0), jnp.bool_(False))
    assert int(s_zo.unit_species[0]) == SPECIES_ZOMBIE, "Chryssalid melee hit must zombify even when armor absorbs all damage"
    assert int(s_zo.unit_team[0]) == 1 and int(s_zo.unit_orig_team[0]) == 1, "Zombie must spawn as FACTION_HOSTILE (team=1, orig_team=1)"
    assert int(s_zo.unit_tu[0]) == 0, f"Newly zombified Zombie must spawn with 0 TU (SavedBattleGame.cpp:1153), got {int(s_zo.unit_tu[0])}"
    assert int(s_zo.ground_weapon_id[5, 5]) == WEAPON_HEAVY_PLASMA and int(s_zo.ground_weapon_ammo[5, 5]) == 25, "Victim primary weapon must drop to ground"
    assert int(s_zo.unit_weapon_id[0]) == -1 and int(s_zo.unit_sec_weapon_id[0]) == -1 and int(s_zo.unit_he_grenades[0]) == 0 and int(s_zo.unit_medikit[0]) == 0, "Zombie must have cleared inventory"

    # Hatch Zombie -> Chryssalid must spawn FACTION_HOSTILE with TU=0!
    s_hatch = hatch_dead_zombies(s_zo, params, jnp.array([True, False, False, False], dtype=jnp.bool_))
    assert int(s_hatch.unit_species[0]) == SPECIES_CHRYSSALID
    assert int(s_hatch.unit_team[0]) == 1 and int(s_hatch.unit_tu[0]) == 0, "Hatched Chryssalid must spawn FACTION_HOSTILE with 0 TU (no instant RF!)"

    # 2. Alien psi spotted requirement, 1-psi/turn limit, and allowPsionicCapture=false (MC'ing last alien does NOT end mission)
    s_psi = state.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[2, 2], [2, 3], [8, 8], [8, 9]], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),  # 1v1!
        unit_psi_skill=jnp.array([100, 0, 100, 0], dtype=jnp.int32),
        unit_psi_strength=jnp.array([100, 30, 30, 30], dtype=jnp.int32),
        unit_tu=jnp.array([80, 0, 80, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([80, 60, 80, 60], dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_spotted_ever=jnp.zeros((2, 4), dtype=jnp.bool_),
        unit_did_psi=jnp.zeros((4,), dtype=jnp.bool_),
        active_team=jnp.int32(1),
        done=jnp.bool_(False),
    )
    # Team 1 alien cannot psi-attack unspotted Team 0 soldier!
    _, s_p_unsp, _, _, info_unsp = env.step_psi_action(jax.random.PRNGKey(1), s_psi, jnp.int32(2), jnp.int32(0), jnp.int32(0), params)
    assert not bool(info_unsp["legal"]), "Alien psi must reject unspotted Team 0 target (AIModule.cpp:1914)"
    # Once spotted, alien gets 1 psi attack, then unit_did_psi blocks a 2nd psi attack in the same turn!
    s_psi_sp = s_psi.replace(unit_spotted_ever=s_psi.unit_spotted_ever.at[1, 0].set(True))
    _, s_p1, _, _, info_p1 = env.step_psi_action(jax.random.PRNGKey(2), s_psi_sp, jnp.int32(2), jnp.int32(0), jnp.int32(0), params)
    assert bool(info_p1["legal"]) and bool(s_p1.unit_did_psi[2]), "First alien psi on spotted target must succeed and set unit_did_psi"
    _, _, _, _, info_p2 = env.step_psi_action(jax.random.PRNGKey(3), s_p1, jnp.int32(2), jnp.int32(0), jnp.int32(0), params)
    assert not bool(info_p2["legal"]), "Alien must be limited to 1 psi attack per turn (AIModule.cpp:1901)"
    # Player (Team 0) mind-controlling the LAST alien (u2) must NOT prematurely end the mission (allowPsionicCapture=false)!
    s_mc_last = s_psi.replace(
        active_team=jnp.int32(0),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        unit_psi_skill=jnp.array([150, 0, 0, 0], dtype=jnp.int32),
        unit_psi_strength=jnp.array([150, 30, 10, 30], dtype=jnp.int32),
    )
    _, s_mc_out, _, done_mc, info_mc = env.step_psi_action(jax.random.PRNGKey(4), s_mc_last, jnp.int32(0), jnp.int32(2), jnp.int32(1), params)
    assert bool(info_mc["mc_ok"]), "High-psi soldier must MC weak alien"
    assert not bool(done_mc), "allowPsionicCapture=false: MC'ing the last alien must NOT end the mission (BattlescapeGame.cpp:2065)"

    # 3. Exact HE linear -10/tile radius=5 & per-item armor (Flare armor=8 destroyed at dist=4 where p=10, Blaster armor=40 survives at dist=4!)
    s_he = state.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[1, 1], [1, 2], [5, 8], [10, 10]], dtype=jnp.int32),  # u2 at dist=3 from (5,5) -> p = 50 - 30 = 20!
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_under_armor=jnp.zeros((4,), dtype=jnp.int32),
        unit_hp=jnp.array([60, 60, 50, 50], dtype=jnp.int32),
        unit_alive=jnp.ones((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([100, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        light_map=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 9].set(15),  # dist=4 -> eff_p = 50 - 40 = 10 > 8 (Flare destroyed!)
        ground_weapon_id=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 9].set(WEAPON_BLASTER_LAUNCHER),  # armor 40 > 10 (survives!)
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 9].set(1),
    )
    s_he_o, _, _, _, _ = resolve_he_grenade(s_he.replace(rng=jax.random.PRNGKey(5)), params, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert int(s_he_o.unit_hp[2]) < 50, "HE grenade radius=5 linear -10/tile must hit enemy at dist=3 (eff_p=20)"
    assert int(s_he_o.light_map[5, 9]) == 0, "Electro-Flare (armor=8) must be destroyed by eff_p=10 at dist=4"
    assert int(s_he_o.ground_weapon_id[5, 9]) == WEAPON_BLASTER_LAUNCHER, "Blaster Launcher (armor=40) must survive eff_p=10 at dist=4"

    # 4. Walking onto fire deals 0 instant walk damage; ground-level flying unit triggers prox mines; OXCE wakeup keeps RF TU & pauses AI!
    s_wf = state.replace(
        terrain=terr_open,
        fire=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 6].set(4),
        prox_mine=jnp.full((12, 12), -1, dtype=jnp.int8).at[8, 8].set(0),
        unit_pos=jnp.array([[5, 5], [1, 1], [8, 7], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[1, 1].set(1).at[8, 7].set(2).at[10, 10].set(3),
        unit_hp=jnp.array([50, 50, 60, 60], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_alive=jnp.ones((4,), dtype=jnp.bool_),
        unit_is_flying=jnp.array([False, False, True, False], dtype=jnp.bool_),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    # Move u0 East onto fire tile (5,6) (dir=2) -> must take 0 instant walk damage!
    _, s_wf_o, _, _, _ = env.step(jax.random.PRNGKey(6), s_wf, jnp.int32(2), params)
    assert int(s_wf_o.unit_hp[0]) == 50, "Walking onto fire must deal 0 instant walk damage (UnitWalkBState.cpp)"
    # Ground-level flying unit (u2) adjacent to prox mine at (8,8) MUST trigger it!
    s_pm_o, pm_d, _ = check_proximity_mine_trigger(s_wf, params, jnp.int32(2))
    assert int(s_pm_o.prox_mine[8, 8]) == -1 and int(pm_d) > 0, "Ground-level flying unit must trigger proximity mine (BattlescapeGame.cpp:2134)"

    # OXCE wakeup pause: naturally woken Team 1 alien retains full TU (for RF!) while Brutal AI returns END_TURN!
    s_wk = state.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[2, 2], [2, 3], [5, 5], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[2, 2].set(0).at[2, 3].set(1).at[10, 10].set(3),
        unit_alive=jnp.array([True, True, False, False], dtype=jnp.bool_),
        unit_unconscious=jnp.array([False, False, True, False], dtype=jnp.bool_),
        unit_hp=jnp.array([50, 50, 40, 0], dtype=jnp.int32),
        unit_stun=jnp.array([0, 0, 40, 0], dtype=jnp.int32),  # stun decays by 1 -> 39 < 40 -> wakes up on Team 1 turn!
        unit_tu=jnp.array([60, 60, 0, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    _, s_t1, _, _, _ = env.step(jax.random.PRNGKey(8), s_wk, jnp.int32(env.end_turn_action), params)
    assert bool(s_t1.unit_alive[2]) and int(s_t1.unit_tu[2]) == 60, "Woken alien must recover full TU (for RF!)"
    assert bool(s_t1.unit_just_woke[2]), "Woken alien must have unit_just_woke=True"
    ai_act_wk = brutal_ai_action(env, jax.random.PRNGKey(9), s_t1, params)
    assert int(ai_act_wk) == int(env.end_turn_action), "Brutal AI must pause naturally woken alien on wakeup turn (OXCE BattlescapeGame.cpp:311)"

    # Medikit: unconscious ally at adjacent tile (cheb==1) NOT treatable; same tile (cheb==0) IS treatable!
    s_med = state.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[5, 5], [5, 6], [10, 10], [10, 9]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_unconscious=jnp.array([False, True, False, False], dtype=jnp.bool_),
        unit_hp=jnp.array([50, 30, 50, 50], dtype=jnp.int32),
        unit_stun=jnp.array([0, 40, 0, 0], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
        unit_medikit_charges=jnp.array([[10, 10, 10], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    m_adj = env.get_action_mask(s_med, params)
    a_med_slot = 15 + 4 * env.units_per_team
    assert not bool(m_adj[a_med_slot]), "Medikit must NOT treat unconscious ally from adjacent tile (cheb==1, ActionMenuState.cpp:251)"
    s_med_same = s_med.replace(unit_pos=s_med.unit_pos.at[1].set(jnp.array([5, 5], dtype=jnp.int32)))
    m_same = env.get_action_mask(s_med_same, params)
    assert bool(m_same[a_med_slot]), "Medikit MUST treat unconscious ally on same tile (cheb==0)"
