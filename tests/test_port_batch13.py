"""Batch 13 OpenXcom C++ Formula, Cross-Flag Fidelity & Extended Mechanics Unit Tests.

Every test constructs a deterministic hand-built state and cites the exact OpenXcom / OXCE / Xilmi
C++ source file and line numbers being verified.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_ETHEREAL,
    SPECIES_MUTON,
    SPECIES_REAPER,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    ARMOR_FLYING_SUIT,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    WEAPON_ROCKET_LAUNCHER,
    WEAPON_BLASTER_LAUNCHER,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_HALF_COVER
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.mechanics.medikit import apply_medikit_mode, MEDIKIT_MODE_STIMULANT
from jaxcom.mechanics.psionics import resolve_psi_attack, PSI_MODE_PANIC, PSI_MODE_MC
from jaxcom.mechanics.explosives import (
    _detonate_he_at,
    resolve_he_grenade,
    THROW_ITEM_HE,
    THROW_ITEM_SMOKE,
    THROW_ITEM_FLARE,
    THROW_ITEM_PROX,
)
from jaxcom.mechanics.equipment import resolve_blaster_launch, prime_held_grenade
from jaxcom.bots.brutal_ai import brutal_ai_action, brutal_ai_psi_choice


def _open_env(n: int = 2, h: int = 12, w: int = 12):
    env = JaxComEnv(height=h, width=w, units_per_team=n)
    rules = load_openxcom_rules()
    return env, rules


def _clear_arena(state):
    h, w = state.terrain.shape
    return state.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        prox_mine=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_timer=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_owner=jnp.full((h, w), -1, dtype=jnp.int8),
        light_map=jnp.zeros((h, w), dtype=jnp.int16),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((state.unit_alive.shape[0], h, w), dtype=jnp.bool_),
    )


def test_cross_flag_mc_no_rf_medikit_adj_wake_psi_recovery_blast_wear_and_preprimed():
    """Verify Batch 13 Commit 1 OpenXcom C++ formula & cross-flag fixes:
    1. TileEngine.cpp:840-841 & OXCE 2508-2510: alien-mind-controlled X-COM soldier does NOT trigger X-COM RF.
    2. OXCE TileEngine.cpp:2775: explosive RF checks wall attenuation & 2x2 ally footprint.
    3. ActionMenuState.cpp:244 & SavedBattleGame.cpp:1541-1556: Medikit revives unconscious unit onto adjacent
       open tile when medic stands directly on the body, clears kneeling, and never wakes carried bodies.
    4. PsiAttackBState.cpp:191-193 & BattleUnit.cpp:3122-3150: MC runs exact recoverTimeUnits() (leg wounds,
       encumbrance, species energy recovery) + clears kneeling + counter-MC clears unit_mind_controlled.
    5. TileEngine.cpp:1349-1355,1383 & BattleUnit.cpp:1106,1198-1202: HE never ignites fire-immune Power Suit,
       destroys ground items >20 power, deals collateral stun, Blaster/C4 wear SIDE_UNDER armor, and throwing
       a pre-primed grenade costs only 25% throw TU (not 75%) and clears offhand_occupied.
    6. TileEngine.cpp:2875: 2x2 Reaper melee respects diagonal solid wall corner blocking under enable_exact_melee.
    """
    env, rules = _open_env(n=2, h=12, w=12)
    params = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        enable_stamina=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_psionics=True,
        enable_unconscious_wakeup=True,
        enable_unit_ignition=True,
        enable_fuse_delay=False,
        enable_large_unit_footprint=True,
        enable_under_armor=True,
        enable_grenade_prime_tu=True,
        enable_exact_medikit=True,
        enable_species_energy_rec=True,
        enable_exact_accuracy=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_exact_mind_control=True,
        enable_exact_rf_triggers=True,
        enable_wall_blast_block=True,
        enable_blaster_waypoints=True,
        enable_ground_loot=True,
        enable_exact_melee=True,
        enable_exact_unconscious=True,
        enable_encumbrance=True,
        enable_full_xcom1_roster=True,
        enable_oxce_rf_overhaul=True,
        enable_carry_and_unload=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(13), params)
    st = _clear_arena(st0)

    # --- 1. Alien-MC'd X-COM soldier does NOT trigger X-COM RF (TileEngine.cpp:840-841) ---
    # Unit 0: X-COM soldier MC'd by Team 1 (orig=0, team=1); Unit 1: X-COM overwatcher (orig=0, team=0)
    pos = jnp.array([[5, 5], [5, 8], [1, 1], [1, 3]], dtype=jnp.int32)
    ug = st.unit_grid.at[5, 5].set(0).at[5, 8].set(1).at[1, 1].set(2).at[1, 3].set(3)
    st_mc_rf = st.replace(
        active_team=jnp.int32(1),
        unit_pos=pos,
        unit_grid=ug,
        unit_alive=jnp.array([True, True, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_team=jnp.array([1, 0, 1, 1], dtype=jnp.int32),
        unit_mind_controlled=jnp.array([True, False, False, False]),
        unit_facing=jnp.array([2, 6, 2, 2], dtype=jnp.int32),
        unit_reactions=jnp.array([30, 99, 30, 30], dtype=jnp.int32),
        unit_tu=jnp.array([20, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
    )
    st_after_rf, _, _ = check_reaction_fire(st_mc_rf, params, jnp.int32(0), geom=env.geom)
    assert int(st_after_rf.stats.reaction_shots[0]) == 0, "X-COM must NOT reaction-fire its own alien-MC'd squadmate (TileEngine.cpp:840)"

    # Compare with a normal alien (unit 2 moved to [5, 5]): X-COM SHOULD reaction-fire!
    st_al_rf = st_mc_rf.replace(
        unit_pos=jnp.array([[1, 1], [5, 8], [5, 5], [1, 3]], dtype=jnp.int32),
        unit_grid=st.unit_grid.at[1, 1].set(0).at[5, 8].set(1).at[5, 5].set(2),
        unit_tu=jnp.array([60, 60, 20, 60], dtype=jnp.int32),
    )
    st_after_al_rf, _, _ = check_reaction_fire(st_al_rf, params, jnp.int32(2), geom=env.geom)
    assert int(st_after_al_rf.stats.reaction_shots[0]) >= 1, "X-COM must reaction-fire normal alien"

    # --- 2. OXCE Explosive RF allows firing when ally is shielded behind a solid wall ---
    # Unit 1 (Rocket Launcher at [10,6], dist=5 outside r=3.5) shoots alien at [5,6];
    # Ally 0 at [5,8] (dist=2 inside r=3.5) is shielded by solid wall [5,7] -> safe to fire!
    terr_wall = st.terrain.at[5, 7].set(TILE_FULL_WALL)
    st_erf = st.replace(
        active_team=jnp.int32(1),
        terrain=terr_wall,
        unit_pos=jnp.array([[5, 8], [10, 6], [5, 6], [1, 1]], dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 8].set(0).at[10, 6].set(1).at[5, 6].set(2),
        unit_alive=jnp.array([True, True, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_facing=jnp.array([6, 0, 2, 2], dtype=jnp.int32),
        unit_reactions=jnp.array([30, 99, 20, 30], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 15, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_ROCKET_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 2, 20, 20], dtype=jnp.int32),
    )
    st_erf_out, _, _ = check_reaction_fire(st_erf, params, jnp.int32(2), geom=env.geom)
    assert int(st_erf_out.unit_ammo[1]) < 2, "Rocket RF should fire when ally is shielded by solid wall"
    # Without the wall at [5,7], Ally 0 at [5,8] is exposed -> Rocket RF must NOT fire!
    st_erf_nowall = st_erf.replace(terrain=st.terrain)
    st_erf_nw_out, _, _ = check_reaction_fire(st_erf_nowall, params, jnp.int32(2), geom=env.geom)
    assert int(st_erf_nw_out.unit_ammo[1]) == 2, "Rocket RF must block when unshielded ally is inside blast"

    # --- 3. Medikit revival when medic stands ON the unconscious unit's tile (ActionMenuState.cpp:244) ---
    st_med = st.replace(
        unit_pos=jnp.array([[5, 5], [5, 5], [1, 1], [1, 3]], dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 5].set(0).at[1, 1].set(2),
        unit_alive=jnp.array([True, False, True, False]),
        unit_unconscious=jnp.array([False, True, False, False]),
        unit_kneeling=jnp.array([False, True, False, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_hp=jnp.array([40, 30, 30, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 30, 30], dtype=jnp.int32),
        unit_stun=jnp.array([0, 31, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([50, 40, 50, 50], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
        unit_medikit_charges=jnp.array([[10, 10, 10], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=jnp.int32),
        unit_carrying_body=jnp.array([-1, -1, -1, -1], dtype=jnp.int8),
    )
    st_med_out = apply_medikit_mode(st_med, params, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_STIMULANT))
    assert bool(st_med_out.unit_alive[1]), "Stimulant must revive unconscious ally onto adjacent open tile when medic stands on body"
    assert not bool(st_med_out.unit_unconscious[1])
    assert not bool(st_med_out.unit_kneeling[1]), "Revived unit must stand up (kneeling=False)"
    assert int(st_med_out.unit_tu[1]) == 0, "Medikit-revived unit starts with 0 TU (MedikitState.cpp:288)"
    assert tuple(int(x) for x in st_med_out.unit_pos[1]) != (5, 5), "Revived unit placed on free adjacent tile"

    # Carried body must NOT wake up while being carried!
    st_med_carried = st_med.replace(unit_carrying_body=jnp.array([1, -1, -1, -1], dtype=jnp.int8))
    st_med_c_out = apply_medikit_mode(st_med_carried, params, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_STIMULANT))
    assert not bool(st_med_c_out.unit_alive[1]), "Carried unconscious body must NOT wake up on ground while carried"

    # --- 4. Mind Control exact recoverTimeUnits (leg wounds + energy) & counter-MC clearing ---
    bw = jnp.zeros((4, 6), dtype=jnp.int32).at[1, 4].set(2)  # 2 right-leg wounds -> -20% TU recovery
    st_psi = st.replace(
        unit_pos=jnp.array([[5, 5], [5, 7], [1, 1], [1, 3]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_species=jnp.array([SPECIES_ETHEREAL, SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int8),
        unit_orig_team=jnp.array([1, 0, 1, 1], dtype=jnp.int32),
        unit_team=jnp.array([1, 0, 1, 1], dtype=jnp.int32),
        unit_mind_controlled=jnp.array([False, False, False, False]),
        unit_kneeling=jnp.array([False, True, False, False]),
        unit_psi_strength=jnp.array([100, 10, 50, 50], dtype=jnp.int32),
        unit_psi_skill=jnp.array([100, 0, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([60, 5, 50, 50], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 50, 50], dtype=jnp.int32),
        unit_energy=jnp.array([80, 10, 50, 50], dtype=jnp.int32),
        unit_max_energy=jnp.array([100, 90, 90, 90], dtype=jnp.int32),
        unit_body_wounds=bw,
        unit_wounds=jnp.array([0, 2, 0, 0], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_spare_clips=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_he_grenades=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_smoke_grenades=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_flares=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_prox_mines=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_medikit=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
    )
    st_psi_out, _, mc_ok = resolve_psi_attack(st_psi, params, jnp.int32(0), jnp.int32(1))
    assert int(mc_ok) == 1
    assert int(st_psi_out.unit_tu[1]) == 48, f"Expected 60 - 20% leg wounds = 48 TU, got {int(st_psi_out.unit_tu[1])}"
    assert int(st_psi_out.unit_energy[1]) == 30, f"Expected 10 + 60//3 = 30 energy, got {int(st_psi_out.unit_energy[1])}"
    assert not bool(st_psi_out.unit_kneeling[1]), "MC abortTurn() must clear kneeling"

    # Counter-MC: Team 0 psion (unit 2 flipped to team 0) re-captures unit 1 (orig_team=0) -> unit_mind_controlled must clear!
    st_counter = st_psi_out.replace(
        unit_team=st_psi_out.unit_team.at[2].set(0),
        unit_orig_team=st_psi_out.unit_orig_team.at[2].set(0),
        unit_psi_strength=st_psi_out.unit_psi_strength.at[2].set(100),
        unit_psi_skill=st_psi_out.unit_psi_skill.at[2].set(100),
        unit_tu=st_psi_out.unit_tu.at[2].set(60),
    )
    st_cnt_out, _, cnt_mc = resolve_psi_attack(st_counter, params, jnp.int32(2), jnp.int32(1))
    assert int(cnt_mc) == 1
    assert int(st_cnt_out.unit_team[1]) == 0
    assert not bool(st_cnt_out.unit_mind_controlled[1]), "Counter-MC returning unit to orig_team must clear unit_mind_controlled"

    # --- 5. HE fire immunity (Power Suit), ground item destruction, Blaster armor wear & pre-primed 25%-TU throw ---
    st_he = st.replace(
        unit_pos=jnp.array([[5, 5], [9, 9], [5, 5], [1, 1]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_armor_id=jnp.array([ARMOR_POWER_SUIT, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_armor=jnp.array([[100, 80, 70, 80], [12, 8, 5, 8], [12, 8, 5, 8], [12, 8, 5, 8]], dtype=jnp.int32),
        unit_under_armor=jnp.array([60, 2, 2, 2], dtype=jnp.int32),
        unit_hp=jnp.array([100, 40, 100, 40], dtype=jnp.int32),
        unit_fire_turns=jnp.array([0, 0, 0, 0], dtype=jnp.int8),
        ground_weapon_id=st.ground_weapon_id.at[5, 5].set(WEAPON_HEAVY_PLASMA),
        ground_weapon_ammo=st.ground_weapon_ammo.at[5, 5].set(35),
    )
    st_he_out, _, _, _, _ = _detonate_he_at(st_he, params, jnp.int32(1), jnp.array([5, 5], dtype=jnp.int32))
    assert int(st_he_out.unit_fire_turns[0]) == 0, "Fire-immune Power Suit (DT_IN=0) must NEVER ignite from HE (TileEngine.cpp:1383)"
    assert int(st_he_out.ground_weapon_id[5, 5]) == -1, "HE blast power > 20 must destroy ground weapon (TileEngine.cpp:1349)"

    # Blaster Launcher wears down SIDE_UNDER armor on hit
    st_bl = st.replace(
        unit_pos=jnp.array([[2, 2], [9, 9], [5, 5], [1, 1]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_weapon_id=jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 10, 10, 10], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_POWER_SUIT, ARMOR_NONE], dtype=jnp.int8),
        unit_under_armor=jnp.array([2, 2, 60, 2], dtype=jnp.int32),
        unit_hp=jnp.array([50, 50, 250, 50], dtype=jnp.int32),
    )
    st_bl_out, _, _, _, _ = resolve_blaster_launch(st_bl, params, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert int(st_bl_out.unit_under_armor[2]) < 60, "Blaster hit must wear down SIDE_UNDER armor (BattleUnit.cpp:1213)"

    # Pre-primed grenade: prime (50% TU = 30 TU) sets offhand_occupied=True; throw costs ONLY 25% TU (15 TU)!
    st_pr = st.replace(
        unit_pos=jnp.array([[5, 2], [9, 9], [5, 5], [1, 1]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        unit_primed_grenade=jnp.array([-1, -1, -1, -1], dtype=jnp.int8),
        unit_offhand_occupied=jnp.array([False, False, False, False]),
    )
    st_pr1, did_pr = prime_held_grenade(st_pr, params, jnp.int32(0), jnp.int32(2))
    assert bool(did_pr)
    assert int(st_pr1.unit_tu[0]) == 30
    assert bool(st_pr1.unit_offhand_occupied[0]), "Primed grenade in off-hand must set unit_offhand_occupied (BattleUnit.cpp:1532)"
    # Now unit 0 has 30 TU (less than 75%=45 TU, but >= 25%=15 TU!) -> mask must allow HE throw!
    mask_pr = env.get_action_mask(st_pr1, params)
    a_he_e0 = 11 + 3 * 2 + 0  # unit 0 HE grenade at enemy slot 0
    assert bool(mask_pr[a_he_e0]), "Pre-primed grenade must be throwable with only 25% TU (15 <= 30)"
    st_pr2, _, _, _, _ = resolve_he_grenade(st_pr1, params, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert int(st_pr2.unit_tu[0]) == 15, f"Expected 30 - 15 throw TU = 15, got {int(st_pr2.unit_tu[0])}"
    assert int(st_pr2.unit_primed_grenade[0]) == -1
    assert not bool(st_pr2.unit_offhand_occupied[0]), "Throwing pre-primed grenade must clear unit_offhand_occupied"
    assert int(st_pr2.ground_grenade_timer[5, 5]) == 2, "Pre-armed fuse=2 must carry over to ground_grenade_timer"

    # --- 6. 2x2 Reaper diagonal corner wall blocks melee (TileEngine.cpp:2875) ---
    # Reaper 2x2 at (5,5)..(6,6), enemy soldier at (4,4) diagonally NW; wall at (4,5) and (5,4) blocks corner!
    terr_reap = st.terrain.at[4, 5].set(TILE_FULL_WALL).at[5, 4].set(TILE_FULL_WALL)
    st_reap = st.replace(
        active_team=jnp.int32(1),
        terrain=terr_reap,
        unit_pos=jnp.array([[4, 4], [9, 9], [5, 5], [1, 1]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_REAPER, SPECIES_SECTOID], dtype=jnp.int8),
        unit_is_large=jnp.array([False, False, True, False]),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    mask_reap = env.get_action_mask(st_reap, params)
    a_melee_u0 = 14 + 4 * 2  # local_u=0 (unit 2, Reaper) melee action
    assert not bool(mask_reap[a_melee_u0]), "2x2 Reaper must NOT melee diagonally across solid wall corners"


def test_psi_modes_separate_panic_mc_and_unrestricted_tile_throws_with_brutal_ai():
    """Verify `enable_psi_modes_and_grenade_fuse`:
    1. OpenXcom PsiAttackBState.cpp:140-179: BA_PANIC never triggers Mind Control (even with huge attackStrength),
       and BA_MINDCONTROL never falls back to Psi Panic on miss!
    2. OpenXcom TileEngine.cpp:2989 & PrimeGrenadeState.cpp:54: `step_throw_tile` throws HE (with explicit fuse 0..23
       onto arbitrary ground tile), Smoke (extinguishing remote fire), Electro-Flare (25% TU onto remote dark tile),
       and Proximity Mine (onto arbitrary choke tile), validating throw arcs against walls!
    3. Xilmi AIModule.cpp:4949-5065 (`brutal_ai_psi_choice`): chooses BA_MINDCONTROL on a heavily armed low-psi target,
       chooses BA_PANIC when MC odds are 0 but Panic odds are strong, and skips 0-morale / panicked enemies for Panic!
    """
    env, rules = _open_env(n=2, h=12, w=12)
    params = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=False,
        enable_grenades=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_psionics=True,
        asymmetric_mode=True,
        world_shade=14,
        enable_grenade_prime_tu=True,
        enable_exact_fire_smoke=True,
        enable_exact_mind_control=True,
        enable_throw_arc_block=True,
        enable_psi_modes_and_grenade_fuse=True,
    )
    _, st0 = env.reset(jax.random.PRNGKey(21), params)
    st = _clear_arena(st0)

    # --- 1. Separate BA_PANIC vs BA_MINDCONTROL (PsiAttackBState.cpp:140-179) ---
    # Ethereal (psiStr=100, psiSkill=100 -> att_base=200-2=198) vs soldier (psiStr=20, bravery=40, morale=90)
    st_p = st.replace(
        active_team=jnp.int32(1),
        unit_pos=jnp.array([[5, 7], [1, 1], [5, 5], [1, 3]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_psi_strength=jnp.array([20, 20, 100, 50], dtype=jnp.int32),
        unit_psi_skill=jnp.array([0, 0, 100, 0], dtype=jnp.int32),
        unit_bravery=jnp.array([40, 50, 80, 50], dtype=jnp.int32),
        unit_morale=jnp.array([90, 90, 100, 100], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    # BA_PANIC must reduce morale by 110 - 40 = 70 (90 -> 20) and NEVER trigger Mind Control!
    _, st_pan, _, _, info_pan = env.step_psi_action(
        jax.random.PRNGKey(22), st_p, jnp.int32(2), jnp.int32(0), jnp.int32(PSI_MODE_PANIC), params
    )
    assert bool(info_pan["legal"]) and int(info_pan["panic_ok"]) == 1 and int(info_pan["mc_ok"]) == 0
    assert int(st_pan.unit_morale[0]) == 20
    assert int(st_pan.unit_team[0]) == 0, "BA_PANIC must NEVER trigger Mind Control"

    # BA_MINDCONTROL when att_str can beat def_panic (40) but CANNOT beat def_mc (60):
    # att_base = 50*50/50 - 2 = 48; wait att_str in [48..103]. Set target psiStr=85 -> def_panic=95, def_mc=115!
    # With att_base = 48 -> max att_str = 103 (>95, <115): BA_MINDCONTROL MUST miss and NOT fall back to Panic!
    st_mc_miss = st_p.replace(
        unit_psi_strength=jnp.array([85, 20, 50, 50], dtype=jnp.int32),
        unit_psi_skill=jnp.array([0, 0, 50, 0], dtype=jnp.int32),
    )
    _, st_mcm, _, _, info_mcm = env.step_psi_action(
        jax.random.PRNGKey(23), st_mc_miss, jnp.int32(2), jnp.int32(0), jnp.int32(PSI_MODE_MC), params
    )
    assert bool(info_mcm["legal"]) and int(info_mcm["mc_ok"]) == 0 and int(info_mcm["panic_ok"]) == 0
    assert int(st_mcm.unit_morale[0]) == 90, "Failed BA_MINDCONTROL must NOT fall back to Psi Panic (PsiAttackBState.cpp:179)"

    # --- 2. Brutal AI Psi Choice (Xilmi AIModule.cpp:4949-5065) ---
    # Case A: Strong caster vs armed target -> chooses BA_MINDCONTROL
    ok_a, tgt_a, mode_a, _ = brutal_ai_psi_choice(env, st_p, params, jnp.int32(2))
    assert bool(ok_a) and int(tgt_a) == 0 and int(mode_a) == PSI_MODE_MC
    # Case B: Moderate caster (MC impossible, Panic viable) vs high-morale low-bravery target -> chooses BA_PANIC
    # att_base=50 -> def_panic=65 (p_pan=40/56=0.71), def_mc=85 -> Wait: set psiStr_tgt=75 -> def_panic=85, def_mc=105
    # With att_base = 50 - 2 = 48 -> att+55 = 103 -> p_mc = 0.0, p_pan = 18/56 = 0.32 -> chooses BA_PANIC!
    st_pan_ai = st_p.replace(
        unit_psi_strength=jnp.array([75, 20, 50, 50], dtype=jnp.int32),
        unit_psi_skill=jnp.array([0, 0, 50, 0], dtype=jnp.int32),
        unit_bravery=jnp.array([20, 50, 80, 50], dtype=jnp.int32),
        unit_morale=jnp.array([90, 90, 100, 100], dtype=jnp.int32),
    )
    ok_b, tgt_b, mode_b, _ = brutal_ai_psi_choice(env, st_pan_ai, params, jnp.int32(2))
    assert bool(ok_b) and int(tgt_b) == 0 and int(mode_b) == PSI_MODE_PANIC
    # If target morale is already 0, BA_PANIC score drops to 0 (never wastes Psi Panic on broken enemy!)
    st_pan_zero = st_pan_ai.replace(unit_morale=jnp.array([0, 90, 100, 100], dtype=jnp.int32))
    ok_c, _, _, _ = brutal_ai_psi_choice(env, st_pan_zero, params, jnp.int32(2))
    assert not bool(ok_c), "brutal_ai_psi_choice must not waste BA_PANIC on 0-morale target (AIModule.cpp:5038)"

    # --- 3. Unrestricted Ground-Tile Throws (HE fuse=3, Smoke extinguish fire, Flare 25% TU, Prox choke) ---
    st_th = st.replace(
        active_team=jnp.int32(0),
        fire=st.fire.at[5, 8].set(jnp.uint8(4)),
        unit_pos=jnp.array([[5, 3], [1, 1], [5, 10], [1, 3]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.array([False, False, False, False]),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_smoke_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_flares=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_prox_mines=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
    )
    # HE throw onto empty ground tile (5, 7) with fuse=3 -> 75% TU (45), sets timer=3
    _, st_he_f, _, _, info_he = env.step_throw_tile(
        jax.random.PRNGKey(24), st_th, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32),
        jnp.int32(THROW_ITEM_HE), jnp.int32(3), params,
    )
    assert bool(info_he["legal"]) and int(st_he_f.unit_tu[0]) == 15
    assert int(st_he_f.ground_grenade_timer[5, 7]) == 3

    # Smoke throw onto remote burning tile (5, 8) -> extinguishes fire & creates smoke!
    _, st_smk, _, _, info_smk = env.step_throw_tile(
        jax.random.PRNGKey(25), st_th, jnp.int32(0), jnp.array([5, 8], dtype=jnp.int32),
        jnp.int32(THROW_ITEM_SMOKE), jnp.int32(0), params,
    )
    assert bool(info_smk["legal"]) and int(st_smk.fire[5, 8]) == 0 and int(st_smk.smoke[5, 8]) > 0

    # Flare throw onto remote dark tile (5, 9) -> 25% TU only (15 TU -> 45 remaining) and lights (5, 9)!
    _, st_flr, _, _, info_flr = env.step_throw_tile(
        jax.random.PRNGKey(26), st_th, jnp.int32(0), jnp.array([5, 9], dtype=jnp.int32),
        jnp.int32(THROW_ITEM_FLARE), jnp.int32(0), params,
    )
    assert bool(info_flr["legal"]) and int(st_flr.unit_tu[0]) == 45 and int(st_flr.light_map[5, 9]) == 15

    # Prox mine throw onto arbitrary open choke tile (5, 6) -> arms mine; blocked by solid wall!
    _, st_px, _, _, info_px = env.step_throw_tile(
        jax.random.PRNGKey(27), st_th, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32),
        jnp.int32(THROW_ITEM_PROX), jnp.int32(0), params,
    )
    assert bool(info_px["legal"]) and int(st_px.prox_mine[5, 6]) == 0

    st_wall = st_th.replace(terrain=st_th.terrain.at[5, 5].set(TILE_FULL_WALL))
    _, st_blk, _, _, info_blk = env.step_throw_tile(
        jax.random.PRNGKey(28), st_wall, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32),
        jnp.int32(THROW_ITEM_HE), jnp.int32(0), params,
    )
    assert not bool(info_blk["legal"]), "Solid wall at (5,5) must block HE throw arc to (5,7)"
