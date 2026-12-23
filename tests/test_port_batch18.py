"""Unit & Brutal AI tests for Batch 18 ported OpenXcom single-floor battle mechanics.

Every test constructs a clean hand-built state and cites the exact OpenXcom C++ / OXCE / Xilmi AIModule.cpp reference.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    WEAPON_ROCKET_LAUNCHER,
    WEAPON_INCENDIARY_ROCKET,
    WEAPON_STUN_LAUNCHER,
    WEAPON_LASER_RIFLE,
    WEAPON_PISTOL,
    ARMOR_NONE,
    ARMOR_ZOMBIE,
    ARMOR_SECTOPOD,
    ARMOR_MUTON,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_ZOMBIE,
    SPECIES_SECTOPOD,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    MODE_SNAP,
    MODE_AUTO,
)
from jaxcom.mechanics.combat import resolve_fire_action, trigger_chained_terrain_explosions
from jaxcom.mechanics.reaction import check_reaction_fire


def _make_clean_12x12_env(n_units: int = 2):
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=n_units, enable_fow=True)
    return env, rules


def test_cross_flag_civ_rf_stun_aoe_dt_in_freefire_legality_panic_fow_and_chained_blasts():
    """Verify Batch 18.1 cross-flag OpenXcom fidelity fixes:
    1. SupSuper BattleUnit.cpp:1198: Armed neutral civilian RF checks DT_STUN (6), NOT DT_LASER (4),
       so a stun-immune Zombie (DT_STUN=0.0, DT_LASER=0.7) takes 0 collateral stun on civ RF hits.
    2. SupSuper TileEngine.cpp:1383 & ExplosionBState.cpp:231-240:
       - Incendiary Rocket (DT_IN, power=90) AOE deals exact 5..10 * DT_IN_mod (not 45..135!),
       - Direct-hit AOE Rocket on a 2x2 Sectopod delegates to TileEngine::explode() hitting up to 4x footprint tiles.
    3. step_free_fire enforces legality (~done, alive, team, ~panicked, TU >= cost, has_ammo, valid mode);
       dead/panicked/invalid-mode calls do not spend ammo, turn, or trigger RF.
    4. step_mind_probe enforces team visibility (SupSuper BattlescapeGame.cpp:1453) & ~panicked.
    5. trigger_chained_terrain_explosions (TileEngine.cpp:1612) applies wall blast blocking, collateral stun,
       armor wear, casualty morale, ground weapon destruction, rubble TU, and lamp extinguishing.
    6. OXCE TileEngine.cpp:1905 smoke-scaled RF night vision matches los.py interior-ray smoke (not endpoint mult):
       at distance 2 in fresh smoke (15) with no interior smoke, human RF still spots actor (eff_dist=2 <= 9)!
    """
    env, rules = _make_clean_12x12_env(n_units=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        enable_fire=True,
        enable_civilians=True,
        enable_unconscious_wakeup=True,
        enable_large_unit_footprint=True,
        enable_under_armor=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_exact_aoe_weapons=True,
        enable_exact_terrain_armor=True,
        enable_exact_unconscious=True,
        enable_exact_morale_panic=True,
        enable_wall_blast_block=True,
        enable_ground_loot=True,
        enable_terrain_tu_costs=True,
        enable_free_fire=True,
        enable_mind_probe_and_c4=True,
        enable_oxce_vision_and_flammability=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_oxce_sneak_and_rf_threshold=True,
        enable_exact_civilians=True,
    )
    _, base = env.reset(jax.random.PRNGKey(1801), params)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    clean = base.replace(
        terrain=terr,
        terrain_hp=jnp.zeros((12, 12), dtype=jnp.int16),
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8),
        light_map=jnp.zeros((12, 12), dtype=jnp.int16),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        explored=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.ones((4, 12, 12), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((4,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((4,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        unit_wounds=jnp.zeros((4,), dtype=jnp.int32),
        unit_fire_turns=jnp.zeros((4,), dtype=jnp.int8),
        unit_morale=jnp.full((4,), 80, dtype=jnp.int32),
        civ_alive=jnp.array([False, False, False]),
        done=jnp.bool_(False),
    )

    # 1. Armed neutral civilian RF vs stun-immune Zombie (DT_STUN=0.0, DT_LASER=0.7): must deal 0 stun!
    s_civ = clean.replace(
        unit_pos=jnp.array([[0, 0], [0, 1], [5, 5], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 2, 2], dtype=jnp.int32),
        unit_alive=jnp.array([False, False, True, False]),
        unit_hp=jnp.array([35, 35, 84, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([35, 35, 84, 30], dtype=jnp.int32),
        unit_tu=jnp.array([0, 0, 10, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 40, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([40, 40, 20, 40], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 2, dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_ZOMBIE, ARMOR_NONE], dtype=jnp.int8),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_ZOMBIE, SPECIES_SECTOID], dtype=jnp.int8),
        civ_pos=jnp.array([[5, 2], [0, 11], [11, 0]], dtype=jnp.int32),
        civ_alive=jnp.array([True, False, False]),
        active_team=jnp.int32(1),
    )
    got_civ_hit = False
    for seed in range(25):
        s_o, dmg, _ = check_reaction_fire(s_civ.replace(rng=jax.random.PRNGKey(seed)), params, jnp.int32(2), geom=env.geom)
        if int(dmg) > 0:
            got_civ_hit = True
            assert int(s_o.unit_stun[2]) == 0, f"Zombie (DT_STUN=0.0) must take 0 collateral stun from civ RF, got {int(s_o.unit_stun[2])}"
    assert got_civ_hit, "Expected at least one penetrating civilian RF hit on Zombie"

    # 2a. Incendiary Rocket (DT_IN, power=90) deals exact 5..10 * DT_IN_mod (NOT 45..135!)
    s_inc = clean.replace(
        unit_pos=jnp.array([[5, 1], [0, 0], [5, 6], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_hp=jnp.array([40, 40, 100, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 100, 30], dtype=jnp.int32),
        unit_tu=jnp.array([70, 0, 70, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([70, 70, 70, 70], dtype=jnp.int32),
        unit_firing=jnp.full((4,), 120, dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_INCENDIARY_ROCKET, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 10, 10, 10], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_MUTON, ARMOR_NONE], dtype=jnp.int8),
        unit_armor=jnp.full((4, 4), 20, dtype=jnp.int32),
        unit_under_armor=jnp.full((4,), 15, dtype=jnp.int32),
        unit_grid=clean.unit_grid.at[5, 1].set(0).at[5, 6].set(2),
        active_team=jnp.int32(0),
    )
    s_inc_out, _, _ = resolve_fire_action(s_inc, params, jnp.int32(0), jnp.int32(2), jnp.int32(MODE_SNAP), jnp.bool_(False))
    inc_dmg = 100 - int(s_inc_out.unit_hp[2])
    assert 5 <= inc_dmg <= 10, f"DT_IN Incendiary Rocket vs Muton (mod=1.0) must deal 5..10 dmg (TileEngine.cpp:1383), got {inc_dmg}"
    assert int(s_inc_out.unit_fire_turns[2]) > 0, "DT_IN hit must ignite Muton"

    # 2b. Direct-hit Rocket Launcher on 2x2 Sectopod hits ALL 4 footprint tiles via explode() (up to 4x hits!)
    s_2x2 = s_inc.replace(
        unit_weapon_id=s_inc.unit_weapon_id.at[0].set(WEAPON_ROCKET_LAUNCHER),
        unit_is_large=jnp.array([False, False, True, False]),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_SECTOPOD, SPECIES_SECTOID], dtype=jnp.int8),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_armor=jnp.full((4, 4), 10, dtype=jnp.int32),
        unit_under_armor=jnp.full((4,), 10, dtype=jnp.int32),
        unit_hp=jnp.array([40, 40, 400, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 400, 30], dtype=jnp.int32),
        unit_grid=clean.unit_grid.at[5, 1].set(0).at[5:7, 6:8].set(2),
    )
    s_2x2_out, _, _ = resolve_fire_action(s_2x2, params, jnp.int32(0), jnp.int32(2), jnp.int32(MODE_SNAP), jnp.bool_(False))
    dmg_2x2 = 400 - int(s_2x2_out.unit_hp[2])
    # Single hit max is 150 - 10 = 140; 4-tile hit easily exceeds 180!
    assert dmg_2x2 > 160, f"Direct Rocket hit on 2x2 unit must hit all 4 footprint tiles (>160 dmg), got {dmg_2x2}"

    # 3. step_free_fire legality checks: panicked unit or invalid MODE_AUTO on Pistol cannot fire!
    s_ff_bad = s_inc.replace(
        unit_weapon_id=jnp.array([WEAPON_PISTOL, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([12, 10, 10, 10], dtype=jnp.int32),
    )
    _, s_ff_auto, _, _, _ = env.step_free_fire(
        jax.random.PRNGKey(5), s_ff_bad, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32), jnp.int32(MODE_AUTO), params
    )
    assert int(s_ff_auto.unit_ammo[0]) == 12 and int(s_ff_auto.unit_tu[0]) == 70, "Invalid MODE_AUTO on Pistol must be rejected"
    s_ff_pan = s_ff_bad.replace(unit_panicked=jnp.array([True, False, False, False]))
    _, s_ff_pan_o, _, _, _ = env.step_free_fire(
        jax.random.PRNGKey(5), s_ff_pan, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32), jnp.int32(MODE_SNAP), params
    )
    assert int(s_ff_pan_o.unit_ammo[0]) == 12 and int(s_ff_pan_o.unit_tu[0]) == 70, "Panicked unit must not free-fire"

    # 4. step_mind_probe requires target visibility (BattlescapeGame.cpp:1453)
    s_mp_hid = s_inc.replace(
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_probed=jnp.zeros((4,), dtype=jnp.bool_),
    )
    _, s_mp_o, _, _, info_mp = env.step_mind_probe(jax.random.PRNGKey(6), s_mp_hid, jnp.int32(0), jnp.int32(2), params)
    assert not bool(info_mp["legal"]) and not bool(s_mp_o.unit_probed[2]), "Cannot Mind Probe unseen enemy in FoW"

    # 5. trigger_chained_terrain_explosions: wall shields unit behind wall, destroys ground weapon, extinguishes lamp, leaves rubble!
    terr_ch = terr.at[5, 5].set(TILE_HALF_COVER).at[5, 6].set(TILE_FULL_WALL).at[4, 5].set(TILE_HALF_COVER)
    thp_ch = jnp.zeros((12, 12), dtype=jnp.int16).at[5, 5].set(10).at[5, 6].set(999).at[4, 5].set(10)
    s_ch = clean.replace(
        terrain=terr_ch,
        terrain_hp=thp_ch,
        explosive_terrain=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 5].set(120),
        ground_weapon_id=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 4].set(WEAPON_RIFLE),
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16).at[5, 4].set(20),
        static_light_map=jnp.zeros((12, 12), dtype=jnp.uint8).at[4, 5].set(15),
        terrain_tu_cost=jnp.zeros((12, 12), dtype=jnp.uint8),
        unit_pos=jnp.array([[5, 4], [5, 7], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 10, dtype=jnp.int32),
        unit_under_armor=jnp.full((4,), 10, dtype=jnp.int32),
    )
    dest_m = jnp.zeros((12, 12), dtype=jnp.bool_).at[5, 5].set(True)
    s_ch_o = trigger_chained_terrain_explosions(s_ch, params, dest_m)
    assert int(s_ch_o.unit_hp[1]) == 40, "Wall at (5,6) must shield unit 1 at (5,7) from chained prop blast at (5,5)"
    assert int(s_ch_o.unit_hp[0]) < 40, "Exposed unit 0 at (5,4) must take chained prop blast damage"
    assert int(s_ch_o.ground_weapon_id[5, 4]) == -1, "Chained blast (eff_pow > 20) must destroy ground weapon"
    assert int(s_ch_o.static_light_map[4, 5]) == 0, "Chained blast destroying lamp tile must extinguish static light"
    assert int(s_ch_o.terrain_tu_cost[4, 5]) == 6, "Chained blast destroying cover must leave 6-TU rubble"

    # 6. OXCE smoke-scaled RF night vision matches los.py interior-ray smoke (not endpoint mult):
    # At midnight (world_shade=15), human reactor u0 at (5,3) faces East toward alien actor u2 at (5,5) (dist=2).
    # Fresh smoke=15 sits ONLY on actor's own tile (5,5) (interior tile (5,4) has smoke=0).
    # Old buggy formula gave 2 * (1 + 15/3) = 12 > 9 (blind!); exact interior-ray eff_dist = 2.0 <= 9.0 -> FIRES!
    p_night = params.replace(world_shade=15, enable_personal_light=False, enable_fire_light=False, enable_oxce_rf_threshold_and_killer_reveal=False)
    s_smk_rf = clean.replace(
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 5].set(15),
        unit_pos=jnp.array([[5, 3], [0, 0], [5, 5], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_tu=jnp.array([60, 0, 10, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([80, 40, 20, 40], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        active_team=jnp.int32(1),
    )
    s_rf_o, _, _ = check_reaction_fire(s_smk_rf, p_night, jnp.int32(2), geom=env.geom)
    assert int(s_rf_o.stats.reaction_shots[0]) >= 1, "Human RF at dist=2 with smoke only on target tile must NOT be blinded by endpoint-smoke mult"


def test_exact_throw_facing_unarmed_drop_blast_cleanup_morale_and_brutal_ai():
    """Verify enable_exact_throw_facing_and_blast_cleanup:
    1. SupSuper BattleUnit.cpp:1514-1580: exact 25*hp/max_hp + 75 - 10*w accuracy modifier for melee & throwing
       (at 10% HP, 0 wounds -> 77% mod, NOT 10%!) and no fake 8-tile throw dropoff.
    2. SupSuper UnitDieBState.cpp:256 & Inventory.cpp:323: dropping an infinite-ammo Laser Rifle sets
       unit_weapon_id = -1, preventing infinite laser duplication, zeroing carried weapon weight, blocking
       shooting/reloading, and letting Brutal AI pick up a weapon cleanly when unarmed!
    3. SupSuper TileEngine.cpp:1346-1356: HE blast with eff_power > 20 destroys ground Electro-Flares
       (clearing light_map), Proximity Mines (prox_mine=-1), and live Primed Grenades (ground_grenade_timer=-1).
    4. SupSuper BattlescapeGame.cpp:270-282, 1517: throwing HE/Flare/Prox/C4 and launching Blaster Bombs
       rotate unit_facing toward the target tile.
    5. SupSuper BattlescapeGame.cpp:666-699, 769-777: unconscious stun KO does NOT trigger squad death morale,
       and killing a civilian penalizes ONLY the murderer (not the rest of the squad!).
    6. SupSuper UnitWalkBState.cpp:202-229: per-unit spot-stop uses unit_spotted_ever so peeking back & forth
       on an already-spotted enemy triggers Reaction Fire normally.
    """
    from jaxcom.mechanics.combat import get_melee_accuracy
    from jaxcom.mechanics.explosives import (
        get_throwing_accuracy_exact,
        resolve_he_grenade,
        resolve_electro_flare,
    )
    from jaxcom.mechanics.equipment import compute_carried_weight, resolve_blaster_launch
    from jaxcom.bots.brutal_ai import brutal_ai_action
    from jaxcom.rules import WEAPON_BLASTER_LAUNCHER

    env, rules = _make_clean_12x12_env(n_units=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        enable_reload=True,
        enable_melee=True,
        enable_proximity_mines=True,
        enable_unconscious_wakeup=True,
        enable_civilians=True,
        enable_exact_damage_types=True,
        enable_exact_morale_panic=True,
        enable_exact_civilians=True,
        enable_exact_unconscious=True,
        enable_ground_loot=True,
        enable_encumbrance=True,
        enable_blaster_waypoints=True,
        enable_spot_stop_before_rf=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
    )
    _, base = env.reset(jax.random.PRNGKey(1802), params)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    clean = base.replace(
        terrain=terr,
        terrain_hp=jnp.zeros((12, 12), dtype=jnp.int16),
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8),
        light_map=jnp.zeros((12, 12), dtype=jnp.int16),
        prox_mine=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_grenade_timer=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_grenade_owner=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_weapon_id=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        ground_weapon_ammo=jnp.zeros((12, 12), dtype=jnp.int16),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        explored=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.ones((4, 12, 12), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((4,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((4,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        unit_wounds=jnp.zeros((4,), dtype=jnp.int32),
        unit_morale=jnp.full((4,), 80, dtype=jnp.int32),
        civ_alive=jnp.array([False, False, False]),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )

    # 1. Exact OpenXcom getAccuracyModifier: 25*hp/max_hp + 75 - 10*w (at 10% HP, 0 wounds -> 77%!)
    m_old = int(get_melee_accuracy(jnp.int32(100), jnp.bool_(True), jnp.int32(10), jnp.int32(100), jnp.int32(0), exact_oxc_mod=False))
    m_new = int(get_melee_accuracy(jnp.int32(100), jnp.bool_(True), jnp.int32(10), jnp.int32(100), jnp.int32(0), exact_oxc_mod=True))
    assert m_old == 10 and m_new == 77, f"Expected melee acc old=10 vs exact=77, got {m_old} vs {m_new}"
    t_new = int(get_throwing_accuracy_exact(jnp.int32(100), jnp.int32(10), jnp.int32(100), None, jnp.float32(12.0), enable_dropoff=True, exact_oxc_mod=True))
    assert t_new == 77, f"Expected exact throwing acc at 10% HP & dist 12 (no fake 8-tile dropoff) == 77, got {t_new}"

    # 2. Dropping infinite-ammo Laser Rifle sets unit_weapon_id = -1 (no duplication, 0 weapon weight, masked out!)
    s_drop = clean.replace(
        unit_pos=jnp.array([[5, 3], [5, 1], [5, 8], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_LASER_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 20, 20, 20], dtype=jnp.int32),
        unit_spare_clips=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_flares=jnp.zeros((4,), dtype=jnp.int32),
        unit_prox_mines=jnp.zeros((4,), dtype=jnp.int32),
        unit_medikit=jnp.zeros((4,), dtype=jnp.int32),
        unit_grid=clean.unit_grid.at[5, 3].set(0).at[5, 1].set(1).at[5, 8].set(2),
    )
    w_before = int(compute_carried_weight(s_drop, params)[0])
    _, s_dropped, _, _, info_d = env.step_drop_weapon(jax.random.PRNGKey(1), s_drop, jnp.int32(0), params)
    assert bool(info_d["legal"])
    assert int(s_dropped.unit_weapon_id[0]) == -1, f"Dropped weapon must leave unit unarmed (-1), got {int(s_dropped.unit_weapon_id[0])}"
    assert int(s_dropped.ground_weapon_id[5, 3]) == WEAPON_LASER_RIFLE
    w_after = int(compute_carried_weight(s_dropped, params)[0])
    assert w_after < w_before, f"Dropping weapon must shed weapon_weight ({w_before} -> {w_after})"
    # Cannot drop a second copy of the laser rifle!
    _, _, _, _, info_d2 = env.step_drop_weapon(jax.random.PRNGKey(2), s_dropped, jnp.int32(0), params)
    assert not bool(info_d2["legal"]), "Unarmed unit must NOT duplicate dropped Laser Rifle"
    # Mask blocks shooting while unarmed, and Brutal AI safely picks up the Laser Rifle at its feet (a_reload = 13 + 4*2 = 21)!
    m_unarmed = env.get_action_mask(s_dropped, params)
    assert not bool(jnp.any(m_unarmed[11:17])), "Unarmed unit must have all shot slots masked False"
    act_pick = int(brutal_ai_action(env, jax.random.PRNGKey(3), s_dropped, params))
    assert act_pick == 21, f"Unarmed Brutal AI standing on Laser Rifle must pick it up (slot 21), got {act_pick}"

    # 3 & 4. HE blast destroys ground flare/mine/primed grenade AND throwing rotates facing toward target!
    s_blast = s_drop.replace(
        unit_facing=jnp.array([6, 2, 6, 6], dtype=jnp.int32),  # u0 facing WEST (6), throws EAST (2) to (5, 7)!
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_flares=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        prox_mine=clean.prox_mine.at[5, 7].set(jnp.int8(1)),
        ground_grenade_timer=clean.ground_grenade_timer.at[5, 7].set(jnp.int8(2)),
        ground_grenade_owner=clean.ground_grenade_owner.at[5, 7].set(jnp.int8(1)),
        light_map=clean.light_map.at[5, 7].set(jnp.int16(15)),
    )
    s_he_o, _, _, _, _ = resolve_he_grenade(s_blast, params, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32))
    assert int(s_he_o.unit_facing[0]) == 2, f"Throwing EAST must rotate facing from 6 -> 2, got {int(s_he_o.unit_facing[0])}"
    assert int(s_he_o.prox_mine[5, 7]) == -1, "HE blast (power > 20) must destroy proximity mine"
    assert int(s_he_o.ground_grenade_timer[5, 7]) == -1, "HE blast (power > 20) must destroy live primed grenade"
    assert int(s_he_o.light_map[5, 7]) == 0, "HE blast (power > 20) must destroy ground Electro-Flare light"

    s_fl_o = resolve_electro_flare(s_blast, params, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32))
    assert int(s_fl_o.unit_facing[0]) == 2, "Throwing Electro-Flare EAST must rotate facing -> 2"

    # 5a. Stun KO does NOT trigger lethal death morale boost/drop (BattlescapeGame.cpp:666 vs 769)
    s_ko = s_drop.replace(
        unit_weapon_id=jnp.array([WEAPON_STUN_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 20, 20, 20], dtype=jnp.int32),
        unit_hp=jnp.array([40, 40, 20, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 20, 40], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 0, dtype=jnp.int32),
        unit_under_armor=jnp.full((4,), 0, dtype=jnp.int32),
        unit_firing=jnp.full((4,), 120, dtype=jnp.int32),
        unit_morale=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
    )
    s_ko_o, _, _ = resolve_fire_action(s_ko, params, jnp.int32(0), jnp.int32(2), jnp.int32(MODE_SNAP), jnp.bool_(False))
    assert bool(s_ko_o.unit_unconscious[2]) and not bool(s_ko_o.unit_alive[2]), "Expected Stun Bomb KO on enemy 2"
    assert int(s_ko_o.unit_morale[0]) == 50 and int(s_ko_o.unit_morale[1]) == 50, (
        f"Unconscious Stun KO must NOT grant lethal kill morale (+20/+10), got {s_ko_o.unit_morale[:2]}"
    )

    # 5b. Civilian kill via Blaster Launcher penalizes ONLY murderer u0 (NOT teammate u1!), and rotates facing!
    s_bl = s_drop.replace(
        unit_pos=jnp.array([[5, 3], [5, 1], [11, 11], [11, 10]], dtype=jnp.int32),
        unit_facing=jnp.array([6, 2, 6, 6], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 20, 20, 20], dtype=jnp.int32),
        unit_tu=jnp.array([80, 0, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([80, 60, 60, 60], dtype=jnp.int32),
        unit_morale=jnp.array([80, 80, 80, 80], dtype=jnp.int32),
        civ_pos=jnp.array([[5, 8], [0, 0], [0, 1]], dtype=jnp.int32),
        civ_alive=jnp.array([True, False, False]),
    )
    s_bl_o, _, _, _, _ = resolve_blaster_launch(s_bl, params, jnp.int32(0), jnp.array([5, 8], dtype=jnp.int32))
    assert int(s_bl_o.unit_facing[0]) == 2, "Launching Blaster EAST must rotate facing -> 2"
    assert not bool(s_bl_o.civ_alive[0])
    assert int(s_bl_o.unit_morale[0]) == 70, f"Murderer u0 must lose -10 morale for civilian kill, got {int(s_bl_o.unit_morale[0])}"
    assert int(s_bl_o.unit_morale[1]) == 80, f"Bystander teammate u1 must NOT lose morale (BattlescapeGame.cpp:689), got {int(s_bl_o.unit_morale[1])}"

    # 6. Per-unit spot_stop_before_rf prevents infinite peek-retreat-peek RF immunity exploit!
    # Enemy 2 was ALREADY spotted earlier (unit_spotted_ever[0, 2]=True) even though currently not in visible[0].
    # Stepping into view must NOT grant another free zero-RF pause!
    s_peek = s_drop.replace(
        terrain=terr.at[4, 4].set(TILE_FULL_WALL),
        unit_pos=jnp.array([[4, 3], [0, 0], [5, 7], [11, 11]], dtype=jnp.int32),
        unit_facing=jnp.array([4, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_tu=jnp.array([15, 0, 60, 0], dtype=jnp.int32),
        unit_reactions=jnp.array([20, 20, 90, 20], dtype=jnp.int32),
        unit_grid=clean.unit_grid.at[4, 3].set(0).at[5, 7].set(2),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_spotted_ever=jnp.zeros((2, 4), dtype=jnp.bool_).at[0, 2].set(True),
    )
    # Unit 0 steps South (dir=4) from (4,3) -> (5,3) into enemy 2's view at (5,7); already spotted -> RF fires!
    _, s_pk_o, _, _, _ = env.step(jax.random.PRNGKey(9), s_peek, jnp.int32(4), params.replace(enable_oxce_rf_threshold_and_killer_reveal=False))
    assert int(s_pk_o.stats.reaction_shots[1]) >= 1, (
        "Re-peeking an already-spotted enemy (unit_spotted_ever=True) must NOT suppress Reaction Fire!"
    )

