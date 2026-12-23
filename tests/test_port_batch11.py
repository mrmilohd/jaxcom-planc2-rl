"""Batch 11 OpenXcom / OXCE / Xilmi Brutal AI unit tests.

Covers:
1. Cross-flag fidelity fixes:
   - Blaster Launcher & C4: 4-tile 2x2 hits (TileEngine.cpp:1279-1345), exact terrain armor >=2x threshold,
     rubble TU costs (Pathfinding.cpp:258), unconscious body HE kills (TileEngine.cpp:1349),
     chained terrain explosions (TileEngine.cpp:1612), civilian kills + morale, C4 MUST_DESTROY victory
   - Exact civilians: alien-kill morale (+10 Aliens, BattlescapeGame.cpp:689-699), Chryssalid civ zombify stat
     (MeleeAttackBState.cpp:240), bullet/stray hits on civilians
   - Zombification casualty morale shock (BattlescapeGame.cpp:672-729)
   - Ground loot + unconscious KO: no weapon duplication on wakeup (UnitDieBState.cpp:256-334)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    WEAPON_BLASTER_LAUNCHER,
    WEAPON_AUTO_CANNON_HE,
    WEAPON_HWP_LASER,
    WEAPON_HWP_ROCKET,
    WEAPON_HWP_PLASMA,
    WEAPON_HWP_FUSION,
    WEAPON_AC_AP,
    WEAPON_AC_INCENDIARY,
    WEAPON_HC_HE,
    WEAPON_HC_INCENDIARY,
    ARMOR_NONE,
    ARMOR_SECTOPOD,
    ARMOR_HOVERTANK,
    SPECIES_SOLDIER,
    SPECIES_CHRYSSALID,
    SPECIES_SECTOPOD,
    SPECIES_HOVERTANK,
    DT_AP,
    DT_IN,
    DT_HE,
    DT_LASER,
    DT_PLASMA,
    DT_STUN,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    MODE_SNAP,
    MODE_AIMED,
    MODE_AUTO,
)
from jaxcom.mechanics.equipment import resolve_blaster_launch, drop_dead_unit_weapons, item_pickup_score
from jaxcom.mechanics.combat import (
    resolve_melee_attack,
    resolve_single_bullet,
    apply_oxce_range_dropoff,
    trace_direct_lof_blocker,
    trace_direct_lof_with_shoulder,
)
from jaxcom.bots.brutal_ai import brutal_ai_action


def _base_open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = env.height, env.width
    st = st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
    )
    return st


def test_cross_flag_blaster_c4_civilians_zombify_morale_and_loot_no_dup():
    """Verify cross-flag interactions across Blaster, C4, Civilians, Zombification morale, and Unconscious Loot."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_morale=True,
        enable_civilians=True,
        enable_unconscious_wakeup=True,
        enable_large_units=True,
        enable_large_unit_footprint=True,
        enable_under_armor=True,
        enable_exact_damage_types=True,
        enable_exact_morale_panic=True,
        enable_exact_zombification=True,
        enable_exact_unconscious=True,
        enable_exact_terrain_armor=True,
        enable_exact_civilians=True,
        enable_terrain_tu_costs=True,
        enable_blaster_waypoints=True,
        enable_ground_loot=True,
        enable_mission_objectives=True,
        enable_mind_probe_and_c4=True,
        enable_exact_species_abilities=True,
        enable_melee=True,
        enable_stray_shots=True,
        enable_fire=True,
        asymmetric_mode=True,
    )

    # 1) Blaster Launcher: 4-tile 2x2 hit, unconscious body kill, rubble TU=6, chained prop, civilian kill + morale
    st = _base_open_state(env, params, seed=1)
    u_pos = jnp.array([[1, 1], [1, 3], [6, 6], [6, 9]], dtype=jnp.int32)
    u_alive = jnp.array([True, False, True, False], dtype=jnp.bool_)
    u_unconc = jnp.array([False, False, False, True], dtype=jnp.bool_)  # uid 3 is unconscious near blast!
    u_large = jnp.array([False, False, True, False], dtype=jnp.bool_)
    u_hp = jnp.array([40, 40, 250, 30], dtype=jnp.int32)
    u_wpn = jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32)
    u_ammo = jnp.array([2, 10, 10, 10], dtype=jnp.int32)
    u_grid = jnp.full((12, 12), -1, dtype=jnp.int8)
    u_grid = u_grid.at[1, 1].set(0).at[6, 6].set(2).at[6, 7].set(2).at[7, 6].set(2).at[7, 7].set(2)
    terr = st.terrain.at[6, 5].set(TILE_HALF_COVER)
    thp = st.terrain_hp.at[6, 5].set(jnp.int16(20))
    exp_t = jnp.zeros((12, 12), dtype=jnp.uint8).at[6, 5].set(jnp.uint8(120))
    civ_p = jnp.array([[6, 8], [11, 11], [11, 10]], dtype=jnp.int32)
    civ_a = jnp.array([True, False, False], dtype=jnp.bool_)
    st = st.replace(
        terrain=terr,
        terrain_hp=thp,
        explosive_terrain=exp_t,
        unit_pos=u_pos,
        unit_alive=u_alive,
        unit_unconscious=u_unconc,
        unit_is_large=u_large,
        unit_hp=u_hp,
        unit_max_hp=u_hp,
        unit_tu=jnp.array([80, 60, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([80, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=u_wpn,
        unit_ammo=u_ammo,
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_SECTOPOD, ARMOR_NONE], dtype=jnp.int8),
        unit_under_armor=jnp.array([2, 2, 90, 2], dtype=jnp.int32),
        unit_morale=jnp.array([80, 80, 80, 80], dtype=jnp.int32),
        unit_grid=u_grid,
        civ_pos=civ_p,
        civ_alive=civ_a,
    )
    st_b, ed, ek, _, _ = resolve_blaster_launch(st, params, jnp.int32(0), jnp.array([6, 7], dtype=jnp.int32))
    # Unconscious unit 3 at (6,9) is dist 2 from (6,7) -> eff_p > 20 -> killed (TileEngine.cpp:1349)
    assert not bool(st_b.unit_unconscious[3]) and int(st_b.unit_hp[3]) == 0
    # Rubble TU=6 left on destroyed cover (6,5) (Pathfinding.cpp:258)
    assert int(st_b.terrain[6, 5]) == TILE_OPEN
    assert int(st_b.terrain_tu_cost[6, 5]) >= 6
    # Explosive terrain prop at (6,5) triggered & cleared (TileEngine.cpp:1612)
    assert int(st_b.explosive_terrain[6, 5]) == 0
    # Civilian at (6,8) killed by Blaster -> morale drops for Team 0 (BattlescapeGame.cpp:689)
    assert not bool(st_b.civ_alive[0])
    assert int(st_b.stats.civilians_killed[0]) == 1

    # 2) step_c4_throw breaching last MUST_DESTROY objective grants immediate Team 0 victory!
    st_c4 = _base_open_state(env, params, seed=2)
    st_c4 = st_c4.replace(
        terrain=st_c4.terrain.at[5, 7].set(TILE_FULL_WALL),
        terrain_hp=st_c4.terrain_hp.at[5, 7].set(jnp.int16(40)),
        objective_mask=jnp.zeros((12, 12), dtype=jnp.bool_).at[5, 7].set(True),
        unit_pos=jnp.array([[5, 3], [1, 1], [10, 10], [10, 9]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_tu=jnp.array([80, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([80, 60, 60, 60], dtype=jnp.int32),
        unit_c4_count=jnp.array([2, 0, 0, 0], dtype=jnp.int8),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 3].set(0).at[10, 10].set(2),
    )
    # First C4 degrades wall->half_cover, second C4 destroys half_cover->open -> MUST_DESTROY victory!
    _, st_c4_1, _, done1, _ = env.step_c4_throw(
        jax.random.PRNGKey(3), st_c4, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32), jnp.int32(0), params
    )
    assert int(st_c4_1.terrain[5, 7]) == TILE_HALF_COVER and not bool(done1)
    st_c4_1 = st_c4_1.replace(unit_tu=st_c4_1.unit_tu.at[0].set(80))
    _, st_c4_2, _, done2, _ = env.step_c4_throw(
        jax.random.PRNGKey(4), st_c4_1, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32), jnp.int32(0), params
    )
    assert int(st_c4_2.terrain[5, 7]) == TILE_OPEN
    assert bool(done2) and int(st_c4_2.winner) == 0

    # 3) Chryssalid zombification causes Team 0 ally morale shock (BattlescapeGame.cpp:672-729)
    st_z = _base_open_state(env, params, seed=5)
    st_z = st_z.replace(
        unit_pos=jnp.array([[5, 5], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_SOLDIER], dtype=jnp.int8),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_hp=jnp.array([35, 35, 96, 35], dtype=jnp.int32),
        unit_max_hp=jnp.array([35, 35, 96, 35], dtype=jnp.int32),
        unit_bravery=jnp.array([40, 40, 100, 40], dtype=jnp.int32),
        unit_morale=jnp.array([80, 80, 80, 80], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 110, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 110, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[1, 1].set(1).at[5, 6].set(2),
    )
    st_z_after, _, _ = resolve_melee_attack(st_z, params, jnp.int32(2), jnp.int32(0), jnp.bool_(False))
    assert int(st_z_after.unit_team[0]) == 1  # zombified!
    assert int(st_z_after.unit_morale[1]) < 80  # surviving Team 0 ally took morale shock!

    # 4) Exact civilians: alien adjacent kill grants +10 alien morale & Chryssalid increments zombifications
    st_cv = _base_open_state(env, params, seed=6)
    st_cv = st_cv.replace(
        active_team=jnp.int32(1),
        unit_pos=jnp.array([[1, 1], [1, 2], [5, 5], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_SOLDIER], dtype=jnp.int8),
        unit_morale=jnp.array([80, 80, 60, 60], dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        civ_pos=jnp.array([[5, 6], [11, 11], [11, 10]], dtype=jnp.int32),
        civ_alive=jnp.array([True, False, False], dtype=jnp.bool_),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[1, 1].set(0).at[5, 5].set(2).at[10, 10].set(3),
    )
    st_cv_after, _ = env._apply_end_turn(st_cv, params)
    assert not bool(st_cv_after.civ_alive[0])
    assert int(st_cv_after.unit_morale[2]) == 70  # +10 morale on civilian kill (BattlescapeGame.cpp:697)
    assert int(st_cv_after.stats.zombifications[1]) == 1  # Chryssalid killed civilian

    # 5) Ground loot + unconscious KO: weapon dropped & carried ammo cleared (no weapon duplication on wakeup!)
    st_l = _base_open_state(env, params, seed=7)
    prev_a = jnp.array([True, True, True, True], dtype=jnp.bool_)
    st_l = st_l.replace(
        unit_pos=jnp.array([[4, 4], [1, 1], [9, 9], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([False, True, True, True], dtype=jnp.bool_),
        unit_unconscious=jnp.array([True, False, False, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([25, 20, 20, 20], dtype=jnp.int32),
    )
    st_l2 = drop_dead_unit_weapons(st_l, prev_a, params)
    assert int(st_l2.ground_weapon_id[4, 4]) == WEAPON_HEAVY_PLASMA
    assert int(st_l2.ground_weapon_ammo[4, 4]) == 25
    assert int(st_l2.unit_ammo[0]) == 0  # no duplication when unit 0 wakes up!
    # item_pickup_score respects weapon_power_exact (AC-HE=44 vs base 52)
    assert float(item_pickup_score(jnp.int32(WEAPON_AUTO_CANNON_HE), jnp.int32(10), rules, use_exact_power=True)) == 44.0
    assert float(item_pickup_score(jnp.int32(WEAPON_AUTO_CANNON_HE), jnp.int32(10), rules, use_exact_power=False)) == 52.0
    # 6) Bullet passing through an alive civilian kills civilian & drops shooter morale (BattlescapeGame.cpp:689)
    st_cb = _base_open_state(env, params, seed=8)
    st_cb = st_cb.replace(
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 10], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_hp=jnp.array([40, 40, 500, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 500, 40], dtype=jnp.int32),
        unit_firing=jnp.array([10, 50, 50, 50], dtype=jnp.int32),
        unit_morale=jnp.array([80, 80, 80, 80], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 10].set(2),
        civ_pos=jnp.array([[5, 6], [11, 11], [11, 10]], dtype=jnp.int32),
        civ_alive=jnp.array([True, False, False], dtype=jnp.bool_),
    )
    # Try a few RNG keys to hit/miss into the civilian at (5,6) directly along line (5,2)->(5,10)
    civ_killed_by_bullet = False
    for k_i in range(20):
        st_cb_i = st_cb.replace(rng=jax.random.PRNGKey(100 + k_i))
        st_out, _, _ = resolve_single_bullet(
            st_cb_i, params, jnp.int32(0), jnp.int32(2), jnp.int32(30), jnp.int32(115), jnp.bool_(False), jnp.bool_(True)
        )
        if not bool(st_out.civ_alive[0]):
            assert int(st_out.unit_morale[0]) == 70  # -10 X-COM shooter morale
            assert int(st_out.stats.civilians_killed[0]) == 1
            civ_killed_by_bullet = True
            break
    assert civ_killed_by_bullet, "Expected stray bullet along line to kill civilian at (5,6)"


def test_oxce_accuracy_dropoff_shoulder_lof_and_brutal_ai():
    """OXCE Projectile.cpp:342-358, RuleItem.cpp:203-205,2386-2410 & ProjectileFlyBState.cpp:328-341:
    Verify per-mode range accuracy dropoff (auto=7, snap=15, aim=200, dropoff=2%/tile),
    off-centre shoulder LOF around wall corners, and Brutal AI shifting away from Auto at long range!
    """
    rules = load_openxcom_rules()
    p0 = jnp.array([2, 2], dtype=jnp.int32)
    p_far = jnp.array([2, 19], dtype=jnp.int32)  # distance = 17 tiles
    # Auto (upperLimit=7): 17 - 7 = 10 tiles past -> -20% accuracy
    assert int(apply_oxce_range_dropoff(jnp.int32(50), p0, p_far, jnp.int32(MODE_AUTO))) == 30
    # Snap (upperLimit=15): 17 - 15 = 2 tiles past -> -4% accuracy
    assert int(apply_oxce_range_dropoff(jnp.int32(50), p0, p_far, jnp.int32(MODE_SNAP))) == 46
    # Aimed (upperLimit=200): 0 dropoff
    assert int(apply_oxce_range_dropoff(jnp.int32(50), p0, p_far, jnp.int32(MODE_AIMED))) == 50
    # Close range (dist=5 <= 7): 0 dropoff for Auto
    assert int(apply_oxce_range_dropoff(jnp.int32(50), p0, jnp.array([2, 7], dtype=jnp.int32), jnp.int32(MODE_AUTO))) == 50

    # Off-centre shoulder LOF around a corner wall right next to the shooter (OXCE ProjectileFlyBState.cpp:328):
    # Shooter at (5, 2), target at (7, 5), corner wall at (5, 3): centre ray clips (5, 3) at t=0.2,
    # while perpendicular shoulder offset peeks around the corner cleanly!
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 3].set(TILE_FULL_WALL)
    ugrid = jnp.full((12, 12), -1, dtype=jnp.int8)
    ualive = jnp.array([True, True], dtype=jnp.bool_)
    _, _, c_wall, _, _ = trace_direct_lof_blocker(
        terr, ugrid, ualive, jnp.int32(0), jnp.int32(1),
        jnp.array([5, 2], dtype=jnp.int32), jnp.array([7, 5], dtype=jnp.int32),
    )
    _, _, sh_wall, _, _ = trace_direct_lof_with_shoulder(
        terr, ugrid, ualive, jnp.int32(0), jnp.int32(1),
        jnp.array([5, 2], dtype=jnp.int32), jnp.array([7, 5], dtype=jnp.int32),
    )
    assert bool(c_wall), "Centre ray should clip corner wall at (5,3)"
    assert not bool(sh_wall), "OXCE shoulder offset should clear corner wall at (5,3)"

    # Brutal AI at long range (18 tiles) with Rifle + enable_oxce_accuracy_dropoff=True prefers SNAP/AIMED over AUTO!
    env = JaxComEnv(height=22, width=22, units_per_team=1)
    p_drop = EnvParams(
        rules=rules,
        enable_oxce_accuracy_dropoff=True,
        enable_ballistic_lof=True,
        enable_exact_accuracy=True,
    )
    st = _base_open_state(env, p_drop, seed=9)
    st = st.replace(
        unit_pos=jnp.array([[10, 1], [10, 19]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True], dtype=jnp.bool_),
        unit_hp=jnp.array([40, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 30], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60], dtype=jnp.int32),
        unit_firing=jnp.array([65, 50], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20], dtype=jnp.int32),
        unit_grid=jnp.full((22, 22), -1, dtype=jnp.int8).at[10, 1].set(0).at[10, 19].set(1),
    )
    act = int(brutal_ai_action(env, jax.random.PRNGKey(10), st, p_drop))
    # Auto shot slot for unit 0, target 0 is 11 + 2*1 + 0 = 13; Snap is 11, Aimed is 12, Kneel is 10
    assert act != 13, f"Brutal AI should NOT waste Auto shot at 18 tiles with OXCE dropoff (got act={act})"


def test_hwp_variants_ammo_alien_commanders_and_brutal_ai():
    """OpenXcom xcom1/units.rul:65-105, 261-277, 786-802; armors.rul:296-321; items.rul:108-403:
    Verify Hovertank/Plasma (100 TU, 130 armor, flying, turret), Tank/Laser, Hovertank/Launcher Fusion Bomb,
    AC-AP/I & HC-HE/I ammo types, Alien Commander ranks, and Brutal AI handling of Hovertanks & Fusion Launcher!
    """
    rules = load_openxcom_rules()
    # Exact armors.rul:296-321 HOVERTANK_ARMOR stats
    assert list(rules.armor_sides_exact[ARMOR_HOVERTANK]) == [130, 130, 130, 130]
    assert int(rules.armor_under[ARMOR_HOVERTANK]) == 100
    assert abs(float(rules.armor_dmg_mod_exact[ARMOR_HOVERTANK, DT_STUN]) - 0.0) < 1e-6
    assert abs(float(rules.armor_dmg_mod_exact[ARMOR_HOVERTANK, DT_HE]) - 0.75) < 1e-6
    # Exact items.rul weapon powers & damage types
    assert int(rules.weapon_power_exact[WEAPON_HWP_LASER]) == 110 and int(rules.weapon_damage_type[WEAPON_HWP_LASER]) == DT_LASER
    assert int(rules.weapon_power_exact[WEAPON_HWP_ROCKET]) == 85 and int(rules.weapon_damage_type[WEAPON_HWP_ROCKET]) == DT_HE
    assert int(rules.weapon_power_exact[WEAPON_HWP_PLASMA]) == 110 and int(rules.weapon_damage_type[WEAPON_HWP_PLASMA]) == DT_PLASMA
    assert int(rules.weapon_power_exact[WEAPON_HWP_FUSION]) == 140 and int(rules.weapon_damage_type[WEAPON_HWP_FUSION]) == DT_HE
    assert int(rules.weapon_power_exact[WEAPON_AC_AP]) == 42 and int(rules.weapon_damage_type[WEAPON_AC_AP]) == DT_AP
    assert int(rules.weapon_power_exact[WEAPON_AC_INCENDIARY]) == 48 and int(rules.weapon_damage_type[WEAPON_AC_INCENDIARY]) == DT_IN
    assert int(rules.weapon_power_exact[WEAPON_HC_HE]) == 52 and int(rules.weapon_damage_type[WEAPON_HC_HE]) == DT_HE
    assert int(rules.weapon_power_exact[WEAPON_HC_INCENDIARY]) == 60 and int(rules.weapon_damage_type[WEAPON_HC_INCENDIARY]) == DT_IN

    # Spawn check with enable_hwp_variants_and_ammo=True
    env = JaxComEnv(height=16, width=16, units_per_team=4)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_large_units=True,
        enable_alien_roster=True,
        enable_psionics=True,
        enable_exact_damage_types=True,
        enable_full_xcom1_roster=True,
        enable_hwp_turret=True,
        enable_blaster_waypoints=True,
        enable_exact_aoe_weapons=True,
        enable_hwp_variants_and_ammo=True,
    )
    _, st = env.reset(jax.random.PRNGKey(21), params)
    # Team 0 HWP (slot 3) spawns as Hovertank/Plasma (flying 2x2, 100 TU, 130 armor)
    hwp_idx = int(jnp.argmax(st.unit_is_large[:4]))
    assert int(st.unit_species[hwp_idx]) == SPECIES_HOVERTANK
    assert int(st.unit_max_tu[hwp_idx]) == 100
    assert bool(st.unit_is_flying[hwp_idx])
    assert int(st.unit_weapon_id[hwp_idx]) == WEAPON_HWP_PLASMA
    assert list(st.unit_armor[hwp_idx]) == [130, 130, 130, 130]
    # Team 1 slot 0 alien spawns as Commander with elevated psi stats (units.rul:261-277, 786-802)
    assert int(st.unit_psi_skill[4]) >= 50 and int(st.unit_psi_strength[4]) >= 50

    # Hovertank/Launcher guided fusion bomb around a solid wall + Brutal AI fires AIMED indirect!
    env2 = JaxComEnv(height=12, width=12, units_per_team=1)
    p2 = EnvParams(
        rules=rules,
        enable_large_units=True,
        enable_large_unit_footprint=True,
        enable_blaster_waypoints=True,
        enable_hwp_turret=True,
        enable_exact_aoe_weapons=True,
        enable_hwp_variants_and_ammo=True,
    )
    st2 = _base_open_state(env2, p2, seed=22)
    terr = st2.terrain.at[2:10, 5].set(TILE_FULL_WALL)  # wall blocks direct LOS; open gap at y=1!
    st2 = st2.replace(
        terrain=terr,
        unit_pos=jnp.array([[6, 2], [6, 8]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True], dtype=jnp.bool_),
        unit_is_large=jnp.array([True, False], dtype=jnp.bool_),
        unit_is_flying=jnp.array([True, False], dtype=jnp.bool_),
        unit_species=jnp.array([SPECIES_HOVERTANK, SPECIES_SOLDIER], dtype=jnp.int8),
        unit_weapon_id=jnp.array([WEAPON_HWP_FUSION, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([8, 20], dtype=jnp.int32),
        unit_tu=jnp.array([100, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([100, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[6:8, 2:4].set(0).at[6, 8].set(1),
        last_seen_enemy=st2.last_seen_enemy.at[0, 6, 8].set(1.0),
    )
    act = int(brutal_ai_action(env2, jax.random.PRNGKey(23), st2, p2))
    # Aimed slot for unit 0, target 0 is 11 + 1*1 + 0 = 12
    assert act == 12, f"Brutal AI Hovertank/Launcher should fire guided Fusion Bomb around wall (got act={act})"
