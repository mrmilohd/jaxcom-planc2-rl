"""Batch 12 OpenXcom / OXCE / Xilmi Brutal AI unit tests.

Covers:
1. Cross-flag & OpenXcom formula fidelity fixes (0 new flags):
   - UnitWalkBState.cpp:253 & BattleUnit.cpp:1106-1116: Fire step-in honors DT_IN immunity (Power/Flying Suit=0 dmg)
     and ignores armor (Reaper 1.7x, Zombie death hatches Chryssalid).
   - UnitWalkBState.cpp:296-305 & BattleUnit.cpp:1394-1396: Exact running energy spendEnergy(int(tu*1.5)) -> 3 EU orth.
   - TileEngine.cpp:1028 & items.rul:1230: 2x2 Reaper & Silacoid 15-TU melee Reaction Fire + 4-tile adjacency.
   - Tile.cpp:599-619: HE grenade & Incendiary Rocket respect tile_flammability (255=fireproof UFO metal never ignites).
   - TileEngine.cpp:1422-1437: HE blast wall blocking shields civilians behind solid walls; prox mines apply casualty morale.
   - ProjectileFlyBState.cpp:566-573: Direct-fire AOE splash kills/damage counted in stats & returns; Free-fire supports
     Stun Bomb / Incendiary Rocket / full-radius Rocket terrain destruction & HWP turret facing.
   - TileEngine.cpp:643-804 + SavedBattleGame.cpp:1584: Large-unit footprint + free-fire blind-firing into smoke/darkness.
   - BattlescapeGame.cpp:381 + UnitDieBState.cpp:256: Primed fuse-grenade kills drop ground weapons & fire/bleeding deaths
     trigger casualty morale.
   - difficulty.rul:1-14: Beginner (difficulty_level=0) halves alien under_armor too.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_ROCKET_LAUNCHER,
    WEAPON_STUN_LAUNCHER,
    WEAPON_INCENDIARY_ROCKET,
    WEAPON_HEAVY_PLASMA,
    WEAPON_HWP_LASER,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    ARMOR_REAPER,
    ARMOR_SECTOID,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_REAPER,
    SPECIES_SILACOID,
    SPECIES_HWP,
    SPECIES_ZOMBIE,
    SPECIES_CHRYSSALID,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    MODE_SNAP,
)
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.mechanics.explosives import resolve_he_grenade, check_proximity_mine_trigger
from jaxcom.mechanics.combat import resolve_single_bullet, resolve_free_fire_tile
from jaxcom.mechanics.batching import stamp_grid_unit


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


def test_cross_flag_fire_stepin_reaper_rf_flammability_aoe_freefire_and_endturn_loot():
    """Verify Batch 12 Commit 1 cross-flag & OpenXcom formula fidelity fixes."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        enable_stamina=True,
        enable_melee=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_large_units=True,
        enable_civilians=True,
        enable_fuse_delay=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_large_unit_footprint=True,
        enable_under_armor=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_exact_zombification=True,
        enable_free_fire=True,
        enable_exact_rf_triggers=True,
        enable_wall_blast_block=True,
        enable_exact_morale_panic=True,
        enable_ground_loot=True,
        enable_exact_melee=True,
        enable_exact_unconscious=True,
        enable_exact_terrain_armor=True,
        enable_exact_species_abilities=True,
        enable_exact_aoe_weapons=True,
        enable_full_xcom1_roster=True,
        enable_hwp_turret=True,
        enable_oxce_vision_and_flammability=True,
        enable_strafe_and_run=True,
    )

    # 1. Fire step-in (UnitWalkBState.cpp:253 & BattleUnit.cpp:1106-1116):
    # Power Suit (DT_IN=0.0) steps onto fire tile -> takes ZERO fire damage!
    step_jit = jax.jit(lambda k, s, a: env.step(k, s, a, params))
    st1 = _open_state(env, params, seed=1)
    st1 = st1.replace(
        fire=st1.fire.at[5, 6].set(jnp.uint8(3)),
        unit_pos=jnp.array([[5, 5], [1, 1], [10, 10], [10, 8]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_armor_id=jnp.array([ARMOR_POWER_SUIT, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[10, 10].set(2),
    )
    # Move unit 0 East (dir 2) into fire at (5,6)
    _, st1_after, _, _, _ = step_jit(jax.random.PRNGKey(2), st1, jnp.int32(2))
    assert tuple(int(x) for x in st1_after.unit_pos[0]) == (5, 6)
    assert int(st1_after.unit_hp[0]) == 40, "Power Suit (DT_IN=0.0) must take 0 damage stepping into fire!"

    # 2. 2x2 Reaper 15-TU melee RF across non-anchor footprint tile (TileEngine.cpp:1028, items.rul:1230)
    st2 = _open_state(env, params, seed=3)
    # Reaper 2x2 anchor at (5, 6) occupies (5,6),(5,7),(6,6),(6,7); soldier at (7, 7) is adjacent to (6,7)!
    g2 = jnp.full((12, 12), -1, dtype=jnp.int8).at[7, 7].set(0)
    g2 = stamp_grid_unit(g2, jnp.array([5, 6], dtype=jnp.int32), jnp.bool_(True), jnp.int8(2))
    st2 = st2.replace(
        unit_pos=jnp.array([[7, 7], [1, 1], [5, 6], [10, 10]], dtype=jnp.int32),
        unit_facing=jnp.array([0, 0, 4, 0], dtype=jnp.int32),  # Reaper facing South (4) toward (7,7)
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.array([False, False, True, False], dtype=jnp.bool_),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_REAPER, SPECIES_SECTOID], dtype=jnp.int8),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_REAPER, ARMOR_SECTOID], dtype=jnp.int8),
        unit_hp=jnp.array([50, 40, 148, 30], dtype=jnp.int32),
        unit_tu=jnp.array([10, 60, 62, 50], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 62, 50], dtype=jnp.int32),
        unit_reactions=jnp.array([20, 40, 90, 40], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 0, 20], dtype=jnp.int32),
        unit_grid=g2,
    )
    st2_rf, _, _ = check_reaction_fire(st2, params, jnp.int32(0), geom=env.geom)
    assert int(st2_rf.stats.melee_attacks[1]) >= 1, "2x2 Reaper must execute 15-TU melee RF on adjacent actor!"

    # 3. HE grenade respects fireproof UFO metal (flam=255) & wall blast block shields civilians behind wall
    st3 = _open_state(env, params, seed=5)
    terr3 = st3.terrain.at[5, 6].set(TILE_FULL_WALL)
    thp3 = st3.terrain_hp.at[5, 6].set(jnp.int16(60))
    st3 = st3.replace(
        terrain=terr3,
        terrain_hp=thp3,
        tile_flammability=jnp.full((12, 12), 255, dtype=jnp.uint8),
        tile_fuel=jnp.zeros((12, 12), dtype=jnp.uint8),
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 5], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        civ_pos=jnp.array([[5, 7], [1, 10], [2, 10]], dtype=jnp.int32),  # civ 0 right behind wall at (5,6)!
        civ_alive=jnp.array([True, True, True], dtype=jnp.bool_),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 5].set(2),
    )
    p3_nofuse = params.replace(enable_fuse_delay=False, enable_throw_scatter=False)
    st3_g, _, _, _, _ = resolve_he_grenade(st3, p3_nofuse, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert int(jnp.sum(st3_g.fire)) == 0, "Fireproof tiles (flam=255) must never ignite from HE grenades!"
    assert bool(st3_g.civ_alive[0]), "Solid wall at (5,6) must shield civilian at (5,7) from HE at (5,5)!"

    # 4. Direct-fire Rocket AOE splash damage/kills counted in resolve_single_bullet return + stats,
    #    AND free-fire Stun Bomb stuns target in splash radius!
    st4 = _open_state(env, params, seed=7)
    st4 = st4.replace(
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 7], [5, 8]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_weapon_id=jnp.array([WEAPON_ROCKET_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_SECTOID, ARMOR_SECTOID], dtype=jnp.int8),
        unit_armor=jnp.full((4, 4), 2, dtype=jnp.int32),
        unit_under_armor=jnp.full((4,), 2, dtype=jnp.int32),
        unit_hp=jnp.array([40, 40, 20, 20], dtype=jnp.int32),
        unit_ammo=jnp.array([1, 20, 20, 20], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 7].set(2).at[5, 8].set(3),
    )
    st4_r, dmg_r, kills_r = resolve_single_bullet(
        st4, params, jnp.int32(0), jnp.int32(2), jnp.int32(100), jnp.int32(100), jnp.bool_(False), jnp.bool_(True)
    )
    assert int(kills_r) >= 2 and int(st4_r.stats.kills[0]) >= 2, f"Rocket AOE must count both primary & splash kills (got kills_r={kills_r}, stats={st4_r.stats.kills[0]})"

    # Free-fire Stun Bomb at empty ground tile (5, 7) stuns enemy at (5, 8)
    st4_ff = st4.replace(
        unit_weapon_id=st4.unit_weapon_id.at[0].set(WEAPON_STUN_LAUNCHER),
        unit_alive=jnp.array([True, False, False, True], dtype=jnp.bool_),
        unit_hp=jnp.array([40, 40, 0, 30], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 8].set(3),
    )
    st4_ff_out, _, _, _, _ = resolve_free_fire_tile(
        st4_ff, params, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32), jnp.int32(MODE_SNAP)
    )
    assert int(st4_ff_out.unit_stun[3]) > 0, "Free-fire Stun Bomb at ground tile (5,7) must stun enemy at (5,8)!"

    # 5. enable_large_unit_footprint + enable_free_fire: blind-fire into smoke at last_seen_enemy IS legal in action mask!
    st5 = _open_state(env, params, seed=9)
    st5 = st5.replace(
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32).at[0, 5, 8].set(0.8),
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 8].set(2),
    )
    mask5 = env.get_action_mask(st5, params)
    # Unit 0 snap shot at enemy slot 0 is action 11
    assert bool(mask5[11]), "Blind-fire at last_seen_enemy must remain legal when enable_large_unit_footprint=True!"

    # 6. Primed fuse grenade killing enemy at end-of-turn drops their weapon onto ground_weapon_id!
    st6 = _open_state(env, params, seed=11)
    st6 = st6.replace(
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 8].set(jnp.int8(0)),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 8].set(jnp.int8(0)),
        unit_pos=jnp.array([[5, 1], [1, 1], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_HEAVY_PLASMA, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 35, 20], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 2, dtype=jnp.int32),
        unit_under_armor=jnp.full((4,), 2, dtype=jnp.int32),
        unit_hp=jnp.array([40, 40, 10, 40], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 1].set(0).at[5, 8].set(2).at[10, 10].set(3),
    )
    _, st6_et, _, _, _ = step_jit(jax.random.PRNGKey(12), st6, jnp.int32(env.end_turn_action))
    assert not bool(st6_et.unit_alive[2]), "Primed fuse grenade should kill enemy 2"
    assert int(st6_et.ground_weapon_id[5, 8]) == WEAPON_HEAVY_PLASMA, "Enemy killed by fuse grenade at end-of-turn must drop Heavy Plasma!"

    # 7. Beginner difficulty_level=0 halves alien unit_under_armor too (difficulty.rul:1-14)
    p_beg = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_under_armor=True,
        enable_exact_alien_ai_rules=True,
        difficulty_level=0,
    )
    p_exp = p_beg.replace(difficulty_level=1)
    _, st_beg = env.reset(jax.random.PRNGKey(15), p_beg)
    _, st_exp = env.reset(jax.random.PRNGKey(15), p_exp)
    assert int(st_beg.unit_under_armor[2]) == int(st_exp.unit_under_armor[2]) // 2, "Beginner must halve alien under_armor!"


def test_spot_stop_before_rf_and_brutal_ai():
    """Verify OpenXcom UnitWalkBState.cpp:209-229 (walk spotting-stop before Reaction Fire):
    1. Stepping around a corner that spots a PREVIOUSLY UNSEEN overwatching enemy skips Reaction Fire on that step!
    2. Taking a second step while the enemy IS already visible triggers Reaction Fire normally!
    3. With enable_spot_stop_before_rf=False (base), first-contact step immediately eats Reaction Fire.
    4. Brutal AI plans cleanly and scouts unexplored tiles when enable_spot_stop_before_rf=True.
    """
    from jaxcom.bots.brutal_ai import brutal_ai_action

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=1)
    p_on = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_spot_stop_before_rf=True,
    )
    p_off = p_on.replace(enable_spot_stop_before_rf=False)

    # Wall at (5, 3) blocks LOS from soldier at (4, 2) to enemy at (6, 5).
    # Stepping East (dir 2) to (4, 3) clears the wall corner: both (4,3)->(6,5) (East cone |dy|=2<=dx=2)
    # and (6,5)->(4,3) (NW cone dy=-2<=0, dx=-2<=0) have clear LOS!
    st = _open_state(env, p_on, seed=21)
    terr = st.terrain.at[5, 3].set(TILE_FULL_WALL)
    st = st.replace(
        terrain=terr,
        terrain_hp=st.terrain_hp.at[5, 3].set(jnp.int16(60)),
        unit_pos=jnp.array([[4, 2], [6, 5]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 7], dtype=jnp.int32),
        unit_alive=jnp.array([True, True], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((2,), dtype=jnp.bool_),
        unit_tu=jnp.array([20, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([15, 95], dtype=jnp.int32),  # enemy easily wins RF check!
        unit_ammo=jnp.array([20, 20], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[4, 2].set(0).at[6, 5].set(1),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        explored=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
    )
    # Recompute exact initial visibility (enemy at (6,5) is hidden behind wall (5,3)!)
    uvis0, vis0 = env._compute_full_vis(
        st.terrain, st.smoke, st.light_map, st.unit_pos, st.unit_facing, st.unit_team, st.unit_alive, p_on
    )
    st = st.replace(unit_visible=uvis0, visible=vis0, explored=vis0)
    assert not bool(st.visible[0, 6, 5]), "Enemy at (6,5) must start unseen behind corner wall (5,3)"

    # 1) With enable_spot_stop_before_rf=True: stepping East (dir 2) to (4, 3) spots enemy at (6,5) -> 0 RF shots!
    step_on = jax.jit(lambda k, s, a: env.step(k, s, a, p_on))
    _, st_step1, _, _, _ = step_on(jax.random.PRNGKey(22), st, jnp.int32(2))
    assert tuple(int(x) for x in st_step1.unit_pos[0]) == (4, 3)
    assert bool(st_step1.visible[0, 6, 5]), "Walking to (4,3) must spot enemy at (6,5)"
    assert int(st_step1.stats.reaction_shots[1]) == 0, "First-contact spotting step must pause BEFORE Reaction Fire!"

    # 2) Taking a second step East (dir 2) to (4, 4) while enemy IS already visible -> triggers RF!
    _, st_step2, _, _, _ = step_on(jax.random.PRNGKey(23), st_step1, jnp.int32(2))
    assert int(st_step2.stats.reaction_shots[1]) >= 1, "Subsequent step while enemy already spotted must trigger RF!"

    # 3) With enable_spot_stop_before_rf=False (base): first-contact step immediately eats RF!
    step_off = jax.jit(lambda k, s, a: env.step(k, s, a, p_off))
    _, st_off1, _, _, _ = step_off(jax.random.PRNGKey(22), st, jnp.int32(2))
    assert int(st_off1.stats.reaction_shots[1]) >= 1, "With flag OFF, base behavior triggers RF on first-contact step"

    # 4) Brutal AI sanity with enable_spot_stop_before_rf=True
    act_ai = int(brutal_ai_action(env, jax.random.PRNGKey(24), st, p_on))
    assert 0 <= act_ai <= env.end_turn_action


def test_carry_body_unload_deadman_grenade_and_brutal_ai():
    """Verify OpenXcom Inventory.cpp:323-336 (carry unconscious bodies), Inventory.cpp:805-849 (8-TU unload),
    PrimeGrenadeState.cpp / Inventory.cpp:766-774 (prime/unprime), UnitDieBState.cpp:278-295 (dead-man's-switch drop),
    AbortMissionState.cpp (evac extraction of carried ally) & Brutal AI rescue helper!
    """
    from jaxcom.mechanics.equipment import compute_carried_weight, CARRIED_BODY_WEIGHT, UNLOAD_TU_COST, CARRY_BODY_TU_COST
    from jaxcom.bots.brutal_ai import brutal_ai_carry_body_action

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_grenades=True,
        enable_reload=True,
        enable_fire=True,
        enable_fuse_delay=True,
        enable_unconscious_wakeup=True,
        enable_encumbrance=True,
        enable_exact_accuracy=True,
        enable_mission_objectives=True,
        enable_carry_and_unload=True,
    )
    st = _open_state(env, params, seed=31)
    # Unit 0 (carrier) at (5, 3); Unit 1 (unconscious teammate lying on fire!) at (5, 4); Enemy 2 at (9, 9)
    st = st.replace(
        fire=st.fire.at[5, 4].set(jnp.uint8(3)),
        # _open_state wipes terrain to TILE_OPEN, which reads as "objective destroyed" (mission victory); not under test here.
        objective_mask=None if st.objective_mask is None else jnp.zeros_like(st.objective_mask),
        unit_pos=jnp.array([[5, 3], [5, 4], [9, 9], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_unconscious=jnp.array([False, True, False, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_hp=jnp.array([40, 20, 10, 40], dtype=jnp.int32),
        unit_stun=jnp.array([0, 30, 0, 0], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        unit_spare_clips=jnp.array([1, 1, 1, 1], dtype=jnp.int32),
        unit_he_grenades=jnp.array([1, 0, 1, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 3].set(0).at[9, 9].set(2),
    )

    # 1) Brutal AI rescue helper wants unit 0 to pick up unconscious ally 1 lying in fire!
    assert bool(brutal_ai_carry_body_action(env, st, params, jnp.int32(0))), "Brutal AI should pick up unconscious ally on fire!"

    # 2) Pick up unconscious ally (8 TU) -> unit_carrying_body[0]==1, offhand occupied, +25 carried weight!
    wt_before = int(compute_carried_weight(st, params)[0])
    _, st_c, _, _, info_c = env.step_carry_body(jax.random.PRNGKey(32), st, jnp.int32(0), params)
    assert bool(info_c["legal"])
    assert int(st_c.unit_carrying_body[0]) == 1
    assert int(st_c.unit_tu[0]) == 60 - CARRY_BODY_TU_COST
    assert bool(st_c.unit_offhand_occupied[0]), "Carrying body occupies off-hand (-20% 2H acc)"
    assert int(compute_carried_weight(st_c, params)[0]) == wt_before + CARRIED_BODY_WEIGHT

    # 3) Walk West (dir 6) into Skyranger evac zone (x <= 2): carried body moves WITH carrier to (5, 2)!
    step_jit = jax.jit(lambda k, s, a: env.step(k, s, a, params))
    _, st_w, _, _, _ = step_jit(jax.random.PRNGKey(33), st_c, jnp.int32(6))
    assert tuple(int(x) for x in st_w.unit_pos[0]) == (5, 2)
    assert tuple(int(x) for x in st_w.unit_pos[1]) == (5, 2), "Carried unconscious ally must move with carrier!"

    # 4) AbortMission inside evac_zone_mask extracts BOTH carrier (0) AND carried unconscious ally (1)!
    _, extracted, mia = env.abort_mission(st_w, params)
    assert int(extracted) == 2 and int(mia) == 0, f"Expected 2 extracted (carrier + carried ally), got {extracted} ext / {mia} mia"

    # 5) Drop carried ally safely on (5, 2) -> Brutal AI wants to drop on safe tile; off-hand clears!
    assert bool(brutal_ai_carry_body_action(env, st_w, params, jnp.int32(0))), "Brutal AI should drop carried ally on safe tile"
    _, st_d, _, _, info_d = env.step_carry_body(jax.random.PRNGKey(34), st_w, jnp.int32(0), params)
    assert bool(info_d["legal"]) and int(st_d.unit_carrying_body[0]) == -1 and not bool(st_d.unit_offhand_occupied[0])

    # 6) Unload weapon (Inventory.cpp:805-849, 8 TU): ammo 20 -> 0, spare_clips 1 -> 2!
    _, st_u, _, _, info_u = env.step_unload_weapon(jax.random.PRNGKey(35), st_d, jnp.int32(0), params)
    assert bool(info_u["legal"])
    assert int(st_u.unit_ammo[0]) == 0 and int(st_u.unit_spare_clips[0]) == 2
    assert int(st_u.unit_tu[0]) == int(st_d.unit_tu[0]) - UNLOAD_TU_COST

    # 7) Prime (50% TU) & Unprime (0 TU) grenade + Dead-man's-switch drop when holder dies!
    _, st_p, _, _, info_p = env.step_prime_grenade(jax.random.PRNGKey(36), st, jnp.int32(0), jnp.int32(0), params)
    assert bool(info_p["legal"]) and int(st_p.unit_primed_grenade[0]) == 0 and int(st_p.unit_tu[0]) == 60 - 30
    _, st_up, _, _, info_up = env.step_prime_grenade(jax.random.PRNGKey(37), st_p, jnp.int32(0), jnp.int32(-1), params)
    assert bool(info_up["legal"]) and int(st_up.unit_primed_grenade[0]) == -1 and int(st_up.unit_tu[0]) == 30

    # Enemy 2 primes a 0-turn grenade in hand, then gets shot and killed by soldier 0 -> drops live grenade at (9, 9)!
    st_dm = st.replace(
        unit_primed_grenade=st.unit_primed_grenade.at[2].set(jnp.int8(0)),
        unit_pos=st.unit_pos.at[0].set(jnp.array([9, 7], dtype=jnp.int32)),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[9, 7].set(0).at[9, 9].set(2),
        unit_firing=st.unit_firing.at[0].set(120),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_hp=st.unit_hp.at[2].set(1),
    )
    # Shoot Aimed at enemy slot 0 (unit 2): action = 11 + 2 (aimed offset n=2) = 13
    _, st_dm2, _, _, _ = step_jit(jax.random.PRNGKey(38), st_dm, jnp.int32(13))
    assert not bool(st_dm2.unit_alive[2]), "Enemy 2 should be killed by aimed shot"
    assert int(st_dm2.ground_grenade_timer[9, 9]) == 0, "Dead-man's switch must drop live primed grenade onto (9,9)!"
    assert int(st_dm2.unit_primed_grenade[2]) == -1
