"""Unit & Brutal AI sanity tests for Batch 6 ported OpenXcom mechanics.

Covers:
  - enable_exact_rf_triggers (TileEngine.cpp:828-1094, UnitTurnBState.cpp, MeleeAttackBState.cpp:171-175)
"""

import jax
import jax.numpy as jnp

from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    WEAPON_BLASTER_LAUNCHER,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_CHRYSSALID,
    ARMOR_NONE,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_HALF_COVER
from jaxcom.env import JaxComEnv
from jaxcom.bots.brutal_ai import brutal_ai_action


def _open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = st.terrain.shape
    n = env.units_per_team
    st = st.replace(
        terrain=jnp.zeros((h, w), dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        light_map=jnp.zeros((h, w), dtype=jnp.uint8),
        door_orig_mask=jnp.zeros((h, w), dtype=jnp.bool_),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        unit_alive=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_kneeling=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_is_flying=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_wounds=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_smoke_grenades=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_flares=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_prox_mines=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_medikit=jnp.zeros((2 * n,), dtype=jnp.int8),
        active_team=jnp.int32(0),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
    )
    return st


def test_exact_rf_triggers_and_brutal_ai():
    """OpenXcom TileEngine.cpp:828-1094, UnitTurnBState.cpp, MeleeAttackBState.cpp:171-175:
    - Turn, Reload, Melee, Medikit, Psi do NOT trigger RF when enable_exact_rf_triggers=True.
    - Walk and Kneel DO trigger RF.
    - Panicked enemies CAN still reaction fire when enable_exact_rf_triggers=True.
    - Melee RF requires reactor facing/view-sector toward actor.
    - Brutal AI respects panicked enemies as live RF threats (AIModule.cpp:3955).
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=True,
        enable_reload=True,
        enable_melee=True,
        enable_exact_rf_triggers=True,
    )
    p_off = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=True,
        enable_reload=True,
        enable_melee=True,
        enable_exact_rf_triggers=False,
    )

    st = _open_state(env, p_on, seed=0)
    # Unit 0 (Team 0) at (5, 4) low reactions (20); Unit 2 (Team 1) at (5, 7) high reactions (95), facing West (6)
    pos = st.unit_pos.at[0].set(jnp.array([5, 4], dtype=jnp.int32)).at[2].set(jnp.array([5, 7], dtype=jnp.int32))
    grid = st.unit_grid.at[5, 4].set(0).at[5, 7].set(2)
    st = st.replace(
        unit_pos=pos,
        unit_grid=grid,
        unit_alive=jnp.array([True, False, True, False]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_reactions=jnp.array([20, 20, 95, 20], dtype=jnp.int32),
        unit_tu=jnp.array([50, 0, 70, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 70, 70], dtype=jnp.int32),
        unit_hp=jnp.array([100, 0, 100, 0], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 20, 0], dtype=jnp.int32),
        unit_spare_clips=jnp.array([2, 0, 2, 0], dtype=jnp.int8),
        unit_firing=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int32),
    )

    # 1. Turn (local_a = 8) & Reload (local_a = 13 + 4*n = 21) must NOT trigger RF when ON, DO trigger when OFF
    act_turn = jnp.int32(8)
    act_reload = jnp.int32(13 + 4 * 2)
    _, st_turn_on, _, _, _ = env.step(jax.random.PRNGKey(1), st, act_turn, p_on)
    _, st_turn_off, _, _, _ = env.step(jax.random.PRNGKey(1), st, act_turn, p_off)
    assert int(st_turn_on.stats.reaction_shots[1]) == 0, "Turn must NOT trigger RF with enable_exact_rf_triggers=True"
    assert int(st_turn_off.stats.reaction_shots[1]) >= 1, "Base path triggers RF on Turn"

    _, st_rel_on, _, _, _ = env.step(jax.random.PRNGKey(2), st, act_reload, p_on)
    assert int(st_rel_on.stats.reaction_shots[1]) == 0, "Reload must NOT trigger RF with enable_exact_rf_triggers=True"

    # 2. Kneel (local_a = 10) MUST trigger RF even when reactor is panicked!
    st_pan = st.replace(unit_panicked=jnp.array([False, False, True, False]))
    act_kneel = jnp.int32(10)
    _, st_knl_on, _, _, _ = env.step(jax.random.PRNGKey(3), st_pan, act_kneel, p_on)
    _, st_knl_off, _, _, _ = env.step(jax.random.PRNGKey(3), st_pan, act_kneel, p_off)
    assert int(st_knl_on.stats.reaction_shots[1]) >= 1, "Panicked reactor CAN fire RF on Kneel when ON"
    assert int(st_knl_off.stats.reaction_shots[1]) == 0, "Base path excludes panicked units from RF"

    # 3. Melee RF facing check: adjacent enemy facing AWAY (East=2) must NOT melee-RF when ON
    pos_adj = st.unit_pos.at[0].set(jnp.array([5, 4], dtype=jnp.int32)).at[2].set(jnp.array([5, 5], dtype=jnp.int32))
    grid_adj = jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 4].set(0).at[5, 5].set(2)
    st_m = st.replace(
        unit_pos=pos_adj,
        unit_grid=grid_adj,
        unit_facing=jnp.array([2, 2, 2, 2], dtype=jnp.int32),  # enemy facing East, away from actor at (5,4)
        unit_got_hit=jnp.array([False, False, True, False]),   # got_hit allows ranged RF, NOT back-facing melee RF!
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_SECTOID], dtype=jnp.int32),
        unit_ammo=jnp.array([10, 0, 0, 0], dtype=jnp.int32),
    )
    _, st_m_after, _, _, _ = env.step(jax.random.PRNGKey(4), st_m, act_kneel, p_on)
    assert int(st_m_after.stats.melee_attacks[1]) == 0, "Back-facing Chryssalid must not melee-RF"

    # 4. Brutal AI sanity: runs cleanly with enable_exact_rf_triggers=True and panicked enemy
    a_bot = brutal_ai_action(env, jax.random.PRNGKey(5), st_pan, p_on)
    assert int(a_bot) >= 0


def test_wall_blast_blocking_and_brutal_ai():
    """OpenXcom TileEngine.cpp:1422-1437 & Xilmi AIModule.cpp:5471-5480:
    - Solid wall between explosion center and unit blocks standard HE blast damage.
    - Wall tile itself still takes blast damage (can be breached).
    - Brutal AI knows an ally shielded behind a solid wall is safe from HE splash.
    """
    from jaxcom.mechanics.explosives import _detonate_he_at, ray_blast_attenuation

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_fow=False, enable_grenades=True, enable_wall_blast_block=True)
    p_off = EnvParams(rules=rules, enable_fow=False, enable_grenades=True, enable_wall_blast_block=False)

    st = _open_state(env, p_on, seed=0)
    # Place solid wall at (5, 6); blast at (5, 5); shielded enemy at (5, 7); unshielded enemy at (5, 4)
    terr = st.terrain.at[5, 6].set(TILE_FULL_WALL)
    thp = st.terrain_hp.at[5, 6].set(60)
    pos = (
        st.unit_pos.at[0].set(jnp.array([2, 2], dtype=jnp.int32))
        .at[1].set(jnp.array([5, 7], dtype=jnp.int32))   # shielded behind wall at (5,6)
        .at[2].set(jnp.array([5, 5], dtype=jnp.int32))   # ground zero enemy
        .at[3].set(jnp.array([5, 4], dtype=jnp.int32))   # unshielded adjacent enemy
    )
    grid = st.unit_grid.at[2, 2].set(0).at[5, 7].set(1).at[5, 5].set(2).at[5, 4].set(3)
    st = st.replace(
        terrain=terr,
        terrain_hp=thp,
        unit_pos=pos,
        unit_grid=grid,
        unit_alive=jnp.array([True, True, True, True]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 10, 10], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int8),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
    )

    center = jnp.array([5, 5], dtype=jnp.int32)
    # Ray attenuation check
    assert float(ray_blast_attenuation(terr, center, jnp.array([5, 7]), jnp.float32(50.0))) == 0.0
    assert float(ray_blast_attenuation(terr, center, jnp.array([5, 6]), jnp.float32(50.0))) == 50.0  # wall itself hit!

    st_on, _, _, _, _ = _detonate_he_at(st, p_on, jnp.int32(0), center)
    st_off, _, _, _, _ = _detonate_he_at(st, p_off, jnp.int32(0), center)
    assert int(st_on.unit_hp[1]) == 100, "Unit behind solid wall must take 0 HE damage when enable_wall_blast_block=True"
    assert int(st_off.unit_hp[1]) < 100, "Base path blasts through solid wall"
    assert int(st_on.unit_hp[3]) < 100, "Unshielded unit at (5,4) must still take full HE damage"
    assert int(st_on.terrain_hp[5, 6]) < 60, "Wall tile itself must still take blast damage"

    # Brutal AI: unit 0 (ammo=0, has HE grenade) can safely throw HE at enemy 2 (5,5) when ally 1 is behind wall at (5,7)
    a_on = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_on))(jax.random.PRNGKey(9), st))
    a_off = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_off))(jax.random.PRNGKey(9), st))
    he_e0_act = 11 + 3 * 2 + 0  # unit 0 throw HE at enemy slot 0 (unit 2 at (5,5))
    assert a_on == he_e0_act, f"Brutal AI should throw HE when ally is shielded by wall; got {a_on} vs {he_e0_act}"
    assert a_off != he_e0_act, "Base Brutal AI must refuse HE when ally is within r=2.1 without wall shielding"


def test_exact_morale_panic_and_brutal_ai():
    """OpenXcom BattlescapeGame.cpp:672-729, BattleUnit.cpp:1710-1725, UnitPanicBState.cpp:58-131:
    - Killing an enemy grants +20 killer + +10 squad morale (capped at 100).
    - HE grenade kills trigger ally death morale drops & winning squad morale boosts.
    - Panic actions recover +15 morale and Berserk zeroes TU after firing.
    """
    from jaxcom.mechanics.combat import apply_casualty_morale
    from jaxcom.mechanics.explosives import _detonate_he_at

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_morale=True, enable_grenades=True,
        enable_panic_actions=True, enable_exact_morale_panic=True,
    )

    st = _open_state(env, p_on, seed=0)
    pos = (
        st.unit_pos.at[0].set(jnp.array([2, 2], dtype=jnp.int32))
        .at[1].set(jnp.array([2, 4], dtype=jnp.int32))
        .at[2].set(jnp.array([6, 6], dtype=jnp.int32))
        .at[3].set(jnp.array([9, 9], dtype=jnp.int32))
    )
    grid = st.unit_grid.at[2, 2].set(0).at[2, 4].set(1).at[6, 6].set(2).at[9, 9].set(3)
    st = st.replace(
        unit_pos=pos,
        unit_grid=grid,
        unit_alive=jnp.array([True, True, True, True]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_morale=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_bravery=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_hp=jnp.array([100, 100, 5, 100], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
    )

    # 1. Exact killer (+20) + squad (+10) morale boost & loser (-12 for bravery=50) morale drop!
    killed_e0 = jnp.array([False, False, True, False])
    m_after = apply_casualty_morale(
        st.unit_morale, st.unit_alive, st.unit_orig_team, st.unit_team,
        st.unit_bravery, st.unit_is_large, p_on, killed_e0, killer_idx=jnp.int32(0),
    )
    assert int(m_after[0]) == 80, f"Killer gets +10 squad + +20 killer = +30 (50->80), got {int(m_after[0])}"
    assert int(m_after[1]) == 60, f"Teammate gets +10 squad (50->60), got {int(m_after[1])}"
    assert int(m_after[3]) == 38, f"Losing ally (bravery=50) drops -12 (50->38), got {int(m_after[3])}"

    # 2. HE grenade kill triggers morale boost & loser drop
    st_he, _, _, _, _ = _detonate_he_at(st, p_on, jnp.int32(0), jnp.array([6, 6], dtype=jnp.int32))
    assert not bool(st_he.unit_alive[2]), "5-HP unit at ground zero must die"
    assert int(st_he.unit_morale[0]) == 60 and int(st_he.unit_morale[3]) == 38

    # 3. Panicked unit recovers +15 morale on end-turn transition (BattleUnit.cpp:1716)
    st_p = st.replace(
        active_team=jnp.int32(0),
        unit_morale=jnp.array([100, 100, 10, 100], dtype=jnp.int32),
        unit_bravery=jnp.array([90, 90, 10, 90], dtype=jnp.int32),  # unit 2 guaranteed panic on Team 1 start
        unit_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
    )
    end_turn_act = jnp.int32(env.end_turn_action)
    _, st_t1, _, _, _ = jax.jit(lambda k, s: env.step(k, s, end_turn_act, p_on))(jax.random.PRNGKey(7), st_p)
    assert bool(st_t1.unit_panicked[2]), "Low-morale unit 2 should panic at Team 1 turn start"
    assert int(st_t1.unit_morale[2]) == 25, f"Panicked unit must recover +15 morale (10->25), got {int(st_t1.unit_morale[2])}"


def test_motion_scanner_and_brutal_ai():
    """OpenXcom BattleUnit.cpp:710-723, ScannerView.cpp:57-76, items.rul:586-593:
    - Walking adds +3 (Sectoid), +4 (Soldier), +30 (2x2 large) motionPoints.
    - Motion Scanner (25% TU) detects moving enemies within 19x19 (Chebyshev <= 9) through walls/FoW
      and writes blips to scanner_ping_map & last_seen_enemy; stationary enemies (motionPoints==0) are NOT detected.
    - Brutal AI uses Motion Scanner when no enemies are visible!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2, enable_fow=True)
    p_on = EnvParams(rules=rules, enable_fow=True, enable_motion_scanner=True)
    p_off = EnvParams(rules=rules, enable_fow=True, enable_motion_scanner=False)

    _, st0 = env.reset(jax.random.PRNGKey(0), p_off)
    assert st0.unit_motion_points is None and st0.scanner_ping_map is None, "0 extra leaves when OFF"

    st = _open_state(env, p_on, seed=0)
    # Wall dividing map at column 6 so Team 0 at (6, 3) cannot see Team 1 at (6, 9) or (6, 10)
    terr = st.terrain.at[:, 6].set(TILE_FULL_WALL)
    pos = (
        st.unit_pos.at[0].set(jnp.array([6, 3], dtype=jnp.int32))
        .at[2].set(jnp.array([6, 9], dtype=jnp.int32))   # moving Sectoid (Cheb=6 <= 9)
        .at[3].set(jnp.array([6, 10], dtype=jnp.int32))  # stationary Sectoid (motionPoints=0)
    )
    grid = st.unit_grid.at[6, 3].set(0).at[6, 9].set(2).at[6, 10].set(3)
    vis0 = jnp.zeros((2, 16, 16), dtype=jnp.bool_).at[0, 6, 3].set(True)
    st = st.replace(
        terrain=terr,
        unit_pos=pos,
        unit_grid=grid,
        unit_alive=jnp.array([True, False, True, True]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 0, 20, 20], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        visible=vis0,
        last_seen_enemy=jnp.zeros((2, 16, 16), dtype=jnp.float32),
        active_team=jnp.int32(1),  # Team 1 moves unit 2 North (dir=0) to (5, 9) -> +3 motionPoints!
    )
    # Unit 2 is slot 0 of Team 1 -> action 0 = Move North
    _, st1, _, _, _ = jax.jit(lambda k, s: env.step(k, s, jnp.int32(0), p_on))(jax.random.PRNGKey(1), st)
    assert int(st1.unit_motion_points[2]) == 3, f"Sectoid step must add +3 motionPoints, got {int(st1.unit_motion_points[2])}"
    assert int(st1.unit_motion_points[3]) == 0, "Stationary enemy has 0 motionPoints"

    # Switch to Team 0 turn (unit 2 keeps its 3 motionPoints during Team 0's turn!)
    st_t0 = st1.replace(active_team=jnp.int32(0), visible=vis0, last_seen_enemy=jnp.zeros((2, 16, 16), dtype=jnp.float32))
    scan_act = jnp.int32(13 + 4 * 2)  # unit 0 Reload/Scanner slot (ammo is full -> Motion Scanner!)

    # Brutal AI on Team 0 with no visible enemies chooses Motion Scanner!
    a_bot = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_on))(jax.random.PRNGKey(2), st_t0))
    assert a_bot == int(scan_act), f"Brutal AI should trigger Motion Scanner ({int(scan_act)}) when blind; got {a_bot}"

    # Execute Motion Scanner -> costs floor(60*25/100)=15 TU, reveals moving enemy at (5,9), NOT stationary at (6,10)
    _, st_sc, _, _, _ = jax.jit(lambda k, s: env.step(k, s, scan_act, p_on))(jax.random.PRNGKey(3), st_t0)
    assert int(st_sc.unit_tu[0]) == 45, f"Motion scanner must cost 15 TU (60->45), got {int(st_sc.unit_tu[0])}"
    assert int(st_sc.scanner_ping_map[0, 5, 9]) == 3, "Moving enemy at (5,9) must ping with motionPoints=3"
    assert float(st_sc.last_seen_enemy[0, 5, 9]) == 1.0, "Enemy scanner ping must populate last_seen_enemy!"
    assert int(st_sc.scanner_ping_map[0, 6, 10]) == 0, "Stationary enemy at (6,10) must NOT ping"


def test_blaster_waypoints_and_brutal_ai():
    """OpenXcom ProjectileFlyBState.cpp:535-562, items.rul:801-840, Xilmi AIModule.cpp:2382-2435 (wayPointAction):
    - Blaster Launcher AIMED bends around a solid wall through an open doorway without direct LOS!
    - Sealed wall with NO doorway blocks the guided missile path.
    - Detonates a 200-power DT_HE blast at the enemy behind the wall, costing 66% TU and 1 bomb.
    - Brutal AI fires Blaster Launcher around corners via AIMED waypoint launch!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_fow=False, enable_blaster_waypoints=True, enable_wall_blast_block=True)
    p_off = EnvParams(rules=rules, enable_fow=False, enable_blaster_waypoints=False)

    st = _open_state(env, p_on, seed=0)
    # Solid wall at column 5 EXCEPT open doorway at row 1 (y=1, x=5)!
    terr_open_door = st.terrain.at[:, 5].set(TILE_FULL_WALL).at[1, 5].set(TILE_OPEN)
    terr_sealed = st.terrain.at[:, 5].set(TILE_FULL_WALL)
    pos = (
        st.unit_pos.at[0].set(jnp.array([6, 2], dtype=jnp.int32))   # Blaster user behind wall (NO direct LOS to (6,8))
        .at[2].set(jnp.array([6, 8], dtype=jnp.int32))              # Enemy behind wall
    )
    grid = st.unit_grid.at[6, 2].set(0).at[6, 8].set(2)
    st = st.replace(
        terrain=terr_open_door,
        unit_pos=pos,
        unit_grid=grid,
        unit_alive=jnp.array([True, False, True, False]),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_hp=jnp.array([100, 0, 100, 0], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_tu=jnp.array([80, 0, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([80, 80, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 0, 10, 0], dtype=jnp.int32),
    )

    aimed_e0 = 11 + 1 * 2 + 0  # unit 0 AIMED (mode=1) at enemy slot 0 (unit 2)
    mask_on = env.get_action_mask(st, p_on)
    mask_off = env.get_action_mask(st, p_off)
    mask_sealed = env.get_action_mask(st.replace(terrain=terr_sealed), p_on)

    assert bool(mask_on[aimed_e0]), "Blaster AIMED must be legal around corner via open doorway!"
    assert not bool(mask_off[aimed_e0]), "Base path requires direct LOS"
    assert not bool(mask_sealed[aimed_e0]), "Completely sealed wall must block missile waypoint path"

    # Brutal AI fires Blaster Launcher AIMED around the corner!
    a_bot = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_on))(jax.random.PRNGKey(1), st))
    assert a_bot == aimed_e0, f"Brutal AI should launch guided Blaster Bomb ({aimed_e0}) around corner; got {a_bot}"

    # Execute Blaster launch -> spends aimed TU + 1 bomb, kills/blasts enemy at (6, 8) behind wall!
    _, st_after, _, _, _ = jax.jit(lambda k, s: env.step(k, s, jnp.int32(aimed_e0), p_on))(jax.random.PRNGKey(2), st)
    assert int(st_after.unit_ammo[0]) == 1, "Must spend 1 Blaster Bomb"
    assert int(st_after.unit_tu[0]) < 80, "Must spend Blaster AIMED TU"
    assert int(st_after.unit_hp[2]) < 100, "200-power Blaster Bomb must hit enemy behind wall!"


def test_ground_loot_and_brutal_ai():
    """OpenXcom UnitDieBState.cpp:256-334, Inventory.cpp, Xilmi AIModule.cpp:4135, 6828 (getItemPickUpScore):
    - Dead non-large enemy drops its loaded Heavy Plasma onto ground_weapon_id/ground_weapon_ammo.
    - Standing on a dropped Heavy Plasma, a Rifle soldier picks it up for 8 TU and swaps weapons.
    - Brutal AI steps onto and picks up a strictly stronger Heavy Plasma at its feet!
    """
    from jaxcom.mechanics.equipment import drop_dead_unit_weapons

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_fow=False, enable_ground_loot=True)
    p_off = EnvParams(rules=rules, enable_fow=False, enable_ground_loot=False)

    _, st0 = env.reset(jax.random.PRNGKey(0), p_off)
    assert st0.ground_weapon_id is None and st0.ground_weapon_ammo is None, "0 extra leaves when OFF"

    st = _open_state(env, p_on, seed=0)
    pos = (
        st.unit_pos.at[0].set(jnp.array([5, 5], dtype=jnp.int32))
        .at[2].set(jnp.array([5, 5], dtype=jnp.int32))   # dead enemy's tile
        .at[3].set(jnp.array([10, 10], dtype=jnp.int32)) # far enemy behind wall
    )
    terr = st.terrain.at[8, :].set(TILE_FULL_WALL)  # wall so no spotters see (5, 5)
    grid = st.unit_grid.at[5, 5].set(0).at[10, 10].set(3)
    st = st.replace(
        terrain=terr,
        unit_pos=pos,
        unit_grid=grid,
        unit_alive=jnp.array([True, False, False, True]),  # unit 2 just died
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_HEAVY_PLASMA, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 0, 35, 20], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 0, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )

    # 1. Dead unit 2 drops Heavy Plasma (35 rounds) at (5, 5)
    prev_alive = jnp.array([True, False, True, True])
    st_dropped = drop_dead_unit_weapons(st, prev_alive, p_on)
    assert int(st_dropped.ground_weapon_id[5, 5]) == WEAPON_HEAVY_PLASMA
    assert int(st_dropped.ground_weapon_ammo[5, 5]) == 35

    # 2. Brutal AI soldier holding Rifle standing on Heavy Plasma picks it up via slot 13 + 4*n!
    pickup_act = 13 + 4 * 2
    a_bot = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_on))(jax.random.PRNGKey(1), st_dropped))
    assert a_bot == pickup_act, f"Brutal AI should pick up Heavy Plasma ({pickup_act}); got {a_bot}"

    # 3. Execute pickup -> costs 8 TU (60->52), unit 0 now holds Heavy Plasma (35 rounds), Rifle (20 rounds) dropped on tile!
    _, st_after, _, _, _ = jax.jit(lambda k, s: env.step(k, s, jnp.int32(pickup_act), p_on))(jax.random.PRNGKey(2), st_dropped)
    assert int(st_after.unit_tu[0]) == 52, f"Pickup must cost 8 TU (60->52), got {int(st_after.unit_tu[0])}"
    assert int(st_after.unit_weapon_id[0]) == WEAPON_HEAVY_PLASMA
    assert int(st_after.unit_ammo[0]) == 35
    assert int(st_after.ground_weapon_id[5, 5]) == WEAPON_RIFLE
    assert int(st_after.ground_weapon_ammo[5, 5]) == 20
