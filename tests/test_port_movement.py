"""Ported OpenXcom movement mechanic unit tests (with OpenXcom C++ citations).

Covers:
- enable_kneel_standup: UnitWalkBState.cpp:85-101, BattlescapeGame.cpp:329-349
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED


def _step(env: JaxComEnv, key, st, act, params: EnvParams):
    return jax.jit(lambda k, s, a: env.step(k, s, a, params))(key, st, act)


def _open_state(env: JaxComEnv, params: EnvParams):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    terrain = jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8)
    pos = jnp.array([[5, 5], [1, 1], [10, 10], [10, 9]], dtype=jnp.int32)
    grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    return st.replace(
        terrain=terrain,
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        prox_mine=jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8),
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_kneeling=jnp.array([False, False, False, False], dtype=jnp.bool_),
        unit_tu=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_max_tu=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_energy=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_max_energy=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_grid=grid,
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )


def test_kneel_standup_on_move():
    """OpenXcom UnitWalkBState.cpp:85-101 & BattlescapeGame.cpp:331:
    Walking while kneeling forces an 8-TU stand-up (0 EU) and clears kneeling.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)

    # Flag ON: kneeling unit moving East (facing=2 -> dir=2) pays 8 (stand) + 4 (walk) = 12 TU, 2 EU, kneeling cleared
    p_on = EnvParams(rules=rules, enable_stamina=True, enable_reaction_fire=False, enable_kneel_standup=True)
    st = _open_state(env, p_on).replace(unit_kneeling=jnp.array([True, False, False, False], dtype=jnp.bool_))

    # With 11 TU (< 8 + 4), moving East must be masked out!
    st_low = st.replace(unit_tu=st.unit_tu.at[0].set(11))
    mask_low = env.get_action_mask(st_low, p_on)
    assert not bool(mask_low[2]), "Kneeling unit with 11 TU cannot pay 8 stand-up + 4 walk = 12 TU"

    # With 12 TU (== 8 + 4), moving East is allowed, clears kneeling, leaves 0 TU, costs only 2 EU (walk only)
    st_exact = st.replace(unit_tu=st.unit_tu.at[0].set(12))
    mask_ok = env.get_action_mask(st_exact, p_on)
    assert bool(mask_ok[2]), "Kneeling unit with 12 TU should be able to stand up and step East"
    _, st_after, _, _, _ = _step(env, jax.random.PRNGKey(1), st_exact, jnp.int32(2), p_on)
    assert not bool(st_after.unit_kneeling[0]), "Kneeling must be cleared after moving"
    assert int(st_after.unit_tu[0]) == 0, f"Expected 0 TU remaining (12 - 8 - 4), got {int(st_after.unit_tu[0])}"
    assert int(st_after.unit_energy[0]) == 48, f"Stand-up costs 0 EU; expected 48 EU (50 - 2), got {int(st_after.unit_energy[0])}"
    assert tuple(int(v) for v in st_after.unit_pos[0]) == (5, 6)

    # Flag OFF: base behavior preserved (kneeling stays True, cost is only 4 TU)
    p_off = EnvParams(rules=rules, enable_stamina=True, enable_reaction_fire=False, enable_kneel_standup=False)
    _, st_base, _, _, _ = _step(env, jax.random.PRNGKey(1), st_exact, jnp.int32(2), p_off)
    assert bool(st_base.unit_kneeling[0]), "With enable_kneel_standup=False, base behavior keeps kneeling"
    assert int(st_base.unit_tu[0]) == 8, "With enable_kneel_standup=False, base cost is 4 TU"


def test_diagonal_wall_clipping_blocked():
    """OpenXcom Pathfinding.cpp:766-807 (Pathfinding::isBlocked):
    Diagonal move is blocked if either orthogonal corner tile is a solid wall or closed door.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)

    p_on = EnvParams(rules=rules, enable_diag_clip=True, enable_doors=True)
    p_off = EnvParams(rules=rules, enable_diag_clip=False, enable_doors=True)
    st = _open_state(env, p_on)

    # Unit 0 at (5,5). Place two touching corner walls at (4,5) [North] and (5,6) [East].
    # NE tile (4,6) is open, but stepping NE (dir=1) would clip between the two walls.
    terr = st.terrain.at[4, 5].set(jnp.uint8(TILE_FULL_WALL)).at[5, 6].set(jnp.uint8(TILE_FULL_WALL))
    st_w = st.replace(terrain=terr)
    m_on = env.get_action_mask(st_w, p_on)
    m_off = env.get_action_mask(st_w, p_off)
    assert not bool(m_on[1]), "Diagonal NE (dir=1) must be blocked by corner walls at (4,5) and (5,6)"
    assert bool(m_off[1]), "With enable_diag_clip=False, base behavior allows diagonal clip"

    # Even a single orthogonal corner wall (4,5) blocks NE (dir=1) and NW (dir=7), while SE (3) & SW (5) remain open
    terr1 = st.terrain.at[4, 5].set(jnp.uint8(TILE_FULL_WALL))
    m1 = env.get_action_mask(st.replace(terrain=terr1), p_on)
    assert not bool(m1[1]) and not bool(m1[7]), "Single North wall must block NE and NW diagonal clipping"
    assert bool(m1[3]) and bool(m1[5]), "SE and SW diagonals with clear corners must remain legal"

    # Closed door on orthogonal corner also blocks diagonal clipping
    terr_d = st.terrain.at[5, 6].set(jnp.uint8(TILE_DOOR_CLOSED))
    md = env.get_action_mask(st.replace(terrain=terr_d), p_on)
    assert not bool(md[1]) and not bool(md[3]), "Closed door at East corner must block NE and SE diagonals"
    assert bool(md[2]), "Orthogonal move into East closed door (to open it) remains legal"


def test_free_walk_turn_and_standalone_turn_tu():
    """OpenXcom UnitWalkBState.cpp:340-348 & UnitTurnBState.cpp:100:
    Turning while walking costs 0 TU; standalone Turn L/R costs 1 TU and is legal at tu >= 1.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)

    p_on = EnvParams(rules=rules, enable_reaction_fire=False, enable_free_walk_turn=True)
    p_off = EnvParams(rules=rules, enable_reaction_fire=False, enable_free_walk_turn=False)
    # Unit 0 at (5,5) facing East (2), walking West (6) = 180 deg turn (4 turn steps).
    st = _open_state(env, p_on).replace(unit_tu=jnp.array([4, 50, 50, 50], dtype=jnp.int32))

    # Flag ON: 4 TU is enough to walk West (0 turn TU + 4 walk TU)
    assert bool(env.get_action_mask(st, p_on)[6]), "Free walk turn: 4 TU must allow 180-deg walk West"
    assert not bool(env.get_action_mask(st, p_off)[6]), "Base mode: 4 TU is insufficient for 4 turn + 4 walk = 8 TU"

    _, st_after, _, _, _ = _step(env, jax.random.PRNGKey(2), st, jnp.int32(6), p_on)
    assert int(st_after.unit_tu[0]) == 0, f"Expected 0 TU left (4 - 4), got {int(st_after.unit_tu[0])}"
    assert int(st_after.unit_facing[0]) == 6
    assert tuple(int(v) for v in st_after.unit_pos[0]) == (5, 4)

    # Standalone Turn L (action 8) with 1 TU: allowed when flag ON, disallowed when flag OFF (requires >= 4)
    st_1tu = _open_state(env, p_on).replace(unit_tu=jnp.array([1, 50, 50, 50], dtype=jnp.int32))
    assert bool(env.get_action_mask(st_1tu, p_on)[8]), "Standalone turn must be legal at 1 TU (UnitTurnBState.cpp:100)"
    assert not bool(env.get_action_mask(st_1tu, p_off)[8]), "Base mode requires tu >= 4 for standalone turn"
    _, st_turned, _, _, _ = _step(env, jax.random.PRNGKey(3), st_1tu, jnp.int32(8), p_on)
    assert int(st_turned.unit_tu[0]) == 0
    assert int(st_turned.unit_facing[0]) == 1


def test_large_unit_4tile_footprint_grid_los_mines_blasts():
    """OpenXcom SavedBattleGame.cpp:1584-1638 & TileEngine.cpp:312-337,1279-1345:
    2x2 large units occupy all 4 tiles (y,x)..(y+1,x+1) in unit_grid, block other units from
    stepping on any of the 4 tiles, are spotted if any of the 4 tiles is visible, trigger
    proximity mines adjacent to any of the 4 tiles, and take up to 4 blast hits in explosions.
    """
    from jaxcom.mechanics.explosives import _detonate_he_at, check_proximity_mine_trigger

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True)
    p_on = EnvParams(
        rules=rules, enable_fow=True, enable_reaction_fire=False, enable_large_units=True,
        enable_proximity_mines=True, enable_grenades=True, enable_large_unit_footprint=True,
    )
    p_off = EnvParams(
        rules=rules, enable_fow=True, enable_reaction_fire=False, enable_large_units=True,
        enable_proximity_mines=True, enable_grenades=True, enable_large_unit_footprint=False,
    )

    # 1. Occupancy: Unit 1 is 2x2 at (5,5) -> occupies (5,5),(5,6),(6,5),(6,6).
    # Unit 0 (1x1) at (6,7) tries to move West (dir=6) onto (6,6).
    st = _open_state(env, p_on)
    pos = jnp.array([[6, 7], [5, 5], [9, 9], [1, 9]], dtype=jnp.int32)
    is_lrg = jnp.array([False, True, False, True], dtype=jnp.bool_)
    grid = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8)
    grid = grid.at[6, 7].set(0).at[9, 9].set(2)
    for dy in (0, 1):
        for dx in (0, 1):
            grid = grid.at[5 + dy, 5 + dx].set(1).at[1 + dy, 9 + dx].set(3)
    st = st.replace(unit_pos=pos, unit_is_large=is_lrg, unit_grid=grid, unit_facing=jnp.array([6, 2, 6, 6], dtype=jnp.int32))

    # Unit 0 cannot step West onto (6,6) (occupied by Unit 1's SE tile)
    m_on = env.get_action_mask(st, p_on)
    assert not bool(m_on[6]), "1x1 unit must NOT walk onto non-anchor SE tile (6,6) of 2x2 unit"
    # Unit 1 (2x2) CAN step East (dir=2) to (5,6) only if (6,7) were empty — here (6,7) has unit 0 so East is blocked!
    k = env.actions_per_unit
    assert not bool(m_on[1 * k + 2]), "2x2 unit must NOT step East when new SE tile (6,7) is occupied by unit 0"
    # Unit 1 CAN step North (dir=0) to (4,5) even though (5,5),(5,6) overlap its own current footprint!
    assert bool(m_on[1 * k + 0]), "2x2 unit must be allowed to step North overlapping its own old tiles"
    _, st_moved, _, _, _ = _step(env, jax.random.PRNGKey(4), st, jnp.int32(1 * k + 0), p_on)
    assert int(st_moved.unit_grid[4, 5]) == 1 and int(st_moved.unit_grid[4, 6]) == 1
    assert int(st_moved.unit_grid[5, 5]) == 1 and int(st_moved.unit_grid[5, 6]) == 1
    assert int(st_moved.unit_grid[6, 5]) == -1 and int(st_moved.unit_grid[6, 6]) == -1

    # 2. LOS: Team 0 only sees (2, 10) [SE tile of enemy 2x2 unit 3 at (1, 9)], NOT anchor (1, 9)
    vis = jnp.zeros((2, 12, 12), dtype=jnp.bool_).at[0, 2, 10].set(True)
    st_los = st.replace(visible=vis)
    obs_on = env.get_obs_for_team(st_los, p_on, jnp.int32(0))
    obs_off = env.get_obs_for_team(st_los, p_off, jnp.int32(0))
    assert float(obs_on["entities"][3, 0]) == 1.0, "2x2 enemy must be visible when its SE tile (2,10) is visible"
    assert float(obs_off["entities"][3, 0]) == 0.0, "Base mode only checked anchor tile (1,9)"

    # 3. Proximity mine adjacent to SE tile (6,6) -> mine at (7,7) (dist 2 from anchor (5,5), dist 1 from (6,6))
    st_mine = st.replace(
        prox_mine=st.prox_mine.at[7, 7].set(jnp.int8(1)),
        unit_is_flying=jnp.zeros((4,), dtype=jnp.bool_),
        unit_hp=jnp.full((4,), 100, dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
    )
    st_m_on, dmg_on, _ = check_proximity_mine_trigger(st_mine, p_on, jnp.int32(1))
    st_m_off, dmg_off, _ = check_proximity_mine_trigger(st_mine, p_off, jnp.int32(1))
    assert int(st_m_on.prox_mine[7, 7]) == -1 and int(dmg_on) > 0, "2x2 unit must trigger mine adjacent to SE tile (6,6)"
    assert int(st_m_off.prox_mine[7, 7]) == 1 and int(dmg_off) == 0, "Base mode missed mine adjacent to non-anchor tile"

    # 4. 4x Blast damage: HE blast at (5,5) hits all 4 tiles of unit 1 (zero armor, 500 HP) -> strictly > single-tile max (75)
    st_he = st.replace(
        unit_hp=jnp.full((4,), 500, dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_pos=jnp.array([[0, 0], [5, 5], [11, 11], [11, 9]], dtype=jnp.int32),
    )
    st_he_on, _, _, _, _ = _detonate_he_at(st_he, p_on, jnp.int32(1), jnp.array([5, 5], dtype=jnp.int32))
    dmg_taken_on = 500 - int(st_he_on.unit_hp[1])
    assert dmg_taken_on > 75, f"2x2 unit at ground zero must take 4-tile blast damage (>75), got {dmg_taken_on}"


def test_door_types_hinged_vs_ufo_and_no_rf_on_open():
    """OpenXcom Tile.cpp:342-383 & TileEngine.cpp:2104-2150:
    - Hinged doors (door_orig_mask=False): cannot be opened by 2x2 units, open single panel only, do NOT auto-close.
    - UFO sliding doors (door_orig_mask=True): can be opened by 2x2 units, pair-open adjacent UFO panels, DO auto-close.
    - Opening a door does NOT trigger enemy reaction fire.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_doors=True, enable_auto_close_doors=True,
        enable_reaction_fire=True, enable_large_units=True, enable_door_types=True,
    )
    p_off = EnvParams(
        rules=rules, enable_doors=True, enable_auto_close_doors=True,
        enable_reaction_fire=True, enable_large_units=True, enable_door_types=False,
    )

    st = _open_state(env, p_on)
    # Place a 2-tile hinged door at (5,6) and (6,6) [door_orig_mask=False]
    # and a 2-tile UFO sliding door at (2,6) and (3,6) [door_orig_mask=True].
    terr = st.terrain.at[5, 6].set(jnp.uint8(TILE_DOOR_CLOSED)).at[6, 6].set(jnp.uint8(TILE_DOOR_CLOSED))
    terr = terr.at[2, 6].set(jnp.uint8(TILE_DOOR_CLOSED)).at[3, 6].set(jnp.uint8(TILE_DOOR_CLOSED))
    dmask = jnp.zeros((12, 12), dtype=jnp.bool_).at[2, 6].set(True).at[3, 6].set(True)

    # Put enemy 2 at (5, 8) facing West (6) with huge reactions=99, tu=50, ready to reaction fire if RF triggered!
    pos = jnp.array([[5, 5], [2, 5], [5, 8], [10, 10]], dtype=jnp.int32)
    grid = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    st = st.replace(
        terrain=terr,
        door_orig_mask=dmask,
        unit_pos=pos,
        unit_grid=grid,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_reactions=jnp.array([20, 20, 99, 20], dtype=jnp.int32),
        unit_tu=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_is_large=jnp.array([False, True, False, False], dtype=jnp.bool_),
    )

    # 1. Unit 1 (2x2) CAN open UFO sliding door at (2,6), and CANNOT open hinged door if placed next to (5,6)
    k = env.actions_per_unit
    m_on = env.get_action_mask(st, p_on)
    assert bool(m_on[1 * k + 2]), "2x2 unit must be allowed to open UFO sliding door"
    st_lrg_hinged = st.replace(
        unit_pos=st.unit_pos.at[1].set(jnp.array([5, 4], dtype=jnp.int32)).at[0].set(jnp.array([1, 1], dtype=jnp.int32)),
        terrain=terr.at[5, 5].set(jnp.uint8(TILE_DOOR_CLOSED)),
        door_orig_mask=dmask,
    )
    assert not bool(env.get_action_mask(st_lrg_hinged, p_on)[1 * k + 2]), "2x2 unit must NOT open hinged door (Tile.cpp:344)"

    # 2. Unit 0 (1x1) opens hinged door at (5,6): opens ONLY (5,6) [not (6,6)], and triggers ZERO reaction fire!
    step_on = jax.jit(lambda k, s, a: env.step(k, s, a, p_on))
    _, st_open_h, _, _, _ = step_on(jax.random.PRNGKey(10), st, jnp.int32(2))
    assert int(st_open_h.terrain[5, 6]) == TILE_OPEN, "Hinged door (5,6) should open"
    assert int(st_open_h.terrain[6, 6]) == TILE_DOOR_CLOSED, "Adjacent hinged door (6,6) must NOT pair-open"
    assert int(st_open_h.stats.reaction_shots[1]) == 0, "Opening a door must NOT trigger reaction fire (TileEngine.cpp:2137)"

    # Compare with flag OFF: base code DOES trigger reaction fire on opening a door!
    _, st_open_base, _, _, _ = _step(env, jax.random.PRNGKey(10), st, jnp.int32(2), p_off)
    assert int(st_open_base.stats.reaction_shots[1]) >= 1, "Base mode triggered RF on door open"

    # 3. Unit 1 (2x2) opens UFO sliding door at (2,6): BOTH (2,6) and (3,6) pair-open!
    _, st_open_u, _, _, _ = step_on(jax.random.PRNGKey(11), st_open_h, jnp.int32(1 * k + 2))
    assert int(st_open_u.terrain[2, 6]) == TILE_OPEN and int(st_open_u.terrain[3, 6]) == TILE_OPEN, "UFO sliding doors must pair-open"

    # 4. End turn: UFO doors (2,6),(3,6) auto-close; hinged door (5,6) stays OPEN!
    _, st_end, _, _, _ = step_on(jax.random.PRNGKey(12), st_open_u, jnp.int32(env.end_turn_action))
    assert int(st_end.terrain[2, 6]) == TILE_DOOR_CLOSED and int(st_end.terrain[3, 6]) == TILE_DOOR_CLOSED, "UFO doors must auto-close"
    assert int(st_end.terrain[5, 6]) == TILE_OPEN, "Hinged door must NOT auto-close at end of turn!"




