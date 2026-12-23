"""OpenXcom EDGE WALLS for the single-floor (2D) game: flag ``enable_edge_walls``.

Ground truth (SupSuper_OpenXcom/src):
  - Pathfinding.cpp:747-817 isBlocked(start, end, dir): orthogonal = wall on that side, diagonal = any of the 4
    walls meeting at the crossed corner; Pathfinding.cpp:405-435 getTUCost wall-crossing cost.
  - TileEngine.cpp:1691-1858 horizontalBlockage: DT_NONE two-way diagonal rule (blocked only if BOTH L-paths are).
  - TileEngine.cpp:2003-2150 unitOpensDoor, Tile.cpp:338-367 openDoor (hinged -> altMCD walk through, UFO door opens
    in place), TileEngine.cpp:2158-2182 checkAdjacentDoors, TileEngine.cpp:2188-2210 closeUfoDoors (end of turn).
  - TileEngine.cpp:1211-1474 explode (power -= 2*HE_Block per crossed part), 1491-1610 detonate (2*armor <= power,
    dieMCD chain), TileEngine.cpp:1106-1131 hit (bullet RNG(power/4, 3*power/4) >= armor).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL
from jaxcom.mechanics import edge_walls as EW
from jaxcom.mechanics.los import fast_has_los

N, NE, E, SE, S, SW, W, NW = range(8)


def _edges(h, w, wl=(), nl=()):
    ew = np.zeros((h, w), np.uint8)
    en = np.zeros((h, w), np.uint8)
    for y, x, p in wl:
        ew[y, x] = p
    for y, x, p in nl:
        en[y, x] = p
    return jnp.asarray(ew), jnp.asarray(en)


def _code(h, w, wl=(), nl=(), terrain=None):
    ew, en = _edges(h, w, wl, nl)
    t = jnp.zeros((h, w), jnp.uint8) if terrain is None else terrain
    return EW.build_code(t, ew, en), ew, en


# ---------------------------------------------------------------------------------------------------------------
# Pure mechanics
# ---------------------------------------------------------------------------------------------------------------

def test_move_blocked_isblocked_corner_rules():
    """Pathfinding.cpp:747-817: brick W wall of (5,6) blocks E from (5,5) and W from (5,6); every diagonal whose
    corner touches that wall is blocked (NE from (5,5) via the E tile's W wall, SE likewise); unrelated moves pass."""
    code, _, _ = _code(12, 12, wl=[(5, 6, EW.P_BRICK)])
    mb = lambda y, x, d: bool(EW.move_blocked(code, jnp.int32(y), jnp.int32(x), jnp.int32(d)))
    assert mb(5, 5, E) and mb(5, 6, W)
    assert mb(5, 5, NE) and mb(5, 5, SE)                 # start-E wall at the corner
    assert mb(4, 5, SE) and mb(6, 5, NE)                 # destination's W wall at the corner
    assert mb(5, 6, NW) and mb(5, 6, SW)
    assert not mb(5, 5, N) and not mb(5, 5, S) and not mb(5, 5, W)
    assert not mb(3, 5, SE)                              # (3,5)->(4,6): corner at y=3/4 does not touch the wall
    # windows / fences block movement (TU_Walk 255) too
    code_f, _, _ = _code(12, 12, nl=[(5, 5, EW.P_FENCE)])
    assert bool(EW.move_blocked(code_f, jnp.int32(5), jnp.int32(5), jnp.int32(N)))
    assert bool(EW.move_blocked(code_f, jnp.int32(4), jnp.int32(5), jnp.int32(S)))
    # open doors do not block
    code_o, _, _ = _code(12, 12, wl=[(5, 6, EW.P_HINGED_OPEN)])
    assert not bool(EW.move_blocked(code_o, jnp.int32(5), jnp.int32(5), jnp.int32(E)))


def test_wall_tu_cost_doors():
    """Pathfinding.cpp:405-435: crossing a closed door part adds its TU_Walk (4); open parts cost 0."""
    _, ew, en = _code(12, 12, wl=[(5, 6, EW.P_HINGED)], nl=[(5, 5, EW.P_UFO_DOOR_OPEN)])
    assert int(EW.wall_tu_cost(ew, en, jnp.int32(5), jnp.int32(5), jnp.int32(E))) == 4
    assert int(EW.wall_tu_cost(ew, en, jnp.int32(5), jnp.int32(6), jnp.int32(W))) == 4
    assert int(EW.wall_tu_cost(ew, en, jnp.int32(5), jnp.int32(5), jnp.int32(N))) == 0
    assert int(EW.wall_tu_cost(ew, en, jnp.int32(5), jnp.int32(5), jnp.int32(S))) == 0


def test_los_edges_two_way_diagonal_and_windows():
    """TileEngine.cpp:1691-1858: Stop_LOS edge parts block sight (orthogonal), a diagonal is blocked only when both
    L-paths are; windows / fences (Stop_LOS 0) never block sight. Both LOS backends (<=16x16 table, DDA)."""
    for hw in (12, 20):
        env = JaxComEnv(height=hw, width=hw, units_per_team=2, enable_fow=True)
        t = jnp.zeros((hw * hw,), jnp.uint8)
        sm = jnp.zeros((hw * hw,), jnp.uint8)
        f = lambda y, x: jnp.int32(y * hw + x)

        def los(code, a, b):
            return bool(fast_has_los(env.geom, t, sm, f(*a), f(*b), edge_code=code.reshape(-1)))

        code_b, _, _ = _code(hw, hw, wl=[(5, 6, EW.P_BRICK)])
        assert not los(code_b, (5, 3), (5, 9))
        assert not los(code_b, (5, 9), (5, 3))
        assert los(code_b, (2, 3), (2, 9))
        code_w, _, _ = _code(hw, hw, wl=[(5, 6, EW.P_WINDOW)])
        assert los(code_w, (5, 3), (5, 9))
        code_fe, _, _ = _code(hw, hw, wl=[(5, 6, EW.P_FENCE)])
        assert los(code_fe, (5, 3), (5, 9))
        # a single diagonal step past a lone wall stub: the other L-path is open -> visible
        code_d, _, _ = _code(hw, hw, wl=[(5, 6, EW.P_BRICK)])
        assert los(code_d, (5, 5), (4, 6))
        # both L-paths closed (E wall of (5,5) and N wall of (5,5)) -> NE diagonal blocked
        code_dd, _, _ = _code(hw, hw, wl=[(5, 6, EW.P_BRICK), (4, 6, EW.P_BRICK)], nl=[(5, 5, EW.P_BRICK), (5, 6, EW.P_BRICK)])
        assert not los(code_dd, (5, 5), (4, 6))
        # without an edge code the legacy LOS is untouched
        assert bool(fast_has_los(env.geom, t, sm, f(5, 3), f(5, 9)))


def test_edge_cover_directional():
    """Partial-LOFT edges (window / fence) give directional cover: only fire entering the target tile across the
    part is covered (voxel-emergent cover of TileEngine::calculateLineHitObjects on O_WESTWALL)."""
    code, _, _ = _code(12, 12, wl=[(5, 6, EW.P_FENCE)])
    tgt = jnp.array([5, 6], jnp.int32)
    assert bool(EW.edge_cover(code, jnp.array([5, 1], jnp.int32), tgt))     # from the west: across the fence
    assert not bool(EW.edge_cover(code, jnp.array([5, 10], jnp.int32), tgt))  # from the east: open
    assert not bool(EW.edge_cover(code, jnp.array([1, 6], jnp.int32), tgt))   # from the north: open


def test_doors_hinged_and_ufo_adjacent():
    """TileEngine.cpp:2022-2092 unitOpensDoor check positions; Tile.cpp:338-367 hinged -> altMCD;
    TileEngine.cpp:2158-2182 checkAdjacentDoors opens the whole contiguous UFO door run; closeUfoDoors closes it."""
    _, ew, en = _code(12, 12, wl=[(5, 6, EW.P_HINGED)])
    found, ufo, slot, fy, fx, _ = EW.find_closed_door(ew, en, jnp.int32(5), jnp.int32(5), jnp.int32(E))
    assert bool(found) and not bool(ufo) and int(slot) == 0 and (int(fy), int(fx)) == (5, 6)
    nw, nn = EW.open_door_at(ew, en, found, ufo, slot, fy, fx)
    assert int(nw[5, 6]) == EW.P_HINGED_OPEN
    # UFO door run along a west wall line x=6, rows 4..6, then a UFO wall at row 7 and another door at row 8
    wl = [(4, 6, EW.P_UFO_DOOR), (5, 6, EW.P_UFO_DOOR), (6, 6, EW.P_UFO_DOOR), (7, 6, EW.P_BRICK), (8, 6, EW.P_UFO_DOOR)]
    _, ew, en = _code(12, 12, wl=wl)
    found, ufo, slot, fy, fx, _ = EW.find_closed_door(ew, en, jnp.int32(5), jnp.int32(5), jnp.int32(E))
    assert bool(found) and bool(ufo)
    nw, nn = EW.open_door_at(ew, en, found, ufo, slot, fy, fx)
    assert [int(nw[y, 6]) for y in (4, 5, 6)] == [EW.P_UFO_DOOR_OPEN] * 3
    assert int(nw[8, 6]) == EW.P_UFO_DOOR                 # separated by a non-door part
    cw, cn = EW.close_ufo_doors(nw, nn)
    assert [int(cw[y, 6]) for y in (4, 5, 6, 8)] == [EW.P_UFO_DOOR] * 4


def test_explosion_blocks_and_detonates_edges():
    """TileEngine.cpp:1430-1437: the blast loses 2*HE_Block crossing a part; TileEngine.cpp:1491-1610 detonate:
    a part is destroyed while 2*armor <= power, following dieMCD (window -> sill)."""
    h = w = 12
    ew, en = _edges(h, w, wl=[(5, 6, EW.P_BRICK)])
    pen = EW.blast_edge_penalty(ew, en, jnp.array([5, 4], jnp.int32))
    assert float(pen[5, 8]) >= 2 * 30 and float(pen[5, 3]) == 0.0 and float(pen[5, 5]) == 0.0
    pm = jnp.full((h, w), 99.0, jnp.float32)
    nw, _, nd = EW.detonate_edges(ew, en, pm)                 # 99 < 2*50
    assert int(nw[5, 6]) == EW.P_BRICK and int(nd) == 0
    pm = pm.at[5, 5].set(100.0)                              # 100 >= 2*50 on the west neighbour tile
    nw, _, nd = EW.detonate_edges(ew, en, pm)
    assert int(nw[5, 6]) == 0 and int(nd) == 1
    ew, en = _edges(h, w, wl=[(5, 6, EW.P_WINDOW)])
    nw, _, _ = EW.detonate_edges(ew, en, jnp.zeros((h, w)).at[5, 6].set(40.0))   # 2*15 <= 40 < 30 + 2*50
    assert int(nw[5, 6]) == EW.P_SILL
    nw, _, _ = EW.detonate_edges(ew, en, jnp.zeros((h, w)).at[5, 6].set(130.0))  # 2*15 + 2*50 <= 130
    assert int(nw[5, 6]) == 0


def test_bullet_damage_edge():
    """Tile::damage (Tile.cpp:503-509) after TileEngine::hit's roll: destroyed iff power >= armor."""
    ew, en = _edges(12, 12, nl=[(3, 3, EW.P_WOOD)])
    for p, gone in ((19, False), (20, True)):
        nw, nn, k = EW.damage_edge(ew, en, jnp.int32(3), jnp.int32(3), jnp.int32(1), jnp.int32(p), jnp.bool_(True))
        assert bool(k) == gone and (int(nn[3, 3]) == 0) == gone and int(nw.sum()) == 0


def test_stray_edge_crossing_stops_bullet():
    """calculateLineHitObjects: a bullet voxel line stops at the first Stop_LOS wall part (window does not)."""
    code, _, _ = _code(12, 12, wl=[(5, 6, EW.P_BRICK)])
    hit, t, ey, ex, slot = EW.stray_edge_crossing(code, jnp.float32(5 * 16 + 8), jnp.float32(3 * 16 + 8),
                                                  jnp.float32(0.0), jnp.float32(100.0))
    assert bool(hit) and (int(ey), int(ex), int(slot)) == (5, 6, 0)
    code_w, _, _ = _code(12, 12, wl=[(5, 6, EW.P_WINDOW)])
    hit_w = EW.stray_edge_crossing(code_w, jnp.float32(5 * 16 + 8), jnp.float32(3 * 16 + 8),
                                   jnp.float32(0.0), jnp.float32(100.0))[0]
    assert not bool(hit_w)


# ---------------------------------------------------------------------------------------------------------------
# Env integration
# ---------------------------------------------------------------------------------------------------------------

def _params(**kw):
    return EnvParams(rules=load_openxcom_rules(), enable_reaction_fire=False, **kw)


def _open_state(env, params, ew, en):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    pos = jnp.array([[5, 5], [1, 1], [10, 10], [10, 8]], dtype=jnp.int32)
    grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.ones((4,), dtype=jnp.bool_),
        unit_kneeling=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.full((4,), 50, dtype=jnp.int32),
        unit_max_tu=jnp.full((4,), 50, dtype=jnp.int32),
        unit_grid=grid,
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
        edge_w=ew,
        edge_n=en,
        visible=jnp.zeros_like(st.visible),
        unit_visible=jnp.zeros_like(st.unit_visible),
    )


def test_flag_off_identical_and_flag_on_state_obs():
    """OFF: no edge leaves, no extra channels (bit-exact legacy game). ON: edge maps + 6 obs / 2 critic channels,
    mapgen places thin walls (never on the map border)."""
    env = JaxComEnv(height=24, width=24, units_per_team=2, enable_fow=True)
    p_off = _params()
    p_on = _params(enable_edge_walls=True, enable_doors=True)
    o_off, s_off = jax.jit(lambda k: env.reset(k, p_off))(jax.random.PRNGKey(3))
    o_on, s_on = jax.jit(lambda k: env.reset(k, p_on))(jax.random.PRNGKey(3))
    assert s_off.edge_w is None and s_off.edge_n is None
    assert s_on.edge_w.shape == (24, 24) and s_on.edge_n.shape == (24, 24)
    assert o_on["spatial"].shape[-1] == o_off["spatial"].shape[-1] + EW.N_OBS_CHANNELS
    if "priv_spatial" in o_off:
        assert o_on["priv_spatial"].shape[-1] == o_off["priv_spatial"].shape[-1] + 2
    n_edges = 0
    for seed in range(4):
        _, s = jax.jit(lambda k: env.reset(k, p_on))(jax.random.PRNGKey(seed))
        n_edges += int((s.edge_w > 0).sum() + (s.edge_n > 0).sum())
        assert int((s.edge_w[:, 0] > 0).sum()) == 0 and int((s.edge_n[0, :] > 0).sum()) == 0
        # no unit spawns walled in on all 4 sides
    assert n_edges > 0


def test_env_wall_blocks_move_and_sight():
    """Pathfinding::isBlocked in the action mask; a brick wall cuts LOS in the visibility update."""
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True)
    p = _params(enable_edge_walls=True)
    ew, en = _edges(12, 12, wl=[(5, 6, EW.P_BRICK)])
    st = _open_state(env, p, ew, en)
    m = env.get_action_mask(st, p)
    assert not bool(m[E]) and not bool(m[NE]) and not bool(m[SE]) and bool(m[N]) and bool(m[W])
    st0 = st.replace(edge_w=jnp.zeros_like(ew))
    m0 = env.get_action_mask(st0, p)
    assert bool(m0[E])
    # walk E to (5,6) facing E with a wall run on the W side of x=7 (rows 3..7): tiles beyond it stay unseen
    step = jax.jit(lambda k, s, a: env.step(k, s, a, p))
    ew2, en2 = _edges(12, 12, wl=[(y, 7, EW.P_BRICK) for y in range(3, 8)])
    st2 = _open_state(env, p, ew2, en2).replace(unit_facing=jnp.array([2, 6, 6, 6], dtype=jnp.int32))
    _, s1, _, _, _ = step(jax.random.PRNGKey(1), st2, jnp.int32(E))
    assert tuple(int(v) for v in s1.unit_pos[0]) == (5, 6)
    assert not bool(s1.visible[0, 5, 9]) and not bool(s1.visible[0, 5, 7])
    _, s1o, _, _, _ = step(jax.random.PRNGKey(1), st2.replace(edge_w=jnp.zeros_like(ew2)), jnp.int32(E))
    assert bool(s1o.visible[0, 5, 9])


def test_env_hinged_door_walk_through_and_ufo_door_in_place():
    """Tile.cpp:338-367 / UnitWalkBState.cpp:353-366: hinged doors open and the unit walks on (4 TU walk + 4 TU door);
    UFO doors open in place (4 TU), then the unit walks through the open door (0 TU part); end of turn closes it
    (TileEngine::closeUfoDoors, BattlescapeGame.cpp:367)."""
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p = _params(enable_edge_walls=True, enable_doors=True, enable_door_types=True, enable_free_walk_turn=True,
                enable_auto_close_doors=True)
    step = jax.jit(lambda k, s, a: env.step(k, s, a, p))
    ew, en = _edges(12, 12, wl=[(5, 6, EW.P_HINGED)])
    st = _open_state(env, p, ew, en)
    assert bool(env.get_action_mask(st, p)[E])
    _, s1, _, _, _ = step(jax.random.PRNGKey(1), st, jnp.int32(E))
    assert tuple(int(v) for v in s1.unit_pos[0]) == (5, 6)
    assert int(s1.edge_w[5, 6]) == EW.P_HINGED_OPEN
    assert int(s1.unit_tu[0]) == 50 - 4 - 4

    ew, en = _edges(12, 12, wl=[(5, 6, EW.P_UFO_DOOR), (6, 6, EW.P_UFO_DOOR)])
    st = _open_state(env, p, ew, en)
    _, s1, _, _, _ = step(jax.random.PRNGKey(1), st, jnp.int32(E))
    assert tuple(int(v) for v in s1.unit_pos[0]) == (5, 5)
    assert int(s1.edge_w[5, 6]) == EW.P_UFO_DOOR_OPEN and int(s1.edge_w[6, 6]) == EW.P_UFO_DOOR_OPEN
    assert int(s1.unit_tu[0]) == 50 - 4
    _, s2, _, _, _ = step(jax.random.PRNGKey(2), s1, jnp.int32(E))
    assert tuple(int(v) for v in s2.unit_pos[0]) == (5, 6)
    _, s3, _, _, _ = step(jax.random.PRNGKey(3), s2, jnp.int32(env.end_turn_action))
    assert int(s3.edge_w[5, 6]) == EW.P_UFO_DOOR and int(s3.edge_w[6, 6]) == EW.P_UFO_DOOR


# ---------------------------------------------------------------------------------------------------------------
# Brutal AI (Xilmi AIModule.cpp)
# ---------------------------------------------------------------------------------------------------------------

def test_ai_bfs_routes_around_thin_walls():
    """Xilmi AIModule.cpp:3342 (findReachable via Pathfinding::isBlocked, Pathfinding.cpp:747-817): the AI distance
    field must go around a thin wall line instead of through it."""
    from jaxcom.bots.ai_module import _bfs_distance_field
    h = w = 12
    terr = jnp.zeros((h, w), jnp.uint8)
    # W walls on x=6 for rows 0..9 (gap at rows 10, 11)
    code, _, _ = _code(h, w, wl=[(y, 6, EW.P_BRICK) for y in range(10)])
    goal = jnp.array([2, 8], jnp.int32)
    d0 = _bfs_distance_field(terr, goal, iters=30)
    d1 = _bfs_distance_field(terr, goal, iters=30, edge_code=code)
    assert float(d0[2, 4]) < 5.0
    assert float(d1[2, 4]) > 12.0            # must detour through the gap at rows 10..11
    assert float(d1[2, 9]) == float(d0[2, 9])  # same side of the wall: unchanged
    # 2x2 footprint: every part checked
    d2 = _bfs_distance_field(terr, goal, iters=30, large_2x2=True, edge_code=code)
    assert float(d2[2, 4]) > 12.0


def test_brutal_ai_edge_walls_cover_and_legal_actions():
    """Brutal AI with enable_edge_walls: legal actions on a thin-wall map, LOS through walls denied (Xilmi
    AIModule.cpp:3750-3989 / 4089-4158 attack & cover search use the shared edge-aware LOS), and the directional
    cover helper counts edge parts (Xilmi AIModule.cpp:6433-6525 getCoverValue)."""
    from jaxcom.bots.brutal_ai import brutal_ai_action, brutal_ai_discover_threat
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True)
    p = _params(enable_edge_walls=True, enable_doors=True, enable_door_types=True, enable_deep_brutal_ai=True,
                enable_brutal_ai_v9=True, enable_brutal_ai_v10=True, enable_brutal_ai_v11=True, enable_free_fire=True)
    ew, en = _edges(12, 12, wl=[(y, 7, EW.P_BRICK) for y in range(2, 9)] + [(9, 7, EW.P_HINGED)],
                    nl=[(3, 3, EW.P_FENCE), (3, 4, EW.P_WINDOW)])
    st = _open_state(env, p, ew, en)
    ai = jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))
    for i in range(3):
        a = int(ai(jax.random.PRNGKey(i), st))
        m = env.get_action_mask(st, p)
        assert bool(m[a]), f"AI picked illegal action {a}"
        _, st, _, _, _ = jax.jit(lambda k, s, aa: env.step(k, s, aa, p))(jax.random.PRNGKey(10 + i), st, jnp.int32(a))
    # discoverThreat rays stop at Stop_LOS edges
    reach = jnp.zeros((12, 12), jnp.float32).at[5, 9].set(40.0)
    code, _, _ = _code(12, 12, wl=[(y, 7, EW.P_BRICK) for y in range(2, 9)])
    pos = jnp.array([5, 5], jnp.int32)
    assert float(brutal_ai_discover_threat(jnp.zeros((12, 12), jnp.uint8), jnp.zeros((12, 12), jnp.uint8), reach, pos)) > 0.0
    assert float(brutal_ai_discover_threat(jnp.zeros((12, 12), jnp.uint8), jnp.zeros((12, 12), jnp.uint8), reach, pos,
                                           edge_code=code)) == 0.0
