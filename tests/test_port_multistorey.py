"""Ported OpenXcom True Multi-Storey 3D Maps, 4-Part Edge Tiles, Flight, Falling & 3D Brutal AI tests.

Cites OpenXcom C++ ground truth:
- Tile.h / Tile.cpp / MapData.h: Z=0..3 stacked floors/roofs & 4-part edge walls/windows/doors
- Pathfinding.cpp:334-365, 766-807, 926-965: stairs (6 TU / 3 EU), grav-lifts & flight (8 TU / 0 EU), flying over walls
- TileEngine.cpp:1211-1483, 2225-2390, 2706-2798 & UnitFallBState.cpp:69-314: 3D LOS across floors,
  3D explosions blasting floor holes, gravity/falling & landing collision stun
- Xilmi AIModule.cpp:3342: 3D BFS pathfinding across floors via stairs, grav-lifts & flight
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.mechanics.multistorey import (
    has_los_3d,
    can_move_horizontal_3d,
    can_move_vertical_3d,
    apply_gravity_3d,
    explode_3d,
    generate_multistorey_map,
)
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_STAIRS_UP,
    TILE_GRAV_LIFT,
    TILE_AIR,
    EDGE_WEST_WALL,
    EDGE_WEST_WINDOW,
)


def test_multistorey_curriculum_mapgen_and_obs_shapes():
    """Curriculum toggle: enable_multi_storey=False leaves all 3D fields None;
    enable_multi_storey=True with n_floors=4 generates real 4-storey UFO & Urban layouts + 3D obs channels.
    """
    rules = load_openxcom_rules()

    # Single-floor curriculum mode (OFF)
    env_1f = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True, enable_multi_storey=False)
    p_1f = EnvParams(rules=rules, enable_fow=True, enable_multi_storey=False, n_floors=1)
    obs1, st1 = env_1f.reset(jax.random.PRNGKey(0), p_1f)
    assert st1.terrain_3d is None and st1.unit_z is None and "spatial_3d" not in obs1

    # 4-storey UFO mode (map_mode=1): has grav-lifts, upper decks (Z=1,2), and open sky (Z=3)
    env_4f = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True, enable_multi_storey=True)
    p_ufo = EnvParams(rules=rules, enable_fow=True, enable_doors=True, map_mode=1, enable_multi_storey=True, n_floors=4)
    obs_u, st_u = env_4f.reset(jax.random.PRNGKey(1), p_ufo)
    assert st_u.terrain_3d.shape == (4, 12, 12)
    assert obs_u["spatial_3d"].shape == (4, 12, 12, 12)
    assert obs_u["priv_spatial_3d"].shape == (4, 12, 12, 4)
    assert bool(jnp.any(st_u.terrain_3d[0] == TILE_GRAV_LIFT)), "Multi-level UFO must have Grav-Lift shaft on Z=0"
    assert bool(jnp.any(st_u.floor_mask_3d[1])), "Multi-level UFO must have solid 2nd deck floor on Z=1"
    assert bool(jnp.all(st_u.terrain_3d[3] == TILE_AIR)), "Top level Z=3 must be open sky (TILE_AIR) for flight"

    # 3-storey Urban mode (map_mode=2): has stairs, 4-part edge windows, 2nd-floor interiors, and rooftops!
    p_urb = EnvParams(rules=rules, enable_fow=True, map_mode=2, enable_multi_storey=True, n_floors=3)
    _, st_urb = env_4f.reset(jax.random.PRNGKey(2), p_urb)
    assert bool(jnp.any(st_urb.terrain_3d[0] == TILE_STAIRS_UP)), "Multi-level Urban buildings must have stairs"
    assert bool(jnp.any((st_urb.edge_walls_3d & EDGE_WEST_WALL) != 0)), "Urban buildings must have 4-part edge walls"
    assert bool(jnp.any((st_urb.edge_walls_3d & jnp.uint8(8)) != 0)), "Urban buildings must have 4-part edge windows!"


def test_4part_edge_windows_stairs_gravlift_flight_over_walls():
    """OpenXcom Tile.h & Pathfinding.cpp:926-965:
    - 4-part edge wall blocks BOTH movement & 3D LOS; edge window blocks movement but ALLOWS 3D LOS!
    - Stairs climb Z=0->Z=1 for 6 TU / 3 EU; Grav-Lift climbs Z=0->Z=1 for 8 TU / 0 EU.
    - Flying unit ascends to Z=1 (8 TU / 0 EU) and flies horizontally across TILE_AIR directly OVER a Z=0 wall!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False, enable_multi_storey=True)
    p = EnvParams(
        rules=rules, enable_fow=False, enable_stamina=True, enable_reaction_fire=False,
        enable_multi_storey=True, n_floors=3,
    )
    _, st = env.reset(jax.random.PRNGKey(0), p)

    # Build clean 3-floor arena: Z=0 open ground with a solid wall line at col 5;
    # Z=1 open air (TILE_AIR), except small balcony at (2,2) with stairs at (0,2,2) and grav-lift at (0,8,2)
    t3 = jnp.full((3, 12, 12), TILE_AIR, dtype=jnp.uint8).at[0].set(jnp.uint8(TILE_OPEN))
    t3 = t3.at[0, :, 5].set(jnp.uint8(TILE_FULL_WALL))  # full wall dividing Z=0!
    t3 = t3.at[0, 2, 2].set(jnp.uint8(TILE_STAIRS_UP)).at[1, 2, 2].set(jnp.uint8(TILE_OPEN))
    t3 = t3.at[0, 8, 2].set(jnp.uint8(TILE_GRAV_LIFT)).at[1, 8, 2].set(jnp.uint8(TILE_GRAV_LIFT))
    f3 = jnp.zeros((3, 12, 12), dtype=jnp.bool_).at[0].set(True).at[1, 2, 2].set(True).at[1, 8, 2].set(True)
    # 4-part edge walls on Z=0: solid West wall on (5, 3), West WINDOW on (6, 3)
    e3 = jnp.zeros((3, 12, 12), dtype=jnp.uint8)
    e3 = e3.at[0, 5, 3].set(jnp.uint8(EDGE_WEST_WALL)).at[0, 6, 3].set(jnp.uint8(EDGE_WEST_WINDOW))
    s3 = jnp.zeros((3, 12, 12), dtype=jnp.uint8)

    # 1. Edge wall vs Edge window LOS & movement:
    assert not bool(has_los_3d(t3, f3, e3, s3, jnp.int32(0), jnp.int32(5), jnp.int32(2), jnp.int32(0), jnp.int32(5), jnp.int32(4))), (
        "Solid EDGE_WEST_WALL at (5,3) must block 3D LOS from (5,2) to (5,4)"
    )
    assert bool(has_los_3d(t3, f3, e3, s3, jnp.int32(0), jnp.int32(6), jnp.int32(2), jnp.int32(0), jnp.int32(6), jnp.int32(4))), (
        "EDGE_WEST_WINDOW at (6,3) MUST ALLOW 3D LOS/LOF from (6,2) to (6,4)!"
    )

    pos = jnp.array([[2, 2], [8, 2], [5, 4], [10, 10]], dtype=jnp.int32)
    uz = jnp.array([0, 0, 0, 0], dtype=jnp.int32)
    g3 = jnp.full((3, 12, 12), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        g3 = g3.at[0, pos[i, 0], pos[i, 1]].set(jnp.int8(i))

    st_c = st.replace(
        terrain_3d=t3, floor_mask_3d=f3, edge_walls_3d=e3, smoke_3d=s3,
        terrain=t3[0], unit_pos=pos, unit_z=uz, unit_grid_3d=g3, unit_grid=g3[0],
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_energy=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_is_flying=jnp.array([False, False, True, False], dtype=jnp.bool_),
        active_team=jnp.int32(0),
    )

    # Edge window blocks walking from (6,2) East into (6,3)!
    st_win = st_c.replace(unit_pos=st_c.unit_pos.at[0].set(jnp.array([6, 2])))
    assert not bool(can_move_horizontal_3d(st_win, p, jnp.int32(0), jnp.int32(2))), "EDGE_WEST_WINDOW must block walking"

    # 2. Stairs (unit 0 at (0,2,2)): Ascend costs 6 TU / 3 EU!
    asc_ok0, tu0, eu0 = can_move_vertical_3d(st_c, p, jnp.int32(0), jnp.int32(1))
    assert bool(asc_ok0) and int(tu0) == 6 and int(eu0) == 3
    n = env.units_per_team
    asc_u0 = 18 + 4 * n
    _, st_u0_up, _, _, _ = jax.jit(lambda k, s, a: env.step(k, s, a, p))(jax.random.PRNGKey(1), st_c, jnp.int32(asc_u0))
    assert int(st_u0_up.unit_z[0]) == 1 and int(st_u0_up.unit_tu[0]) == 54 and int(st_u0_up.unit_energy[0]) == 57
    # Non-flying unit 0 on Z=1 balcony (2,2) CANNOT step horizontally into TILE_AIR at (2,3)!
    assert not bool(can_move_horizontal_3d(st_u0_up, p, jnp.int32(0), jnp.int32(2)))

    # 3. Grav-lift (unit 1 at (0,8,2)): Ascend costs 8 TU / 0 EU!
    asc_ok1, tu1, eu1 = can_move_vertical_3d(st_c, p, jnp.int32(1), jnp.int32(1))
    assert bool(asc_ok1) and int(tu1) == 8 and int(eu1) == 0

    # 4. Flying unit 2 at (0,5,4) ascends to Z=1 (8 TU / 0 EU), then flies East OVER the Z=0 wall at col 5!
    st_fly = st_c.replace(active_team=jnp.int32(1))
    asc_fly_act = 0 * env.actions_per_unit + 18 + 4 * n
    _, st_fly1, _, _, _ = jax.jit(lambda k, s, a: env.step(k, s, a, p))(jax.random.PRNGKey(2), st_fly, jnp.int32(asc_fly_act))
    assert int(st_fly1.unit_z[2]) == 1 and int(st_fly1.unit_tu[2]) == 52 and int(st_fly1.unit_energy[2]) == 60
    # Now step East (dir=2) across TILE_AIR at (1, 5, 5) — directly OVER the Z=0 wall at (0, 5, 5)!
    _, st_fly2, _, _, _ = jax.jit(lambda k, s, a: env.step(k, s, a, p))(jax.random.PRNGKey(3), st_fly1, jnp.int32(2))
    assert int(st_fly2.unit_z[2]) == 1 and tuple(int(v) for v in st_fly2.unit_pos[2]) == (5, 5), (
        "Flying unit at Z=1 must fly directly over Z=0 wall at (5,5)!"
    )


def test_3d_explosion_floor_collapse_falling_and_brutal_ai_3d():
    """OpenXcom TileEngine.cpp:1211-1483, 2706-2798, UnitFallBState.cpp:69-314 & Xilmi AIModule.cpp:3342:
    1. Solid floor blocks 3D LOS between Z=0 and Z=1; 3D HE explosion blasts a hole in Z=1 floor!
    2. Non-flying unit standing on blasted Z=1 floor immediately falls to Z=0; landing on unit below causes +10 stun to both!
    3. 3D Brutal AI uses Ascend action via stairs/grav-lift/flight to reach an enemy on an upper floor!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False, enable_multi_storey=True)
    p = EnvParams(
        rules=rules, enable_fow=False, enable_grenades=True, enable_reaction_fire=False,
        enable_under_armor=True, enable_multi_storey=True, n_floors=3,
    )
    _, st = env.reset(jax.random.PRNGKey(0), p)

    # Solid 2nd floor across [3..8, 3..8] with weak floor HP=20 so HE blast (power=90) punches a hole!
    t3 = jnp.full((3, 12, 12), TILE_AIR, dtype=jnp.uint8).at[0].set(jnp.uint8(TILE_OPEN)).at[1, 3:9, 3:9].set(jnp.uint8(TILE_OPEN))
    f3 = jnp.zeros((3, 12, 12), dtype=jnp.bool_).at[0].set(True).at[1, 3:9, 3:9].set(True)
    thp3 = jnp.zeros((3, 12, 12), dtype=jnp.int16).at[1, 3:9, 3:9].set(jnp.int16(20))
    e3 = jnp.zeros((3, 12, 12), dtype=jnp.uint8)
    s3 = jnp.zeros((3, 12, 12), dtype=jnp.uint8)

    # Unit 2 (non-flying) stands on Z=1 at (5,5); Unit 3 stands directly beneath on Z=0 at (5,5)!
    pos = jnp.array([[1, 1], [1, 2], [5, 5], [5, 5]], dtype=jnp.int32)
    uz = jnp.array([0, 0, 1, 0], dtype=jnp.int32)
    g3 = jnp.full((3, 12, 12), jnp.int8(-1), dtype=jnp.int8).at[0, 1, 1].set(0).at[0, 1, 2].set(1).at[1, 5, 5].set(2).at[0, 5, 5].set(3)

    # Before explosion: solid Z=1 floor blocks 3D LOS between (0,5,5) and (1,5,5)!
    assert not bool(has_los_3d(t3, f3, e3, s3, jnp.int32(0), jnp.int32(5), jnp.int32(5), jnp.int32(1), jnp.int32(5), jnp.int32(5)))

    st_b = st.replace(
        terrain_3d=t3, terrain_hp_3d=thp3, floor_mask_3d=f3, edge_walls_3d=e3, smoke_3d=s3,
        terrain=t3[0], unit_pos=pos, unit_z=uz, unit_grid_3d=g3, unit_grid=jnp.max(g3, axis=0),
        unit_hp=jnp.array([100, 100, 200, 200], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 200, 200], dtype=jnp.int32),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 10, dtype=jnp.int32),
        unit_under_armor=jnp.full((4,), 10, dtype=jnp.int32),
        unit_is_flying=jnp.zeros((4,), dtype=jnp.bool_),
    )
    st_exp, _, _, _, _ = explode_3d(st_b, p, jnp.int32(0), jnp.int32(1), jnp.int32(5), jnp.int32(5), jnp.int32(90))
    assert not bool(st_exp.floor_mask_3d[1, 5, 5]), "HE blast (power=90) must punch hole through 20-HP upper floor!"
    assert int(st_exp.unit_z[2]) == 0, "Non-flying unit 2 over blasted floor hole MUST fall to Z=0!"
    assert int(st_exp.unit_stun[2]) >= 10 and int(st_exp.unit_stun[3]) >= 10, (
        "Falling onto unit 3 at (0,5,5) must deal +10 landing collision stun to both units!"
    )
    # After floor hole: 3D LOS between (0,5,5) and (1,5,5) is now OPEN!
    assert bool(has_los_3d(st_exp.terrain_3d, st_exp.floor_mask_3d, st_exp.edge_walls_3d, s3, jnp.int32(0), jnp.int32(5), jnp.int32(5), jnp.int32(1), jnp.int32(5), jnp.int32(5)))

    # 3. 3D Brutal AI: Unit 0 at Z=0 standing on Grav-Lift (5, 5), Enemy 2 on Z=1 at (5, 7) (floor blocks LOS -> must climb!)
    t3_ai = t3.at[0, 5, 5].set(jnp.uint8(TILE_GRAV_LIFT)).at[1, 5, 5].set(jnp.uint8(TILE_GRAV_LIFT))
    pos_ai = jnp.array([[5, 5], [1, 1], [5, 7], [10, 10]], dtype=jnp.int32)
    uz_ai = jnp.array([0, 0, 1, 0], dtype=jnp.int32)
    g3_ai = jnp.full((3, 12, 12), jnp.int8(-1), dtype=jnp.int8).at[0, 5, 5].set(0).at[1, 5, 7].set(2)
    st_ai = st_b.replace(
        terrain_3d=t3_ai, floor_mask_3d=f3, edge_walls_3d=e3, smoke_3d=s3,
        unit_pos=pos_ai, unit_z=uz_ai, unit_grid_3d=g3_ai, unit_grid=jnp.max(g3_ai, axis=0),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        visible_3d=jnp.ones((2, 3, 12, 12), dtype=jnp.bool_),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        active_team=jnp.int32(0),
    )
    act_3d = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_ai))
    asc_u0 = 18 + 4 * env.units_per_team
    assert act_3d == asc_u0, f"3D Brutal AI standing on grav-lift below Z=1 enemy should Ascend ({asc_u0}), got {act_3d}"
