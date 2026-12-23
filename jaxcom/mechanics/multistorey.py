"""True OpenXcom 3D Multi-Storey Battlescape Mechanics & 4-Part Edge Tiles (Z = 0..n_floors-1, up to 4 floors).

Directly mirrors OpenXcom C++ ground truth:
- Tile.h / Tile.cpp / MapData.h: 3D (Z, Y, X) stacked floors/roofs & 4-part edge walls/windows/doors
  (O_FLOOR, O_WESTWALL, O_NORTHWALL, O_OBJECT).
- Pathfinding.cpp:334-365, 453-456, 766-807, 926-965 (validateUpDown: 8 TU / 0 EU flight & grav-lifts;
  6 TU / 3 EU stairs; edge-wall movement & diagonal corner checks; flying over walls & hovering in TILE_AIR).
- TileEngine.cpp:88-111 (roof shade), 1211-1483 (3D explosions across levels & floor holes),
  2225-2390 (3D DDA LOS/LOF crossing floors & edge walls/windows), 2706-2798 (applyGravity).
- UnitFallBState.cpp:69-314 (falling to solid floor below, landing collision stun & displacement).
- Xilmi AIModule.cpp:3342 (3D reachable pathfinding across Z levels via stairs, grav-lifts, & flight).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.state import (
    EnvParams,
    EnvState,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
    TILE_STAIRS_UP,
    TILE_GRAV_LIFT,
    TILE_AIR,
    EDGE_WEST_WALL,
    EDGE_NORTH_WALL,
    EDGE_WEST_WINDOW,
    EDGE_NORTH_WINDOW,
    EDGE_WEST_DOOR,
    EDGE_NORTH_DOOR,
)
from jaxcom.mechanics.los import DIR_DY, DIR_DX, MAX_VIEW_DISTANCE, MAX_VIEW_DISTANCE_SQR, MAX_DARKNESS_TO_SEE_UNITS, HUMAN_NIGHT_VISION_DIST
from jaxcom.mechanics.combat import get_damage_modifier
from jaxcom.mechanics.batching import set_at, add_at
from jaxcom.rules import DT_HE

_EDGE_WEST_ANY = jnp.uint8(EDGE_WEST_WALL | EDGE_WEST_WINDOW | EDGE_WEST_DOOR)
_EDGE_NORTH_ANY = jnp.uint8(EDGE_NORTH_WALL | EDGE_NORTH_WINDOW | EDGE_NORTH_DOOR)
_EDGE_WEST_OPAQUE = jnp.uint8(EDGE_WEST_WALL | EDGE_WEST_DOOR)    # windows (0x04) do NOT block LOS/LOF!
_EDGE_NORTH_OPAQUE = jnp.uint8(EDGE_NORTH_WALL | EDGE_NORTH_DOOR)  # windows (0x08) do NOT block LOS/LOF!

_DDA_3D_TS = jnp.linspace(0.0, 1.0, 22, dtype=jnp.float32)[1:-1]  # 20 interior 3D samples

FLY_VERTICAL_TU = 8       # Pathfinding.cpp:926-965 (8 TU / 0 EU)
GRAV_LIFT_TU = 8          # Pathfinding.cpp:950 (8 TU / 0 EU)
STAIRS_VERTICAL_TU = 6    # Walk onto/up stair ramp (6 TU / 3 EU)
STAIRS_VERTICAL_EU = 3


def edge_blocks_step_3d(
    edge_walls_3d: jnp.ndarray,
    z: jnp.ndarray,
    y0: jnp.ndarray,
    x0: jnp.ndarray,
    y1: jnp.ndarray,
    x1: jnp.ndarray,
    opaque_only: bool = False,
) -> jnp.ndarray:
    """Check if a 4-part edge wall/window/door blocks moving (opaque_only=False) or LOS (opaque_only=True)
    from (z, y0, x0) to adjacent tile (z, y1, x1).
    """
    _, h, w = edge_walls_3d.shape
    w_mask = _EDGE_WEST_OPAQUE if opaque_only else _EDGE_WEST_ANY
    n_mask = _EDGE_NORTH_OPAQUE if opaque_only else _EDGE_NORTH_ANY

    cy0 = jnp.clip(y0, 0, h - 1)
    cx0 = jnp.clip(x0, 0, w - 1)
    cy1 = jnp.clip(y1, 0, h - 1)
    cx1 = jnp.clip(x1, 0, w - 1)
    dy = y1 - y0
    dx = x1 - x0

    # Orthogonal crossings:
    # East (dx > 0): crosses West edge of (y0, x1)
    blk_e = (dx > 0) & ((edge_walls_3d[z, cy0, cx1] & w_mask) != 0)
    # West (dx < 0): crosses West edge of (y0, x0)
    blk_w = (dx < 0) & ((edge_walls_3d[z, cy0, cx0] & w_mask) != 0)
    # South (dy > 0): crosses North edge of (y1, x0)
    blk_s = (dy > 0) & ((edge_walls_3d[z, cy1, cx0] & n_mask) != 0)
    # North (dy < 0): crosses North edge of (y0, x0)
    blk_n = (dy < 0) & ((edge_walls_3d[z, cy0, cx0] & n_mask) != 0)

    # Diagonal corner check (Pathfinding.cpp:766-807): also check the 2 inner edges at the corner vertex!
    is_diag = (dy != 0) & (dx != 0)
    blk_diag_e = (dx > 0) & ((edge_walls_3d[z, cy1, cx1] & w_mask) != 0)
    blk_diag_w = (dx < 0) & ((edge_walls_3d[z, cy1, cx0] & w_mask) != 0)
    blk_diag_s = (dy > 0) & ((edge_walls_3d[z, cy1, cx1] & n_mask) != 0)
    blk_diag_n = (dy < 0) & ((edge_walls_3d[z, cy0, cx1] & n_mask) != 0)
    blk_diag = is_diag & (blk_diag_e | blk_diag_w | blk_diag_s | blk_diag_n)

    return blk_e | blk_w | blk_s | blk_n | blk_diag


def can_move_horizontal_3d(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    d: jnp.ndarray,
) -> jnp.ndarray:
    """Check if unit `uid` can step horizontally in direction `d` on its current floor `unit_z[uid]`.
    Flying units can fly across TILE_AIR (above walls/streets); non-flying units require a solid floor or stairs/grav-lift.
    """
    t3 = state.terrain_3d
    f3 = state.floor_mask_3d
    e3 = state.edge_walls_3d
    g3 = state.unit_grid_3d
    z = state.unit_z[uid]
    pos = state.unit_pos[uid]
    _, h, w = t3.shape
    ny = pos[0] + DIR_DY[d]
    nx = pos[1] + DIR_DX[d]
    in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    cy = jnp.clip(ny, 0, h - 1)
    cx = jnp.clip(nx, 0, w - 1)

    dst_t = t3[z, cy, cx]
    is_door = params.enable_doors & (dst_t == TILE_DOOR_CLOSED)
    is_walkable_tile = (dst_t == TILE_OPEN) | (dst_t == TILE_STAIRS_UP) | (dst_t == TILE_GRAV_LIFT)
    is_flyable_tile = is_walkable_tile | (dst_t == TILE_AIR)
    is_fly = state.unit_is_flying[uid]

    # Non-flying units require floor_mask_3d[z, cy, cx] (or grav-lift/stairs) so they don't step into empty air
    has_support = f3[z, cy, cx] | (dst_t == TILE_GRAV_LIFT) | (dst_t == TILE_STAIRS_UP)
    tile_ok = jnp.where(is_fly, is_flyable_tile, is_walkable_tile & has_support)

    # Edge wall check (blocks walking & flying through solid/window/door edges)
    edge_blk = edge_blocks_step_3d(e3, z, pos[0], pos[1], cy, cx, opaque_only=False)

    # Diagonal corner solid-tile check
    if params.enable_diag_clip:
        t_c1 = t3[z, pos[0], cx]
        t_c2 = t3[z, cy, pos[1]]
        diag_blk = ((d % 2) == 1) & (
            (t_c1 == TILE_FULL_WALL) | (t_c1 == TILE_DOOR_CLOSED)
            | (t_c2 == TILE_FULL_WALL) | (t_c2 == TILE_DOOR_CLOSED)
        )
    else:
        diag_blk = jnp.bool_(False)

    occ_ok = g3[z, cy, cx] < 0
    return in_b & (~edge_blk) & (~diag_blk) & ((tile_ok & occ_ok) | is_door)


def can_move_vertical_3d(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    dz: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom Pathfinding.cpp:334-365, 926-965 (validateUpDown):
    Check if unit `uid` can Ascend (dz=+1) or Descend (dz=-1) in-place.
    Returns (is_legal, tu_cost, eu_cost).
    """
    t3 = state.terrain_3d
    f3 = state.floor_mask_3d
    g3 = state.unit_grid_3d
    n_z = t3.shape[0]
    z = state.unit_z[uid]
    pos = state.unit_pos[uid]
    nz = z + dz
    in_z = (nz >= 0) & (nz < n_z)
    cnz = jnp.clip(nz, 0, n_z - 1)
    y, x = pos[0], pos[1]

    cur_t = t3[z, y, x]
    dst_t = t3[cnz, y, x]
    dst_occ_ok = g3[cnz, y, x] < 0
    dst_not_solid = (dst_t != TILE_FULL_WALL) & (dst_t != TILE_DOOR_CLOSED) & (dst_t != TILE_HALF_COVER)

    is_up = dz > 0
    z_hi = jnp.where(is_up, cnz, z)
    z_lo = jnp.where(is_up, z, cnz)

    # 1. Grav-lift shaft: 8 TU / 0 EU (Pathfinding.cpp:950)
    use_grav = (t3[z_lo, y, x] == TILE_GRAV_LIFT) | (t3[z_hi, y, x] == TILE_GRAV_LIFT)
    # 2. Stairs: 6 TU / 3 EU when stair is at z_lo and z_hi has floor/landing
    use_stairs = (t3[z_lo, y, x] == TILE_STAIRS_UP) & f3[z_hi, y, x]
    # 3. 3D Flight: 8 TU / 0 EU through open air (~floor_mask_3d[z_hi, y, x])!
    use_fly = state.unit_is_flying[uid] & (~f3[z_hi, y, x])

    # Non-flying unit descending onto z-1 needs support; ascending onto z+1 via stairs/grav-lift needs landing
    support_ok = state.unit_is_flying[uid] | f3[cnz, y, x] | (dst_t == TILE_GRAV_LIFT) | (dst_t == TILE_STAIRS_UP)

    tu_cost = jnp.where(use_fly | use_grav, jnp.int32(FLY_VERTICAL_TU), jnp.int32(STAIRS_VERTICAL_TU))
    eu_cost = jnp.where(
        params.enable_stamina & (~use_fly) & (~use_grav),
        jnp.int32(STAIRS_VERTICAL_EU),
        jnp.int32(0),
    )
    if params.enable_kneel_standup:
        tu_cost = tu_cost + jnp.where(state.unit_kneeling[uid], jnp.int32(8), jnp.int32(0))

    has_tu = state.unit_tu[uid] >= tu_cost
    has_eu = (~jnp.asarray(params.enable_stamina, dtype=jnp.bool_)) | (state.unit_energy[uid] >= eu_cost)
    legal = in_z & dst_occ_ok & dst_not_solid & support_ok & (use_grav | use_stairs | use_fly) & has_tu & has_eu
    return legal, tu_cost, eu_cost


def apply_gravity_3d(state: EnvState, params: EnvParams) -> EnvState:
    """OpenXcom TileEngine.cpp:2706-2798 & UnitFallBState.cpp:69-314:
    Every alive non-flying unit at z > 0 with no supporting floor (and not in a grav-lift)
    falls down to the highest solid floor below; landing on another unit causes +10 collision stun
    and displaces the falling unit to an adjacent open tile if possible.
    """
    if state.terrain_3d is None or state.floor_mask_3d is None or state.unit_z is None:
        return state
    t3 = state.terrain_3d
    f3 = state.floor_mask_3d
    g3 = state.unit_grid_3d
    n_z, h, w = t3.shape
    n_u = state.unit_alive.shape[0]
    zs_all = jnp.arange(n_z, dtype=jnp.int32)

    def _check_one(uid, carry):
        uz, upos, ustun, grid3 = carry
        z = uz[uid]
        y, x = upos[uid, 0], upos[uid, 1]
        unsupported = (
            state.unit_alive[uid]
            & (~state.unit_is_flying[uid])
            & (z > 0)
            & (~f3[z, y, x])
            & (t3[z, y, x] != TILE_GRAV_LIFT)
        )
        # Highest z_land < z where floor_mask_3d[z_land, y, x] is True (z=0 always has floor)
        below_solid = (zs_all < z) & f3[:, y, x]
        z_land = jnp.max(jnp.where(below_solid, zs_all, jnp.int32(0)))

        # Check collision at (z_land, y, x)
        occ_uid = grid3[z_land, y, x].astype(jnp.int32)
        collided = unsupported & (occ_uid >= 0) & (occ_uid != uid)

        # Try nudging falling unit to an adjacent open tile on z_land if collided
        def _adj_ok(d):
            ny = jnp.clip(y + DIR_DY[d], 0, h - 1)
            nx = jnp.clip(x + DIR_DX[d], 0, w - 1)
            in_b = (y + DIR_DY[d] >= 0) & (y + DIR_DY[d] < h) & (x + DIR_DX[d] >= 0) & (x + DIR_DX[d] < w)
            return in_b & (t3[z_land, ny, nx] == TILE_OPEN) & f3[z_land, ny, nx] & (grid3[z_land, ny, nx] < 0)

        adj_m = jax.vmap(_adj_ok)(jnp.arange(8, dtype=jnp.int32))
        has_adj = jnp.any(adj_m)
        best_d = jnp.argmax(adj_m)
        ly = jnp.where(collided & has_adj, y + DIR_DY[best_d], y)
        lx = jnp.where(collided & has_adj, x + DIR_DX[best_d], x)

        # Update grid3, uz, upos, stun
        g3_clr = grid3.at[z, y, x].set(jnp.where(grid3[z, y, x] == uid, jnp.int8(-1), grid3[z, y, x]))
        g3_new = jnp.where(unsupported, g3_clr.at[z_land, ly, lx].set(uid.astype(jnp.int8)), grid3)
        uz_new = set_at(uz, uid, jnp.where(unsupported, z_land, z))
        upos_new = set_at(upos, uid, jnp.where(unsupported, jnp.array([ly, lx], dtype=jnp.int32), upos[uid]))
        # UnitFallBState.cpp: landing on a unit stuns both (+10 stun)
        ustun_new = set_at(ustun, uid, ustun[uid] + jnp.where(collided, jnp.int32(10), jnp.int32(0)))
        safe_occ = jnp.maximum(0, occ_uid)
        ustun_new = set_at(ustun_new, safe_occ, ustun_new[safe_occ] + jnp.where(collided, jnp.int32(10), jnp.int32(0)))
        return uz_new, upos_new, ustun_new, g3_new

    uz_f, upos_f, ustun_f, g3_f = jax.lax.fori_loop(
        0, n_u, _check_one, (state.unit_z, state.unit_pos, state.unit_stun, g3)
    )
    # Sync 2D unit_grid projection (highest alive unit per (y, x))
    g2_proj = jnp.max(g3_f, axis=0)
    return state.replace(
        unit_z=uz_f,
        unit_pos=upos_f,
        unit_stun=ustun_f,
        unit_grid_3d=g3_f,
        unit_grid=g2_proj,
    )


def compute_roof_mask_3d(floor_mask_3d: jnp.ndarray) -> jnp.ndarray:
    """OpenXcom TileEngine.cpp:100-108: tile (z, y, x) is under a roof iff any z2 > z has floor_mask_3d[z2, y, x]."""
    n_z = floor_mask_3d.shape[0]
    layers = []
    for z in range(n_z):
        if z + 1 < n_z:
            layers.append(jnp.any(floor_mask_3d[z + 1 :], axis=0))
        else:
            layers.append(jnp.zeros(floor_mask_3d.shape[1:], dtype=jnp.bool_))
    return jnp.stack(layers, axis=0)


def has_los_3d(
    terrain_3d: jnp.ndarray,
    floor_mask_3d: jnp.ndarray,
    edge_walls_3d: jnp.ndarray,
    smoke_3d: jnp.ndarray,
    z0: jnp.ndarray,
    y0: jnp.ndarray,
    x0: jnp.ndarray,
    z1: jnp.ndarray,
    y1: jnp.ndarray,
    x1: jnp.ndarray,
) -> jnp.ndarray:
    """OpenXcom TileEngine.cpp:2225-2390 (3D calculateLine):
    20-step 3D DDA across (Z, H, W) checking:
    - Solid tiles (TILE_FULL_WALL, TILE_DOOR_CLOSED)
    - 4-part edge walls/doors (EDGE_WEST_WALL/DOOR, EDGE_NORTH_WALL/DOOR) — WINDOWS (0x04/0x08) PASS!
    - Solid intervening floors (floor_mask_3d[z_hi, sy, sx]) whenever ray crosses between Z levels!
    - 3D smoke occlusion (smoke // 3) and 20-tile max view range.
    """
    n_z, h, w = terrain_3d.shape
    dz = (z1 - z0).astype(jnp.float32)
    dy = (y1 - y0).astype(jnp.float32)
    dx = (x1 - x0).astype(jnp.float32)
    d2 = dy * dy + dx * dx + dz * dz
    dist = jnp.sqrt(d2 + 1e-6)

    # Include endpoints at start/end to detect consecutive edge & floor crossings cleanly
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sz = _RT.los22_samples(n_z, z0, z1)
        sy = _RT.los22_samples(h, y0, y1)
        sx = _RT.los22_samples(w, x0, x1)
    else:
        ts = jnp.linspace(0.0, 1.0, 22, dtype=jnp.float32)
        sz = jnp.clip(jnp.floor(z0.astype(jnp.float32) + 0.5 + ts * dz).astype(jnp.int32), 0, n_z - 1)
        sy = jnp.clip(jnp.floor(y0.astype(jnp.float32) + 0.5 + ts * dy).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.floor(x0.astype(jnp.float32) + 0.5 + ts * dx).astype(jnp.int32), 0, w - 1)

    is_end = ((sz == z0) & (sy == y0) & (sx == x0)) | ((sz == z1) & (sy == y1) & (sx == x1))
    interior = ~is_end

    # 1. Solid tile blockage on interior samples
    t_vals = terrain_3d[sz, sy, sx]
    tile_blk = jnp.any(interior & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED)))

    # 2. Floor crossing blockage between consecutive samples (k-1 -> k)
    pz, py, px = sz[:-1], sy[:-1], sx[:-1]
    nz, ny, nx = sz[1:], sy[1:], sx[1:]
    z_crossed = nz != pz
    z_hi = jnp.maximum(pz, nz)
    # Crossing floor at either (py, px) or (ny, nx) is blocked if floor_mask_3d[z_hi] is solid!
    floor_blk = jnp.any(z_crossed & (floor_mask_3d[z_hi, py, px] | floor_mask_3d[z_hi, ny, nx]))

    # 3. 4-part edge wall/door blockage (windows 0x04/0x08 do NOT block!)
    step_moved_xy = (ny != py) | (nx != px)
    edge_blk_steps = jax.vmap(
        lambda zz, ay, ax, by, bx: edge_blocks_step_3d(edge_walls_3d, zz, ay, ax, by, bx, opaque_only=True)
    )(pz, py, px, ny, nx)
    edge_blk = jnp.any(step_moved_xy & edge_blk_steps)

    # 4. 3D smoke occlusion along unique interior tiles
    flat3 = sz * (h * w) + sy * w + sx
    prev_f = jnp.concatenate([jnp.array([-1], dtype=jnp.int32), flat3[:-1]])
    uniq_int = interior & (flat3 != prev_f)
    smoke_pen = jnp.sum(jnp.where(uniq_int, (smoke_3d[sz, sy, sx] // 3).astype(jnp.float32), 0.0))

    same_pt = (z0 == z1) & (y0 == y1) & (x0 == x1)
    ok = (d2 <= float(MAX_VIEW_DISTANCE_SQR)) & (~tile_blk) & (~floor_blk) & (~edge_blk) & ((dist + smoke_pen) <= float(MAX_VIEW_DISTANCE))
    return same_pt | ok


def unit_vis_3d(
    terrain_3d: jnp.ndarray,
    floor_mask_3d: jnp.ndarray,
    edge_walls_3d: jnp.ndarray,
    smoke_3d: jnp.ndarray,
    eff_shade_2d: jnp.ndarray,
    uz: jnp.ndarray,
    upos: jnp.ndarray,
    ufacing: jnp.ndarray,
    ualive: jnp.ndarray,
    has_darkvision: jnp.ndarray,
) -> jnp.ndarray:
    """Vectorized 3D FoW visibility mask (Z, H, W) for one unit across all floors!"""
    n_z, h, w = terrain_3d.shape
    zs = jnp.arange(n_z, dtype=jnp.int32)
    ys = jnp.arange(h, dtype=jnp.int32)
    xs = jnp.arange(w, dtype=jnp.int32)
    gz, gy, gx = jnp.meshgrid(zs, ys, xs, indexing="ij")  # (Z, H, W)

    dy = gy - upos[0]
    dx = gx - upos[1]
    dz = gz - uz
    d2 = dy * dy + dx * dx + dz * dz
    dist = jnp.sqrt(d2.astype(jnp.float32) + 1e-6)
    in_rng = d2 <= MAX_VIEW_DISTANCE_SQR

    adx = jnp.abs(dx)
    ady = jnp.abs(dy)
    c0 = (dy <= 0) & (adx <= -dy)
    c1 = (dy <= 0) & (dx >= 0)
    c2 = (dx >= 0) & (ady <= dx)
    c3 = (dy >= 0) & (dx >= 0)
    c4 = (dy >= 0) & (adx <= dy)
    c5 = (dy >= 0) & (dx <= 0)
    c6 = (dx <= 0) & (ady <= -dx)
    c7 = (dy <= 0) & (dx <= 0)
    cones = jnp.stack([c0, c1, c2, c3, c4, c5, c6, c7], axis=0)
    in_cone = cones[ufacing] | ((dy == 0) & (dx == 0))

    # Fast vectorized 3D DDA over (Z, H, W)
    def _chk_cell(tz, ty, tx):
        return has_los_3d(terrain_3d, floor_mask_3d, edge_walls_3d, smoke_3d, uz, upos[0], upos[1], tz, ty, tx)

    los_3d = jax.vmap(jax.vmap(jax.vmap(_chk_cell)))(gz, gy, gx)

    # Night vision check (with roof shade if eff_shade_2d is provided)
    roof_m = compute_roof_mask_3d(floor_mask_3d)
    eff_sh_3d = jnp.clip(eff_shade_2d[None, :, :] + jnp.where(roof_m & (eff_shade_2d[None, :, :] <= 4), 2, 0), 0, 15)
    max_vis_d = jnp.where(
        (~has_darkvision) & (eff_sh_3d > MAX_DARKNESS_TO_SEE_UNITS),
        jnp.float32(HUMAN_NIGHT_VISION_DIST),
        jnp.float32(MAX_VIEW_DISTANCE),
    )

    vis = in_cone & in_rng & los_3d & (dist <= max_vis_d)
    vis = vis.at[uz, upos[0], upos[1]].set(True)
    return jnp.where(ualive, vis, jnp.zeros((n_z, h, w), dtype=jnp.bool_))


def explode_3d(
    state: EnvState,
    params: EnvParams,
    t_team: jnp.ndarray,
    bz: jnp.ndarray,
    by: jnp.ndarray,
    bx: jnp.ndarray,
    power: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom TileEngine.cpp:1211-1483 (3D explode across Z levels):
    - Propagates blast across (Z, H, W) with vertical attenuation & solid-floor attenuation (-15/floor).
    - Damages upper floors (z > 0): when terrain_hp_3d <= 0, punches a hole (floor_mask_3d -> False, TILE_AIR)!
    - Triggers apply_gravity_3d so non-flying units standing over blasted floor holes immediately fall!
    - Uses SIDE_UNDER armor for units above or at ground-zero of the blast.
    """
    t3 = state.terrain_3d
    thp3 = state.terrain_hp_3d
    f3 = state.floor_mask_3d
    g3 = state.unit_grid_3d
    n_z, h, w = t3.shape
    rng, k_u, k_t = jax.random.split(state.rng, 3)

    zs = jnp.arange(n_z, dtype=jnp.int32)
    ys = jnp.arange(h, dtype=jnp.int32)
    xs = jnp.arange(w, dtype=jnp.int32)
    gz, gy, gx = jnp.meshgrid(zs, ys, xs, indexing="ij")
    d3 = jnp.sqrt(((gy - by) ** 2 + (gx - bx) ** 2 + (1.5 * (gz - bz)) ** 2).astype(jnp.float32))
    in_b3 = d3 <= 2.3
    fall3 = jnp.maximum(0.0, 1.0 - 0.30 * d3)
    t_dmg3 = jnp.where(in_b3, (power.astype(jnp.float32) * fall3 * jax.random.uniform(k_t, (n_z, h, w), minval=0.5, maxval=1.5)).astype(jnp.int32), 0)

    # Destructible walls/doors/cover AND upper floors (z > 0 & floor_mask_3d)!
    dest_tile = (t3 == TILE_FULL_WALL) | (t3 == TILE_HALF_COVER) | (t3 == TILE_DOOR_CLOSED) | ((gz > 0) & f3)
    new_thp_raw = thp3.astype(jnp.int32) - jnp.where(dest_tile, t_dmg3, 0)
    broken = dest_tile & (new_thp_raw <= 0)
    # Upper floor broken -> hole (TILE_AIR, floor_mask=False)! Wall broken -> HALF_COVER; door/cover -> OPEN
    is_upper_floor_hole = broken & (gz > 0) & (t3 != TILE_FULL_WALL) & (t3 != TILE_HALF_COVER) & (t3 != TILE_DOOR_CLOSED)
    new_t3 = jnp.where(
        is_upper_floor_hole,
        jnp.uint8(TILE_AIR),
        jnp.where(broken, jnp.where(t3 == TILE_FULL_WALL, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)), t3),
    )
    new_f3 = jnp.where(is_upper_floor_hole, jnp.bool_(False), f3)
    new_thp3 = jnp.where(broken, jnp.where(t3 == TILE_FULL_WALL, jnp.int16(25), jnp.int16(0)), jnp.maximum(0, new_thp_raw).astype(jnp.int16))
    # Also blow away edge walls at blast center
    new_e3 = jnp.where(d3 <= 1.2, jnp.uint8(0), state.edge_walls_3d)

    # Unit damage across Z levels (attenuated by solid intervening floor!)
    n_u = state.unit_alive.shape[0]
    uz = state.unit_z
    upos = state.unit_pos
    u_dz = uz - bz
    u_dy = upos[:, 0] - by
    u_dx = upos[:, 1] - bx
    u_d3 = jnp.sqrt((u_dy ** 2 + u_dx ** 2 + (1.5 * u_dz) ** 2).astype(jnp.float32))
    u_in = state.unit_alive & (u_d3 <= 2.3)
    # Check if a solid floor sits between bz and uz at unit's (y, x)
    z_hi_u = jnp.clip(jnp.maximum(bz, uz), 0, n_z - 1)
    floor_between = (uz != bz) & f3[z_hi_u, upos[:, 0], upos[:, 1]]
    he_dmod = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_HE))
    u_roll = jax.random.uniform(k_u, (n_u,), minval=0.5, maxval=1.5)
    raw_u = jnp.maximum(
        0,
        (power.astype(jnp.float32) * jnp.maximum(0.0, 1.0 - 0.30 * u_d3) * u_roll * he_dmod).astype(jnp.int32)
        - jnp.where(floor_between, jnp.int32(15), jnp.int32(0)),
    )
    if params.enable_under_armor:
        u_arm_under = state.unit_under_armor if state.unit_under_armor is not None else params.rules.armor_under[state.unit_armor_id]
        use_under = ((jnp.abs(u_dy) < 2) & (jnp.abs(u_dx) < 2)) | (uz > bz)
        eff_arm = jnp.where(use_under, u_arm_under, state.unit_armor[:, 1])
    else:
        eff_arm = state.unit_armor[:, 1]
    net_d = jnp.where(u_in, jnp.maximum(0, raw_u - eff_arm), jnp.int32(0))
    new_hp = jnp.maximum(0, state.unit_hp - net_d)
    killed = u_in & (new_hp <= 0)
    new_alive = state.unit_alive & (~killed)

    # Clear killed units from 3D grid
    def _clr_u(i, gr):
        return jnp.where(killed[i], gr.at[uz[i], upos[i, 0], upos[i, 1]].set(jnp.int8(-1)), gr)
    new_g3 = jax.lax.fori_loop(0, n_u, _clr_u, g3)

    is_enemy = state.unit_team != t_team
    is_ally = state.unit_team == t_team
    ed = jnp.sum(jnp.where(is_enemy, net_d, 0)).astype(jnp.int32)
    ek = jnp.sum(killed & is_enemy).astype(jnp.int32)
    sd = jnp.sum(jnp.where(is_ally, net_d, 0)).astype(jnp.int32)
    sk = jnp.sum(killed & is_ally).astype(jnp.int32)

    st_mid = state.replace(
        rng=rng,
        terrain_3d=new_t3,
        terrain_hp_3d=new_thp3,
        floor_mask_3d=new_f3,
        edge_walls_3d=new_e3,
        terrain=new_t3[0],
        terrain_hp=new_thp3[0],
        unit_grid_3d=new_g3,
        unit_grid=jnp.max(new_g3, axis=0),
        unit_alive=new_alive,
        unit_hp=new_hp,
        unit_got_hit=state.unit_got_hit | (net_d > 0),
        stats=state.stats.replace(
            grenade_kills=add_at(state.stats.grenade_kills, t_team, ek),
            cover_destroyed=add_at(state.stats.cover_destroyed, t_team, jnp.sum(broken).astype(jnp.int32)),
            damage_dealt=add_at(state.stats.damage_dealt, t_team, ed),
            kills=add_at(state.stats.kills, t_team, ek),
        ),
    )
    # Apply gravity immediately: any non-flying unit standing over a blasted upper-floor hole falls!
    st_out = apply_gravity_3d(st_mid, params)
    return st_out, ed, ek, sd, sk


def generate_multistorey_map(
    key: jnp.ndarray,
    n_floors: int,
    height: int,
    width: int,
    map_mode: int | jnp.ndarray = 1,
    enable_doors: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pure-JAX generator for real multi-storey 3D UFO & Urban Terror maps (Z = 0..n_floors-1, up to 4 floors).

    Returns (terrain_3d, terrain_hp_3d, floor_mask_3d, edge_walls_3d, door_orig_mask_2d):
    - UFO mode (map_mode == 1): multi-deck UFO hull with UFO sliding doors on Z=0, central Grav-Lift shafts
      connecting Z=0 -> Z=1 (and Z=2 if n_floors>=3), upper command deck on Z=1, roof on Z=2, open sky on Z=3.
    - Urban mode (map_mode != 1): multi-storey city buildings with ground storefronts, 4-part edge walls with
      street-facing WINDOWS (0x04/0x08), interior Stairwells (TILE_STAIRS_UP) linking Z=0->Z=1->Z=2, and rooftops!
    """
    n_z = max(1, int(n_floors))
    k_c, k_cov = jax.random.split(key, 2)
    ys, xs = jnp.meshgrid(jnp.arange(height, dtype=jnp.int32), jnp.arange(width, dtype=jnp.int32), indexing="ij")

    # Initialize: Z=0 is solid ground (TILE_OPEN, floor_mask=True); Z>=1 starts as open sky (TILE_AIR, floor_mask=False)
    t3 = jnp.full((n_z, height, width), TILE_AIR, dtype=jnp.uint8).at[0].set(jnp.uint8(TILE_OPEN))
    f3 = jnp.zeros((n_z, height, width), dtype=jnp.bool_).at[0].set(True)
    e3 = jnp.zeros((n_z, height, width), dtype=jnp.uint8)
    door_orig = jnp.zeros((height, width), dtype=jnp.bool_)

    door_tile = jnp.where(jnp.asarray(enable_doors, dtype=jnp.bool_), jnp.uint8(TILE_DOOR_CLOSED), jnp.uint8(TILE_OPEN))

    # --- Layout A: Multi-Deck UFO (central hull + Grav-Lift shafts + upper command deck!) ---
    cy, cx = height // 2, width // 2
    ry = max(2, min(4, height // 4))
    rx = max(2, min(4, width // 4))
    in_ufo = (jnp.abs(ys - cy) <= ry) & (jnp.abs(xs - cx) <= rx)
    ufo_wall = in_ufo & ((jnp.abs(ys - cy) == ry) | (jnp.abs(xs - cx) == rx))
    ufo_inner = in_ufo & (~ufo_wall)
    ufo_doors = ((ys == cy) & ((xs == cx - rx) | (xs == cx + rx)))
    grav_shaft = (ys == cy) & (xs == cx)

    t3_ufo = t3.at[0].set(jnp.where(ufo_doors, door_tile, jnp.where(ufo_wall, jnp.uint8(TILE_FULL_WALL), jnp.where(grav_shaft, jnp.uint8(TILE_GRAV_LIFT), t3[0]))))
    f3_ufo = f3
    e3_ufo = e3
    if n_z >= 2:
        # Z=1: Upper UFO command deck inside hull footprint!
        t3_u1 = jnp.where(
            grav_shaft, jnp.uint8(TILE_GRAV_LIFT),
            jnp.where(ufo_wall, jnp.uint8(TILE_FULL_WALL), jnp.where(ufo_inner, jnp.uint8(TILE_OPEN), jnp.uint8(TILE_AIR)))
        )
        t3_ufo = t3_ufo.at[1].set(t3_u1)
        f3_ufo = f3_ufo.at[1].set(in_ufo & (~grav_shaft))
        # Add edge windows along East/West upper deck walls so commanders can snipe out!
        e3_ufo = e3_ufo.at[1].set(
            jnp.where((ys == cy) & ((xs == cx - rx + 1) | (xs == cx + rx)), jnp.uint8(EDGE_WEST_WINDOW), jnp.uint8(0))
        )
    if n_z >= 3:
        # Z=2: UFO upper bridge / roof deck over inner command core
        in_core = (jnp.abs(ys - cy) <= max(1, ry - 1)) & (jnp.abs(xs - cx) <= max(1, rx - 1))
        t3_u2 = jnp.where(grav_shaft, jnp.uint8(TILE_GRAV_LIFT), jnp.where(in_core, jnp.uint8(TILE_OPEN), jnp.uint8(TILE_AIR)))
        t3_ufo = t3_ufo.at[2].set(t3_u2)
        f3_ufo = f3_ufo.at[2].set(in_core & (~grav_shaft))
    # Z=3 (if n_z == 4): open sky (TILE_AIR) for high-altitude flight!
    door_orig_ufo = ufo_doors

    # --- Layout B: Multi-Storey Urban Terror Buildings (4-part edge walls/windows + Stairwells + Rooftops!) ---
    # Two multi-storey buildings flanking a central street (cols 3..width-4)
    b1 = (ys >= 1) & (ys <= max(3, height // 2 - 2)) & (xs >= 3) & (xs <= max(5, width - 4))
    b2 = (ys >= min(height - 4, height // 2 + 2)) & (ys <= height - 2) & (xs >= 3) & (xs <= max(5, width - 4))
    in_bldg = b1 | b2
    b1_stair = (ys == 2) & (xs == 4)
    b2_stair = (ys == height - 3) & (xs == width - 5)
    stairs_m = (b1_stair & b1) | (b2_stair & b2)

    # 4-part edge walls on North/West boundaries of buildings with street-facing WINDOWS!
    n_edge_b1 = (ys == 1) & (xs >= 3) & (xs <= max(5, width - 4))
    s_edge_b1 = (ys == max(3, height // 2 - 2) + 1) & (xs >= 3) & (xs <= max(5, width - 4))
    n_edge_b2 = (ys == min(height - 4, height // 2 + 2)) & (xs >= 3) & (xs <= max(5, width - 4))
    w_edge_b = in_bldg & (xs == 3)
    # Street-facing South edge of b1 & North edge of b2 get WINDOWS on even x, solid WALL on odd x (except doorway at center!)
    door_x = width // 2
    e_urb_0 = jnp.zeros((height, width), dtype=jnp.uint8)
    e_urb_0 = jnp.where(n_edge_b1, e_urb_0 | jnp.uint8(EDGE_NORTH_WALL), e_urb_0)
    e_urb_0 = jnp.where(w_edge_b, e_urb_0 | jnp.uint8(EDGE_WEST_WALL), e_urb_0)
    e_urb_0 = jnp.where(
        (s_edge_b1 | n_edge_b2) & (xs != door_x),
        e_urb_0 | jnp.where((xs % 2) == 0, jnp.uint8(EDGE_NORTH_WINDOW), jnp.uint8(EDGE_NORTH_WALL)),
        e_urb_0,
    )
    t3_urb = t3.at[0].set(jnp.where(stairs_m, jnp.uint8(TILE_STAIRS_UP), t3[0]))
    f3_urb = f3
    e3_urb = e3.at[0].set(e_urb_0)
    if n_z >= 2:
        # Z=1: 2nd-floor interiors with street-facing windows & stairwells!
        t3_urb = t3_urb.at[1].set(jnp.where(stairs_m & (n_z >= 3), jnp.uint8(TILE_STAIRS_UP), jnp.where(in_bldg, jnp.uint8(TILE_OPEN), jnp.uint8(TILE_AIR))))
        f3_urb = f3_urb.at[1].set(in_bldg)
        e3_urb = e3_urb.at[1].set(e_urb_0)
    if n_z >= 3:
        # Z=2: Rooftops with half-cover parapet edges overlooking the street!
        parapet = in_bldg & ((ys == max(3, height // 2 - 2)) | (ys == min(height - 4, height // 2 + 2))) & (~stairs_m)
        t3_urb = t3_urb.at[2].set(jnp.where(parapet, jnp.uint8(TILE_HALF_COVER), jnp.where(in_bldg, jnp.uint8(TILE_OPEN), jnp.uint8(TILE_AIR))))
        f3_urb = f3_urb.at[2].set(in_bldg)
    door_orig_urb = jnp.zeros((height, width), dtype=jnp.bool_)

    use_ufo = jnp.asarray(map_mode, dtype=jnp.int32) == 1
    out_t3 = jnp.where(use_ufo, t3_ufo, t3_urb)
    out_f3 = jnp.where(use_ufo, f3_ufo, f3_urb)
    out_e3 = jnp.where(use_ufo, e3_ufo, e3_urb)
    out_door_orig = jnp.where(use_ufo, door_orig_ufo, door_orig_urb)

    # Assign destructible HP per tile & upper floor (walls=60, cover=30, doors=25, upper floors=40)
    zs_g = jnp.arange(n_z, dtype=jnp.int32)[:, None, None]
    out_thp3 = jnp.where(
        out_t3 == TILE_FULL_WALL, jnp.int16(60),
        jnp.where(
            out_t3 == TILE_HALF_COVER, jnp.int16(30),
            jnp.where(
                out_t3 == TILE_DOOR_CLOSED, jnp.int16(25),
                jnp.where((zs_g > 0) & out_f3, jnp.int16(40), jnp.int16(0)),
            ),
        ),
    )
    return out_t3, out_thp3, out_f3, out_e3, out_door_orig


def bfs_distance_field_3d(
    terrain_3d: jnp.ndarray,
    floor_mask_3d: jnp.ndarray,
    edge_walls_3d: jnp.ndarray,
    goal_z: jnp.ndarray,
    goal_pos: jnp.ndarray,
    is_flying: jnp.ndarray,
    iters: int = 16,
) -> jnp.ndarray:
    """Pure-JAX 3D Bellman-Ford BFS across (Z, H, W) for Brutal AI (Xilmi AIModule.cpp:3342).
    Routes through horizontal steps (respecting 4-part edge walls!), stairs, grav-lifts, and 3D flight!
    """
    n_z, h, w = terrain_3d.shape
    inf = jnp.float32(64.0)
    dist = jnp.full((n_z, h, w), inf, dtype=jnp.float32)
    gz = jnp.clip(goal_z, 0, n_z - 1)
    gy = jnp.clip(goal_pos[0], 0, h - 1)
    gx = jnp.clip(goal_pos[1], 0, w - 1)
    dist = dist.at[gz, gy, gx].set(jnp.float32(0.0))

    walkable = (terrain_3d == TILE_OPEN) | (terrain_3d == TILE_STAIRS_UP) | (terrain_3d == TILE_GRAV_LIFT) | (terrain_3d == TILE_DOOR_CLOSED)
    passable = jnp.where(
        is_flying,
        walkable | (terrain_3d == TILE_AIR),
        walkable & (floor_mask_3d | (terrain_3d == TILE_GRAV_LIFT) | (terrain_3d == TILE_STAIRS_UP)),
    )

    # Precompute orthogonal edge blocks across (Z, H, W)
    blk_w = (edge_walls_3d & _EDGE_WEST_ANY) != 0   # blocks (y, x-1) <-> (y, x)
    blk_n = (edge_walls_3d & _EDGE_NORTH_ANY) != 0  # blocks (y-1, x) <-> (y, x)
    blk_e = jnp.pad(blk_w[:, :, 1:], ((0, 0), (0, 0), (0, 1)), constant_values=True)
    blk_s = jnp.pad(blk_n[:, 1:, :], ((0, 0), (0, 1), (0, 0)), constant_values=True)

    # Vertical transition masks between z and z+1 (shape (Z-1, H, W))
    if n_z > 1:
        can_v_link = (
            (terrain_3d[:-1] == TILE_GRAV_LIFT)
            | (terrain_3d[1:] == TILE_GRAV_LIFT)
            | ((terrain_3d[:-1] == TILE_STAIRS_UP) & floor_mask_3d[1:])
            | (is_flying & (~floor_mask_3d[1:]))
        )
    else:
        can_v_link = None

    def _relax(_, d):
        p = jnp.pad(d, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=inf)
        d_n = jnp.where(blk_n, inf, p[:, :-2, 1:-1]) + 1.0
        d_s = jnp.where(blk_s, inf, p[:, 2:, 1:-1]) + 1.0
        d_w = jnp.where(blk_w, inf, p[:, 1:-1, :-2]) + 1.0
        d_e = jnp.where(blk_e, inf, p[:, 1:-1, 2:]) + 1.0
        cand = jnp.minimum(d, jnp.minimum(jnp.minimum(d_n, d_s), jnp.minimum(d_w, d_e)))
        if n_z > 1:
            # Propagate up (from z to z+1) and down (from z+1 to z) across valid stairs / grav-lifts / flight shafts
            from_below = jnp.where(can_v_link, d[:-1] + 1.5, inf)
            from_above = jnp.where(can_v_link, d[1:] + 1.5, inf)
            cand = cand.at[1:].set(jnp.minimum(cand[1:], from_below))
            cand = cand.at[:-1].set(jnp.minimum(cand[:-1], from_above))
        return jnp.where(passable, cand, inf)

    return jax.lax.fori_loop(0, iters, _relax, dist)
