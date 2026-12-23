"""OpenXcom 4-part edge walls for the single-floor (2D) JaxCom game (flag ``enable_edge_walls``).

OpenXcom tiles hold 4 parts (Savegame/Tile.h): O_FLOOR, O_WESTWALL, O_NORTHWALL, O_OBJECT. The 2D game keeps
floors/objects in the legacy ``terrain`` grid (TILE_FULL_WALL = a BIGWALL BLOCK object, TILE_HALF_COVER = a low
object) and adds the two thin edge parts as part-id maps:

  ``edge_w[y, x]`` = O_WESTWALL of tile (y, x)  (the edge between (y, x-1) and (y, x))
  ``edge_n[y, x]`` = O_NORTHWALL of tile (y, x) (the edge between (y-1, x) and (y, x))

Part ids index a static MCD-like table (Mod/MapData.h) reused from the world3d branch (jaxcom/world3d/parts.py,
wall/door rows): armor (single-hit destruction threshold, Tile::damage ``power >= armor``), dieMCD, altMCD (door
open/closed), TU_Walk (255 = impassable), Stop_LOS, HE_Block, Block_Smoke, isDoor / isUFODoor and a LOFT-lite
12-layer mask (window / fence = partial LOFT = directional cover, see WORLD3D_PLAN.md section 4).

Ground truth (SupSuper_OpenXcom/src):
  * Pathfinding.cpp:635-713 isBlocked(tile, part), 747-817 isBlocked(start, end, dir) (diagonal corner rules),
    Pathfinding.cpp:405-470 getTUCost wall-crossing cost (cumulative wallTmp quirk, averaged by wallCounter).
  * TileEngine.cpp:1691-1858 horizontalBlockage (DT_NONE two-way diagonal rule; DT_HE averaged diagonals),
    TileEngine.cpp:1860-1990 blockage (open UFO doors never block), MapData.cpp:162-196 getBlock.
  * TileEngine.cpp:2003-2150 unitOpensDoor (check positions per direction), 2158-2182 checkAdjacentDoors,
    Tile.cpp:338-367 openDoor (hinged -> altMCD, walk on; UFO -> opening, the walk waits), Tile.cpp:253-265
    getTUCost (open UFO door costs 0), TileEngine.cpp:2188-2210 closeUfoDoors (end of turn, BattlescapeGame.cpp:367).
  * TileEngine.cpp:1211-1474 explode (power -= 2 * horizontalBlockage(DT_HE) per ray step), 1491-1610 detonate
    (own W/N walls + east tile's W + south tile's N; destroyed while 2*armor <= power, dieMCD chain),
    TileEngine.cpp:1106-1131 hit (bullet on a terrain part: RNG(power/4, 3*power/4) >= armor -> destroy).

Everything here is pure, fixed-shape and vmap-friendly; callers only use it when ``params.enable_edge_walls``.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED


def _layers(lo: int, hi: int) -> int:
    m = 0
    for i in range(lo, hi + 1):
        m |= 1 << i
    return m


FULL = 0xFFF

# name, armor, die, alt, tu_walk, stop_los, he_block, smoke_block, is_door, is_ufo_door, loft
# (rows = the wall/door rows of world3d/parts.py; values are typical XCOM1 MCD ranges, the MCD files are not shipped)
_ROWS = [
    ("NONE",            0, None,     None,            0, 0,  0, 0, 0, 0, 0),
    ("W_BRICK",        50, None,     None,          255, 1, 30, 1, 0, 0, FULL),
    ("W_WOOD",         20, None,     None,          255, 1, 10, 1, 0, 0, FULL),
    ("W_WINDOW",       15, "W_SILL", None,          255, 0, 10, 0, 0, 0, _layers(0, 3) | _layers(10, 11)),
    ("W_SILL",         50, None,     None,          255, 0, 10, 0, 0, 0, _layers(0, 3) | _layers(10, 11)),
    ("W_FENCE",        10, None,     None,          255, 0,  0, 0, 0, 0, _layers(0, 4)),
    ("W_HEDGE",        10, None,     None,          255, 1,  5, 1, 0, 0, _layers(0, 8)),
    ("W_UFO",         110, None,     None,          255, 1, 60, 1, 0, 0, FULL),
    ("D_HINGED",       20, None,     "D_HINGED_OPEN", 4, 1, 10, 1, 1, 0, FULL),
    ("D_HINGED_OPEN",  20, None,     "D_HINGED",      0, 0,  0, 0, 1, 0, 0),
    ("D_UFO",         110, None,     "D_UFO_OPEN",    4, 1, 60, 1, 0, 1, FULL),
    ("D_UFO_OPEN",    110, None,     "D_UFO",         0, 0,  0, 0, 0, 1, 0),
]
PART_NAMES = [r[0] for r in _ROWS]
PID = {n: i for i, n in enumerate(PART_NAMES)}
N_PARTS = len(_ROWS)

P_NONE = PID["NONE"]
P_BRICK = PID["W_BRICK"]
P_WOOD = PID["W_WOOD"]
P_WINDOW = PID["W_WINDOW"]
P_SILL = PID["W_SILL"]
P_FENCE = PID["W_FENCE"]
P_HEDGE = PID["W_HEDGE"]
P_UFO_WALL = PID["W_UFO"]
P_HINGED = PID["D_HINGED"]
P_HINGED_OPEN = PID["D_HINGED_OPEN"]
P_UFO_DOOR = PID["D_UFO"]
P_UFO_DOOR_OPEN = PID["D_UFO_OPEN"]


def _col(i):
    return np.array([r[i] for r in _ROWS], dtype=np.int32)


ARMOR_NP = _col(1)
DIE_NP = np.array([PID[r[2]] if r[2] else 0 for r in _ROWS], dtype=np.int32)
ALT_NP = np.array([PID[r[3]] if r[3] else 0 for r in _ROWS], dtype=np.int32)
TU_WALK_NP = _col(4)
STOP_LOS_NP = _col(5).astype(bool)
HE_BLOCK_NP = _col(6)
SMOKE_BLOCK_NP = _col(7).astype(bool)
IS_DOOR_NP = _col(8).astype(bool)
IS_UFO_NP = _col(9).astype(bool)
LOFT_NP = _col(10)
# partial LOFT (window / sill / fence): does not stop LOS, gives directional cover to the tile behind it
COVER_NP = (~STOP_LOS_NP) & (LOFT_NP != 0) & (LOFT_NP != FULL)
CLOSED_DOOR_NP = (IS_DOOR_NP | IS_UFO_NP) & STOP_LOS_NP

ARMOR = jnp.asarray(ARMOR_NP)
DIE = jnp.asarray(DIE_NP, dtype=jnp.uint8)
ALT = jnp.asarray(ALT_NP, dtype=jnp.uint8)
TU_WALK = jnp.asarray(TU_WALK_NP)
STOP_LOS = jnp.asarray(STOP_LOS_NP)
HE_BLOCK = jnp.asarray(HE_BLOCK_NP)
SMOKE_BLOCK = jnp.asarray(SMOKE_BLOCK_NP)
IS_DOOR = jnp.asarray(IS_DOOR_NP)
IS_UFO = jnp.asarray(IS_UFO_NP)
IS_ANY_DOOR = jnp.asarray(IS_DOOR_NP | IS_UFO_NP)
COVER = jnp.asarray(COVER_NP)
CLOSED_DOOR = jnp.asarray(CLOSED_DOOR_NP)
CLOSED_HINGED = jnp.asarray(IS_DOOR_NP & STOP_LOS_NP)
CLOSED_UFO = jnp.asarray(IS_UFO_NP & STOP_LOS_NP)
OPEN_UFO = jnp.asarray(IS_UFO_NP & (~STOP_LOS_NP))
# Packed uint8 per part_id for single-gather observation channels:
# bit0: wall stops LOS (not closed door), bit1: partial cover / impassable non-LOS-blocking, bit2: closed door, bit3: priv blocks move or LOS
OBS_BITS_NP = (
    ((STOP_LOS_NP & (~CLOSED_DOOR_NP)).astype(np.uint8) << 0)
    | ((COVER_NP | ((TU_WALK_NP >= 255) & (~STOP_LOS_NP))).astype(np.uint8) << 1)
    | (CLOSED_DOOR_NP.astype(np.uint8) << 2)
    | (((np.arange(len(_ROWS)) > 0) & (STOP_LOS_NP | (TU_WALK_NP >= 255))).astype(np.uint8) << 3)
)
OBS_BITS = jnp.asarray(OBS_BITS_NP, dtype=jnp.uint8)

DIR_DY_NP = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)
DIR_DX_NP = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32)
DIR_DY = jnp.asarray(DIR_DY_NP)
DIR_DX = jnp.asarray(DIR_DX_NP)

# ---------------------------------------------------------------------------------------------------------------
# Per-tile packed codes. Side index: 0 = N, 1 = E, 2 = S, 3 = W ("crossing from this tile to its N/E/S/W neighbour")
# ---------------------------------------------------------------------------------------------------------------
B_SELF = 0          # tile itself is a LOS-blocking full-tile object (TILE_FULL_WALL / TILE_DOOR_CLOSED)
B_LOS = 1           # bits 1..4: crossing side s stops LOS (Stop_LOS edge part)
B_NB = 5            # bits 5..8: neighbour on side s is a LOS-blocking full-tile object (diagonal corner rule)
B_COV = 9           # bits 9..12: crossing side s passes a partial-LOFT edge (window/sill/fence) = cover
B_MOVE = 13         # bits 13..16: crossing side s blocked for movement (TU_Walk 255)

# Combined per-part bit flags at side-0 positions (shifted left by side s in 0..3 -> 2 gathers instead of 12 in build_code)
_PART_FLAGS = jnp.asarray(
    (STOP_LOS_NP.astype(np.int32) << B_LOS)
    | (COVER_NP.astype(np.int32) << B_COV)
    | ((TU_WALK_NP >= 255).astype(np.int32) << B_MOVE),
    dtype=jnp.int32,
)


def _shift(a, dy, dx, fill):
    """a[y+dy, x+dx] with ``fill`` outside the map."""
    h, w = a.shape
    p = jnp.pad(a, ((1, 1), (1, 1)), constant_values=fill)
    return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]


def side_parts(edge_w, edge_n):
    """Part id met when crossing each side of each tile: (4, H, W) [N, E, S, W]."""
    n = edge_n
    e = _shift(edge_w, 0, 1, jnp.uint8(0))
    s = _shift(edge_n, 1, 0, jnp.uint8(0))
    w = edge_w
    return jnp.stack([n, e, s, w], axis=0)


def build_code(terrain, edge_w, edge_n):
    """(H, W) int32 packed edge code (see B_* bit layout). One gather per ray sample is then enough for the
    orthogonal and the two-way diagonal horizontalBlockage rules (TileEngine.cpp:1691-1858)."""
    from jaxcom.mechanics.pallas_edge import pallas_edge_enabled, build_code_pallas
    if pallas_edge_enabled():
        return build_code_pallas(terrain, edge_w, edge_n)
    solid = (terrain == TILE_FULL_WALL) | (terrain == TILE_DOOR_CLOSED)
    pf_n = _PART_FLAGS[edge_n]
    pf_w = _PART_FLAGS[edge_w]
    return (
        (solid.astype(jnp.int32) << B_SELF)
        | pf_n
        | (_shift(pf_w, 0, 1, jnp.int32(0)) << 1)
        | (_shift(pf_n, 1, 0, jnp.int32(0)) << 2)
        | (pf_w << 3)
        | (_shift(solid, -1, 0, False).astype(jnp.int32) << (B_NB + 0))
        | (_shift(solid, 0, 1, False).astype(jnp.int32) << (B_NB + 1))
        | (_shift(solid, 1, 0, False).astype(jnp.int32) << (B_NB + 2))
        | (_shift(solid, 0, -1, False).astype(jnp.int32) << (B_NB + 3))
    )


def state_code(state):
    return build_code(state.terrain, state.edge_w, state.edge_n)


def _bit(c, b):
    return (c >> b) & 1


def transition_block(cp, cq, dy, dx, base=B_LOS, use_nb=True):
    """Blockage of one tile step p -> q = p + (dy, dx) (dy, dx in {-1, 0, 1}), from the packed codes of p and q.

    Orthogonal: the edge on that side of p. Diagonal (DT_NONE two-way rule, TileEngine.cpp:1713-1726): blocked iff
    BOTH L-paths are blocked; vertical-first path = p's V edge + q's back-H edge + the V corner tile object,
    horizontal-first path = p's H edge + q's back-V edge + the H corner tile object."""
    vd = jnp.where(dy < 0, 0, 2)
    hd = jnp.where(dx > 0, 1, 3)
    pv = _bit(cp, base + vd)
    ph = _bit(cp, base + hd)
    qhb = _bit(cq, base + (4 - hd))     # E(1) <-> W(3)
    qvb = _bit(cq, base + (2 - vd))     # N(0) <-> S(2)
    if use_nb:
        nv = _bit(cp, B_NB + vd)
        nh = _bit(cp, B_NB + hd)
    else:
        nv = nh = 0
    path_v = pv | qhb | nv
    path_h = ph | qvb | nh
    orth_v = (dx == 0) & (dy != 0)
    orth_h = (dy == 0) & (dx != 0)
    diag = (dx != 0) & (dy != 0)
    return (orth_v & (pv > 0)) | (orth_h & (ph > 0)) | (diag & ((path_v & path_h) > 0))


def chain_block(codes, ys, xs, base=B_LOS, use_nb=True):
    """Any blocked transition along a tile sequence (..., K): codes/ys/xs of consecutive samples."""
    dy = jnp.clip(ys[..., 1:] - ys[..., :-1], -1, 1)
    dx = jnp.clip(xs[..., 1:] - xs[..., :-1], -1, 1)
    blk = transition_block(codes[..., :-1], codes[..., 1:], dy, dx, base=base, use_nb=use_nb)
    return blk


# DDA sampling identical to mechanics/los.py (20 interior samples) plus both endpoints
_DDA_TS = jnp.linspace(0.0, 1.0, 22, dtype=jnp.float32)


def los_edge_blocked_samples(code_flat, width, sy, sx, dy=None, dx=None):
    """Edge blockage from pre-sampled 2D DDA coordinates `(sy, sx)` (shape `(22,)`, optional steps `(21,)`)."""
    c = code_flat[sy * width + sx]
    if dy is None or dx is None:
        return jnp.any(chain_block(c, sy, sx))
    return jnp.any(transition_block(c[:-1], c[1:], dy, dx))


def los_edge_blocked(code_flat, width, height, a_flat, b_flat):
    """Edge blockage of the 2D DDA LoS ray a -> b (flat tile indices). Scalar a/b."""
    from jaxcom.mechanics import ray_tables1d as _RT
    ay = a_flat // width
    ax = a_flat % width
    by = b_flat // width
    bx = b_flat % width
    if _RT.ray_tables_enabled():
        sy, dy = _RT.los22_samples_and_steps(height, ay, by)
        sx, dx = _RT.los22_samples_and_steps(width, ax, bx)
        return los_edge_blocked_samples(code_flat, width, sy, sx, dy, dx)
    sy = jnp.clip(jnp.floor(ay.astype(jnp.float32) + 0.5 + _DDA_TS * (by - ay).astype(jnp.float32)).astype(jnp.int32), 0, height - 1)
    sx = jnp.clip(jnp.floor(ax.astype(jnp.float32) + 0.5 + _DDA_TS * (bx - ax).astype(jnp.float32)).astype(jnp.int32), 0, width - 1)
    c = code_flat[sy * width + sx]
    return jnp.any(chain_block(c, sy, sx))


def _fov_transition_u8(cp, cq, dy_nz, dx_nz, vd, hd):
    """uint8 bit-exact transition_block for base=B_LOS, use_nb=True using packed low-8-bit code (B_LOS..B_LOS+3, B_NB..B_NB+3)."""
    pv = (cp >> vd) & jnp.uint8(1)
    ph = (cp >> hd) & jnp.uint8(1)
    qhb = (cq >> (jnp.uint8(4) - hd)) & jnp.uint8(1)
    qvb = (cq >> (jnp.uint8(2) - vd)) & jnp.uint8(1)
    nv = (cp >> (jnp.uint8(4) + vd)) & jnp.uint8(1)
    nh = (cp >> (jnp.uint8(4) + hd)) & jnp.uint8(1)
    path_v = pv | qhb | nv
    path_h = ph | qvb | nh
    orth_v = (~dx_nz) & dy_nz
    orth_h = (~dy_nz) & dx_nz
    diag = dx_nz & dy_nz
    return (orth_v & (pv > 0)) | (orth_h & (ph > 0)) | (diag & ((path_v & path_h) > 0))


def fov_edge_blocked_samples(code_flat, width, sy22, sx22, dy21=None, dx21=None):
    """(H, W) edge blockage from separable 1D DDA tables `sy22: (H, 22)`, `sx22: (W, 22)` (R3.5 + R2.8 uint8 code8)."""
    code8 = (((code_flat >> B_LOS) & jnp.int32(0xF)) | (((code_flat >> B_NB) & jnp.int32(0xF)) << 4)).astype(jnp.uint8)
    c = code8[sy22[:, None, :] * width + sx22[None, :, :]]
    dy = (jnp.clip(sy22[:, 1:] - sy22[:, :-1], -1, 1) if dy21 is None else dy21)[:, None, :]
    dx = (jnp.clip(sx22[:, 1:] - sx22[:, :-1], -1, 1) if dx21 is None else dx21)[None, :, :]
    vd = jnp.where(dy < 0, jnp.uint8(0), jnp.uint8(2))
    hd = jnp.where(dx > 0, jnp.uint8(1), jnp.uint8(3))
    return jnp.any(_fov_transition_u8(c[..., :-1], c[..., 1:], dy != 0, dx != 0, vd, hd), axis=-1)
def fov_edge_blocked(code_flat, height, width, uy, ux):
    """(H, W) edge blockage of the DDA rays from (uy, ux) to every tile."""
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy22, dy21 = _RT.los22_row_and_steps(height, uy)
        sx22, dx21 = _RT.los22_row_and_steps(width, ux)
        return fov_edge_blocked_samples(code_flat, width, sy22, sx22, dy21, dx21)
    ys = jnp.arange(height, dtype=jnp.int32)[:, None]
    xs = jnp.arange(width, dtype=jnp.int32)[None, :]
    dy = (ys - uy).astype(jnp.float32)
    dx = (xs - ux).astype(jnp.float32)
    sy = jnp.clip(jnp.floor(uy.astype(jnp.float32) + 0.5 + dy[:, :, None] * _DDA_TS).astype(jnp.int32), 0, height - 1)
    sx = jnp.clip(jnp.floor(ux.astype(jnp.float32) + 0.5 + dx[:, :, None] * _DDA_TS).astype(jnp.int32), 0, width - 1)
    code8 = (((code_flat >> B_LOS) & jnp.int32(0xF)) | (((code_flat >> B_NB) & jnp.int32(0xF)) << 4)).astype(jnp.uint8)
    c = code8[sy * width + sx]
    dy_s = sy[..., 1:] - sy[..., :-1]
    dx_s = sx[..., 1:] - sx[..., :-1]
    vd = jnp.where(dy_s < 0, jnp.uint8(0), jnp.uint8(2))
    hd = jnp.where(dx_s > 0, jnp.uint8(1), jnp.uint8(3))
    return jnp.any(_fov_transition_u8(c[..., :-1], c[..., 1:], dy_s != 0, dx_s != 0, vd, hd), axis=-1)


def fov_edge_blocked_points(code_flat, height, width, uy, ux, tys, txs):
    """(K,) edge blockage of the DDA rays from (uy, ux) to K specific tiles (tys, txs).
    Matches fov_edge_blocked(code_flat, height, width, uy, ux)[tys, txs] bit-for-bit."""
    dy_f = (tys - uy).astype(jnp.float32)
    dx_f = (txs - ux).astype(jnp.float32)
    sy = jnp.clip(jnp.floor(uy.astype(jnp.float32) + 0.5 + dy_f[:, None] * _DDA_TS[None, :]).astype(jnp.int32), 0, height - 1)
    sx = jnp.clip(jnp.floor(ux.astype(jnp.float32) + 0.5 + dx_f[:, None] * _DDA_TS[None, :]).astype(jnp.int32), 0, width - 1)
    code8 = (((code_flat >> B_LOS) & jnp.int32(0xF)) | (((code_flat >> B_NB) & jnp.int32(0xF)) << 4)).astype(jnp.uint8)
    c = code8[sy * width + sx]
    dy_s = sy[:, 1:] - sy[:, :-1]
    dx_s = sx[:, 1:] - sx[:, :-1]
    vd = jnp.where(dy_s < 0, jnp.uint8(0), jnp.uint8(2))
    hd = jnp.where(dx_s > 0, jnp.uint8(1), jnp.uint8(3))
    return jnp.any(_fov_transition_u8(c[:, :-1], c[:, 1:], dy_s != 0, dx_s != 0, vd, hd), axis=-1)


def _pre_target_tile(h, w, shooter_pos, target_pos):
    """Last DDA sample (same sampling as los_edge_blocked) that is not the target tile = the tile the line of fire
    comes from when it enters the target tile (the shooter's own tile for adjacent shots)."""
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy = _RT.los22_samples(h, shooter_pos[0], target_pos[0])
        sx = _RT.los22_samples(w, shooter_pos[1], target_pos[1])
    else:
        dy = (target_pos[0] - shooter_pos[0]).astype(jnp.float32)
        dx = (target_pos[1] - shooter_pos[1]).astype(jnp.float32)
        sy = jnp.clip(jnp.floor(shooter_pos[0].astype(jnp.float32) + 0.5 + _DDA_TS * dy).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.floor(shooter_pos[1].astype(jnp.float32) + 0.5 + _DDA_TS * dx).astype(jnp.int32), 0, w - 1)
    other = (sy != target_pos[0]) | (sx != target_pos[1])
    k = jnp.max(jnp.where(other, jnp.arange(sy.shape[0], dtype=jnp.int32), jnp.int32(0)))
    return sy[k], sx[k]


def edge_cover(code, shooter_pos, target_pos):
    """Directional cover from edge parts: the DDA line of fire enters the target tile across a partial-LOFT edge
    (window / sill / fence). OpenXcom cover is voxel-emergent (LOFT of the crossed wall part vs the target's body
    voxels); with LOFT-lite partial edges this is the 2D equivalent of has_cover_between's HALF_COVER rule."""
    h, w = code.shape
    py, px = _pre_target_tile(h, w, shooter_pos, target_pos)
    ty, tx = target_pos[0], target_pos[1]
    cp = code[py, px]
    cq = code[ty, tx]
    sdy = jnp.clip(ty - py, -1, 1)
    sdx = jnp.clip(tx - px, -1, 1)
    # (adjacent shooters shoot across the edge between the two tiles: a fence there still covers the target)
    return transition_block(cp, cq, sdy, sdx, base=B_COV, use_nb=False) & ((py != ty) | (px != tx))


# ---------------------------------------------------------------------------------------------------------------
# Movement (Pathfinding.cpp)
# ---------------------------------------------------------------------------------------------------------------

def _get(a, y, x):
    h, w = a.shape
    inb = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    return jnp.where(inb, a[jnp.clip(y, 0, h - 1), jnp.clip(x, 0, w - 1)], jnp.zeros((), a.dtype))


def tile_side_parts(edge_w, edge_n, y, x):
    """(4,) uint8 [N, E, S, W] edge part ids for tile (y, x) without building a full (4, H, W) grid."""
    h, w = edge_w.shape
    inb = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    n = _get(edge_n, y, x)
    e = jnp.where(inb, _get(edge_w, y, x + 1), jnp.uint8(0))
    s = jnp.where(inb, _get(edge_n, y + 1, x), jnp.uint8(0))
    wv = _get(edge_w, y, x)
    return jnp.stack([n, e, s, wv], axis=0)


def move_blocked_direct(edge_w, edge_n, y, x, d):
    """Exact bit-identical equivalent of ``move_blocked(build_code(terrain, edge_w, edge_n), y, x, d)``
    using O(1) direct lookups on ``edge_w``/``edge_n`` instead of building the full (H, W) code grid."""
    h, w = edge_w.shape
    dy, dx = DIR_DY[d], DIR_DX[d]
    qy, qx = y + dy, x + dx
    inb_p = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    inb_q = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
    p_n = _get(edge_n, y, x)
    p_s = jnp.where(inb_p, _get(edge_n, y + 1, x), jnp.uint8(0))
    p_e = jnp.where(inb_p, _get(edge_w, y, x + 1), jnp.uint8(0))
    p_w = _get(edge_w, y, x)
    q_n = _get(edge_n, qy, qx)
    q_s = jnp.where(inb_q, _get(edge_n, qy + 1, qx), jnp.uint8(0))
    q_e = jnp.where(inb_q, _get(edge_w, qy, qx + 1), jnp.uint8(0))
    q_w = _get(edge_w, qy, qx)
    pv = TU_WALK[jnp.where(dy < 0, p_n, p_s)] >= 255
    ph = TU_WALK[jnp.where(dx > 0, p_e, p_w)] >= 255
    qhb = TU_WALK[jnp.where(dx > 0, q_w, q_e)] >= 255
    qvb = TU_WALK[jnp.where(dy < 0, q_s, q_n)] >= 255
    orth_v = (dx == 0)
    orth_h = (dy == 0)
    return jnp.where(orth_v, pv, jnp.where(orth_h, ph, pv | ph | qhb | qvb))


def move_blocked(code, y, x, d):
    """Pathfinding::isBlocked(start, end, dir) for the edge parts (Pathfinding.cpp:747-817): orthogonal = the wall
    on that side; diagonal = any of the 4 walls meeting at the crossed corner (e.g. NE: start N, NE-tile W,
    E-tile W, E-tile N). Bigwall corner objects stay with the existing enable_diag_clip rule."""
    dy, dx = DIR_DY[d], DIR_DX[d]
    cp = _get(code, y, x)
    cq = _get(code, y + dy, x + dx)
    vd = jnp.where(dy < 0, 0, 2)
    hd = jnp.where(dx > 0, 1, 3)
    pv = _bit(cp, B_MOVE + vd)
    ph = _bit(cp, B_MOVE + hd)
    qhb = _bit(cq, B_MOVE + (4 - hd))
    qvb = _bit(cq, B_MOVE + (2 - vd))
    orth_v = (dx == 0)
    orth_h = (dy == 0)
    return jnp.where(orth_v, pv > 0, jnp.where(orth_h, ph > 0, (pv | ph | qhb | qvb) > 0))


def move_block_masks(code, large_2x2=False):
    """(8, H, W) bool: move_blocked for every tile and direction at once (BFS / AI pathing). With large_2x2 a move
    is blocked if any of the 4 footprint parts is (Pathfinding.cpp:747-817 is checked per part for size-2 units)."""
    out = []
    for d in range(8):
        dy, dx = int(DIR_DY_NP[d]), int(DIR_DX_NP[d])
        cq = _shift(code, dy, dx, 0)
        vd = 0 if dy < 0 else 2
        hd = 1 if dx > 0 else 3
        pv = _bit(code, B_MOVE + vd)
        ph = _bit(code, B_MOVE + hd)
        qhb = _bit(cq, B_MOVE + (4 - hd))
        qvb = _bit(cq, B_MOVE + (2 - vd))
        if dx == 0:
            b = pv > 0
        elif dy == 0:
            b = ph > 0
        else:
            b = (pv | ph | qhb | qvb) > 0
        if large_2x2:
            b = b | _shift(b, 0, 1, False) | _shift(b, 1, 0, False) | _shift(b, 1, 1, False)
        out.append(b)
    return jnp.stack(out, axis=0)


def wall_tu_cost(edge_w, edge_n, y, x, d):
    """getTUCost wall-crossing cost (Pathfinding.cpp:405-435) incl. the cumulative wallTmp quirk and the
    wallCounter average (https://openxcom.org/forum/index.php?topic=12589.0)."""
    ny, nx = y + DIR_DY[d], x + DIR_DX[d]
    sn = TU_WALK[_get(edge_n, y, x)]
    sw = TU_WALK[_get(edge_w, y, x)]
    dw = TU_WALK[_get(edge_w, ny, nx)]
    dn = TU_WALK[_get(edge_n, ny, nx)]
    c_n = (d == 0) | (d == 7) | (d == 1)
    c_dw = (d == 2) | (d == 1) | (d == 3)
    c_dn = (d == 4) | (d == 3) | (d == 5)
    c_sw = (d == 6) | (d == 5) | (d == 7)
    tmp = jnp.int32(0)
    cost = jnp.int32(0)
    cnt = jnp.int32(0)
    for cond, v in ((c_n, sn), (c_dw, dw), (c_dn, dn), (c_sw, sw)):
        tmp = tmp + jnp.where(cond, v, 0)
        inc = cond & (tmp > 0)
        cost = cost + jnp.where(inc, tmp, 0)
        cnt = cnt + inc.astype(jnp.int32)
    return jnp.where(cnt > 0, cost // jnp.maximum(cnt, 1), 0)


# unitOpensDoor check positions for a 1x1 unit, non-rClick (TileEngine.cpp:2022-2092): [dy, dx, slot] slot 0=W 1=N
_DOOR_CHECK = jnp.array([
    [[0, 0, 1], [0, 0, -1]],      # N: origin north wall
    [[0, 0, 1], [-1, 1, 0]],      # NE: origin north, NE tile west
    [[0, 1, 0], [0, 0, -1]],      # E: east tile west
    [[1, 1, 0], [1, 1, 1]],       # SE: SE tile west & north
    [[1, 0, 1], [0, 0, -1]],      # S: south tile north
    [[0, 0, 0], [1, -1, 1]],      # SW: origin west, SW tile north
    [[0, 0, 0], [0, 0, -1]],      # W: origin west
    [[0, 0, 0], [0, 0, 1]],       # NW: origin west & north
], dtype=jnp.int32)


def find_closed_door(edge_w, edge_n, y, x, d):
    """First closed door met by unitOpensDoor for a move in direction d.
    Returns (found, is_ufo, slot (0=W, 1=N), dy_y, dx_x, part_id)."""
    cps = _DOOR_CHECK[d]
    cy = y + cps[:, 0]
    cx = x + cps[:, 1]
    cs = cps[:, 2]
    pid = jnp.where(cs == 0, _get(edge_w, cy, cx), _get(edge_n, cy, cx))
    is_cd = (cs >= 0) & CLOSED_DOOR[pid]
    found = is_cd[0] | is_cd[1]
    pick = jnp.where(is_cd[0], jnp.int32(0), jnp.int32(1))
    slot = jnp.where(found, cs[pick], jnp.int32(-1))
    fy = jnp.where(found, cy[pick], y)
    fx = jnp.where(found, cx[pick], x)
    pid_f = jnp.where(found, pid[pick], jnp.uint8(0))
    ufo = jnp.where(found, IS_UFO[pid_f], jnp.bool_(False))
    return found, ufo, slot, fy, fx, pid_f


def open_door_at(edge_w, edge_n, found, is_ufo, slot, fy, fx):
    """Tile::openDoor (Tile.cpp:338-367): the door part becomes its altMCD (open variant); a UFO door also opens the
    connected UFO door parts along the wall line (TileEngine::checkAdjacentDoors, TileEngine.cpp:2158-2182:
    west walls continue along y, north walls along x, until a non-UFO-door part)."""
    h, w = edge_w.shape
    ys = jax.lax.broadcasted_iota(jnp.int32, (h, w), 0)
    xs = jax.lax.broadcasted_iota(jnp.int32, (h, w), 1)
    is_w = slot == 0
    arr = jnp.where(is_w, edge_w, edge_n)
    here = (ys == fy) & (xs == fx)
    # connected run of closed UFO door parts through (fy, fx) along the wall line
    line = jnp.where(is_w, xs == fx, ys == fy)
    pos_l = jnp.where(is_w, ys, xs)
    c0 = jnp.where(is_w, fy, fx)
    ufo_part = line & IS_UFO[arr]
    # contiguous: no non-UFO-door part between c0 and the tile along the line
    gap = line & (~ufo_part)
    # nearest gap below c0 and above c0 along the line
    lo_gap = jnp.max(jnp.where(gap & (pos_l < c0), pos_l, jnp.int32(-1)))
    hi_gap = jnp.min(jnp.where(gap & (pos_l > c0), pos_l, jnp.int32(10 ** 6)))
    run = ufo_part & CLOSED_UFO[arr] & (pos_l > lo_gap) & (pos_l < hi_gap)
    open_m = found & jnp.where(is_ufo, run, here)
    new_arr = jnp.where(open_m, ALT[arr], arr)
    new_w = jnp.where(is_w, new_arr, edge_w)
    new_n = jnp.where(is_w, edge_n, new_arr)
    return new_w, new_n


def close_ufo_doors(edge_w, edge_n):
    """TileEngine::closeUfoDoors (TileEngine.cpp:2188-2210), called at end of turn (BattlescapeGame.cpp:367)."""
    return (jnp.where(OPEN_UFO[edge_w], ALT[edge_w], edge_w),
            jnp.where(OPEN_UFO[edge_n], ALT[edge_n], edge_n))


# ---------------------------------------------------------------------------------------------------------------
# Explosions (TileEngine::explode / detonate) and bullet hits (TileEngine::hit)
# ---------------------------------------------------------------------------------------------------------------

def side_he(edge_w, edge_n):
    """(4, H, W) HE_Block met when crossing each side of each tile."""
    return HE_BLOCK[side_parts(edge_w, edge_n).astype(jnp.int32)]


_N_BLAST = 24


def blast_edge_penalty(edge_w, edge_n, center, max_r=None):
    """(H, W) float32: explosion power lost to edge walls on the ray center -> tile, sum over ray steps of
    2 * horizontalBlockage(DT_HE) (TileEngine.cpp:1430-1437). Orthogonal step: the side's HE_Block. Diagonal step
    (TileEngine.cpp:1727-1735): (startV + endBackH)/2 + (startH + endBackV)/2 (corner objects stay with the
    existing full-tile attenuation)."""
    h, w = edge_w.shape
    from jaxcom.mechanics import pallas_kernels as _PK
    if _PK.pallas_enabled():
        # Same samples / integer sums in one fused Triton kernel (bit-exact, ptools/t_blast2.py)
        return _PK.blast_edge_penalty_pallas(side_he(edge_w, edge_n), center)
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        return _edge_pen_grid(side_he(edge_w, edge_n), center, jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32))
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    return _edge_pen_at(side_he(edge_w, edge_n), center, ys + 0 * xs, xs + 0 * ys)


def _edge_pen_grid(he, center, wy1, wx1):
    """blast_edge_penalty on the Cartesian product `(wy1, wx1)` using separable 1D shared DDA ray tables."""
    from jaxcom.mechanics import ray_tables1d as _RT
    h, w = he.shape[1:]
    cy = center[0].astype(jnp.int32)
    cx = center[1].astype(jnp.int32)
    sy, dy1 = _RT.eblast26_samples_and_steps(h, cy, wy1)   # (Hy, 26), (Hy, 25)
    sx, dx1 = _RT.eblast26_samples_and_steps(w, cx, wx1)   # (Wx, 26), (Wx, 25)
    dy = dy1[:, None, :]
    dx = dx1[None, :, :]
    vd = jnp.where(dy < 0, 0, 2)
    hd = jnp.where(dx > 0, 1, 3)
    he_pk = he[0] | (he[1] << 8) | (he[2] << 16) | (he[3] << 24)
    g = he_pk[sy[:, None, :], sx[None, :, :]]
    gp, gq = g[..., :-1], g[..., 1:]
    pv = (gp >> (8 * vd)) & 255
    ph = (gp >> (8 * hd)) & 255
    qhb = (gq >> (8 * (4 - hd))) & 255
    qvb = (gq >> (8 * (2 - vd))) & 255
    orth_v = (dx == 0) & (dy != 0)
    orth_h = (dy == 0) & (dx != 0)
    diag = (dx != 0) & (dy != 0)
    blk = jnp.where(orth_v, pv, jnp.where(orth_h, ph, jnp.where(diag, (pv + qhb) // 2 + (ph + qvb) // 2, 0)))
    return 2.0 * jnp.sum(blk, axis=-1).astype(jnp.float32)


def _edge_pen_at(he, center, ys, xs):
    """blast_edge_penalty evaluated only at tiles (ys, xs) (same shape arrays, in-map coordinates)."""
    from jaxcom.mechanics import ray_tables1d as _RT
    h, w = he.shape[1:]
    if _RT.ray_tables_enabled():
        sy, dy = _RT.eblast26_samples_and_steps(h, center[0].astype(jnp.int32), ys)
        sx, dx = _RT.eblast26_samples_and_steps(w, center[1].astype(jnp.int32), xs)
        py, px, qy, qx = sy[..., :-1], sx[..., :-1], sy[..., 1:], sx[..., 1:]
    else:
        ts = jnp.linspace(0.0, 1.0, _N_BLAST + 2, dtype=jnp.float32)
        cy = center[0].astype(jnp.float32)
        cx = center[1].astype(jnp.float32)
        sy = jnp.clip(jnp.round(cy + ts * (ys[..., None].astype(jnp.float32) - cy)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.round(cx + ts * (xs[..., None].astype(jnp.float32) - cx)).astype(jnp.int32), 0, w - 1)
        py, px, qy, qx = sy[..., :-1], sx[..., :-1], sy[..., 1:], sx[..., 1:]
        dy = jnp.clip(qy - py, -1, 1)
        dx = jnp.clip(qx - px, -1, 1)
    vd = jnp.where(dy < 0, 0, 2)
    hd = jnp.where(dx > 0, 1, 3)
    pv = he[vd, py, px]
    ph = he[hd, py, px]
    qhb = he[4 - hd, qy, qx]
    qvb = he[2 - vd, qy, qx]
    orth_v = (dx == 0) & (dy != 0)
    orth_h = (dy == 0) & (dx != 0)
    diag = (dx != 0) & (dy != 0)
    blk = jnp.where(orth_v, pv, jnp.where(orth_h, ph, jnp.where(diag, (pv + qhb) // 2 + (ph + qvb) // 2, 0)))
    return 2.0 * jnp.sum(blk, axis=-1).astype(jnp.float32)


def blast_with_edges(edge_w, edge_n, center, terr_map, unit_map, in_blast):
    """Apply edge-wall HE blockage to a blast's terrain / unit power maps, then detonate the edge parts.
    Returns (terr_map, unit_map, new_edge_w, new_edge_n, n_destroyed)."""
    pen = _blast_edge_penalty_windowed(edge_w, edge_n, center, (terr_map > 0) | (unit_map > 0))
    t = jnp.maximum(jnp.float32(0.0), terr_map - pen)
    u = jnp.maximum(jnp.float32(0.0), unit_map - pen)
    nw, nn, nd = detonate_edges(edge_w, edge_n, jnp.where(in_blast, t, jnp.float32(0.0)))
    return t, u, nw, nn, nd


def detonate_edges(edge_w, edge_n, power_map):
    """TileEngine::detonate (TileEngine.cpp:1491-1610) on the edge parts: a wall is detonated by the tile that owns
    it and by its other neighbour (east tile's W wall / south tile's N wall); it is destroyed while
    2*armor <= power (armor 255 never), following the dieMCD chain (window -> sill). Returns (w, n, n_destroyed)."""
    from jaxcom.mechanics.pallas_edge import pallas_edge_enabled, detonate_edges_pallas
    if pallas_edge_enabled():
        return detonate_edges_pallas(edge_w, edge_n, power_map)
    p = jnp.maximum(power_map, 0.0)
    p_w = jnp.maximum(p, _shift(p, 0, -1, 0.0))   # W edge of (y,x): tiles (y,x) and (y,x-1)
    p_n = jnp.maximum(p, _shift(p, -1, 0, 0.0))   # N edge of (y,x): tiles (y,x) and (y-1,x)

    arr2 = jnp.stack([edge_w, edge_n], axis=0)
    pw2 = jnp.stack([p_w, p_n], axis=0)

    def _chain_step(_, carry):
        cur, rem, dest = carry
        a_i = ARMOR[cur]
        a2 = (a_i * 2).astype(jnp.float32)
        kill = (cur > 0) & (a_i != 255) & (a2 <= rem)
        return jnp.where(kill, DIE[cur], cur), jnp.where(kill, rem - a2, rem), dest | kill

    fin2, _, dest2 = jax.lax.fori_loop(
        0, 2, _chain_step, (arr2, pw2, jnp.zeros_like(arr2, dtype=jnp.bool_))
    )
    return fin2[0], fin2[1], jnp.sum(dest2[0]).astype(jnp.int32) + jnp.sum(dest2[1]).astype(jnp.int32)


def first_solid_crossing(code, ys, xs, valid, base=B_LOS):
    """First Stop_LOS (base=B_LOS) / partial-cover (base=B_COV) edge crossed by a sampled path (K,) (consecutive
    samples adjacent). Returns (hit, k, ey, ex, slot): transition k -> k+1, struck edge part (slot 0 = W, 1 = N)."""
    h, w = code.shape
    cys = jnp.clip(ys, 0, h - 1)
    cxs = jnp.clip(xs, 0, w - 1)
    c = code[cys, cxs]
    py, px, qy, qx = cys[:-1], cxs[:-1], cys[1:], cxs[1:]
    dy = jnp.clip(qy - py, -1, 1)
    dx = jnp.clip(qx - px, -1, 1)
    blk = transition_block(c[:-1], c[1:], dy, dx, base=base, use_nb=False) & valid[1:] & valid[:-1]
    k = jnp.argmax(blk)
    hit = jnp.any(blk)
    dyk, dxk = dy[k], dx[k]
    pyk, pxk, qyk, qxk = py[k], px[k], qy[k], qx[k]
    cp, cq = c[k], c[k + 1]
    vd = jnp.where(dyk < 0, 0, 2)
    hd = jnp.where(dxk > 0, 1, 3)
    pv = _bit(cp, base + vd) > 0
    ph = _bit(cp, base + hd) > 0
    qhb = _bit(cq, base + (4 - hd)) > 0
    # struck edge: p's vertical side, else (diagonal) q's back-horizontal side, else p's horizontal side
    use_pv = (dyk != 0) & pv
    use_qh = (~use_pv) & (dyk != 0) & (dxk != 0) & qhb
    # p vertical: N of p -> (py, px, N); S of p -> (py+1, px, N)
    ey = jnp.where(use_pv, jnp.where(dyk < 0, pyk, pyk + 1),
                   jnp.where(use_qh, qyk, pyk))
    ex = jnp.where(use_pv, pxk,
                   jnp.where(use_qh, jnp.where(dxk > 0, qxk, qxk + 1),
                             jnp.where(dxk > 0, pxk + 1, pxk)))
    slot = jnp.where(use_pv, jnp.int32(1), jnp.int32(0))
    del ph
    return hit, k, jnp.clip(ey, 0, h - 1), jnp.clip(ex, 0, w - 1), slot


def _ray_edge_pids(edge_w, edge_n, py, px, qy, qx, dy, dx):
    """Direct 1D lookup of the 4 edge part ids (pv, ph, qhb, qvb) for clipped step pairs (py,px)->(qy,qx)."""
    h, w = edge_w.shape
    py1 = jnp.minimum(py + 1, h - 1)
    px1 = jnp.minimum(px + 1, w - 1)
    qy1 = jnp.minimum(qy + 1, h - 1)
    qx1 = jnp.minimum(qx + 1, w - 1)
    pv_pid = jnp.where(dy < 0, edge_n[py, px], jnp.where(py + 1 < h, edge_n[py1, px], jnp.uint8(0)))
    ph_pid = jnp.where(dx > 0, jnp.where(px + 1 < w, edge_w[py, px1], jnp.uint8(0)), edge_w[py, px])
    qhb_pid = jnp.where(dx > 0, edge_w[qy, qx], jnp.where(qx + 1 < w, edge_w[qy, qx1], jnp.uint8(0)))
    qvb_pid = jnp.where(dy < 0, jnp.where(qy + 1 < h, edge_n[qy1, qx], jnp.uint8(0)), edge_n[qy, qx])
    return pv_pid, ph_pid, qhb_pid, qvb_pid


def first_solid_crossing_direct(edge_w, edge_n, ys, xs, valid, prop_lut=STOP_LOS):
    """Exact bit-identical equivalent of ``first_solid_crossing(build_code(...), ys, xs, valid, base=...)``
    without constructing the full (H, W) code grid (prop_lut=STOP_LOS for B_LOS, COVER for B_COV)."""
    h, w = edge_w.shape
    cys = jnp.clip(ys, 0, h - 1)
    cxs = jnp.clip(xs, 0, w - 1)
    py, px, qy, qx = cys[:-1], cxs[:-1], cys[1:], cxs[1:]
    dy = jnp.clip(qy - py, -1, 1)
    dx = jnp.clip(qx - px, -1, 1)
    pv_pid, ph_pid, qhb_pid, qvb_pid = _ray_edge_pids(edge_w, edge_n, py, px, qy, qx, dy, dx)
    pv = prop_lut[pv_pid]
    ph = prop_lut[ph_pid]
    qhb = prop_lut[qhb_pid]
    qvb = prop_lut[qvb_pid]
    orth_v = (dx == 0) & (dy != 0)
    orth_h = (dy == 0) & (dx != 0)
    diag = (dx != 0) & (dy != 0)
    blk = ((orth_v & pv) | (orth_h & ph) | (diag & (pv | qhb) & (ph | qvb))) & valid[1:] & valid[:-1]
    k = jnp.argmax(blk)
    hit = jnp.any(blk)
    dyk, dxk = dy[k], dx[k]
    pyk, pxk, qyk, qxk = py[k], px[k], qy[k], qx[k]
    use_pv = (dyk != 0) & pv[k]
    use_qh = (~use_pv) & (dyk != 0) & (dxk != 0) & qhb[k]
    ey = jnp.where(use_pv, jnp.where(dyk < 0, pyk, pyk + 1), jnp.where(use_qh, qyk, pyk))
    ex = jnp.where(use_pv, pxk, jnp.where(use_qh, jnp.where(dxk > 0, qxk, qxk + 1), jnp.where(dxk > 0, pxk + 1, pxk)))
    slot = jnp.where(use_pv, jnp.int32(1), jnp.int32(0))
    return hit, k, jnp.clip(ey, 0, h - 1), jnp.clip(ex, 0, w - 1), slot


def cover_edge_direct(edge_w, edge_n, shooter_pos, target_pos):
    """Exact bit-identical combined equivalent of ``edge_cover`` and ``last_cover_edge`` without ``build_code``.
    Returns (has_cover, ey, ex, slot)."""
    h, w = edge_w.shape
    py, px = _pre_target_tile(h, w, shooter_pos, target_pos)
    ys = jnp.stack([py, target_pos[0]])
    xs = jnp.stack([px, target_pos[1]])
    hit, _, ey, ex, slot = first_solid_crossing_direct(edge_w, edge_n, ys, xs, jnp.ones((2,), jnp.bool_), prop_lut=COVER)
    return hit & ((py != target_pos[0]) | (px != target_pos[1])), ey, ex, slot


def stray_edge_crossing_direct(edge_w, edge_n, oy, ox, dy_v, dx_v, t_max=1.6, n=48):
    """Exact bit-identical equivalent of ``stray_edge_crossing(build_code(...), ...)`` without ``build_code``."""
    h, w = edge_w.shape
    ts = jnp.linspace(0.0, t_max, n + 1, dtype=jnp.float32)
    vy = oy + ts * dy_v
    vx = ox + ts * dx_v
    sy = jnp.floor(vy / 16.0).astype(jnp.int32)
    sx = jnp.floor(vx / 16.0).astype(jnp.int32)
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    hit, k, ey, ex, slot = first_solid_crossing_direct(edge_w, edge_n, sy, sx, valid, prop_lut=STOP_LOS)
    return hit, ts[k + 1], ey, ex, slot


def stray_edge_crossing(code, oy, ox, dy_v, dx_v, t_max=1.6, n=48):
    """First Stop_LOS edge on the voxel line (oy, ox) + t * (dy_v, dx_v), t in [0, t_max] (16 voxels per tile),
    sampled densely enough that consecutive samples are adjacent tiles. Returns (hit, t_hit, ey, ex, slot)."""
    h, w = code.shape
    ts = jnp.linspace(0.0, t_max, n + 1, dtype=jnp.float32)
    vy = oy + ts * dy_v
    vx = ox + ts * dx_v
    sy = jnp.floor(vy / 16.0).astype(jnp.int32)
    sx = jnp.floor(vx / 16.0).astype(jnp.int32)
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    hit, k, ey, ex, slot = first_solid_crossing(code, sy, sx, valid)
    return hit, ts[k + 1], ey, ex, slot


def ballistic_edge_crossing(edge_w, edge_n, sy, sx, vz, valid):
    """Voxel-lite LOF through edge parts for a sampled 3D bullet path (K,) (tile ys/xs, voxel height vz above the
    floor): a step crossing an edge part is blocked when the part's LOFT layer at the bullet height is solid
    (LOFT-lite: layer = vz // 2, 12 layers of 2 voxels; TileEngine::voxelCheck on O_WESTWALL/O_NORTHWALL).
    Diagonal steps are blocked only if both L-paths are. Returns (hit, k, ey, ex, slot)."""
    h, w = edge_w.shape
    cy = jnp.clip(sy, 0, h - 1)
    cx = jnp.clip(sx, 0, w - 1)
    py, px, qy, qx = cy[:-1], cx[:-1], cy[1:], cx[1:]
    dy = jnp.clip(qy - py, -1, 1)
    dx = jnp.clip(qx - px, -1, 1)
    layer = jnp.clip(jnp.floor(vz[1:] / 2.0).astype(jnp.int32), 0, 11)
    pv_pid, ph_pid, qhb_pid, qvb_pid = _ray_edge_pids(edge_w, edge_n, py, px, qy, qx, dy, dx)

    def solid(pid):
        return ((LOFT[pid] >> layer) & 1) > 0

    pv = solid(pv_pid)
    ph = solid(ph_pid)
    qhb = solid(qhb_pid)
    qvb = solid(qvb_pid)
    orth_v = (dx == 0) & (dy != 0)
    orth_h = (dy == 0) & (dx != 0)
    diag = (dx != 0) & (dy != 0)
    blk = (orth_v & pv) | (orth_h & ph) | (diag & (pv | qhb) & (ph | qvb))
    blk = blk & valid[1:] & valid[:-1] & (vz[1:] >= 0.0)
    k = jnp.argmax(blk)
    hit = jnp.any(blk)
    dyk, dxk = dy[k], dx[k]
    use_pv = (dyk != 0) & pv[k]
    use_qh = (~use_pv) & (dyk != 0) & (dxk != 0) & qhb[k]
    ey = jnp.where(use_pv, jnp.where(dyk < 0, py[k], py[k] + 1), jnp.where(use_qh, qy[k], py[k]))
    ex = jnp.where(use_pv, px[k], jnp.where(use_qh, jnp.where(dxk > 0, qx[k], qx[k] + 1),
                                            jnp.where(dxk > 0, px[k] + 1, px[k])))
    slot = jnp.where(use_pv, jnp.int32(1), jnp.int32(0))
    return hit, k, jnp.clip(ey, 0, h - 1), jnp.clip(ex, 0, w - 1), slot


LOFT = jnp.asarray(LOFT_NP)


def last_cover_edge(code, shooter_pos, target_pos):
    """The partial-cover edge crossed by the last DDA step into the target tile (see edge_cover)."""
    h, w = code.shape
    py, px = _pre_target_tile(h, w, shooter_pos, target_pos)
    ys = jnp.stack([py, target_pos[0]])
    xs = jnp.stack([px, target_pos[1]])
    hit, _, ey, ex, slot = first_solid_crossing(code, ys, xs, jnp.ones((2,), jnp.bool_), base=B_COV)
    return hit & ((py != target_pos[0]) | (px != target_pos[1])), ey, ex, slot


def damage_edge(edge_w, edge_n, ey, ex, slot, power, do):
    """Tile::damage (Tile.cpp:503-509): destroy the part (-> dieMCD) if power >= armor."""
    is_w = slot == 0
    pid = jnp.where(is_w, edge_w[ey, ex], edge_n[ey, ex])
    a_i = ARMOR[pid]
    kill = do & (pid > 0) & (a_i != 255) & (power >= a_i)
    new_pid = DIE[pid]
    h, w = edge_w.shape
    m = (jax.lax.broadcasted_iota(jnp.int32, (h, w), 0) == ey) & (jax.lax.broadcasted_iota(jnp.int32, (h, w), 1) == ex) & kill
    return jnp.where(m & is_w, new_pid, edge_w), jnp.where(m & (~is_w), new_pid, edge_n), kill


# ---------------------------------------------------------------------------------------------------------------
# Map generation: thin-wall buildings / UFO hulls (MapScript blocks are made of W/N wall parts in OpenXcom)
# ---------------------------------------------------------------------------------------------------------------

N_FENCES = 6


def edgeify_terrain(key, terrain, chosen_mode, ufo_hull, enable_doors):
    """Convert the full-tile wall outlines of the generated map into OpenXcom-style edge walls.

    Every wall/door tile is read as a lattice corner (its top-left corner); a horizontal wall run (y,x)-(y,x+1)
    becomes the N wall of tile (y,x), a vertical run (y,x)-(y+1,x) the W wall of tile (y,x). A rectangle outline
    rows y0..y1 x cols x0..x1 thus becomes a room of tiles y0..y1-1 x x0..x1-1 enclosed by thin walls, like the
    MapScript blocks of OpenXcom maps. Door tiles become door edges (the edge starting at the door tile): UFO hull
    (ufo_hull on UFO maps) -> W_UFO walls with D_UFO sliding doors; other buildings -> W_BRICK (urban W_WINDOW
    with p=0.3) with D_HINGED doors; UFO-site barns -> W_WOOD. Isolated wall tiles stay full-tile objects.
    Plus N_FENCES short fence (W_FENCE) / hedge (W_HEDGE, UFO crash fields) lines on open ground."""
    k_win, k_fp, k_fo, k_fl = jax.random.split(key, 4)
    h, w = terrain.shape
    ys = jax.lax.broadcasted_iota(jnp.int32, (h, w), 0)
    xs = jax.lax.broadcasted_iota(jnp.int32, (h, w), 1)
    wallish = (terrain == TILE_FULL_WALL) | (terrain == TILE_DOOR_CLOSED)
    is_door = terrain == TILE_DOOR_CLOSED
    right = _shift(wallish, 0, 1, False)
    down = _shift(wallish, 1, 0, False)
    left = _shift(wallish, 0, -1, False)
    up = _shift(wallish, -1, 0, False)
    n_edge = wallish & right
    w_edge = wallish & down
    connected = wallish & (right | down | left | up)
    is_ufo = (chosen_mode == 1) & ufo_hull
    is_barn = (chosen_mode == 1) & (~ufo_hull)
    is_urban = chosen_mode == 2
    wall_pid = jnp.where(is_ufo, jnp.uint8(P_UFO_WALL), jnp.where(is_barn, jnp.uint8(P_WOOD), jnp.uint8(P_BRICK)))
    door_pid = jnp.where(is_ufo, jnp.uint8(P_UFO_DOOR), jnp.uint8(P_HINGED))
    win = is_urban & (jax.random.uniform(k_win, (2, h, w)) < 0.3)
    pid_n = jnp.where(is_door, door_pid, jnp.where(win[0], jnp.uint8(P_WINDOW), wall_pid))
    pid_w = jnp.where(is_door, door_pid, jnp.where(win[1], jnp.uint8(P_WINDOW), wall_pid))
    edge_n = jnp.where(n_edge, pid_n, jnp.uint8(0))
    edge_w = jnp.where(w_edge, pid_w, jnp.uint8(0))
    new_terrain = jnp.where(connected, jnp.uint8(TILE_OPEN), terrain)

    # fences / hedges: horizontal (N walls) or vertical (W walls) lines of length 3..5 on open interior ground
    fy = jax.random.randint(k_fp, (N_FENCES,), 2, max(3, h - 3))
    fx = jax.random.randint(jax.random.fold_in(k_fp, 1), (N_FENCES,), 3, max(4, w - 4))
    fo = jax.random.bernoulli(k_fo, 0.5, (N_FENCES,))
    fl = jax.random.randint(k_fl, (N_FENCES,), 3, 6)
    horiz = jnp.any(fo[:, None, None] & (ys[None] == fy[:, None, None]) & (xs[None] >= fx[:, None, None])
                    & (xs[None] < (fx + fl)[:, None, None]), axis=0)
    vert = jnp.any((~fo)[:, None, None] & (xs[None] == fx[:, None, None]) & (ys[None] >= fy[:, None, None])
                   & (ys[None] < (fy + fl)[:, None, None]), axis=0)
    open_both_n = (new_terrain == TILE_OPEN) & _shift(new_terrain == TILE_OPEN, -1, 0, False)
    open_both_w = (new_terrain == TILE_OPEN) & _shift(new_terrain == TILE_OPEN, 0, -1, False)
    fence_pid = jnp.where(chosen_mode == 1, jnp.uint8(P_HEDGE), jnp.uint8(P_FENCE))
    edge_n = jnp.where(horiz & (edge_n == 0) & open_both_n, fence_pid, edge_n)
    edge_w = jnp.where(vert & (edge_w == 0) & open_both_w, fence_pid, edge_w)
    # no doors at all when doors are disabled (the generators then leave the doorway tiles open already)
    edge_n = jnp.where(jnp.asarray(enable_doors) | (~IS_ANY_DOOR[edge_n]), edge_n, jnp.uint8(0))
    edge_w = jnp.where(jnp.asarray(enable_doors) | (~IS_ANY_DOOR[edge_w]), edge_w, jnp.uint8(0))
    # map border: the west wall of x=0 and north wall of y=0 face outside the map (unused)
    edge_w = jnp.where(xs == 0, jnp.uint8(0), edge_w)
    edge_n = jnp.where(ys == 0, jnp.uint8(0), edge_n)
    return new_terrain, edge_w.astype(jnp.uint8), edge_n.astype(jnp.uint8)


# ---------------------------------------------------------------------------------------------------------------
# Observation channels
# ---------------------------------------------------------------------------------------------------------------

N_OBS_CHANNELS = 6


def obs_channels(edge_w, edge_n, explored):
    """(H, W, 6) float32: [W wall stops LOS, N wall stops LOS, W partial cover edge, N partial cover edge,
    W closed door, N closed door]; an edge is known once either tile next to it was explored."""
    ex_w = explored | _shift(explored, 0, -1, False)
    ex_n = explored | _shift(explored, -1, 0, False)
    f = jnp.float32
    return jnp.stack([
        (STOP_LOS[edge_w] & (~CLOSED_DOOR[edge_w]) & ex_w).astype(f),
        (STOP_LOS[edge_n] & (~CLOSED_DOOR[edge_n]) & ex_n).astype(f),
        ((COVER[edge_w] | ((TU_WALK[edge_w] >= 255) & ~STOP_LOS[edge_w])) & ex_w).astype(f),
        ((COVER[edge_n] | ((TU_WALK[edge_n] >= 255) & ~STOP_LOS[edge_n])) & ex_n).astype(f),
        (CLOSED_DOOR[edge_w] & ex_w).astype(f),
        (CLOSED_DOOR[edge_n] & ex_n).astype(f),
    ], axis=-1)


def priv_channels(edge_w, edge_n):
    """(H, W, 2) float32 critic channels: W / N edge blocks movement or sight."""
    f = jnp.float32
    return jnp.stack([
        ((edge_w > 0) & (STOP_LOS[edge_w] | (TU_WALK[edge_w] >= 255))).astype(f),
        ((edge_n > 0) & (STOP_LOS[edge_n] | (TU_WALK[edge_n] >= 255))).astype(f),
    ], axis=-1)

_PEN_WIN = 13


def _blast_edge_penalty_windowed(edge_w, edge_n, center, need):
    """Exact stand-in for blast_edge_penalty where only tiles with `need` matter (callers clamp
    max(0, map - pen), so pen is irrelevant where both power maps are <= 0). The rays are evaluated only on the
    (2*_PEN_WIN+1)^2 window around `center`; pen elsewhere is 0. If any game has a `need` tile outside its window,
    the whole batch falls back to the full map (batch-wide gcond)."""
    from jaxcom.mechanics.batching import gcond
    h, w = edge_w.shape
    r = _PEN_WIN
    if 2 * r + 1 >= min(h, w):
        return blast_edge_penalty(edge_w, edge_n, center)
    cy, cx = center[0].astype(jnp.int32), center[1].astype(jnp.int32)
    yy = jnp.arange(h, dtype=jnp.int32)[:, None]
    xx = jnp.arange(w, dtype=jnp.int32)[None, :]
    outside = (jnp.abs(yy - cy) > r) | (jnp.abs(xx - cx) > r)
    full = jnp.any(need & outside)
    he_s = side_he(edge_w, edge_n)
    from jaxcom.mechanics import pallas_kernels as _PK
    if _PK.pallas_enabled():
        # window / full-map choice per game inside one Triton kernel (no batch-wide gcond), same values
        return _PK.blast_edge_penalty_window_pallas(he_s, center, full, r)

    def _win(_):
        from jaxcom.mechanics import ray_tables1d as _RT
        off = jnp.arange(-r, r + 1, dtype=jnp.int32)
        wy1 = cy + off
        wx1 = cx + off
        wy = wy1[:, None] + 0 * off[None, :]
        wx = wx1[None, :] + 0 * off[:, None]
        ok = (wy >= 0) & (wy < h) & (wx >= 0) & (wx < w)
        if _RT.ray_tables_enabled():
            pw = _edge_pen_grid(he_s, center, jnp.clip(wy1, 0, h - 1), jnp.clip(wx1, 0, w - 1))
        else:
            pw = _edge_pen_at(he_s, center, jnp.clip(wy, 0, h - 1), jnp.clip(wx, 0, w - 1))
        from jaxcom.mechanics.batching import place_window_2d
        return place_window_2d(h, w, pw, cy, cx, r)

    def _full(_):
        from jaxcom.mechanics import ray_tables1d as _RT
        if _RT.ray_tables_enabled():
            return _edge_pen_grid(he_s, center, jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32))
        ys_f = jnp.arange(h, dtype=jnp.int32)[:, None]
        xs_f = jnp.arange(w, dtype=jnp.int32)[None, :]
        return _edge_pen_at(he_s, center, ys_f + 0 * xs_f, xs_f + 0 * ys_f)

    return gcond(full, _full, _win, None)
