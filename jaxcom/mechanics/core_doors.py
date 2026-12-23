"""Core v4 Working Doors (open/close) with precomputed 2-state LOS and exact shadow bitsets.

OpenXcom C++ references (~/autoresearch/jxaudit/SupSuper_OpenXcom):
  - Tile.cpp:338-367 (`Tile::openDoor`): opening a closed door checks TU cost
    (`getTUCost`, standard 4 TU in X-COM MCD tables) and transitions the door
    tile to open/passable.
  - Tile.cpp:369-383 (`Tile::closeUfoDoor`) & TileEngine.cpp:2188-2211
    (`TileEngine::closeUfoDoors`): closing an open door requires the tile to be
    unoccupied and restores its closed/blocking state.
  - TileEngine.cpp:2003-2150 (`TileEngine::unitOpensDoor`): walking into or
    right-clicking an adjacent closed door turns the unit to face it, spends
    the door TU cost (4 TU), opens the door in-place (unit stays on its tile so
    it can peek/shoot), recalculates FOV for the unit and newly visible units,
    and does NOT trigger reaction fire.
  - UnitWalkBState.cpp:353: walking into a closed door invokes `unitOpensDoor`
    in-place instead of stepping onto the tile.
  - UnitTurnBState.cpp:77: right-click door interaction targets the tile in the
    unit's facing direction.
  - Pathfinding.cpp:747-817 (`Pathfinding::isBlocked`): closed doors block
    movement and diagonal corner-clipping just like full walls; open doors are
    freely passable.

LOS Architecture (zero per-step full-LOS recomputation):
  1. At `reset()`, we precompute BOTH full-map LOS tables ONCE:
       - `core_los_bits`        : all doors OPEN  (uint32 (H*W, W_words))
       - `core_los_bits_closed` : all doors CLOSED (uint32 (H*W, W_words))
  2. For mixed open/closed door states, we NEVER recompute the full LOS table.
     Instead, we exploit the exact translation invariance of the 20-sample DDA
     ray (`floor(a + 0.5 + t_k * (b - a)) == a + floor(0.5 + t_k * (b - a))`):
     a single 412 KB global NumPy constant `shadow_table[idx(door - obs)]`
     stores the exact `(41, 2)` uint32 shadow bitmask of a closed door at
     relative offset `(rdy, rdx)` within `R <= 20`.
  3. Point-to-point LOS (`has_los_core_doors`) uses `los_closed` (fast accept),
     `los_open` (fast reject), and a single vectorized gather into `shadow_table`
     over `CORE_MAX_DOORS = 40` slots.
  4. Unit FoW (`unit_fov_bits_core_doors`) takes the bitwise OR of
     `shadow_table[idx(door - unit)]` over all closed doors in the unit's 41x41
     local window (40 -> 1 reduction), maps it to `(W_words,)` uint32, and
     masks `los_open[u_flat]`.
  5. Because union-of-shadows is exact for any subset of closed doors, this has
     0.00% error even when 2+ doors lie on the same ray (whereas a naive
     2-table copy without per-door shadows would err on multi-door rays).
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.mechanics.batching import gwhen
from jaxcom.mechanics.core_tables import (
    _DIR_DX,
    _DIR_DY,
    _RAY_TS_NP,
    has_los_bitset,
    n_words,
    precompute_core_los_bits,
    unit_fov_bits,
    unpack_bits_hw,
)
from jaxcom.mechanics.los import MAX_VIEW_DISTANCE, MAX_VIEW_DISTANCE_SQR
from jaxcom.state import (
    TILE_DOOR_CLOSED,
    TILE_FULL_WALL,
    TILE_OPEN,
)

# Standard X-COM door open/close TU cost (Tile.cpp:346,357; TileEngine.cpp:4646-4681)
# Right-click/toggle open/close costs 4 TU; walking through a normal door costs 0 extra TU.
CORE_DOOR_OPEN_TU = 4
CORE_DOOR_CLOSE_TU = 4
CORE_DOOR_WALK_OPEN_TU = 0

# Fixed maximum tracked doors per episode (covers 100% of 40x40 block maps & dense OXC maps)
CORE_MAX_DOORS = 64

# Append-only action slot index inside Core's 6-slot tail `_dropped_6` (12+4N .. 17+4N).
# Slot 5 => local_a == 17 + 4 * n (zero collision with flare=0, melee=1, medikit=2, prox=3, psi=4).
CORE_DOOR_TOGGLE_SLOT = 5


def core_door_toggle_action_offset(units_per_team: int) -> int:
    """Return local action index for manual door toggle (open/close door in facing direction)."""
    return 12 + 4 * int(units_per_team) + CORE_DOOR_TOGGLE_SLOT


def register_core_doors_presets(
    core_presets: dict[str, dict[str, Any]],
    core_preset_aliases: dict[str, str],
    default_squad_by_size: dict[int, tuple[int, ...]],
) -> None:
    """Append-only registration of Core v4 doors preset."""
    core_presets["core_v4_doors"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "extra_flags": frozenset({"enable_doors", "enable_core_doors"}),
    }
    core_preset_aliases["v4_doors"] = "core_v4_doors"


@functools.lru_cache(maxsize=1)
def door_shadow_table_np() -> tuple[np.ndarray, np.ndarray]:
    """Build translation-invariant relative closed-door shadow lookup tables in NumPy.

    Returns:
      offset_to_idx : int32 (41, 41)
          Maps `(rdy + 20, rdx + 20)` to `1..N_OFFSETS` (0 if out of radius 20 or origin).
      shadow_table  : uint32 (N_OFFSETS + 1, 41, 2)
          Entry 0 is all zeros. Entry `idx` packs the `(41, 41)` bool mask of relative
          targets `(rby, rbx)` in `[-20, 20]^2` whose 20-sample DDA ray from `(0, 0)`
          strictly passes through `(rdy, rdx)` as an interior sample.
          Each row of 41 bits is stored in 2 uint32 words (word 0: bits 0..31, word 1: bits 32..40),
          so it works identically with `jax_enable_x64=False`.
    """
    r = int(MAX_VIEW_DISTANCE)
    side = 2 * r + 1  # 41
    r2_max = int(MAX_VIEW_DISTANCE_SQR)

    offset_to_idx = np.zeros((side, side), dtype=np.int32)
    idx_cur = 1
    for rdy in range(-r, r + 1):
        for rdx in range(-r, r + 1):
            if (rdy != 0 or rdx != 0) and (rdy * rdy + rdx * rdx <= r2_max):
                offset_to_idx[rdy + r, rdx + r] = idx_cur
                idx_cur += 1
    n_off = idx_cur  # 1257 (0 = dummy empty, 1..1256 = valid offsets)

    shadow_table = np.zeros((n_off, side, 2), dtype=np.uint32)

    # Enumerate all target offsets (rby, rbx) within R <= 20
    gy, gx = np.mgrid[-r : r + 1, -r : r + 1]
    valid_t = ((gy != 0) | (gx != 0)) & (gy * gy + gx * gx <= r2_max)
    t_rby = gy[valid_t].astype(np.int32)
    t_rbx = gx[valid_t].astype(np.int32)
    t_rby_f = t_rby.astype(np.float32)
    t_rbx_f = t_rbx.astype(np.float32)

    # Exact match to core_tables.py DDA: floor(0.5 + tk * db)
    for tk in _RAY_TS_NP:
        sy = np.floor(np.float32(0.5) + np.float32(tk) * t_rby_f).astype(np.int32)
        sx = np.floor(np.float32(0.5) + np.float32(tk) * t_rbx_f).astype(np.int32)
        is_ep = ((sy == 0) & (sx == 0)) | ((sy == t_rby) & (sx == t_rbx))
        ok = ~is_ep
        if not np.any(ok):
            continue
        d_idx = offset_to_idx[sy[ok] + r, sx[ok] + r]
        row = t_rby[ok] + r
        col = t_rbx[ok] + r
        word = col >> 5
        bit = (np.uint32(1) << (col & 31).astype(np.uint32))
        np.bitwise_or.at(shadow_table, (d_idx, row, word), bit)

    # Guarantee entry 0 is strictly zero
    shadow_table[0] = 0
    return offset_to_idx, shadow_table


def init_core_doors_state(
    terrain: jnp.ndarray,
    core_los_bits_default: jnp.ndarray,
    core_walk_adj: jnp.ndarray,
    cpp_los: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Initialize Core v4 door state at `reset()`.

    Precomputes BOTH LOS tables ONCE at reset:
      - `los_open`   : LOS with all doors OPEN  (stored in `state.core_los_bits`)
      - `los_closed` : LOS with all doors CLOSED (stored in `state.core_los_bits_closed`)

    Also extracts up to `CORE_MAX_DOORS` door coordinates and marks closed doors
    as blocking diagonal corner-clipping in `core_walk_adj` (Pathfinding.cpp:747-817).

    Returns:
      (door_orig_mask, los_open, los_closed, door_pos, door_closed, walk_adj_fixed)
    """
    h, w = terrain.shape
    n = h * w
    door_orig_mask = terrain == TILE_DOOR_CLOSED

    # Precompute both states ONCE at reset (never recomputed per step!)
    terrain_open = jnp.where(door_orig_mask, jnp.uint8(TILE_OPEN), terrain)
    terrain_closed_wall = jnp.where(door_orig_mask, jnp.uint8(TILE_FULL_WALL), terrain)
    los_open = precompute_core_los_bits(terrain_open, cpp_los=cpp_los)
    los_closed = precompute_core_los_bits(terrain_closed_wall, cpp_los=cpp_los)

    # Fixed-shape extraction of up to CORE_MAX_DOORS door coordinates
    flat_ids = jnp.where(door_orig_mask.reshape(-1), jnp.arange(n, dtype=jnp.int32), jnp.int32(n))
    top_ids = jnp.sort(flat_ids)[:CORE_MAX_DOORS]
    valid = top_ids < jnp.int32(n)
    dy = jnp.where(valid, top_ids // w, jnp.int32(-1)).astype(jnp.int16)
    dx = jnp.where(valid, top_ids % w, jnp.int32(-1)).astype(jnp.int16)
    door_pos = jnp.stack([dy, dx], axis=-1)
    door_closed = valid

    # Also enforce diagonal corner-clip against closed doors in initial core_walk_adj
    # (precompute_core_tile_tables already marks closed doors non-walkable, but only checks
    # TILE_FULL_WALL for diag_clip; closed doors block diagonal corners too).
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    walk_adj = core_walk_adj
    for d in (1, 3, 5, 7):
        sdy, sdx = _DIR_DY[d], _DIR_DX[d]
        ny_c = jnp.clip(ys + sdy, 0, h - 1)
        nx_c = jnp.clip(xs + sdx, 0, w - 1)
        c1_ok = terrain[ny_c, xs] != TILE_DOOR_CLOSED
        c2_ok = terrain[ys, nx_c] != TILE_DOOR_CLOSED
        keep_bit = ~(jnp.uint8(1) << jnp.uint8(d))
        walk_adj = jnp.where(c1_ok & c2_ok, walk_adj, walk_adj & keep_bit)

    return door_orig_mask, los_open, los_closed, door_pos, door_closed, walk_adj


def infer_door_edges_from_terrain(terrain: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Infer per-edge O_WESTWALL / O_NORTHWALL closed doors from TILE_DOOR_CLOSED tiles.

    Matches grules_oracle.cpp:379-381,406: west = wl(y-1, x) & wl(y+1, x), else north,
    where wl(y, x) is True for out-of-bounds, TILE_FULL_WALL, or TILE_DOOR_CLOSED.
    """
    is_door = terrain == jnp.uint8(TILE_DOOR_CLOSED)
    wall_or_door = (terrain == jnp.uint8(TILE_FULL_WALL)) | is_door
    padded = jnp.pad(wall_or_door, ((1, 1), (0, 0)), constant_values=True)
    wl_n = padded[:-2, :]
    wl_s = padded[2:, :]
    is_west = wl_n & wl_s
    return is_door & is_west, is_door & (~is_west)


def compute_edge_door_walk_adj(terrain: jnp.ndarray) -> jnp.ndarray:
    """Pathfinding.cpp:423,971-1042: with edge doors, TILE_DOOR_CLOSED has an open floor
    and closed hinged doors (TU_Walk=4 != 255, bigwall=0) never block movement or diagonal corners.
    """
    h, w = terrain.shape
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    walkable = (terrain == TILE_OPEN) | (terrain == TILE_DOOR_CLOSED)
    walk_adj = jnp.zeros((h, w), dtype=jnp.uint8)
    for d in range(8):
        sdy, sdx = _DIR_DY[d], _DIR_DX[d]
        ny = ys + jnp.int32(sdy)
        nx = xs + jnp.int32(sdx)
        in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        ny_c = jnp.clip(ny, 0, h - 1)
        nx_c = jnp.clip(nx, 0, w - 1)
        can_step = in_b & walkable[ny_c, nx_c]
        if sdy != 0 and sdx != 0:
            c1 = terrain[ny_c, xs] != TILE_FULL_WALL
            c2 = terrain[ys, nx_c] != TILE_FULL_WALL
            can_step = can_step & c1 & c2
        walk_adj = walk_adj | (can_step.astype(jnp.uint8) << jnp.uint8(d))
    return walk_adj


def edge_door_walk_cross_8(
    door_w: jnp.ndarray,
    door_n: jnp.ndarray,
    pos: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """bool (8,): True for dir d in 0..7 iff walking from pos in dir d crosses a closed edge door.

    Exact port of Pathfinding::getTUCost wall-crossing checks (Pathfinding.cpp:527-568):
      0 (N):  start O_NORTHWALL
      1 (NE): start O_NORTHWALL | dst O_WESTWALL
      2 (E):  dst O_WESTWALL
      3 (SE): dst O_WESTWALL | dst O_NORTHWALL
      4 (S):  dst O_NORTHWALL
      5 (SW): dst O_NORTHWALL | start O_WESTWALL
      6 (W):  start O_WESTWALL
      7 (NW): start O_NORTHWALL | start O_WESTWALL
    """
    uy, ux = pos[0], pos[1]
    dir_dy = jnp.asarray(_DIR_DY, dtype=jnp.int32)
    dir_dx = jnp.asarray(_DIR_DX, dtype=jnp.int32)
    ny = uy + dir_dy
    nx = ux + dir_dx
    in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    cy = jnp.clip(ny, 0, h - 1)
    cx = jnp.clip(nx, 0, w - 1)
    sw = door_w[uy, ux]
    sn = door_n[uy, ux]
    dw_dst = in_b & door_w[cy, cx]
    dn_dst = in_b & door_n[cy, cx]
    return jnp.stack([
        sn,
        sn | dw_dst[1],
        dw_dst[2],
        dw_dst[3] | dn_dst[3],
        dn_dst[4],
        dn_dst[5] | sw,
        sw,
        sn | sw,
    ])


# Exact TileEngine::unitOpensDoor checkPositions for 1x1 units (TileEngine.cpp:4546-4616).
# Each entry is (dy, dx, is_west, valid) for up to 4 checks per direction.
_OPEN_DOOR_WALK_DY = (
    (0, 0),    # 0 N:  (0,0) N
    (0, -1),   # 1 NE: (0,0) N, (-1,1) W
    (0, 0),    # 2 E:  (0,1) W
    (1, 1),    # 3 SE: (1,1) W, (1,1) N
    (1, 0),    # 4 S:  (1,0) N
    (0, 1),    # 5 SW: (0,0) W, (1,-1) N
    (0, 0),    # 6 W:  (0,0) W
    (0, 0),    # 7 NW: (0,0) W, (0,0) N
)
_OPEN_DOOR_WALK_DX = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
    (0, 0),
    (0, -1),
    (0, 0),
    (0, 0),
)
_OPEN_DOOR_WALK_W = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 0),
    (0, 0),
    (1, 0),
    (1, 0),
    (1, 0),
)
_OPEN_DOOR_WALK_V = (
    (1, 0),
    (1, 1),
    (1, 0),
    (1, 1),
    (1, 0),
    (1, 1),
    (1, 0),
    (1, 1),
)

_OPEN_DOOR_RCLICK_DY = (
    (0, 0, 0, 0),     # 0 N:  (0,0) N
    (0, -1, 0, 0),    # 1 NE: (0,0) N, (-1,1) W, (0,1) W, (0,1) N
    (0, 0, 0, 0),     # 2 E:  (0,1) W
    (1, 1, 0, 1),     # 3 SE: (1,1) W, (1,1) N, (0,1) W, (1,0) N
    (1, 0, 0, 0),     # 4 S:  (1,0) N
    (0, 1, 1, 1),     # 5 SW: (0,0) W, (1,-1) N, (1,0) W, (1,0) N
    (0, 0, 0, 0),     # 6 W:  (0,0) W
    (0, 0, -1, 0),    # 7 NW: (0,0) W, (0,0) N, (-1,0) W, (0,-1) N
)
_OPEN_DOOR_RCLICK_DX = (
    (0, 0, 0, 0),
    (0, 1, 1, 1),
    (1, 0, 0, 0),
    (1, 1, 1, 0),
    (0, 0, 0, 0),
    (0, -1, 0, 0),
    (0, 0, 0, 0),
    (0, 0, 0, -1),
)
_OPEN_DOOR_RCLICK_W = (
    (0, 0, 0, 0),
    (0, 1, 1, 0),
    (1, 0, 0, 0),
    (1, 0, 1, 0),
    (0, 0, 0, 0),
    (1, 0, 1, 0),
    (1, 0, 0, 0),
    (1, 0, 1, 0),
)
_OPEN_DOOR_RCLICK_V = (
    (1, 0, 0, 0),
    (1, 1, 1, 1),
    (1, 0, 0, 0),
    (1, 1, 1, 1),
    (1, 0, 0, 0),
    (1, 1, 1, 1),
    (1, 0, 0, 0),
    (1, 1, 1, 1),
)


def find_edge_door_for_dir(
    door_w: jnp.ndarray,
    door_n: jnp.ndarray,
    pos: jnp.ndarray,
    d: jnp.ndarray,
    rclick: bool,
    h: int,
    w: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Find first closed edge door checked by TileEngine::unitOpensDoor (TileEngine.cpp:4546-4629).

    Returns (found, ty, tx, is_west).
    """
    if rclick:
        dy_tbl = jnp.asarray(_OPEN_DOOR_RCLICK_DY, dtype=jnp.int32)[d]
        dx_tbl = jnp.asarray(_OPEN_DOOR_RCLICK_DX, dtype=jnp.int32)[d]
        w_tbl = jnp.asarray(_OPEN_DOOR_RCLICK_W, dtype=jnp.bool_)[d]
        v_tbl = jnp.asarray(_OPEN_DOOR_RCLICK_V, dtype=jnp.bool_)[d]
    else:
        dy_tbl = jnp.asarray(_OPEN_DOOR_WALK_DY, dtype=jnp.int32)[d]
        dx_tbl = jnp.asarray(_OPEN_DOOR_WALK_DX, dtype=jnp.int32)[d]
        w_tbl = jnp.asarray(_OPEN_DOOR_WALK_W, dtype=jnp.bool_)[d]
        v_tbl = jnp.asarray(_OPEN_DOOR_WALK_V, dtype=jnp.bool_)[d]

    ty = pos[0] + dy_tbl
    tx = pos[1] + dx_tbl
    in_b = v_tbl & (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    cy = jnp.clip(ty, 0, h - 1)
    cx = jnp.clip(tx, 0, w - 1)
    has_d = in_b & jnp.where(w_tbl, door_w[cy, cx], door_n[cy, cx])
    found = jnp.any(has_d)
    idx = jnp.argmax(has_d)
    return found, cy[idx], cx[idx], w_tbl[idx]


def _edge_door_code_flat(terrain: jnp.ndarray, door_w: jnp.ndarray, door_n: jnp.ndarray) -> jnp.ndarray:
    """Build flattened edge-wall packed code for closed O_WESTWALL/O_NORTHWALL doors."""
    from jaxcom.mechanics import edge_walls as EW
    t_no_doors = jnp.where(terrain == TILE_DOOR_CLOSED, jnp.uint8(TILE_OPEN), terrain)
    ew = jnp.where(door_w, jnp.uint8(EW.P_HINGED), jnp.uint8(EW.P_NONE))
    en = jnp.where(door_n, jnp.uint8(EW.P_HINGED), jnp.uint8(EW.P_NONE))
    return EW.build_code(t_no_doors, ew, en).reshape(-1)


def _pack_hw_to_words(mask_hw: jnp.ndarray, h: int, w: int) -> jnp.ndarray:
    """Pack (H, W) bool mask into (W_words,) uint32 bitset."""
    nw = n_words(h, w)
    pad = nw * 32 - h * w
    s32 = jnp.arange(32, dtype=jnp.uint32)
    flat = mask_hw.reshape(-1).astype(jnp.uint32)
    if pad > 0:
        flat = jnp.pad(flat, (0, pad), constant_values=jnp.uint32(0))
    return jnp.sum(flat.reshape(nw, 32) << s32[None, :], axis=-1, dtype=jnp.uint32)


_EDGE_DDA_TS = jnp.linspace(0.0, 1.0, 22, dtype=jnp.float32)


def _los_edge_door_blocked_direct(
    terrain: jnp.ndarray,
    door_w: jnp.ndarray,
    door_n: jnp.ndarray,
    a_flat: jnp.ndarray,
    b_flat: jnp.ndarray,
    w: int,
) -> jnp.ndarray:
    """O(21) direct edge-door LOS blockage check (TileEngine.cpp:1691-1858) with zero (H,W) map build."""
    h = int(terrain.shape[0])
    w_i = jnp.int32(w)
    ay = a_flat // w_i
    ax = a_flat - ay * w_i
    by = b_flat // w_i
    bx = b_flat - by * w_i
    sy = jnp.clip(jnp.floor(ay.astype(jnp.float32) + jnp.float32(0.5) + _EDGE_DDA_TS * (by - ay).astype(jnp.float32)).astype(jnp.int32), 0, h - 1)
    sx = jnp.clip(jnp.floor(ax.astype(jnp.float32) + jnp.float32(0.5) + _EDGE_DDA_TS * (bx - ax).astype(jnp.float32)).astype(jnp.int32), 0, w - 1)
    py, px = sy[:-1], sx[:-1]
    qy, qx = sy[1:], sx[1:]
    dy = jnp.clip(qy - py, -1, 1)
    dx = jnp.clip(qx - px, -1, 1)
    pv = jnp.where(dy < 0, door_n[py, px], door_n[qy, px])
    ph = jnp.where(dx < 0, door_w[py, px], door_w[py, qx])
    qhb = jnp.where(dx < 0, door_w[qy, px], door_w[qy, qx])
    qvb = jnp.where(dy < 0, door_n[py, qx], door_n[qy, qx])
    nv = terrain[qy, px] == TILE_FULL_WALL
    nh = terrain[py, qx] == TILE_FULL_WALL
    path_v = pv | qhb | nv
    path_h = ph | qvb | nh
    orth_v = (dx == 0) & (dy != 0)
    orth_h = (dy == 0) & (dx != 0)
    diag = (dx != 0) & (dy != 0)
    return jnp.any((orth_v & pv) | (orth_h & ph) | (diag & path_v & path_h))


def has_los_core_doors(
    los_open: jnp.ndarray,
    los_closed: jnp.ndarray,
    door_pos: jnp.ndarray,
    door_closed: jnp.ndarray,
    a_flat: jnp.ndarray,
    b_flat: jnp.ndarray,
    w: int,
    *,
    door_w: jnp.ndarray | None = None,
    door_n: jnp.ndarray | None = None,
    terrain: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Exact O(1) point-to-point LOS check with arbitrary open/closed door states.

    When per-edge `door_w`/`door_n`/`terrain` are provided (`core_cpp_rules`), uses
    exact O_WESTWALL/O_NORTHWALL edge blockage (`TileEngine.cpp:1691-1858`).
    Otherwise uses precomputed `los_closed` / `los_open` + whole-tile `shadow_table`.
    """
    ok_open = has_los_bitset(los_open, a_flat, b_flat)
    if door_w is not None and door_n is not None and terrain is not None:
        return ok_open & (~_los_edge_door_blocked_direct(terrain, door_w, door_n, a_flat, b_flat, w))

    ok_closed = has_los_bitset(los_closed, a_flat, b_flat)

    off_np, sh_np = door_shadow_table_np()
    off_tbl = jnp.asarray(off_np, dtype=jnp.int32)
    sh_tbl = jnp.asarray(sh_np, dtype=jnp.uint32)

    r = jnp.int32(MAX_VIEW_DISTANCE)
    w_i = jnp.int32(w)
    ay = a_flat // w_i
    ax = a_flat - ay * w_i
    by = b_flat // w_i
    bx = b_flat - by * w_i

    rby = jnp.clip(by - ay + r, 0, 2 * r)
    rbx = jnp.clip(bx - ax + r, 0, 2 * r)
    rdy = door_pos[:, 0].astype(jnp.int32) - ay
    rdx = door_pos[:, 1].astype(jnp.int32) - ax
    in_w = door_closed & (jnp.abs(rdy) <= r) & (jnp.abs(rdx) <= r)
    idx_d = jnp.where(
        in_w,
        off_tbl[jnp.clip(rdy + r, 0, 2 * r), jnp.clip(rdx + r, 0, 2 * r)],
        jnp.int32(0),
    )

    w_idx = rbx >> jnp.int32(5)
    b_idx = (rbx & jnp.int32(31)).astype(jnp.uint32)
    blocked_any = jnp.any(((sh_tbl[idx_d, rby, w_idx] >> b_idx) & jnp.uint32(1)) != jnp.uint32(0))
    return ok_closed | (ok_open & (~blocked_any))


def _unit_door_shadow_bits_single(
    door_pos: jnp.ndarray,
    door_closed: jnp.ndarray,
    u_flat: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """Compute exact (W_words,) uint32 closed-door shadow bitset for one observer at `u_flat`."""
    off_np, sh_np = door_shadow_table_np()
    off_tbl = jnp.asarray(off_np, dtype=jnp.int32)
    sh_tbl = jnp.asarray(sh_np, dtype=jnp.uint32)

    r = int(MAX_VIEW_DISTANCE)
    side = 2 * r + 1  # 41
    w_i = jnp.int32(w)
    uy = u_flat // w_i
    ux = u_flat - uy * w_i

    rdy = door_pos[:, 0].astype(jnp.int32) - uy
    rdx = door_pos[:, 1].astype(jnp.int32) - ux
    in_w = door_closed & (jnp.abs(rdy) <= jnp.int32(r)) & (jnp.abs(rdx) <= jnp.int32(r))
    idx_d = jnp.where(
        in_w,
        off_tbl[jnp.clip(rdy + r, 0, side - 1), jnp.clip(rdx + r, 0, side - 1)],
        jnp.int32(0),
    )

    # Exact union of all closed-door shadows in the observer's 41x41 local frame: (40, 41, 2) -> (41, 2)
    union_41 = jnp.bitwise_or.reduce(sh_tbl[idx_d], axis=0)  # (41, 2) uint32

    # Unpack (41, 2) uint32 -> (41, 41) bool
    s32 = jnp.arange(32, dtype=jnp.uint32)
    s9 = jnp.arange(9, dtype=jnp.uint32)
    lo_b = ((union_41[:, 0:1] >> s32[None, :]) & jnp.uint32(1)) != jnp.uint32(0)  # (41, 32)
    hi_b = ((union_41[:, 1:2] >> s9[None, :]) & jnp.uint32(1)) != jnp.uint32(0)   # (41, 9)
    local_shadow = jnp.concatenate([lo_b, hi_b], axis=1)  # (41, 41) bool

    # Map local (41, 41) window into map (H, W) bool
    ys = jnp.arange(h, dtype=jnp.int32)[:, None] - uy + jnp.int32(r)
    xs = jnp.arange(w, dtype=jnp.int32)[None, :] - ux + jnp.int32(r)
    in_box = (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side)
    sh_hw = in_box & local_shadow[jnp.clip(ys, 0, side - 1), jnp.clip(xs, 0, side - 1)]

    # Pack (H, W) bool -> (W_words,) uint32
    nw = n_words(h, w)
    pad = nw * 32 - h * w
    sh_flat = sh_hw.reshape(-1).astype(jnp.uint32)
    if pad > 0:
        sh_flat = jnp.pad(sh_flat, (0, pad), constant_values=jnp.uint32(0))
    return jnp.sum(sh_flat.reshape(nw, 32) << s32[None, :], axis=-1, dtype=jnp.uint32)


def _unit_edge_door_shadow_bits_single(
    code_flat: jnp.ndarray,
    u_flat: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """Compute (W_words,) uint32 closed edge-door shadow bitset for one observer at `u_flat`."""
    from jaxcom.mechanics import edge_walls as EW
    w_i = jnp.int32(w)
    uy = u_flat // w_i
    ux = u_flat - uy * w_i
    blk_hw = EW.fov_edge_blocked(code_flat, h, w, uy, ux)
    return _pack_hw_to_words(blk_hw, h, w)


def mask_fov_bits_by_doors(
    fov_bits: jnp.ndarray,
    door_pos: jnp.ndarray,
    door_closed: jnp.ndarray,
    u_flat: jnp.ndarray,
    h: int,
    w: int,
    *,
    door_w: jnp.ndarray | None = None,
    door_n: jnp.ndarray | None = None,
    terrain: jnp.ndarray | None = None,
    active: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Apply exact closed-door shadow bitmask to pre-computed FoW bitset(s) (composes with lighting!)."""
    if door_w is not None and door_n is not None and terrain is not None:
        from jaxcom.mechanics import ray_tables1d as _RT
        from jaxcom.mechanics.pallas_voxel_3d import pallas_mask_fov_bits_by_edge_doors, pallas_voxel_enabled
        code_flat = _edge_door_code_flat(terrain, door_w, door_n)
        if pallas_voxel_enabled() and _RT.ray_tables_enabled():
            return pallas_mask_fov_bits_by_edge_doors(fov_bits, code_flat, u_flat, h, w, active=active)
        if u_flat.ndim == 0:
            sh = _unit_edge_door_shadow_bits_single(code_flat, u_flat, h, w)
            return fov_bits & (~sh)
        sh_all = jax.vmap(lambda uf: _unit_edge_door_shadow_bits_single(code_flat, uf, h, w))(u_flat)
        return fov_bits & (~sh_all)
    if u_flat.ndim == 0:
        sh = _unit_door_shadow_bits_single(door_pos, door_closed, u_flat, h, w)
        return fov_bits & (~sh)
    sh_all = jax.vmap(lambda uf: _unit_door_shadow_bits_single(door_pos, door_closed, uf, h, w))(u_flat)
    return fov_bits & (~sh_all)


def unit_fov_bits_core_doors(
    los_open: jnp.ndarray,
    door_pos: jnp.ndarray,
    door_closed: jnp.ndarray,
    u_flat: jnp.ndarray,
    u_facing: jnp.ndarray,
    u_alive: jnp.ndarray,
    h: int,
    w: int,
    core_lit_bits: jnp.ndarray | None = None,
    is_night: bool = False,
    *,
    door_w: jnp.ndarray | None = None,
    door_n: jnp.ndarray | None = None,
    terrain: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Exact door-aware unit directional FoW bitset (scalar -> (W_words,) or batched (U,) -> (U, W_words))."""
    base_bits = unit_fov_bits(
        los_open, u_flat, u_facing, u_alive, h, w,
        core_lit_bits=core_lit_bits, is_night=is_night,
    )
    masked = mask_fov_bits_by_doors(
        base_bits, door_pos, door_closed, u_flat, h, w,
        door_w=door_w, door_n=door_n, terrain=terrain,
    )
    if u_flat.ndim == 0:
        return jnp.where(u_alive, masked, jnp.uint32(0))
    return jnp.where(u_alive[:, None], masked, jnp.uint32(0))


def update_walk_adj_around_door(
    core_walk_adj: jnp.ndarray,
    terrain: jnp.ndarray,
    door_y: jnp.ndarray,
    door_x: jnp.ndarray,
) -> jnp.ndarray:
    """Incrementally update `core_walk_adj` in ONLY the 3x3 neighborhood of `(door_y, door_x)`.

    Matches `core_tables.precompute_core_tile_tables` + closed-door diag-clip rules
    (Pathfinding.cpp:747-817) without recomputing the full map table.
    """
    h, w = terrain.shape
    offs = jnp.array([-1, 0, 1], dtype=jnp.int32)
    cy = jnp.clip(door_y + offs, 0, h - 1)  # (3,)
    cx = jnp.clip(door_x + offs, 0, w - 1)  # (3,)
    yy = cy[:, None]  # (3, 1)
    xx = cx[None, :]  # (1, 3)

    new_adj = jnp.zeros((3, 3), dtype=jnp.uint8)
    for d in range(8):
        sdy, sdx = _DIR_DY[d], _DIR_DX[d]
        ny = yy + jnp.int32(sdy)
        nx = xx + jnp.int32(sdx)
        in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        ny_c = jnp.clip(ny, 0, h - 1)
        nx_c = jnp.clip(nx, 0, w - 1)
        can_step = in_b & (terrain[ny_c, nx_c] == TILE_OPEN)
        if sdy != 0 and sdx != 0:
            t1 = terrain[ny_c, xx]
            t2 = terrain[yy, nx_c]
            c1 = (t1 != TILE_FULL_WALL) & (t1 != TILE_DOOR_CLOSED)
            c2 = (t2 != TILE_FULL_WALL) & (t2 != TILE_DOOR_CLOSED)
            can_step = can_step & c1 & c2
        new_adj = new_adj | (can_step.astype(jnp.uint8) << jnp.uint8(d))

    return core_walk_adj.at[yy, xx].set(new_adj)


def core_doors_move_mask_overlay(
    state,
    params,
    pos: jnp.ndarray,
    facing: jnp.ndarray,
    tu: jnp.ndarray,
    alive: jnp.ndarray,
    moves: jnp.ndarray,
    h: int,
    w: int,
    *,
    unocc: jnp.ndarray | None = None,
    t_cost: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Allow walking actions 0..7 into adjacent closed doors.

    When `params.core_cpp_rules` is True (UnitWalkBState.cpp:102-118,308-335,353-404;
    Pathfinding.cpp:527-608): requires unoccupied target tile and TU >= step + 4 door
    (+ 8 stand-up if kneeling). Otherwise keeps legacy 0-TU in-place overlay.
    """
    dir_dy = jnp.asarray(_DIR_DY, dtype=jnp.int32)
    dir_dx = jnp.asarray(_DIR_DX, dtype=jnp.int32)
    ny = pos[0] + dir_dy
    nx = pos[1] + dir_dx
    in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    cy = jnp.clip(ny, 0, h - 1)
    cx = jnp.clip(nx, 0, w - 1)
    is_closed_door = in_b & (state.terrain[cy, cx] == TILE_DOOR_CLOSED)
    # Respect diagonal corner clipping against full walls/closed doors
    dir_bits = jnp.arange(8, dtype=jnp.int32)
    is_diag = (dir_bits & 1) == 1
    if params.enable_diag_clip:
        t1 = state.terrain[pos[0], cx]
        t2 = state.terrain[cy, pos[1]]
        c_blk = (t1 == TILE_FULL_WALL) | (t1 == TILE_DOOR_CLOSED) | (t2 == TILE_FULL_WALL) | (t2 == TILE_DOOR_CLOSED)
        is_closed_door = is_closed_door & ((~is_diag) | (~c_blk))
    if params.core_cpp_rules and getattr(state, "core_door_west", None) is not None and getattr(state, "core_door_north", None) is not None:
        # Per-edge O_WESTWALL/O_NORTHWALL doors (Pathfinding.cpp:423,527-609,971-1042):
        # core_walk_adj already treats TILE_DOOR_CLOSED floor as walkable and never diag-clips doors;
        # crossing a closed edge door simply adds +4 TU (wallcost).
        cross_8 = edge_door_walk_cross_8(state.core_door_west, state.core_door_north, pos, h, w)
        base_tu = t_cost if t_cost is not None else jnp.where(is_diag, jnp.int32(6), jnp.int32(4))
        return moves & ((~cross_8) | (tu >= (base_tu + jnp.int32(CORE_DOOR_OPEN_TU))))
    if params.core_cpp_rules:
        occ_ok = unocc if unocc is not None else (state.unit_grid[cy, cx] == -1)
        base_tu = t_cost if t_cost is not None else jnp.where(is_diag, jnp.int32(6), jnp.int32(4))
        door_cost = base_tu + jnp.int32(CORE_DOOR_OPEN_TU)
        return moves | (alive & is_closed_door & occ_ok & (tu >= door_cost))
    door_cost = jnp.int32(CORE_DOOR_WALK_OPEN_TU)
    return moves | (alive & is_closed_door & (tu >= door_cost))


def core_door_toggle_mask(
    state,
    pos: jnp.ndarray,
    facing: jnp.ndarray,
    tu: jnp.ndarray,
    alive: jnp.ndarray,
    h: int,
    w: int,
    *,
    uid: jnp.ndarray | None = None,
    params=None,
) -> jnp.ndarray:
    """Return bool scalar: True iff unit can toggle (open) a closed door in facing direction.

    OpenXcom UnitTurnBState.cpp:77, TileEngine.cpp:4524-4682, Tile.cpp:380-410, BattlescapeGame.cpp:147:
      - With per-edge doors (`core_door_west`/`core_door_north`): checks exact `unitOpensDoor(rClick=true)`
        edges for `facing`, requires `tu >= 4` and `stun < hp` (`cost.haveTU()`).
      - Legacy whole-tile mode: targets tile `pos + DIR[facing]`, requires `door_orig_mask` & closed & `tu >= 4`
        (plus `stun < hp` under `core_cpp_rules`).
    """
    cpp_rules = bool(params is not None and params.core_cpp_rules)
    not_stunned = jnp.bool_(True)
    if cpp_rules and uid is not None:
        not_stunned = state.unit_stun[uid].astype(jnp.int32) < state.unit_hp[uid].astype(jnp.int32)
    if cpp_rules and getattr(state, "core_door_west", None) is not None and getattr(state, "core_door_north", None) is not None:
        found, _, _, _ = find_edge_door_for_dir(
            state.core_door_west, state.core_door_north, pos, facing, True, h, w
        )
        return alive & found & (tu >= jnp.int32(CORE_DOOR_OPEN_TU)) & not_stunned

    dir_dy = jnp.asarray(_DIR_DY, dtype=jnp.int32)
    dir_dx = jnp.asarray(_DIR_DX, dtype=jnp.int32)
    ty = pos[0] + dir_dy[facing]
    tx = pos[1] + dir_dx[facing]
    in_b = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    cy = jnp.clip(ty, 0, h - 1)
    cx = jnp.clip(tx, 0, w - 1)
    is_door_tile = in_b & state.door_orig_mask[cy, cx]
    is_closed = state.terrain[cy, cx] == TILE_DOOR_CLOSED
    # Tile.cpp:380-424: OpenXcom never manually closes an open door; toggle opens closed doors only.
    can_toggle = is_door_tile & is_closed
    return alive & can_toggle & (tu >= jnp.int32(CORE_DOOR_OPEN_TU)) & not_stunned


def _toggle_door_at(
    s_in,
    uid: jnp.ndarray,
    team: jnp.ndarray,
    dy: jnp.ndarray,
    dx: jnp.ndarray,
    new_facing: jnp.ndarray,
    cost: jnp.ndarray,
    open_only: bool = False,
):
    """Apply door open/close at `(dy, dx)` and update terrain, `core_door_closed`, and 3x3 `core_walk_adj`."""
    was_closed = s_in.terrain[dy, dx] == TILE_DOOR_CLOSED
    do_open = was_closed
    do_close = jnp.bool_(False) if open_only else (~was_closed) & (s_in.unit_grid[dy, dx] == jnp.int8(-1))
    did_toggle = do_open | do_close

    new_tile = jnp.where(do_open, jnp.uint8(TILE_OPEN), jnp.where(do_close, jnp.uint8(TILE_DOOR_CLOSED), s_in.terrain[dy, dx]))
    new_terrain = s_in.terrain.at[dy, dx].set(new_tile)

    # Update core_door_closed slot matching (dy, dx)
    match = (s_in.core_door_pos[:, 0].astype(jnp.int32) == dy) & (s_in.core_door_pos[:, 1].astype(jnp.int32) == dx)
    new_door_closed = jnp.where(match & did_toggle, do_close, s_in.core_door_closed)

    new_walk_adj = update_walk_adj_around_door(s_in.core_walk_adj, new_terrain, dy, dx)
    new_walk_adj = jnp.where(did_toggle, new_walk_adj, s_in.core_walk_adj)

    new_doors_opened = s_in.stats.doors_opened.at[team].add(do_open.astype(jnp.int32))
    return s_in.replace(
        terrain=new_terrain,
        core_door_closed=new_door_closed,
        core_walk_adj=new_walk_adj,
        unit_facing=s_in.unit_facing.at[uid].set(new_facing),
        unit_tu=s_in.unit_tu.at[uid].set(jnp.maximum(jnp.int32(0), s_in.unit_tu[uid] - cost)),
        stats=s_in.stats.replace(doors_opened=new_doors_opened),
    )


def _open_edge_door_at(
    s_in,
    uid: jnp.ndarray,
    team: jnp.ndarray,
    ty: jnp.ndarray,
    tx: jnp.ndarray,
    is_west: jnp.ndarray,
    new_facing: jnp.ndarray,
    cost: jnp.ndarray,
    do_open: jnp.ndarray,
    spend_cost: jnp.ndarray,
):
    """Open a single O_WESTWALL or O_NORTHWALL edge door at `(ty, tx)` and sync terrain/core_door_closed."""
    new_dw = jnp.where(do_open & is_west, s_in.core_door_west.at[ty, tx].set(False), s_in.core_door_west)
    new_dn = jnp.where(do_open & (~is_west), s_in.core_door_north.at[ty, tx].set(False), s_in.core_door_north)
    still_closed = new_dw[ty, tx] | new_dn[ty, tx]
    clear_tile = do_open & (~still_closed) & (s_in.terrain[ty, tx] == TILE_DOOR_CLOSED)
    new_terrain = jnp.where(clear_tile, s_in.terrain.at[ty, tx].set(jnp.uint8(TILE_OPEN)), s_in.terrain)
    match = (s_in.core_door_pos[:, 0].astype(jnp.int32) == ty) & (s_in.core_door_pos[:, 1].astype(jnp.int32) == tx)
    new_door_closed = jnp.where(match & clear_tile, False, s_in.core_door_closed)
    new_doors_opened = s_in.stats.doors_opened.at[team].add(do_open.astype(jnp.int32))
    new_tu = jnp.where(spend_cost, jnp.maximum(jnp.int32(0), s_in.unit_tu[uid] - cost), s_in.unit_tu[uid])
    return s_in.replace(
        terrain=new_terrain,
        core_door_west=new_dw,
        core_door_north=new_dn,
        core_door_closed=new_door_closed,
        unit_facing=s_in.unit_facing.at[uid].set(new_facing),
        unit_tu=s_in.unit_tu.at[uid].set(new_tu),
        stats=s_in.stats.replace(doors_opened=new_doors_opened),
    )


def resolve_core_move_or_open_door(
    s_in,
    params,
    uid: jnp.ndarray,
    team: jnp.ndarray,
    d: jnp.ndarray,
    s_normal_move,
    h: int,
    w: int,
):
    """If move direction `d` crosses/targets a closed door, open it and (under `core_cpp_rules`) step onto it.

    C++ UnitWalkBState.cpp:353-404, Pathfinding.cpp:527-608, TileEngine.cpp:4546-4682, Tile.cpp:380-410:
    walking through a normal hinged edge door spends floor + 4 door TU (plus stand-up if kneeling),
    opens the first crossed door edge (when stun < hp), and enters the tile in the same step.
    """
    old_pos = s_in.unit_pos[uid]
    if params.core_cpp_rules and getattr(s_in, "core_door_west", None) is not None and getattr(s_in, "core_door_north", None) is not None:
        found, ty, tx, is_west = find_edge_door_for_dir(
            s_in.core_door_west, s_in.core_door_north, old_pos, d, False, h, w
        )
        not_stunned = s_in.unit_stun[uid].astype(jnp.int32) < s_in.unit_hp[uid].astype(jnp.int32)
        return _open_edge_door_at(
            s_normal_move, uid, team, ty, tx, is_west, d,
            jnp.int32(CORE_DOOR_OPEN_TU), found & not_stunned, found,
        )

    dir_dy = jnp.asarray(_DIR_DY, dtype=jnp.int32)
    dir_dx = jnp.asarray(_DIR_DX, dtype=jnp.int32)
    ny = jnp.clip(old_pos[0] + dir_dy[d], 0, h - 1)
    nx = jnp.clip(old_pos[1] + dir_dx[d], 0, w - 1)
    is_door_move = s_in.terrain[ny, nx] == TILE_DOOR_CLOSED
    if params.core_cpp_rules:
        s_door = _toggle_door_at(
            s_normal_move, uid, team, ny, nx, d, jnp.int32(CORE_DOOR_OPEN_TU), open_only=True,
        )
    else:
        s_door = _toggle_door_at(
            s_in, uid, team, ny, nx, d, jnp.int32(CORE_DOOR_WALK_OPEN_TU), open_only=True,
        )
    return jax.tree_util.tree_map(
        lambda a, b: a if a is b else jnp.where(is_door_move, a, b),
        s_door,
        s_normal_move,
    )


def refresh_step_doors_fov_bits(
    s_after,
    uvis_bits_fin: jnp.ndarray,
    rf_turned: jnp.ndarray,
    door_toggled: jnp.ndarray,
    h: int,
    w: int,
    is_night: bool,
    core_lighting_v4: bool,
    active: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Refresh unit FoW bitsets for door shadows only when RF turned or a door toggled."""
    all_u_flats_d = s_after.unit_pos[:, 0] * jnp.int32(w) + s_after.unit_pos[:, 1]
    dw = getattr(s_after, "core_door_west", None)
    dn = getattr(s_after, "core_door_north", None)
    if core_lighting_v4:
        out = mask_fov_bits_by_doors(
            uvis_bits_fin, s_after.core_door_pos, s_after.core_door_closed, all_u_flats_d, h, w,
            door_w=dw, door_n=dn, terrain=s_after.terrain, active=active,
        )
        return jnp.where(s_after.unit_alive[:, None], out, jnp.uint32(0))

    need_refresh = door_toggled | jnp.any(rf_turned)

    def _do_refresh(prev_bits):
        refreshed_d = unit_fov_bits_core_doors(
            s_after.core_los_bits, s_after.core_door_pos, s_after.core_door_closed,
            all_u_flats_d, s_after.unit_facing, s_after.unit_alive,
            h, w, core_lit_bits=s_after.core_lit_bits, is_night=is_night,
            door_w=dw, door_n=dn, terrain=s_after.terrain,
        )
        out = jnp.where((rf_turned | door_toggled)[:, None], refreshed_d, prev_bits)
        return jnp.where(s_after.unit_alive[:, None], out, jnp.uint32(0))

    return gwhen(need_refresh, _do_refresh, jnp.where(s_after.unit_alive[:, None], s_after.core_unit_vis_bits, jnp.uint32(0)))


def refresh_step_doors_uvis(
    uvis: jnp.ndarray,
    uvis_bits_fin: jnp.ndarray,
    unit_alive: jnp.ndarray,
    door_toggled: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """Unpack full (2N, H, W) unit_visible only on the rare steps where a door toggled."""
    return gwhen(
        door_toggled,
        lambda _: unpack_bits_hw(uvis_bits_fin, h, w) & unit_alive[:, None, None],
        uvis,
    )


def resolve_core_door_toggle_action(
    s_in,
    uid: jnp.ndarray,
    team: jnp.ndarray,
    h: int,
    w: int,
    *,
    params=None,
):
    """Execute manual door toggle action (TileEngine::unitOpensDoor(rClick=true), Tile.cpp:380-410)."""
    pos = s_in.unit_pos[uid]
    fac = s_in.unit_facing[uid]
    cpp_rules = bool(params is not None and params.core_cpp_rules)
    not_stunned = (s_in.unit_stun[uid].astype(jnp.int32) < s_in.unit_hp[uid].astype(jnp.int32)) if cpp_rules else jnp.bool_(True)
    if cpp_rules and getattr(s_in, "core_door_west", None) is not None and getattr(s_in, "core_door_north", None) is not None:
        found, ty, tx, is_west = find_edge_door_for_dir(
            s_in.core_door_west, s_in.core_door_north, pos, fac, True, h, w
        )
        can_open = found & not_stunned & (s_in.unit_tu[uid] >= jnp.int32(CORE_DOOR_OPEN_TU))
        return _open_edge_door_at(
            s_in, uid, team, ty, tx, is_west, fac,
            jnp.int32(CORE_DOOR_OPEN_TU), can_open, can_open,
        )

    dir_dy = jnp.asarray(_DIR_DY, dtype=jnp.int32)
    dir_dx = jnp.asarray(_DIR_DX, dtype=jnp.int32)
    dy = jnp.clip(pos[0] + dir_dy[fac], 0, h - 1)
    dx = jnp.clip(pos[1] + dir_dx[fac], 0, w - 1)
    s_open = _toggle_door_at(
        s_in, uid, team, dy, dx, fac, jnp.int32(CORE_DOOR_OPEN_TU), open_only=True,
    )
    if cpp_rules:
        return jax.tree_util.tree_map(
            lambda a, b: a if a is b else jnp.where(not_stunned, a, b),
            s_open, s_in,
        )
    return s_open
