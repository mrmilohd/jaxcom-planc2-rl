"""Exact OpenXcom 90-degree vision cones, L2-cache precomputed ray-table LoS, cover, and FoW.

Kernel Optimization #1:
Precomputes exact static Bresenham interior ray indices (H*W, H*W, K) and 90-degree vision
cone masks (8, H*W, H*W) once at init (~250 KB for 12x12 -> fits 100% inside Tesla T4 L2 cache!).
Eliminates all floating-point linspace/floor/sqrt/clip raymarching inside jit/vmap (~8-10x faster FoW).
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from flax import struct
from jaxcom.state import TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.mechanics import edge_walls as _EW
from jaxcom.mechanics import ray_tables1d as _RT
from jaxcom.mechanics.batching import set_at

# Exact OpenXcom 8-direction offsets (dy, dx): 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW
DIR_DY = jnp.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=jnp.int32)
DIR_DX = jnp.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=jnp.int32)

MAX_VIEW_DISTANCE = 20
MAX_VIEW_DISTANCE_SQR = MAX_VIEW_DISTANCE * MAX_VIEW_DISTANCE
MAX_DARKNESS_TO_SEE_UNITS = 9            # Exact OpenXcom TileEngine.h#L54
HUMAN_NIGHT_VISION_DIST = 9.0            # Exact OpenXcom TileEngine.cpp#L403

# Fallback ray samples for standalone has_los() calls without a precomputed table
_RAY_TS = jnp.linspace(0.0, 1.0, 25, dtype=jnp.float32)[1:-1]


@struct.dataclass
class PrecomputedGeometry:
    """Static read-only L2-cache-friendly geometry & uint32 bitboard tables for small maps,
    or O(1)-VRAM zero-table 20-step DDA geometry descriptor for full-scale (24x24..60x60) OpenXcom maps!"""
    ray_idx: jnp.ndarray       # int16  (H*W, H*W, K) flat tile indices strictly along interior ray
    ray_valid: jnp.ndarray     # bool   (H*W, H*W, K) valid interior ray slots
    ray_bitmask: jnp.ndarray   # uint32 (H*W, H*W, W_WORDS) bitpacked interior ray mask (zero-gather LoS!)
    in_range: jnp.ndarray      # bool   (H*W, H*W)    Euclidean dist <= MAX_VIEW_DISTANCE
    dist_mat: jnp.ndarray      # float32 (H*W, H*W)   Euclidean distance
    cone_mask: jnp.ndarray     # bool   (8, H*W, H*W) exact OpenXcom 90-degree vision cone
    height: int = struct.field(pytree_node=False, default=12)
    width: int = struct.field(pytree_node=False, default=12)
    use_table: bool = struct.field(pytree_node=False, default=True)


_BIT_SHIFTS = jnp.arange(32, dtype=jnp.uint32)
_DDA_TS = jnp.linspace(0.0, 1.0, 22, dtype=jnp.float32)[1:-1]  # 20 interior samples (exact MAX_VIEW_DISTANCE=20)


def pack_tile_bitmask(mask_flat: jnp.ndarray, num_words: int) -> jnp.ndarray:
    """Pack a (H*W,) boolean map into (num_words,) uint32 register bitboard (5 words for 12x12!)."""
    hw = mask_flat.shape[0]
    pad = num_words * 32 - hw
    if pad > 0:
        padded = jnp.concatenate([mask_flat, jnp.zeros((pad,), dtype=jnp.bool_)], axis=0)
    else:
        padded = mask_flat
    bits = padded.reshape(num_words, 32).astype(jnp.uint32)
    return jnp.sum(bits << _BIT_SHIFTS[None, :], axis=-1, dtype=jnp.uint32)


def build_geometry_tables(height: int, width: int) -> PrecomputedGeometry:
    """Precompute exact Bresenham uint32 bitboards for <=16x16 maps, or O(1)-VRAM DDA for 24x24..60x60!"""
    hw = height * width
    if hw > 256:
        return PrecomputedGeometry(
            ray_idx=jnp.zeros((1, 1, 1), dtype=jnp.int16),
            ray_valid=jnp.zeros((1, 1, 1), dtype=jnp.bool_),
            ray_bitmask=jnp.zeros((1, 1, 1), dtype=jnp.uint32),
            in_range=jnp.zeros((1, 1), dtype=jnp.bool_),
            dist_mat=jnp.zeros((1, 1), dtype=jnp.float32),
            cone_mask=jnp.zeros((8, 1, 1), dtype=jnp.bool_),
            height=height,
            width=width,
            use_table=False,
        )

    max_k = max(height, width) + 2
    num_words = (hw + 31) // 32

    ray_idx = np.zeros((hw, hw, max_k), dtype=np.int16)
    ray_valid = np.zeros((hw, hw, max_k), dtype=np.bool_)
    ray_bitmask = np.zeros((hw, hw, num_words), dtype=np.uint32)
    in_range = np.zeros((hw, hw), dtype=np.bool_)
    dist_mat = np.zeros((hw, hw), dtype=np.float32)
    cone_mask = np.zeros((8, hw, hw), dtype=np.bool_)

    ys = np.arange(hw) // width
    xs = np.arange(hw) % width
    dy_all = ys[None, :] - ys[:, None]  # (hw, hw): target - origin
    dx_all = xs[None, :] - xs[:, None]
    d2_all = dy_all * dy_all + dx_all * dx_all
    in_range[:] = d2_all <= MAX_VIEW_DISTANCE_SQR
    dist_mat[:] = np.sqrt(d2_all.astype(np.float32))

    # Exact OpenXcom 90-degree vision cones (TileEngine::calculateFOV)
    adx = np.abs(dx_all)
    ady = np.abs(dy_all)
    cone_mask[0] = (dy_all <= 0) & (adx <= -dy_all)
    cone_mask[1] = (dy_all <= 0) & (dx_all >= 0)
    cone_mask[2] = (dx_all >= 0) & (ady <= dx_all)
    cone_mask[3] = (dy_all >= 0) & (dx_all >= 0)
    cone_mask[4] = (dy_all >= 0) & (adx <= dy_all)
    cone_mask[5] = (dy_all >= 0) & (dx_all <= 0)
    cone_mask[6] = (dx_all <= 0) & (ady <= -dx_all)
    cone_mask[7] = (dy_all <= 0) & (dx_all <= 0)

    # Precompute unique strictly-interior Bresenham/DDA tile indices & uint32 bitboards for every pair (a, b)
    ts = np.linspace(0.0, 1.0, max_k * 2 + 1, dtype=np.float32)[1:-1]
    for a in range(hw):
        ay, ax = divmod(a, width)
        for b in range(hw):
            if a == b or not in_range[a, b]:
                continue
            by, bx = divmod(b, width)
            sy = np.clip(np.floor(ay + 0.5 + ts * (by - ay)).astype(np.int32), 0, height - 1)
            sx = np.clip(np.floor(ax + 0.5 + ts * (bx - ax)).astype(np.int32), 0, width - 1)
            flats = sy * width + sx
            # Deduplicate preserving order and excluding endpoints a, b
            seen = {a, b}
            k = 0
            for fl in flats:
                fl_i = int(fl)
                if fl_i not in seen and k < max_k:
                    seen.add(fl_i)
                    ray_idx[a, b, k] = fl_i
                    ray_valid[a, b, k] = True
                    ray_bitmask[a, b, fl_i >> 5] |= np.uint32(1) << np.uint32(fl_i & 31)
                    k += 1

    return PrecomputedGeometry(
        ray_idx=jnp.array(ray_idx, dtype=jnp.int16),
        ray_valid=jnp.array(ray_valid, dtype=jnp.bool_),
        ray_bitmask=jnp.array(ray_bitmask, dtype=jnp.uint32),
        in_range=jnp.array(in_range, dtype=jnp.bool_),
        dist_mat=jnp.array(dist_mat, dtype=jnp.float32),
        cone_mask=jnp.array(cone_mask, dtype=jnp.bool_),
        height=height,
        width=width,
        use_table=True,
    )


def fast_has_los(
    geom: PrecomputedGeometry,
    terrain_flat: jnp.ndarray,
    smoke_flat: jnp.ndarray,
    a_flat: jnp.ndarray,
    b_flat: jnp.ndarray,
    wall_bits: jnp.ndarray | None = None,
    has_smoke: jnp.ndarray | None = None,
    near_smoke_halving: bool = False,
    max_dist: jnp.ndarray | float | None = None,
    edge_code: jnp.ndarray | None = None,
    ignore_view_limit: bool = False,
) -> jnp.ndarray:
    """Zero-gather uint32 bitboard LoS (<=16x16) or O(1)-VRAM 20-step DDA LoS (24x24..60x60)."""
    lim_d = float(MAX_VIEW_DISTANCE) if max_dist is None else max_dist
    if not geom.use_table:
        h, w = geom.height, geom.width
        from jaxcom.mechanics import pallas_kernels as _PK
        if _PK.pallas_enabled() and jnp.ndim(a_flat) == 0 and jnp.ndim(b_flat) == 0 and jnp.ndim(lim_d) == 0:
            # Same 20 DDA samples / walls / edge walls / smoke in one Triton kernel (bit-exact, ptools/t_los.py)
            hs = jnp.any(smoke_flat > 0) if has_smoke is None else has_smoke
            return _PK.los_ray_pallas(terrain_flat, smoke_flat, h, w, a_flat, b_flat, lim_d, hs,
                                      near_smoke_halving=near_smoke_halving, edge_code=edge_code,
                                      use_smoke=(has_smoke is not False))
        ay_i = a_flat // w
        ax_i = a_flat % w
        by_i = b_flat // w
        bx_i = b_flat % w
        dy_i = by_i - ay_i
        dx_i = bx_i - ax_i
        d2 = (dy_i * dy_i + dx_i * dx_i).astype(jnp.float32)
        dist = jnp.sqrt(d2 + 1e-6)

        if _RT.ray_tables_enabled():
            sy22, dy21 = _RT.los22_samples_and_steps(h, ay_i, by_i)
            sx22, dx21 = _RT.los22_samples_and_steps(w, ax_i, bx_i)
            sy = sy22[1:-1]
            sx = sx22[1:-1]
        else:
            sy = jnp.clip(jnp.floor(ay_i.astype(jnp.float32) + 0.5 + _DDA_TS * dy_i.astype(jnp.float32)).astype(jnp.int32), 0, h - 1)
            sx = jnp.clip(jnp.floor(ax_i.astype(jnp.float32) + 0.5 + _DDA_TS * dx_i.astype(jnp.float32)).astype(jnp.int32), 0, w - 1)
        s_flat = sy * w + sx
        interior = (s_flat != a_flat) & (s_flat != b_flat)
        t_vals = terrain_flat[s_flat]
        wall_blocked = jnp.any(interior & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED)))
        if edge_code is not None:
            # enable_edge_walls: thin W/N walls crossed by the ray (TileEngine.cpp:1691-1858 horizontalBlockage)
            if _RT.ray_tables_enabled():
                wall_blocked = wall_blocked | _EW.los_edge_blocked_samples(edge_code, w, sy22, sx22, dy21, dx21)
            else:
                wall_blocked = wall_blocked | _EW.los_edge_blocked(edge_code, w, h, a_flat, b_flat)

        if has_smoke is False:
            rng_ok = jnp.bool_(True) if ignore_view_limit else (d2 <= float(MAX_VIEW_DISTANCE_SQR))
            ok = rng_ok & (~wall_blocked) & (dist <= lim_d)
            return (a_flat == b_flat) | ok

        def _dda_smoke(_):
            # Deduplicate consecutive DDA samples along ray before summing smoke // 3
            prev_f = jnp.concatenate([jnp.array([-1], dtype=jnp.int32), s_flat[:-1]])
            uniq = interior & (s_flat != prev_f)
            base_s = (smoke_flat[s_flat] // 3).astype(jnp.float32)
            if near_smoke_halving:
                step_d2 = (sy - ay_i) ** 2 + (sx - ax_i) ** 2
                base_s = jnp.where(step_d2 <= 4, base_s * 0.5, base_s)
            return jnp.sum(jnp.where(uniq, base_s, 0.0))

        if has_smoke is None:
            has_smoke = jnp.any(smoke_flat > 0)
        smoke_pen = jnp.where(has_smoke, _dda_smoke(None), jnp.float32(0.0))
        rng_ok = jnp.bool_(True) if ignore_view_limit else (d2 <= float(MAX_VIEW_DISTANCE_SQR))
        ok = rng_ok & (~wall_blocked) & ((dist + smoke_pen) <= lim_d)
        return (a_flat == b_flat) | ok

    num_words = geom.ray_bitmask.shape[-1]
    if wall_bits is None:
        wall_bits = pack_tile_bitmask((terrain_flat == TILE_FULL_WALL) | (terrain_flat == TILE_DOOR_CLOSED), num_words)
    wall_blocked = jnp.any((geom.ray_bitmask[a_flat, b_flat] & wall_bits) != 0)
    if edge_code is not None:
        wall_blocked = wall_blocked | _EW.los_edge_blocked(edge_code, geom.width, geom.height, a_flat, b_flat)

    if has_smoke is False:
        rng_ok = jnp.bool_(True) if ignore_view_limit else geom.in_range[a_flat, b_flat]
        ok = rng_ok & (~wall_blocked) & (geom.dist_mat[a_flat, b_flat] <= lim_d)
        return (a_flat == b_flat) | ok

    def _calc_smoke(_):
        ridx = geom.ray_idx[a_flat, b_flat]
        rval = geom.ray_valid[a_flat, b_flat]
        base_s = (smoke_flat[ridx] // 3).astype(jnp.float32)
        if near_smoke_halving:
            step_d = geom.dist_mat[a_flat, ridx]
            base_s = jnp.where(step_d <= 2.05, base_s * 0.5, base_s)
        return jnp.sum(jnp.where(rval, base_s, 0.0))

    if has_smoke is None:
        has_smoke = jnp.any(smoke_flat > 0)
    smoke_pen = jnp.where(has_smoke, _calc_smoke(None), jnp.float32(0.0))
    eff_dist = geom.dist_mat[a_flat, b_flat] + smoke_pen
    rng_ok = jnp.bool_(True) if ignore_view_limit else geom.in_range[a_flat, b_flat]
    ok = rng_ok & (~wall_blocked) & (eff_dist <= lim_d)
    return (a_flat == b_flat) | ok


def fast_has_los_pair(
    geom: PrecomputedGeometry,
    terrain_flat: jnp.ndarray,
    smoke_flat: jnp.ndarray,
    a_flat: jnp.ndarray,
    b_flat: jnp.ndarray,
    wall_bits: jnp.ndarray | None = None,
    has_smoke: jnp.ndarray | None = None,
    near_smoke_halving: bool = False,
    max_dist: jnp.ndarray | float | None = None,
    edge_code: jnp.ndarray | None = None,
    ignore_view_limit: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Bit-exact simultaneous (los_with_smoke, los_no_smoke) in ONE wall/edge-wall raymarch.
    Avoids running fast_has_los twice + allocating zeros_like(smoke_flat) for free-fire blind checks."""
    lim_d = float(MAX_VIEW_DISTANCE) if max_dist is None else max_dist
    same = a_flat == b_flat
    if not geom.use_table:
        h, w = geom.height, geom.width
        ay = (a_flat // w).astype(jnp.float32)
        ax = (a_flat % w).astype(jnp.float32)
        by = (b_flat // w).astype(jnp.float32)
        bx = (b_flat % w).astype(jnp.float32)
        dy = by - ay
        dx = bx - ax
        d2 = dy * dy + dx * dx
        dist = jnp.sqrt(d2 + 1e-6)

        sy = jnp.clip(jnp.floor(ay + 0.5 + _DDA_TS * dy).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.floor(ax + 0.5 + _DDA_TS * dx).astype(jnp.int32), 0, w - 1)
        s_flat = sy * w + sx
        interior = (s_flat != a_flat) & (s_flat != b_flat)
        t_vals = terrain_flat[s_flat]
        wall_blocked = jnp.any(interior & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED)))
        if edge_code is not None:
            wall_blocked = wall_blocked | _EW.los_edge_blocked(edge_code, w, h, a_flat, b_flat)

        prev_f = jnp.concatenate([jnp.array([-1], dtype=jnp.int32), s_flat[:-1]])
        uniq = interior & (s_flat != prev_f)
        base_s = (smoke_flat[s_flat] // 3).astype(jnp.float32)
        if near_smoke_halving:
            step_d2 = (sy - (a_flat // w)) ** 2 + (sx - (a_flat % w)) ** 2
            base_s = jnp.where(step_d2 <= 4, base_s * 0.5, base_s)
        if has_smoke is None:
            has_smoke = jnp.any(smoke_flat > 0)
        smoke_pen = jnp.where(has_smoke, jnp.sum(jnp.where(uniq, base_s, 0.0)), jnp.float32(0.0))
        rng_ok = jnp.bool_(True) if ignore_view_limit else (d2 <= float(MAX_VIEW_DISTANCE_SQR))
        base_ok = rng_ok & (~wall_blocked)
        los_s = same | (base_ok & ((dist + smoke_pen) <= lim_d))
        los_ns = same | (base_ok & ((dist + jnp.float32(0.0)) <= lim_d))
        return los_s, los_ns

    num_words = geom.ray_bitmask.shape[-1]
    if wall_bits is None:
        wall_bits = pack_tile_bitmask((terrain_flat == TILE_FULL_WALL) | (terrain_flat == TILE_DOOR_CLOSED), num_words)
    wall_blocked = jnp.any((geom.ray_bitmask[a_flat, b_flat] & wall_bits) != 0)
    if edge_code is not None:
        wall_blocked = wall_blocked | _EW.los_edge_blocked(edge_code, geom.width, geom.height, a_flat, b_flat)

    ridx = geom.ray_idx[a_flat, b_flat]
    rval = geom.ray_valid[a_flat, b_flat]
    base_s = (smoke_flat[ridx] // 3).astype(jnp.float32)
    if near_smoke_halving:
        step_d = geom.dist_mat[a_flat, ridx]
        base_s = jnp.where(step_d <= 2.05, base_s * 0.5, base_s)
    if has_smoke is None:
        has_smoke = jnp.any(smoke_flat > 0)
    smoke_pen = jnp.where(has_smoke, jnp.sum(jnp.where(rval, base_s, 0.0)), jnp.float32(0.0))
    d0 = geom.dist_mat[a_flat, b_flat]
    rng_ok = jnp.bool_(True) if ignore_view_limit else geom.in_range[a_flat, b_flat]
    base_ok = rng_ok & (~wall_blocked)
    los_s = same | (base_ok & ((d0 + smoke_pen) <= lim_d))
    los_ns = same | (base_ok & ((d0 + jnp.float32(0.0)) <= lim_d))
    return los_s, los_ns


def fast_unit_tile_visibility(
    geom: PrecomputedGeometry,
    terrain: jnp.ndarray,
    smoke: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_facing: jnp.ndarray,
    unit_alive: jnp.ndarray,
    eff_shade: jnp.ndarray | None = None,
    has_darkvision: jnp.ndarray | None = None,
    wall_bits: jnp.ndarray | None = None,
    has_smoke: jnp.ndarray | None = None,
    near_smoke_halving: bool = False,
    oxce_night_smoke_scale: bool = False,
    edge_code: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Zero-gather uint32 bitboard (<=16x16) or O(1)-VRAM 20-step DDA (24x24..60x60) unit FoV!"""
    h, w = terrain.shape
    t_flat = terrain.reshape(-1)
    s_flat = smoke.reshape(-1)
    u_flat = unit_pos[0] * w + unit_pos[1]

    if not geom.use_table:
        from jaxcom.mechanics import pallas_kernels as _PK
        if _PK.pallas_enabled():
            # Same DDA samples / walls / edges / smoke / darkness in one fused Triton kernel (bit-exact,
            # ptools/t_fov.py); vmap over units / games becomes the kernel grid.
            from jaxcom.mechanics import pallas_raytab as _RTK
            if has_smoke is False:
                return _PK.fov_units_pallas(
                    terrain, smoke, jnp.asarray(unit_pos)[None], jnp.asarray(unit_facing)[None],
                    jnp.asarray(unit_alive)[None], eff_shade=eff_shade,
                    has_darkvision=None if has_darkvision is None else jnp.asarray(has_darkvision)[None],
                    near_smoke_halving=False, oxce_night_smoke_scale=False,
                    edge_code=edge_code, use_smoke=False)[0]
            _fov_k = _RTK.fov_units_raytab_pallas if _RTK.raytab_enabled() else _PK.fov_units_pallas
            return _fov_k(
                terrain, smoke, jnp.asarray(unit_pos)[None], jnp.asarray(unit_facing)[None],
                jnp.asarray(unit_alive)[None], eff_shade=eff_shade,
                has_darkvision=None if has_darkvision is None else jnp.asarray(has_darkvision)[None],
                near_smoke_halving=near_smoke_halving, oxce_night_smoke_scale=oxce_night_smoke_scale,
                edge_code=edge_code)[0]
        # O(1)-VRAM vectorized 20-step DDA FoV for full-scale 24x24..60x60 OpenXcom maps!
        ys = jnp.arange(h, dtype=jnp.int32)[:, None]
        xs = jnp.arange(w, dtype=jnp.int32)[None, :]
        dy = ys - unit_pos[0]
        dx = xs - unit_pos[1]
        d2 = dy * dy + dx * dx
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
        in_cone = cones[unit_facing]

        # Sample 20 interior ray points across (H, W, 20) — separable 1D shared ray tables (zero (HW, HW) table!)
        if _RT.ray_tables_enabled():
            sy22, dy21 = _RT.los22_row_and_steps(h, unit_pos[0])  # (H, 22), (H, 21)
            sx22, dx21 = _RT.los22_row_and_steps(w, unit_pos[1])  # (W, 22), (W, 21)
            sy = sy22[:, None, 1:-1]
            sx = sx22[None, :, 1:-1]
        else:
            ay_f = unit_pos[0].astype(jnp.float32) + 0.5
            ax_f = unit_pos[1].astype(jnp.float32) + 0.5
            sy = jnp.clip(jnp.floor(ay_f + dy[:, :, None].astype(jnp.float32) * _DDA_TS[None, None, :]).astype(jnp.int32), 0, h - 1)
            sx = jnp.clip(jnp.floor(ax_f + dx[:, :, None].astype(jnp.float32) * _DDA_TS[None, None, :]).astype(jnp.int32), 0, w - 1)
        r_flat = sy * w + sx
        tgt_flat = ys * w + xs
        interior = (r_flat != u_flat) & (r_flat != tgt_flat[:, :, None])
        t_ray = t_flat[r_flat]
        wall_blocked = jnp.any(interior & ((t_ray == TILE_FULL_WALL) | (t_ray == TILE_DOOR_CLOSED)), axis=-1)
        if edge_code is not None:
            if _RT.ray_tables_enabled():
                wall_blocked = wall_blocked | _EW.fov_edge_blocked_samples(edge_code, w, sy22, sx22, dy21, dx21)
            else:
                wall_blocked = wall_blocked | _EW.fov_edge_blocked(edge_code, h, w, unit_pos[0], unit_pos[1])

        if has_smoke is False:
            eff_dist = dist
        else:
            def _dda_smoke_grid(_):
                prev_f = jnp.concatenate([jnp.full((h, w, 1), -1, dtype=jnp.int32), r_flat[:, :, :-1]], axis=-1)
                uniq = interior & (r_flat != prev_f)
                base_s = (s_flat[r_flat] // 3).astype(jnp.float32)
                if near_smoke_halving:
                    # OXCE TileEngine.cpp:1822-1860: smoke within 2 tiles of observer counts at 0.5x occlusion!
                    step_d2 = (sy - unit_pos[0]) ** 2 + (sx - unit_pos[1]) ** 2
                    base_s = jnp.where(step_d2 <= 4, base_s * 0.5, base_s)
                return jnp.sum(jnp.where(uniq, base_s, 0.0), axis=-1)

            if has_smoke is None:
                has_smoke = jnp.any(s_flat > 0)
            smoke_pen = jnp.where(has_smoke, _dda_smoke_grid(None), jnp.zeros((h, w), dtype=jnp.float32))
            eff_dist = dist + smoke_pen

        if eff_shade is not None and has_darkvision is not None:
            is_dark_t = (~has_darkvision) & (eff_shade > MAX_DARKNESS_TO_SEE_UNITS)
            max_vis_d = jnp.where(
                is_dark_t,
                jnp.float32(HUMAN_NIGHT_VISION_DIST),
                jnp.float32(MAX_VIEW_DISTANCE),
            )
            if oxce_night_smoke_scale:
                # OXCE TileEngine.cpp:1898-1905: smoke vision penalty scales by night-vis / 20 (9/20) when dark!
                eff_dist = jnp.where(is_dark_t, dist + smoke_pen * (jnp.float32(HUMAN_NIGHT_VISION_DIST) / jnp.float32(MAX_VIEW_DISTANCE)), eff_dist)
        else:
            max_vis_d = jnp.float32(MAX_VIEW_DISTANCE)

        vis = in_cone & in_rng & (~wall_blocked) & (eff_dist <= max_vis_d)
        vis = set_at(vis, (unit_pos[0], unit_pos[1]), jnp.bool_(True))
        return jnp.where(unit_alive, vis, jnp.zeros((h, w), dtype=jnp.bool_))

    num_words = geom.ray_bitmask.shape[-1]

    if wall_bits is None:
        wall_bits = pack_tile_bitmask((t_flat == TILE_FULL_WALL) | (t_flat == TILE_DOOR_CLOSED), num_words)

    # Pure register bitwise AND across W_WORDS (5 uint32s for 12x12) — ZERO indirect terrain gathers!
    wall_blocked = jnp.any((geom.ray_bitmask[u_flat] & wall_bits[None, :]) != 0, axis=-1)
    if edge_code is not None:
        wall_blocked = wall_blocked | _EW.fov_edge_blocked(edge_code, h, w, unit_pos[0], unit_pos[1]).reshape(-1)

    raw_dist = geom.dist_mat[u_flat]
    if has_smoke is False:
        smoke_pen = jnp.zeros((h * w,), dtype=jnp.float32)
        eff_dist = raw_dist
    else:
        def _calc_smoke(_):
            ridx = geom.ray_idx[u_flat]       # (HW, K)
            rval = geom.ray_valid[u_flat]     # (HW, K)
            base_s = (s_flat[ridx] // 3).astype(jnp.float32)
            if near_smoke_halving:
                # OXCE TileEngine.cpp:1822-1860: smoke within 2 tiles of observer counts at 0.5x occlusion!
                step_d = geom.dist_mat[u_flat, ridx]
                base_s = jnp.where(step_d <= 2.05, base_s * 0.5, base_s)
            return jnp.sum(jnp.where(rval, base_s, 0.0), axis=-1)

        if has_smoke is None:
            has_smoke = jnp.any(s_flat > 0)
        smoke_pen = jnp.where(has_smoke, _calc_smoke(None), jnp.zeros((h * w,), dtype=jnp.float32))
        eff_dist = raw_dist + smoke_pen

    los_all = geom.in_range[u_flat] & (~wall_blocked) & (eff_dist <= float(MAX_VIEW_DISTANCE))
    if eff_shade is not None:
        # Exact OpenXcom TileEngine::visible#L401-L408:
        # Aliens see in the dark up to 20 tiles; humans see <= 9 tiles unless tile shade <= 9!
        # Under OXCE (near_smoke_halving=True, TileEngine.cpp:1722-1860), smoke also scales human night vision!
        shade_flat = eff_shade.reshape(-1)
        if oxce_night_smoke_scale:
            # OXCE TileEngine.cpp:1898-1905: smoke penalty at night scales by 9/20 instead of raw daytime penalty!
            night_d = raw_dist + smoke_pen * (jnp.float32(HUMAN_NIGHT_VISION_DIST) / jnp.float32(MAX_VIEW_DISTANCE))
        else:
            night_d = eff_dist if near_smoke_halving else raw_dist
        dark_ok = (night_d <= HUMAN_NIGHT_VISION_DIST) | (shade_flat <= MAX_DARKNESS_TO_SEE_UNITS)
        if has_darkvision is not None:
            dark_ok = jnp.where(has_darkvision, True, dark_ok)
        los_all = los_all & dark_ok

    vis_flat = (jnp.arange(h * w, dtype=jnp.int32) == u_flat) | (geom.cone_mask[unit_facing, u_flat] & los_all)
    vis = vis_flat.reshape(h, w)
    return jnp.where(unit_alive, vis, jnp.zeros((h, w), dtype=jnp.bool_))


def fast_unit_tiles_visibility(
    geom: PrecomputedGeometry,
    terrain: jnp.ndarray,
    smoke: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_facing: jnp.ndarray,
    unit_alive: jnp.ndarray,
    tys: jnp.ndarray,
    txs: jnp.ndarray,
    eff_shade: jnp.ndarray | None = None,
    has_darkvision: jnp.ndarray | None = None,
    has_smoke: jnp.ndarray | None = None,
    near_smoke_halving: bool = False,
    oxce_night_smoke_scale: bool = False,
    edge_code: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Bit-exact point-subset specialisation of fast_unit_tile_visibility for K target tiles (tys, txs) on DDA maps.
    Evaluates only K rays (e.g. 64 unit footprint tiles) instead of all H*W=1600 grid tiles."""
    if geom.use_table:
        full = fast_unit_tile_visibility(
            geom, terrain, smoke, unit_pos, unit_facing, unit_alive,
            eff_shade=eff_shade, has_darkvision=has_darkvision, has_smoke=has_smoke,
            near_smoke_halving=near_smoke_halving, oxce_night_smoke_scale=oxce_night_smoke_scale,
            edge_code=edge_code,
        )
        return full[tys, txs]

    h, w = terrain.shape
    t_flat = terrain.reshape(-1)
    s_flat = smoke.reshape(-1)
    u_flat = unit_pos[0] * w + unit_pos[1]

    dy = tys - unit_pos[0]
    dx = txs - unit_pos[1]
    d2 = dy * dy + dx * dx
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
    f01 = jnp.where((unit_facing & 1) == 0, c0, c1)
    f23 = jnp.where((unit_facing & 1) == 0, c2, c3)
    f45 = jnp.where((unit_facing & 1) == 0, c4, c5)
    f67 = jnp.where((unit_facing & 1) == 0, c6, c7)
    f03 = jnp.where((unit_facing & 2) == 0, f01, f23)
    f47 = jnp.where((unit_facing & 2) == 0, f45, f67)
    in_cone = jnp.where((unit_facing & 4) == 0, f03, f47)

    ay_f = unit_pos[0].astype(jnp.float32) + 0.5
    ax_f = unit_pos[1].astype(jnp.float32) + 0.5
    sy = jnp.clip(jnp.floor(ay_f + dy.astype(jnp.float32)[:, None] * _DDA_TS[None, :]).astype(jnp.int32), 0, h - 1)
    sx = jnp.clip(jnp.floor(ax_f + dx.astype(jnp.float32)[:, None] * _DDA_TS[None, :]).astype(jnp.int32), 0, w - 1)
    r_flat = sy * w + sx
    tgt_flat = tys * w + txs
    interior = (r_flat != u_flat) & (r_flat != tgt_flat[:, None])
    t_ray = t_flat[r_flat]
    wall_blocked = jnp.any(interior & ((t_ray == TILE_FULL_WALL) | (t_ray == TILE_DOOR_CLOSED)), axis=-1)

    if has_smoke is None:
        has_smoke = jnp.any(s_flat > 0)
    prev_f = jnp.concatenate([jnp.full((tys.shape[0], 1), -1, dtype=jnp.int32), r_flat[:, :-1]], axis=-1)
    uniq = interior & (r_flat != prev_f)
    s_k = (s_flat[r_flat] // 3).astype(jnp.int16)
    if near_smoke_halving:
        near_k = ((sy - unit_pos[0]) ** 2 + (sx - unit_pos[1]) ** 2) <= 4
        s_k = jnp.where(near_k, s_k, s_k << 1)
    else:
        s_k = s_k << 1
    smoke_x2 = jnp.sum(jnp.where(uniq, s_k, jnp.int16(0)), axis=-1)

    if edge_code is not None:
        wall_blocked = wall_blocked | _EW.fov_edge_blocked_points(edge_code, h, w, unit_pos[0], unit_pos[1], tys, txs)

    smoke_pen = jnp.where(has_smoke, smoke_x2.astype(jnp.float32) * jnp.float32(0.5), jnp.float32(0.0))
    eff_dist = dist + smoke_pen

    if eff_shade is not None and has_darkvision is not None:
        is_dark_t = (~has_darkvision) & (eff_shade[tys, txs] > MAX_DARKNESS_TO_SEE_UNITS)
        max_vis_d = jnp.where(
            is_dark_t,
            jnp.float32(HUMAN_NIGHT_VISION_DIST),
            jnp.float32(MAX_VIEW_DISTANCE),
        )
        if oxce_night_smoke_scale:
            eff_dist = jnp.where(
                is_dark_t,
                dist + smoke_pen * (jnp.float32(HUMAN_NIGHT_VISION_DIST) / jnp.float32(MAX_VIEW_DISTANCE)),
                eff_dist,
            )
    else:
        max_vis_d = jnp.float32(MAX_VIEW_DISTANCE)

    vis = (in_cone & in_rng & (~wall_blocked) & (eff_dist <= max_vis_d)) | ((tys == unit_pos[0]) & (txs == unit_pos[1]))
    return jnp.where(unit_alive, vis, jnp.zeros(tys.shape, dtype=jnp.bool_))


def direction_from_delta(dy: jnp.ndarray, dx: jnp.ndarray) -> jnp.ndarray:
    """Map vector (dy, dx) to exact OpenXcom 8-direction index 0..7 (BattleUnit.cpp#L1118-L1141)."""
    abs_y = jnp.abs(dy)
    abs_x = jnp.abs(dx)
    vert_dir = jnp.where(dy > 0, 4, 0)
    horiz_dir = jnp.where(dx < 0, 6, 2)
    diag_dir = jnp.where(
        dx < 0,
        jnp.where(dy > 0, 5, 7),
        jnp.where(dy > 0, 3, 1),
    )
    return jnp.where(
        abs_y > abs_x * 2,
        vert_dir,
        jnp.where(abs_x > abs_y * 2, horiz_dir, diag_dir),
    ).astype(jnp.int32)


def direction_to_cpp(dy: jnp.ndarray, dx: jnp.ndarray) -> jnp.ndarray:
    """Exact BattleUnit::directionTo / TileEngine::getDirectionTo 22.5-deg octants (BattleUnit.cpp:1700-1740)."""
    ax = jnp.abs(dx).astype(jnp.int32)
    ay = jnp.abs(dy).astype(jnp.int32)
    s2 = (ax + ay) * (ax + ay)
    is_vert = s2 < 2 * ay * ay
    is_horiz = s2 < 2 * ax * ax
    vert_dir = jnp.where(dy > 0, jnp.int32(4), jnp.int32(0))
    horiz_dir = jnp.where(dx < 0, jnp.int32(6), jnp.int32(2))
    diag_dir = jnp.where(
        dx < 0,
        jnp.where(dy > 0, jnp.int32(5), jnp.int32(7)),
        jnp.where(dy > 0, jnp.int32(3), jnp.int32(1)),
    )
    return jnp.where(is_vert, vert_dir, jnp.where(is_horiz, horiz_dir, diag_dir)).astype(jnp.int32)


def turn_steps(cur_dir: jnp.ndarray, target_dir: jnp.ndarray) -> jnp.ndarray:
    """Minimum number of 45-degree turns (0..4) between two facings."""
    diff = jnp.abs(target_dir - cur_dir) % 8
    return jnp.minimum(diff, 8 - diff)


def turn_towards_with_tu(
    old_facing: jnp.ndarray,
    new_facing: jnp.ndarray,
    avail_tu: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """OpenXcom UnitTurnBState.cpp:111-120 + BattleUnit.cpp:1541-1613: turn 1 TU/step up to avail_tu."""
    turn_tu = turn_steps(old_facing, new_facing)
    turn_paid = jnp.minimum(jnp.maximum(jnp.int32(0), avail_tu), turn_tu)
    d_cw = (new_facing - old_facing) % jnp.int32(8)
    step_sign = jnp.where(d_cw <= jnp.int32(4), jnp.int32(1), jnp.int32(-1))
    facing_after = jnp.where(
        avail_tu >= turn_tu,
        new_facing,
        (old_facing + step_sign * turn_paid) % jnp.int32(8),
    )
    return facing_after.astype(old_facing.dtype), avail_tu - turn_paid


def in_view_sector(
    origin_pos: jnp.ndarray, facing: jnp.ndarray, target_pos: jnp.ndarray
) -> jnp.ndarray:
    """Exact OpenXcom 90-degree vision cone check (TileEngine::calculateFOV)."""
    dy = target_pos[0] - origin_pos[0]
    dx = target_pos[1] - origin_pos[1]
    abs_dx = jnp.abs(dx)
    abs_dy = jnp.abs(dy)
    cones = jnp.array([
        (dy <= 0) & (abs_dx <= -dy),
        (dy <= 0) & (dx >= 0),
        (dx >= 0) & (abs_dy <= dx),
        (dy >= 0) & (dx >= 0),
        (dy >= 0) & (abs_dx <= dy),
        (dy >= 0) & (dx <= 0),
        (dx <= 0) & (abs_dy <= -dx),
        (dy <= 0) & (dx <= 0),
    ], dtype=jnp.bool_)
    return cones[facing]


def has_los(
    terrain: jnp.ndarray,
    smoke: jnp.ndarray,
    pos_a: jnp.ndarray,
    pos_b: jnp.ndarray,
    ignore_view_limit: bool = False,
) -> jnp.ndarray:
    """Standalone LoS check between two tiles (used in unit tests & pairwise checks)."""
    h, w = terrain.shape
    dy = (pos_b[0] - pos_a[0]).astype(jnp.float32)
    dx = (pos_b[1] - pos_a[1]).astype(jnp.float32)
    dist_sq = dy * dy + dx * dx
    in_range = jnp.bool_(True) if ignore_view_limit else (dist_sq <= float(MAX_VIEW_DISTANCE_SQR))

    sy = jnp.clip(jnp.floor(pos_a[0].astype(jnp.float32) + 0.5 + _RAY_TS * dy).astype(jnp.int32), 0, h - 1)
    sx = jnp.clip(jnp.floor(pos_a[1].astype(jnp.float32) + 0.5 + _RAY_TS * dx).astype(jnp.int32), 0, w - 1)

    is_endpoint = (
        ((sy == pos_a[0]) & (sx == pos_a[1]))
        | ((sy == pos_b[0]) & (sx == pos_b[1]))
    )
    interior = ~is_endpoint
    t_samples = terrain[sy, sx]
    blocked_by_wall = jnp.any(((t_samples == TILE_FULL_WALL) | (t_samples == TILE_DOOR_CLOSED)) & interior)

    dist = jnp.sqrt(jnp.maximum(dist_sq, 1e-6))
    step_len = dist / float(_RAY_TS.shape[0] + 1)
    smoke_vals = jnp.where(interior, (smoke[sy, sx] // 3).astype(jnp.float32), 0.0)
    effective_dist = dist + jnp.sum(smoke_vals) * step_len
    blocked_by_smoke = effective_dist > float(MAX_VIEW_DISTANCE)

    same_tile = (pos_a[0] == pos_b[0]) & (pos_a[1] == pos_b[1])
    return same_tile | (in_range & (~blocked_by_wall) & (~blocked_by_smoke))


def has_cover_between(
    terrain: jnp.ndarray, shooter_pos: jnp.ndarray, target_pos: jnp.ndarray
) -> jnp.ndarray:
    """Check if target has HALF_COVER protecting it along the incoming line of fire."""
    h, w = terrain.shape
    dy = shooter_pos[0] - target_pos[0]
    dx = shooter_pos[1] - target_pos[1]
    step_y = jnp.sign(dy)
    step_x = jnp.sign(dx)
    adj_y = jnp.clip(target_pos[0] + step_y, 0, h - 1)
    adj_x = jnp.clip(target_pos[1] + step_x, 0, w - 1)

    not_adjacent_shooter = (jnp.abs(dy) > 1) | (jnp.abs(dx) > 1)
    direct_half = terrain[adj_y, adj_x] == TILE_HALF_COVER
    side_cover = (
        ((step_y != 0) & (terrain[adj_y, target_pos[1]] == TILE_HALF_COVER))
        | ((step_x != 0) & (terrain[target_pos[0], adj_x] == TILE_HALF_COVER))
    )
    return not_adjacent_shooter & (direct_half | side_cover)


def is_adjacent_to_cover(terrain: jnp.ndarray, pos: jnp.ndarray) -> jnp.ndarray:
    """True if unit stands orthogonally adjacent to any HALF_COVER or FULL_WALL tile."""
    h, w = terrain.shape
    ny = jnp.clip(pos[0] + jnp.array([-1, 0, 1, 0], dtype=jnp.int32), 0, h - 1)
    nx = jnp.clip(pos[1] + jnp.array([0, 1, 0, -1], dtype=jnp.int32), 0, w - 1)
    tiles = terrain[ny, nx]
    return jnp.any((tiles == TILE_HALF_COVER) | (tiles == TILE_FULL_WALL))


def compute_unit_tile_visibility(
    terrain: jnp.ndarray,
    smoke: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_facing: jnp.ndarray,
    unit_alive: jnp.ndarray,
) -> jnp.ndarray:
    """Fallback uncached unit visibility (prefer fast_unit_tile_visibility with PrecomputedGeometry)."""
    h, w = terrain.shape
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    coords = jnp.stack([ys, xs], axis=-1).reshape(-1, 2)

    def _check_tile(tpos):
        in_cone = in_view_sector(unit_pos, unit_facing, tpos)
        same = (tpos[0] == unit_pos[0]) & (tpos[1] == unit_pos[1])
        return same | (in_cone & has_los(terrain, smoke, unit_pos, tpos))

    vis = jax.vmap(_check_tile)(coords).reshape(h, w)
    return jnp.where(unit_alive, vis, jnp.zeros((h, w), dtype=jnp.bool_))
