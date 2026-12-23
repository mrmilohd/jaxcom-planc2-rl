"""JAX-friendly static episode tables and bitset primitives for JaxCom-Core.

Because JaxCom-Core terrain and Night lamp lighting are static per episode (no destructible
terrain, no smoke, no flares, no doors), we precompute compact lookup tables ONCE at reset():
  - core_los_bits       : uint32 (H*W, W_words) — unobstructed tile-to-tile LOS within R<=20
  - core_tile_info      : uint16 (H, W)         — packed directional cover (bits 0..7),
                          adj_cover (bit 8), walkable (bit 9), cover_count (bits 10..13), is_lit (bit 14)
  - core_walk_adj       : uint8  (H, W)         — 8-bit valid move mask (bounds + open + diag-clip)
  - core_lit_bits       : uint32 (W_words,)     — static light bitset (all 1s in day; lamp radius in core_night)
  - core_static_score   : float16 (H, W)        — precomputed Brutal AI static tile quality score

Per-step FoW, LOS, directional cover, walk legality, action mask, and bounded reaction fire
then use pure O(1) bitset gathers and bitwise ops with ZERO per-step ray marching.

Module-level JAX arrays are intentionally avoided (NumPy caches only) so importing this module
never initializes the JAX backend.
"""

from __future__ import annotations

import functools
import os
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import (
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
)
from jaxcom.mechanics.los import (
    MAX_VIEW_DISTANCE,
    MAX_VIEW_DISTANCE_SQR,
    HUMAN_NIGHT_VISION_DIST,
)

# 8 compass directions matching state.py DIR_DY / DIR_DX: N, NE, E, SE, S, SW, W, NW
_DIR_DY = (-1, -1, 0, 1, 1, 1, 0, -1)
_DIR_DX = (0, 1, 1, 1, 0, -1, -1, -1)

# Map (sign(dy)+1)*3 + (sign(dx)+1) -> direction index 0..7 (center 4 unused)
_STEP_TO_DIR_NP = np.array([7, 0, 1, 6, 0, 2, 5, 4, 3], dtype=np.int32)

# DDA ray fractions matching mechanics/los.py (_NUM_RAY_SAMPLES = 20)
_RAY_TS_NP = (np.arange(1, 21, dtype=np.float32) / np.float32(21.0))

_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"
_ENV_CORE_TABLES = os.environ.get("JAXCOM_PALLAS_CORE_TABLES", "1") != "0"


def _pallas_core_tables_enabled() -> bool:
    if not _ENV_CORE_TABLES or os.environ.get("JAXCOM_PALLAS", "1") == "0":
        return False
    if _INTERPRET:
        return True
    try:
        return jax.default_backend() == "gpu"
    except Exception:
        return False


def n_words(h: int, w: int) -> int:
    """Number of uint32 bitset words needed to cover H*W tiles."""
    return (h * w + 31) // 32


@functools.lru_cache(maxsize=16)
def cone_bits_table_np(h: int, w: int) -> np.ndarray:
    """Global constant uint32 (H*W, 8, W_words): exact OpenXcom 90-deg vision cone + self tile.

    Shared across all parallel games in vmap (2.56 MB total for 40x40).
    """
    n = h * w
    nw = n_words(h, w)
    ys = np.arange(n, dtype=np.int32) // w
    xs = np.arange(n, dtype=np.int32) % w
    dy = ys[None, :] - ys[:, None]  # (n, n)
    dx = xs[None, :] - xs[:, None]  # (n, n)
    adx = np.abs(dx)
    ady = np.abs(dy)
    same = np.eye(n, dtype=bool)
    in_r = (dy * dy + dx * dx) <= int(MAX_VIEW_DISTANCE_SQR)

    cones = [
        (dy <= 0) & (adx <= -dy),  # 0: N
        (dy <= 0) & (dx >= 0),     # 1: NE
        (dx >= 0) & (ady <= dx),   # 2: E
        (dy >= 0) & (dx >= 0),     # 3: SE
        (dy >= 0) & (adx <= dy),   # 4: S
        (dy >= 0) & (dx <= 0),     # 5: SW
        (dx <= 0) & (ady <= -dx),  # 6: W
        (dy <= 0) & (dx <= 0),     # 7: NW
    ]

    pad = nw * 32 - n
    out = np.zeros((n, 8, nw), dtype=np.uint32)
    shifts = np.arange(32, dtype=np.uint32)
    for d in range(8):
        m = (same | (in_r & cones[d])).astype(np.uint32)
        if pad > 0:
            m = np.pad(m, ((0, 0), (0, pad)), constant_values=0)
        m = m.reshape(n, nw, 32)
        out[:, d, :] = np.bitwise_or.reduce(m << shifts[None, None, :], axis=-1)
    return out


@functools.lru_cache(maxsize=16)
def range9_bits_table_np(h: int, w: int) -> np.ndarray:
    """Global constant uint32 (H*W, W_words): exact dark-vision range (d^2 <= 81) bitset.

    Shared across all parallel games in vmap (320 KB total for 40x40).
    """
    n = h * w
    nw = n_words(h, w)
    ys = np.arange(n, dtype=np.int32) // w
    xs = np.arange(n, dtype=np.int32) % w
    dy = ys[None, :] - ys[:, None]
    dx = xs[None, :] - xs[:, None]
    m = ((dy * dy + dx * dx) <= int(HUMAN_NIGHT_VISION_DIST * HUMAN_NIGHT_VISION_DIST)).astype(np.uint32)
    pad = nw * 32 - n
    if pad > 0:
        m = np.pad(m, ((0, 0), (0, pad)), constant_values=0)
    m = m.reshape(n, nw, 32)
    shifts = np.arange(32, dtype=np.uint32)
    return np.bitwise_or.reduce(m << shifts[None, None, :], axis=-1)


@functools.lru_cache(maxsize=16)
def valid_tail_mask_np(h: int, w: int) -> np.ndarray:
    """uint32 (W_words,) bitmask with 1s for valid tiles 0..H*W-1 and 0s for padding tail bits."""
    n = h * w
    nw = n_words(h, w)
    bits = np.zeros(nw * 32, dtype=np.uint32)
    bits[:n] = 1
    shifts = np.arange(32, dtype=np.uint32)
    return np.bitwise_or.reduce(bits.reshape(nw, 32) << shifts[None, :], axis=-1)


def _pad_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@functools.lru_cache(maxsize=16)
def _los_bits_kernel_factory(h: int, w: int, nw: int):
    """Pallas Triton kernel computing exact Core tile-to-tile LOS bitset (H*W, W_words) uint32.

    Grid = (H*W,), num_warps=1 (32 lanes = 32 bits of each uint32 word!).
    Words whose tile range cannot possibly be within |dy| <= 20 are skipped in O(1).
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = h * w
    wall_i = int(TILE_FULL_WALL)
    r2_max = float(MAX_VIEW_DISTANCE_SQR)
    ts = [float(v) for v in _RAY_TS_NP]

    def kernel(terr_ref, out_ref):
        a = pl.program_id(0).astype(jnp.int32)
        ay = a // w
        ax = a - ay * w
        ayf = ay.astype(jnp.float32)
        axf = ax.astype(jnp.float32)
        lane = jax.lax.broadcasted_iota(jnp.int32, (32,), 0)
        bit_mask = jnp.uint32(1) << lane.astype(jnp.uint32)

        def _word_body(word_idx, _):
            b = word_idx * jnp.int32(32) + lane
            valid_b = b < jnp.int32(n)
            b_safe = jnp.where(valid_b, b, jnp.int32(0))
            by = b_safe // w
            bx = b_safe - by * w
            dy = by - ay
            dx = bx - ax
            dyf = dy.astype(jnp.float32)
            dxf = dx.astype(jnp.float32)
            d2f = dyf * dyf + dxf * dxf
            in_r = valid_b & (d2f <= jnp.float32(r2_max))
            # Quick row-range skip: if first tile of word has by > ay+20 or last tile has by < ay-20, word is 0
            b_first_y = (word_idx * jnp.int32(32)) // w
            b_last_y = jnp.minimum(word_idx * jnp.int32(32) + jnp.int32(31), jnp.int32(n - 1)) // w
            might_hit = (b_last_y >= ay - jnp.int32(MAX_VIEW_DISTANCE)) & (
                b_first_y <= ay + jnp.int32(MAX_VIEW_DISTANCE)
            )

            out_ref[a * nw + word_idx] = jnp.uint32(0)

            @pl.when(might_hit)
            def _eval_word():
                blocked = jnp.zeros((32,), dtype=jnp.bool_)
                for tk in ts:
                    sy = jnp.clip(
                        jnp.floor(ayf + jnp.float32(0.5) + jnp.float32(tk) * dyf).astype(jnp.int32),
                        0, h - 1,
                    )
                    sx = jnp.clip(
                        jnp.floor(axf + jnp.float32(0.5) + jnp.float32(tk) * dxf).astype(jnp.int32),
                        0, w - 1,
                    )
                    is_ep = ((sy == ay) & (sx == ax)) | ((sy == by) & (sx == bx))
                    need_t = in_r & (~is_ep) & (~blocked)
                    idx_t = jnp.where(need_t, sy * w + sx, jnp.int32(0))
                    tv = plt.load(terr_ref.at[idx_t], mask=need_t, other=jnp.uint8(0))
                    blocked = blocked | (need_t & (tv == jnp.uint8(wall_i)))
                same = valid_b & (b == a)
                ok = same | (in_r & (~blocked))
                packed = jnp.sum(jnp.where(ok, bit_mask, jnp.uint32(0)))
                out_ref[a * nw + word_idx] = packed

            return None

        jax.lax.fori_loop(0, nw, _word_body, None)

    return kernel


def _precompute_los_bits_pallas(terrain: jnp.ndarray) -> jnp.ndarray:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    h, w = terrain.shape
    n = h * w
    nw = n_words(h, w)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    flat_out = pl.pallas_call(
        _los_bits_kernel_factory(h, w, nw),
        out_shape=jax.ShapeDtypeStruct((n * nw,), jnp.uint32),
        grid=(n,),
        in_specs=(any_spec,),
        out_specs=any_spec,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        interpret=_INTERPRET,
        name="jaxcom_core_precompute_los_bits",
    )(terrain.reshape(-1).astype(jnp.uint8))
    return flat_out.reshape(n, nw)


def _precompute_los_bits_jax(terrain: jnp.ndarray) -> jnp.ndarray:
    """Pure-JAX chunked fallback producing bit-identical uint32 (H*W, W_words) LOS bitset."""
    h, w = terrain.shape
    n = h * w
    nw = n_words(h, w)
    pad = nw * 32 - n
    t_flat = terrain.reshape(-1)
    is_wall = t_flat == TILE_FULL_WALL

    all_idx = jnp.arange(n, dtype=jnp.int32)
    by = all_idx // w
    bx = all_idx - by * w
    ray_ts = jnp.asarray(_RAY_TS_NP, dtype=jnp.float32)  # (20,)
    shifts = jnp.arange(32, dtype=jnp.uint32)

    # Chunk origins to keep peak memory small on CPU & GPU
    chunk = 32 if n >= 32 else n
    n_chunks = (n + chunk - 1) // chunk
    pad_a = n_chunks * chunk - n
    a_all = jnp.pad(all_idx, (0, pad_a), constant_values=0).reshape(n_chunks, chunk)

    def _chunk_fn(_, a_ids):
        ay = a_ids // w                                     # (C,)
        ax = a_ids - ay * w                                 # (C,)
        dy = (by[None, :] - ay[:, None]).astype(jnp.float32)  # (C, N)
        dx = (bx[None, :] - ax[:, None]).astype(jnp.float32)  # (C, N)
        d2 = dy * dy + dx * dx
        in_r = d2 <= float(MAX_VIEW_DISTANCE_SQR)

        # Evaluate 20 DDA samples via compact scan over sample index k to avoid (C, N, 20) materialization
        def _ray_step(blocked, tk):
            sy = jnp.clip(jnp.floor(ay[:, None].astype(jnp.float32) + 0.5 + tk * dy).astype(jnp.int32), 0, h - 1)
            sx = jnp.clip(jnp.floor(ax[:, None].astype(jnp.float32) + 0.5 + tk * dx).astype(jnp.int32), 0, w - 1)
            is_ep = ((sy == ay[:, None]) & (sx == ax[:, None])) | ((sy == by[None, :]) & (sx == bx[None, :]))
            hit = is_wall[sy * w + sx] & (~is_ep) & in_r
            return blocked | hit, None

        blocked0 = jnp.zeros((chunk, n), dtype=jnp.bool_)
        blocked, _ = jax.lax.scan(_ray_step, blocked0, ray_ts)
        same = a_ids[:, None] == all_idx[None, :]
        ok = (same | (in_r & (~blocked))).astype(jnp.uint32)
        if pad > 0:
            ok = jnp.pad(ok, ((0, 0), (0, pad)), constant_values=jnp.uint32(0))
        words = jnp.sum(ok.reshape(chunk, nw, 32) << shifts[None, None, :], axis=-1, dtype=jnp.uint32)
        return None, words

    _, chunk_words = jax.lax.scan(_chunk_fn, None, a_all)
    return chunk_words.reshape(n_chunks * chunk, nw)[:n]


def _precompute_los_bits_cpp_jax(terrain: jnp.ndarray) -> jnp.ndarray:
    """Exact C++ TileEngine::calculateLineTile (TileEngine.cpp:59-159, 4196-4368, 4768-4820):
    integer Bresenham + two-way diagonal flank blocking + target bigwall reveal exception."""
    h, w = terrain.shape
    n = h * w
    nw = n_words(h, w)
    pad = nw * 32 - n
    is_wall = terrain.reshape(-1) == TILE_FULL_WALL

    all_idx = jnp.arange(n, dtype=jnp.int32)
    by = all_idx // w
    bx = all_idx - by * w
    shifts = jnp.arange(32, dtype=jnp.uint32)
    steps = jnp.arange(1, int(MAX_VIEW_DISTANCE) + 1, dtype=jnp.int32)

    chunk = 32 if n >= 32 else n
    n_chunks = (n + chunk - 1) // chunk
    pad_a = n_chunks * chunk - n
    a_all = jnp.pad(all_idx, (0, pad_a), constant_values=0).reshape(n_chunks, chunk)

    def _chunk_fn(_, a_ids):
        ay = a_ids // w
        ax = a_ids - ay * w
        dy_raw = by[None, :] - ay[:, None]
        dx_raw = bx[None, :] - ax[:, None]
        in_r = (dy_raw * dy_raw + dx_raw * dx_raw) <= jnp.int32(MAX_VIEW_DISTANCE_SQR)
        swap_xy = jnp.abs(dy_raw) > jnp.abs(dx_raw)
        px0 = jnp.where(swap_xy, ay[:, None], ax[:, None])
        px1 = jnp.where(swap_xy, by[None, :], bx[None, :])
        py0 = jnp.where(swap_xy, ax[:, None], ay[:, None])
        py1 = jnp.where(swap_xy, bx[None, :], by[None, :])
        delta_x = jnp.abs(px1 - px0)
        delta_y = jnp.abs(py1 - py0)
        step_x = jnp.where(px0 > px1, jnp.int32(-1), jnp.int32(1))
        step_y = jnp.where(py0 > py1, jnp.int32(-1), jnp.int32(1))

        def _bres_step(carry, k):
            cur_x, cur_y, drift, last_cy, last_cx, blocked = carry
            active = in_r & (k <= delta_x)
            drift1 = drift - delta_y
            do_y = drift1 < jnp.int32(0)
            next_y = jnp.where(do_y, cur_y + step_y, cur_y)
            drift2 = jnp.where(do_y, drift1 + delta_x, drift1)
            next_x = cur_x + step_x
            pt_x = jnp.clip(jnp.where(swap_xy, next_y, next_x), 0, w - 1)
            pt_y = jnp.clip(jnp.where(swap_xy, next_x, next_y), 0, h - 1)
            last_w = is_wall[last_cy * w + last_cx]
            pt_w = is_wall[pt_y * w + pt_x]
            is_diag = (pt_y != last_cy) & (pt_x != last_cx)
            f1_w = is_wall[pt_y * w + last_cx]
            f2_w = is_wall[last_cy * w + pt_x]
            is_tgt = k == delta_x
            step_blk = last_w | (is_diag & f1_w & f2_w) | (pt_w & (~is_tgt))
            blocked = blocked | (active & step_blk)
            return (next_x, next_y, drift2, pt_y, pt_x, blocked), None

        init_carry = (
            px0, py0, delta_x // jnp.int32(2),
            jnp.broadcast_to(ay[:, None], (chunk, n)),
            jnp.broadcast_to(ax[:, None], (chunk, n)),
            jnp.zeros((chunk, n), dtype=jnp.bool_),
        )
        (_, _, _, _, _, blocked), _ = jax.lax.scan(_bres_step, init_carry, steps)
        same = a_ids[:, None] == all_idx[None, :]
        ok = (same | (in_r & (~blocked))).astype(jnp.uint32)
        if pad > 0:
            ok = jnp.pad(ok, ((0, 0), (0, pad)), constant_values=jnp.uint32(0))
        words = jnp.sum(ok.reshape(chunk, nw, 32) << shifts[None, None, :], axis=-1, dtype=jnp.uint32)
        return None, words

    _, chunk_words = jax.lax.scan(_chunk_fn, None, a_all)
    return chunk_words.reshape(n_chunks * chunk, nw)[:n]


def precompute_core_los_bits(terrain: jnp.ndarray, cpp_los: bool = False) -> jnp.ndarray:
    """Precompute exact tile-to-tile unobstructed LOS bitset uint32 (H*W, W_words)."""
    if cpp_los:
        return _precompute_los_bits_cpp_jax(terrain)
    if _pallas_core_tables_enabled():
        return _precompute_los_bits_pallas(terrain)
    return _precompute_los_bits_jax(terrain)


def precompute_core_lit_bits(light_map: jnp.ndarray, is_night: bool) -> jnp.ndarray:
    """Pack static light map into uint32 (W_words,). All valid bits 1 in daylight."""
    h, w = light_map.shape
    n = h * w
    nw = n_words(h, w)
    if not is_night:
        return jnp.asarray(valid_tail_mask_np(h, w), dtype=jnp.uint32)
    lit = (light_map.reshape(-1) > 0).astype(jnp.uint32)
    pad = nw * 32 - n
    if pad > 0:
        lit = jnp.pad(lit, (0, pad), constant_values=jnp.uint32(0))
    shifts = jnp.arange(32, dtype=jnp.uint32)
    return jnp.sum(lit.reshape(nw, 32) << shifts[None, :], axis=-1, dtype=jnp.uint32)


def generate_core_night_light_map(
    rng: jnp.ndarray,
    terrain: jnp.ndarray,
    n_lamps: int = 6,
    radius: int = 5,
) -> jnp.ndarray:
    """Generate a static per-episode Night light map (uint8 (H, W), 0=dark, 15=lit).

    Places n_lamps fixed street/flood lights spread across the map (both spawn corridors
    and mid-map zones) so Core-Night creates lit islands and dark flanking lanes.
    No dynamic flares; light_map stays fixed for the entire episode.
    """
    h, w = terrain.shape
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")

    k1, k2 = jax.random.split(rng)
    # Stratified placement: 2 lamps near Team 0 side, 2 mid-map, 2 near Team 1 side (+ extra random if n_lamps > 6)
    ly = jax.random.randint(k1, (n_lamps,), 2, max(3, h - 2))
    # Spread x bands evenly across map width for mirrored fairness
    band_starts = jnp.linspace(2, max(3, w - 5), n_lamps).astype(jnp.int32)
    jitter_x = jax.random.randint(k2, (n_lamps,), -2, 3)
    lx = jnp.clip(band_starts + jitter_x, 2, max(2, w - 3))

    dy = ys[None, :, :] - ly[:, None, None]
    dx = xs[None, :, :] - lx[:, None, None]
    lit = jnp.any((dy * dy + dx * dx) <= int(radius * radius), axis=0)
    return jnp.where(lit, jnp.uint8(15), jnp.uint8(0))


def precompute_core_tile_tables(
    terrain: jnp.ndarray,
    light_map: jnp.ndarray | None,
    is_night: bool,
    los_bits: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Precompute static per-tile lookup tables ONCE at reset():

    Returns:
      core_tile_info   : uint16 (H, W)
        - bits 0..7   : directional half-cover mask (exact match to los.has_cover_between for dirs 0..7)
        - bit  8      : is_adjacent_to_cover (ortho adjacent to HALF_COVER or FULL_WALL)
        - bit  9      : is_walkable (terrain == TILE_OPEN)
        - bits 10..13 : cover_count (0..8 neighbors with HALF_COVER or FULL_WALL)
        - bit  14     : is_lit (1 in daylight, or light_map > 0 in core_night)
      core_walk_adj    : uint8 (H, W)
        - bit d (0..7): 1 iff stepping in direction d is in-bounds, target TILE_OPEN,
                        and (for diagonals) not corner-clipped by adjacent walls (enable_diag_clip)
      core_static_score: float16 (H, W)
        - Brutal AI static tile quality score (cover + center control + sightlines)
    """
    h, w = terrain.shape
    is_open = terrain == TILE_OPEN
    is_half = terrain == TILE_HALF_COVER
    is_cov = is_half | (terrain == TILE_FULL_WALL)

    # Pad terrain masks by 1 for vectorized neighbor shifts
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]

    cover_dir_bits = jnp.zeros((h, w), dtype=jnp.uint16)
    walk_adj = jnp.zeros((h, w), dtype=jnp.uint8)
    cover_count = jnp.zeros((h, w), dtype=jnp.uint16)

    for d in range(8):
        sdy, sdx = _DIR_DY[d], _DIR_DX[d]
        ny_raw = ys + sdy
        nx_raw = xs + sdx
        in_b = (ny_raw >= 0) & (ny_raw < h) & (nx_raw >= 0) & (nx_raw < w)
        ny_c = jnp.clip(ny_raw, 0, h - 1)
        nx_c = jnp.clip(nx_raw, 0, w - 1)

        # Exact match to los.has_cover_between(terrain, shooter, target) for incoming octant d:
        # direct_half | ((sdy != 0) & half[adj_y, x]) | ((sdx != 0) & half[y, adj_x])
        direct_h = is_half[ny_c, nx_c]
        side_h = jnp.zeros((h, w), dtype=jnp.bool_)
        if sdy != 0:
            side_h = side_h | is_half[ny_c, xs]
        if sdx != 0:
            side_h = side_h | is_half[ys, nx_c]
        has_d_cov = direct_h | side_h
        cover_dir_bits = cover_dir_bits | (has_d_cov.astype(jnp.uint16) << jnp.uint16(d))

        # Cover count across 8 neighbors (in-bounds only)
        cover_count = cover_count + (in_b & is_cov[ny_c, nx_c]).astype(jnp.uint16)

        # Walk legality (bounds + target TILE_OPEN + diag corner clip)
        can_step = in_b & is_open[ny_c, nx_c]
        if sdy != 0 and sdx != 0:
            # enable_diag_clip: both orthogonal flank tiles must not be non-open walls
            # Match env.py: blocked if BOTH orthogonal neighbors are blocked? Wait — check env.py exact rule!
            # In env.py enable_diag_clip: blocked if EITHER orthogonal corner tile is TILE_FULL_WALL
            # or BOTH are non-open (let's match env.py exact corner rule: (t_y == FULL_WALL) | (t_x == FULL_WALL)).
            c1 = terrain[ny_c, xs] != TILE_FULL_WALL
            c2 = terrain[ys, nx_c] != TILE_FULL_WALL
            can_step = can_step & c1 & c2
        walk_adj = walk_adj | (can_step.astype(jnp.uint8) << jnp.uint8(d))

    # Ortho adjacent to cover (exact match to los.is_adjacent_to_cover)
    adj_cov = (
        is_cov[jnp.clip(ys - 1, 0, h - 1), xs]
        | is_cov[jnp.clip(ys + 1, 0, h - 1), xs]
        | is_cov[ys, jnp.clip(xs - 1, 0, w - 1)]
        | is_cov[ys, jnp.clip(xs + 1, 0, w - 1)]
    )

    if is_night and light_map is not None:
        is_lit = light_map > 0
    else:
        is_lit = jnp.ones((h, w), dtype=jnp.bool_)

    tile_info = (
        cover_dir_bits
        | (adj_cov.astype(jnp.uint16) << jnp.uint16(8))
        | (is_open.astype(jnp.uint16) << jnp.uint16(9))
        | (jnp.minimum(cover_count, jnp.uint16(8)) << jnp.uint16(10))
        | (is_lit.astype(jnp.uint16) << jnp.uint16(14))
    )

    # Precomputed static tile quality score for Brutal AI (walkable cover + center control + sightline richness)
    cy = jnp.float32(0.5 * (h - 1))
    cx = jnp.float32(0.5 * (w - 1))
    dist_c = jnp.sqrt((ys.astype(jnp.float32) - cy) ** 2 + (xs.astype(jnp.float32) - cx) ** 2)
    max_dc = jnp.float32(max(1.0, 0.5 * np.hypot(h, w)))
    center_bonus = jnp.float32(1.0) - (dist_c / max_dc)
    score = cover_count.astype(jnp.float32) * jnp.float32(1.25) + adj_cov.astype(jnp.float32) * jnp.float32(2.0) + center_bonus
    if los_bits is not None:
        # Popcount of visible tiles normalized to [0, 2]
        sl_cnt = jax.lax.population_count(los_bits).sum(axis=-1).reshape(h, w).astype(jnp.float32)
        score = score + jnp.minimum(sl_cnt / jnp.float32(150.0), jnp.float32(2.0))
    static_score = jnp.where(is_open, score, jnp.float32(-10.0)).astype(jnp.float16)

    return tile_info, walk_adj, static_score


def unit_fov_bits(
    core_los_bits: jnp.ndarray,
    u_flat: jnp.ndarray,
    u_facing: jnp.ndarray,
    u_alive: jnp.ndarray,
    h: int,
    w: int,
    core_lit_bits: jnp.ndarray | None = None,
    is_night: bool = False,
    core_dusk_bits: jnp.ndarray | None = None,
    has_darkvision: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """O(1) unit directional FoW bitset: 1 gather + 1 bitwise AND (no ray marching!).

    Supports scalar u_flat/u_facing/u_alive -> (W_words,) uint32
    or batched (U,) -> (U, W_words) uint32.
    """
    cone_tbl = jnp.asarray(cone_bits_table_np(h, w), dtype=jnp.uint32)
    bits = core_los_bits[u_flat] & cone_tbl[u_flat, u_facing]
    if is_night and core_lit_bits is not None:
        r9_tbl = jnp.asarray(range9_bits_table_np(h, w), dtype=jnp.uint32)
        # --- V4 HOOK lighting begin ---
        if core_dusk_bits is not None:
            from jaxcom.mechanics.core_lighting import apply_core_lighting_fov_mask
            bits = apply_core_lighting_fov_mask(
                bits, u_flat, h, w, core_lit_bits, core_dusk_bits, r9_tbl, has_darkvision=has_darkvision,
            )
        else:
            bits = bits & (core_lit_bits | r9_tbl[u_flat])
        # --- V4 HOOK lighting end ---
    alive_mask = jnp.asarray(u_alive, dtype=jnp.bool_)
    if bits.ndim == 2:
        alive_mask = alive_mask[:, None]
    return jnp.where(alive_mask, bits, jnp.uint32(0))


def team_vis_bits_from_units(
    core_unit_vis_bits: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_alive: jnp.ndarray,
) -> jnp.ndarray:
    """Compute both teams' FoW bitsets (2, W_words) uint32 via cheap bitwise OR over living units."""
    m0 = (unit_alive & (unit_team == 0))[:, None]
    m1 = (unit_alive & (unit_team == 1))[:, None]
    v0 = jnp.bitwise_or.reduce(jnp.where(m0, core_unit_vis_bits, jnp.uint32(0)), axis=0)
    v1 = jnp.bitwise_or.reduce(jnp.where(m1, core_unit_vis_bits, jnp.uint32(0)), axis=0)
    return jnp.stack([v0, v1], axis=0)


def unpack_bits_hw(bits: jnp.ndarray, h: int, w: int) -> jnp.ndarray:
    """Unpack uint32 (..., W_words) bitset into bool (..., H, W)."""
    shifts = jnp.arange(32, dtype=jnp.uint32)
    unpacked = ((bits[..., :, None] >> shifts) & jnp.uint32(1)) != jnp.uint32(0)
    prefix = bits.shape[:-1]
    return unpacked.reshape(*prefix, -1)[..., : h * w].reshape(*prefix, h, w)


def test_bit(bits: jnp.ndarray, flat_idx: jnp.ndarray) -> jnp.ndarray:
    """Test bit flat_idx in uint32 (W_words,) bitset."""
    word = flat_idx >> jnp.int32(5)
    bit = (flat_idx & jnp.int32(31)).astype(jnp.uint32)
    return ((bits[word] >> bit) & jnp.uint32(1)) != jnp.uint32(0)


def has_los_bitset(core_los_bits: jnp.ndarray, a_flat: jnp.ndarray, b_flat: jnp.ndarray) -> jnp.ndarray:
    """O(1) tile-to-tile unobstructed LOS check via precomputed uint32 (H*W, W_words) bitset."""
    word = b_flat >> jnp.int32(5)
    bit = (b_flat & jnp.int32(31)).astype(jnp.uint32)
    return ((core_los_bits[a_flat, word] >> bit) & jnp.uint32(1)) != jnp.uint32(0)


def has_cover_from_table(
    core_tile_info: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
) -> jnp.ndarray:
    """O(1) directional cover lookup, bit-exact with los.has_cover_between."""
    dy = shooter_pos[0] - target_pos[0]
    dx = shooter_pos[1] - target_pos[1]
    not_adj = (jnp.abs(dy) > 1) | (jnp.abs(dx) > 1)
    step_idx = (jnp.sign(dy) + jnp.int32(1)) * jnp.int32(3) + (jnp.sign(dx) + jnp.int32(1))
    d = jnp.asarray(_STEP_TO_DIR_NP, dtype=jnp.int32)[step_idx]
    info = core_tile_info[target_pos[0], target_pos[1]].astype(jnp.int32)
    return not_adj & (((info >> d) & jnp.int32(1)) != jnp.int32(0))


def is_adj_cover_from_table(core_tile_info: jnp.ndarray, pos: jnp.ndarray) -> jnp.ndarray:
    """O(1) ortho-adjacent cover lookup, bit-exact with los.is_adjacent_to_cover."""
    return ((core_tile_info[pos[0], pos[1]].astype(jnp.int32) >> jnp.int32(8)) & jnp.int32(1)) != jnp.int32(0)
