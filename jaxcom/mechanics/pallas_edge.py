"""Fused Pallas (Triton backend) GPU kernels for edge_walls.build_code and edge_walls.detonate_edges.

Standalone module (no edits to pallas_kernels.py) for clean 21:00 merges.
- ``build_code_pallas``: computes the (H, W) int32 packed edge-wall code grid in 1 Triton kernel launch
  using compile-time 12-bit integer bitmasks for STOP_LOS / COVER / MOVE (zero LUT gathers, zero intermediate
  shift arrays, zero (4, H, W) side_parts allocations).
- ``detonate_edges_pallas``: executes the 2-pass OpenXcom dieMCD detonation chain for both W and N edges
  and per-block destroyed count in 1 Triton kernel launch (zero shift arrays, zero duplicate ARMOR/DIE gathers).

Bit-exact against ``edge_walls.build_code`` and ``edge_walls.detonate_edges``; enabled on GPU backend when
``JAXCOM_PALLAS != 0`` and ``JAXCOM_PALLAS_EDGE != 0`` (or on CPU in interpret mode via ``JAXCOM_PALLAS_INTERPRET=1``).
"""

from __future__ import annotations

import os

import numpy as np
import jax
import jax.numpy as jnp

_ENV_PALLAS = os.environ.get("JAXCOM_PALLAS", "1") != "0"
_ENV_EDGE = os.environ.get("JAXCOM_PALLAS_EDGE", "1") != "0"
_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"

_BLOCK_T = 128


def pallas_edge_enabled() -> bool:
    """Static (trace-time) switch: Pallas edge kernels on GPU backend (or interpret mode for CPU tests)."""
    if _INTERPRET and _ENV_PALLAS and _ENV_EDGE:
        return True
    if not (_ENV_PALLAS and _ENV_EDGE):
        return False
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # pragma: no cover
        return False


def _tparams(num_warps: int):
    from jax.experimental.pallas import triton as plt
    return plt.CompilerParams(num_warps=num_warps, num_stages=1)


def _pad_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _part_bitmasks():
    from jaxcom.mechanics import edge_walls as EW
    assert EW.N_PARTS <= 31
    stop_los_bits = sum((1 << i) for i, v in enumerate(EW.STOP_LOS_NP) if bool(v))
    cover_bits = sum((1 << i) for i, v in enumerate(EW.COVER_NP) if bool(v))
    move_bits = sum((1 << i) for i, v in enumerate(EW.TU_WALK_NP) if int(v) >= 255)
    return int(stop_los_bits), int(cover_bits), int(move_bits)


def _armor_die_table() -> np.ndarray:
    from jaxcom.mechanics import edge_walls as EW
    tbl = np.zeros((16,), dtype=np.int32)
    for i in range(EW.N_PARTS):
        tbl[i] = int(EW.ARMOR_NP[i]) | (int(EW.DIE_NP[i]) << 8)
    return tbl


def _build_code_kernel_factory(h: int, w: int, stop_los_bits: int, cover_bits: int, move_bits: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt
    from jaxcom.state import TILE_FULL_WALL, TILE_DOOR_CLOSED
    from jaxcom.mechanics.edge_walls import B_SELF, B_LOS, B_NB, B_COV, B_MOVE

    n = h * w
    fw = int(TILE_FULL_WALL)
    dc = int(TILE_DOOR_CLOSED)
    sl_i = int(stop_los_bits)
    cv_i = int(cover_bits)
    mv_i = int(move_bits)

    def kernel(terr_ref, ew_ref, en_ref, out_ref):
        sl_m = jnp.int32(sl_i)
        cv_m = jnp.int32(cv_i)
        mv_m = jnp.int32(mv_i)
        bid = pl.program_id(0)
        t = bid * _BLOCK_T + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK_T,), 0)
        m = t < n
        tc = jnp.minimum(t, n - 1)
        ty = tc // w
        tx = tc - ty * w

        def _is_solid(idx, cond):
            tv = terr_ref[idx].astype(jnp.int32)
            return cond & ((tv == fw) | (tv == dc))

        code = _is_solid(tc, jnp.bool_(True)).astype(jnp.int32) << B_SELF

        has_n = ty > 0
        has_e = tx + 1 < w
        has_s = ty + 1 < h
        has_w = tx > 0

        idx_n = jnp.where(has_n, tc - w, 0)
        idx_e = jnp.where(has_e, tc + 1, 0)
        idx_s = jnp.where(has_s, tc + w, 0)
        idx_w = jnp.where(has_w, tc - 1, 0)

        code = code | (_is_solid(idx_n, has_n).astype(jnp.int32) << (B_NB + 0))
        code = code | (_is_solid(idx_e, has_e).astype(jnp.int32) << (B_NB + 1))
        code = code | (_is_solid(idx_s, has_s).astype(jnp.int32) << (B_NB + 2))
        code = code | (_is_solid(idx_w, has_w).astype(jnp.int32) << (B_NB + 3))

        s0 = en_ref[tc].astype(jnp.int32)
        s1 = jnp.where(has_e, ew_ref[idx_e].astype(jnp.int32), jnp.int32(0))
        s2 = jnp.where(has_s, en_ref[idx_s].astype(jnp.int32), jnp.int32(0))
        s3 = ew_ref[tc].astype(jnp.int32)

        for s, pid in ((0, s0), (1, s1), (2, s2), (3, s3)):
            code = code | (((sl_m >> pid) & 1) << (B_LOS + s))
            code = code | (((cv_m >> pid) & 1) << (B_COV + s))
            code = code | (((mv_m >> pid) & 1) << (B_MOVE + s))

        plt.store(out_ref.at[jnp.where(m, tc, n)], code, mask=m)

    return kernel


def build_code_pallas(terrain: jnp.ndarray, edge_w: jnp.ndarray, edge_n: jnp.ndarray) -> jnp.ndarray:
    """Fused Triton kernel equivalent to ``edge_walls.build_code(terrain, edge_w, edge_n)``."""
    from jax.experimental import pallas as pl

    h, w = terrain.shape
    n = h * w
    n_blocks = (n + _BLOCK_T - 1) // _BLOCK_T
    sl_bits, cv_bits, mv_bits = _part_bitmasks()
    out = pl.pallas_call(
        _build_code_kernel_factory(h, w, sl_bits, cv_bits, mv_bits),
        out_shape=jax.ShapeDtypeStruct((n + 1,), jnp.int32),
        grid=(n_blocks,),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_edge_build_code",
    )(terrain.reshape(-1), edge_w.reshape(-1), edge_n.reshape(-1))
    return out[:n].reshape(h, w)


def _detonate_edges_kernel_factory(h: int, w: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = h * w

    def kernel(ew_ref, en_ref, pm_ref, tbl_ref, ow_ref, on_ref, ocnt_ref):
        bid = pl.program_id(0)
        t = bid * _BLOCK_T + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK_T,), 0)
        m = t < n
        tc = jnp.minimum(t, n - 1)
        ty = tc // w
        tx = tc - ty * w

        p0 = jnp.maximum(pm_ref[tc], jnp.float32(0.0))
        has_w = tx > 0
        has_n = ty > 0
        p_left = jnp.where(has_w, jnp.maximum(pm_ref[jnp.where(has_w, tc - 1, 0)], jnp.float32(0.0)), jnp.float32(0.0))
        p_up = jnp.where(has_n, jnp.maximum(pm_ref[jnp.where(has_n, tc - w, 0)], jnp.float32(0.0)), jnp.float32(0.0))
        p_w = jnp.maximum(p0, p_left)
        p_n = jnp.maximum(p0, p_up)

        def _chain(cur, rem):
            destroyed = jnp.zeros((_BLOCK_T,), jnp.bool_)
            for _ in range(2):
                entry = tbl_ref[cur]
                ai = entry & 255
                di = (entry >> 8) & 255
                af = ai.astype(jnp.float32)
                kill = (cur > 0) & (ai != 255) & (jnp.float32(2.0) * af <= rem)
                rem = jnp.where(kill, rem - jnp.float32(2.0) * af, rem)
                cur = jnp.where(kill, di, cur)
                destroyed = destroyed | kill
            return cur, destroyed

        nw, dw = _chain(ew_ref[tc].astype(jnp.int32), p_w)
        nn, dn = _chain(en_ref[tc].astype(jnp.int32), p_n)

        dst = jnp.where(m, tc, n)
        plt.store(ow_ref.at[dst], nw.astype(jnp.uint8), mask=m)
        plt.store(on_ref.at[dst], nn.astype(jnp.uint8), mask=m)

        blk_cnt = jnp.sum(jnp.where(m, dw.astype(jnp.int32) + dn.astype(jnp.int32), jnp.int32(0)))
        plt.store(
            ocnt_ref.at[jnp.zeros((1,), jnp.int32) + bid],
            jnp.zeros((1,), jnp.int32) + blk_cnt,
        )

    return kernel


def detonate_edges_pallas(
    edge_w: jnp.ndarray, edge_n: jnp.ndarray, power_map: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused Triton kernel equivalent to ``edge_walls.detonate_edges(edge_w, edge_n, power_map)``."""
    from jax.experimental import pallas as pl

    h, w = edge_w.shape
    n = h * w
    n_blocks = (n + _BLOCK_T - 1) // _BLOCK_T
    cnt_pad = _pad_pow2(n_blocks)
    tbl = jnp.asarray(_armor_die_table(), dtype=jnp.int32)
    ow, on, ocnt = pl.pallas_call(
        _detonate_edges_kernel_factory(h, w),
        out_shape=(
            jax.ShapeDtypeStruct((n + 1,), jnp.uint8),
            jax.ShapeDtypeStruct((n + 1,), jnp.uint8),
            jax.ShapeDtypeStruct((cnt_pad,), jnp.int32),
        ),
        grid=(n_blocks,),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_edge_detonate",
    )(edge_w.reshape(-1), edge_n.reshape(-1), power_map.astype(jnp.float32).reshape(-1), tbl)
    return ow[:n].reshape(h, w), on[:n].reshape(h, w), jnp.sum(ocnt[:n_blocks]).astype(jnp.int32)
