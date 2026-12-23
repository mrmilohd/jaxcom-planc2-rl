"""Shared precomputed DDA ray tables (SPEED_BACKLOG R3.5). Pure performance; every entry is exact.

All LOS / FOV rays of the game sample the tiles ``floor((u + 0.5) + d * t_k)`` (per axis; u = observer tile,
d = target offset, t_k = linspace(0, 1, 22)[k] in float32). For every u < 64 and |d| < 64 this equals
``u + floor(0.5 + d * t_k)`` in float32, with and without FMA contraction (exhaustive check: ``verify()``,
aanir3_tools/raycheck.py; maps are at most 60x60). So the sample offsets of a ray depend only on (d, k): one shared
(d, k) -> offset table serves every observer position, and every per-sample quantity that only depends on the offsets
(step direction between consecutive samples, "sample is the observer / the target", "sample moved", "within 2 tiles")
can be precomputed once per (target offset, k).

``fov_ray_program()`` packs those per-sample facts for the 90-degree view cone of each facing (the lane layout of
pallas_kernels._fov_cone_table) into one int32 word per (facing, k, lane); pallas_raytab.py's FOV kernel reads it
instead of recomputing the float DDA per sample.
"""

from __future__ import annotations

import functools

import numpy as np

N_T = 22                     # t_k = linspace(0, 1, 22): k = 0 (observer), 1..20 interior, 21 (target)
MAX_D = 63                   # offsets |d| <= 63 (maps up to 64x64)


@functools.lru_cache(maxsize=None)
def dda_ts() -> np.ndarray:
    """float32 DDA parameters, identical to jnp.linspace(0, 1, 22, dtype=float32) (checked in verify())."""
    return np.linspace(0.0, 1.0, N_T, dtype=np.float32)


@functools.lru_cache(maxsize=None)
def dda_offset_table() -> np.ndarray:
    """(2 * MAX_D + 1, N_T) int32: entry [d + MAX_D, k] = floor(0.5 + d * t_k) (float32, as the kernels compute it)."""
    d = np.arange(-MAX_D, MAX_D + 1, dtype=np.float32)[:, None]
    prod = (d * dda_ts()[None, :]).astype(np.float32)
    return np.floor((np.float32(0.5) + prod).astype(np.float32)).astype(np.int32)


def dda_offset(d, k):
    return dda_offset_table()[np.asarray(d) + MAX_D, k]


def verify(size: int = 64) -> int:
    """Number of (u, d, k) with floor((u + 0.5) + d * t_k) != u + table[d, k] for u < size, |d| < size, in float32
    without FMA and with an exact (FMA-like) product. Must be 0."""
    import jax.numpy as jnp
    ts = dda_ts()
    assert np.array_equal(ts, np.asarray(jnp.linspace(0.0, 1.0, N_T, dtype=jnp.float32)))
    u = np.arange(size, dtype=np.float32)[:, None, None]
    d = np.arange(-size + 1, size, dtype=np.float32)[None, :, None]
    t = ts[None, None, :]
    uh = (u + np.float32(0.5)).astype(np.float32)
    nofma = np.floor((uh + (d * t).astype(np.float32)).astype(np.float32))
    fma = np.floor((uh.astype(np.float64) + d.astype(np.float64) * t.astype(np.float64)).astype(np.float32))
    tab = dda_offset_table()[(np.arange(-size + 1, size) + MAX_D)][None, :, :]
    return int(np.sum(nofma != u + tab) + np.sum(fma != u + tab))


# Packed per-sample word of fov_ray_program (bits):
RP_OY = 0        # 6 bits: sample offset dy + 32
RP_OX = 6        # 6 bits: sample offset dx + 32
RP_SDY = 12      # 2 bits: clip(dy_k - dy_{k-1}, -1, 1) + 1
RP_SDX = 14      # 2 bits: clip(dx_k - dx_{k-1}, -1, 1) + 1
RP_INT = 16      # sample is neither the observer tile nor the target tile
RP_UNIQ = 17     # interior and the sample differs from the previous sample
RP_NEAR = 18     # dy_k^2 + dx_k^2 <= 4 (near-smoke halving)


@functools.lru_cache(maxsize=None)
def fov_ray_program(m: int, cone_code_bias: int, cone_table_bytes: bytes) -> np.ndarray:
    """(8 * (N_T - 1) * m,) int32 ray program for samples k = 1..21 of every lane of the FOV cone table
    (pallas_kernels._fov_cone_table: code = (dy + bias) * 64 + (dx + bias), -1 = unused lane -> word 0).
    Layout [facing, k - 1, lane] so a warp's loads for one k are contiguous."""
    cone = np.frombuffer(cone_table_bytes, dtype=np.int32).reshape(8, m)
    used = cone >= 0
    dy = np.where(used, cone // 64 - cone_code_bias, 0)
    dx = np.where(used, cone % 64 - cone_code_bias, 0)
    assert np.all(np.abs(dy) <= 31) and np.all(np.abs(dx) <= 31)
    tab = dda_offset_table()
    out = np.zeros((8, N_T - 1, m), np.int64)
    poy = np.zeros((8, m), np.int64)
    pox = np.zeros((8, m), np.int64)
    for k in range(1, N_T):
        oy = tab[dy + MAX_D, k].astype(np.int64)
        ox = tab[dx + MAX_D, k].astype(np.int64)
        sdy = np.clip(oy - poy, -1, 1)
        sdx = np.clip(ox - pox, -1, 1)
        interior = ~((oy == 0) & (ox == 0)) & ~((oy == dy) & (ox == dx))
        uniq = interior & ~((oy == poy) & (ox == pox))
        near = oy * oy + ox * ox <= 4
        wd = ((oy + 32) << RP_OY) | ((ox + 32) << RP_OX) | ((sdy + 1) << RP_SDY) | ((sdx + 1) << RP_SDX) \
            | (interior.astype(np.int64) << RP_INT) | (uniq.astype(np.int64) << RP_UNIQ) | (near.astype(np.int64) << RP_NEAR)
        out[:, k - 1, :] = np.where(used, wd, 0)
        poy, pox = oy, ox
    return out.astype(np.int32).reshape(-1)


# ---------------------------------------------------------------------------------------------------------------
# Blast rays: samples round(c + t * (y - c)) computed as floor((c + t * d) + 0.5) (edge-wall blast: t =
# linspace(0, 1, 26); terrain blast: t = k / 9, k = 1..8). Also translation invariant (verify_blast() == 0).
# ---------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def blast_ts(kind: str) -> np.ndarray:
    if kind == "edge":
        return np.linspace(0.0, 1.0, 26, dtype=np.float32)
    if kind == "terrain":
        return np.arange(1, 9, dtype=np.float32) / np.float32(9.0)
    raise ValueError(kind)


@functools.lru_cache(maxsize=None)
def blast_offset_table(kind: str) -> np.ndarray:
    """(2 * MAX_D + 1, len(ts)) int32: floor(t * d + 0.5) (float32)."""
    d = np.arange(-MAX_D, MAX_D + 1, dtype=np.float32)[:, None]
    prod = (blast_ts(kind)[None, :] * d).astype(np.float32)
    return np.floor((prod + np.float32(0.5)).astype(np.float32)).astype(np.int32)


def verify_blast(size: int = 64) -> int:
    """Mismatches of floor((c + t * d) + 0.5) vs c + table[d] for c < size, |d| < size (float32 with separate
    rounding, and with an exact FMA product), both blast sample families. Must be 0."""
    bad = 0
    for kind in ("edge", "terrain"):
        ts = blast_ts(kind)
        c = np.arange(size, dtype=np.float32)[:, None, None]
        d = np.arange(-size + 1, size, dtype=np.float32)[None, :, None]
        t = ts[None, None, :]
        nofma = np.floor(((c + (t * d).astype(np.float32)).astype(np.float32) + np.float32(0.5)).astype(np.float32))
        fma = np.floor(((c.astype(np.float64) + t.astype(np.float64) * d.astype(np.float64)).astype(np.float32)
                        + np.float32(0.5)).astype(np.float32))
        tab = blast_offset_table(kind)[(np.arange(-size + 1, size) + MAX_D)][None, :, :]
        bad += int(np.sum(nofma != c + tab) + np.sum(fma != c + tab))
    return bad
