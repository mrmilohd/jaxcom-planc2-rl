"""R3.5 (Gemini writer, w_R3.5 b878053) 1-D separable DDA sample tables; renamed from ray_tables.py at premerge so
aani's ray_tables.py (FOV ray program / verify) keeps its name.

Shared precomputed 1D DDA sample tables `(u, v, k)` for LOS, FOV, edge-wall, blast, and arc rays.

Every table entry matches the exact float32 JAX DDA formula with zero FMA vs no-FMA discrepancy
across all `u, v in [0, n - 1]` for `n <= 64` (verified by `ptools/ddacheck.py` and CPU/FMA audits):
  - `los22`:    `clip(floor(u + 0.5 + linspace(0, 1, 22) * (v - u)), 0, n - 1)` (LOS, FOV, edge walls, 3D LOS)
  - `eblast26`: `clip(round(u + linspace(0, 1, 26) * (v - u)), 0, n - 1)`       (edge-wall HE blast penalty)
  - `tblast8`:  `clip(round(u + (arange(1, 9) / 9) * (v - u)), 0, n - 1)`       (terrain HE blast attenuation)
  - `arc16`:    `clip(round(u + (arange(1, 17) / 16) * (v - u)), 0, n - 1)`     (throw / arcing-shot rays; [:15] for arcs)

Tables are cached as small read-only `int8` NumPy arrays (35 KB for `los22` at n=40 -> fits in L1/L2)
and embedded as XLA constants via `jnp.asarray(...)` at trace time (no cross-device cache leaks).
Set `JAXCOM_RAY_TABLES=0` to disable table lookups and fall back to runtime float DDA arithmetic.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import jax.numpy as jnp

_USE_TABLES = os.environ.get("JAXCOM_RAY_TABLES", "1") != "0"


def ray_tables_enabled() -> bool:
    return _USE_TABLES


def _coord_dtype(n: int):
    return np.int8 if n <= 127 else np.int16


@functools.lru_cache(maxsize=None)
def _los22_np(n: int) -> tuple[np.ndarray, np.ndarray]:
    ts = np.linspace(0.0, 1.0, 22, dtype=np.float32)[None, None, :]
    u = np.arange(n, dtype=np.float32)[:, None, None] + np.float32(0.5)
    d = (np.arange(n, dtype=np.float32)[None, :, None] - np.arange(n, dtype=np.float32)[:, None, None]).astype(np.float32)
    s = np.clip(np.floor((u + (ts * d).astype(np.float32)).astype(np.float32)).astype(np.int32), 0, n - 1)
    step = np.clip(s[:, :, 1:] - s[:, :, :-1], -1, 1).astype(np.int8)
    return s.astype(_coord_dtype(n)), step


@functools.lru_cache(maxsize=None)
def _eblast26_np(n: int) -> tuple[np.ndarray, np.ndarray]:
    ts = np.linspace(0.0, 1.0, 26, dtype=np.float32)[None, None, :]
    u = np.arange(n, dtype=np.float32)[:, None, None]
    d = (np.arange(n, dtype=np.float32)[None, :, None] - u).astype(np.float32)
    s = np.clip(np.round((u + (ts * d).astype(np.float32)).astype(np.float32)).astype(np.int32), 0, n - 1)
    step = np.clip(s[:, :, 1:] - s[:, :, :-1], -1, 1).astype(np.int8)
    return s.astype(_coord_dtype(n)), step


@functools.lru_cache(maxsize=None)
def _tblast8_np(n: int) -> np.ndarray:
    ts = (np.arange(1, 9, dtype=np.float32) / np.float32(9.0))[None, None, :]
    u = np.arange(n, dtype=np.float32)[:, None, None]
    d = (np.arange(n, dtype=np.float32)[None, :, None] - u).astype(np.float32)
    s = np.clip(np.round((u + (ts * d).astype(np.float32)).astype(np.float32)).astype(np.int32), 0, n - 1)
    return s.astype(_coord_dtype(n))


@functools.lru_cache(maxsize=None)
def _arc16_np(n: int) -> np.ndarray:
    ts = (np.arange(1, 17, dtype=np.float32) / np.float32(16.0))[None, None, :]
    u = np.arange(n, dtype=np.float32)[:, None, None]
    d = (np.arange(n, dtype=np.float32)[None, :, None] - u).astype(np.float32)
    s = np.clip(np.round((u + (ts * d).astype(np.float32)).astype(np.float32)).astype(np.int32), 0, n - 1)
    return s.astype(_coord_dtype(n))


def los22_samples(n: int, u: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """(..., 22) int32 DDA samples along axis of size `n` from `u` to `v` (both in [0, n-1])."""
    tbl = jnp.asarray(_los22_np(int(n))[0])
    return tbl[u, v].astype(jnp.int32)


def los22_samples_and_steps(n: int, u: jnp.ndarray, v: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return `((..., 22) int32 samples, (..., 21) int32 clamped steps in {-1, 0, 1})`."""
    s_np, st_np = _los22_np(int(n))
    return jnp.asarray(s_np)[u, v].astype(jnp.int32), jnp.asarray(st_np)[u, v].astype(jnp.int32)


def los22_row_and_steps(n: int, u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return `((n, 22) int32 samples, (n, 21) int32 steps)` from `u` to every `v in 0..n-1`."""
    s_np, st_np = _los22_np(int(n))
    return jnp.asarray(s_np)[u].astype(jnp.int32), jnp.asarray(st_np)[u].astype(jnp.int32)


def eblast26_samples_and_steps(n: int, u: jnp.ndarray, v: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return `((..., 26) int32 samples, (..., 25) int32 steps)` for edge-wall HE blast rays."""
    s_np, st_np = _eblast26_np(int(n))
    return jnp.asarray(s_np)[u, v].astype(jnp.int32), jnp.asarray(st_np)[u, v].astype(jnp.int32)


def tblast8_samples(n: int, u: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """(..., 8) int32 samples for terrain HE blast attenuation rays."""
    tbl = jnp.asarray(_tblast8_np(int(n)))
    return tbl[u, v].astype(jnp.int32)


def tblast8_row(n: int, u: jnp.ndarray) -> jnp.ndarray:
    """(n, 8) int32 samples from `u` to every `v in 0..n-1` for 2D terrain blast maps."""
    tbl = jnp.asarray(_tblast8_np(int(n)))
    return tbl[u].astype(jnp.int32)


def arc15_samples(n: int, u: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """(..., 15) int32 samples for `validate_throw_arc` / `validate_arcing_shot`."""
    tbl = jnp.asarray(_arc16_np(int(n))[:, :, :15])
    return tbl[u, v].astype(jnp.int32)


def arc16_samples(n: int, u: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """(..., 16) int32 samples for `clamp_throw_to_wall`."""
    tbl = jnp.asarray(_arc16_np(int(n)))
    return tbl[u, v].astype(jnp.int32)
