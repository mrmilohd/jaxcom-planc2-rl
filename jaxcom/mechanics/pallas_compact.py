"""Standalone Pallas (Triton backend) fused multi-leaf gather & in-place aliased scatter kernels
for ``batching.compact_gwhen`` and ``batching.compact_map``.

Targets ``bd5_t30_trace`` / ``R11.7`` scatter & copy hotspots (12.5 ms scatter, 11.7 ms copies):
- Buckets batched leaves (mixed dtypes: bool/i8/u8/i16/u16/i32/u32/f16/bf16/f32) into 3 tail-size
  tiers (<=256, 257..4096, >4096; capped at 16 leaves/launch) using ``BlockSpec(memory_space=pl.ANY)``
  zero-padding indexing and on-device ``@pl.when(blk_start < elem_n_i)`` block skips.
- ``fused_gather_pallas`` fuses 15-40 per-leaf ``l[sel]`` gather launches into 1-3 launches.
- ``fused_scatter_pallas`` uses ``input_output_aliases`` to perform in-place ``o[sel] = r`` updates
  across 15-40 leaves in 1-3 launches (writing only the K selected rows instead of full-buffer copies).

Zero module-level JAX arrays (safe under any jit/vmap trace). Bit-exact with JAX
``l[sel]`` / ``o.at[sel].set(r)`` (duplicate ``sel`` indices carry identical recomputed values in
``compact_gwhen`` / ``compact_map``). Falls back to jnp on CPU/TPU or when ``JAXCOM_PALLAS=0``
or ``JAXCOM_PALLAS_COMPACT=0``. Set ``JAXCOM_PALLAS_INTERPRET=1`` to test in CPU interpret mode.
"""
from __future__ import annotations

import math
import os
import jax
import jax.numpy as jnp

_ENV_PALLAS = (
    os.environ.get("JAXCOM_PALLAS", "1") != "0"
    and os.environ.get("JAXCOM_PALLAS_COMPACT", "1") != "0"
)
_ENV_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"

_SUPPORTED_DTYPES = frozenset(
    jnp.dtype(d)
    for d in (
        jnp.bool_,
        jnp.int8,
        jnp.uint8,
        jnp.int16,
        jnp.uint16,
        jnp.int32,
        jnp.uint32,
        jnp.float16,
        jnp.bfloat16,
        jnp.float32,
    )
)

_MAX_LEAVES_PER_LAUNCH = 16
_INT32_MAX = (1 << 31) - 1


def pallas_compact_enabled() -> bool:
    if _ENV_INTERPRET:
        return True
    if not _ENV_PALLAS:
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


def _leaf_eligible(arr: jnp.ndarray) -> tuple[bool, int]:
    """Return (eligible, tail_elem_count) for a batched array with leading axis B."""
    if not hasattr(arr, "shape") or not hasattr(arr, "dtype"):
        return False, 0
    if arr.ndim < 1 or arr.dtype not in _SUPPORTED_DTYPES:
        return False, 0
    b = int(arr.shape[0])
    elem_n = math.prod(arr.shape[1:]) if arr.ndim > 1 else 1
    if b <= 0 or elem_n <= 0 or (b * elem_n) >= _INT32_MAX:
        return False, 0
    return True, elem_n


def _tier_id(elem_n: int) -> int:
    if elem_n <= 256:
        return 0
    if elem_n <= 4096:
        return 1
    return 2


def _bucket_indices(items: list[tuple[int, int, int]], deduplicate_obj_ids: bool) -> list[list[int]]:
    """Group (orig_idx, elem_n, obj_id) entries into tiers and <= _MAX_LEAVES_PER_LAUNCH chunks."""
    tiers: list[list[tuple[int, int, int]]] = [[], [], []]
    for entry in items:
        tiers[_tier_id(entry[1])].append(entry)

    groups: list[list[int]] = []
    for tier in tiers:
        if not tier:
            continue
        tier.sort(key=lambda t: t[1])
        cur: list[int] = []
        seen_ids: set[int] = set()
        for orig_idx, _elem_n, obj_id in tier:
            if len(cur) >= _MAX_LEAVES_PER_LAUNCH or (deduplicate_obj_ids and obj_id in seen_ids):
                groups.append(cur)
                cur = []
                seen_ids = set()
            cur.append(orig_idx)
            seen_ids.add(obj_id)
        if cur:
            groups.append(cur)
    return groups


# ---------------------------------------------------------------------------
# Fused multi-leaf gather: out_i[k, ...] = in_i[sel[k], ...]
# ---------------------------------------------------------------------------

def _make_gather_kernel(elem_ns: tuple[int, ...], blk: int, use_2d_grid: bool):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n_leaves = len(elem_ns)
    max_n = max(elem_ns)

    def kernel(sel_ref, *refs):
        in_refs = refs[:n_leaves]
        out_refs = refs[n_leaves:]
        k_idx = pl.program_id(0)
        src_row = sel_ref[k_idx]
        if use_2d_grid:
            b_idx = pl.program_id(1)
            blk_start = b_idx * jnp.int32(blk)
        else:
            blk_start = jnp.int32(0)
        off = blk_start + jax.lax.broadcasted_iota(jnp.int32, (blk,), 0)

        for i in range(n_leaves):
            en = elem_ns[i]
            src_base = src_row * jnp.int32(en)
            dst_base = k_idx * jnp.int32(en)

            def _do_copy(_i=i, _en=en, _sb=src_base, _db=dst_base):
                valid = off < jnp.int32(_en)
                z = jnp.zeros((), dtype=in_refs[_i].dtype)
                val = plt.load(in_refs[_i].at[_sb + off], mask=valid, other=z)
                plt.store(out_refs[_i].at[_db + off], val, mask=valid)

            if use_2d_grid and en < max_n:
                @pl.when(blk_start < jnp.int32(en))
                def _guarded(_fn=_do_copy):
                    _fn()
            else:
                _do_copy()

    return kernel


def _launch_gather_group(sel: jnp.ndarray, leaves: list[jnp.ndarray], elem_ns: tuple[int, ...]) -> list[jnp.ndarray]:
    from jax.experimental import pallas as pl

    k = int(sel.shape[0])
    max_n = max(elem_ns)
    tier = _tier_id(max_n)
    if tier == 0:
        blk = max(16, _pad_pow2(max_n))
        use_2d = False
        grid = (k,)
        num_warps = 1 if blk <= 64 else 2
    elif tier == 1:
        blk = 256
        use_2d = True
        nb = (max_n + blk - 1) // blk
        grid = (k, nb)
        num_warps = 4
    else:
        blk = 512
        use_2d = True
        nb = (max_n + blk - 1) // blk
        grid = (k, nb)
        num_warps = 8

    m = len(leaves)
    flat_in = tuple(l.reshape(-1) for l in leaves)
    out_shapes = tuple(jax.ShapeDtypeStruct((k * en,), l.dtype) for l, en in zip(leaves, elem_ns))
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kw = dict(
        out_shape=out_shapes,
        grid=grid,
        in_specs=[any_s] * (1 + m),
        out_specs=tuple(any_s for _ in range(m)),
        interpret=_ENV_INTERPRET,
        name=f"jaxcom_compact_gather_t{tier}_m{m}",
    )
    if not _ENV_INTERPRET:
        kw["compiler_params"] = _tparams(num_warps)
    raw = pl.pallas_call(_make_gather_kernel(elem_ns, blk, use_2d), **kw)(sel, *flat_in)
    return [r.reshape((k,) + l.shape[1:]) for r, l in zip(raw, leaves)]


def fused_gather_pallas(
    sel: jnp.ndarray,
    leaves: tuple[jnp.ndarray, ...],
    batched_flags: tuple[bool, ...],
) -> tuple[jnp.ndarray, ...]:
    """Fused drop-in replacement for ``tuple(l[sel] if b else l for l, b in zip(leaves, batched_flags))``."""
    sel_i32 = jnp.asarray(sel, dtype=jnp.int32)
    if int(sel_i32.shape[0]) < 32:
        return tuple(l.at[sel_i32].get(mode="promise_in_bounds") if b else l for l, b in zip(leaves, batched_flags))
    out = list(leaves)
    elig_entries: list[tuple[int, int, int]] = []
    fallback_idxs: list[int] = []
    elem_n_map: dict[int, int] = {}

    for i, (l, b) in enumerate(zip(leaves, batched_flags)):
        if not b:
            continue
        ok, en = _leaf_eligible(l)
        if ok:
            elig_entries.append((i, en, id(l)))
            elem_n_map[i] = en
        else:
            fallback_idxs.append(i)

    for grp in _bucket_indices(elig_entries, deduplicate_obj_ids=False):
        if len(grp) < 2:
            fallback_idxs.extend(grp)
            continue
        grp_leaves = [leaves[i] for i in grp]
        grp_ens = tuple(elem_n_map[i] for i in grp)
        gathered = _launch_gather_group(sel_i32, grp_leaves, grp_ens)
        for i, val in zip(grp, gathered):
            out[i] = val

    for i in fallback_idxs:
        out[i] = leaves[i].at[sel_i32].get(mode="promise_in_bounds")
    return tuple(out)


# ---------------------------------------------------------------------------
# Fused multi-leaf in-place aliased scatter: out_i[sel[k], ...] = res_i[k, ...]
# ---------------------------------------------------------------------------

def _make_scatter_kernel(elem_ns: tuple[int, ...], blk: int, use_2d_grid: bool):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n_leaves = len(elem_ns)
    max_n = max(elem_ns)

    def kernel(sel_ref, *refs):
        # refs layout: (out_in[0..m-1], res_in[0..m-1], out_wr[0..m-1])
        res_refs = refs[n_leaves : 2 * n_leaves]
        out_wr = refs[2 * n_leaves :]
        k_idx = pl.program_id(0)
        dst_row = sel_ref[k_idx]
        if use_2d_grid:
            b_idx = pl.program_id(1)
            blk_start = b_idx * jnp.int32(blk)
        else:
            blk_start = jnp.int32(0)
        off = blk_start + jax.lax.broadcasted_iota(jnp.int32, (blk,), 0)

        for i in range(n_leaves):
            en = elem_ns[i]
            src_base = k_idx * jnp.int32(en)
            dst_base = dst_row * jnp.int32(en)

            def _do_write(_i=i, _en=en, _sb=src_base, _db=dst_base):
                valid = off < jnp.int32(_en)
                z = jnp.zeros((), dtype=res_refs[_i].dtype)
                val = plt.load(res_refs[_i].at[_sb + off], mask=valid, other=z)
                plt.store(out_wr[_i].at[_db + off], val, mask=valid)

            if use_2d_grid and en < max_n:
                @pl.when(blk_start < jnp.int32(en))
                def _guarded(_fn=_do_write):
                    _fn()
            else:
                _do_write()

    return kernel


def _launch_scatter_group(
    sel: jnp.ndarray,
    outs: list[jnp.ndarray],
    ress: list[jnp.ndarray],
    elem_ns: tuple[int, ...],
) -> list[jnp.ndarray]:
    from jax.experimental import pallas as pl

    k = int(sel.shape[0])
    max_n = max(elem_ns)
    tier = _tier_id(max_n)
    if tier == 0:
        blk = max(16, _pad_pow2(max_n))
        use_2d = False
        grid = (k,)
        num_warps = 1 if blk <= 64 else 2
    elif tier == 1:
        blk = 256
        use_2d = True
        nb = (max_n + blk - 1) // blk
        grid = (k, nb)
        num_warps = 4
    else:
        blk = 512
        use_2d = True
        nb = (max_n + blk - 1) // blk
        grid = (k, nb)
        num_warps = 8

    m = len(outs)
    orig_shapes = [o.shape for o in outs]
    outs_f = tuple(o.reshape(-1) for o in outs)
    ress_f = tuple(r.astype(o.dtype).reshape(-1) for r, o in zip(ress, outs))
    out_shapes = tuple(jax.ShapeDtypeStruct(o.shape, o.dtype) for o in outs_f)
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kw = dict(
        out_shape=out_shapes,
        grid=grid,
        in_specs=[any_s] * (1 + 2 * m),
        out_specs=tuple(any_s for _ in range(m)),
        input_output_aliases={1 + i: i for i in range(m)},
        interpret=_ENV_INTERPRET,
        name=f"jaxcom_compact_scatter_t{tier}_m{m}",
    )
    if not _ENV_INTERPRET:
        kw["compiler_params"] = _tparams(num_warps)
    raw = pl.pallas_call(_make_scatter_kernel(elem_ns, blk, use_2d), **kw)(sel, *outs_f, *ress_f)
    return [r.reshape(sh) for r, sh in zip(raw, orig_shapes)]


def fused_scatter_pallas(
    sel: jnp.ndarray,
    outs: tuple[jnp.ndarray, ...],
    ress: tuple[jnp.ndarray, ...],
) -> tuple[jnp.ndarray, ...]:
    """Fused in-place drop-in replacement for ``tuple(o.at[sel].set(r) for o, r in zip(outs, ress))``."""
    sel_i32 = jnp.asarray(sel, dtype=jnp.int32)
    if int(sel_i32.shape[0]) < 32:
        return tuple(o.at[sel_i32].set(r, mode="promise_in_bounds") for o, r in zip(outs, ress))
    result = list(outs)
    elig_entries: list[tuple[int, int, int]] = []
    fallback_idxs: list[int] = []
    elem_n_map: dict[int, int] = {}

    for i, (o, r) in enumerate(zip(outs, ress)):
        ok_o, en_o = _leaf_eligible(o)
        ok_r, en_r = _leaf_eligible(r)
        if ok_o and ok_r and en_o == en_r and o.shape[1:] == r.shape[1:]:
            elig_entries.append((i, en_o, id(o)))
            elem_n_map[i] = en_o
        else:
            fallback_idxs.append(i)

    for grp in _bucket_indices(elig_entries, deduplicate_obj_ids=True):
        if len(grp) < 2:
            fallback_idxs.extend(grp)
            continue
        grp_outs = [outs[i] for i in grp]
        grp_ress = [ress[i] for i in grp]
        grp_ens = tuple(elem_n_map[i] for i in grp)
        scattered = _launch_scatter_group(sel_i32, grp_outs, grp_ress, grp_ens)
        for i, val in zip(grp, scattered):
            result[i] = val

    for i in fallback_idxs:
        result[i] = outs[i].at[sel_i32].set(ress[i], mode="promise_in_bounds")
    return tuple(result)
