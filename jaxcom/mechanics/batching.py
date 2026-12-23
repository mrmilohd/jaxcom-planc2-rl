"""Batch-aware control flow helpers (pure performance; semantics identical to plain lax.cond).

Under ``jax.vmap`` a ``lax.cond`` whose predicate differs per game is lowered to a ``select``: BOTH
branches run for EVERY game. ``gcond`` keeps the per-game semantics exactly (each game gets
``true_fn(x)`` iff its own ``pred`` is set, else ``false_fn(x)``) but wraps the work in a real
``lax.cond`` on ``batch_any(pred)`` -- the OR of ``pred`` over the whole vmapped batch -- so rare
work (end turn, panic actions, extra auto-fire bullets, grenade fuses, ...) is skipped entirely
when no game in the batch needs it.

Without vmap ``batch_any(p) == p`` and ``gcond`` is an ordinary ``lax.cond``.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap
from jaxcom.mechanics import pallas_compact as _PC

_COMPACT_PRUNE = os.environ.get("JAXCOM_COMPACT_PRUNE", "1") != "0"
_COMPACT_FRAC_ENV = int(os.environ.get("JAXCOM_COMPACT_FRAC", "0"))
# R11.7: floor chunk size so nested compact_gwhen (4096->512->128) does not descend into
# tiny K=16 while_loops that emit thousands of memcpy32_post & scatter launches/step.
_COMPACT_MIN_K = int(os.environ.get("JAXCOM_COMPACT_MIN_K", "128"))
_COMPACT_INPLACE_READ = os.environ.get("JAXCOM_COMPACT_INPLACE_READ", "1") != "0"


def fast_nonzero_1d(mask: jnp.ndarray, size: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``(idx_all, cnt)`` where ``idx_all[:cnt]`` holds the strictly ascending int32
    indices where 1D bool ``mask`` is True (tail filled with 0) and ``cnt = sum(mask)``.

    Single-cumsum replacement for ``jnp.nonzero(mask, size=size, fill_value=0)`` + ``jnp.sum(mask)``:
    eliminates ``jnp.nonzero``'s redundant second ``cumsum`` pass and separate ``sum`` reduction."""
    m = mask.shape[0]
    if m == 0:
        return jnp.zeros((size,), dtype=jnp.int32), jnp.int32(0)
    pos = jnp.cumsum(mask.astype(jnp.int32))
    cnt = pos[-1]
    slot = jnp.where(mask, pos - jnp.int32(1), jnp.int32(size))
    idx_all = (
        jnp.zeros((size,), dtype=jnp.int32)
        .at[slot]
        .set(jnp.arange(m, dtype=jnp.int32), mode="drop")
    )
    return idx_all, cnt


def footprint_any_inb_2d(
    h: int,
    w: int,
    pos: jnp.ndarray,
    is_large: jnp.ndarray,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    """(H, W) bool map: True at (y, x) iff any unit i with ``mask[i]`` has an in-bounds
    1x1 (or 2x2 if ``is_large[i]``) footprint tile at (y, x) without clipping OOB tiles.

    Scatter-free separable row/col uint32 bitmask (exact for N <= 32)."""
    n = mask.shape[0]
    py = pos[:, 0].astype(jnp.int32)
    px = pos[:, 1].astype(jnp.int32)
    if n <= 32:
        bits = jnp.where(mask, jnp.uint32(1) << jnp.arange(n, dtype=jnp.uint32), jnp.uint32(0))
        ys = jnp.arange(h, dtype=jnp.int32)[None, :]
        xs = jnp.arange(w, dtype=jnp.int32)[None, :]
        y_m = (ys == py[:, None]) | (is_large[:, None] & (ys == (py + 1)[:, None]))
        x_m = (xs == px[:, None]) | (is_large[:, None] & (xs == (px + 1)[:, None]))
        row_m = jax.lax.reduce(jnp.where(y_m, bits[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
        col_m = jax.lax.reduce(jnp.where(x_m, bits[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
        return (row_m[:, None] & col_m[None, :]) != jnp.uint32(0)
    oy = py[:, None] + jnp.array([0, 0, 1, 1], dtype=jnp.int32)[None, :]
    ox = px[:, None] + jnp.array([0, 1, 0, 1], dtype=jnp.int32)[None, :]
    inb = (oy >= 0) & (oy < h) & (ox >= 0) & (ox < w)
    tb = mask[:, None] & inb & (jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | is_large[:, None])
    return jnp.zeros((h, w), dtype=jnp.int8).at[jnp.where(tb, oy, h).reshape(-1), jnp.where(tb, ox, w).reshape(-1)].set(jnp.int8(1), mode="drop") > 0


def place_window_2d(
    h: int,
    w: int,
    win: jnp.ndarray,
    cy: jnp.ndarray,
    cx: jnp.ndarray,
    r: int,
) -> jnp.ndarray:
    """Scatter-free placement of a ``(2r+1, 2r+1)`` window ``win`` centered at ``(cy, cx)``
    into an ``(h, w)`` zero array (exact match for ``.at[wy, wx].set(win, mode='drop')``)."""
    sz = 2 * r + 1
    dy = jnp.arange(h, dtype=jnp.int32) - cy + r
    dx = jnp.arange(w, dtype=jnp.int32) - cx + r
    in_y = (dy >= 0) & (dy < sz)
    in_x = (dx >= 0) & (dx < sz)
    iy = jnp.clip(dy, 0, sz - 1)
    ix = jnp.clip(dx, 0, sz - 1)
    val = win[iy[:, None], ix[None, :]]
    return jnp.where(in_y[:, None] & in_x[None, :], val, jnp.zeros((), dtype=win.dtype))


def _prune_debug_info(jaxpr):
    di = getattr(jaxpr, "debug_info", None)
    if di is not None and hasattr(di, "with_unknown_names"):
        return di.with_unknown_names()
    return None


import os as _os

# R1.6 (trainspeed): batch gates are host decisions (one device->host predicate copy + stream sync per executed gate).
# With a large batch almost every gate is taken by some game anyway, so the sync buys nothing. JAXCOM_GATE_MIN_B=N
# makes ``batch_any`` a compile-time True under a vmap of N or more elements: every gcond / gwhen / lighting gate then
# runs its taken branch unconditionally (XLA folds the constant-predicate conditional away: no sync, no host branch).
# Per-element values are unchanged (the taken branch selects per element). 0 (default) = gates stay dynamic.
_GATE_MIN_B = int(_os.environ.get("JAXCOM_GATE_MIN_B", "0") or 0)


@custom_vmap
def batch_any(x):
    """Scalar bool -> scalar bool. Under vmap returns the (unbatched) OR across the mapped axis."""
    return x


@batch_any.def_vmap
def _batch_any_vmap(axis_size, in_batched, x):
    (xb,) = in_batched
    if xb:
        if _GATE_MIN_B > 0 and axis_size >= _GATE_MIN_B:
            return jnp.ones((), dtype=jnp.bool_), False
        return jnp.any(x, axis=0), False
    return x, False


def _select_tree(pred, a, b):
    # Leaves that are the very same tracer on both sides (untouched by the branch) are passed through as-is,
    # so lax.cond forwards them instead of materialising (copying) them as conditional outputs.
    return jax.tree_util.tree_map(lambda u, v: u if u is v else jnp.where(pred, u, v), a, b)


_NOGATE = [0]


class nogate:
    """Trace-time context: inside it ``gcond`` / ``gwhen`` emit the per-element select directly (both
    sides computed, no ``lax.cond`` on ``batch_any``). Same per-element values; trades GPU work for one
    fewer device->host predicate sync per gate (used inside fixed-trip loop bodies)."""

    def __enter__(self):
        _NOGATE[0] += 1

    def __exit__(self, *exc):
        _NOGATE[0] -= 1


def _fenced(fn, operand):
    """``fn(operand)`` with an XLA optimization barrier on its inputs (operand + closed-over float values) and its
    outputs, only when JAXCOM_GATE_MIN_B is set. A real conditional materialises its operands and results, so no
    fusion (e.g. a*b+c -> fma contraction) crosses the branch boundary; when the gate is folded to a constant the
    conditional is inlined, and without the fence XLA may fuse across it and round floats differently (1-ulp
    reward differences seen on CPU). The fence restores the boundary. Default (0): identity, HLO unchanged."""
    if _GATE_MIN_B <= 0:
        return fn(operand)
    conv, consts = jax.closure_convert(fn, operand)
    op_b, consts_b = jax.lax.optimization_barrier((operand, list(consts)))
    return jax.lax.optimization_barrier(conv(op_b, *consts_b))


def gcond(pred, true_fn, false_fn, operand):
    """Per-element ``lax.cond(pred, true_fn, false_fn, operand)`` that skips ``true_fn`` for the whole
    batch when no element needs it. ``false_fn`` should be cheap (it also runs inside the taken branch)."""
    pred = jnp.asarray(pred, dtype=jnp.bool_)
    if _NOGATE[0]:
        return _select_tree(pred, true_fn(operand), false_fn(operand))

    def _taken(op):
        return _fenced(lambda o: _select_tree(pred, true_fn(o), false_fn(o)), op)

    return jax.lax.cond(batch_any(pred), _taken, false_fn, operand)


def gwhen(pred, fn, operand):
    """``operand -> fn(operand) if pred else operand`` (per element), skipped batch-wide when no element needs it."""
    pred = jnp.asarray(pred, dtype=jnp.bool_)
    if _NOGATE[0]:
        return _select_tree(pred, fn(operand), operand)
    return jax.lax.cond(batch_any(pred), lambda op: _fenced(lambda o: _select_tree(pred, fn(o), o), op), lambda op: op, operand)


def _pos_bitmask_2d(h: int, w: int, pos: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """(H, W) uint32 bitmask: bit i is 1 iff mask[i] and wrapped pos[i] == (y, x). Exact for N <= 32."""
    n = mask.shape[0]
    py = pos[:, 0].astype(jnp.int32)
    px = pos[:, 1].astype(jnp.int32)
    py = jnp.where(py < 0, py + h, py)
    px = jnp.where(px < 0, px + w, px)
    bits = jnp.where(mask, jnp.uint32(1) << jnp.arange(n, dtype=jnp.uint32), jnp.uint32(0))
    ys = jnp.arange(h, dtype=jnp.int32)[None, :]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    row_m = jax.lax.reduce(jnp.where(py[:, None] == ys, bits[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
    col_m = jax.lax.reduce(jnp.where(px[:, None] == xs, bits[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
    return row_m[:, None] & col_m[None, :]


def any_at_2d(shape, pos: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """(H, W) bool map: True at (y, x) iff any i has mask[i] and wrapped pos[i] == (y, x)."""
    h, w = shape
    if mask.shape[0] <= 32:
        return _pos_bitmask_2d(h, w, pos, mask) != jnp.uint32(0)
    return jnp.zeros((h, w), dtype=jnp.int8).at[pos[:, 0], pos[:, 1]].max(mask.astype(jnp.int8)) > 0


def clear_grid_at(grid: jnp.ndarray, pos: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Vectorised ``for i: if mask[i]: grid[pos[i]] = -1`` (order independent: every write is -1)."""
    h, w = grid.shape
    return jnp.where(any_at_2d((h, w), pos, mask), jnp.int8(-1), grid)


def last_writer_map(shape, pos: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """(H, W) int32 map holding, per tile, the HIGHEST index i with mask[i] & pos[i]==tile, else -1.

    Equals the winner of a sequential ``for i in range(N): if mask[i]: grid[pos[i]] = value[i]`` loop."""
    n = mask.shape[0]
    if n <= 32:
        h, w = shape
        m = _pos_bitmask_2d(h, w, pos, mask)
        return jnp.int32(31) - jax.lax.clz(m).astype(jnp.int32)
    cand = jnp.where(mask, jnp.arange(n, dtype=jnp.int32), jnp.int32(-1))
    return jnp.full(shape, -1, dtype=jnp.int32).at[pos[:, 0], pos[:, 1]].max(cand)


def scatter_last_writer(grids, pos: jnp.ndarray, mask: jnp.ndarray, values):
    """Vectorised ``for i in range(N): if mask[i]: g[pos[i]] = values[i]`` for each (g, values) pair.

    Sequential writes to one tile leave the value of the highest writing index, so every grid takes
    ``values[win]`` with ``win = last_writer_map(...)``. Index semantics match ``.at[].set`` / ``set_at``
    (negative indices wrap once, out-of-range writes are dropped); values are cast to the grid dtype."""
    shape = grids[0].shape
    win = last_writer_map(shape, pos, mask)
    has = win >= 0
    wi = jnp.maximum(win, 0)
    return tuple(jnp.where(has, jnp.asarray(v).astype(g.dtype)[wi], g) for g, v in zip(grids, values))


def compact_map(pred, fn, *args, min_k: int = 16, frac: int = 8):
    """Per element: ``fn(*args)`` where ``pred`` is set (other elements get unspecified values -- callers
    must select with ``pred``). Under vmap only the elements with ``pred`` set are gathered into a compact
    sub-batch of size K = max(min_k, B // frac) and ``fn`` runs on that (falls back to the full batch when
    more than K elements need it; skipped entirely when none do). ``fn`` must be a pure function of its
    arguments (no closed-over batched values)."""
    if _COMPACT_FRAC_ENV > 0:
        frac = _COMPACT_FRAC_ENV
    pred = jnp.asarray(pred, dtype=jnp.bool_)
    leaves, tdef = jax.tree_util.tree_flatten(args)

    def _flat_fn(*ls):
        from jaxcom.mechanics.r3cache import suppress as _r3_suppress
        with _r3_suppress():
            return fn(*jax.tree_util.tree_unflatten(tdef, ls))

    if _COMPACT_PRUNE:
        closed, out_shape_tree = jax.make_jaxpr(_flat_fn, return_shape=True)(*leaves)
        out_def = jax.tree_util.tree_structure(out_shape_tree)
        invars = closed.jaxpr.invars
        outvars = closed.jaxpr.outvars
        used_ids = {id(v) for eq in closed.jaxpr.eqns for v in eq.invars}
        used_ids.update(id(o) for o in outvars)
        read_idxs = [i for i, iv in enumerate(invars) if id(iv) in used_ids]
        n_read = len(read_idxs)
        consts = list(closed.consts)
        pruned_jaxpr = closed.jaxpr.replace(
            invars=[invars[i] for i in read_idxs],
            debug_info=_prune_debug_info(closed.jaxpr),
        )

        def _eval_fn(*rc_ls):
            out_l = jax.core.eval_jaxpr(pruned_jaxpr, list(rc_ls[n_read:]), *rc_ls[:n_read])
            return jax.tree_util.tree_unflatten(out_def, out_l)

        call_leaves = [leaves[i] for i in read_idxs] + consts
    else:
        _eval_fn = _flat_fn
        call_leaves = leaves

    @custom_vmap
    def _cm(p, *ls):
        return _eval_fn(*ls)

    @_cm.def_vmap
    def _cm_rule(axis_size, in_batched, p, *ls):
        p_b, ls_b = in_batched[0], in_batched[1:]
        bsz = axis_size
        in_axes = tuple(0 if b else None for b in ls_b)
        full_fn = jax.vmap(_eval_fn, in_axes=in_axes)
        if not p_b:
            out_shape = jax.eval_shape(full_fn, *ls)
            out = jax.lax.cond(
                p,
                lambda _: full_fn(*ls),
                lambda _: jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), out_shape),
                None,
            )
            return out, jax.tree_util.tree_map(lambda _: True, out)
        eff_min_k = max(min_k, _COMPACT_MIN_K) if _COMPACT_MIN_K > 0 else min_k
        k = min(bsz, max(eff_min_k, bsz // frac))
        out_shape = jax.eval_shape(full_fn, *ls)

        def _zeros():
            return jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), out_shape)

        if k >= bsz:
            cnt = jnp.sum(p.astype(jnp.int32))
            out = jax.lax.cond(cnt > 0, lambda _: full_fn(*ls), lambda _: _zeros(), None)
        else:
            pos = jnp.cumsum(p.astype(jnp.int32))
            cnt = pos[-1]

            def _compact(_):
                slot = jnp.where(p, pos - jnp.int32(1), jnp.int32(k))
                idx = (
                    jnp.zeros((k,), dtype=jnp.int32)
                    .at[slot]
                    .set(jnp.arange(bsz, dtype=jnp.int32), mode="drop")
                )
                if _PC.pallas_compact_enabled():
                    sub = _PC.fused_gather_pallas(idx, ls, ls_b)
                else:
                    sub = tuple(l.at[idx].get(mode="promise_in_bounds") if b else l for l, b in zip(ls, ls_b))
                out_sub = full_fn(*sub)
                zs = _zeros()
                if _PC.pallas_compact_enabled():
                    z_l, z_def = jax.tree_util.tree_flatten(zs)
                    o_l = jax.tree_util.tree_leaves(out_sub)
                    sc_l = _PC.fused_scatter_pallas(idx, tuple(z_l), tuple(o_l))
                    return jax.tree_util.tree_unflatten(z_def, sc_l)
                # Fill slots repeat element 0 (an identical recomputation), so duplicate writes agree.
                return jax.tree_util.tree_map(
                    lambda z, o: z.at[idx].set(o, mode="promise_in_bounds"), zs, out_sub
                )

            out = jax.lax.switch(
                jnp.where(cnt == 0, 0, jnp.where(cnt <= k, 1, 2)),
                [lambda _: _zeros(), _compact, lambda _: full_fn(*ls)],
                None,
            )
        return out, jax.tree_util.tree_map(lambda _: True, out)

    return _cm(pred, *call_leaves)


def compact_gwhen(pred, fn, operand, min_k: int = 16, frac: int = 8):
    """Per element exactly ``gwhen(pred, fn, operand)`` (``fn(operand)`` where ``pred``, else ``operand``).

    Under vmap ``fn`` only runs on the elements with ``pred`` set: they are gathered in chunks of
    K = max(min_k, B // frac) slots and the results scattered back over ``operand`` (a while loop over
    ceil(count / K) chunks, usually one; none when no element needs it). A single traced copy of ``fn``
    (no full-batch fallback branch). Unused slots repeat a selected element, so duplicate scatter writes
    carry identical values. ``fn`` may close over batched values (they are hoisted with closure_convert
    and gathered with the operand); its output must have the operand's structure and dtypes.
    Passthrough operand leaves (unmodified by ``fn``) bypass the while-loop carry and scatter-back;
    unused operand leaves bypass gather as well."""
    if _COMPACT_FRAC_ENV > 0:
        frac = _COMPACT_FRAC_ENV
    pred = jnp.asarray(pred, dtype=jnp.bool_)
    op_leaves, op_def = jax.tree_util.tree_flatten(operand)
    n_op = len(op_leaves)
    # Trace fn once; every closed-over value (batched tracers included) becomes an explicit const input.
    from jaxcom.mechanics.r3cache import suppress as _r3_suppress
    with _r3_suppress():
        closed = jax.make_jaxpr(lambda *ls: jax.tree_util.tree_leaves(fn(jax.tree_util.tree_unflatten(op_def, list(ls)))))(*op_leaves)
    consts = list(closed.consts)

    if _COMPACT_PRUNE:
        invars = closed.jaxpr.invars
        outvars = closed.jaxpr.outvars
        mod_idxs = [i for i in range(n_op) if outvars[i] is not invars[i]]
        if not mod_idxs:
            return operand
        used_ids = {id(v) for eq in closed.jaxpr.eqns for v in eq.invars}
        for i in mod_idxs:
            used_ids.add(id(outvars[i]))
        read_idxs = [i for i in range(n_op) if id(invars[i]) in used_ids]
        pruned_jaxpr = closed.jaxpr.replace(
            invars=[invars[i] for i in read_idxs],
            outvars=[outvars[i] for i in mod_idxs],
            debug_info=_prune_debug_info(closed.jaxpr),
        )
    else:
        mod_idxs = list(range(n_op))
        read_idxs = list(range(n_op))
        pruned_jaxpr = closed.jaxpr

    n_mod = len(mod_idxs)
    mod_set = set(mod_idxs)
    extra_read_idxs = [i for i in read_idxs if i not in mod_set]
    pos_map = {i: idx for idx, i in enumerate(mod_idxs)}
    for idx, i in enumerate(extra_read_idxs):
        pos_map[i] = n_mod + idx
    read_arg_pos = tuple(pos_map[i] for i in read_idxs)
    const_start = n_mod + len(extra_read_idxs)
    n_read = len(read_idxs)
    mod_dtypes = tuple(jnp.asarray(op_leaves[i]).dtype for i in mod_idxs)

    def _f(*rc_ls):
        out_l = jax.core.eval_jaxpr(pruned_jaxpr, list(rc_ls[n_read:]), *rc_ls[:n_read])
        return tuple(jnp.asarray(o).astype(dt) for o, dt in zip(out_l, mod_dtypes))

    @custom_vmap
    def _cg(p, *ls):
        def _t(a):
            rc = tuple(a[k] for k in read_arg_pos) + tuple(a[const_start:])
            return _f(*rc)

        return jax.lax.cond(p, _t, lambda a: tuple(jnp.asarray(a[k]).astype(dt) for k, dt in enumerate(mod_dtypes)), ls)

    @_cg.def_vmap
    def _cg_rule(axis_size, in_batched, p, *ls):
        p_b, ls_b = in_batched[0], in_batched[1:]
        bsz = axis_size
        rc_pos = read_arg_pos + tuple(range(const_start, len(ls)))
        rc_ls = tuple(ls[k] for k in rc_pos)
        rc_b = tuple(ls_b[k] for k in rc_pos)
        f_v = jax.vmap(_f, in_axes=tuple(0 if b else None for b in rc_b))
        outs0 = tuple(
            jnp.asarray(l).astype(dt) if b else jnp.broadcast_to(jnp.asarray(l).astype(dt), (bsz,) + jnp.shape(l))
            for l, b, dt in zip(ls[:n_mod], ls_b[:n_mod], mod_dtypes)
        )
        if not p_b:
            outs = jax.lax.cond(p, lambda _: f_v(*rc_ls), lambda _: outs0, None)
            return outs, (True,) * n_mod

        eff_min_k = max(min_k, _COMPACT_MIN_K) if _COMPACT_MIN_K > 0 else min_k
        k = min(bsz, max(eff_min_k, bsz // frac))
        if k >= bsz:
            def _run_full(_):
                res = f_v(*rc_ls)
                return tuple(
                    jnp.where(p.reshape((bsz,) + (1,) * (o.ndim - 1)), r, o)
                    for o, r in zip(outs0, res)
                )

            outs = jax.lax.cond(jnp.any(p), _run_full, lambda _: outs0, None)
            return outs, (True,) * n_mod

        n_chunks = -(-bsz // k)
        idx_all, cnt = fast_nonzero_1d(p, n_chunks * k)
        iota_k = jnp.arange(k, dtype=jnp.int32)
        use_pallas = _PC.pallas_compact_enabled()

        def _body(c):
            j, outs = c
            base = j * k
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            # Pad inactive tail slots with sl[0] (current chunk's first active index, strictly
            # disjoint from chunks 0..j-1), so reading modified leaves from loop-carry `outs`
            # is bit-identical to reading `outs0` and lets XLA alias `outs0 -> outs` in-place!
            sel = jnp.where(base + iota_k < cnt, sl, sl[0])
            if _COMPACT_INPLACE_READ:
                rc_cur = tuple(outs[idx] if (idx < n_mod and b) else ls[idx] for idx, b in zip(rc_pos, rc_b))
            else:
                rc_cur = rc_ls
            if use_pallas:
                sub = _PC.fused_gather_pallas(sel, rc_cur, rc_b)
            else:
                sub = tuple(l.at[sel].get(mode="promise_in_bounds") if b else l for l, b in zip(rc_cur, rc_b))
            res = f_v(*sub)
            if use_pallas:
                next_outs = _PC.fused_scatter_pallas(sel, outs, res)
            else:
                next_outs = tuple(o.at[sel].set(r, mode="promise_in_bounds") for o, r in zip(outs, res))
            return j + jnp.int32(1), next_outs

        _, outs = jax.lax.while_loop(lambda c: c[0] * k < cnt, _body, (jnp.int32(0), outs0))
        return outs, (True,) * n_mod

    mod_out = _cg(pred, *(op_leaves[i] for i in mod_idxs), *(op_leaves[i] for i in extra_read_idxs), *consts)
    out_l = list(op_leaves)
    for pos, i in enumerate(mod_idxs):
        out_l[i] = mod_out[pos]
    return jax.tree_util.tree_unflatten(op_def, out_l)


def _index_mask(shape, idx):
    """Bool mask over the leading len(idx) dims of `shape` selecting the single element idx (scalar ints).
    Same index semantics as ``x.at[idx]`` (negative indices wrap once; out-of-range selects nothing)."""
    if not isinstance(idx, tuple):
        idx = (idx,)
    lead = tuple(shape[: len(idx)])
    mask = None
    for ax, i in enumerate(idx):
        i = jnp.asarray(i)
        assert i.ndim == 0, "set_at/add_at expect scalar indices"
        i = i.astype(jnp.int32)
        n = lead[ax]
        i = jnp.where(i < 0, i + n, i)
        m = jax.lax.broadcasted_iota(jnp.int32, lead, ax) == i
        mask = m if mask is None else (mask & m)
    return mask.reshape(lead + (1,) * (len(shape) - len(lead)))


def set_at(x, idx, v):
    """Fusion-friendly ``x.at[idx].set(v)`` for scalar indices (elementwise select instead of a scatter)."""
    x = jnp.asarray(x)
    v = jnp.asarray(v).astype(x.dtype)
    return jnp.where(_index_mask(x.shape, idx), v, x)


def add_at(x, idx, v):
    """Fusion-friendly ``x.at[idx].add(v)`` for scalar indices."""
    x = jnp.asarray(x)
    v = jnp.asarray(v).astype(x.dtype)
    return jnp.where(_index_mask(x.shape, idx), x + v, x)


def set_col_at(x, col_idx, v):
    """Fusion-friendly ``x.at[:, col_idx].set(v)`` for 2D arrays and scalar ``col_idx``."""
    x = jnp.asarray(x)
    v = jnp.asarray(v).astype(x.dtype)
    c = jnp.asarray(col_idx, dtype=jnp.int32)
    n = x.shape[1]
    c = jnp.where(c < 0, c + n, c)
    m = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1) == c
    return jnp.where(m, v[:, None], x)


def add_col_at(x, col_idx, v):
    """Fusion-friendly ``x.at[:, col_idx].add(v)`` for 2D arrays and scalar ``col_idx``."""
    x = jnp.asarray(x)
    v = jnp.asarray(v).astype(x.dtype)
    c = jnp.asarray(col_idx, dtype=jnp.int32)
    n = x.shape[1]
    c = jnp.where(c < 0, c + n, c)
    m = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1) == c
    return jnp.where(m, x + v[:, None], x)


_FP_DY = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
_FP_DX = jnp.array([0, 1, 0, 1], dtype=jnp.int32)


def stamp_grid_unit(grid: jnp.ndarray, pos: jnp.ndarray, is_large: jnp.ndarray, val: jnp.ndarray) -> jnp.ndarray:
    """Write ``val`` into ``grid`` at ``pos`` and, if ``is_large``, all 4 tiles of the 2x2 footprint."""
    h, w = grid.shape
    y0, x0 = pos[0], pos[1]
    y1 = jnp.minimum(h - 1, y0 + 1)
    x1 = jnp.minimum(w - 1, x0 + 1)
    ys = jax.lax.broadcasted_iota(jnp.int32, (h, w), 0)
    xs = jax.lax.broadcasted_iota(jnp.int32, (h, w), 1)
    in_1 = (ys == y0) & (xs == x0)
    in_4 = ((ys == y0) | (ys == y1)) & ((xs == x0) | (xs == x1))
    m = jnp.where(is_large, in_4, in_1)
    return jnp.where(m, jnp.asarray(val, dtype=grid.dtype), grid)


def _footprint_bitmask_2d(h: int, w: int, pos: jnp.ndarray, is_large: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """(H, W) uint32 bitmask: bit i is 1 iff mask[i] and unit i's 1x1 or 2x2 footprint covers (y, x). Exact for N <= 32."""
    n = mask.shape[0]
    py = pos[:, 0].astype(jnp.int32)
    px = pos[:, 1].astype(jnp.int32)
    y0 = jnp.clip(py, 0, h - 1)
    x0 = jnp.clip(px, 0, w - 1)
    y1 = jnp.clip(py + 1, 0, h - 1)
    x1 = jnp.clip(px + 1, 0, w - 1)
    bits = jnp.where(mask, jnp.uint32(1) << jnp.arange(n, dtype=jnp.uint32), jnp.uint32(0))
    ys = jnp.arange(h, dtype=jnp.int32)[None, :]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    y_m = (ys == y0[:, None]) | (is_large[:, None] & (ys == y1[:, None]))
    x_m = (xs == x0[:, None]) | (is_large[:, None] & (xs == x1[:, None]))
    row_m = jax.lax.reduce(jnp.where(y_m, bits[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
    col_m = jax.lax.reduce(jnp.where(x_m, bits[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
    return row_m[:, None] & col_m[None, :]


def clear_grid_footprint(grid: jnp.ndarray, pos: jnp.ndarray, is_large: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Vectorised clear of 1 tile (small) or 4 tiles (2x2 large) for every unit with ``mask[i]``."""
    h, w = grid.shape
    if mask.shape[0] <= 32:
        return jnp.where(_footprint_bitmask_2d(h, w, pos, is_large, mask) != jnp.uint32(0), jnp.int8(-1), grid)
    ys = jnp.clip(pos[:, 0:1] + _FP_DY[None, :], 0, h - 1)  # (N, 4)
    xs = jnp.clip(pos[:, 1:2] + _FP_DX[None, :], 0, w - 1)  # (N, 4)
    tile_ok = mask[:, None] & (
        jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | is_large[:, None]
    )
    hit = jnp.zeros((h, w), dtype=jnp.int8).at[ys.reshape(-1), xs.reshape(-1)].max(tile_ok.reshape(-1).astype(jnp.int8))
    return jnp.where(hit > 0, jnp.int8(-1), grid)


def last_writer_footprint_map(shape, pos: jnp.ndarray, is_large: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """(H, W) int32 map of highest unit index occupying each tile (including 4-tile 2x2 footprints)."""
    h, w = shape
    n = mask.shape[0]
    if n <= 32:
        m = _footprint_bitmask_2d(h, w, pos, is_large, mask)
        return jnp.int32(31) - jax.lax.clz(m).astype(jnp.int32)
    ys = jnp.clip(pos[:, 0:1] + _FP_DY[None, :], 0, h - 1)  # (N, 4)
    xs = jnp.clip(pos[:, 1:2] + _FP_DX[None, :], 0, w - 1)  # (N, 4)
    tile_ok = mask[:, None] & (
        jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | is_large[:, None]
    )
    uids = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32)[:, None], (n, 4))
    cand = jnp.where(tile_ok, uids, jnp.int32(-1))
    return jnp.full((h, w), -1, dtype=jnp.int32).at[ys.reshape(-1), xs.reshape(-1)].max(cand.reshape(-1))


def any_footprint_tile(bool_map: jnp.ndarray, pos: jnp.ndarray, is_large: jnp.ndarray) -> jnp.ndarray:
    """Check if ``bool_map`` is True on ``pos`` or (when ``is_large``) any of its 4 footprint tiles.
    Works for both scalar unit pos ``(2,)`` and batched ``(N, 2)``."""
    h, w = bool_map.shape
    y0, x0 = pos[..., 0], pos[..., 1]
    y1 = jnp.minimum(h - 1, y0 + 1)
    x1 = jnp.minimum(w - 1, x0 + 1)
    v0 = bool_map[y0, x0]
    v_all = v0 | bool_map[y0, x1] | bool_map[y1, x0] | bool_map[y1, x1]
    return jnp.where(is_large, v_all, v0)
