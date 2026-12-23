"""Packed internal view of EnvState used inside JaxComEnv.step (pure performance, values bit-identical).

EnvState has ~106 array leaves (38 per-unit vectors, 42 stat counters, ...). Every batch-gated conditional
in the vmapped step has to copy (untaken) or select (taken) each leaf it may modify, one tiny kernel per
leaf. PackedState stores
  * all per-unit (MAX_UNITS,) / (MAX_UNITS, k) integer & bool fields as rows of ONE int32 array "U",
  * all int32 stat counters as rows of ONE int32 array "S" (float tu_reserved_sum stays separate),
  * the 6 turn/episode scalars as ONE int32 vector "G",
and keeps the large (H, W) maps / FoW / rng as their own leaves. It exposes exactly the EnvState
attribute / ``.replace`` / ``.stats.replace`` interface (reads return the original dtype and shape), so the
mechanics code runs unchanged on it. All conversions are exact (int8 / uint8 / int16 / bool values
round-trip through int32 losslessly).
"""

from __future__ import annotations

import dataclasses
import os
import types
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap
import numpy as np

from jaxcom.state import EnvState, TacticalStats

_SCALAR_FIELDS = ("active_team", "turn_count", "team_step_count", "total_steps", "done", "winner")
_STATS_FLOAT = ("tu_reserved_sum",)
_UNIT_DIRECT = ("unit_grid", "unit_visible", "unit_spotted_ever", "unit_grid_3d", "unit_visible_3d", "unit_was_hit_by")
# (MAX_UNITS, MAX_ITEMS) inventory arrays (full_inventory): packed as ONE int32 (5, MAX_UNITS, MAX_ITEMS) array "__INV"
# instead of 5 * MAX_ITEMS rows of "__U" (agyspeed_c 0f7484d): reads need no transpose, __U stays small.
_INV_FIELDS = ("unit_inv_slot", "unit_item_kind", "unit_item_cell", "unit_item_ammo", "unit_item_gpos")
_PACK_INV = os.environ.get("JAXCOM_PACKED_INV", "1") != "0"

_ROW_DUS = os.environ.get("JAXCOM_PACKED_DUS", "1") != "0"
_TRUE_DUS = os.environ.get("JAXCOM_PACKED_TRUE_DUS", "1") != "0"
_MAX_DUS_RUNS = int(os.environ.get("JAXCOM_PACKED_DUS_RUNS", "4"))


def _dus_dim(A, chunk, r0: int, axis: int = 0):
    """Exact ``lax.dynamic_update_slice_in_dim(A, chunk, r0, axis=axis)`` that stays a true
    ``dynamic_update_slice`` under ``jax.vmap`` (recursively across nested vmaps) instead of
    lowering via JAX's default vmap rule into ``lax.scatter`` (R11.7: eliminates 319 scatters/step)."""
    @custom_vmap
    def _op(a, c):
        return jax.lax.dynamic_update_slice_in_dim(a, c, r0, axis=axis)

    @_op.def_vmap
    def _op_vmap(axis_size, in_batched, a, c):
        ab, cb = in_batched
        if not ab:
            a = jnp.broadcast_to(a, (axis_size,) + a.shape)
        if not cb:
            c = jnp.broadcast_to(c, (axis_size,) + c.shape)
        return _dus_dim(a, c, r0, axis=axis + 1), True

    return _op(A, chunk)


def _layout(state: EnvState):
    """Static layout (hashable) derived from an EnvState's field shapes/dtypes."""
    n_units = state.unit_alive.shape[0]
    u_rows, inv_rows, g_rows, s_rows, direct, none_fields = [], [], [], [], [], []
    r = 0
    inv_tail = None
    for f in dataclasses.fields(EnvState):
        name = f.name
        if name == "stats":
            continue
        x = getattr(state, name)
        if x is None:
            none_fields.append(name)
            continue
        dt = np.dtype(x.dtype).name
        if name in _SCALAR_FIELDS:
            g_rows.append((name, len(g_rows), dt))
        elif (_PACK_INV and name in _INV_FIELDS and x.ndim == 2 and x.shape[0] == n_units and x.dtype != jnp.float32
              and (inv_tail is None or x.shape[1] == inv_tail)):
            inv_tail = x.shape[1]
            inv_rows.append((name, len(inv_rows), dt))
        elif name.startswith("unit_") and name not in _UNIT_DIRECT:
            assert x.shape[0] == n_units and x.ndim <= 2 and x.dtype != jnp.float32, name
            k = 1 if x.ndim == 1 else x.shape[1]
            u_rows.append((name, r, k, dt, x.ndim))
            r += k
        else:
            direct.append(name)
    for f in dataclasses.fields(TacticalStats):
        x = getattr(state.stats, f.name)
        if f.name in _STATS_FLOAT:
            continue
        assert x.dtype == jnp.int32 and x.shape == (2,), f.name
        s_rows.append(f.name)
    return (tuple(u_rows), r, tuple(inv_rows), tuple(g_rows), tuple(s_rows), tuple(direct), tuple(none_fields))


_INDEX_CACHE: dict = {}


def _index(layout):
    idx = _INDEX_CACHE.get(layout)
    if idx is None:
        u_rows, _, inv_rows, g_rows, s_rows, direct, none_fields = layout
        idx = {
            "U": {name: (r, k, dt, nd) for name, r, k, dt, nd in u_rows},
            "INV": {name: (i, dt) for name, i, dt in inv_rows},
            "G": {name: (i, dt) for name, i, dt in g_rows},
            "S": {name: i for i, name in enumerate(s_rows)},
            "D": set(direct),
            "N": set(none_fields),
        }
        _INDEX_CACHE[layout] = idx
    return idx


def _to_i32(x):
    arr = jnp.asarray(x)
    return arr if arr.dtype == jnp.int32 else arr.astype(jnp.int32)


def _same_trace(val, ref) -> bool:
    """True iff caching `val` alongside `ref` cannot leak a nested JAX tracer."""
    return type(val) is type(ref) and getattr(val, "_trace", None) is getattr(ref, "_trace", None)


def _set_row_blocks(A, blocks):
    """Replace contiguous row ranges `blocks = [(start_row, width, blk_arr), ...]` in `A` (axis 0).

    - When updated rows group into <= _MAX_DUS_RUNS contiguous runs (and don't overwrite all of `A`),
      applies one `dynamic_update_slice_in_dim` per run (in-place when `A` is dead afterwards), with
      zero intermediate row slicing or stacking for single-block runs (e.g. `unit_tu` or `unit_inv_slot`).
    - Otherwise assembles untouched slices of `A` interleaved with the updated blocks via a single
      `jnp.concatenate` (avoiding 100+ individual row slices and stacks).
    """
    blocks.sort(key=lambda b: b[0])
    # Merge adjacent blocks into contiguous runs: [(run_start, run_end, [blk, ...]), ...]
    runs = []
    tot_rows = 0
    for r, k, blk in blocks:
        tot_rows += k
        if runs and runs[-1][1] == r:
            runs[-1][1] = r + k
            runs[-1][2].append(blk)
        else:
            runs.append([r, r + k, [blk]])

    n_rows = A.shape[0]
    if _ROW_DUS and tot_rows < n_rows and len(runs) <= _MAX_DUS_RUNS:
        for r0, _, blks in runs:
            chunk = blks[0] if len(blks) == 1 else jnp.concatenate(blks, axis=0)
            if _TRUE_DUS:
                A = _dus_dim(A, chunk, r0, axis=0)
            else:
                A = jax.lax.dynamic_update_slice_in_dim(A, chunk, r0, axis=0)
        return A

    parts = []
    cur = 0
    for r0, r1, blks in runs:
        if r0 > cur:
            parts.append(A[cur:r0])
        parts.extend(blks)
        cur = r1
    if cur < n_rows:
        parts.append(A[cur:n_rows])
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)


@jax.tree_util.register_pytree_node_class
class PackedStats:
    """TacticalStats view over the packed int32 (n_stats, 2) array + float tu_reserved_sum."""

    __slots__ = ("_S", "_F", "_layout", "_cache")

    def __init__(self, S, F, layout):
        object.__setattr__(self, "_S", S)
        object.__setattr__(self, "_F", F)
        object.__setattr__(self, "_layout", layout)
        object.__setattr__(self, "_cache", {})

    def tree_flatten(self):
        return (self._S, self._F), self._layout

    @classmethod
    def tree_unflatten(cls, layout, leaves):
        return cls(leaves[0], leaves[1], layout)

    def __getattr__(self, name):
        if name == "tu_reserved_sum":
            return self._F
        cache = self._cache
        hit = cache.get(name)
        if hit is not None:
            return hit
        i = _index(self._layout)["S"][name]
        S = self._S
        val = S[i]
        if _same_trace(val, S):
            cache[name] = val
        return val

    def replace(self, **kw):
        sidx = _index(self._layout)["S"]
        cache = self._cache
        F = self._F
        S = self._S
        blocks = []
        tail_shape = S.shape[1:]
        for k, v in kw.items():
            if k == "tu_reserved_sum":
                F = v
            else:
                if k in cache and v is cache[k]:
                    continue
                i = sidx[k]
                blk = jnp.reshape(jnp.broadcast_to(_to_i32(v), tail_shape), (1,) + tail_shape)
                blocks.append((i, 1, blk))
        if blocks:
            S = _set_row_blocks(S, blocks)
        return PackedStats(S, F, self._layout)

    def unpack(self) -> TacticalStats:
        kw = {f.name: getattr(self, f.name) for f in dataclasses.fields(TacticalStats)}
        return TacticalStats(**kw)


@jax.tree_util.register_pytree_node_class
class PackedState:
    """EnvState-compatible packed view (see module docstring)."""

    __slots__ = ("_d", "_layout", "_cache")

    def __init__(self, d, layout):
        object.__setattr__(self, "_d", d)
        object.__setattr__(self, "_layout", layout)
        object.__setattr__(self, "_cache", {})

    def tree_flatten(self):
        keys = tuple(sorted(self._d))
        return tuple(self._d[k] for k in keys), (keys, self._layout)

    @classmethod
    def tree_unflatten(cls, aux, leaves):
        keys, layout = aux
        return cls(dict(zip(keys, leaves)), layout)

    def __getattr__(self, name):
        cache = self._cache
        hit = cache.get(name)
        if hit is not None:
            return hit
        d = self._d
        idx = _index(self._layout)
        if name in idx["N"]:
            return None
        if name in idx["D"]:
            return d[name]
        if name in idx["U"]:
            r, k, dt, nd = idx["U"][name]
            U = d["__U"]
            if nd == 1:
                raw = U[r]
                val = raw if dt == "int32" else raw.astype(dt)
            else:
                raw = jnp.swapaxes(U[r : r + k], 0, 1)
                val = raw if dt == "int32" else raw.astype(dt)
            if _same_trace(val, U):
                cache[name] = val
            return val
        if name in idx["INV"]:
            i, dt = idx["INV"][name]
            return d["__INV"][i].astype(dt)
        if name in idx["G"]:
            i, dt = idx["G"][name]
            G = d["__G"]
            raw = G[i]
            val = raw if dt == "int32" else raw.astype(dt)
            if _same_trace(val, G):
                cache[name] = val
            return val
        if name == "stats":
            return PackedStats(d["__S"], d["__SF"], self._layout)
        raise AttributeError(name)

    def replace(self, **kw):
        idx = _index(self._layout)
        cache = self._cache
        d = dict(self._d)
        U = d["__U"]
        G = d["__G"]
        u_tail = U.shape[1:]
        g_tail = G.shape[1:]
        u_blocks = []
        g_blocks = []
        inv_blocks = []
        for k, v in kw.items():
            if k in idx["N"]:
                assert v is None, f"Cannot set None-layout field {k} to non-None inside PackedState"
            elif k in idx["D"]:
                d[k] = v
            elif k in idx["U"]:
                if k in cache and v is cache[k]:
                    continue
                r, kk, _dt, nd = idx["U"][k]
                v32 = _to_i32(v)
                if nd == 1:
                    blk = jnp.reshape(jnp.broadcast_to(v32, u_tail), (1,) + u_tail)
                else:
                    blk = jnp.swapaxes(v32, 0, 1)
                u_blocks.append((r, kk, blk))
            elif k in idx["INV"]:
                inv_blocks.append((idx["INV"][k][0], 1, _to_i32(v)[None]))
            elif k in idx["G"]:
                if k in cache and v is cache[k]:
                    continue
                i = idx["G"][k][0]
                blk = jnp.reshape(jnp.broadcast_to(_to_i32(v), g_tail), (1,) + g_tail)
                g_blocks.append((i, 1, blk))
            elif k == "stats":
                d["__S"] = v._S
                d["__SF"] = v._F
            else:
                raise AttributeError(k)
        if u_blocks:
            d["__U"] = _set_row_blocks(U, u_blocks)
        if g_blocks:
            d["__G"] = _set_row_blocks(G, g_blocks)
        if inv_blocks:
            d["__INV"] = _set_row_blocks(d["__INV"], inv_blocks)
        return PackedState(d, self._layout)

    def unpack(self, salt: int = 0) -> EnvState:
        # Adding an opaque int32 zero lets XLA emit all field extractions as one multi-output fusion
        # instead of one standalone slice kernel (+ copy) per output leaf. Values are bit-identical.
        # A different ``salt`` gives a distinct (non-CSE-able) zero, i.e. separate output buffers.
        z = jax.lax.optimization_barrier((jnp.zeros((), jnp.int32), jnp.full((), salt, jnp.int32)))[0]
        d = dict(self._d)
        d["__U"] = d["__U"] + z
        if "__INV" in d:
            d["__INV"] = d["__INV"] + z
        d["__G"] = d["__G"] + z
        d["__S"] = d["__S"] + z
        me = PackedState(d, self._layout)
        kw = {}
        for f in dataclasses.fields(EnvState):
            if f.name == "stats":
                kw["stats"] = me.stats.unpack()
            else:
                kw[f.name] = getattr(me, f.name)
        return EnvState(**kw)

    def unpack_info(self, salt: int = 1):
        """Lightweight unpack of only the step info/done fields (G scalars + stats) with a distinct
        optimization barrier so their output buffers stay unaliased from `unpack(salt=0)`, without
        extracting/casting/transposing all ~140 packed `__U` per-unit rows."""
        z = jax.lax.optimization_barrier((jnp.zeros((), jnp.int32), jnp.full((), salt, jnp.int32)))[0]
        G = self._d["__G"] + z
        S = self._d["__S"] + z
        gidx = _index(self._layout)["G"]

        def _g(name):
            i, dt = gidx[name]
            raw = G[i]
            return raw if dt == "int32" else raw.astype(dt)

        return types.SimpleNamespace(
            winner=_g("winner"),
            turn_count=_g("turn_count"),
            total_steps=_g("total_steps"),
            done=_g("done"),
            stats=PackedStats(S, self._d["__SF"], self._layout).unpack(),
        )


def pack_state(state: EnvState) -> PackedState:
    layout = _layout(state)
    u_rows, _n_rows, inv_rows, g_rows, s_rows, direct, _none_fields = layout
    d = {name: getattr(state, name) for name in direct}
    u_blocks = []
    for name, _r, _k, _dt, nd in u_rows:
        x = _to_i32(getattr(state, name))
        if nd == 1:
            u_blocks.append(x[None, :])
        else:
            u_blocks.append(jnp.swapaxes(x, 0, 1))
    d["__U"] = u_blocks[0] if len(u_blocks) == 1 else jnp.concatenate(u_blocks, axis=0)
    if inv_rows:
        d["__INV"] = jnp.stack([_to_i32(getattr(state, name)) for name, _, _ in inv_rows], axis=0)
    d["__G"] = jnp.stack([_to_i32(getattr(state, name)) for name, _, _ in g_rows], axis=0)
    d["__S"] = jnp.stack([_to_i32(getattr(state.stats, name)) for name in s_rows], axis=0)
    d["__SF"] = state.stats.tu_reserved_sum
    return PackedState(d, layout)
