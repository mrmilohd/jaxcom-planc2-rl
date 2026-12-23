"""Bit-exact unit tests for R5.5: compact_gwhen/compact_map leaf pruning and fast sync_inventory."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.mechanics import batching as B
from jaxcom.mechanics import inventory as INV
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


def _ref_compact_gwhen(pred, fn, operand):
    pred = jnp.asarray(pred, dtype=jnp.bool_)
    return jax.lax.cond(pred, fn, lambda x: x, operand)


def test_compact_gwhen_pruning_bitexact():
    rng = np.random.default_rng(123)

    for bsz in (4, 24, 48):
        a = jnp.asarray(rng.integers(-10, 10, size=(bsz, 4), dtype=np.int32))
        b = jnp.asarray(rng.integers(-10, 10, size=(bsz, 8), dtype=np.int32))
        c = jnp.asarray(rng.integers(-10, 10, size=(bsz, 6, 6), dtype=np.int16))
        d = jnp.asarray(rng.integers(-10, 10, size=(bsz, 3), dtype=np.int32))
        e = jnp.asarray(rng.integers(-10, 10, size=(bsz, 2), dtype=np.int8))
        ext = jnp.asarray(rng.integers(1, 5, size=(bsz, 4), dtype=np.int32))
        unbatched_c = jnp.int32(7)

        def fn_complex(op):
            # a: read & modified; b: read-only inside cond; c: completely unused & untouched;
            # d: write-only (overwritten without reading d); e: swapped/derived from b
            aa, bb, cc, dd, ee = op
            aa2 = jax.lax.cond(
                aa[0] > 0,
                lambda x: x + bb[:4] + ext + unbatched_c,
                lambda x: x - unbatched_c,
                aa,
            )
            dd2 = jnp.stack([bb[0], bb[1], bb[2]]).astype(jnp.int32)
            return (aa2, bb, cc, dd2, ee)

        for pattern in ("none", "one", "half", "all", "boundary"):
            if pattern == "none":
                p = jnp.zeros((bsz,), dtype=jnp.bool_)
            elif pattern == "one":
                p_np = np.zeros((bsz,), dtype=bool)
                p_np[bsz // 2] = True
                p = jnp.asarray(p_np)
            elif pattern == "half":
                p = jnp.asarray(rng.random(bsz) < 0.5)
            elif pattern == "all":
                p = jnp.ones((bsz,), dtype=jnp.bool_)
            else:
                p_np = np.zeros((bsz,), dtype=bool)
                p_np[: min(bsz, 16)] = True
                p = jnp.asarray(p_np)

            def run_opt(p_, a_, b_, c_, d_, e_, ext_):
                def _f(op):
                    aa, bb, cc, dd, ee = op
                    aa2 = jax.lax.cond(
                        aa[0] > 0,
                        lambda x: x + bb[:4] + ext_ + unbatched_c,
                        lambda x: x - unbatched_c,
                        aa,
                    )
                    dd2 = jnp.stack([bb[0], bb[1], bb[2]]).astype(jnp.int32)
                    return (aa2, bb, cc, dd2, ee)

                return B.compact_gwhen(p_, _f, (a_, b_, c_, d_, e_), min_k=8, frac=4)

            def run_ref(p_, a_, b_, c_, d_, e_, ext_):
                def _f(op):
                    aa, bb, cc, dd, ee = op
                    aa2 = jax.lax.cond(
                        aa[0] > 0,
                        lambda x: x + bb[:4] + ext_ + unbatched_c,
                        lambda x: x - unbatched_c,
                        aa,
                    )
                    dd2 = jnp.stack([bb[0], bb[1], bb[2]]).astype(jnp.int32)
                    return (aa2, bb, cc, dd2, ee)

                return _ref_compact_gwhen(p_, _f, (a_, b_, c_, d_, e_))

            got = jax.jit(jax.vmap(run_opt))(p, a, b, c, d, e, ext)
            ref = jax.jit(jax.vmap(run_ref))(p, a, b, c, d, e, ext)
            for g, r in zip(got, ref):
                np.testing.assert_array_equal(np.asarray(g), np.asarray(r))
                assert g.dtype == r.dtype

        # Also test unbatched predicate inside vmap and leaf swap
        def run_swap(p_, x_, y_):
            return B.compact_gwhen(p_, lambda op: (op[1], op[0]), (x_, y_), min_k=8, frac=4)

        for pv in (False, True):
            got = jax.jit(jax.vmap(run_swap, in_axes=(None, 0, 0)))(jnp.bool_(pv), a, a + 3)
            ref = (a + 3, a) if pv else (a, a + 3)
            for g, r in zip(got, ref):
                np.testing.assert_array_equal(np.asarray(g), np.asarray(r))

        # Test no-op (0 modified leaves)
        got_noop = jax.jit(jax.vmap(lambda p_, a_, b_: B.compact_gwhen(p_, lambda op: op, (a_, b_))))(
            jnp.ones((bsz,), jnp.bool_), a, b
        )
        np.testing.assert_array_equal(np.asarray(got_noop[0]), np.asarray(a))
        np.testing.assert_array_equal(np.asarray(got_noop[1]), np.asarray(b))


def test_compact_map_pruning_bitexact():
    rng = np.random.default_rng(456)
    bsz = 32
    x = jnp.asarray(rng.integers(0, 100, size=(bsz, 4), dtype=np.int32))
    unused = jnp.asarray(rng.integers(0, 100, size=(bsz, 8, 8), dtype=np.int32))
    for frac_p in (0.0, 0.1, 0.7, 1.0):
        p = jnp.asarray(rng.random(bsz) < frac_p)

        def fn(a, u):
            return a * 2 + 1, a - 3

        got = jax.jit(jax.vmap(lambda p_, a_, u_: B.compact_map(p_, fn, a_, u_, min_k=8, frac=4)))(p, x, unused)
        ref = jax.vmap(fn)(x, unused)
        for g, r in zip(got, ref):
            mask = np.asarray(p)
            np.testing.assert_array_equal(np.asarray(g)[mask], np.asarray(r)[mask])


def test_sync_inventory_bitexact_randomized():
    env = JaxComEnv(height=12, width=12)
    params = EnvParams(rules=load_openxcom_rules(), enable_full_inventory=True)
    key = jax.random.PRNGKey(0)
    rng = np.random.default_rng(789)
    bsz = 32
    keys = jax.random.split(key, bsz)
    _, states = jax.vmap(env.reset, in_axes=(0, None))(keys, params)

    # Mutate counts and left-hand slots to exercise: no-op, surplus-only, missing-only,
    # simultaneous surplus + missing across kinds, left-hand removal, and ground items.
    def make_mutated(st, seed_idx):
        # build numpy arrays for varied scenarios
        he = np.asarray(st.unit_he_grenades).copy()
        sm = np.asarray(st.unit_smoke_grenades).copy()
        fl = np.asarray(st.unit_flares).copy()
        cl = np.asarray(st.unit_spare_clips).copy()
        pm = np.asarray(st.unit_prox_mines).copy()
        mk = np.asarray(st.unit_medikit).copy()
        lh = np.asarray(st.unit_lhand).copy()
        for i in range(bsz):
            mode = i % 5
            if mode == 0:
                pass  # exact match (no-op)
            elif mode == 1:
                # surplus only (consume items, with lh set to a valid slot)
                he[i] = np.maximum(0, he[i] - 1)
                cl[i] = np.maximum(0, cl[i] - 2)
                lh[i] = np.where(np.asarray(st.unit_item_kind[i, :, 0]) >= 0, 0, -1).astype(np.int8)
            elif mode == 2:
                # missing only (add items)
                he[i] = np.minimum(6, he[i] + 2)
                sm[i] = np.minimum(6, sm[i] + 1)
            elif mode == 3:
                # simultaneous surplus on one kind + missing on another kind
                cl[i] = np.maximum(0, cl[i] - 1)
                fl[i] = np.minimum(6, fl[i] + 2)
                pm[i] = np.minimum(6, pm[i] + 1)
                lh[i] = np.int8(1)
            else:
                # zero everything out + give medikit
                he[i] = 0
                sm[i] = 0
                fl[i] = 0
                mk[i] = 1
        return st.replace(
            unit_he_grenades=jnp.asarray(he),
            unit_smoke_grenades=jnp.asarray(sm),
            unit_flares=jnp.asarray(fl),
            unit_spare_clips=jnp.asarray(cl),
            unit_prox_mines=jnp.asarray(pm),
            unit_medikit=jnp.asarray(mk),
            unit_lhand=jnp.asarray(lh),
        )

    st_mut = make_mutated(states, 0)
    m_units = int(states.unit_alive.shape[1])
    uids = jnp.asarray(rng.integers(0, m_units, size=(bsz,), dtype=np.int32))

    # Compare _SYNC_INV_FAST=True vs _SYNC_INV_FAST=False (exact reference loop)
    def run_sync(st, u_arg, fast_flag):
        old = INV._SYNC_INV_FAST
        INV._SYNC_INV_FAST = fast_flag
        try:
            if u_arg is None:
                return jax.jit(jax.vmap(lambda s: INV.sync_inventory(s, params, uid=None)))(st)
            return jax.jit(jax.vmap(lambda s, u: INV.sync_inventory(s, params, uid=u)))(st, u_arg)
        finally:
            INV._SYNC_INV_FAST = old

    # 1. Mixed batch (both surplus & missing present in batch)
    for u_arg in (uids, None):
        got = run_sync(st_mut, u_arg, True)
        ref = run_sync(st_mut, u_arg, False)
        for f in ("unit_inv_slot", "unit_item_kind", "unit_item_cell", "unit_item_ammo", "unit_lhand"):
            np.testing.assert_array_equal(np.asarray(getattr(got, f)), np.asarray(getattr(ref, f)), err_msg=f"{f} u={u_arg is not None}")

    # 2. Surplus-only batch (exercises fast _remove_surplus_all branch with batch_any(any_missing)==False)
    st_surplus = states.replace(
        unit_he_grenades=jnp.maximum(0, states.unit_he_grenades - 1),
        unit_spare_clips=jnp.maximum(0, states.unit_spare_clips - 2),
        unit_lhand=jnp.full_like(states.unit_lhand, 2),
    )
    for u_arg in (uids, None):
        got = run_sync(st_surplus, u_arg, True)
        ref = run_sync(st_surplus, u_arg, False)
        for f in ("unit_inv_slot", "unit_item_kind", "unit_item_cell", "unit_item_ammo", "unit_lhand"):
            np.testing.assert_array_equal(np.asarray(getattr(got, f)), np.asarray(getattr(ref, f)), err_msg=f"surplus {f}")
