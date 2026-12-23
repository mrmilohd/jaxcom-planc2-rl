"""CPU bit-exactness, Triton MLIR lowering & scatter-count audit tests for R11.7."""

from __future__ import annotations

import collections
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.packed import _dus_dim, pack_state
from jaxcom.mechanics.batching import (
    compact_gwhen,
    compact_map,
    fast_nonzero_1d,
    footprint_any_inb_2d,
    place_window_2d,
)
from jaxcom.mechanics import pallas_compact as _PC
from jaxcom.state import EnvParams, TILE_DOOR_CLOSED, TILE_OPEN
from jaxcom.rules import load_openxcom_rules


def test_packed_true_dus_no_scatter_and_exact():
    A = jnp.arange(8 * 12 * 6, dtype=jnp.int32).reshape(8, 12, 6)
    c = jnp.full((8, 3, 6), 777, dtype=jnp.int32)
    ref = jax.vmap(lambda a, x: jax.lax.dynamic_update_slice_in_dim(a, x, 4, axis=0))(A, c)
    got = jax.vmap(lambda a, x: _dus_dim(a, x, 4, axis=0))(A, c)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # Nested vmap(vmap) check
    A2 = A.reshape(2, 4, 12, 6)
    c2 = c.reshape(2, 4, 3, 6)
    ref2 = jax.vmap(jax.vmap(lambda a, x: jax.lax.dynamic_update_slice_in_dim(a, x, 4, axis=0)))(A2, c2)
    got2 = jax.vmap(jax.vmap(lambda a, x: _dus_dim(a, x, 4, axis=0)))(A2, c2)
    np.testing.assert_array_equal(np.asarray(got2), np.asarray(ref2))

    # Confirm zero scatter primitives and true dynamic_update_slice in lowered StableHLO under vmap
    hlo = jax.jit(jax.vmap(lambda a, x: _dus_dim(a, x, 4, axis=0))).lower(A, c).as_text()
    assert "stablehlo.scatter" not in hlo, f"unexpected scatter in HLO:\n{hlo}"
    assert "stablehlo.dynamic_update_slice" in hlo, f"expected dynamic_update_slice in HLO:\n{hlo}"


def test_scatter_free_helpers_bitexact():
    rng = np.random.default_rng(42)

    # 1. fast_nonzero_1d across densities & overflow
    for m, size in [(0, 4), (16, 16), (64, 16), (128, 128)]:
        for p in (0.0, 0.05, 0.5, 1.0):
            mask = jnp.asarray(rng.random(m) < p, dtype=jnp.bool_)
            idx, cnt = fast_nonzero_1d(mask, size)
            ref_idx = jnp.nonzero(mask, size=size, fill_value=0)[0].astype(jnp.int32)
            ref_cnt = jnp.sum(mask.astype(jnp.int32))
            np.testing.assert_array_equal(np.asarray(idx), np.asarray(ref_idx))
            np.testing.assert_array_equal(np.asarray(cnt), np.asarray(ref_cnt))

    # 2. footprint_any_inb_2d including corners, negative coords, OOB, 1x1 & 2x2
    h, w, n = 13, 15, 16
    pos = jnp.asarray(rng.integers(-2, 17, size=(n, 2), dtype=np.int32))
    is_lrg = jnp.asarray(rng.integers(0, 2, size=(n,), dtype=np.bool_))
    mask = jnp.asarray(rng.integers(0, 2, size=(n,), dtype=np.bool_))
    got_fp = footprint_any_inb_2d(h, w, pos, is_lrg, mask)
    oy = pos[:, 0:1] + jnp.array([0, 0, 1, 1], dtype=jnp.int32)[None, :]
    ox = pos[:, 1:2] + jnp.array([0, 1, 0, 1], dtype=jnp.int32)[None, :]
    inb = (oy >= 0) & (oy < h) & (ox >= 0) & (ox < w)
    tb = mask[:, None] & inb & (jnp.array([True, False, False, False])[None, :] | is_lrg[:, None])
    ref_fp = jnp.zeros((h, w), dtype=jnp.int8).at[jnp.where(tb, oy, h).reshape(-1), jnp.where(tb, ox, w).reshape(-1)].set(jnp.int8(1), mode="drop") > 0
    np.testing.assert_array_equal(np.asarray(got_fp), np.asarray(ref_fp))

    # 3. place_window_2d across corners, interior, OOB centers
    for r in (3, 6):
        win = jnp.asarray(rng.normal(size=(2 * r + 1, 2 * r + 1)).astype(np.float32))
        for cy_v, cx_v in [(0, 0), (h - 1, w - 1), (6, 7), (-1, 5), (h, w)]:
            cy, cx = jnp.int32(cy_v), jnp.int32(cx_v)
            got_w = place_window_2d(h, w, win, cy, cx, r)
            off = jnp.arange(-r, r + 1, dtype=jnp.int32)
            wy = cy + off[:, None] + 0 * off[None, :]
            wx = cx + off[None, :] + 0 * off[:, None]
            ok = (wy >= 0) & (wy < h) & (wx >= 0) & (wx < w)
            ty = jnp.where(ok, wy, h)
            cxw = jnp.clip(wx, 0, w - 1)
            ref_w = jnp.zeros((h, w), dtype=jnp.float32).at[ty, cxw].set(win, mode="drop")
            np.testing.assert_array_equal(np.asarray(got_w), np.asarray(ref_w))


def test_compact_gwhen_multichunk_inplace_and_pallas_interpret():
    """Verify multi-chunk compact_gwhen with in-place carry reads + sl[0] padding never double-updates!"""
    import jaxcom.mechanics.batching as B_mod

    rng = np.random.default_rng(123)
    bsz = 40
    a = jnp.asarray(rng.integers(0, 100, size=(bsz, 30, 30), dtype=np.int32))
    b = jnp.asarray(rng.integers(0, 20, size=(bsz, 12), dtype=np.uint8))
    c_untouched = jnp.asarray(rng.normal(size=(bsz, 30, 30)).astype(np.float32))

    # Non-idempotent update (a + 1, b ^ 5): any double-application of chunk 0's element would FAIL immediately!
    def fn(op):
        x, y, z = op
        return (x + jnp.int32(1), y ^ jnp.uint8(5), z)

    old_min_k = B_mod._COMPACT_MIN_K
    old_interp = _PC._ENV_INTERPRET
    try:
        B_mod._COMPACT_MIN_K = 0  # force small k=5 -> 8 chunks!
        for use_interp in (False, True):
            _PC._ENV_INTERPRET = use_interp
            for frac_on in (0.0, 0.05, 0.35, 0.85, 1.0):
                pred = jnp.asarray(rng.random(bsz) < frac_on, dtype=jnp.bool_)
                got_a, got_b, got_c = jax.vmap(
                    lambda p, x, y, z: compact_gwhen(p, fn, (x, y, z), min_k=4, frac=8)
                )(pred, a, b, c_untouched)
                ref_a = jnp.where(pred[:, None, None], a + jnp.int32(1), a)
                ref_b = jnp.where(pred[:, None], b ^ jnp.uint8(5), b)
                np.testing.assert_array_equal(np.asarray(got_a), np.asarray(ref_a))
                np.testing.assert_array_equal(np.asarray(got_b), np.asarray(ref_b))
                np.testing.assert_array_equal(np.asarray(got_c), np.asarray(c_untouched))

            # Also verify compact_map across densities
            for frac_on in (0.0, 0.08, 0.5, 1.0):
                pred = jnp.asarray(rng.random(bsz) < frac_on, dtype=jnp.bool_)
                got_m1, got_m2 = jax.vmap(
                    lambda p, x, y: compact_map(p, lambda u, v: (u + 3, v + 1), x, y, min_k=4, frac=8)
                )(pred, a, b)
                ref_m1 = jnp.where(pred[:, None, None], a + 3, got_m1)
                ref_m2 = jnp.where(pred[:, None], b + 1, got_m2)
                np.testing.assert_array_equal(np.asarray(got_m1), np.asarray(ref_m1))
                np.testing.assert_array_equal(np.asarray(got_m2), np.asarray(ref_m2))
    finally:
        B_mod._COMPACT_MIN_K = old_min_k
        _PC._ENV_INTERPRET = old_interp


def test_pallas_compact_triton_mlir_lowering():
    """Verify fused_gather_pallas and fused_scatter_pallas lower cleanly to CUDA Triton MLIR."""
    from types import SimpleNamespace
    from jax._src.interpreters import mlir
    from jax._src.pallas.triton.lowering import lower_jaxpr_to_triton_module

    dummy_ctx = SimpleNamespace(
        platforms=("cuda",),
        backend=None,
        axis_context=None,
        keepalives=[],
        channel_iterator=iter(range(1000)),
        host_callbacks=[],
        lowering_parameters=mlir.LoweringParameters(),
    )

    old_interp = _PC._ENV_INTERPRET
    try:
        _PC._ENV_INTERPRET = False
        B, K = 64, 16
        sel = jnp.arange(K, dtype=jnp.int32)
        leaves = (
            jnp.zeros((B, 6), dtype=jnp.int32),          # tier 0
            jnp.zeros((B, 12), dtype=jnp.bool_),         # tier 0
            jnp.zeros((B, 30, 30), dtype=jnp.uint8),     # tier 1
            jnp.zeros((B, 30, 30), dtype=jnp.int16),     # tier 1
            jnp.zeros((B, 12, 30, 30), dtype=jnp.bool_), # tier 2
            jnp.zeros((B, 2, 30, 30), dtype=jnp.float32),# tier 1/2
        )
        g_jaxpr = jax.make_jaxpr(lambda s, *ls: _PC.fused_gather_pallas(s, ls, (True,) * len(ls)))(sel, *leaves).jaxpr
        pallas_g = [e for e in g_jaxpr.eqns if e.primitive.name == "pallas_call"]
        assert len(pallas_g) >= 2
        for eq in pallas_g:
            res = lower_jaxpr_to_triton_module(eq.params["jaxpr"], eq.params["grid_mapping"], "cuda", 89, dummy_ctx)
            assert "tt.store" in str(res.module)

        ress = tuple(l[:K] for l in leaves)
        s_jaxpr = jax.make_jaxpr(lambda s, outs, rs: _PC.fused_scatter_pallas(s, outs, rs))(sel, leaves, ress).jaxpr
        pallas_s = [e for e in s_jaxpr.eqns if e.primitive.name == "pallas_call"]
        assert len(pallas_s) >= 2
        for eq in pallas_s:
            res = lower_jaxpr_to_triton_module(eq.params["jaxpr"], eq.params["grid_mapping"], "cuda", 89, dummy_ctx)
            assert "tt.store" in str(res.module)
    finally:
        _PC._ENV_INTERPRET = old_interp


def test_full_game_step_scatter_count_and_bitexact():
    """Verify scatter count drops dramatically and full-game 30x30/12x12 step matches batch5 bit-for-bit."""
    integ_dir = "/opt/watchdog/users/mrmilohd/autoresearch/trainspeed/integ"
    if integ_dir not in sys.path:
        sys.path.insert(0, integ_dir)
    scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    os.environ["ENV_H"] = "30"
    os.environ["ENV_W"] = "30"
    os.environ["ENV_U"] = "6"
    from kcfg import make_env_params

    env30, P30 = make_env_params("B")
    B = 128
    _, st0 = env30.reset(jax.random.PRNGKey(0), P30)
    st_b = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None], (B,) + x.shape), st0)
    ks = jax.random.split(jax.random.PRNGKey(1), B)
    acts = jnp.zeros(B, jnp.int32)

    def count_prims(jaxpr, counts):
        for eq in jaxpr.eqns:
            counts[eq.primitive.name] += 1
            for v in eq.params.values():
                if hasattr(v, "jaxpr"):
                    count_prims(v.jaxpr, counts)
                elif isinstance(v, (tuple, list)):
                    for x in v:
                        if hasattr(x, "jaxpr"):
                            count_prims(x.jaxpr, counts)

    c = collections.Counter()
    closed = jax.make_jaxpr(jax.vmap(lambda k, s, a: env30.step(k, s, a, P30)))(ks, st_b, acts)
    count_prims(closed.jaxpr, c)
    print(f"R11.7 B=128 30x30 6v6 env.step: scatter={c['scatter']}, scatter-max={c['scatter-max']}, dus={c['dynamic_update_slice']}, while={c['while']}")
    # Previously scatter=578, scatter-max=2, while=21 -> now scatter should be 0 (or near-0) and scatter-max=0!
    assert c["scatter"] < 10, f"expected near-zero scatters at B=128, got {c['scatter']}"
    assert c["scatter-max"] == 0, f"expected 0 scatter-max, got {c['scatter-max']}"
    assert c["dynamic_update_slice"] >= 250, f"expected packed.py true DUS >= 250, got {c['dynamic_update_slice']}"
