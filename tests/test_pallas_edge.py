"""Bit-exact CPU interpret tests for R5.20: Pallas/Triton edge_walls.build_code & detonate_edges."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.mechanics import edge_walls as EW
from jaxcom.mechanics import pallas_edge as PE


def test_pallas_build_code_and_detonate_edges_bitexact():
    rng = np.random.default_rng(2026)
    old_interp = PE._INTERPRET
    old_edge = PE._ENV_EDGE
    old_pallas = PE._ENV_PALLAS
    try:
        for h, w, bsz in ((12, 12, 8), (30, 37, 6), (40, 40, 4)):
            terrain = jnp.asarray(
                rng.choice([0, 1, 2, 3], size=(bsz, h, w), p=[0.6, 0.15, 0.15, 0.1]).astype(np.uint8)
            )
            edge_w = jnp.asarray(rng.integers(0, EW.N_PARTS, size=(bsz, h, w), dtype=np.uint8))
            edge_n = jnp.asarray(rng.integers(0, EW.N_PARTS, size=(bsz, h, w), dtype=np.uint8))
            # Include negative, 0, exact boundary (2*armor = 20, 30, 40, 100, 130, 220), and huge powers
            pmap = jnp.asarray(rng.uniform(-5.0, 260.0, size=(bsz, h, w)).astype(np.float32))
            pmap = pmap.at[0, 0, 0].set(jnp.float32(30.0))
            pmap = pmap.at[0, 1, 1].set(jnp.float32(130.0))  # kills W_WINDOW (15->30) + W_SILL (50->100) chain!
            pmap = pmap.at[0, 2, 2].set(jnp.float32(220.0))  # kills W_UFO (110->220)

            # Reference jnp path
            PE._INTERPRET = False
            PE._ENV_EDGE = False
            ref_code = jax.jit(jax.vmap(EW.build_code))(terrain, edge_w, edge_n)
            ref_w, ref_n, ref_cnt = jax.jit(jax.vmap(EW.detonate_edges))(edge_w, edge_n, pmap)

            # Pallas interpret path (both vmapped and unbatched)
            PE._INTERPRET = True
            PE._ENV_EDGE = True
            PE._ENV_PALLAS = True
            got_code = jax.jit(jax.vmap(EW.build_code))(terrain, edge_w, edge_n)
            got_w, got_n, got_cnt = jax.jit(jax.vmap(EW.detonate_edges))(edge_w, edge_n, pmap)

            np.testing.assert_array_equal(np.asarray(got_code), np.asarray(ref_code), err_msg=f"build_code {h}x{w}")
            np.testing.assert_array_equal(np.asarray(got_w), np.asarray(ref_w), err_msg=f"det_w {h}x{w}")
            np.testing.assert_array_equal(np.asarray(got_n), np.asarray(ref_n), err_msg=f"det_n {h}x{w}")
            np.testing.assert_array_equal(np.asarray(got_cnt), np.asarray(ref_cnt), err_msg=f"det_cnt {h}x{w}")
            assert got_code.dtype == ref_code.dtype
            assert got_w.dtype == ref_w.dtype
            assert got_n.dtype == ref_n.dtype
            assert got_cnt.dtype == ref_cnt.dtype

            # Unbatched check on game 0
            u_code = jax.jit(EW.build_code)(terrain[0], edge_w[0], edge_n[0])
            u_w, u_n, u_cnt = jax.jit(EW.detonate_edges)(edge_w[0], edge_n[0], pmap[0])
            np.testing.assert_array_equal(np.asarray(u_code), np.asarray(ref_code[0]))
            np.testing.assert_array_equal(np.asarray(u_w), np.asarray(ref_w[0]))
            np.testing.assert_array_equal(np.asarray(u_n), np.asarray(ref_n[0]))
            np.testing.assert_array_equal(np.asarray(u_cnt), np.asarray(ref_cnt[0]))
    finally:
        PE._INTERPRET = old_interp
        PE._ENV_EDGE = old_edge
        PE._ENV_PALLAS = old_pallas
