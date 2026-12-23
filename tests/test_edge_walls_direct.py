"""Bit-exact unit tests for R5.12: O(1) direct edge-wall queries replacing full-grid build_code / side_parts."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.mechanics import edge_walls as EW


def _make_random_map(seed: int, h: int = 20, w: int = 20):
    rng = np.random.default_rng(seed)
    terrain = jnp.asarray(rng.choice([0, 1, 2, 3], size=(h, w), p=[0.7, 0.1, 0.15, 0.05]).astype(np.uint8))
    n_parts = int(EW.STOP_LOS.shape[0])
    edge_w = jnp.asarray(rng.integers(0, n_parts, size=(h, w), dtype=np.uint8))
    edge_n = jnp.asarray(rng.integers(0, n_parts, size=(h, w), dtype=np.uint8))
    return terrain, edge_w, edge_n


def test_tile_side_parts_and_move_blocked_direct_exhaustive():
    terrain, edge_w, edge_n = _make_random_map(101, h=12, w=14)
    code = EW.build_code(terrain, edge_w, edge_n)
    sides = EW.side_parts(edge_w, edge_n)

    # Check tile_side_parts on every in-bounds tile
    ys = jnp.arange(12, dtype=jnp.int32)
    xs = jnp.arange(14, dtype=jnp.int32)
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")
    got_sp = jax.jit(jax.vmap(jax.vmap(lambda y, x: EW.tile_side_parts(edge_w, edge_n, y, x))))(yy, xx)
    ref_sp = jnp.transpose(sides, (1, 2, 0))
    np.testing.assert_array_equal(np.asarray(got_sp), np.asarray(ref_sp))

    # Check move_blocked_direct across ALL tiles INCLUDING out-of-bounds (-1..h, -1..w) and ALL 8 dirs!
    ys_oob = jnp.arange(-1, 13, dtype=jnp.int32)
    xs_oob = jnp.arange(-1, 15, dtype=jnp.int32)
    ds = jnp.arange(8, dtype=jnp.int32)
    yy3, xx3, dd3 = jnp.meshgrid(ys_oob, xs_oob, ds, indexing="ij")
    y_f, x_f, d_f = yy3.reshape(-1), xx3.reshape(-1), dd3.reshape(-1)
    got_mb = jax.jit(jax.vmap(lambda y, x, d: EW.move_blocked_direct(edge_w, edge_n, y, x, d)))(y_f, x_f, d_f)
    ref_mb = jax.jit(jax.vmap(lambda y, x, d: EW.move_blocked(code, y, x, d)))(y_f, x_f, d_f)
    np.testing.assert_array_equal(np.asarray(got_mb), np.asarray(ref_mb))


def test_cover_edge_and_crossings_direct_bitexact():
    rng = np.random.default_rng(202)
    h, w = 24, 24
    terrain, edge_w, edge_n = _make_random_map(202, h=h, w=w)
    code = EW.build_code(terrain, edge_w, edge_n)

    # 1. cover_edge_direct vs edge_cover + last_cover_edge on 512 random (shooter, target) pairs (incl. identical & border)
    n_pairs = 512
    sh = jnp.asarray(rng.integers(0, h, size=(n_pairs, 2), dtype=np.int32))
    tg = jnp.asarray(rng.integers(0, w, size=(n_pairs, 2), dtype=np.int32))
    tg = tg.at[:8].set(sh[:8])  # include zero-distance pairs

    got_cov, got_ey, got_ex, got_sl = jax.jit(
        jax.vmap(lambda a, b: EW.cover_edge_direct(edge_w, edge_n, a, b))
    )(sh, tg)
    ref_cov = jax.jit(jax.vmap(lambda a, b: EW.edge_cover(code, a, b)))(sh, tg)
    ref_hit, ref_ey, ref_ex, ref_sl = jax.jit(jax.vmap(lambda a, b: EW.last_cover_edge(code, a, b)))(sh, tg)

    np.testing.assert_array_equal(np.asarray(got_cov), np.asarray(ref_cov))
    np.testing.assert_array_equal(np.asarray(got_cov), np.asarray(ref_hit))
    np.testing.assert_array_equal(np.asarray(got_ey), np.asarray(ref_ey))
    np.testing.assert_array_equal(np.asarray(got_ex), np.asarray(ref_ex))
    np.testing.assert_array_equal(np.asarray(got_sl), np.asarray(ref_sl))

    # 2. first_solid_crossing_direct vs first_solid_crossing for both B_LOS and B_COV
    n_rays = 256
    ray_len = 25
    ys = jnp.asarray(rng.integers(-1, h + 1, size=(n_rays, ray_len), dtype=np.int32))
    xs = jnp.asarray(rng.integers(-1, w + 1, size=(n_rays, ray_len), dtype=np.int32))
    valid = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)

    for base, lut in ((EW.B_LOS, EW.STOP_LOS), (EW.B_COV, EW.COVER)):
        got_fsc = jax.jit(
            jax.vmap(lambda y, x, v: EW.first_solid_crossing_direct(edge_w, edge_n, y, x, v, prop_lut=lut))
        )(ys, xs, valid)
        ref_fsc = jax.jit(
            jax.vmap(lambda y, x, v: EW.first_solid_crossing(code, y, x, v, base=base))
        )(ys, xs, valid)
        for g, r in zip(got_fsc, ref_fsc):
            np.testing.assert_array_equal(np.asarray(g), np.asarray(r))

    # 3. stray_edge_crossing_direct vs stray_edge_crossing
    oy = jnp.asarray(rng.uniform(0.0, h * 16.0, size=(n_rays,)).astype(np.float32))
    ox = jnp.asarray(rng.uniform(0.0, w * 16.0, size=(n_rays,)).astype(np.float32))
    dy_v = jnp.asarray(rng.uniform(-200.0, 200.0, size=(n_rays,)).astype(np.float32))
    dx_v = jnp.asarray(rng.uniform(-200.0, 200.0, size=(n_rays,)).astype(np.float32))
    got_str = jax.jit(jax.vmap(lambda a, b, c, d: EW.stray_edge_crossing_direct(edge_w, edge_n, a, b, c, d)))(
        oy, ox, dy_v, dx_v
    )
    ref_str = jax.jit(jax.vmap(lambda a, b, c, d: EW.stray_edge_crossing(code, a, b, c, d)))(
        oy, ox, dy_v, dx_v
    )
    for g, r in zip(got_str, ref_str):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(r))


def test_ballistic_edge_crossing_direct_vs_side_parts():
    rng = np.random.default_rng(303)
    h, w = 24, 24
    _, edge_w, edge_n = _make_random_map(303, h=h, w=w)
    sides = EW.side_parts(edge_w, edge_n).astype(jnp.int32)

    def ref_ballistic(sy, sx, vz, valid):
        cy = jnp.clip(sy, 0, h - 1)
        cx = jnp.clip(sx, 0, w - 1)
        py, px, qy, qx = cy[:-1], cx[:-1], cy[1:], cx[1:]
        dy = jnp.clip(qy - py, -1, 1)
        dx = jnp.clip(qx - px, -1, 1)
        layer = jnp.clip(jnp.floor(vz[1:] / 2.0).astype(jnp.int32), 0, 11)
        vd = jnp.where(dy < 0, 0, 2)
        hd = jnp.where(dx > 0, 1, 3)

        def solid(pid):
            return ((EW.LOFT[pid] >> layer) & 1) > 0

        pv = solid(sides[vd, py, px])
        ph = solid(sides[hd, py, px])
        qhb = solid(sides[4 - hd, qy, qx])
        qvb = solid(sides[2 - vd, qy, qx])
        orth_v = (dx == 0) & (dy != 0)
        orth_h = (dy == 0) & (dx != 0)
        diag = (dx != 0) & (dy != 0)
        blk = (orth_v & pv) | (orth_h & ph) | (diag & (pv | qhb) & (ph | qvb))
        blk = blk & valid[1:] & valid[:-1] & (vz[1:] >= 0.0)
        k = jnp.argmax(blk)
        hit = jnp.any(blk)
        dyk, dxk = dy[k], dx[k]
        use_pv = (dyk != 0) & pv[k]
        use_qh = (~use_pv) & (dyk != 0) & (dxk != 0) & qhb[k]
        ey = jnp.where(use_pv, jnp.where(dyk < 0, py[k], py[k] + 1), jnp.where(use_qh, qy[k], py[k]))
        ex = jnp.where(use_pv, px[k], jnp.where(use_qh, jnp.where(dxk > 0, qx[k], qx[k] + 1),
                                                jnp.where(dxk > 0, px[k] + 1, px[k])))
        slot = jnp.where(use_pv, jnp.int32(1), jnp.int32(0))
        return hit, k, jnp.clip(ey, 0, h - 1), jnp.clip(ex, 0, w - 1), slot

    n_rays = 256
    ray_len = 49
    # Adjacent-step rays covering interior, corners, borders, and out-of-bounds
    sy = jnp.asarray(rng.integers(-1, h + 1, size=(n_rays, ray_len), dtype=np.int32))
    sx = jnp.asarray(rng.integers(-1, w + 1, size=(n_rays, ray_len), dtype=np.int32))
    vz = jnp.asarray(rng.uniform(-2.0, 26.0, size=(n_rays, ray_len)).astype(np.float32))
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)

    got = jax.jit(jax.vmap(lambda y, x, z, v: EW.ballistic_edge_crossing(edge_w, edge_n, y, x, z, v)))(sy, sx, vz, valid)
    ref = jax.jit(jax.vmap(ref_ballistic))(sy, sx, vz, valid)
    for g, r in zip(got, ref):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(r))
