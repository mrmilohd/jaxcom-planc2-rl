"""Fused Pallas/Triton GPU kernels for exact C++ 3D voxel sight & LOF (`core_v4_full_fair`).

Replaces the nested host-synced `jax.lax.while_loop` + `compact_gwhen` paths in:
  - `core_sight.refine_unit_vis_bits_3d`  -> `pallas_see_3d_matrix`
  - `core_sight.turn_spot_before_walk`    -> `pallas_see_3d_row`
  - `core_sight.apply_rf_hit_reveal_3d`   -> `pallas_lof_matrix_cpp` + `pallas_see_3d_matrix`
  - `core_fire_v4.core_lof_matrix_cpp`    -> `pallas_lof_matrix_cpp`
  - `core_fire_v4.core_lof_row_cpp`       -> `pallas_lof_matrix_cpp`

Uses a 3D grid `(B, n_a, n_e)` so every `(game, observer, target)` pair runs in its own
block: inactive pairs (`cand == 0`) store 0 and exit immediately, while active pairs
execute the exact 3-step integer Bresenham voxel trace + early-exit ray scan natively
in PTX registers (zero host syncs, zero per-step GPU launches, ~0.8s compile time,
100% bit-exact vs the pure-JAX reference).

Falls back cleanly to the pure-JAX implementation on CPU or when
`JAXCOM_PALLAS=0` or `JAXCOM_PALLAS_VOXEL=0`.
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

_ENV_ENABLED = (
    os.environ.get("JAXCOM_PALLAS", "1") != "0"
    and os.environ.get("JAXCOM_PALLAS_VOXEL", "1") != "0"
)


def pallas_voxel_enabled() -> bool:
    if not _ENV_ENABLED:
        return False
    try:
        return jax.default_backend() == "gpu"
    except Exception:
        return False


def _direction_to_cpp_scalar(dy: jnp.ndarray, dx: jnp.ndarray) -> jnp.ndarray:
    from jaxcom.mechanics.los import direction_to_cpp
    return direction_to_cpp(dy, dx)


def _hfc_val(hi: jnp.ndarray) -> jnp.ndarray:
    """Exact lookup of _HFC_13 = (0, -2, 2, -4, 4, -6, 6, -8, 8, -10, 10, -12, 12) in registers."""
    mag = ((hi + jnp.int32(1)) >> jnp.int32(1)) << jnp.int32(1)
    return jnp.where((hi & jnp.int32(1)) != jnp.int32(0), -mag, mag)


def _sel7(vi: jnp.ndarray, v0, v1, v2, v3, v4, v5, v6):
    return jnp.where(
        vi == jnp.int32(0), v0,
        jnp.where(
            vi == jnp.int32(1), v1,
            jnp.where(
                vi == jnp.int32(2), v2,
                jnp.where(
                    vi == jnp.int32(3), v3,
                    jnp.where(
                        vi == jnp.int32(4), v4,
                        jnp.where(vi == jnp.int32(5), v5, v6),
                    ),
                ),
            ),
        ),
    )


def _sel5(vi: jnp.ndarray, v0, v1, v2, v3, v4):
    return jnp.where(
        vi == jnp.int32(0), v0,
        jnp.where(
            vi == jnp.int32(1), v1,
            jnp.where(
                vi == jnp.int32(2), v2,
                jnp.where(vi == jnp.int32(3), v3, v4),
            ),
        ),
    )


def _sel4(hi: jnp.ndarray, v0, v1, v2, v3):
    return jnp.where(
        hi == jnp.int32(0), v0,
        jnp.where(hi == jnp.int32(1), v1, jnp.where(hi == jnp.int32(2), v2, v3)),
    )


def _sel8(d: jnp.ndarray, v0, v1, v2, v3, v4, v5, v6, v7):
    lo = _sel4(d, v0, v1, v2, v3)
    hi = _sel4(d - jnp.int32(4), v4, v5, v6, v7)
    return jnp.where(d < jnp.int32(4), lo, hi)


def _make_voxel_3d_kernel(
    *,
    h: int,
    w: int,
    n_u: int,
    has_edge_doors: bool,
    has_aid: bool,
    mode: str,  # "sight" or "lof"
    use_stand_override: bool = False,
):
    """Build a 3D-grid `(B, n_a, n_e)` Pallas Triton kernel for exact 3D sight or LOF."""
    from jax.experimental import pallas as pl

    is_sight = mode == "sight"

    def kernel(
        terrain_ref,     # (B, H, W) uint8
        ugrid_ref,       # (B, H, W) int8
        dw_ref,          # (B, H, W) uint8
        dn_ref,          # (B, H, W) uint8
        upos_ref,        # (B, n_u, 2) int32
        ualive_ref,      # (B, n_u) uint8
        ukneel_ref,      # (B, n_u) uint8
        uteam_ref,       # (B, n_u) int32
        uaid_ref,        # (B, n_u) int32
        aids_ref,        # (B, n_a) int32
        eids_ref,        # (B, n_e) int32
        stand_ov_ref,    # (B,) uint8 (only used when use_stand_override=True)
        cand_ref,        # (B, n_a, n_e) uint8
        out_ref,         # (B, n_a, n_e) uint8
    ):
        b = pl.program_id(0)
        ui = pl.program_id(1)
        ei = pl.program_id(2)

        out_ref[b, ui, ei] = jnp.uint8(0)
        c = cand_ref[b, ui, ei] != jnp.uint8(0)

        @pl.when(c)
        def _run():
            u = aids_ref[b, ui]
            e = eids_ref[b, ei]
            sy_u = upos_ref[b, u, 0]
            sx_u = upos_ref[b, u, 1]
            u_kneel = ukneel_ref[b, u] != jnp.uint8(0)
            is_player = uteam_ref[b, u] == jnp.int32(0)

            ey_t = upos_ref[b, e, 0]
            ex_t = upos_ref[b, e, 1]
            z0_i = b - b
            z0_u8 = z0_i.astype(jnp.uint8)
            f0_b = z0_i != z0_i
            m1_i = z0_i - jnp.int32(1)
            c22_i = z0_i + jnp.int32(22)
            c36_i = z0_i + jnp.int32(36)

            def _load_tile(cy_cx):
                cy, cx = cy_cx
                tv = terrain_ref[b, cy, cx]
                if has_edge_doors:
                    dw_v = dw_ref[b, cy, cx]
                    dn_v = dn_ref[b, cy, cx]
                elif is_sight:
                    dw_v = z0_u8
                    dn_v = z0_u8
                else:
                    def _calc_d(_):
                        yn = jnp.clip(cy - jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                        ys = jnp.clip(cy + jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                        tn = terrain_ref[b, yn, cx]
                        ts = terrain_ref[b, ys, cx]
                        wl_n = (cy == jnp.int32(0)) | (tn == jnp.uint8(2)) | (tn == jnp.uint8(3))
                        wl_s = (cy == jnp.int32(h - 1)) | (ts == jnp.uint8(2)) | (ts == jnp.uint8(3))
                        is_wd = wl_n & wl_s
                        return is_wd.astype(jnp.uint8), (~is_wd).astype(jnp.uint8)

                    dw_v, dn_v = jax.lax.cond(
                        tv == jnp.uint8(3),
                        _calc_d,
                        lambda _: (z0_u8, z0_u8),
                        None,
                    )
                uid_v = ugrid_ref[b, cy, cx].astype(jnp.int32)
                u_cand = (uid_v >= jnp.int32(0)) & (uid_v != u)

                def _load_u(_):
                    uc = jnp.clip(uid_v, jnp.int32(0), jnp.int32(n_u - 1))
                    ok = ualive_ref[b, uc] != jnp.uint8(0)
                    uh = jnp.where(ukneel_ref[b, uc] != jnp.uint8(0), jnp.int32(14), jnp.int32(22))
                    if has_aid:
                        r2 = jnp.where(uaid_ref[b, uc] == jnp.int32(3), jnp.int32(16), jnp.int32(36))
                    else:
                        r2 = c36_i
                    return ok, uh, r2

                uok, uh, r2 = jax.lax.cond(
                    u_cand,
                    _load_u,
                    lambda _: (f0_b, c22_i, c36_i),
                    None,
                )
                return (cy, cx, tv, dw_v, dn_v, uok, uid_v, uh, r2)

            def _voxel_check(py, px, pz, tc):
                tx = px >> jnp.int32(4)
                ty = py >> jnp.int32(4)
                tz = pz // jnp.int32(24)
                oob = (
                    (px < jnp.int32(0)) | (py < jnp.int32(0)) | (pz < jnp.int32(0))
                    | (tx >= jnp.int32(w)) | (ty >= jnp.int32(h)) | (tz >= jnp.int32(4))
                )
                cy = jnp.clip(ty, jnp.int32(0), jnp.int32(h - 1))
                cx = jnp.clip(tx, jnp.int32(0), jnp.int32(w - 1))
                tc_n = jax.lax.cond(
                    (cy != tc[0]) | (cx != tc[1]),
                    lambda _: _load_tile((cy, cx)),
                    lambda _: tc,
                    None,
                )
                _, _, tv, dw_v, dn_v, uok, uid_v, uh, r2_4 = tc_n
                in_z0 = (~oob) & (tz == jnp.int32(0))
                lx = px & jnp.int32(15)
                ly = py & jnp.int32(15)
                if has_edge_doors or (not is_sight):
                    door_blk = (
                        ((dw_v != jnp.uint8(0)) & ((jnp.int32(15) - lx) < jnp.int32(2)))
                        | ((dn_v != jnp.uint8(0)) & (ly < jnp.int32(2)))
                    )
                else:
                    door_blk = tv == jnp.uint8(3)
                wall_or_door = in_z0 & ((tv == jnp.uint8(2)) | door_blk)
                if is_sight:
                    blk = wall_or_door | (
                        in_z0 & ((pz < jnp.int32(2)) | ((tv == jnp.uint8(1)) & (pz < jnp.int32(12))))
                    )
                else:
                    blk = wall_or_door | (in_z0 & ((tv == jnp.uint8(1)) & (pz < jnp.int32(12))))
                dx_c = jnp.int32(2) * lx - jnp.int32(15)
                dy_c = jnp.int32(2) * ly - jnp.int32(15)
                in_cyl = (dx_c * dx_c + dy_c * dy_c) <= r2_4
                hit_u = in_z0 & uok & (~blk) & (pz > jnp.int32(0)) & (pz <= uh) & in_cyl
                non_empty = oob | blk | hit_u
                is_tgt_t = in_z0 & (cy == ey_t) & (cx == ex_t)
                return non_empty, hit_u, jnp.where(hit_u, uid_v, jnp.int32(-1)), wall_or_door, is_tgt_t, tc_n

            def _trace_line(oy, ox, oz, ty, tx, tz, skip_flag):
                x0, x1 = ox, tx
                y0, y1 = oy, ty
                z0, z1 = oz, tz
                swap_xy = jnp.abs(y1 - y0) > jnp.abs(x1 - x0)
                x0, y0 = jnp.where(swap_xy, y0, x0), jnp.where(swap_xy, x0, y0)
                x1, y1 = jnp.where(swap_xy, y1, x1), jnp.where(swap_xy, x1, y1)
                swap_xz = jnp.abs(z1 - z0) > jnp.abs(x1 - x0)
                x0, z0 = jnp.where(swap_xz, z0, x0), jnp.where(swap_xz, x0, z0)
                x1, z1 = jnp.where(swap_xz, z1, x1), jnp.where(swap_xz, x1, z1)
                dx = jnp.abs(x1 - x0)
                dy = jnp.abs(y1 - y0)
                dz = jnp.abs(z1 - z0)
                sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
                sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
                sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

                def _unswap(ux, uy, uz):
                    cx, cy, cz = ux, uy, uz
                    cx, cz = jnp.where(swap_xz, cz, cx), jnp.where(swap_xz, cx, cz)
                    cx, cy = jnp.where(swap_xy, cy, cx), jnp.where(swap_xy, cx, cy)
                    return cy, cx, cz

                def _lbody(carry):
                    x, y, z, dxy, dxz, _, _, _, _, saw_tgt, tc = carry
                    py0, px0, pz0 = _unswap(x, y, z)
                    ne0, hu0, u0, wd0, tg0, tc0 = _voxel_check(py0, px0, pz0, tc)
                    end0 = ne0 | (x == x1)

                    dxy1 = dxy - dy
                    dxz1 = dxz - dz
                    do_y = (~end0) & (dxy1 < jnp.int32(0))
                    y1n = jnp.where(do_y, y + sy, y)
                    dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
                    py1, px1, pz1 = _unswap(x, y1n, z)
                    ne1, hu1, u1, wd1, tg1, tc1 = jax.lax.cond(
                        do_y,
                        lambda t: _voxel_check(py1, px1, pz1, t),
                        lambda t: (f0_b, f0_b, m1_i, f0_b, f0_b, t),
                        tc0,
                    )

                    do_z = (~end0) & (~ne1) & (dxz1 < jnp.int32(0))
                    z1n = jnp.where(do_z, z + sz, z)
                    dxz2 = jnp.where(do_z, dxz1 + dx, dxz1)
                    py2, px2, pz2 = _unswap(x, y1n, z1n)
                    ne2, hu2, u2, wd2, tg2, tc2 = jax.lax.cond(
                        do_z,
                        lambda t: _voxel_check(py2, px2, pz2, t),
                        lambda t: (f0_b, f0_b, m1_i, f0_b, f0_b, t),
                        tc1,
                    )

                    done = end0 | ne1 | ne2
                    hit = jnp.where(ne0, hu0, jnp.where(x == x1, jnp.bool_(False), jnp.where(ne1, hu1, jnp.where(ne2, hu2, jnp.bool_(False)))))
                    uid_h = jnp.where(ne0, u0, jnp.where(x == x1, jnp.int32(-1), jnp.where(ne1, u1, jnp.where(ne2, u2, jnp.int32(-1)))))
                    wd_h = jnp.where(ne0, wd0, jnp.where(x == x1, jnp.bool_(False), jnp.where(ne1, wd1, jnp.where(ne2, wd2, jnp.bool_(False)))))
                    saw_tgt_n = saw_tgt | tg0 | tg1 | tg2
                    wb = (~saw_tgt_n) & wd_h
                    return (x + sx, y1n, z1n, dxy2, dxz2, done, hit, uid_h, wb, saw_tgt_n, tc2)

                tc_init = (
                    jnp.int32(-1), jnp.int32(-1), jnp.uint8(0), jnp.uint8(0), jnp.uint8(0),
                    jnp.bool_(False), jnp.int32(-1), jnp.int32(22), jnp.int32(36),
                )
                init = (
                    x0, y0, z0, dx // jnp.int32(2), dx // jnp.int32(2),
                    skip_flag, jnp.bool_(False), jnp.int32(-1), jnp.bool_(False), jnp.bool_(False), tc_init,
                )
                _, _, _, _, _, _, hit, uid_h, wb_out, _, _ = jax.lax.while_loop(lambda cc: ~cc[5], _lbody, init)
                return hit, uid_h, wb_out

            if is_sight:
                oy = sy_u * jnp.int32(16) + jnp.int32(8)
                ox = sx_u * jnp.int32(16) + jnp.int32(8)
                if use_stand_override:
                    s_stand = stand_ov_ref[b] != jnp.uint8(0)
                    oz = jnp.where(s_stand, jnp.int32(21), jnp.int32(13))
                else:
                    oz = jnp.where(u_kneel, jnp.int32(13), jnp.int32(21))
            else:
                d_cpp = _direction_to_cpp_scalar(ey_t - sy_u, ex_t - sx_u)
                oy_sh = _sel8(d_cpp, jnp.int32(1), jnp.int32(1), jnp.int32(8), jnp.int32(15), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1))
                ox_sh = _sel8(d_cpp, jnp.int32(8), jnp.int32(14), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1), jnp.int32(1), jnp.int32(1))
                oy = sy_u * jnp.int32(16) + oy_sh
                ox = sx_u * jnp.int32(16) + ox_sh
                oz = jnp.where(u_kneel, jnp.int32(10), jnp.int32(18))

            ty0 = ey_t * jnp.int32(16) + jnp.int32(8)
            tx0 = ex_t * jnp.int32(16) + jnp.int32(8)
            hr = jnp.where(ukneel_ref[b, e] != jnp.uint8(0), jnp.int32(14), jnp.int32(22))
            if has_aid:
                rad = jnp.where(uaid_ref[b, e] == jnp.int32(3), jnp.int32(2), jnp.int32(3))
            else:
                rad = jnp.int32(3)
            rx = (tx0 - ox).astype(jnp.float32)
            ry = (ty0 - oy).astype(jnp.float32)
            nrm = jnp.maximum(jnp.sqrt(rx * rx + ry * ry), jnp.float32(1.0))

            def _run_player(_p):
                aim_above = oz > hr
                r2f = jnp.maximum(jnp.int32(1), rad - jnp.int32(1)).astype(jnp.float32)
                r3f = rad.astype(jnp.float32)
                rel_x2 = jnp.floor(ry * r2f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_y2 = jnp.floor(-rx * r2f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_x3 = jnp.floor(ry * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_y3 = jnp.floor(-rx * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                tch = hr // jnp.int32(2)
                tch = tch + ((hr - tch) % jnp.int32(2))
                hcnt = hr // jnp.int32(2)
                hcnt = jnp.minimum(jnp.int32(12), hcnt + (hcnt % jnp.int32(2)))
                n_slices = 7 if is_sight else 5
                max_idx = 91 if is_sight else 65

                def _pcond(st):
                    return (~st[1]) & (st[0] < jnp.int32(max_idx))

                def _pbody(st):
                    idx, _, fy, fx, fz, blk_vi = st
                    hi = idx // jnp.int32(n_slices)
                    vi = idx - hi * jnp.int32(n_slices)
                    sz = tch + _hfc_val(hi)
                    h_ok = (hi <= hcnt) & (sz >= jnp.int32(1)) & (sz <= hr)
                    if is_sight:
                        v_ok = (vi < jnp.int32(5)) | (aim_above & ((sz <= jnp.int32(2)) | (sz == hr)))
                        vr = h_ok & v_ok
                        dx_v = _sel7(vi, jnp.int32(0), rel_x2, -rel_x2, rel_x3, -rel_x3, rel_y3, -rel_y3)
                        dy_v = _sel7(vi, jnp.int32(0), rel_y2, -rel_y2, rel_y3, -rel_y3, -rel_x3, rel_x3)
                    else:
                        vr = h_ok
                        dx_v = _sel5(vi, jnp.int32(0), rel_x2, -rel_x2, rel_x3, -rel_x3)
                        dy_v = _sel5(vi, jnp.int32(0), rel_y2, -rel_y2, rel_y3, -rel_y3)
                    ay = ty0 + dy_v
                    ax = tx0 + dx_v
                    vi_bit = jnp.int32(1) << vi
                    skip_now = (~vr) | ((blk_vi & vi_bit) != jnp.int32(0))
                    hit, hu, wb = _trace_line(oy, ox, oz, ay, ax, sz, skip_now)
                    ok = (~skip_now) & hit & (hu == e)
                    # Height-invariant full-wall/door proof: when max(|dx|,|dy|) >= 22, swap_xz is False for all sz in [1,22]
                    wb_mark = (~skip_now) & wb & (jnp.maximum(jnp.abs(ax - ox), jnp.abs(ay - oy)) >= jnp.int32(22))
                    blk_vi_n = jnp.where(wb_mark, blk_vi | vi_bit, blk_vi)
                    return (idx + jnp.int32(1), ok, jnp.where(ok, ay, fy), jnp.where(ok, ax, fx), jnp.where(ok, sz, fz), blk_vi_n)

                _, found, sy_f, sx_f, sz_f, _ = jax.lax.while_loop(
                    _pcond, _pbody, (jnp.int32(0), jnp.bool_(False), ty0, tx0, tch, jnp.int32(0))
                )
                return found, sy_f, sx_f, sz_f

            def _run_ai(_a):
                r3f = rad.astype(jnp.float32)
                rel_x = jnp.floor(ry * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_y = jnp.floor(-rx * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                h0 = (hr * jnp.int32(3)) // jnp.int32(4)
                h1 = jnp.int32(1) + jnp.ceil(hr.astype(jnp.float32) * jnp.float32(0.25)).astype(jnp.int32)
                h2 = hr
                h3 = jnp.int32(1)

                def _acond(st):
                    return (~st[1]) & (st[0] < jnp.int32(16))

                def _abody(st):
                    idx, _, fy, fx, fz, blk_vi = st
                    hi = jnp.where(idx < jnp.int32(3), jnp.int32(0), jnp.where(idx < jnp.int32(6), jnp.int32(1), jnp.where(idx < jnp.int32(11), jnp.int32(2), jnp.int32(3))))
                    vi = jnp.where(idx < jnp.int32(3), idx, jnp.where(idx < jnp.int32(6), idx - jnp.int32(3), jnp.where(idx < jnp.int32(11), idx - jnp.int32(6), idx - jnp.int32(11))))
                    sz = _sel4(hi, h0, h1, h2, h3)
                    dx_v = _sel5(vi, jnp.int32(0), rel_x, -rel_x, rel_y, -rel_y)
                    dy_v = _sel5(vi, jnp.int32(0), rel_y, -rel_y, -rel_x, rel_x)
                    ay = ty0 + dy_v
                    ax = tx0 + dx_v
                    vi_bit = jnp.int32(1) << vi
                    skip_now = (blk_vi & vi_bit) != jnp.int32(0)
                    hit, hu, wb = _trace_line(oy, ox, oz, ay, ax, sz, skip_now)
                    ok = (~skip_now) & hit & (hu == e)
                    wb_mark = (~skip_now) & wb & (jnp.maximum(jnp.abs(ax - ox), jnp.abs(ay - oy)) >= jnp.int32(22))
                    blk_vi_n = jnp.where(wb_mark, blk_vi | vi_bit, blk_vi)
                    return (idx + jnp.int32(1), ok, jnp.where(ok, ay, fy), jnp.where(ok, ax, fx), jnp.where(ok, sz, fz), blk_vi_n)

                _, found, sy_f, sx_f, sz_f, _ = jax.lax.while_loop(
                    _acond, _abody, (jnp.int32(0), jnp.bool_(False), ty0, tx0, h0, jnp.int32(0))
                )
                return found, sy_f, sx_f, sz_f

            found, sy_f, sx_f, sz_f = jax.lax.cond(is_player, _run_player, _run_ai, None)
            if is_sight:
                dv = jnp.sqrt(
                    (sy_f - oy).astype(jnp.float32) ** 2
                    + (sx_f - ox).astype(jnp.float32) ** 2
                    + (sz_f - oz).astype(jnp.float32) ** 2
                )
                found = found & (dv < jnp.float32(324.0))
            out_ref[b, ui, ei] = found.astype(jnp.uint8)

    return kernel


def _launch_voxel_3d_batched(
    terrain, ugrid, dw, dn, upos, ualive, ukneel, uteam, uaid, aids, eids, stand_ov, cand,
    *, h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool, mode: str, use_stand_override: bool,
) -> jnp.ndarray:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(terrain.shape[0])
    n_a = int(aids.shape[1])
    n_e = int(eids.shape[1])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_voxel_3d_kernel(
        h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid,
        mode=mode, use_stand_override=use_stand_override,
    )
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_a, n_e), jnp.uint8),
        grid=(b, n_a, n_e),
        in_specs=[any_s] * 13,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_voxel3d_{mode}_ov{int(use_stand_override)}_h{h}_w{w}_na{n_a}_ne{n_e}",
    )(
        terrain.astype(jnp.uint8),
        ugrid.astype(jnp.int8),
        dw.astype(jnp.uint8),
        dn.astype(jnp.uint8),
        upos.astype(jnp.int32),
        ualive.astype(jnp.uint8),
        ukneel.astype(jnp.uint8),
        uteam.astype(jnp.int32),
        uaid.astype(jnp.int32),
        aids.astype(jnp.int32),
        eids.astype(jnp.int32),
        stand_ov.astype(jnp.uint8),
        cand.astype(jnp.uint8),
    )
    return out_u8 != jnp.uint8(0)


def _make_custom_vmap_voxel_op(h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool, mode: str, use_stand_override: bool):
    @custom_vmap
    def _op(terrain, ugrid, dw, dn, upos, ualive, ukneel, uteam, uaid, aids, eids, stand_ov, cand):
        res = _launch_voxel_3d_batched(
            terrain[None], ugrid[None], dw[None], dn[None], upos[None],
            ualive[None], ukneel[None], uteam[None], uaid[None],
            aids[None], eids[None], stand_ov[None], cand[None],
            h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid,
            mode=mode, use_stand_override=use_stand_override,
        )
        return res[0]

    @_op.def_vmap
    def _op_vmap(axis_size, in_batched, *args):
        b_args = tuple(
            a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
            for a, is_b in zip(args, in_batched)
        )
        res = _launch_voxel_3d_batched(
            *b_args, h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid,
            mode=mode, use_stand_override=use_stand_override,
        )
        return res, True

    return _op


_OP_CACHE: dict[tuple, object] = {}


def _get_op(h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool, mode: str, use_stand_override: bool = False):
    key = (h, w, n_u, has_edge_doors, has_aid, mode, use_stand_override)
    op = _OP_CACHE.get(key)
    if op is None:
        op = _make_custom_vmap_voxel_op(h, w, n_u, has_edge_doors, has_aid, mode, use_stand_override)
        _OP_CACHE[key] = op
    return op


def _prep_common(state):
    h, w = state.terrain.shape
    n_u = state.unit_alive.shape[0]
    has_ed = (getattr(state, "core_door_west", None) is not None) and (getattr(state, "core_door_north", None) is not None)
    dw = state.core_door_west if has_ed else jnp.zeros((h, w), dtype=jnp.uint8)
    dn = state.core_door_north if has_ed else jnp.zeros((h, w), dtype=jnp.uint8)
    has_aid = getattr(state, "unit_armor_id", None) is not None
    uaid = state.unit_armor_id if has_aid else jnp.zeros((n_u,), dtype=jnp.int32)
    return h, w, n_u, has_ed, dw, dn, has_aid, uaid


def pallas_see_3d_matrix(state, cand: jnp.ndarray) -> jnp.ndarray:
    """Drop-in GPU Pallas Triton replacement for `see_3d` in `refine_unit_vis_bits_3d`."""
    h, w, n_u, has_ed, dw, dn, has_aid, uaid = _prep_common(state)
    ids = jnp.arange(n_u, dtype=jnp.int32)
    stand_ov = jnp.uint8(0)
    op = _get_op(h, w, n_u, has_ed, has_aid, "sight", False)
    return op(state.terrain, state.unit_grid, dw, dn, state.unit_pos, state.unit_alive, state.unit_kneeling, state.unit_team, uaid, ids, ids, stand_ov, cand)


def pallas_see_3d_pairs(
    state,
    obs_ids: jnp.ndarray,
    tgt_ids: jnp.ndarray,
    cand: jnp.ndarray,
    standing_eye: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """General `(n_a, n_e)` GPU Pallas Triton 3D sight check (used by `turn_spot_before_walk` & `apply_rf_hit_reveal_3d`)."""
    h, w, n_u, has_ed, dw, dn, has_aid, uaid = _prep_common(state)
    use_ov = standing_eye is not None
    stand_ov = jnp.asarray(standing_eye, dtype=jnp.uint8) if use_ov else jnp.uint8(0)
    op = _get_op(h, w, n_u, has_ed, has_aid, "sight", use_ov)
    return op(state.terrain, state.unit_grid, dw, dn, state.unit_pos, state.unit_alive, state.unit_kneeling, state.unit_team, uaid, obs_ids, tgt_ids, stand_ov, cand)


def pallas_lof_matrix_cpp(state, ally_ids: jnp.ndarray, enemy_ids: jnp.ndarray, cand: jnp.ndarray) -> jnp.ndarray:
    """Drop-in GPU Pallas Triton replacement for `core_lof_matrix_cpp` / `core_lof_row_cpp` / `apply_rf_hit_reveal_3d`."""
    h, w, n_u, has_ed, dw, dn, has_aid, uaid = _prep_common(state)
    stand_ov = jnp.uint8(0)
    op = _get_op(h, w, n_u, has_ed, has_aid, "lof", False)
    return op(state.terrain, state.unit_grid, dw, dn, state.unit_pos, state.unit_alive, state.unit_kneeling, state.unit_team, uaid, ally_ids, enemy_ids, stand_ov, cand)


# ---------------------------------------------------------------------------
# Single-pair find_aim_cpp + single-ray calc_line_voxel_cpp_pos (combat hot path)
# ---------------------------------------------------------------------------

def _make_find_aim_single_kernel(*, h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool):
    """Grid `(B,)` Pallas Triton kernel for `find_aim_cpp_dyn` inside `resolve_fire_action`."""
    from jax.experimental import pallas as pl

    def kernel(
        terrain_ref, ugrid_ref, dw_ref, dn_ref, upos_ref, ualive_ref, ukneel_ref, uteam_ref, uaid_ref,
        sh_ref, tg_ref, act_ref,
        ok_ref, aim_ref,
    ):
        b = pl.program_id(0)
        ok_ref[b] = jnp.uint8(1)
        aim_ref[b, 0] = jnp.int32(0)
        aim_ref[b, 1] = jnp.int32(0)
        aim_ref[b, 2] = jnp.int32(0)
        act = act_ref[b] != jnp.uint8(0)

        @pl.when(act)
        def _run():
            u = sh_ref[b]
            e = tg_ref[b]
            sy_u = upos_ref[b, u, 0]
            sx_u = upos_ref[b, u, 1]
            u_kneel = ukneel_ref[b, u] != jnp.uint8(0)
            is_player = uteam_ref[b, u] == jnp.int32(0)

            def _voxel_check(py, px, pz):
                tx = px >> jnp.int32(4)
                ty = py >> jnp.int32(4)
                tz = pz // jnp.int32(24)
                oob = (
                    (px < jnp.int32(0)) | (py < jnp.int32(0)) | (pz < jnp.int32(0))
                    | (tx >= jnp.int32(w)) | (ty >= jnp.int32(h)) | (tz >= jnp.int32(4))
                )
                cy = jnp.clip(ty, jnp.int32(0), jnp.int32(h - 1))
                cx = jnp.clip(tx, jnp.int32(0), jnp.int32(w - 1))
                tv = terrain_ref[b, cy, cx]
                in_z0 = (~oob) & (tz == jnp.int32(0))
                lx = px & jnp.int32(15)
                ly = py & jnp.int32(15)
                if has_edge_doors:
                    door_blk = (
                        ((dw_ref[b, cy, cx] != jnp.uint8(0)) & ((jnp.int32(15) - lx) < jnp.int32(2)))
                        | ((dn_ref[b, cy, cx] != jnp.uint8(0)) & (ly < jnp.int32(2)))
                    )
                else:
                    is_door = tv == jnp.uint8(3)
                    yn = jnp.clip(cy - jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                    ys = jnp.clip(cy + jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                    tn = terrain_ref[b, yn, cx]
                    ts = terrain_ref[b, ys, cx]
                    wl_n = (cy == jnp.int32(0)) | (tn == jnp.uint8(2)) | (tn == jnp.uint8(3))
                    wl_s = (cy == jnp.int32(h - 1)) | (ts == jnp.uint8(2)) | (ts == jnp.uint8(3))
                    is_west_d = wl_n & wl_s
                    door_blk = is_door & jnp.where(is_west_d, (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
                blk = in_z0 & ((tv == jnp.uint8(2)) | ((tv == jnp.uint8(1)) & (pz < jnp.int32(12))) | door_blk)
                uid_v = ugrid_ref[b, cy, cx].astype(jnp.int32)
                uid_c = jnp.clip(uid_v, jnp.int32(0), jnp.int32(n_u - 1))
                u_valid = in_z0 & (uid_v >= jnp.int32(0)) & (uid_v != u) & (ualive_ref[b, uid_c] != jnp.uint8(0))
                uh = jnp.where(ukneel_ref[b, uid_c] != jnp.uint8(0), jnp.int32(14), jnp.int32(22))
                if has_aid:
                    r2_4 = jnp.where(uaid_ref[b, uid_c] == jnp.int32(3), jnp.int32(16), jnp.int32(36))
                else:
                    r2_4 = jnp.int32(36)
                dx_c = jnp.int32(2) * lx - jnp.int32(15)
                dy_c = jnp.int32(2) * ly - jnp.int32(15)
                in_cyl = (dx_c * dx_c + dy_c * dy_c) <= r2_4
                hit_u = u_valid & (~blk) & (pz > jnp.int32(0)) & (pz <= uh) & in_cyl
                return oob | blk | hit_u, hit_u, jnp.where(hit_u, uid_v, jnp.int32(-1))

            def _trace_line(oy, ox, oz, ty, tx, tz, skip_flag):
                x0, x1 = ox, tx
                y0, y1 = oy, ty
                z0, z1 = oz, tz
                swap_xy = jnp.abs(y1 - y0) > jnp.abs(x1 - x0)
                x0, y0 = jnp.where(swap_xy, y0, x0), jnp.where(swap_xy, x0, y0)
                x1, y1 = jnp.where(swap_xy, y1, x1), jnp.where(swap_xy, x1, y1)
                swap_xz = jnp.abs(z1 - z0) > jnp.abs(x1 - x0)
                x0, z0 = jnp.where(swap_xz, z0, x0), jnp.where(swap_xz, x0, z0)
                x1, z1 = jnp.where(swap_xz, z1, x1), jnp.where(swap_xz, x1, z1)
                dx = jnp.abs(x1 - x0)
                dy = jnp.abs(y1 - y0)
                dz = jnp.abs(z1 - z0)
                sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
                sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
                sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

                def _unswap(ux, uy, uz):
                    cx, cy, cz = ux, uy, uz
                    cx, cz = jnp.where(swap_xz, cz, cx), jnp.where(swap_xz, cx, cz)
                    cx, cy = jnp.where(swap_xy, cy, cx), jnp.where(swap_xy, cx, cy)
                    return cy, cx, cz

                def _lbody(carry):
                    x, y, z, dxy, dxz, _, _, _ = carry
                    py0, px0, pz0 = _unswap(x, y, z)
                    ne0, hu0, u0 = _voxel_check(py0, px0, pz0)
                    end0 = ne0 | (x == x1)
                    dxy1 = dxy - dy
                    dxz1 = dxz - dz
                    do_y = (~end0) & (dxy1 < jnp.int32(0))
                    y1n = jnp.where(do_y, y + sy, y)
                    dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
                    py1, px1, pz1 = _unswap(x, y1n, z)
                    ne1, hu1, u1 = _voxel_check(py1, px1, pz1)
                    ne1 = do_y & ne1
                    do_z = (~end0) & (~ne1) & (dxz1 < jnp.int32(0))
                    z1n = jnp.where(do_z, z + sz, z)
                    dxz2 = jnp.where(do_z, dxz1 + dx, dxz1)
                    py2, px2, pz2 = _unswap(x, y1n, z1n)
                    ne2, hu2, u2 = _voxel_check(py2, px2, pz2)
                    ne2 = do_z & ne2
                    done = end0 | ne1 | ne2
                    hit = jnp.where(ne0, hu0, jnp.where(x == x1, jnp.bool_(False), jnp.where(ne1, hu1, jnp.where(ne2, hu2, jnp.bool_(False)))))
                    uid_h = jnp.where(ne0, u0, jnp.where(x == x1, jnp.int32(-1), jnp.where(ne1, u1, jnp.where(ne2, u2, jnp.int32(-1)))))
                    return (x + sx, y1n, z1n, dxy2, dxz2, done, hit, uid_h)

                init = (x0, y0, z0, dx // jnp.int32(2), dx // jnp.int32(2), skip_flag, jnp.bool_(False), jnp.int32(-1))
                _, _, _, _, _, _, hit, uid_h = jax.lax.while_loop(lambda cc: ~cc[5], _lbody, init)
                return hit, uid_h

            ey_t = upos_ref[b, e, 0]
            ex_t = upos_ref[b, e, 1]
            d_cpp = _direction_to_cpp_scalar(ey_t - sy_u, ex_t - sx_u)
            oy = sy_u * jnp.int32(16) + _sel8(d_cpp, jnp.int32(1), jnp.int32(1), jnp.int32(8), jnp.int32(15), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1))
            ox = sx_u * jnp.int32(16) + _sel8(d_cpp, jnp.int32(8), jnp.int32(14), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1), jnp.int32(1), jnp.int32(1))
            oz = jnp.where(u_kneel, jnp.int32(10), jnp.int32(18))
            ty0 = ey_t * jnp.int32(16) + jnp.int32(8)
            tx0 = ex_t * jnp.int32(16) + jnp.int32(8)
            hr = jnp.where(ukneel_ref[b, e] != jnp.uint8(0), jnp.int32(14), jnp.int32(22))
            rad = jnp.where(uaid_ref[b, e] == jnp.int32(3), jnp.int32(2), jnp.int32(3)) if has_aid else jnp.int32(3)
            rx = (tx0 - ox).astype(jnp.float32)
            ry = (ty0 - oy).astype(jnp.float32)
            nrm = jnp.maximum(jnp.sqrt(rx * rx + ry * ry), jnp.float32(1.0))

            def _run_player(_p):
                r2f = jnp.maximum(jnp.int32(1), rad - jnp.int32(1)).astype(jnp.float32)
                r3f = rad.astype(jnp.float32)
                rel_x2 = jnp.floor(ry * r2f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_y2 = jnp.floor(-rx * r2f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_x3 = jnp.floor(ry * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_y3 = jnp.floor(-rx * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                tch = hr // jnp.int32(2)
                tch = tch + ((hr - tch) % jnp.int32(2))
                hcnt = hr // jnp.int32(2)
                hcnt = jnp.minimum(jnp.int32(12), hcnt + (hcnt % jnp.int32(2)))

                def _pbody(st):
                    idx, _, fy, fx, fz = st
                    hi = idx // jnp.int32(5)
                    vi = idx - hi * jnp.int32(5)
                    sz = tch + _hfc_val(hi)
                    vr = (hi <= hcnt) & (sz >= jnp.int32(1)) & (sz <= hr)
                    dx_v = _sel5(vi, jnp.int32(0), rel_x2, -rel_x2, rel_x3, -rel_x3)
                    dy_v = _sel5(vi, jnp.int32(0), rel_y2, -rel_y2, rel_y3, -rel_y3)
                    ay = ty0 + dy_v
                    ax = tx0 + dx_v
                    hit, hu = _trace_line(oy, ox, oz, ay, ax, sz, ~vr)
                    ok = vr & hit & (hu == e)
                    return (idx + jnp.int32(1), ok, jnp.where(ok, ay, fy), jnp.where(ok, ax, fx), jnp.where(ok, sz, fz))

                _, found, sy_f, sx_f, sz_f = jax.lax.while_loop(
                    lambda st: (~st[1]) & (st[0] < jnp.int32(65)),
                    _pbody,
                    (jnp.int32(0), jnp.bool_(False), ty0, tx0, tch),
                )
                return found, sy_f, sx_f, sz_f

            def _run_ai(_a):
                r3f = rad.astype(jnp.float32)
                rel_x = jnp.floor(ry * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                rel_y = jnp.floor(-rx * r3f / nrm + jnp.float32(0.5)).astype(jnp.int32)
                h0 = (hr * jnp.int32(3)) // jnp.int32(4)
                h1 = jnp.int32(1) + jnp.ceil(hr.astype(jnp.float32) * jnp.float32(0.25)).astype(jnp.int32)
                h2 = hr
                h3 = jnp.int32(1)

                def _abody(st):
                    idx, _, fy, fx, fz = st
                    hi = jnp.where(idx < jnp.int32(3), jnp.int32(0), jnp.where(idx < jnp.int32(6), jnp.int32(1), jnp.where(idx < jnp.int32(11), jnp.int32(2), jnp.int32(3))))
                    vi = jnp.where(idx < jnp.int32(3), idx, jnp.where(idx < jnp.int32(6), idx - jnp.int32(3), jnp.where(idx < jnp.int32(11), idx - jnp.int32(6), idx - jnp.int32(11))))
                    sz = _sel4(hi, h0, h1, h2, h3)
                    dx_v = _sel5(vi, jnp.int32(0), rel_x, -rel_x, rel_y, -rel_y)
                    dy_v = _sel5(vi, jnp.int32(0), rel_y, -rel_y, -rel_x, rel_x)
                    ay = ty0 + dy_v
                    ax = tx0 + dx_v
                    hit, hu = _trace_line(oy, ox, oz, ay, ax, sz, jnp.bool_(False))
                    ok = hit & (hu == e)
                    return (idx + jnp.int32(1), ok, jnp.where(ok, ay, fy), jnp.where(ok, ax, fx), jnp.where(ok, sz, fz))

                _, found, sy_f, sx_f, sz_f = jax.lax.while_loop(
                    lambda st: (~st[1]) & (st[0] < jnp.int32(16)),
                    _abody,
                    (jnp.int32(0), jnp.bool_(False), ty0, tx0, h0),
                )
                return found, sy_f, sx_f, sz_f

            found, sy_f, sx_f, sz_f = jax.lax.cond(is_player, _run_player, _run_ai, None)
            ok_ref[b] = found.astype(jnp.uint8)
            aim_ref[b, 0] = sy_f
            aim_ref[b, 1] = sx_f
            aim_ref[b, 2] = sz_f

    return kernel


def _launch_find_aim_single_batched(
    terrain, ugrid, dw, dn, upos, ualive, ukneel, uteam, uaid, sh_idx, tg_idx, active,
    *, h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(terrain.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_find_aim_single_kernel(h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid)
    ok_u8, aim = pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct((b,), jnp.uint8), jax.ShapeDtypeStruct((b, 3), jnp.int32)),
        grid=(b,),
        in_specs=[any_s] * 12,
        out_specs=(any_s, any_s),
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_find_aim_single_h{h}_w{w}_ed{int(has_edge_doors)}",
    )(
        terrain.astype(jnp.uint8), ugrid.astype(jnp.int8), dw.astype(jnp.uint8), dn.astype(jnp.uint8),
        upos.astype(jnp.int32), ualive.astype(jnp.uint8), ukneel.astype(jnp.uint8),
        uteam.astype(jnp.int32), uaid.astype(jnp.int32),
        sh_idx.astype(jnp.int32), tg_idx.astype(jnp.int32), active.astype(jnp.uint8),
    )
    return ok_u8 != jnp.uint8(0), aim


def _make_custom_vmap_find_aim_single(h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool):
    @custom_vmap
    def _op(terrain, ugrid, dw, dn, upos, ualive, ukneel, uteam, uaid, sh_idx, tg_idx, active):
        ok, aim = _launch_find_aim_single_batched(
            terrain[None], ugrid[None], dw[None], dn[None], upos[None],
            ualive[None], ukneel[None], uteam[None], uaid[None],
            sh_idx[None], tg_idx[None], active[None],
            h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid,
        )
        return ok[0], aim[0]

    @_op.def_vmap
    def _op_vmap(axis_size, in_batched, *args):
        b_args = tuple(
            a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
            for a, is_b in zip(args, in_batched)
        )
        ok, aim = _launch_find_aim_single_batched(
            *b_args, h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid,
        )
        return (ok, aim), (True, True)

    return _op


def pallas_find_aim_single(state, shooter_idx: jnp.ndarray, target_idx: jnp.ndarray, active: jnp.ndarray):
    """GPU Pallas Triton single-pair `find_aim_cpp_dyn` (returns `(True, zeros(3))` when inactive)."""
    h, w, n_u, has_ed, dw, dn, has_aid, uaid = _prep_common(state)
    key = ("find_aim_single", h, w, n_u, has_ed, has_aid)
    op = _OP_CACHE.get(key)
    if op is None:
        op = _make_custom_vmap_find_aim_single(h, w, n_u, has_ed, has_aid)
        _OP_CACHE[key] = op
    return op(
        state.terrain, state.unit_grid, dw, dn, state.unit_pos, state.unit_alive,
        state.unit_kneeling, state.unit_team, uaid,
        jnp.asarray(shooter_idx, dtype=jnp.int32),
        jnp.asarray(target_idx, dtype=jnp.int32),
        jnp.asarray(active, dtype=jnp.bool_),
    )


def _make_calc_line_pos_kernel(*, h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool):
    """Grid `(B,)` Pallas Triton kernel for `calc_line_voxel_cpp_pos`."""
    from jax.experimental import pallas as pl

    def kernel(
        terrain_ref, ugrid_ref, dw_ref, dn_ref, ualive_ref, ukneel_ref, uaid_ref,
        sh_ref, org_ref, tgt_ref, act_ref,
        hit_ref, uid_ref, pos_ref,
    ):
        b = pl.program_id(0)
        hit_ref[b] = jnp.uint8(0)
        uid_ref[b] = jnp.int32(-1)
        pos_ref[b, 0] = jnp.int32(-1)
        pos_ref[b, 1] = jnp.int32(-1)
        pos_ref[b, 2] = jnp.int32(-1)
        act = act_ref[b] != jnp.uint8(0)

        @pl.when(act)
        def _run():
            u = sh_ref[b]
            oy = org_ref[b, 0]
            ox = org_ref[b, 1]
            oz = org_ref[b, 2]
            ty = tgt_ref[b, 0]
            tx = tgt_ref[b, 1]
            tz = tgt_ref[b, 2]

            def _voxel_check(py, px, pz):
                tx_ = px >> jnp.int32(4)
                ty_ = py >> jnp.int32(4)
                tz_ = pz // jnp.int32(24)
                oob = (
                    (px < jnp.int32(0)) | (py < jnp.int32(0)) | (pz < jnp.int32(0))
                    | (tx_ >= jnp.int32(w)) | (ty_ >= jnp.int32(h)) | (tz_ >= jnp.int32(4))
                )
                cy = jnp.clip(ty_, jnp.int32(0), jnp.int32(h - 1))
                cx = jnp.clip(tx_, jnp.int32(0), jnp.int32(w - 1))
                tv = terrain_ref[b, cy, cx]
                in_z0 = (~oob) & (tz_ == jnp.int32(0))
                lx = px & jnp.int32(15)
                ly = py & jnp.int32(15)
                if has_edge_doors:
                    door_blk = (
                        ((dw_ref[b, cy, cx] != jnp.uint8(0)) & ((jnp.int32(15) - lx) < jnp.int32(2)))
                        | ((dn_ref[b, cy, cx] != jnp.uint8(0)) & (ly < jnp.int32(2)))
                    )
                else:
                    is_door = tv == jnp.uint8(3)
                    yn = jnp.clip(cy - jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                    ys = jnp.clip(cy + jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                    tn = terrain_ref[b, yn, cx]
                    ts = terrain_ref[b, ys, cx]
                    wl_n = (cy == jnp.int32(0)) | (tn == jnp.uint8(2)) | (tn == jnp.uint8(3))
                    wl_s = (cy == jnp.int32(h - 1)) | (ts == jnp.uint8(2)) | (ts == jnp.uint8(3))
                    is_west_d = wl_n & wl_s
                    door_blk = is_door & jnp.where(is_west_d, (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
                blk = in_z0 & ((tv == jnp.uint8(2)) | ((tv == jnp.uint8(1)) & (pz < jnp.int32(12))) | door_blk)
                uid_v = ugrid_ref[b, cy, cx].astype(jnp.int32)
                uid_c = jnp.clip(uid_v, jnp.int32(0), jnp.int32(n_u - 1))
                u_valid = in_z0 & (uid_v >= jnp.int32(0)) & (uid_v != u) & (ualive_ref[b, uid_c] != jnp.uint8(0))
                uh = jnp.where(ukneel_ref[b, uid_c] != jnp.uint8(0), jnp.int32(14), jnp.int32(22))
                r2_4 = jnp.where(uaid_ref[b, uid_c] == jnp.int32(3), jnp.int32(16), jnp.int32(36)) if has_aid else jnp.int32(36)
                dx_c = jnp.int32(2) * lx - jnp.int32(15)
                dy_c = jnp.int32(2) * ly - jnp.int32(15)
                in_cyl = (dx_c * dx_c + dy_c * dy_c) <= r2_4
                hit_u = u_valid & (~blk) & (pz > jnp.int32(0)) & (pz <= uh) & in_cyl
                return oob | blk | hit_u, hit_u, jnp.where(hit_u, uid_v, jnp.int32(-1))

            x0, x1 = ox, tx
            y0, y1 = oy, ty
            z0, z1 = oz, tz
            swap_xy = jnp.abs(y1 - y0) > jnp.abs(x1 - x0)
            x0, y0 = jnp.where(swap_xy, y0, x0), jnp.where(swap_xy, x0, y0)
            x1, y1 = jnp.where(swap_xy, y1, x1), jnp.where(swap_xy, x1, y1)
            swap_xz = jnp.abs(z1 - z0) > jnp.abs(x1 - x0)
            x0, z0 = jnp.where(swap_xz, z0, x0), jnp.where(swap_xz, x0, z0)
            x1, z1 = jnp.where(swap_xz, z1, x1), jnp.where(swap_xz, x1, z1)
            dx = jnp.abs(x1 - x0)
            dy = jnp.abs(y1 - y0)
            dz = jnp.abs(z1 - z0)
            sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
            sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
            sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

            def _unswap(ux, uy, uz):
                cx, cy, cz = ux, uy, uz
                cx, cz = jnp.where(swap_xz, cz, cx), jnp.where(swap_xz, cx, cz)
                cx, cy = jnp.where(swap_xy, cy, cx), jnp.where(swap_xy, cx, cy)
                return cy, cx, cz

            def _body(carry):
                x, y, z, dxy, dxz, _, _, _, _, _, _ = carry
                py0, px0, pz0 = _unswap(x, y, z)
                ne0, hu0, u0 = _voxel_check(py0, px0, pz0)
                end0 = ne0 | (x == x1)
                dxy1 = dxy - dy
                dxz1 = dxz - dz
                do_y = (~end0) & (dxy1 < jnp.int32(0))
                y1n = jnp.where(do_y, y + sy, y)
                dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
                py1, px1, pz1 = _unswap(x, y1n, z)
                ne1, hu1, u1 = _voxel_check(py1, px1, pz1)
                ne1 = do_y & ne1
                do_z = (~end0) & (~ne1) & (dxz1 < jnp.int32(0))
                z1n = jnp.where(do_z, z + sz, z)
                dxz2 = jnp.where(do_z, dxz1 + dx, dxz1)
                py2, px2, pz2 = _unswap(x, y1n, z1n)
                ne2, hu2, u2 = _voxel_check(py2, px2, pz2)
                ne2 = do_z & ne2
                done = end0 | ne1 | ne2
                hit = jnp.where(ne0, hu0, jnp.where(x == x1, jnp.bool_(False), jnp.where(ne1, hu1, jnp.where(ne2, hu2, jnp.bool_(False)))))
                uid_h = jnp.where(ne0, u0, jnp.where(x == x1, jnp.int32(-1), jnp.where(ne1, u1, jnp.where(ne2, u2, jnp.int32(-1)))))
                hy = jnp.where(ne0, py0, jnp.where(ne1, py1, jnp.where(ne2, py2, jnp.int32(-1))))
                hx = jnp.where(ne0, px0, jnp.where(ne1, px1, jnp.where(ne2, px2, jnp.int32(-1))))
                hz = jnp.where(ne0, pz0, jnp.where(ne1, pz1, jnp.where(ne2, pz2, jnp.int32(-1))))
                return (x + sx, y1n, z1n, dxy2, dxz2, done, hit, uid_h, hy, hx, hz)

            init = (
                x0, y0, z0, dx // jnp.int32(2), dx // jnp.int32(2),
                jnp.bool_(False), jnp.bool_(False), jnp.int32(-1),
                jnp.int32(-1), jnp.int32(-1), jnp.int32(-1),
            )
            _, _, _, _, _, _, hit, uid_h, hy, hx, hz = jax.lax.while_loop(lambda cc: ~cc[5], _body, init)
            hit_ref[b] = hit.astype(jnp.uint8)
            uid_ref[b] = uid_h
            pos_ref[b, 0] = hy
            pos_ref[b, 1] = hx
            pos_ref[b, 2] = hz

    return kernel


def _launch_calc_line_pos_batched(
    terrain, ugrid, dw, dn, ualive, ukneel, uaid, sh_idx, org, tgt, active,
    *, h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(terrain.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_calc_line_pos_kernel(h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid)
    hit_u8, uid, pos = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b,), jnp.uint8),
            jax.ShapeDtypeStruct((b,), jnp.int32),
            jax.ShapeDtypeStruct((b, 3), jnp.int32),
        ),
        grid=(b,),
        in_specs=[any_s] * 11,
        out_specs=(any_s, any_s, any_s),
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_calc_line_pos_h{h}_w{w}_ed{int(has_edge_doors)}",
    )(
        terrain.astype(jnp.uint8), ugrid.astype(jnp.int8), dw.astype(jnp.uint8), dn.astype(jnp.uint8),
        ualive.astype(jnp.uint8), ukneel.astype(jnp.uint8), uaid.astype(jnp.int32),
        sh_idx.astype(jnp.int32), org.astype(jnp.int32), tgt.astype(jnp.int32), active.astype(jnp.uint8),
    )
    return hit_u8 != jnp.uint8(0), uid, pos[:, 0], pos[:, 1], pos[:, 2]


def _make_custom_vmap_calc_line_pos(h: int, w: int, n_u: int, has_edge_doors: bool, has_aid: bool):
    @custom_vmap
    def _op(terrain, ugrid, dw, dn, ualive, ukneel, uaid, sh_idx, org, tgt, active):
        hit, uid, hy, hx, hz = _launch_calc_line_pos_batched(
            terrain[None], ugrid[None], dw[None], dn[None],
            ualive[None], ukneel[None], uaid[None],
            sh_idx[None], org[None], tgt[None], active[None],
            h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid,
        )
        return hit[0], uid[0], hy[0], hx[0], hz[0]

    @_op.def_vmap
    def _op_vmap(axis_size, in_batched, *args):
        b_args = tuple(
            a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
            for a, is_b in zip(args, in_batched)
        )
        res = _launch_calc_line_pos_batched(
            *b_args, h=h, w=w, n_u=n_u, has_edge_doors=has_edge_doors, has_aid=has_aid,
        )
        return res, (True, True, True, True, True)

    return _op


def pallas_calc_line_voxel_pos(state, shooter_idx, oy, ox, oz, ty, tx, tz, active):
    """GPU Pallas Triton `calc_line_voxel_cpp_pos` (returns `(False, -1, -1, -1, -1)` when inactive)."""
    h, w, n_u, has_ed, dw, dn, has_aid, uaid = _prep_common(state)
    key = ("calc_line_pos", h, w, n_u, has_ed, has_aid)
    op = _OP_CACHE.get(key)
    if op is None:
        op = _make_custom_vmap_calc_line_pos(h, w, n_u, has_ed, has_aid)
        _OP_CACHE[key] = op
    org = jnp.stack([jnp.asarray(oy, jnp.int32), jnp.asarray(ox, jnp.int32), jnp.asarray(oz, jnp.int32)])
    tgt = jnp.stack([jnp.asarray(ty, jnp.int32), jnp.asarray(tx, jnp.int32), jnp.asarray(tz, jnp.int32)])
    return op(
        state.terrain, state.unit_grid, dw, dn, state.unit_alive, state.unit_kneeling, uaid,
        jnp.asarray(shooter_idx, dtype=jnp.int32), org, tgt, jnp.asarray(active, dtype=jnp.bool_),
    )


# ---------------------------------------------------------------------------
# RF / new_sighting_cpp 3D visibility + LOF (`core_rf._cpp_visible_3d`, `_cpp_can_react_3d`)
# ---------------------------------------------------------------------------

def _make_rf_cpp_kernel(*, h: int, w: int, n_u: int, has_aid: bool, check_lof: bool):
    """Grid `(B, n_u)` Pallas Triton kernel for exact `_cpp_visible_3d` / `_cpp_can_react_3d`."""
    from jax.experimental import pallas as pl

    def kernel(
        terrain_ref, ugrid_ref, upos_ref, ualive_ref, ukneel_ref, uteam_ref, uaid_ref,
        actor_ref, cand_ref, out_ref,
    ):
        b = pl.program_id(0)
        u_slot = pl.program_id(1)
        out_ref[b, u_slot] = jnp.uint8(0)
        c = cand_ref[b, u_slot] != jnp.uint8(0)

        @pl.when(c)
        def _run():
            act_u = actor_ref[b]
            if check_lof:
                viewer = u_slot
                target = act_u
            else:
                viewer = act_u
                target = u_slot

            by = upos_ref[b, viewer, 0]
            bx = upos_ref[b, viewer, 1]
            ay = upos_ref[b, target, 0]
            ax = upos_ref[b, target, 1]
            b_kn = ukneel_ref[b, viewer] != jnp.uint8(0)
            a_kn = ukneel_ref[b, target] != jnp.uint8(0)
            is_player = uteam_ref[b, viewer] == jnp.int32(0)
            a_r = jnp.where(uaid_ref[b, target] == jnp.int32(3), jnp.int32(2), jnp.int32(3)) if has_aid else jnp.int32(3)

            z0_i = b - b
            z0_u8 = z0_i.astype(jnp.uint8)
            f0_b = z0_i != z0_i
            c22_i = z0_i + jnp.int32(22)
            c36_i = z0_i + jnp.int32(36)

            def _load_tile_rf(ty_tx):
                ty_, tx_ = ty_tx
                tv = terrain_ref[b, ty_, tx_]

                def _calc_d(_):
                    yn = jnp.clip(ty_ - jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                    ys = jnp.clip(ty_ + jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                    tn = terrain_ref[b, yn, tx_]
                    ts = terrain_ref[b, ys, tx_]
                    wl_n = (ty_ == jnp.int32(0)) | (tn == jnp.uint8(2)) | (tn == jnp.uint8(3))
                    wl_s = (ty_ == jnp.int32(h - 1)) | (ts == jnp.uint8(2)) | (ts == jnp.uint8(3))
                    is_wd = wl_n & wl_s
                    return is_wd.astype(jnp.uint8), (~is_wd).astype(jnp.uint8)

                dw_v, dn_v = jax.lax.cond(
                    tv == jnp.uint8(3),
                    _calc_d,
                    lambda _: (z0_u8, z0_u8),
                    None,
                )
                u_v = ugrid_ref[b, ty_, tx_].astype(jnp.int32)
                u_cand = (u_v >= jnp.int32(0)) & (u_v != viewer)

                def _load_u(_):
                    uc = jnp.clip(u_v, jnp.int32(0), jnp.int32(n_u - 1))
                    ok = ualive_ref[b, uc] != jnp.uint8(0)
                    uh = jnp.where(ukneel_ref[b, uc] != jnp.uint8(0), jnp.int32(14), jnp.int32(22))
                    ur2 = jnp.where(uaid_ref[b, uc] == jnp.int32(3), jnp.int32(16), jnp.int32(36)) if has_aid else c36_i
                    return ok, uh, ur2

                uok, uh, ur2 = jax.lax.cond(u_cand, _load_u, lambda _: (f0_b, c22_i, c36_i), None)
                return (ty_, tx_, tv, dw_v, dn_v, uok, uh, ur2)

            def _vox_rf(vx, vy, vz, tc):
                oob = (
                    (vx < jnp.int32(0)) | (vx >= jnp.int32(w * 16))
                    | (vy < jnp.int32(0)) | (vy >= jnp.int32(h * 16))
                    | (vz < jnp.int32(0)) | (vz >= jnp.int32(96))
                )
                in_gz = (~oob) & (vz < jnp.int32(24))
                tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                tc_n = jax.lax.cond(
                    (ty_ != tc[0]) | (tx_ != tc[1]),
                    lambda _: _load_tile_rf((ty_, tx_)),
                    lambda _: tc,
                    None,
                )
                _, _, tv, dw_v, dn_v, uok, uh, u_r2 = tc_n
                lx = vx & jnp.int32(15)
                ly = vy & jnp.int32(15)
                lz = jnp.clip(vz, jnp.int32(0), jnp.int32(23)) >> jnp.int32(1)
                door_blk = (
                    ((dw_v != jnp.uint8(0)) & ((jnp.int32(15) - lx) < jnp.int32(2)))
                    | ((dn_v != jnp.uint8(0)) & (ly < jnp.int32(2)))
                )
                wall_or_door = in_gz & ((tv == jnp.uint8(2)) | door_blk)
                thit = wall_or_door | (
                    in_gz & ((lz == jnp.int32(0)) | ((tv == jnp.uint8(1)) & (lz < jnp.int32(6))))
                )
                ceil_hit = (~oob) & (vz >= jnp.int32(24)) & ((vz % jnp.int32(24)) == jnp.int32(0))
                dx_c = jnp.int32(2) * lx - jnp.int32(15)
                dy_c = jnp.int32(2) * ly - jnp.int32(15)
                uhit = (
                    in_gz & uok & (~thit)
                    & (vz > jnp.int32(0)) & (vz <= uh)
                    & ((dx_c * dx_c + dy_c * dy_c) <= u_r2)
                )
                is_tgt_t = in_gz & (ty_ == ay) & (tx_ == ax)
                return oob | thit | ceil_hit | uhit, (~oob) & uhit, wall_or_door, is_tgt_t, tc_n

            def _calc_line_rf(ox, oy, oz, tx, ty, tz, track_dist: bool, run_flag):
                sxy = jnp.abs(ty - oy) > jnp.abs(tx - ox)
                x0a = jnp.where(sxy, oy, ox)
                y0a = jnp.where(sxy, ox, oy)
                x1a = jnp.where(sxy, ty, tx)
                y1a = jnp.where(sxy, tx, ty)
                sxz = jnp.abs(tz - oz) > jnp.abs(x1a - x0a)
                x0 = jnp.where(sxz, oz, x0a)
                z0 = jnp.where(sxz, x0a, oz)
                x1 = jnp.where(sxz, tz, x1a)
                z1 = jnp.where(sxz, x1a, tz)
                y0, y1 = y0a, y1a
                adx = jnp.abs(x1 - x0)
                ady = jnp.abs(y1 - y0)
                adz = jnp.abs(z1 - z0)
                sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
                sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
                sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

                def _unswap(x_, y_, z_):
                    cx1 = jnp.where(sxz, z_, x_)
                    cz1 = jnp.where(sxz, x_, z_)
                    cx2 = jnp.where(sxy, y_, cx1)
                    cy2 = jnp.where(sxy, cx1, y_)
                    return cx2, cy2, cz1

                tc_init_rf = (
                    jnp.int32(-1), jnp.int32(-1), jnp.uint8(0), jnp.uint8(0), jnp.uint8(0),
                    jnp.bool_(False), jnp.int32(22), jnp.int32(36),
                )

                if not track_dist:
                    def _lbody0(st):
                        x, y, z, dxy, dxz, _, _, _, _, _, _, saw_tgt, tc = st
                        px0, py0, pz0 = _unswap(x, y, z)
                        h0, u0, wd0, tg0, tc0 = _vox_rf(px0, py0, pz0, tc)
                        at_end = x == x1
                        cont0 = (~h0) & (~at_end)
                        dxy1 = dxy - ady
                        sy_cond = dxy1 < jnp.int32(0)
                        y1_s = jnp.where(sy_cond, y + sy, y)
                        ndxy = jnp.where(sy_cond, dxy1 + adx, dxy1)
                        px1, py1, pz1 = _unswap(x, y1_s, z)
                        do1 = cont0 & sy_cond
                        h1, u1, wd1, tg1, tc1 = jax.lax.cond(
                            do1,
                            lambda t: _vox_rf(px1, py1, pz1, t),
                            lambda t: (f0_b, f0_b, f0_b, f0_b, t),
                            tc0,
                        )
                        cont1 = cont0 & (~h1)
                        dxz1 = dxz - adz
                        sz_cond = dxz1 < jnp.int32(0)
                        z1_s = jnp.where(sz_cond, z + sz, z)
                        ndxz = jnp.where(sz_cond, dxz1 + adx, dxz1)
                        px2, py2, pz2 = _unswap(x, y1_s, z1_s)
                        do2 = cont1 & sz_cond
                        h2, u2, wd2, tg2, tc2 = jax.lax.cond(
                            do2,
                            lambda t: _vox_rf(px2, py2, pz2, t),
                            lambda t: (f0_b, f0_b, f0_b, f0_b, t),
                            tc1,
                        )
                        cont_next = cont1 & (~h2)
                        hit_u = jnp.where(h0, u0, jnp.where(h1, u1, u2))
                        ix = jnp.where(h0, px0, jnp.where(h1, px1, px2))
                        iy = jnp.where(h0, py0, jnp.where(h1, py1, py2))
                        iz = jnp.where(h0, pz0, jnp.where(h1, pz1, pz2))
                        wd_h = jnp.where(h0, wd0, jnp.where(h1, wd1, wd2))
                        saw_tgt_n = saw_tgt | tg0 | tg1 | tg2
                        wb_out = (~saw_tgt_n) & wd_h
                        return (x + sx, y1_s, z1_s, ndxy, ndxz, cont_next, hit_u, ix, iy, iz, wb_out, saw_tgt_n, tc2)

                    init0 = (
                        x0, y0, z0, adx >> jnp.int32(1), adx >> jnp.int32(1), run_flag,
                        jnp.bool_(False), jnp.int32(0), jnp.int32(0), jnp.int32(0),
                        jnp.bool_(False), jnp.bool_(False), tc_init_rf,
                    )
                    res0 = jax.lax.while_loop(lambda st: st[5], _lbody0, init0)
                    return res0[6], res0[7], res0[8], res0[9], jnp.int32(0), res0[10]

                def _push(px, py, pz, p0x, p0y, p0z, p1x, p1y, p1z, pv2x, pv2y, pv2z, pv1x, pv1y, pv1z, n_pts, vdist):
                    d01 = jnp.sqrt(((p1x - p0x) ** 2 + (p1y - p0y) ** 2 + (p1z - p0z) ** 2).astype(jnp.float32))
                    d_cur = jnp.sqrt(((px - pv2x) ** 2 + (py - pv2y) ** 2 + (pz - pv2z) ** 2).astype(jnp.float32))
                    d_first = jnp.sqrt(((px - p0x) ** 2 + (py - p0y) ** 2 + (pz - p0z) ** 2).astype(jnp.float32))
                    step = jnp.where(
                        n_pts == jnp.int32(0), jnp.float32(0.0),
                        jnp.where(n_pts == jnp.int32(1), d_first, jnp.where(n_pts == jnp.int32(2), d01, jnp.float32(0.5) * d_cur)),
                    )
                    is0 = n_pts == jnp.int32(0)
                    is1 = n_pts == jnp.int32(1)
                    return (
                        jnp.where(is0, px, p0x), jnp.where(is0, py, p0y), jnp.where(is0, pz, p0z),
                        jnp.where(is1, px, p1x), jnp.where(is1, py, p1y), jnp.where(is1, pz, p1z),
                        pv1x, pv1y, pv1z, px, py, pz,
                        n_pts + jnp.int32(1), vdist + step,
                    )

                def _lbody1(st):
                    (x, y, z, dxy, dxz, _, p0x, p0y, p0z, p1x, p1y, p1z, pv2x, pv2y, pv2z, pv1x, pv1y, pv1z, n_pts, vdist, tc) = st
                    px0, py0, pz0 = _unswap(x, y, z)
                    (p0x, p0y, p0z, p1x, p1y, p1z, pv2x, pv2y, pv2z, pv1x, pv1y, pv1z, n_pts, vdist) = _push(
                        px0, py0, pz0, p0x, p0y, p0z, p1x, p1y, p1z, pv2x, pv2y, pv2z, pv1x, pv1y, pv1z, n_pts, vdist
                    )
                    h0, _, _, _, tc0 = _vox_rf(px0, py0, pz0, tc)
                    at_end = x == x1
                    cont0 = (~h0) & (~at_end)

                    dxy1 = dxy - ady
                    sy_cond = dxy1 < jnp.int32(0)
                    y1_s = jnp.where(sy_cond, y + sy, y)
                    ndxy = jnp.where(sy_cond, dxy1 + adx, dxy1)
                    px1, py1, pz1 = _unswap(x, y1_s, z)
                    do1 = cont0 & sy_cond

                    def _step_d1(arg):
                        p_st, t_c = arg
                        h_r, _, _, _, t_n = _vox_rf(px1, py1, pz1, t_c)
                        q = _push(px1, py1, pz1, *p_st)
                        return h_r, q, t_n

                    p_cur = (p0x, p0y, p0z, p1x, p1y, p1z, pv2x, pv2y, pv2z, pv1x, pv1y, pv1z, n_pts, vdist)
                    h1, p_cur1, tc1 = jax.lax.cond(
                        do1,
                        _step_d1,
                        lambda arg: (f0_b, arg[0], arg[1]),
                        (p_cur, tc0),
                    )
                    cont1 = cont0 & (~h1)
                    dxz1 = dxz - adz
                    sz_cond = dxz1 < jnp.int32(0)
                    z1_s = jnp.where(sz_cond, z + sz, z)
                    ndxz = jnp.where(sz_cond, dxz1 + adx, dxz1)
                    px2, py2, pz2 = _unswap(x, y1_s, z1_s)
                    do2 = cont1 & sz_cond

                    def _step_d2(arg):
                        p_st, t_c = arg
                        h_r, _, _, _, t_n = _vox_rf(px2, py2, pz2, t_c)
                        q = _push(px2, py2, pz2, *p_st)
                        return h_r, q, t_n

                    h2, p_cur2, tc2 = jax.lax.cond(
                        do2,
                        _step_d2,
                        lambda arg: (f0_b, arg[0], arg[1]),
                        (p_cur1, tc1),
                    )
                    (p0x, p0y, p0z, p1x, p1y, p1z, pv2x, pv2y, pv2z, pv1x, pv1y, pv1z, n_pts, vdist) = p_cur2
                    cont_next = cont1 & (~h2)
                    return (
                        x + sx, y1_s, z1_s, ndxy, ndxz, cont_next,
                        p0x, p0y, p0z, p1x, p1y, p1z, pv2x, pv2y, pv2z, pv1x, pv1y, pv1z, n_pts, vdist, tc2,
                    )

                init1 = (
                    x0, y0, z0, adx >> jnp.int32(1), adx >> jnp.int32(1), run_flag,
                    ox, oy, oz, ox, oy, oz, ox, oy, oz, ox, oy, oz, jnp.int32(0), jnp.float32(0.0), tc_init_rf,
                )
                res1 = jax.lax.while_loop(lambda st: st[5], _lbody1, init1)
                return jnp.bool_(False), jnp.int32(0), jnp.int32(0), jnp.int32(0), res1[19].astype(jnp.int32), jnp.bool_(False)

            def _can_target_rf(ox, oy, oz, run_all):
                hr = jnp.where(a_kn, jnp.int32(14), jnp.int32(22))
                tvx = ax * jnp.int32(16) + jnp.int32(8)
                tvy = ay * jnp.int32(16) + jnp.int32(8)
                ubox = a_r + jnp.int32(1)
                uminx, umaxx = tvx - ubox, tvx + ubox
                uminy, umaxy = tvy - ubox, tvy + ubox
                rx = (tvx - ox).astype(jnp.float32)
                ry = (tvy - oy).astype(jnp.float32)
                dist2d = jnp.sqrt(rx * rx + ry * ry)
                ok_d = (dist2d > jnp.float32(0.0)) & run_all
                safe_d = jnp.maximum(dist2d, jnp.float32(1.0))
                n2 = (a_r - jnp.int32(1)).astype(jnp.float32) / safe_d
                n3 = a_r.astype(jnp.float32) / safe_d
                kx2 = jnp.floor(ry * n2 + jnp.float32(0.5)).astype(jnp.int32)
                ky2 = jnp.floor((-rx) * n2 + jnp.float32(0.5)).astype(jnp.int32)
                kx3 = jnp.floor(ry * n3 + jnp.float32(0.5)).astype(jnp.int32)
                ky3 = jnp.floor((-rx) * n3 + jnp.float32(0.5)).astype(jnp.int32)

                def _do_pl(_p):
                    aim_above = oz > hr
                    tc = hr >> jnp.int32(1)
                    tc = tc + ((hr - tc) & jnp.int32(1))
                    hc_raw = hr >> jnp.int32(1)
                    hc = jnp.minimum(jnp.int32(12), hc_raw + (hc_raw & jnp.int32(1)))
                    pl_pc = jnp.where(aim_above, jnp.int32(7), jnp.int32(5))

                    def _pb(st):
                        k, _, fx, fy, fz, blk_vi = st
                        hi = k // jnp.int32(7)
                        vi = k - hi * jnp.int32(7)
                        sz = tc + _hfc_val(hi)
                        z_ok = (hi <= hc) & (sz >= jnp.int32(1)) & (sz <= hr)
                        tb = aim_above & (vi >= (pl_pc - jnp.int32(2))) & (sz > jnp.int32(2)) & (sz < hr)
                        vi_bit = jnp.int32(1) << vi
                        a_k = ok_d & z_ok & (vi < pl_pc) & (~tb) & ((blk_vi & vi_bit) == jnp.int32(0))
                        sx_v = tvx + _sel7(vi, jnp.int32(0), kx2, -kx2, kx3, -kx3, ky3, -ky3)
                        sy_v = tvy + _sel7(vi, jnp.int32(0), ky2, -ky2, ky3, -ky3, -kx3, kx3)
                        hu, ix, iy, iz, _, wb = _calc_line_rf(ox, oy, oz, sx_v, sy_v, sz, False, a_k)
                        box_ok = (ix >= uminx) & (ix <= umaxx) & (iy >= uminy) & (iy <= umaxy) & (iz >= jnp.int32(1)) & (iz <= hr)
                        hit = a_k & hu & box_ok
                        wb_mark = a_k & wb & (jnp.maximum(jnp.abs(sx_v - ox), jnp.abs(sy_v - oy)) >= jnp.int32(22))
                        blk_vi_n = jnp.where(wb_mark, blk_vi | vi_bit, blk_vi)
                        return (k + jnp.int32(1), hit, sx_v, sy_v, sz, blk_vi_n)

                    init_k = jnp.where(ok_d, jnp.int32(0), jnp.int32(91))
                    _, fnd, fx, fy, fz, _ = jax.lax.while_loop(
                        lambda st: (~st[1]) & (st[0] < jnp.int32(91)),
                        _pb,
                        (init_k, jnp.bool_(False), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
                    )
                    return fnd, fx, fy, fz

                def _do_ai(_a):
                    h0 = (hr * jnp.int32(3)) >> jnp.int32(2)
                    h1 = jnp.int32(1) + jnp.ceil(hr.astype(jnp.float32) * jnp.float32(0.25)).astype(jnp.int32)
                    h2 = hr
                    h3 = jnp.int32(1)

                    def _ab(st):
                        k, _, fx, fy, fz, blk_vi = st
                        hi = jnp.where(k < jnp.int32(3), jnp.int32(0), jnp.where(k < jnp.int32(6), jnp.int32(1), jnp.where(k < jnp.int32(11), jnp.int32(2), jnp.int32(3))))
                        vi = jnp.where(k < jnp.int32(3), k, jnp.where(k < jnp.int32(6), k - jnp.int32(3), jnp.where(k < jnp.int32(11), k - jnp.int32(6), k - jnp.int32(11))))
                        sz = _sel4(hi, h0, h1, h2, h3)
                        sx_v = tvx + _sel5(vi, jnp.int32(0), kx3, -kx3, ky3, -ky3)
                        sy_v = tvy + _sel5(vi, jnp.int32(0), ky3, -ky3, -kx3, kx3)
                        vi_bit = jnp.int32(1) << vi
                        a_k = ok_d & ((blk_vi & vi_bit) == jnp.int32(0))
                        hu, ix, iy, iz, _, wb = _calc_line_rf(ox, oy, oz, sx_v, sy_v, sz, False, a_k)
                        box_ok = (ix >= uminx) & (ix <= umaxx) & (iy >= uminy) & (iy <= umaxy) & (iz >= jnp.int32(1)) & (iz <= hr)
                        hit = a_k & hu & box_ok
                        wb_mark = a_k & wb & (jnp.maximum(jnp.abs(sx_v - ox), jnp.abs(sy_v - oy)) >= jnp.int32(22))
                        blk_vi_n = jnp.where(wb_mark, blk_vi | vi_bit, blk_vi)
                        return (k + jnp.int32(1), hit, sx_v, sy_v, sz, blk_vi_n)

                    init_k = jnp.where(ok_d, jnp.int32(0), jnp.int32(16))
                    _, fnd, fx, fy, fz, _ = jax.lax.while_loop(
                        lambda st: (~st[1]) & (st[0] < jnp.int32(16)),
                        _ab,
                        (init_k, jnp.bool_(False), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
                    )
                    return fnd, fx, fy, fz

                return jax.lax.cond(is_player, _do_pl, _do_ai, None)

            sox = bx * jnp.int32(16) + jnp.int32(8)
            soy = by * jnp.int32(16) + jnp.int32(8)
            soz = jnp.where(b_kn, jnp.int32(14), jnp.int32(22)) - jnp.int32(1)
            vis_ok, svx, svy, svz = _can_target_rf(sox, soy, soz, c)
            _, _, _, _, vdist, _ = _calc_line_rf(sox, soy, soz, svx, svy, svz, True, vis_ok)
            vis_fin = vis_ok & ((jnp.int32(324) - vdist) > jnp.int32(0))
            if check_lof:
                d_cpp = _direction_to_cpp_scalar(ay - by, ax - bx)
                lox = bx * jnp.int32(16) + _sel8(d_cpp, jnp.int32(8), jnp.int32(14), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1), jnp.int32(1), jnp.int32(1))
                loy = by * jnp.int32(16) + _sel8(d_cpp, jnp.int32(1), jnp.int32(1), jnp.int32(8), jnp.int32(15), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1))
                loz = jnp.where(b_kn, jnp.int32(14), jnp.int32(22)) - jnp.int32(4)
                lof_ok, _, _, _ = _can_target_rf(lox, loy, loz, vis_fin)
                res_ok = vis_fin & lof_ok
            else:
                res_ok = vis_fin
            out_ref[b, u_slot] = res_ok.astype(jnp.uint8)

    return kernel


def _launch_rf_cpp_batched(
    terrain, ugrid, upos, ualive, ukneel, uteam, uaid, actor_idx, cand,
    *, h: int, w: int, n_u: int, has_aid: bool, check_lof: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(terrain.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_rf_cpp_kernel(h=h, w=w, n_u=n_u, has_aid=has_aid, check_lof=check_lof)
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_u), jnp.uint8),
        grid=(b, n_u),
        in_specs=[any_s] * 9,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_rf_cpp_lof{int(check_lof)}_h{h}_w{w}_nu{n_u}",
    )(
        terrain.astype(jnp.uint8), ugrid.astype(jnp.int8), upos.astype(jnp.int32),
        ualive.astype(jnp.uint8), ukneel.astype(jnp.uint8), uteam.astype(jnp.int32),
        uaid.astype(jnp.int32), actor_idx.astype(jnp.int32), cand.astype(jnp.uint8),
    )
    return out_u8 != jnp.uint8(0)


def _make_custom_vmap_rf_cpp(h: int, w: int, n_u: int, has_aid: bool, check_lof: bool):
    @custom_vmap
    def _op(terrain, ugrid, upos, ualive, ukneel, uteam, uaid, actor_idx, cand):
        res = _launch_rf_cpp_batched(
            terrain[None], ugrid[None], upos[None], ualive[None], ukneel[None],
            uteam[None], uaid[None], actor_idx[None], cand[None],
            h=h, w=w, n_u=n_u, has_aid=has_aid, check_lof=check_lof,
        )
        return res[0]

    @_op.def_vmap
    def _op_vmap(axis_size, in_batched, *args):
        b_args = tuple(
            a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
            for a, is_b in zip(args, in_batched)
        )
        res = _launch_rf_cpp_batched(
            *b_args, h=h, w=w, n_u=n_u, has_aid=has_aid, check_lof=check_lof,
        )
        return res, True

    return _op


def pallas_rf_cpp_check(state, actor_idx: jnp.ndarray, cand: jnp.ndarray, *, check_lof: bool) -> jnp.ndarray:
    """GPU Pallas Triton exact `_cpp_visible_3d` (`check_lof=False`) / `_cpp_can_react_3d` (`check_lof=True`)."""
    h, w, n_u, _, _, _, has_aid, uaid = _prep_common(state)
    u_alive = state.unit_alive
    if state.unit_unconscious is not None:
        u_alive = u_alive & (~state.unit_unconscious)
    key = ("rf_cpp", h, w, n_u, has_aid, check_lof)
    op = _OP_CACHE.get(key)
    if op is None:
        op = _make_custom_vmap_rf_cpp(h, w, n_u, has_aid, check_lof)
        _OP_CACHE[key] = op
    return op(
        state.terrain, state.unit_grid, state.unit_pos, u_alive, state.unit_kneeling,
        state.unit_team, uaid, jnp.asarray(actor_idx, dtype=jnp.int32), jnp.asarray(cand, dtype=jnp.bool_),
    )


# ---------------------------------------------------------------------------
# Edge-door FoW bitset masking (`core_doors.mask_fov_bits_by_doors`)
# ---------------------------------------------------------------------------

def _make_mask_edge_doors_kernel(*, h: int, w: int):
    """Grid `(B, U, nw)` Pallas Triton kernel masking `(B, U, nw)` FoW bitsets by edge-door DDA shadow.

    Skips words where `fov_bits[b, u, w_idx] == 0` (~85% of words) in 1 cycle; for active words,
    all 32 tiles in the word trace the exact 21-step `los22` DDA in 1 warp (zero 576 MB intermediate).
    """
    from jax.experimental import pallas as pl

    n_tiles = h * w

    def kernel(
        fov_ref,      # (B, U, nw) uint32
        code8_ref,    # (B, H*W) uint8
        uflat_ref,    # (B, U) int32
        act_ref,      # (B,) uint8
        los_ys_ref,   # (H*H*22,) int8
        los_yd_ref,   # (H*H*21,) int8
        los_xs_ref,   # (W*W*22,) int8
        los_xd_ref,   # (W*W*21,) int8
        out_ref,      # (B, U, nw) uint32
    ):
        b = pl.program_id(0)
        u = pl.program_id(1)
        w_idx = pl.program_id(2)

        fw = fov_ref[b, u, w_idx]
        out_ref[b, u, w_idx] = fw

        @pl.when((act_ref[b] != jnp.uint8(0)) & (fw != jnp.uint32(0)))
        def _run():
            uf = uflat_ref[b, u]
            uy = uf // jnp.int32(w)
            ux = uf - uy * jnp.int32(w)
            bi = jax.lax.broadcasted_iota(jnp.int32, (32,), 0)
            tile = w_idx * jnp.int32(32) + bi
            inb = tile < jnp.int32(n_tiles)
            t_c = jnp.where(inb, tile, jnp.int32(0))
            ty = t_c // jnp.int32(w)
            tx = t_c - ty * jnp.int32(w)
            bit_mask = jnp.uint32(1) << bi.astype(jnp.uint32)
            bit_on = inb & ((fw & bit_mask) != jnp.uint32(0))

            base_ys = (uy * jnp.int32(h) + ty) * jnp.int32(22)
            base_yd = (uy * jnp.int32(h) + ty) * jnp.int32(21)
            base_xs = (ux * jnp.int32(w) + tx) * jnp.int32(22)
            base_xd = (ux * jnp.int32(w) + tx) * jnp.int32(21)

            y0 = los_ys_ref[base_ys].astype(jnp.int32)
            x0 = los_xs_ref[base_xs].astype(jnp.int32)
            cp0 = code8_ref[b, y0 * jnp.int32(w) + x0]
            blk0 = jnp.zeros((32,), dtype=jnp.bool_)

            def _step(k, carry):
                cp, blk = carry
                y1 = los_ys_ref[base_ys + k + jnp.int32(1)].astype(jnp.int32)
                x1 = los_xs_ref[base_xs + k + jnp.int32(1)].astype(jnp.int32)
                cq = code8_ref[b, y1 * jnp.int32(w) + x1]
                dy = los_yd_ref[base_yd + k].astype(jnp.int32)
                dx = los_xd_ref[base_xd + k].astype(jnp.int32)
                dy_nz = dy != jnp.int32(0)
                dx_nz = dx != jnp.int32(0)
                vd = jnp.where(dy < jnp.int32(0), jnp.uint8(0), jnp.uint8(2))
                hd = jnp.where(dx > jnp.int32(0), jnp.uint8(1), jnp.uint8(3))
                pv = (cp >> vd) & jnp.uint8(1)
                ph = (cp >> hd) & jnp.uint8(1)
                qhb = (cq >> (jnp.uint8(4) - hd)) & jnp.uint8(1)
                qvb = (cq >> (jnp.uint8(2) - vd)) & jnp.uint8(1)
                nv = (cp >> (jnp.uint8(4) + vd)) & jnp.uint8(1)
                nh = (cp >> (jnp.uint8(4) + hd)) & jnp.uint8(1)
                path_v = pv | qhb | nv
                path_h = ph | qvb | nh
                orth_v = (~dx_nz) & dy_nz
                orth_h = (~dy_nz) & dx_nz
                diag = dx_nz & dy_nz
                step_blk = (
                    (orth_v & (pv > jnp.uint8(0)))
                    | (orth_h & (ph > jnp.uint8(0)))
                    | (diag & ((path_v & path_h) > jnp.uint8(0)))
                )
                return cq, blk | step_blk

            _, blk_fin = jax.lax.fori_loop(jnp.int32(0), jnp.int32(21), _step, (cp0, blk0))
            blk_word = jnp.sum(jnp.where(bit_on & blk_fin, bit_mask, jnp.uint32(0)), dtype=jnp.uint32)
            out_ref[b, u, w_idx] = fw & (~blk_word)

    return kernel


def _launch_mask_edge_doors_batched(fov_bits, code8, u_flat, active, *, h: int, w: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt
    from jaxcom.mechanics.ray_tables1d import _los22_np

    b, n_u, nw = int(fov_bits.shape[0]), int(fov_bits.shape[1]), int(fov_bits.shape[2])
    ys_np, yd_np = _los22_np(h)
    xs_np, xd_np = _los22_np(w)
    los_ys = jnp.asarray(ys_np.reshape(-1), dtype=jnp.int8)
    los_yd = jnp.asarray(yd_np.reshape(-1), dtype=jnp.int8)
    los_xs = jnp.asarray(xs_np.reshape(-1), dtype=jnp.int8)
    los_xd = jnp.asarray(xd_np.reshape(-1), dtype=jnp.int8)
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_mask_edge_doors_kernel(h=h, w=w)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_u, nw), jnp.uint32),
        grid=(b, n_u, nw),
        in_specs=[any_s] * 8,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_mask_edge_doors_h{h}_w{w}_u{n_u}",
    )(
        fov_bits.astype(jnp.uint32),
        code8.astype(jnp.uint8),
        u_flat.astype(jnp.int32),
        active.astype(jnp.uint8),
        los_ys, los_yd, los_xs, los_xd,
    )


def _make_custom_vmap_mask_edge_doors(h: int, w: int):
    @custom_vmap
    def _op(fov_bits, code8, u_flat, active):
        res = _launch_mask_edge_doors_batched(fov_bits[None], code8[None], u_flat[None], active[None], h=h, w=w)
        return res[0]

    @_op.def_vmap
    def _op_vmap(axis_size, in_batched, *args):
        b_args = tuple(
            a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
            for a, is_b in zip(args, in_batched)
        )
        res = _launch_mask_edge_doors_batched(*b_args, h=h, w=w)
        return res, True

    return _op


def pallas_mask_fov_bits_by_edge_doors(
    fov_bits: jnp.ndarray,
    code_flat: jnp.ndarray,
    u_flat: jnp.ndarray,
    h: int,
    w: int,
    active: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for `core_doors.mask_fov_bits_by_doors` (scalar or `(U,)` u_flat)."""
    from jaxcom.mechanics.edge_walls import B_LOS, B_NB

    code8 = (((code_flat >> B_LOS) & jnp.int32(0xF)) | (((code_flat >> B_NB) & jnp.int32(0xF)) << 4)).astype(jnp.uint8)
    act = jnp.bool_(True) if active is None else jnp.asarray(active, dtype=jnp.bool_)
    key = ("mask_edge_doors", h, w)
    op = _OP_CACHE.get(key)
    if op is None:
        op = _make_custom_vmap_mask_edge_doors(h, w)
        _OP_CACHE[key] = op
    if u_flat.ndim == 0:
        return op(fov_bits[None, :], code8, u_flat[None], act)[0]
    return op(fov_bits, code8, u_flat, act)


# ---------------------------------------------------------------------------
# 3D C++ HE grenade throw trajectory (`core_he._cpp_throw_3d`)
# ---------------------------------------------------------------------------

def _make_cpp_throw_3d_kernel(*, h: int, w: int, n_u: int):
    """Grid `(B,)` Pallas Triton kernel for exact `_cpp_throw_3d` (range + 9-try curve + 16-try scatter)."""
    import math
    from jax.experimental import pallas as pl

    curv_base = float(max(0.48, 1.73 / math.sqrt(math.sqrt(10.0))))
    half_pi = float(0.5 * math.pi)
    pi_over_14 = float(math.pi / 14.0)

    def kernel(
        terrain_ref,    # (B, H, W) uint8
        ugrid_ref,      # (B, H, W) int8
        ukneel_ref,     # (B, n_u) uint8
        upos_ref,       # (B, n_u, 2) int32
        th_idx_ref,     # (B,) int32
        tpos_ref,       # (B, 2) int32
        nf_ref,         # (B,) int32
        dxyz_ref,       # (B, 16, 3) int32
        act_ref,        # (B,) uint8
        ok_ref,         # (B,) uint8
        land_ref,       # (B, 2) int32
    ):
        b = pl.program_id(0)
        by0 = tpos_ref[b, 0]
        bx0 = tpos_ref[b, 1]
        ok_ref[b] = jnp.uint8(0)
        land_ref[b, 0] = by0
        land_ref[b, 1] = bx0
        act = act_ref[b] != jnp.uint8(0)

        @pl.when(act)
        def _run():
            my_uid = th_idx_ref[b]
            ay = upos_ref[b, my_uid, 0]
            ax = upos_ref[b, my_uid, 1]
            by = by0
            bx = bx0
            kn = ukneel_ref[b, my_uid] != jnp.uint8(0)
            nf = nf_ref[b]

            ox_v = ax * jnp.int32(16) + _sel8(nf, jnp.int32(8), jnp.int32(14), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1), jnp.int32(1), jnp.int32(1))
            oy_v = ay * jnp.int32(16) + _sel8(nf, jnp.int32(1), jnp.int32(1), jnp.int32(8), jnp.int32(15), jnp.int32(15), jnp.int32(15), jnp.int32(8), jnp.int32(1))
            oz_v = jnp.where(kn, jnp.int32(11), jnp.int32(19))
            tx_v = bx * jnp.int32(16) + jnp.int32(8)
            ty_v = by * jnp.int32(16) + jnp.int32(8)
            tz_v = jnp.int32(1)

            # validThrowRange loop
            def _rb(st):
                it, d_v, cz_v, dz_v, _ = st
                nd = d_v + jnp.float32(8.0)
                ncz = cz_v + jnp.where(dz_v < jnp.float32(-1.0), jnp.float32(-8.0), dz_v * jnp.float32(8.0))
                hit_g = (ncz < jnp.float32(0.0)) & (dz_v < jnp.float32(0.0))
                dz_c = jnp.maximum(dz_v, jnp.float32(-1.0))
                nd = jnp.where(hit_g & (jnp.abs(dz_c) > jnp.float32(1e-10)), nd - ncz / dz_c, nd)
                ndz = dz_v - jnp.float32(0.05)
                stop = hit_g | (ndz <= jnp.float32(-2.0)) | (it >= jnp.int32(500))
                return it + jnp.int32(1), nd, ncz, ndz, ~stop

            _, dist_v, _, _, _ = jax.lax.while_loop(
                lambda st: st[4] & (st[1] < jnp.float32(4000.0)),
                _rb,
                (jnp.int32(0), jnp.float32(0.0), (oz_v - jnp.int32(2)).astype(jnp.float32) + jnp.float32(0.5), jnp.float32(1.0), jnp.bool_(True)),
            )
            max_d = (dist_v + jnp.float32(8.0)) / jnp.float32(16.0)
            d2_t = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
            ter_ok = terrain_ref[b, jnp.clip(by, jnp.int32(0), jnp.int32(h - 1)), jnp.clip(bx, jnp.int32(0), jnp.int32(w - 1))] != jnp.uint8(2)
            in_rng = ter_ok & (d2_t <= jnp.int32(400)) & (jnp.sqrt(d2_t.astype(jnp.float32)) <= max_d)

            def _chk(vx, vy, vz):
                oob = (
                    (vz < jnp.int32(0)) | (vz >= jnp.int32(96))
                    | (vx < jnp.int32(0)) | (vx >= jnp.int32(w * 16))
                    | (vy < jnp.int32(0)) | (vy >= jnp.int32(h * 16))
                )
                in_gz = (~oob) & (vz < jnp.int32(24))
                tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                lx = vx & jnp.int32(15)
                ly = vy & jnp.int32(15)
                lz = jnp.clip(vz, jnp.int32(0), jnp.int32(23)) >> jnp.int32(1)
                tv = terrain_ref[b, ty_, tx_]
                is_door = tv == jnp.uint8(3)
                yn = jnp.clip(ty_ - jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                ys = jnp.clip(ty_ + jnp.int32(1), jnp.int32(0), jnp.int32(h - 1))
                tn = terrain_ref[b, yn, tx_]
                ts = terrain_ref[b, ys, tx_]
                wl_n = (ty_ == jnp.int32(0)) | (tn == jnp.uint8(2)) | (tn == jnp.uint8(3))
                wl_s = (ty_ == jnp.int32(h - 1)) | (ts == jnp.uint8(2)) | (ts == jnp.uint8(3))
                is_wd = is_door & wl_n & wl_s
                thit = in_gz & (
                    (lz == jnp.int32(0))
                    | (tv == jnp.uint8(2))
                    | ((tv == jnp.uint8(1)) & (lz < jnp.int32(6)))
                    | (is_door & jnp.where(is_wd, (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2)))
                )
                u_v = ugrid_ref[b, ty_, tx_].astype(jnp.int32)
                u_c = jnp.clip(u_v, jnp.int32(0), jnp.int32(n_u - 1))
                uh = jnp.where(ukneel_ref[b, u_c] != jnp.uint8(0), jnp.int32(14), jnp.int32(22))
                dx_c = jnp.int32(2) * lx - jnp.int32(15)
                dy_c = jnp.int32(2) * ly - jnp.int32(15)
                uhit = (
                    in_gz & (~thit) & (u_v >= jnp.int32(0)) & (u_v != my_uid)
                    & (vz > jnp.int32(0)) & (vz <= uh)
                    & ((dx_c * dx_c + dy_c * dy_c) <= jnp.int32(36))
                )
                return oob | thit | uhit, oob

            ro = jnp.sqrt(((tx_v - ox_v) ** 2 + (ty_v - oy_v) ** 2 + (tz_v - oz_v) ** 2).astype(jnp.float32))
            ro_s = jnp.maximum(ro, jnp.float32(1e-6))
            fi0 = jnp.arccos(jnp.clip((tz_v - oz_v).astype(jnp.float32) / ro_s, jnp.float32(-1.0), jnp.float32(1.0)))
            te0 = jnp.arctan2((ty_v - oy_v).astype(jnp.float32), (tx_v - ox_v).astype(jnp.float32))

            def _trace_parabola(curv, dx_d, dy_d, dz_d):
                te = te0 + (dx_d.astype(jnp.float32) / ro_s) * jnp.float32(half_pi)
                fi = fi0 + ((dz_d + dy_d).astype(jnp.float32) / ro_s) * jnp.float32(pi_over_14) * curv
                cf = jnp.cos(te) * jnp.sin(fi)
                sf = jnp.sin(te) * jnp.sin(fi)
                cfz = jnp.cos(fi)
                zA = jnp.sqrt(ro) * curv
                zK = jnp.float32(4.0) * zA / jnp.maximum(ro * ro, jnp.float32(1e-6))

                def _line_vox(ox0, oy0, oz0, ox1, oy1, oz1, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, cnt):
                    sxy = jnp.abs(oy1 - oy0) > jnp.abs(ox1 - ox0)
                    x0a = jnp.where(sxy, oy0, ox0); y0a = jnp.where(sxy, ox0, oy0)
                    x1a = jnp.where(sxy, oy1, ox1); y1a = jnp.where(sxy, ox1, oy1)
                    sxz = jnp.abs(oz1 - oz0) > jnp.abs(x1a - x0a)
                    x0 = jnp.where(sxz, oz0, x0a); z0 = jnp.where(sxz, x0a, oz0)
                    x1 = jnp.where(sxz, oz1, x1a); z1 = jnp.where(sxz, x1a, oz1)
                    y0, y1 = y0a, y1a
                    adx = jnp.abs(x1 - x0); ady = jnp.abs(y1 - y0); adz = jnp.abs(z1 - z0)
                    sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
                    sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
                    sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

                    def _unsw(xa, ya, za):
                        cx1 = jnp.where(sxz, za, xa); cz1 = jnp.where(sxz, xa, za)
                        cx2 = jnp.where(sxy, ya, cx1); cy2 = jnp.where(sxy, cx1, ya)
                        return cx2, cy2, cz1

                    def _lb(st):
                        x, y, z, dxy, dxz, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, _, c, _, _ = st
                        p0x, p0y, p0z = _unsw(x, y, z)
                        u0x, u0y, u0z = u1x, u1y, u1z
                        u1x, u1y, u1z = u2x, u2y, u2z
                        u2x, u2y, u2z = p0x, p0y, p0z
                        c = c + jnp.int32(1)
                        h0, o0 = _chk(p0x, p0y, p0z)
                        at_end = x == x1
                        cont0 = (~h0) & (~at_end)

                        dxy1 = dxy - ady
                        sy_cond = dxy1 < jnp.int32(0)
                        ny = jnp.where(sy_cond, y + sy, y)
                        ndxy = jnp.where(sy_cond, dxy1 + adx, dxy1)
                        p1x, p1y, p1z = _unsw(x, ny, z)
                        do1 = cont0 & sy_cond
                        u0x = jnp.where(do1, u1x, u0x); u0y = jnp.where(do1, u1y, u0y); u0z = jnp.where(do1, u1z, u0z)
                        u1x = jnp.where(do1, u2x, u1x); u1y = jnp.where(do1, u2y, u1y); u1z = jnp.where(do1, u2z, u1z)
                        u2x = jnp.where(do1, p1x, u2x); u2y = jnp.where(do1, p1y, u2y); u2z = jnp.where(do1, p1z, u2z)
                        c = c + jnp.where(do1, jnp.int32(1), jnp.int32(0))
                        h1r, o1r = _chk(p1x, p1y, p1z)
                        h1 = do1 & h1r
                        o1 = h1 & o1r

                        cont1 = cont0 & (~h1)
                        dxz1 = dxz - adz
                        sz_cond = dxz1 < jnp.int32(0)
                        nz = jnp.where(sz_cond, z + sz, z)
                        ndxz = jnp.where(sz_cond, dxz1 + adx, dxz1)
                        p2x, p2y, p2z = _unsw(x, ny, nz)
                        do2 = cont1 & sz_cond
                        u0x = jnp.where(do2, u1x, u0x); u0y = jnp.where(do2, u1y, u0y); u0z = jnp.where(do2, u1z, u0z)
                        u1x = jnp.where(do2, u2x, u1x); u1y = jnp.where(do2, u2y, u1y); u1z = jnp.where(do2, u2z, u1z)
                        u2x = jnp.where(do2, p2x, u2x); u2y = jnp.where(do2, p2y, u2y); u2z = jnp.where(do2, p2z, u2z)
                        c = c + jnp.where(do2, jnp.int32(1), jnp.int32(0))
                        h2r, o2r = _chk(p2x, p2y, p2z)
                        h2 = do2 & h2r
                        o2 = h2 & o2r

                        hit = h0 | h1 | h2
                        oob = jnp.where(h0, o0, jnp.where(h1, o1, o2))
                        done = hit | at_end
                        return (
                            x + sx, ny, nz, ndxy, ndxz,
                            u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, ~done, c, hit, oob,
                        )

                    init = (
                        x0, y0, z0, adx >> jnp.int32(1), adx >> jnp.int32(1),
                        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
                        jnp.bool_(True), cnt, jnp.bool_(False), jnp.bool_(False),
                    )
                    res = jax.lax.while_loop(lambda st: st[14], _lb, init)
                    return res[5], res[6], res[7], res[8], res[9], res[10], res[11], res[12], res[13], res[15], res[16], res[17]

                def _pb(pst):
                    i_v, lpx, lpy, lpz, _, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, cnt, _, it_i = pst
                    fi_f = i_v.astype(jnp.float32)
                    px_ = (ox_v.astype(jnp.float32) + fi_f * cf).astype(jnp.int32)
                    py_ = (oy_v.astype(jnp.float32) + fi_f * sf).astype(jnp.int32)
                    pz_ = (oz_v.astype(jnp.float32) + fi_f * cfz - zK * (fi_f - ro * jnp.float32(0.5)) ** 2 + zA).astype(jnp.int32)
                    nv0x, nv0y, nv0z, nv1x, nv1y, nv1z, nv2x, nv2y, nv2z, ncnt, hit, _ = _line_vox(
                        lpx, lpy, lpz, px_, py_, pz_, v0x, v0y, v0z, v0x, v0y, v0z, v1x, v1y, v1z, cnt - jnp.int32(1)
                    )
                    return (
                        i_v + jnp.int32(1), px_, py_, pz_, pz_,
                        nv0x, nv0y, nv0z, nv1x, nv1y, nv1z, nv2x, nv2y, nv2z, ncnt, hit, it_i + jnp.int32(1),
                    )

                p_init = (
                    jnp.int32(8), ox_v, oy_v, oz_v, oz_v,
                    ox_v, oy_v, oz_v, ox_v, oy_v, oz_v, ox_v, oy_v, oz_v,
                    jnp.int32(1), jnp.bool_(False), jnp.int32(0),
                )
                p_res = jax.lax.while_loop(
                    lambda pst: (~pst[15]) & (pst[4] > jnp.int32(0)) & (pst[16] < jnp.int32(600)),
                    _pb,
                    p_init,
                )
                v0x, v0y, cnt, hit = p_res[5], p_res[6], p_res[14], p_res[15]
                dvx = jnp.where(cnt >= jnp.int32(3), v0x, ox_v)
                dvy = jnp.where(cnt >= jnp.int32(3), v0y, oy_v)
                _, oob = _chk(p_res[11], p_res[12], p_res[13])
                return hit & (ro > jnp.float32(0.0)), dvy >> jnp.int32(4), dvx >> jnp.int32(4), oob | (~hit) | (ro <= jnp.float32(0.0))

            curv0 = jnp.float32(curv_base) + jnp.where(kn, jnp.float32(0.1), jnp.float32(0.0))

            def _cb(st):
                curv, _, k_it = st
                hit, ly, lx, oob = _trace_parabola(curv, jnp.int32(0), jnp.int32(0), jnp.int32(0))
                ok = hit & (~oob) & (ly == by) & (lx == bx)
                return jnp.where(ok, curv, curv + jnp.float32(0.5)), ok, k_it + jnp.int32(1)

            curv_fin, found_curv, _ = jax.lax.while_loop(
                lambda st: in_rng & (~st[1]) & (st[0] < jnp.float32(5.0)) & (st[2] < jnp.int32(9)),
                _cb,
                (curv0, jnp.bool_(False), jnp.int32(0)),
            )

            def _tb(st):
                i, _, lpy, lpx = st
                dx_i = dxyz_ref[b, i, 0]
                dy_i = dxyz_ref[b, i, 1]
                dz_i = dxyz_ref[b, i, 2]
                hit, ly, lx, oob = _trace_parabola(curv_fin, dx_i, dy_i, dz_i)
                ok = hit & (~oob) & (ly >= jnp.int32(0)) & (ly < jnp.int32(h)) & (lx >= jnp.int32(0)) & (lx < jnp.int32(w))
                cly = jnp.clip(ly, jnp.int32(0), jnp.int32(h - 1))
                clx = jnp.clip(lx, jnp.int32(0), jnp.int32(w - 1))
                return i + jnp.int32(1), ok, jnp.where(ok, cly, lpy), jnp.where(ok, clx, lpx)

            _, land_ok, lpy_f, lpx_f = jax.lax.while_loop(
                lambda st: found_curv & (~st[1]) & (st[0] < jnp.int32(16)),
                _tb,
                (jnp.int32(0), jnp.bool_(False), by, bx),
            )
            fin_ok = found_curv & land_ok
            ok_ref[b] = fin_ok.astype(jnp.uint8)
            land_ref[b, 0] = jnp.where(land_ok, lpy_f, by)
            land_ref[b, 1] = jnp.where(land_ok, lpx_f, bx)

    return kernel


def _launch_cpp_throw_3d_batched(
    terrain, ugrid, ukneel, upos, th_idx, tpos, nf, dxyz, act, *, h: int, w: int, n_u: int,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(terrain.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_cpp_throw_3d_kernel(h=h, w=w, n_u=n_u)
    ok_u8, land = pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct((b,), jnp.uint8), jax.ShapeDtypeStruct((b, 2), jnp.int32)),
        grid=(b,),
        in_specs=[any_s] * 9,
        out_specs=(any_s, any_s),
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_cpp_throw3d_h{h}_w{w}_nu{n_u}",
    )(
        terrain.astype(jnp.uint8), ugrid.astype(jnp.int8), ukneel.astype(jnp.uint8),
        upos.astype(jnp.int32), th_idx.astype(jnp.int32), tpos.astype(jnp.int32),
        nf.astype(jnp.int32), dxyz.astype(jnp.int32), act.astype(jnp.uint8),
    )
    return ok_u8 != jnp.uint8(0), land


def _make_custom_vmap_cpp_throw_3d(h: int, w: int, n_u: int):
    @custom_vmap
    def _op(terrain, ugrid, ukneel, upos, th_idx, tpos, nf, dxyz, act):
        ok, land = _launch_cpp_throw_3d_batched(
            terrain[None], ugrid[None], ukneel[None], upos[None],
            th_idx[None], tpos[None], nf[None], dxyz[None], act[None],
            h=h, w=w, n_u=n_u,
        )
        return ok[0], land[0]

    @_op.def_vmap
    def _op_vmap(axis_size, in_batched, *args):
        b_args = tuple(
            a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
            for a, is_b in zip(args, in_batched)
        )
        ok, land = _launch_cpp_throw_3d_batched(*b_args, h=h, w=w, n_u=n_u)
        return (ok, land), (True, True)

    return _op


def pallas_cpp_throw_3d(state, thrower_idx, target_pos, nf_he, dxyz_16, active):
    """GPU Pallas Triton drop-in for `core_he._cpp_throw_3d` (with precomputed `(16, 3)` scatter offsets)."""
    h, w = state.terrain.shape
    n_u = state.unit_alive.shape[0]
    key = ("cpp_throw_3d", h, w, n_u)
    op = _OP_CACHE.get(key)
    if op is None:
        op = _make_custom_vmap_cpp_throw_3d(h, w, n_u)
        _OP_CACHE[key] = op
    return op(
        state.terrain, state.unit_grid, state.unit_kneeling, state.unit_pos,
        jnp.asarray(thrower_idx, dtype=jnp.int32),
        jnp.asarray(target_pos, dtype=jnp.int32),
        jnp.asarray(nf_he, dtype=jnp.int32),
        jnp.asarray(dxyz_16, dtype=jnp.int32),
        jnp.asarray(active, dtype=jnp.bool_),
    )
