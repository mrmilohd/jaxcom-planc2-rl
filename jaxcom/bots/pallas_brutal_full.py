"""Fused Pallas/Triton GPU kernels for Brutal-OXCE AI (`core_brutal_full.py`).

1. `pallas_cpp_reachable_nodes`:
   Replaces the serial binary-heap Dijkstra + GCC `std::sort` introsort/heapsort/insertion-sort
   nested `jax.lax.while_loop`s in `core_brutal_full._cpp_reachable_nodes` (96.8% of baseline
   GPU Brutal AI time: 571 ms -> ~1 ms, 100% bit-exact on all 5 outputs `tu, pdir, en, cvis, nord`).

Falls back cleanly to pure-JAX on CPU or when `JAXCOM_PALLAS=0` or `JAXCOM_PALLAS_BRUTAL_FULL=0`.
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

_ENV_ENABLED = (
    os.environ.get("JAXCOM_PALLAS", "1") != "0"
    and os.environ.get("JAXCOM_PALLAS_BRUTAL_FULL", "1") != "0"
)


def pallas_brutal_full_enabled() -> bool:
    if not _ENV_ENABLED:
        return False
    try:
        return jax.default_backend() == "gpu"
    except Exception:
        return False


def _make_cpp_reachable_kernel(*, n_tiles: int, cap: int, inf_i16: int = 20000):
    """Grid `(B,)` Pallas Triton kernel for exact `_cpp_reachable_nodes` Dijkstra + GCC introsort."""
    from jax.experimental import pallas as pl

    def kernel(
        nbr_f_ref,    # (B, n_tiles, 8) int32
        nbr_c_ref,    # (B, n_tiles, 8) int32
        rf_ref,       # (B, n_tiles) int16
        start_ref,    # (B,) int32
        act_ref,      # (B,) uint8
        # Outputs (5 returned + 11 per-game scratch):
        tu_ref,       # (B, n_tiles) int32
        pdir_ref,     # (B, n_tiles) int8
        en_ref,       # (B, n_tiles) int32
        cvis_ref,     # (B, n_tiles) int16
        nord_ref,     # (B, n_tiles) int32
        hc_ref,       # (B, cap) int32
        hn_ref,       # (B, cap) int32
        he_ref,       # (B, cap) int32
        oe_ref,       # (B, n_tiles) int32
        chk_ref,      # (B, n_tiles) uint8
        reach_ref,    # (B, n_tiles) int32
        rtu_ref,      # (B, n_tiles) int32
        ren_ref,      # (B, n_tiles) int32
        sf_ref,       # (B, 32) int32
        sl_ref,       # (B, 32) int32
        sd_ref,       # (B, 32) int32
    ):
        b = pl.program_id(0)
        go = act_ref[b] != jnp.uint8(0)

        @pl.when(go)
        def _run_dijk():
            st_node = start_ref[b]

            # Initialize per-tile arrays in place
            def _init_tile(i, _):
                tu_ref[b, i] = jnp.int32(inf_i16)
                en_ref[b, i] = jnp.int32(inf_i16)
                pdir_ref[b, i] = jnp.int8(-1)
                cvis_ref[b, i] = jnp.int16(0)
                nord_ref[b, i] = jnp.int32(999999)
                oe_ref[b, i] = jnp.int32(0)
                chk_ref[b, i] = jnp.uint8(0)
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), _init_tile, None)

            tu_ref[b, st_node] = jnp.int32(0)
            en_ref[b, st_node] = jnp.int32(0)
            oe_ref[b, st_node] = jnp.int32(1)
            hc_ref[b, 0] = jnp.int32(0)
            hn_ref[b, 0] = st_node
            he_ref[b, 0] = jnp.int32(1)

            def _heap_push(hl, c_val, n_val, e_val):
                def _c2(idx):
                    parent = (idx - jnp.int32(1)) >> jnp.int32(1)
                    return (idx > jnp.int32(0)) & (c_val < hc_ref[b, jnp.maximum(parent, jnp.int32(0))])

                def _b2(idx):
                    parent = (idx - jnp.int32(1)) >> jnp.int32(1)
                    hc_ref[b, idx] = hc_ref[b, parent]
                    hn_ref[b, idx] = hn_ref[b, parent]
                    he_ref[b, idx] = he_ref[b, parent]
                    return parent

                idx = jax.lax.while_loop(_c2, _b2, hl)
                hc_ref[b, idx] = c_val
                hn_ref[b, idx] = n_val
                he_ref[b, idx] = e_val
                return hl + jnp.int32(1)

            def _heap_pop(hl):
                hl2 = hl - jnp.int32(1)
                vc = hc_ref[b, hl2]
                vn = hn_ref[b, hl2]
                ve = he_ref[b, hl2]

                @pl.when(hl2 > jnp.int32(0))
                def _do_adj():
                    def _down_b(st):
                        hole, sec = st
                        choose_l = hc_ref[b, sec - jnp.int32(1)] < hc_ref[b, sec]
                        sec2 = jnp.where(choose_l, sec - jnp.int32(1), sec)
                        hc_ref[b, hole] = hc_ref[b, sec2]
                        hn_ref[b, hole] = hn_ref[b, sec2]
                        he_ref[b, hole] = he_ref[b, sec2]
                        return sec2, jnp.int32(2) * (sec2 + jnp.int32(1))

                    hole, sec = jax.lax.while_loop(
                        lambda st: st[1] < hl2, _down_b, (jnp.int32(0), jnp.int32(2))
                    )
                    eq_n = sec == hl2

                    @pl.when(eq_n)
                    def _fix_last():
                        hc_ref[b, hole] = hc_ref[b, hl2 - jnp.int32(1)]
                        hn_ref[b, hole] = hn_ref[b, hl2 - jnp.int32(1)]
                        he_ref[b, hole] = he_ref[b, hl2 - jnp.int32(1)]

                    hole_f = jnp.where(eq_n, hl2 - jnp.int32(1), hole)

                    def _up_c(h_):
                        p = (h_ - jnp.int32(1)) >> jnp.int32(1)
                        return (h_ > jnp.int32(0)) & (vc < hc_ref[b, jnp.maximum(p, jnp.int32(0))])

                    def _up_b(h_):
                        p = (h_ - jnp.int32(1)) >> jnp.int32(1)
                        hc_ref[b, h_] = hc_ref[b, p]
                        hn_ref[b, h_] = hn_ref[b, p]
                        he_ref[b, h_] = he_ref[b, p]
                        return p

                    hole2 = jax.lax.while_loop(_up_c, _up_b, hole_f)
                    hc_ref[b, hole2] = vc
                    hn_ref[b, hole2] = vn
                    he_ref[b, hole2] = ve

                return hl2

            def _dijk_body(st):
                hl, rl = st
                cur = hn_ref[b, 0]
                hl = _heap_pop(hl)
                oe_ref[b, cur] = jnp.int32(0)
                hl = jax.lax.while_loop(
                    lambda hl_: (hl_ > jnp.int32(0)) & (oe_ref[b, hn_ref[b, 0]] != he_ref[b, 0]),
                    _heap_pop,
                    hl,
                )
                tu_c = tu_ref[b, cur]
                en_c = en_ref[b, cur]
                cv_c = cvis_ref[b, cur]
                chk_ref[b, cur] = jnp.uint8(1)
                reach_ref[b, rl] = cur
                rl = rl + jnp.int32(1)

                def _nbr_step(d, hl_):
                    nf = nbr_f_ref[b, cur, d]
                    nf_s = jnp.maximum(nf, jnp.int32(0))
                    nc = nbr_c_ref[b, cur, d]
                    ntu = tu_c + nc
                    nen = en_c + (nc >> jnp.int32(1))
                    old_oe = oe_ref[b, nf_s]
                    is_chk = chk_ref[b, nf_s] != jnp.uint8(0)
                    better = (
                        (nf >= jnp.int32(0))
                        & (~is_chk)
                        & ((old_oe == jnp.int32(0)) | (ntu < tu_ref[b, nf_s]))
                        & (hl_ < jnp.int32(cap - 1))
                    )

                    def _upd(hl_in):
                        tu_ref[b, nf_s] = ntu
                        en_ref[b, nf_s] = nen
                        pdir_ref[b, nf_s] = d.astype(jnp.int8)
                        cvis_ref[b, nf_s] = (cv_c + rf_ref[b, nf_s]).astype(jnp.int16)
                        new_e = old_oe + jnp.int32(1)
                        oe_ref[b, nf_s] = new_e
                        return _heap_push(hl_in, ntu * jnp.int32(4), nf_s, new_e)

                    return jax.lax.cond(better, _upd, lambda x: x, hl_)

                hl = jax.lax.fori_loop(jnp.int32(0), jnp.int32(8), _nbr_step, hl)
                return hl, rl

            _, r_len = jax.lax.while_loop(
                lambda st: st[0] > jnp.int32(0), _dijk_body, (jnp.int32(1), jnp.int32(0))
            )

            # Populate r_tu, r_en for 0..r_len-1
            def _fill_r(i, _):
                nd = reach_ref[b, i]
                rtu_ref[b, i] = tu_ref[b, nd]
                ren_ref[b, i] = en_ref[b, nd]
                return None

            jax.lax.fori_loop(jnp.int32(0), r_len, _fill_r, None)

            # Exact GCC std::sort introsort + heapsort + insertion sort
            def _less_idx(i, j):
                return (rtu_ref[b, i] < rtu_ref[b, j]) & (ren_ref[b, i] < ren_ref[b, j])

            def _swap(i, j):
                vi = reach_ref[b, i]; va = rtu_ref[b, i]; ve = ren_ref[b, i]
                reach_ref[b, i] = reach_ref[b, j]; rtu_ref[b, i] = rtu_ref[b, j]; ren_ref[b, i] = ren_ref[b, j]
                reach_ref[b, j] = vi; rtu_ref[b, j] = va; ren_ref[b, j] = ve

            def _heapsort_sub(f0, l0):
                nn = l0 - f0

                def _sift(start_i, end_i):
                    def _sb(rt):
                        ch = jnp.int32(2) * rt + jnp.int32(1)
                        ch_r = ch + jnp.int32(1)
                        has_r = ch_r < end_i
                        ch2 = jnp.where(has_r & _less_idx(f0 + ch, f0 + jnp.where(has_r, ch_r, ch)), ch_r, ch)
                        sw = _less_idx(f0 + rt, f0 + ch2)

                        @pl.when(sw)
                        def _do_sw():
                            _swap(f0 + rt, f0 + ch2)

                        return jnp.where(sw, ch2, end_i)

                    jax.lax.while_loop(lambda rt: (jnp.int32(2) * rt + jnp.int32(1)) < end_i, _sb, start_i)

                def _build_h(k, _):
                    _sift((nn // jnp.int32(2) - jnp.int32(1)) - k, nn)
                    return None

                jax.lax.fori_loop(jnp.int32(0), nn // jnp.int32(2), _build_h, None)

                def _ext_h(k, _):
                    end_k = nn - jnp.int32(1) - k
                    _swap(f0, f0 + end_k)
                    _sift(jnp.int32(0), end_k)
                    return None

                jax.lax.fori_loop(jnp.int32(0), jnp.maximum(nn - jnp.int32(1), jnp.int32(0)), _ext_h, None)

            # Compute floor(log2(max(r_len, 1))) * 2 without clz
            n_pos = jnp.maximum(r_len, jnp.int32(1))
            lg_fin = jax.lax.while_loop(
                lambda lg: (jnp.int32(1) << (lg + jnp.int32(1))) <= n_pos,
                lambda lg: lg + jnp.int32(1),
                jnp.int32(0),
            )
            dl0 = jnp.int32(2) * lg_fin
            sf_ref[b, 0] = jnp.int32(0)
            sl_ref[b, 0] = r_len
            sd_ref[b, 0] = dl0
            sp0 = jnp.where(r_len > jnp.int32(1), jnp.int32(1), jnp.int32(0))

            def _stack_body(sp_):
                sp_ = sp_ - jnp.int32(1)
                f0 = sf_ref[b, sp_]
                l0 = sl_ref[b, sp_]
                d0 = sd_ref[b, sp_]

                def _in_b(ist):
                    sp_i, li_i, di_i = ist

                    def _do_hs(h_in):
                        sp_h, li_h, di_h = h_in
                        _heapsort_sub(f0, li_h)
                        return sp_h, f0, di_h

                    def _do_part(p_in):
                        sp_p, li_p, di_p = p_in
                        di_p = di_p - jnp.int32(1)
                        mid = f0 + ((li_p - f0) >> jnp.int32(1))
                        ia = f0 + jnp.int32(1)
                        ib = mid
                        ic = li_p - jnp.int32(1)
                        ab = _less_idx(ia, ib)
                        bc = _less_idx(ib, ic)
                        ac = _less_idx(ia, ic)
                        med = jnp.where(ab, jnp.where(bc, ib, jnp.where(ac, ic, ia)), jnp.where(ac, ia, jnp.where(bc, ic, ib)))
                        _swap(f0, med)

                        def _pstep(qst):
                            pf, pl_, _ = qst
                            pf = jax.lax.while_loop(lambda x: _less_idx(x, f0), lambda x: x + jnp.int32(1), pf)
                            pl_ = pl_ - jnp.int32(1)
                            pl_ = jax.lax.while_loop(lambda x: _less_idx(f0, x), lambda x: x - jnp.int32(1), pl_)
                            do_sw = pf < pl_

                            @pl.when(do_sw)
                            def _do_psw():
                                _swap(pf, pl_)

                            return jnp.where(do_sw, pf + jnp.int32(1), pf), pl_, do_sw

                        cut, _, _ = jax.lax.while_loop(
                            lambda qst: qst[2], _pstep, (f0 + jnp.int32(1), li_p, jnp.bool_(True))
                        )
                        sf_ref[b, sp_p] = cut
                        sl_ref[b, sp_p] = li_p
                        sd_ref[b, sp_p] = di_p
                        return sp_p + jnp.int32(1), cut, di_p

                    return jax.lax.cond(di_i == jnp.int32(0), _do_hs, _do_part, (sp_i, li_i, di_i))

                sp_out, _, _ = jax.lax.while_loop(
                    lambda ist: (ist[1] - f0) > jnp.int32(16), _in_b, (sp_, l0, d0)
                )
                return sp_out

            jax.lax.while_loop(lambda sp_: sp_ > jnp.int32(0), _stack_body, sp0)

            thresh = jnp.minimum(jnp.int32(16), r_len)

            def _ins_step(i, _):
                vi = reach_ref[b, i]; va = rtu_ref[b, i]; ve = ren_ref[b, i]
                go_front = (va < rtu_ref[b, 0]) & (ve < ren_ref[b, 0])

                @pl.when(go_front)
                def _do_front():
                    def _sh_f(j, _u):
                        idx = i - j
                        reach_ref[b, idx] = reach_ref[b, idx - jnp.int32(1)]
                        rtu_ref[b, idx] = rtu_ref[b, idx - jnp.int32(1)]
                        ren_ref[b, idx] = ren_ref[b, idx - jnp.int32(1)]
                        return None

                    jax.lax.fori_loop(jnp.int32(0), i, _sh_f, None)
                    reach_ref[b, 0] = vi
                    rtu_ref[b, 0] = va
                    ren_ref[b, 0] = ve

                @pl.when(~go_front)
                def _do_ul():
                    def _uc(u):
                        um1 = jnp.maximum(u - jnp.int32(1), jnp.int32(0))
                        return (u > jnp.int32(0)) & (va < rtu_ref[b, um1]) & (ve < ren_ref[b, um1])

                    def _ub(u):
                        reach_ref[b, u] = reach_ref[b, u - jnp.int32(1)]
                        rtu_ref[b, u] = rtu_ref[b, u - jnp.int32(1)]
                        ren_ref[b, u] = ren_ref[b, u - jnp.int32(1)]
                        return u - jnp.int32(1)

                    nxt = jax.lax.while_loop(_uc, _ub, i)
                    reach_ref[b, nxt] = vi
                    rtu_ref[b, nxt] = va
                    ren_ref[b, nxt] = ve

                return None

            jax.lax.fori_loop(jnp.int32(1), thresh, _ins_step, None)

            def _uins_step(i, _):
                vi = reach_ref[b, i]; va = rtu_ref[b, i]; ve = ren_ref[b, i]

                def _uc(u):
                    um1 = jnp.maximum(u - jnp.int32(1), jnp.int32(0))
                    return (u > jnp.int32(0)) & (va < rtu_ref[b, um1]) & (ve < ren_ref[b, um1])

                def _ub(u):
                    reach_ref[b, u] = reach_ref[b, u - jnp.int32(1)]
                    rtu_ref[b, u] = rtu_ref[b, u - jnp.int32(1)]
                    ren_ref[b, u] = ren_ref[b, u - jnp.int32(1)]
                    return u - jnp.int32(1)

                nxt = jax.lax.while_loop(_uc, _ub, i)
                reach_ref[b, nxt] = vi
                rtu_ref[b, nxt] = va
                ren_ref[b, nxt] = ve
                return None

            jax.lax.fori_loop(thresh, r_len, _uins_step, None)

            def _write_ord(i, _):
                nord_ref[b, reach_ref[b, i]] = i
                return None

            jax.lax.fori_loop(jnp.int32(0), r_len, _write_ord, None)

    return kernel


def _launch_cpp_reachable_batched(nbr_f, nbr_c, rf_flat, start, active, *, n_tiles: int, cap: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(nbr_f.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_cpp_reachable_kernel(n_tiles=n_tiles, cap=cap)
    outs = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),  # tu
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int8),   # pdir
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),  # en
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int16),  # cvis
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),  # nord
            jax.ShapeDtypeStruct((b, cap), jnp.int32),      # hc
            jax.ShapeDtypeStruct((b, cap), jnp.int32),      # hn
            jax.ShapeDtypeStruct((b, cap), jnp.int32),      # he
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),  # oe
            jax.ShapeDtypeStruct((b, n_tiles), jnp.uint8),  # chk
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),  # reach
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),  # rtu
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),  # ren
            jax.ShapeDtypeStruct((b, 32), jnp.int32),       # sf
            jax.ShapeDtypeStruct((b, 32), jnp.int32),       # sl
            jax.ShapeDtypeStruct((b, 32), jnp.int32),       # sd
        ),
        grid=(b,),
        in_specs=[any_s] * 5,
        out_specs=[any_s] * 16,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_cpp_reachable_n{n_tiles}_c{cap}",
    )(
        nbr_f.astype(jnp.int32),
        nbr_c.astype(jnp.int32),
        rf_flat.astype(jnp.int16),
        start.astype(jnp.int32),
        active.astype(jnp.uint8),
    )
    tu_arr, pdir, en_arr, cvis, nord = outs[0], outs[1], outs[2], outs[3], outs[4]
    return tu_arr.astype(jnp.int16), pdir, en_arr.astype(jnp.int16), cvis, nord


_CACHE: dict[tuple, object] = {}


def _get_reachable_op(n_tiles: int, cap: int):
    key = ("cpp_reachable", n_tiles, cap)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(nbr_f, nbr_c, rf_flat, start, active):
            res = _launch_cpp_reachable_batched(
                nbr_f[None], nbr_c[None], rf_flat[None], start[None], active[None], n_tiles=n_tiles, cap=cap
            )
            return tuple(x[0] for x in res)

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            res = _launch_cpp_reachable_batched(*b_args, n_tiles=n_tiles, cap=cap)
            return res, (True, True, True, True, True)

        _CACHE[key] = _op
        op = _op
    return op


def pallas_cpp_reachable_nodes(
    nbr_f: jnp.ndarray,
    nbr_c: jnp.ndarray,
    rf_flat: jnp.ndarray,
    start: jnp.ndarray,
    h: int,
    w: int,
    active: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """GPU Pallas Triton drop-in for the Dijkstra + GCC introsort core of `_cpp_reachable_nodes`."""
    n_tiles = h * w
    cap = max(4096, 4 * n_tiles)
    op = _get_reachable_op(n_tiles, cap)
    act = jnp.bool_(True) if active is None else jnp.asarray(active, dtype=jnp.bool_)
    tu_m, pdir, en_m, cvis, nord = op(nbr_f, nbr_c, rf_flat, start, act)
    return tu_m.reshape(h, w), pdir.reshape(h, w), en_m.reshape(h, w), cvis.reshape(h, w), nord


# ---------------------------------------------------------------------------
# Fused 2D Tile-Sight + Direct Threat + Visibility Cache kernels
# (`core_brutal_cpp_info.find_first_safe_tile`, `exact_good_okay_cover`)
# ---------------------------------------------------------------------------

def _make_has_tile_sight_helper(ter_ref, is_wd_ref, b, h: int, w: int):
    """Return an inline scalar `_has_tile_sight(ax, ay, bx, by)` matching `has_tile_sight_batch` bit-for-bit."""

    def _edge_w(x_, y_):
        ib = (x_ >= jnp.int32(0)) & (x_ < jnp.int32(w)) & (y_ >= jnp.int32(0)) & (y_ < jnp.int32(h))
        yc = jnp.clip(y_, jnp.int32(0), jnp.int32(h - 1))
        xc = jnp.clip(x_, jnp.int32(0), jnp.int32(w - 1))
        return jnp.where(ib, is_wd_ref[b, yc, xc] != jnp.uint8(0), jnp.bool_(True))

    def _edge_n(x_, y_):
        ib = (x_ >= jnp.int32(0)) & (x_ < jnp.int32(w)) & (y_ >= jnp.int32(0)) & (y_ < jnp.int32(h))
        yc = jnp.clip(y_, jnp.int32(0), jnp.int32(h - 1))
        xc = jnp.clip(x_, jnp.int32(0), jnp.int32(w - 1))
        return jnp.where(ib, (ter_ref[b, yc, xc] == jnp.uint8(3)) & (is_wd_ref[b, yc, xc] == jnp.uint8(0)), jnp.bool_(True))

    def _obj(x_, y_):
        ib = (x_ >= jnp.int32(0)) & (x_ < jnp.int32(w)) & (y_ >= jnp.int32(0)) & (y_ < jnp.int32(h))
        yc = jnp.clip(y_, jnp.int32(0), jnp.int32(h - 1))
        xc = jnp.clip(x_, jnp.int32(0), jnp.int32(w - 1))
        return jnp.where(ib, ter_ref[b, yc, xc] == jnp.uint8(2), jnp.bool_(True))

    def _has_tile_sight(ax, ay, bx, by):
        swap_xy = jnp.abs(by - ay) > jnp.abs(bx - ax)
        x0 = jnp.where(swap_xy, ay, ax)
        y0 = jnp.where(swap_xy, ax, ay)
        x1 = jnp.where(swap_xy, by, bx)
        y1 = jnp.where(swap_xy, bx, by)
        dx = jnp.abs(x1 - x0)
        dy = jnp.abs(y1 - y0)
        sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
        sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))

        def _step_blk(lx, ly, px, py):
            ddx = px - lx
            ddy = py - ly
            b_n = _edge_n(lx, ly)
            b_e = _edge_w(px, py)
            b_s = _edge_n(px, py)
            b_w = _edge_w(lx, ly)
            b_ne = (_edge_n(lx, ly) | _edge_w(px, py) | _obj(lx, ly - jnp.int32(1))) & (_edge_n(lx + jnp.int32(1), ly) | _edge_w(lx + jnp.int32(1), ly) | _obj(lx + jnp.int32(1), ly))
            b_se = (_edge_n(lx, ly + jnp.int32(1)) | _edge_w(px, py) | _obj(lx, ly + jnp.int32(1))) & (_edge_w(lx + jnp.int32(1), ly) | _edge_n(px, py) | _obj(lx + jnp.int32(1), ly))
            b_sw = (_edge_n(lx, ly + jnp.int32(1)) | _edge_w(lx, ly + jnp.int32(1)) | _obj(lx, ly + jnp.int32(1))) & (_edge_w(lx, ly) | _edge_n(px, py) | _obj(lx - jnp.int32(1), ly))
            b_nw = (_edge_n(lx, ly) | _edge_w(lx, ly - jnp.int32(1)) | _obj(lx, ly - jnp.int32(1))) & (_edge_w(lx, ly) | _edge_n(lx - jnp.int32(1), ly) | _obj(lx - jnp.int32(1), ly))
            blk = jnp.where(
                ddx == jnp.int32(0),
                jnp.where(ddy < jnp.int32(0), b_n, b_s),
                jnp.where(
                    ddy == jnp.int32(0),
                    jnp.where(ddx > jnp.int32(0), b_e, b_w),
                    jnp.where(ddx > jnp.int32(0), jnp.where(ddy < jnp.int32(0), b_ne, b_se), jnp.where(ddy > jnp.int32(0), b_sw, b_nw)),
                ),
            )
            is_tgt = (px == bx) & (py == by)
            blk = blk | _obj(lx, ly) | (_obj(px, py) & (~is_tgt))
            lyc = jnp.clip(ly, jnp.int32(0), jnp.int32(h - 1))
            lxc = jnp.clip(lx, jnp.int32(0), jnp.int32(w - 1))
            pyc = jnp.clip(py, jnp.int32(0), jnp.int32(h - 1))
            pxc = jnp.clip(px, jnp.int32(0), jnp.int32(w - 1))
            half_lp = (ter_ref[b, lyc, lxc] == jnp.uint8(1)) | (ter_ref[b, pyc, pxc] == jnp.uint8(1))
            return blk & (~half_lp)

        def _body(st):
            x, y, dxy, lx, ly, _, ok = st
            dxy1 = dxy - dy
            do_y = dxy1 < jnp.int32(0)
            y1_n = jnp.where(do_y, y + sy, y)
            dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
            x1_n = x + sx
            px = jnp.where(swap_xy, y1_n, x1_n)
            py = jnp.where(swap_xy, x1_n, y1_n)
            hit = _step_blk(lx, ly, px, py)
            ok2 = jnp.where(hit, jnp.bool_(False), ok)
            cont = (~hit) & (x1_n != x1)
            return x1_n, y1_n, dxy2, px, py, cont, ok2

        not_same = (ax != bx) | (ay != by)
        init = (x0, y0, dx >> jnp.int32(1), ax, ay, not_same, jnp.bool_(True))
        _, _, _, _, _, _, ok = jax.lax.while_loop(lambda st: st[5], _body, init)
        return ok

    return _has_tile_sight


def _on_bresenham(ax, ay, bx, by, px, py):
    """Exact collinearity test: does tile `(px, py)` lie strictly after `(ax, ay)` on Bresenham segment `(ax, ay) -> (bx, by)`?"""
    vpx = px - ax
    vpy = py - ay
    vrx = bx - ax
    vry = by - ay
    # Exact necessary 3-int prefilter (rejects ~99.5% of pairs before integer division):
    # On any Bresenham segment from a->b passing through p: dot > 0, |vr|^2 >= |vp|^2, |vr x vp| <= max(|vrx|, |vry|).
    dot_ok = (vpx * vrx + vpy * vry) > jnp.int32(0)
    len_ok = (vrx * vrx + vry * vry) >= (vpx * vpx + vpy * vpy)
    cross_ok = jnp.abs(vrx * vpy - vry * vpx) <= jnp.maximum(jnp.abs(vrx), jnp.abs(vry))
    fast_ok = dot_ok & len_ok & cross_ok

    def _exact(_):
        swap = jnp.abs(vry) > jnp.abs(vrx)
        x0 = jnp.where(swap, ay, ax)
        y0 = jnp.where(swap, ax, ay)
        x1 = jnp.where(swap, by, bx)
        y1 = jnp.where(swap, bx, by)
        apx = jnp.where(swap, py, px)
        apy = jnp.where(swap, px, py)
        dx = jnp.abs(x1 - x0)
        dy = jnp.abs(y1 - y0)
        sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
        sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))
        k = (apx - x0) * sx
        dx_s = jnp.maximum(dx, jnp.int32(1))
        m = (k * dy + ((dx_s - jnp.int32(1)) >> jnp.int32(1))) // dx_s
        return (k > jnp.int32(0)) & (k <= dx) & (apy == (y0 + sy * m))

    return jax.lax.cond(fast_ok, _exact, lambda _: fast_ok, None)


def _make_direct_threat_kernel(*, h: int, w: int, m_er: int):
    """Grid `(B, n_tiles)` Pallas Triton kernel computing exact direct threat for all `rem_all` tiles."""
    from jax.experimental import pallas as pl

    def kernel(
        rem_ref,      # (B, n_tiles) uint8
        t0_ref,       # (B, n_tiles) float32
        er_v_ref,     # (B, m_er) float32
        er_qy_ref,    # (B, m_er) int32
        er_qx_ref,    # (B, m_er) int32
        er_m_ref,     # (B, m_er) uint8
        ter_ref,      # (B, H, W) uint8
        is_wd_ref,    # (B, H, W) uint8
        pwl_ref,      # (B,) uint8
        out_ref,      # (B, n_tiles) float32
    ):
        b = pl.program_id(0)
        p = pl.program_id(1)
        t_cur = t0_ref[b, p]
        out_ref[b, p] = t_cur
        active = rem_ref[b, p] != jnp.uint8(0)

        @pl.when(active)
        def _run():
            _hts = _make_has_tile_sight_helper(ter_ref, is_wd_ref, b, h, w)
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            pwl = pwl_ref[b] != jnp.uint8(0)

            def _er_body(j, best_t):
                em = er_m_ref[b, j] != jnp.uint8(0)
                qy = er_qy_ref[b, j]
                qx = er_qx_ref[b, j]
                d2 = (qy - py) * (qy - py) + (qx - px) * (qx - px)
                valid = em & (~(pwl & (d2 <= jnp.int32(400))))
                ct = er_v_ref[b, j] / (jnp.sqrt(d2.astype(jnp.float32)) + jnp.float32(1.0))
                need_ray = valid & (ct > best_t)

                def _do_ray(bt):
                    ok = _hts(px, py, qx, qy)
                    return jnp.where(ok, ct, bt)

                return jax.lax.cond(need_ray, _do_ray, lambda bt: bt, best_t)

            # Note: er_vals is sorted descending by top_k; once er_vals[j] <= best_t, no later j can beat best_t!
            def _er_cond(st):
                j, bt = st
                jc = jnp.minimum(j, jnp.int32(m_er - 1))
                return (j < jnp.int32(m_er)) & (er_m_ref[b, jc] != jnp.uint8(0)) & (er_v_ref[b, jc] > bt)

            def _er_step(st):
                j, bt = st
                return j + jnp.int32(1), _er_body(j, bt)

            _, bt_fin = jax.lax.while_loop(_er_cond, _er_step, (jnp.int32(0), t_cur))
            out_ref[b, p] = bt_fin

    return kernel


def _launch_direct_threat_batched(rem_all, t0, er_vals, er_qy, er_qx, er_mask, ter, is_wd, pwl, *, h: int, w: int, m_er: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(rem_all.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_direct_threat_kernel(h=h, w=w, m_er=m_er)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.float32),
        grid=(b, n_tiles),
        in_specs=[any_s] * 9,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_brutal_direct_threat_h{h}_w{w}_m{m_er}",
    )(
        rem_all.astype(jnp.uint8), t0.astype(jnp.float32), er_vals.astype(jnp.float32),
        er_qy.astype(jnp.int32), er_qx.astype(jnp.int32), er_mask.astype(jnp.uint8),
        ter.astype(jnp.uint8), is_wd.astype(jnp.uint8), pwl.astype(jnp.uint8),
    )


def pallas_eval_direct_threat_all(rem_all: jnp.ndarray, ctx, h: int, w: int) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for the `_tb` direct-threat loop over all `rem_all` tiles."""
    er_vals, er_qy, er_qx, er_mask, ter, is_w_door, _, _, t0, pure_wall_los = ctx
    m_er = int(er_vals.shape[0])
    key = ("direct_threat", h, w, m_er)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(rem, t0_, ev, eqy, eqx, em, tr, wd, pwl_):
            return _launch_direct_threat_batched(
                rem[None], t0_[None], ev[None], eqy[None], eqx[None], em[None], tr[None], wd[None], pwl_[None],
                h=h, w=w, m_er=m_er,
            )[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_direct_threat_batched(*b_args, h=h, w=w, m_er=m_er), True

        _CACHE[key] = _op
        op = _op
    return op(rem_all, t0, er_vals, er_qy, er_qx, er_mask, ter, is_w_door, pure_wall_los)


def _make_vis_cache_kernel(
    *,
    h: int,
    w: int,
    m_er: int,
    stop_on_any: bool,
    has_node_ord: bool,
    has_node_elig: bool,
    has_on_path: bool,
    has_closer_path: bool,
):
    """Grid `(B, K)` Pallas Triton kernel executing exact `_vis_cache_eval` in registers (zero `(626, 800)` allocation)."""
    from jax.experimental import pallas as pl

    def kernel(
        p_ids_ref,      # (B, K) int32
        cand_ref,       # (B, K) uint8
        tinit_ref,      # (B, K) float32
        er_v_ref,       # (B, m_er) float32
        er_qy_ref,      # (B, m_er) int32
        er_qx_ref,      # (B, m_er) int32
        er_m_ref,       # (B, m_er) uint8
        ter_ref,        # (B, H, W) uint8
        is_wd_ref,      # (B, H, W) uint8
        cost_ref,       # (B, n_tiles) int32
        myf_ref,        # (B,) int32
        nord_ref,       # (B, n_tiles) int32
        nelig_ref,      # (B, n_tiles) uint8
        onp_ref,        # (B, n_tiles) uint8
        clsp_ref,       # (B, n_tiles) uint8
        hit_out_ref,    # (B, K) uint8
        dt_out_ref,     # (B, K) float32
    ):
        b = pl.program_id(0)
        ki = pl.program_id(1)
        t_init = tinit_ref[b, ki]
        hit_out_ref[b, ki] = jnp.uint8(0)
        dt_out_ref[b, ki] = t_init
        go = cand_ref[b, ki] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            _hts = _make_has_tile_sight_helper(ter_ref, is_wd_ref, b, h, w)
            p = p_ids_ref[b, ki]
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            c_p = cost_ref[b, p]
            nord_p = nord_ref[b, p] if has_node_ord else jnp.int32(0)
            my_flat = myf_ref[b]
            m_y = my_flat // jnp.int32(w)
            m_x = my_flat - m_y * jnp.int32(w)
            my_far = jnp.maximum(jnp.abs(m_y - py), jnp.abs(m_x - px)) > jnp.int32(12)

            def _dir_shadowed(qx0, qy0, rkx, rky, ct_r):
                rk_hit = rkx * jnp.int32(h) + rky

                def _dc(st):
                    j, sh = st
                    jc = jnp.minimum(j, jnp.int32(m_er - 1))
                    return (sh == jnp.int32(0)) & (j < jnp.int32(m_er)) & (er_m_ref[b, jc] != jnp.uint8(0)) & (er_v_ref[b, jc] >= ct_r)

                def _db(st):
                    j, sh = st
                    qy = er_qy_ref[b, j]
                    qx = er_qx_ref[b, j]
                    pk = qx * jnp.int32(h) + qy
                    d2 = (qy - qy0) * (qy - qy0) + (qx - qx0) * (qx - qx0)
                    ct_j = er_v_ref[b, j] / (jnp.sqrt(d2.astype(jnp.float32)) + jnp.float32(1.0))
                    cand_j = (pk < rk_hit) & (ct_j >= ct_r)

                    def _chk(s_in):
                        return jnp.where(_hts(qx0, qy0, qx, qy), jnp.int32(1), s_in)

                    sh2 = jax.lax.cond(cand_j, _chk, lambda s_in: s_in, sh)
                    return j + jnp.int32(1), sh2

                _, shad = jax.lax.while_loop(_dc, _db, (jnp.int32(0), jnp.int32(0)))
                return shad != jnp.int32(0)

            def _any_p00_cached_one(px0, py0, rkx, rky, er_rk, excl_p: bool):
                pf0 = py0 * jnp.int32(w) + px0
                nord_pf0 = nord_ref[b, pf0] if has_node_ord else jnp.int32(0)
                c_pf0 = cost_ref[b, pf0]
                my_far00 = jnp.maximum(jnp.abs(m_y - py0), jnp.abs(m_x - px0)) > jnp.int32(8)

                def _pc(st):
                    idx, fnd = st
                    return (fnd == jnp.int32(0)) & (idx < jnp.int32(290))

                def _pb(st):
                    idx, fnd = st
                    is_my = idx == jnp.int32(289)
                    dy0 = (idx // jnp.int32(17)) - jnp.int32(8)
                    dx0 = (idx - (idx // jnp.int32(17)) * jnp.int32(17)) - jnp.int32(8)
                    p00y = jnp.where(is_my, m_y, py0 + dy0)
                    p00x = jnp.where(is_my, m_x, px0 + dx0)
                    inb = (p00y >= jnp.int32(0)) & (p00y < jnp.int32(h)) & (p00x >= jnp.int32(0)) & (p00x < jnp.int32(w))
                    p00y_c = jnp.clip(p00y, jnp.int32(0), jnp.int32(h - 1))
                    p00x_c = jnp.clip(p00x, jnp.int32(0), jnp.int32(w - 1))
                    p00_f = p00y_c * jnp.int32(w) + p00x_c
                    if has_node_ord:
                        ord_ok = nord_ref[b, p00_f] < nord_pf0
                    else:
                        ord_ok = cost_ref[b, p00_f] <= c_pf0
                    elig_ok = (nelig_ref[b, p00_f] != jnp.uint8(0)) if has_node_elig else jnp.bool_(True)
                    v00 = jnp.where(
                        is_my,
                        (my_flat != pf0) & my_far00 & ((nelig_ref[b, my_flat] != jnp.uint8(0)) if has_node_elig else jnp.bool_(True)),
                        inb & (p00_f != pf0) & ord_ok & elig_ok,
                    )
                    on_b2 = v00 & _on_bresenham(p00x_c, p00y_c, rkx, rky, px0, py0)
                    if excl_p:
                        on_b2 = on_b2 & (~_on_bresenham(p00x_c, p00y_c, rkx, rky, px, py))

                    def _do_chk(f_in):
                        ok0 = _hts(p00x_c, p00y_c, rkx, rky)

                        def _do_sh(f2):
                            d2_i = (rky - p00y_c) * (rky - p00y_c) + (rkx - p00x_c) * (rkx - p00x_c)
                            ct_i = er_rk / (jnp.sqrt(d2_i.astype(jnp.float32)) + jnp.float32(1.0))
                            return jnp.where(~_dir_shadowed(p00x_c, p00y_c, rkx, rky, ct_i), jnp.int32(1), f2)

                        return jax.lax.cond(ok0, _do_sh, lambda f2: f2, f_in)

                    fnd2 = jax.lax.cond(on_b2, _do_chk, lambda f_in: f_in, fnd)
                    return idx + jnp.int32(1), fnd2

                _, hit_any = jax.lax.while_loop(_pc, _pb, (jnp.int32(0), jnp.int32(0)))
                return hit_any != jnp.int32(0)

            def _not_shadowed(px0, py0, rkx, rky, er_rk, ct_h):
                already = _any_p00_cached_one(px0, py0, rkx, rky, er_rk, True)

                def _chk_sh(res_in):
                    rk_hit = rkx * jnp.int32(h) + rky

                    def _ec(st):
                        j, sh = st
                        jc = jnp.minimum(j, jnp.int32(m_er - 1))
                        return (sh == jnp.int32(0)) & (j < jnp.int32(m_er)) & (er_m_ref[b, jc] != jnp.uint8(0)) & (er_v_ref[b, jc] >= ct_h)

                    def _eb(st):
                        j, sh = st
                        qy = er_qy_ref[b, j]
                        qx = er_qx_ref[b, j]
                        pk = qx * jnp.int32(h) + qy
                        d2 = (qy - py0) * (qy - py0) + (qx - px0) * (qx - px0)
                        ev_j = er_v_ref[b, j]
                        ct_j = ev_j / (jnp.sqrt(d2.astype(jnp.float32)) + jnp.float32(1.0))
                        cand_j = (pk < rk_hit) & (ct_j >= ct_h)

                        def _do_e(s_in):
                            dir_s = _hts(px0, py0, qx, qy)

                            def _do_c(s2):
                                return jnp.where(_any_p00_cached_one(px0, py0, qx, qy, ev_j, False), jnp.int32(1), s2)

                            return jax.lax.cond(dir_s, lambda s2: s2 | jnp.int32(1), _do_c, s_in)

                        sh2 = jax.lax.cond(cand_j, _do_e, lambda s_in: s_in, sh)
                        return j + jnp.int32(1), sh2

                    _, shad = jax.lax.while_loop(_ec, _eb, (jnp.int32(0), jnp.int32(0)))
                    return (shad == jnp.int32(0)) | res_in

                return jax.lax.cond(~already, _chk_sh, lambda r_in: r_in, already & jnp.bool_(False))

            # Outer loop over 626 earlier nodes p0 ([-12..12]^2 + my_flat)
            def _p0_cond(st):
                idx, hit, _ = st
                if stop_on_any:
                    return (hit == jnp.int32(0)) & (idx < jnp.int32(626))
                return idx < jnp.int32(626)

            def _p0_body(st):
                idx, hit, cur_t = st
                is_my = idx == jnp.int32(625)
                dy0 = (idx // jnp.int32(25)) - jnp.int32(12)
                dx0 = (idx - (idx // jnp.int32(25)) * jnp.int32(25)) - jnp.int32(12)
                p0y = jnp.where(is_my, m_y, py + dy0)
                p0x = jnp.where(is_my, m_x, px + dx0)
                inb = (p0y >= jnp.int32(0)) & (p0y < jnp.int32(h)) & (p0x >= jnp.int32(0)) & (p0x < jnp.int32(w))
                p0y_c = jnp.clip(p0y, jnp.int32(0), jnp.int32(h - 1))
                p0x_c = jnp.clip(p0x, jnp.int32(0), jnp.int32(w - 1))
                p0_f = p0y_c * jnp.int32(w) + p0x_c
                if has_node_ord:
                    ord_ok = nord_ref[b, p0_f] < nord_p
                else:
                    ord_ok = cost_ref[b, p0_f] <= c_p
                elig_ok = (nelig_ref[b, p0_f] != jnp.uint8(0)) if has_node_elig else jnp.bool_(True)
                vp0 = jnp.where(
                    is_my,
                    (my_flat != p) & my_far & ((nelig_ref[b, my_flat] != jnp.uint8(0)) if has_node_elig else jnp.bool_(True)),
                    inb & (p0_f != p) & ord_ok & elig_ok,
                )

                def _scan_r_for_p0(ht_in):
                    h_in, t_in = ht_in
                    sees_p = _hts(p0x_c, p0y_c, px, py)

                    def _do_r(ht2):
                        p0_path_ok = (p0_f == my_flat) | ((clsp_ref[b, p0_f] != jnp.uint8(0)) if has_closer_path else jnp.bool_(False))

                        def _rc(rst):
                            j, hr, tr = rst
                            jc = jnp.minimum(j, jnp.int32(m_er - 1))
                            if stop_on_any:
                                return (hr == jnp.int32(0)) & (j < jnp.int32(m_er)) & (er_m_ref[b, jc] != jnp.uint8(0))
                            return (j < jnp.int32(m_er)) & (er_m_ref[b, jc] != jnp.uint8(0)) & (er_v_ref[b, jc] > tr)

                        def _rb(rst):
                            j, hr, tr = rst
                            ry = er_qy_ref[b, j]
                            rx = er_qx_ref[b, j]
                            on_b = _on_bresenham(p0x_c, p0y_c, rx, ry, px, py)

                            def _chk_hit(ht3):
                                h3, t3 = ht3
                                ev_j = er_v_ref[b, j]
                                d2_p = (ry - py) * (ry - py) + (rx - px) * (rx - px)
                                ct_p = ev_j / (jnp.sqrt(d2_p.astype(jnp.float32)) + jnp.float32(1.0))
                                val_ok = (h3 == jnp.int32(0)) if stop_on_any else (ct_p > t3)

                                def _do_ray_r(ht35):
                                    h35, t35 = ht35
                                    ok_r = _hts(p0x_c, p0y_c, rx, ry)

                                    def _chk_unsh(ht4):
                                        h4, t4 = ht4
                                        d2_r = (ry - p0y_c) * (ry - p0y_c) + (rx - p0x_c) * (rx - p0x_c)
                                        ct_r = ev_j / (jnp.sqrt(d2_r.astype(jnp.float32)) + jnp.float32(1.0))
                                        if has_on_path:
                                            rfl = ry * jnp.int32(w) + rx
                                            on_p_ok = (onp_ref[b, rfl] != jnp.uint8(0)) & p0_path_ok
                                            rh = jax.lax.cond(
                                                on_p_ok,
                                                lambda _: (h4 != jnp.int32(0)) | jnp.bool_(True),
                                                lambda _: _not_shadowed(p0x_c, p0y_c, rx, ry, ev_j, ct_r),
                                                None,
                                            )
                                        else:
                                            rh = _not_shadowed(p0x_c, p0y_c, rx, ry, ev_j, ct_r)
                                        return jnp.where(rh, jnp.int32(1), h4), jnp.where(rh, jnp.maximum(t4, ct_p), t4)

                                    return jax.lax.cond(ok_r, _chk_unsh, lambda x: x, (h35, t35))

                                return jax.lax.cond(val_ok, _do_ray_r, lambda x: x, (h3, t3))

                            nh, nt = jax.lax.cond(on_b, _chk_hit, lambda x: x, (hr, tr))
                            return j + jnp.int32(1), nh, nt

                        _, hr_f, tr_f = jax.lax.while_loop(_rc, _rb, (jnp.int32(0), ht2[0], ht2[1]))
                        return hr_f, tr_f

                    return jax.lax.cond(sees_p, _do_r, lambda x: x, (h_in, t_in))

                hit2, cur_t2 = jax.lax.cond(vp0, _scan_r_for_p0, lambda x: x, (hit, cur_t))
                return idx + jnp.int32(1), hit2, cur_t2

            _, hit_f, dt_f = jax.lax.while_loop(_p0_cond, _p0_body, (jnp.int32(0), jnp.int32(0), t_init))
            hit_out_ref[b, ki] = (hit_f != jnp.int32(0)).astype(jnp.uint8)
            dt_out_ref[b, ki] = dt_f

    return kernel


def _launch_vis_cache_batched(
    p_ids, cand, t_init, er_vals, er_qy, er_qx, er_mask, ter, is_wd,
    cost_flat, my_flat, node_ord, node_elig, on_path, closer_path,
    *, h: int, w: int, m_er: int, stop_on_any: bool,
    has_node_ord: bool, has_node_elig: bool, has_on_path: bool, has_closer_path: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(p_ids.shape[0])
    k_n = int(p_ids.shape[1])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_vis_cache_kernel(
        h=h, w=w, m_er=m_er, stop_on_any=stop_on_any,
        has_node_ord=has_node_ord, has_node_elig=has_node_elig,
        has_on_path=has_on_path, has_closer_path=has_closer_path,
    )
    h_u8, dt = pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct((b, k_n), jnp.uint8), jax.ShapeDtypeStruct((b, k_n), jnp.float32)),
        grid=(b, k_n),
        in_specs=[any_s] * 15,
        out_specs=(any_s, any_s),
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_vcache_s{int(stop_on_any)}_h{h}_w{w}_k{k_n}_o{int(has_node_ord)}e{int(has_node_elig)}p{int(has_on_path)}c{int(has_closer_path)}",
    )(
        p_ids.astype(jnp.int32), cand.astype(jnp.uint8), t_init.astype(jnp.float32),
        er_vals.astype(jnp.float32), er_qy.astype(jnp.int32), er_qx.astype(jnp.int32), er_mask.astype(jnp.uint8),
        ter.astype(jnp.uint8), is_wd.astype(jnp.uint8), cost_flat.astype(jnp.int32), my_flat.astype(jnp.int32),
        node_ord.astype(jnp.int32), node_elig.astype(jnp.uint8), on_path.astype(jnp.uint8), closer_path.astype(jnp.uint8),
    )
    return h_u8 != jnp.uint8(0), dt


def pallas_vis_cache_eval_batch(
    p_ids: jnp.ndarray,
    cand: jnp.ndarray,
    t_init: jnp.ndarray,
    ctx,
    cost_flat: jnp.ndarray,
    my_flat: jnp.ndarray,
    stop_on_any: bool,
    h: int,
    w: int,
    *,
    node_ord=None,
    node_elig=None,
    on_path=None,
    closer_path=None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """GPU Pallas Triton exact `_vis_cache_eval` over `K` tiles (`p_ids: (K,)` or scalar `()`)."""
    er_vals, er_qy, er_qx, er_mask, ter, is_w_door, _, _, _, _ = ctx
    m_er = int(er_vals.shape[0])
    n_tiles = h * w
    has_no = node_ord is not None
    has_ne = node_elig is not None
    has_op = on_path is not None
    has_cp = closer_path is not None
    no_a = node_ord if has_no else jnp.zeros((n_tiles,), dtype=jnp.int32)
    ne_a = node_elig if has_ne else jnp.ones((n_tiles,), dtype=jnp.bool_)
    op_a = on_path if has_op else jnp.zeros((n_tiles,), dtype=jnp.bool_)
    cp_a = closer_path if has_cp else jnp.zeros((n_tiles,), dtype=jnp.bool_)

    key = ("vcache", h, w, m_er, bool(stop_on_any), has_no, has_ne, has_op, has_cp)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            res = _launch_vis_cache_batched(
                *(a[None] for a in args),
                h=h, w=w, m_er=m_er, stop_on_any=bool(stop_on_any),
                has_node_ord=has_no, has_node_elig=has_ne, has_on_path=has_op, has_closer_path=has_cp,
            )
            return res[0][0], res[1][0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            res = _launch_vis_cache_batched(
                *b_args,
                h=h, w=w, m_er=m_er, stop_on_any=bool(stop_on_any),
                has_node_ord=has_no, has_node_elig=has_ne, has_on_path=has_op, has_closer_path=has_cp,
            )
            return res, (True, True)

        _CACHE[key] = _op
        op = _op

    scalar = p_ids.ndim == 0
    if scalar:
        h_o, dt_o = op(
            p_ids[None], jnp.asarray(cand, jnp.bool_)[None], jnp.asarray(t_init, jnp.float32)[None],
            er_vals, er_qy, er_qx, er_mask, ter, is_w_door, cost_flat, my_flat, no_a, ne_a, op_a, cp_a,
        )
        return h_o[0], dt_o[0]
    return op(
        p_ids, cand, t_init,
        er_vals, er_qy, er_qx, er_mask, ter, is_w_door, cost_flat, my_flat, no_a, ne_a, op_a, cp_a,
    )


def _make_validate_throw_helper(ter_ref, ug_ref, uh_ref, is_wd_ref, b, h: int, w: int, n_u: int, max_vz: int = 24):
    """Triton in-register exact `validate_throw_one` (`TileEngine.cpp:162-197, 4894-4934, 6230-6310`).

    Uses tile-level register caching (avoiding ~94% of DRAM loads), guarded drift-voxel checks, and a
    loop-free exact 1-voxel step fast path for `i_v > 8` (~99% of parabola steps)."""
    from jaxcom.mechanics.core_brutal_cpp_info import _THROW_CURV_BASE

    def _validate_one(my_uid, ay, ax, kneel, by, bx, nf):
        _ZERO = b - b
        _ONE = _ZERO + jnp.int32(1)
        ox_off = jnp.where(
            (nf == jnp.int32(0)) | (nf == jnp.int32(4)), jnp.int32(8),
            jnp.where(nf == jnp.int32(1), jnp.int32(14),
            jnp.where((nf == jnp.int32(2)) | (nf == jnp.int32(3)), jnp.int32(15), jnp.int32(1))),
        )
        oy_off = jnp.where(
            (nf == jnp.int32(0)) | (nf == jnp.int32(1)) | (nf == jnp.int32(7)), jnp.int32(1),
            jnp.where((nf == jnp.int32(2)) | (nf == jnp.int32(6)), jnp.int32(8), jnp.int32(15)),
        )
        ox_v = ax * jnp.int32(16) + ox_off
        oy_v = ay * jnp.int32(16) + oy_off
        oz_v = jnp.where(kneel, jnp.int32(11), jnp.int32(19))
        tx_v = bx * jnp.int32(16) + jnp.int32(8)
        ty_v = by * jnp.int32(16) + jnp.int32(8)
        tz_v = jnp.int32(1)
        d2 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
        in_b = (by >= jnp.int32(0)) & (by < jnp.int32(h)) & (bx >= jnp.int32(0)) & (bx < jnp.int32(w))
        byc = jnp.clip(by, jnp.int32(0), jnp.int32(h - 1))
        bxc = jnp.clip(bx, jnp.int32(0), jnp.int32(w - 1))
        tv_t = ter_ref[b, byc, bxc]
        ter_ok = in_b & (tv_t != jnp.uint8(2)) & (tv_t != jnp.uint8(1))
        # THROW_MAX_D_KNEEL=21.59375 > 20.0 and THROW_MAX_D_STAND=22.09375 > 20.0, so d2<=400 is exact.
        in_rng = ter_ok & (d2 >= jnp.int32(1)) & (d2 <= jnp.int32(400))

        def _run_curv(_):
            ro = jnp.sqrt(((tx_v - ox_v) ** 2 + (ty_v - oy_v) ** 2 + (tz_v - oz_v) ** 2).astype(jnp.float32))
            ro_s = jnp.maximum(ro, jnp.float32(1e-6))
            fi0 = jnp.arccos(jnp.clip((tz_v - oz_v).astype(jnp.float32) / ro_s, jnp.float32(-1.0), jnp.float32(1.0)))
            te0 = jnp.arctan2((ty_v - oy_v).astype(jnp.float32), (tx_v - ox_v).astype(jnp.float32))
            cf = jnp.cos(te0) * jnp.sin(fi0)
            sf = jnp.sin(te0) * jnp.sin(fi0)
            cfz = jnp.cos(fi0)
            ro_sqrt = jnp.sqrt(ro)
            ro2_s = jnp.maximum(ro * ro, jnp.float32(1e-6))

            def _chk_c(vx, vy, vz, c_tx, c_ty, c_tv, c_wd, c_u, c_uh):
                oob = (
                    (vz < jnp.int32(0)) | (vz >= jnp.int32(max_vz))
                    | (vx < jnp.int32(0)) | (vx >= jnp.int32(w * 16))
                    | (vy < jnp.int32(0)) | (vy >= jnp.int32(h * 16))
                )
                need_tile = (~oob) & (vz >= jnp.int32(2))

                def _eval_tile(_):
                    tx_ = vx >> jnp.int32(4)
                    ty_ = vy >> jnp.int32(4)
                    miss = (tx_ != c_tx) | (ty_ != c_ty)

                    def _load(_):
                        tv_n = ter_ref[b, ty_, tx_].astype(jnp.int32)
                        wd_n = jax.lax.cond(
                            tv_n == jnp.int32(3),
                            lambda _: is_wd_ref[b, ty_, tx_].astype(jnp.int32),
                            lambda _: _ZERO,
                            None,
                        )
                        u_n = ug_ref[b, ty_, tx_].astype(jnp.int32)
                        uh_n = jax.lax.cond(
                            (u_n >= jnp.int32(0)) & (u_n != my_uid),
                            lambda _: uh_ref[b, jnp.clip(u_n, jnp.int32(0), jnp.int32(n_u - 1))],
                            lambda _: _ZERO,
                            None,
                        )
                        return tx_, ty_, tv_n, wd_n, u_n, uh_n

                    ntx, nty, ntv, nwd, nu, nuh = jax.lax.cond(
                        miss, _load, lambda _: (c_tx, c_ty, c_tv, c_wd, c_u, c_uh), None,
                    )
                    lx = vx & jnp.int32(15)
                    ly = vy & jnp.int32(15)
                    lz = vz >> jnp.int32(1)
                    thit = (
                        (ntv == jnp.int32(2))
                        | ((ntv == jnp.int32(1)) & (lz < jnp.int32(6)))
                        | ((ntv == jnp.int32(3)) & jnp.where(nwd != jnp.int32(0), (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2)))
                    )
                    uhit = (
                        (~thit) & (nu >= jnp.int32(0)) & (nu != my_uid)
                        & (vz <= nuh)
                        & (((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36))
                    )
                    return (thit | uhit).astype(jnp.int32), ntx, nty, ntv, nwd, nu, nuh

                hit_i, ntx, nty, ntv, nwd, nu, nuh = jax.lax.cond(
                    need_tile,
                    _eval_tile,
                    lambda _: (_ONE, c_tx, c_ty, c_tv, c_wd, c_u, c_uh),
                    None,
                )
                return hit_i != jnp.int32(0), ntx, nty, ntv, nwd, nu, nuh

            def _trace(curv, c_tx0, c_ty0, c_tv0, c_wd0, c_u0, c_uh0):
                zA = ro_sqrt * curv
                zK = jnp.float32(4.0) * zA / ro2_s

                def _line_vox(
                    ox0, oy0, oz0, ox1, oy1, oz1,
                    v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, cnt,
                    c_tx, c_ty, c_tv, c_wd, c_u, c_uh,
                ):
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
                        (
                            x, y, z, dxy, dxz,
                            u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z,
                            _, c, _,
                            ctx, cty, ctv, cwd, cu, cuh,
                        ) = st
                        p0x, p0y, p0z = _unsw(x, y, z)
                        u0x, u0y, u0z = u1x, u1y, u1z
                        u1x, u1y, u1z = u2x, u2y, u2z
                        u2x, u2y, u2z = p0x, p0y, p0z
                        c = c + jnp.int32(1)
                        h0, ctx, cty, ctv, cwd, cu, cuh = _chk_c(p0x, p0y, p0z, ctx, cty, ctv, cwd, cu, cuh)
                        at_end = x == x1
                        cont0 = (~h0) & (~at_end)

                        dxy1 = dxy - ady
                        sy_cond = dxy1 < jnp.int32(0)
                        ny = jnp.where(sy_cond, y + sy, y)
                        ndxy = jnp.where(sy_cond, dxy1 + adx, dxy1)
                        do1 = cont0 & sy_cond

                        def _step1(_):
                            p1x, p1y, p1z = _unsw(x, ny, z)
                            h1b, ntx, nty, ntv, nwd, nu, nuh = _chk_c(p1x, p1y, p1z, ctx, cty, ctv, cwd, cu, cuh)
                            return (
                                h1b.astype(jnp.int32),
                                u1x, u1y, u1z, u2x, u2y, u2z, p1x, p1y, p1z, c + jnp.int32(1),
                                ntx, nty, ntv, nwd, nu, nuh,
                            )

                        (
                            h1_i, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c,
                            ctx, cty, ctv, cwd, cu, cuh,
                        ) = jax.lax.cond(
                            do1, _step1,
                            lambda _: (_ZERO, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c, ctx, cty, ctv, cwd, cu, cuh),
                            None,
                        )
                        h1 = h1_i != jnp.int32(0)

                        cont1 = cont0 & (~h1)
                        dxz1 = dxz - adz
                        sz_cond = dxz1 < jnp.int32(0)
                        nz = jnp.where(sz_cond, z + sz, z)
                        ndxz = jnp.where(sz_cond, dxz1 + adx, dxz1)
                        do2 = cont1 & sz_cond

                        def _step2(_):
                            p2x, p2y, p2z = _unsw(x, ny, nz)
                            h2b, ntx, nty, ntv, nwd, nu, nuh = _chk_c(p2x, p2y, p2z, ctx, cty, ctv, cwd, cu, cuh)
                            return (
                                h2b.astype(jnp.int32),
                                u1x, u1y, u1z, u2x, u2y, u2z, p2x, p2y, p2z, c + jnp.int32(1),
                                ntx, nty, ntv, nwd, nu, nuh,
                            )

                        (
                            h2_i, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c,
                            ctx, cty, ctv, cwd, cu, cuh,
                        ) = jax.lax.cond(
                            do2, _step2,
                            lambda _: (_ZERO, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c, ctx, cty, ctv, cwd, cu, cuh),
                            None,
                        )
                        h2 = h2_i != jnp.int32(0)

                        hit = h0 | h1 | h2
                        done = hit | at_end
                        return (
                            x + sx, ny, nz, ndxy, ndxz,
                            u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z,
                            jnp.where(done, jnp.int32(0), jnp.int32(1)), c,
                            hit.astype(jnp.int32),
                            ctx, cty, ctv, cwd, cu, cuh,
                        )

                    init = (
                        x0, y0, z0, adx >> jnp.int32(1), adx >> jnp.int32(1),
                        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
                        jnp.int32(1), cnt, jnp.int32(0),
                        c_tx, c_ty, c_tv, c_wd, c_u, c_uh,
                    )
                    res = jax.lax.while_loop(lambda st: st[14] != jnp.int32(0), _lb, init)
                    return (
                        res[5], res[6], res[7], res[8], res[9], res[10], res[11], res[12], res[13],
                        res[15], res[16],
                        res[17], res[18], res[19], res[20], res[21], res[22],
                    )

                def _pb(pst):
                    (
                        i_v, lpx, lpy, lpz, _,
                        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
                        cnt, _, it_i,
                        ctx, cty, ctv, cwd, cu, cuh,
                    ) = pst
                    fi_f = i_v.astype(jnp.float32)
                    px_ = (ox_v.astype(jnp.float32) + fi_f * cf).astype(jnp.int32)
                    py_ = (oy_v.astype(jnp.float32) + fi_f * sf).astype(jnp.int32)
                    pz_ = (oz_v.astype(jnp.float32) + fi_f * cfz - zK * (fi_f - ro * jnp.float32(0.5)) ** 2 + zA).astype(jnp.int32)

                    dx_s = px_ - lpx
                    dy_s = py_ - lpy
                    dz_s = pz_ - lpz
                    use_fast1 = (
                        (it_i > jnp.int32(0))
                        & (jnp.abs(dx_s) <= jnp.int32(1))
                        & (jnp.abs(dy_s) <= jnp.int32(1))
                        & (jnp.abs(dz_s) <= jnp.int32(1))
                    )

                    def _fast_step(_):
                        same_pt = (dx_s == jnp.int32(0)) & (dy_s == jnp.int32(0)) & (dz_s == jnp.int32(0))

                        def _move1(_):
                            u0x, u0y, u0z = v0x, v0y, v0z
                            u1x, u1y, u1z = v1x, v1y, v1z
                            u2x, u2y, u2z = v2x, v2y, v2z
                            c = cnt
                            # Drift voxel 1: when both dx_s != 0 and dy_s != 0 -> (lpx, py_, lpz)
                            do_d1 = (dx_s != jnp.int32(0)) & (dy_s != jnp.int32(0))

                            def _f1(_):
                                hb, ntx, nty, ntv, nwd, nu, nuh = _chk_c(lpx, py_, lpz, ctx, cty, ctv, cwd, cu, cuh)
                                return (
                                    hb.astype(jnp.int32),
                                    u1x, u1y, u1z, u2x, u2y, u2z, lpx, py_, lpz, c + jnp.int32(1),
                                    ntx, nty, ntv, nwd, nu, nuh,
                                )

                            (
                                h1_i, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c,
                                ntx, nty, ntv, nwd, nu, nuh,
                            ) = jax.lax.cond(
                                do_d1, _f1,
                                lambda _: (_ZERO, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c, ctx, cty, ctv, cwd, cu, cuh),
                                None,
                            )

                            # Drift voxel 2: when ~hit1 & dz_s != 0 & (dx_s != 0 | dy_s != 0)
                            do_d2 = (h1_i == jnp.int32(0)) & (dz_s != jnp.int32(0)) & ((dx_s != jnp.int32(0)) | (dy_s != jnp.int32(0)))

                            def _f2(_):
                                qy = jnp.where(dx_s != jnp.int32(0), py_, lpy)
                                hb, ntx2, nty2, ntv2, nwd2, nu2, nuh2 = _chk_c(lpx, qy, pz_, ntx, nty, ntv, nwd, nu, nuh)
                                return (
                                    hb.astype(jnp.int32),
                                    u1x, u1y, u1z, u2x, u2y, u2z, lpx, qy, pz_, c + jnp.int32(1),
                                    ntx2, nty2, ntv2, nwd2, nu2, nuh2,
                                )

                            (
                                h2_i, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c,
                                ntx, nty, ntv, nwd, nu, nuh,
                            ) = jax.lax.cond(
                                do_d2, _f2,
                                lambda _: (h1_i, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c, ntx, nty, ntv, nwd, nu, nuh),
                                None,
                            )

                            # Endpoint voxel (px_, py_, pz_)
                            def _f3(_):
                                hb, ntx3, nty3, ntv3, nwd3, nu3, nuh3 = _chk_c(px_, py_, pz_, ntx, nty, ntv, nwd, nu, nuh)
                                return (
                                    hb.astype(jnp.int32),
                                    u1x, u1y, u1z, u2x, u2y, u2z, px_, py_, pz_, c + jnp.int32(1),
                                    ntx3, nty3, ntv3, nwd3, nu3, nuh3,
                                )

                            (
                                h3_i, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c,
                                ntx, nty, ntv, nwd, nu, nuh,
                            ) = jax.lax.cond(
                                h2_i == jnp.int32(0), _f3,
                                lambda _: (h2_i, u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c, ntx, nty, ntv, nwd, nu, nuh),
                                None,
                            )
                            return (
                                u0x, u0y, u0z, u1x, u1y, u1z, u2x, u2y, u2z, c, h3_i,
                                ntx, nty, ntv, nwd, nu, nuh,
                            )

                        return jax.lax.cond(
                            same_pt,
                            lambda _: (v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, cnt, _ZERO, ctx, cty, ctv, cwd, cu, cuh),
                            _move1,
                            None,
                        )

                    def _slow_step(_):
                        return _line_vox(
                            lpx, lpy, lpz, px_, py_, pz_,
                            v0x, v0y, v0z, v0x, v0y, v0z, v1x, v1y, v1z, cnt - jnp.int32(1),
                            ctx, cty, ctv, cwd, cu, cuh,
                        )

                    (
                        nv0x, nv0y, nv0z, nv1x, nv1y, nv1z, nv2x, nv2y, nv2z, ncnt, hit_i,
                        nctx, ncty, nctv, ncwd, ncu, ncuh,
                    ) = jax.lax.cond(use_fast1, _fast_step, _slow_step, None)
                    return (
                        i_v + jnp.int32(1), px_, py_, pz_, pz_,
                        nv0x, nv0y, nv0z, nv1x, nv1y, nv1z, nv2x, nv2y, nv2z, ncnt, hit_i, it_i + jnp.int32(1),
                        nctx, ncty, nctv, ncwd, ncu, ncuh,
                    )

                p_init = (
                    jnp.int32(8), ox_v, oy_v, oz_v, oz_v,
                    ox_v, oy_v, oz_v, ox_v, oy_v, oz_v, ox_v, oy_v, oz_v,
                    jnp.int32(1), jnp.int32(0), jnp.int32(0),
                    c_tx0, c_ty0, c_tv0, c_wd0, c_u0, c_uh0,
                )
                p_res = jax.lax.while_loop(
                    lambda pst: (pst[15] == jnp.int32(0)) & (pst[4] > jnp.int32(0)) & (pst[16] < jnp.int32(600)),
                    _pb,
                    p_init,
                )
                v0x, v0y, cnt, hit_b, it_fin = p_res[5], p_res[6], p_res[14], p_res[15] != jnp.int32(0), p_res[16]
                dvx = jnp.where(cnt >= jnp.int32(3), v0x, ox_v)
                dvy = jnp.where(cnt >= jnp.int32(3), v0y, oy_v)
                v2x_f, v2y_f, v2z_f = p_res[11], p_res[12], p_res[13]
                oob = (
                    (v2z_f < jnp.int32(0)) | (v2z_f >= jnp.int32(max_vz))
                    | (v2x_f < jnp.int32(0)) | (v2x_f >= jnp.int32(w * 16))
                    | (v2y_f < jnp.int32(0)) | (v2y_f >= jnp.int32(h * 16))
                )
                if max_vz == 24:
                    # Exact 1-floor curvature monotonicity early-break:
                    # 1. Ceiling OOB (v2z >= 24): higher curvatures have strictly higher z for 0 < i < ro,
                    #    and all obstacles are downward-closed in z, so higher curvatures also hit ceiling OOB.
                    # 2. Vertical wall/door hit (all z in [0,23]) far from target: higher curvatures follow the
                    #    same (px, py) and hit ceiling OOB or the same vertical column far from (by, bx).
                    ceil_oob = hit_b & (v2z_f >= jnp.int32(24))
                    htx = p_res[17]
                    hty = p_res[18]
                    htv = p_res[19]
                    hwd = p_res[20]
                    hlx = v2x_f & jnp.int32(15)
                    hly = v2y_f & jnp.int32(15)
                    is_vert_col = (htv == jnp.int32(2)) | (
                        (htv == jnp.int32(3)) & jnp.where(hwd != jnp.int32(0), (jnp.int32(15) - hlx) < jnp.int32(2), hly < jnp.int32(2))
                    )
                    far_from_tgt = (jnp.abs(htx - bx) >= jnp.int32(2)) | (jnp.abs(hty - by) >= jnp.int32(2))
                    wall_brk = hit_b & (~oob) & (v2z_f >= jnp.int32(2)) & (it_fin > jnp.int32(1)) & is_vert_col & far_from_tgt
                    can_brk = (d2 > jnp.int32(2)) & (ceil_oob | wall_brk)
                else:
                    can_brk = jnp.bool_(False)
                return (
                    hit_b & (ro > jnp.float32(0.0)), dvy >> jnp.int32(4), dvx >> jnp.int32(4),
                    oob | (~hit_b) | (ro <= jnp.float32(0.0)),
                    can_brk,
                    p_res[17], p_res[18], p_res[19], p_res[20], p_res[21], p_res[22],
                )

            curv0 = jnp.float32(_THROW_CURV_BASE) + jnp.where(kneel, jnp.float32(0.1), jnp.float32(0.0))

            def _cb(st):
                curv, _, _, k_it, ctx, cty, ctv, cwd, cu, cuh = st
                hit, ly, lx, oob, can_brk, ctx, cty, ctv, cwd, cu, cuh = _trace(curv, ctx, cty, ctv, cwd, cu, cuh)
                ok = hit & (~oob) & (ly == by) & (lx == bx)
                stop = ok | can_brk
                return (
                    jnp.where(ok, curv, curv + jnp.float32(0.5)), ok.astype(jnp.int32), stop.astype(jnp.int32), k_it + jnp.int32(1),
                    ctx, cty, ctv, cwd, cu, cuh,
                )

            _, found_i, _, _, _, _, _, _, _, _ = jax.lax.while_loop(
                lambda st: (st[2] == jnp.int32(0)) & (st[0] < jnp.float32(5.0)) & (st[3] < jnp.int32(9)),
                _cb,
                (curv0, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(-1), jnp.int32(-1), jnp.int32(0), jnp.int32(0), jnp.int32(-1), jnp.int32(0)),
            )
            return found_i != jnp.int32(0)

        return jax.lax.cond(in_rng, _run_curv, lambda _: in_rng, None)

    return _validate_one


def _make_validate_throw_batch_kernel(*, h: int, w: int, n_u: int):
    """Grid `(B, K)` Pallas Triton kernel for `validate_throw_batch`."""
    from jax.experimental import pallas as pl

    def kernel(
        ax_ref, ay_ref, bx_ref, by_ref, nf_ref, kneel_ref, cand_ref,
        ter_ref, ug_ref, uh_ref, is_wd_ref, my_uid_ref,
        out_ref,
    ):
        b = pl.program_id(0)
        k = pl.program_id(1)
        out_ref[b, k] = jnp.uint8(0)
        go = cand_ref[b, k] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            _vt = _make_validate_throw_helper(ter_ref, ug_ref, uh_ref, is_wd_ref, b, h, w, n_u, max_vz=24)
            ok = _vt(
                my_uid_ref[b], ay_ref[b], ax_ref[b], kneel_ref[b] != jnp.uint8(0),
                by_ref[b, k], bx_ref[b, k], nf_ref[b, k],
            )
            out_ref[b, k] = ok.astype(jnp.uint8)

    return kernel


def _launch_validate_throw_batch(ax, ay, bx, by, nf, kneel, cand, ter, ug, uh, is_wd, my_uid, *, h: int, w: int, n_u: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(bx.shape[0])
    k = int(bx.shape[1])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_validate_throw_batch_kernel(h=h, w=w, n_u=n_u)
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, k), jnp.uint8),
        grid=(b, k),
        in_specs=[any_s] * 12,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_val_throw_h{h}_w{w}_k{k}",
    )(
        ax.astype(jnp.int32), ay.astype(jnp.int32), bx.astype(jnp.int32), by.astype(jnp.int32),
        nf.astype(jnp.int32), kneel.astype(jnp.uint8), cand.astype(jnp.uint8),
        ter.astype(jnp.uint8), ug.astype(jnp.int8), uh.astype(jnp.int32),
        is_wd.astype(jnp.uint8), my_uid.astype(jnp.int32),
    )
    return out_u8 != jnp.uint8(0)


def pallas_validate_throw_batch(ax, ay, bx, by, nf, kneel, cand, ter, ug, uh, is_w_door, my_uid, h: int, w: int):
    """GPU Pallas Triton drop-in for `core_brutal_cpp_info.validate_throw_batch`."""
    n_u = int(uh.shape[0])
    k = int(bx.shape[0])
    key = ("val_throw_batch", h, w, n_u, k)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_validate_throw_batch(*(a[None] for a in args), h=h, w=w, n_u=n_u)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_validate_throw_batch(*b_args, h=h, w=w, n_u=n_u), True

        _CACHE[key] = _op
        op = _op
    return op(ax, ay, bx, by, nf, kneel, cand, ter, ug, uh, is_w_door, my_uid)


def _make_brutal_grenade_fused_kernel(*, h: int, w: int, n_e: int, n_u: int, radius: int, n_disc: int, g_stride: int):
    """Single zero-prep fused Pallas Triton kernel (`grid=(B, g_stride)`) for `brutal_grenade_action`.

    Eliminates all `(B, M)` host/JAX prep tensors, `fast_nonzero_1d`, `lax.sort`, and multi-kernel
    launch overhead. Scans valid in-range enemy discs in strictly ascending C++ scan order per block
    with:
      - enemy-level skip (`e_ctr[b, ei] == 0` skips all 81 tiles in 1 cycle),
      - in-register range/TU/terrain/earlier-enemy deduplication (`d2 <= r^2`),
      - tile-cached `_line_z12` with block-best ally early-exit (`ce > b_eff`),
      - block-local branch-and-bound (`eff > b_eff`) calling tile-cached 1-step + ceil/wall-break `_validate_one`.
    """
    from jax.experimental import pallas as pl

    import math
    r_f = float(radius)
    r2_i = int(radius) * int(radius)
    pi4_f = float(math.pi / 4.0)
    pie0_f = float(pi4_f * 3.5)
    pie1_f = float(pi4_f * 2.5)
    pie2_f = float(pi4_f * 1.5)
    pie3_f = float(pi4_f * 0.5)

    def kernel(
        ay_ref, ax_ref, kneel_ref, my_tu_ref, my_uid_ref, tu_bef_ref,
        epos_ref, evalid_ref, ectr_ref, has_ctr_ref,
        apos_ref, aalive_ref, aother_ref,
        ter_ref, ug_ref, uh_ref, is_wd_ref,
        disc_ref,
        best_eff_out_ref, best_i_out_ref,
    ):
        b = pl.program_id(0)
        pid = pl.program_id(1)
        _ZERO = b - b
        best_eff_out_ref[b, pid] = jnp.float32(0.0)
        best_i_out_ref[b, pid] = jnp.int32(0)

        @pl.when(has_ctr_ref[b] != jnp.uint8(0))
        def _run_game():
            ay = ay_ref[b]
            ax = ax_ref[b]
            kn = kneel_ref[b] != jnp.uint8(0)
            my_tu = my_tu_ref[b]
            uid = my_uid_ref[b]
            tu_bef = tu_bef_ref[b]
            r = jnp.float32(r_f)
            _vt = _make_validate_throw_helper(ter_ref, ug_ref, uh_ref, is_wd_ref, b, h, w, n_u, max_vz=24)

            def _d2d(py, px, qy, qx):
                return jnp.ceil(jnp.sqrt(((py - qy) * (py - qy) + (px - qx) * (px - qx)).astype(jnp.float32)))

            def _dir_to(dy, dx):
                angle = jnp.arctan2(dx.astype(jnp.float32), (-dy).astype(jnp.float32))
                return jnp.where(
                    (angle > jnp.float32(pie0_f)) | (angle < jnp.float32(-pie0_f)),
                    jnp.int32(4),
                    jnp.where(
                        angle > jnp.float32(pie1_f),
                        jnp.int32(3),
                        jnp.where(
                            angle > jnp.float32(pie2_f),
                            jnp.int32(2),
                            jnp.where(
                                angle > jnp.float32(pie3_f),
                                jnp.int32(1),
                                jnp.where(
                                    angle < jnp.float32(-pie1_f),
                                    jnp.int32(5),
                                    jnp.where(
                                        angle < jnp.float32(-pie2_f),
                                        jnp.int32(6),
                                        jnp.where(angle < jnp.float32(-pie3_f), jnp.int32(7), jnp.int32(0)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                )

            def _eval_tile(ei, di, ty, tx, b_eff, b_i):
                def _line_z12(uy, ux):
                    x0_0 = tx * jnp.int32(16) + jnp.int32(8)
                    y0_0 = ty * jnp.int32(16) + jnp.int32(8)
                    x1_0 = ux * jnp.int32(16) + jnp.int32(8)
                    y1_0 = uy * jnp.int32(16) + jnp.int32(8)
                    sxy = jnp.abs(y1_0 - y0_0) > jnp.abs(x1_0 - x0_0)
                    x0 = jnp.where(sxy, y0_0, x0_0); y0 = jnp.where(sxy, x0_0, y0_0)
                    x1 = jnp.where(sxy, y1_0, x1_0); y1 = jnp.where(sxy, x1_0, y1_0)
                    adx = jnp.abs(x1 - x0); ady = jnp.abs(y1 - y0)
                    sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
                    sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))

                    def _chk_z12_c(vx, vy, ctx, cty, ctv, cwd):
                        tx_ = vx >> jnp.int32(4)
                        ty_ = vy >> jnp.int32(4)
                        miss = (tx_ != ctx) | (ty_ != cty)

                        def _ld(_):
                            tv_n = ter_ref[b, ty_, tx_].astype(jnp.int32)
                            wd_n = jax.lax.cond(
                                tv_n == jnp.int32(3),
                                lambda _: is_wd_ref[b, ty_, tx_].astype(jnp.int32),
                                lambda _: _ZERO,
                                None,
                            )
                            return tx_, ty_, tv_n, wd_n

                        ntx, nty, ntv, nwd = jax.lax.cond(miss, _ld, lambda _: (ctx, cty, ctv, cwd), None)
                        lx = vx & jnp.int32(15)
                        ly = vy & jnp.int32(15)
                        wall = (ntv == jnp.int32(2)) | (
                            (ntv == jnp.int32(3)) & jnp.where(nwd != jnp.int32(0), (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
                        )
                        disc_hit = ((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36)
                        return wall, (ty_ == uy) & (tx_ == ux) & disc_hit, ntx, nty, ntv, nwd

                    def _lb(st2):
                        x, y, dxy, _, _, _, ctx, cty, ctv, cwd = st2
                        w0, u0, ctx, cty, ctv, cwd = _chk_z12_c(jnp.where(sxy, y, x), jnp.where(sxy, x, y), ctx, cty, ctv, cwd)
                        at_end = x == x1
                        dxy1 = dxy - ady
                        sy_c = dxy1 < jnp.int32(0)
                        ny = jnp.where(sy_c, y + sy, y)
                        ndxy = jnp.where(sy_c, dxy1 + adx, dxy1)
                        step_y = (~w0) & (~u0) & (~at_end) & sy_c

                        def _chk1(_):
                            w1b, u1b, ntx, nty, ntv, nwd = _chk_z12_c(jnp.where(sxy, ny, x), jnp.where(sxy, x, ny), ctx, cty, ctv, cwd)
                            return w1b.astype(jnp.int32), u1b.astype(jnp.int32), ntx, nty, ntv, nwd

                        w1_i, u1_i, ctx, cty, ctv, cwd = jax.lax.cond(
                            step_y, _chk1, lambda _: (_ZERO, _ZERO, ctx, cty, ctv, cwd), None,
                        )
                        wall = w0 | (w1_i != jnp.int32(0))
                        unit = (~w0) & (u0 | (u1_i != jnp.int32(0)))
                        return x + sx, ny, ndxy, wall.astype(jnp.int32), (~(wall | unit | at_end)).astype(jnp.int32), unit.astype(jnp.int32), ctx, cty, ctv, cwd

                    _, _, _, wall_i, _, unit_i, _, _, _, _ = jax.lax.while_loop(
                        lambda st2: st2[4] != jnp.int32(0),
                        _lb,
                        (x0, y0, adx >> jnp.int32(1), jnp.int32(0), jnp.int32(1), jnp.int32(0), jnp.int32(-1), jnp.int32(-1), jnp.int32(0), jnp.int32(0)),
                    )
                    return (wall_i == jnp.int32(0)) & (unit_i != jnp.int32(0))

                # Fast in-register range, terrain, TU, and earlier-enemy dedup checks
                d2 = (tx - ax) * (tx - ax) + (ty - ay) * (ty - ay)
                in_b = (ty >= jnp.int32(0)) & (ty < jnp.int32(h)) & (tx >= jnp.int32(0)) & (tx < jnp.int32(w))
                ok_rng = in_b & (d2 >= jnp.int32(1)) & (d2 <= jnp.int32(400))

                def _after_rng(_):
                    tv = ter_ref[b, ty, tx]
                    ter_ok = (tv != jnp.uint8(2)) & (tv != jnp.uint8(1))
                    nf = _dir_to(ty - ay, tx - ax)
                    ts = jnp.abs(jnp.int32(-1) - nf)
                    ts = jnp.where(ts > jnp.int32(4), jnp.int32(8) - ts, ts)
                    tu_ok = my_tu >= (tu_bef + ts)

                    def _after_tu(_):
                        # Check earlier valid in-range enemies for dedup (scan order ei' < ei)
                        def _dup_cond(st_d):
                            ej, dup = st_d
                            return (dup == jnp.int32(0)) & (ej < ei)

                        def _dup_body(st_d):
                            ej, _ = st_d
                            ec = ectr_ref[b, ej] != jnp.uint8(0)
                            dy_e = epos_ref[b, ej, 0] - ty
                            dx_e = epos_ref[b, ej, 1] - tx
                            hit_d = ec & ((dy_e * dy_e + dx_e * dx_e) <= jnp.int32(r2_i))
                            return ej + jnp.int32(1), hit_d.astype(jnp.int32)

                        _, dup_i = jax.lax.while_loop(_dup_cond, _dup_body, (jnp.int32(0), jnp.int32(0)))

                        def _compute_eff_val(_):
                            sd = _d2d(ay, ax, ty, tx)
                            eff = jnp.where(sd <= r, -(r - sd * jnp.float32(0.5)) / r, jnp.float32(0.0))

                            def _on_body(j, st2):
                                eo, ao = st2
                                e_hit = (evalid_ref[b, j] != jnp.uint8(0)) & (epos_ref[b, j, 0] == ty) & (epos_ref[b, j, 1] == tx)
                                a_hit = (aalive_ref[b, j] != jnp.uint8(0)) & (apos_ref[b, j, 0] == ty) & (apos_ref[b, j, 1] == tx)
                                return eo | e_hit.astype(jnp.int32), ao | a_hit.astype(jnp.int32)

                            eo_i, ao_i = jax.lax.fori_loop(0, n_e, _on_body, (jnp.int32(0), jnp.int32(0)))
                            eff = eff + jnp.where(eo_i != jnp.int32(0), jnp.float32(1.0), jnp.where(ao_i != jnp.int32(0), jnp.float32(-1.0), jnp.float32(0.0)))

                            def _e_body(j, ce):
                                ey = epos_ref[b, j, 0]
                                ex = epos_ref[b, j, 1]
                                ed = _d2d(ey, ex, ty, tx)
                                ec = (evalid_ref[b, j] != jnp.uint8(0)) & (~((ey == ty) & (ex == tx))) & (ed <= r)
                                return jax.lax.cond(
                                    ec,
                                    lambda c: c + jnp.where(_line_z12(ey, ex), (r - ed * jnp.float32(0.5)) / r, jnp.float32(0.0)),
                                    lambda c: c,
                                    ce,
                                )

                            eff = jax.lax.fori_loop(0, n_e, _e_body, eff)

                            # Ally early-exit against current block best `b_eff` (>= 0.0)
                            def _a_cond(st2):
                                j, ce = st2
                                return (j < jnp.int32(n_e)) & (ce > b_eff)

                            def _a_body(st2):
                                j, ce = st2
                                aly = apos_ref[b, j, 0]
                                alx = apos_ref[b, j, 1]
                                ad = _d2d(aly, alx, ty, tx)
                                ac = (aother_ref[b, j] != jnp.uint8(0)) & (~((aly == ty) & (alx == tx))) & (ad <= r)
                                return j + jnp.int32(1), jax.lax.cond(
                                    ac,
                                    lambda c: c - jnp.where(_line_z12(aly, alx), jnp.float32(1.0), jnp.float32(0.0)),
                                    lambda c: c,
                                    ce,
                                )

                            _, eff = jax.lax.while_loop(_a_cond, _a_body, (jnp.int32(0), eff))

                            def _try_val(_):
                                ok = _vt(uid, ay, ax, kn, ty, tx, nf)
                                flat_i = ei * jnp.int32(n_disc) + di
                                return jnp.where(ok, eff, b_eff), jnp.where(ok, flat_i, b_i)

                            return jax.lax.cond(eff > b_eff, _try_val, lambda _: (b_eff, b_i), None)

                        return jax.lax.cond(dup_i == jnp.int32(0), _compute_eff_val, lambda _: (b_eff, b_i), None)

                    return jax.lax.cond(ter_ok & tu_ok, _after_tu, lambda _: (b_eff, b_i), None)

                return jax.lax.cond(ok_rng, _after_rng, lambda _: (b_eff, b_i), None)

            def _e_loop(ei, st_e):
                b_eff, b_i = st_e
                ec_i = ectr_ref[b, ei] != jnp.uint8(0)

                def _scan_disc(_):
                    ey0 = epos_ref[b, ei, 0]
                    ex0 = epos_ref[b, ei, 1]

                    def _d_body(st_d):
                        di, ce, ci = st_d
                        ty = ey0 + disc_ref[di, 0]
                        tx = ex0 + disc_ref[di, 1]
                        ne, ni = _eval_tile(ei, di, ty, tx, ce, ci)
                        return di + jnp.int32(g_stride), ne, ni

                    _, ne_f, ni_f = jax.lax.while_loop(
                        lambda st_d: st_d[0] < jnp.int32(n_disc),
                        _d_body,
                        (pid, b_eff, b_i),
                    )
                    return ne_f, ni_f

                return jax.lax.cond(ec_i, _scan_disc, lambda _: (b_eff, b_i), None)

            fin_eff, fin_i = jax.lax.fori_loop(0, n_e, _e_loop, (jnp.float32(0.0), jnp.int32(0)))
            best_eff_out_ref[b, pid] = fin_eff
            best_i_out_ref[b, pid] = fin_i

    return kernel


def _launch_brutal_grenade_fused_batched(
    ay, ax, kneel, my_tu, my_uid, tu_bef,
    epos, evalid, ectr, apos, aalive, aother,
    ter, ug, uh, is_wd, disc,
    *, h: int, w: int, n_e: int, n_u: int, radius: int, g_stride: int = 32,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(ay.shape[0])
    n_disc = int(disc.shape[0])
    m = n_e * n_disc
    has_ctr = jnp.any(ectr, axis=1)
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_brutal_grenade_fused_kernel(
        h=h, w=w, n_e=n_e, n_u=n_u, radius=radius, n_disc=n_disc, g_stride=g_stride,
    )
    be, bi = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, g_stride), jnp.float32),
            jax.ShapeDtypeStruct((b, g_stride), jnp.int32),
        ),
        grid=(b, g_stride),
        in_specs=[any_s] * 18,
        out_specs=[any_s] * 2,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_gren_fused_h{h}_w{w}_ne{n_e}_r{radius}_g{g_stride}",
    )(
        ay.astype(jnp.int32), ax.astype(jnp.int32), kneel.astype(jnp.uint8),
        my_tu.astype(jnp.int32), my_uid.astype(jnp.int32), tu_bef.astype(jnp.int32),
        epos.astype(jnp.int32), evalid.astype(jnp.uint8), ectr.astype(jnp.uint8), has_ctr.astype(jnp.uint8),
        apos.astype(jnp.int32), aalive.astype(jnp.uint8), aother.astype(jnp.uint8),
        ter.astype(jnp.uint8), ug.astype(jnp.int8), uh.astype(jnp.int32), is_wd.astype(jnp.uint8),
        disc.astype(jnp.int32),
    )
    max_e = jnp.max(be, axis=1)
    found = max_e > jnp.float32(0.0)
    win_i = jnp.min(jnp.where((be == max_e[:, None]) & (be > jnp.float32(0.0)), bi, jnp.int32(m)), axis=1)
    wi_c = jnp.clip(win_i, jnp.int32(0), jnp.int32(m - 1))
    win_e = wi_c // jnp.int32(n_disc)
    win_di = wi_c - win_e * jnp.int32(n_disc)
    b_i = jnp.arange(b, dtype=jnp.int32)
    win_y = jnp.clip(epos[b_i, win_e, 0].astype(jnp.int32) + disc[win_di, 0], jnp.int32(0), jnp.int32(h - 1))
    win_x = jnp.clip(epos[b_i, win_e, 1].astype(jnp.int32) + disc[win_di, 1], jnp.int32(0), jnp.int32(w - 1))
    return found, win_e, win_y, win_x


def pallas_brutal_grenade_fused(
    ay, ax, kneel, my_tu, my_uid, tu_bef,
    epos, evalid, ectr, apos, aalive, aother,
    ter, ug, uh, is_w_door, disc,
    radius: int, h: int, w: int,
):
    """Single zero-prep fused GPU Pallas Triton drop-in for `brutal_grenade_action`."""
    n_e = int(epos.shape[0])
    n_u = int(uh.shape[0])
    n_disc = int(disc.shape[0])
    key = ("brutal_grenade_fused", h, w, n_e, n_u, int(radius), n_disc)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            # args[-1] is unbatched disc (n_disc, 2)
            f, we, wy, wx = _launch_brutal_grenade_fused_batched(
                *(a[None] for a in args[:-1]), args[-1],
                h=h, w=w, n_e=n_e, n_u=n_u, radius=int(radius), g_stride=32,
            )
            return f[0], we[0], wy[0], wx[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args[:-1], in_batched[:-1])
            )
            disc_a = args[-1][0] if in_batched[-1] else args[-1]
            return _launch_brutal_grenade_fused_batched(
                *b_args, disc_a,
                h=h, w=w, n_e=n_e, n_u=n_u, radius=int(radius), g_stride=32,
            ), (True, True, True, True)

        _CACHE[key] = _op
        op = _op
    return op(ay, ax, kneel, my_tu, my_uid, tu_bef, epos, evalid, ectr, apos, aalive, aother, ter, ug, uh, is_w_door, disc)


def _make_brutal_grenade_kernel(*, h: int, w: int, n_e: int, n_u: int, radius: int):
    """Grid `(B, M)` Pallas Triton kernel computing exact `brutal_grenade_action` efficacy + throw validation."""
    from jax.experimental import pallas as pl

    r_f = float(radius)

    def kernel(
        ay_ref, ax_ref, kneel_ref, my_uid_ref,
        epos_ref, evalid_ref, apos_ref, aalive_ref, aother_ref,
        ter_ref, ug_ref, uh_ref, is_wd_ref,
        cy_ref, cx_ref, nf_ref, pre_ref,
        eff_out_ref,
    ):
        b = pl.program_id(0)
        i = pl.program_id(1)
        eff_out_ref[b, i] = jnp.float32(0.0)
        go = pre_ref[b, i] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            ay = ay_ref[b]
            ax = ax_ref[b]
            ty = cy_ref[b, i]
            tx = cx_ref[b, i]
            r = jnp.float32(r_f)

            def _d2d(py, px, qy, qx):
                return jnp.ceil(jnp.sqrt(((py - qy) * (py - qy) + (px - qx) * (px - qx)).astype(jnp.float32)))

            def _line_z12(uy, ux):
                x0_0 = tx * jnp.int32(16) + jnp.int32(8)
                y0_0 = ty * jnp.int32(16) + jnp.int32(8)
                x1_0 = ux * jnp.int32(16) + jnp.int32(8)
                y1_0 = uy * jnp.int32(16) + jnp.int32(8)
                sxy = jnp.abs(y1_0 - y0_0) > jnp.abs(x1_0 - x0_0)
                x0 = jnp.where(sxy, y0_0, x0_0); y0 = jnp.where(sxy, x0_0, y0_0)
                x1 = jnp.where(sxy, y1_0, x1_0); y1 = jnp.where(sxy, x1_0, y1_0)
                adx = jnp.abs(x1 - x0); ady = jnp.abs(y1 - y0)
                sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
                sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))

                def _chk_z12(vx, vy):
                    tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                    ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                    lx = vx & jnp.int32(15)
                    ly = vy & jnp.int32(15)
                    tv = ter_ref[b, ty_, tx_]
                    is_wd = is_wd_ref[b, ty_, tx_] != jnp.uint8(0)
                    wall = (tv == jnp.uint8(2)) | (
                        (tv == jnp.uint8(3)) & jnp.where(is_wd, (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
                    )
                    disc = ((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36)
                    unit = (ty_ == uy) & (tx_ == ux) & disc
                    return wall, unit

                def _lb(st):
                    x, y, dxy, _, _, _ = st
                    w0, u0 = _chk_z12(jnp.where(sxy, y, x), jnp.where(sxy, x, y))
                    at_end = x == x1
                    dxy1 = dxy - ady
                    step_y = (~w0) & (~u0) & (~at_end) & (dxy1 < jnp.int32(0))
                    ny = jnp.where(dxy1 < jnp.int32(0), y + sy, y)
                    ndxy = jnp.where(dxy1 < jnp.int32(0), dxy1 + adx, dxy1)
                    w1, u1 = _chk_z12(jnp.where(sxy, ny, x), jnp.where(sxy, x, ny))
                    wall = w0 | (step_y & w1)
                    unit = (~w0) & (u0 | (step_y & u1))
                    cont = ~(wall | unit | at_end)
                    return x + sx, ny, ndxy, wall.astype(jnp.int32), cont.astype(jnp.int32), unit.astype(jnp.int32)

                _, _, _, wall_i, _, unit_i = jax.lax.while_loop(
                    lambda st: st[4] != jnp.int32(0),
                    _lb,
                    (x0, y0, adx >> jnp.int32(1), jnp.int32(0), jnp.int32(1), jnp.int32(0)),
                )
                return (wall_i == jnp.int32(0)) & (unit_i != jnp.int32(0))

            sd = _d2d(ay, ax, ty, tx)
            eff = jnp.where(sd <= r, -(r - sd * jnp.float32(0.5)) / r, jnp.float32(0.0))

            # Check on-tile enemy / ally
            def _on_body(j, st):
                eo, ao = st
                ev = evalid_ref[b, j] != jnp.uint8(0)
                aa = aalive_ref[b, j] != jnp.uint8(0)
                e_hit = ev & (epos_ref[b, j, 0] == ty) & (epos_ref[b, j, 1] == tx)
                a_hit = aa & (apos_ref[b, j, 0] == ty) & (apos_ref[b, j, 1] == tx)
                return eo | e_hit.astype(jnp.int32), ao | a_hit.astype(jnp.int32)

            eo_i, ao_i = jax.lax.fori_loop(0, n_e, _on_body, (jnp.int32(0), jnp.int32(0)))
            eff = eff + jnp.where(eo_i != jnp.int32(0), jnp.float32(1.0), jnp.where(ao_i != jnp.int32(0), jnp.float32(-1.0), jnp.float32(0.0)))

            # Enemies within radius (exact ascending slot order)
            def _e_body(j, cur_eff):
                ey = epos_ref[b, j, 0]
                ex = epos_ref[b, j, 1]
                e_on = (ey == ty) & (ex == tx)
                ed = _d2d(ey, ex, ty, tx)
                e_c = (evalid_ref[b, j] != jnp.uint8(0)) & (~e_on) & (ed <= r)

                def _add_e(ce):
                    return ce + jnp.where(_line_z12(ey, ex), (r - ed * jnp.float32(0.5)) / r, jnp.float32(0.0))

                return jax.lax.cond(e_c, _add_e, lambda ce: ce, cur_eff)

            eff = jax.lax.fori_loop(0, n_e, _e_body, eff)

            # Allies within radius (exact ascending slot order)
            def _a_body(j, cur_eff):
                aly = apos_ref[b, j, 0]
                alx = apos_ref[b, j, 1]
                a_on = (aly == ty) & (alx == tx)
                ad = _d2d(aly, alx, ty, tx)
                a_c = (aother_ref[b, j] != jnp.uint8(0)) & (~a_on) & (ad <= r)

                def _sub_a(ce):
                    return ce - jnp.where(_line_z12(aly, alx), jnp.float32(1.0), jnp.float32(0.0))

                return jax.lax.cond(a_c, _sub_a, lambda ce: ce, cur_eff)

            eff = jax.lax.fori_loop(0, n_e, _a_body, eff)

            # Only validate 3D parabola throw if eff > 0.0
            @pl.when(eff > jnp.float32(0.0))
            def _do_val():
                _vt = _make_validate_throw_helper(ter_ref, ug_ref, uh_ref, is_wd_ref, b, h, w, n_u, max_vz=24)
                ok = _vt(my_uid_ref[b], ay, ax, kneel_ref[b] != jnp.uint8(0), ty, tx, nf_ref[b, i])
                eff_out_ref[b, i] = jnp.where(ok, eff, jnp.float32(0.0))

    return kernel


def _launch_brutal_grenade_batched(
    ay, ax, kneel, my_uid, epos, evalid, apos, aalive, aother,
    ter, ug, uh, is_wd, cy, cx, nf, pre,
    *, h: int, w: int, n_e: int, n_u: int, radius: int,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(pre.shape[0])
    m = int(pre.shape[1])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_brutal_grenade_kernel(h=h, w=w, n_e=n_e, n_u=n_u, radius=radius)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, m), jnp.float32),
        grid=(b, m),
        in_specs=[any_s] * 17,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_brutal_grenade_h{h}_w{w}_ne{n_e}_r{radius}",
    )(
        ay.astype(jnp.int32), ax.astype(jnp.int32), kneel.astype(jnp.uint8), my_uid.astype(jnp.int32),
        epos.astype(jnp.int32), evalid.astype(jnp.uint8), apos.astype(jnp.int32),
        aalive.astype(jnp.uint8), aother.astype(jnp.uint8),
        ter.astype(jnp.uint8), ug.astype(jnp.int8), uh.astype(jnp.int32), is_wd.astype(jnp.uint8),
        cy.astype(jnp.int32), cx.astype(jnp.int32), nf.astype(jnp.int32), pre.astype(jnp.uint8),
    )


def pallas_brutal_grenade_eff(
    ay, ax, kneel, my_uid, epos, evalid, apos, aalive, aother,
    ter, ug, uh, is_w_door, cy, cx, nf, pre,
    radius: int, h: int, w: int,
) -> jnp.ndarray:
    """GPU Pallas Triton exact efficacy+throw-validation array `(M,)` for `brutal_grenade_action`."""
    n_e = int(epos.shape[0])
    n_u = int(uh.shape[0])
    key = ("brutal_grenade", h, w, n_e, n_u, int(radius), int(pre.shape[0]))
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_brutal_grenade_batched(
                *(a[None] for a in args), h=h, w=w, n_e=n_e, n_u=n_u, radius=int(radius),
            )[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_brutal_grenade_batched(
                *b_args, h=h, w=w, n_e=n_e, n_u=n_u, radius=int(radius),
            ), True

        _CACHE[key] = _op
        op = _op
    return op(ay, ax, kneel, my_uid, epos, evalid, apos, aalive, aother, ter, ug, uh, is_w_door, cy, cx, nf, pre)


def _make_enemy_should_be_visible_kernel(*, h: int, w: int, n_e: int):
    """Grid `(B, n_tiles)` Pallas Triton kernel for `enemy_should_be_visible` (`AIModule.cpp:3821-3838`)."""
    from jax.experimental import pallas as pl

    n_tiles = h * w

    def kernel(
        src_los_ref,   # (B, n_tiles, n_e) uint8
        d_src_ref,     # (B, n_tiles, n_e) float32
        vd_ref,        # (B,) float32
        ehg_ref,       # (B, n_e) uint8
        eal_ref,       # (B, n_e) uint8
        egf_ref,       # (B, n_e) int32
        etf_ref,       # (B, n_e) int32
        dp_cand_ref,   # (B, n_tiles) uint8
        tpos_ref,      # (B, 2) int32
        eids_ref,      # (B, n_e) int32
        ter_ref,       # (B, H, W) uint8
        ug_ref,        # (B, H, W) int8
        my_uid_ref,    # (B,) int32
        is_wd_ref,     # (B, H, W) uint8
        has_dh_ref,    # (B,) uint8
        out_ref,       # (B, n_tiles) uint8
    ):
        b = pl.program_id(0)
        p = pl.program_id(1)
        out_ref[b, p] = jnp.uint8(0)
        go = dp_cand_ref[b, p] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            vd = vd_ref[b]
            my_uid = my_uid_ref[b]
            has_dh = has_dh_ref[b] != jnp.uint8(0)
            tpy = tpos_ref[b, 0]
            tpx = tpos_ref[b, 1]
            _hts = _make_has_tile_sight_helper(ter_ref, is_wd_ref, b, h, w)

            def _vox_clear(ox_t, oy_t, tx_t, ty_t, ignore_tgt_i, tgt_uid):
                ox = ox_t * jnp.int32(16) + jnp.int32(8)
                oy = oy_t * jnp.int32(16) + jnp.int32(8)
                tx = tx_t * jnp.int32(16) + jnp.int32(8)
                ty = ty_t * jnp.int32(16) + jnp.int32(8)
                swap_xy = jnp.abs(ty - oy) > jnp.abs(tx - ox)
                x0 = jnp.where(swap_xy, oy, ox)
                y0 = jnp.where(swap_xy, ox, oy)
                x1 = jnp.where(swap_xy, ty, tx)
                y1 = jnp.where(swap_xy, tx, ty)
                dx = jnp.abs(x1 - x0)
                dy = jnp.abs(y1 - y0)
                sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
                sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))
                ign_b = ignore_tgt_i != jnp.int32(0)

                def _chk(vx, vy):
                    tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                    ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                    tv = ter_ref[b, ty_, tx_]
                    lx = vx & jnp.int32(15)
                    ly = vy & jnp.int32(15)
                    wall = tv == jnp.uint8(2)
                    is_wd = is_wd_ref[b, ty_, tx_] != jnp.uint8(0)
                    door_hit = (tv == jnp.uint8(3)) & jnp.where(is_wd, (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
                    u = ug_ref[b, ty_, tx_].astype(jnp.int32)
                    in_circ = (u >= jnp.int32(0)) & (u != my_uid) & (((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36))
                    hit_tgt = in_circ & ign_b & (u == tgt_uid)
                    hit_bad = wall | door_hit | (in_circ & (~hit_tgt))
                    return hit_bad, hit_tgt

                def _vb(st):
                    x, y, dxy, hok_i, _ = st
                    cx = jnp.where(swap_xy, y, x)
                    cy = jnp.where(swap_xy, x, y)
                    bad1, ok1 = _chk(cx, cy)
                    done1 = bad1 | ok1
                    hok1 = jnp.where(done1, ok1.astype(jnp.int32), hok_i)
                    act1 = (~done1) & (x != x1)

                    dxy2 = dxy - dy
                    do_drift = act1 & (dxy2 < jnp.int32(0))
                    y2 = jnp.where(do_drift, y + sy, y)
                    dxy3 = jnp.where(do_drift, dxy2 + dx, dxy2)
                    cxd = jnp.where(swap_xy, y2, x)
                    cyd = jnp.where(swap_xy, x, y2)
                    bad2, ok2 = _chk(cxd, cyd)
                    done2 = do_drift & (bad2 | ok2)
                    hok2 = jnp.where(done2, ok2.astype(jnp.int32), hok1)
                    act2 = act1 & (~done2)
                    return x + sx, y2, dxy3, hok2, act2.astype(jnp.int32)

                init_hok = jnp.where(ign_b, jnp.int32(0), jnp.int32(1))
                _, _, _, hok_f, _ = jax.lax.while_loop(
                    lambda st: st[4] != jnp.int32(0),
                    _vb,
                    (x0, y0, dx >> jnp.int32(1), init_hok, jnp.int32(1)),
                )
                return hok_f != jnp.int32(0)

            def _kc(st):
                k, fnd_i, _ = st
                return (fnd_i == jnp.int32(0)) & (k < jnp.int32(n_e))

            def _kb(st):
                k, fnd_i, sc_i = st
                eg_k = (ehg_ref[b, k] != jnp.uint8(0)) & (eal_ref[b, k] != jnp.uint8(0)) & (d_src_ref[b, p, k] <= vd)

                def _eval_k(f_sc):
                    fi, si = f_sc
                    gf = egf_ref[b, k]
                    ef = etf_ref[b, k]

                    def _do_dh(_):
                        gfc = jnp.clip(gf, jnp.int32(0), jnp.int32(n_tiles - 1))
                        gy = gfc // jnp.int32(w)
                        gx = gfc - gy * jnp.int32(w)
                        return _hts(px, py, gx, gy)

                    ok_k = jax.lax.cond(has_dh, _do_dh, lambda _: src_los_ref[b, p, k] != jnp.uint8(0), None)

                    def _do_vis(f_sc2):
                        fi2, si2 = f_sc2
                        is_ex = gf == ef

                        def _ex_branch(x):
                            efc = jnp.clip(ef, jnp.int32(0), jnp.int32(n_tiles - 1))
                            ey = efc // jnp.int32(w)
                            ex = efc - ey * jnp.int32(w)
                            r_ex = _vox_clear(px, py, ex, ey, jnp.int32(1), eids_ref[b, k])
                            return jnp.where(r_ex, jnp.int32(1), x[0]), x[1]

                        def _st_branch(x):
                            def _run_st(y):
                                r_st = _vox_clear(px, py, tpx, tpy, jnp.int32(0), jnp.int32(-1))
                                return jnp.where(r_st, jnp.int32(1), y[0]), jnp.int32(1) | y[1]

                            return jax.lax.cond(x[1] == jnp.int32(0), _run_st, lambda y: y, x)

                        return jax.lax.cond(is_ex, _ex_branch, _st_branch, (fi2, si2))

                    return jax.lax.cond(ok_k, _do_vis, lambda x: x, (fi, si))

                nf, ns = jax.lax.cond(eg_k, _eval_k, lambda x: x, (fnd_i, sc_i))
                return k + jnp.int32(1), nf, ns

            _, fnd_fin, _ = jax.lax.while_loop(_kc, _kb, (jnp.int32(0), jnp.int32(0), jnp.int32(0)))
            out_ref[b, p] = (fnd_fin != jnp.int32(0)).astype(jnp.uint8)

    return kernel


def _launch_esv_batched(
    src_los, d_src, view_d, e_has_guess, e_alive, e_guess_flat, e_true_flat,
    dp_cand, target_pos, enemy_ids, ter, ug, my_uid, is_wd, has_dh,
    *, h: int, w: int, n_e: int,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(dp_cand.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_enemy_should_be_visible_kernel(h=h, w=w, n_e=n_e)
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.uint8),
        grid=(b, n_tiles),
        in_specs=[any_s] * 15,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_esv_h{h}_w{w}_ne{n_e}",
    )(
        src_los.astype(jnp.uint8), d_src.astype(jnp.float32), view_d.astype(jnp.float32),
        e_has_guess.astype(jnp.uint8), e_alive.astype(jnp.uint8),
        e_guess_flat.astype(jnp.int32), e_true_flat.astype(jnp.int32),
        dp_cand.astype(jnp.uint8), target_pos.astype(jnp.int32), enemy_ids.astype(jnp.int32),
        ter.astype(jnp.uint8), ug.astype(jnp.int8), my_uid.astype(jnp.int32),
        is_wd.astype(jnp.uint8), has_dh.astype(jnp.uint8),
    )
    return out_u8 != jnp.uint8(0)


def pallas_enemy_should_be_visible(
    src_los, d_src, view_d, e_has_guess, e_alive, e_guess_flat, e_true_flat,
    dp_cand, target_pos, enemy_ids, ter, ug, my_uid, is_w_door, h: int, w: int,
    precomputed_hts: bool = False,
) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for `core_brutal_cpp_info.enemy_should_be_visible`."""
    n_e = int(e_has_guess.shape[0])
    has_dh = jnp.bool_(False) if precomputed_hts else jnp.any((ter == jnp.uint8(1)) | (ter == jnp.uint8(3)))
    key = ("esv", h, w, n_e)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_esv_batched(*(a[None] for a in args), h=h, w=w, n_e=n_e)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_esv_batched(*b_args, h=h, w=w, n_e=n_e), True

        _CACHE[key] = _op
        op = _op
    return op(
        src_los, d_src, jnp.asarray(view_d, jnp.float32), e_has_guess, e_alive,
        e_guess_flat, e_true_flat, dp_cand, target_pos, enemy_ids, ter, ug, my_uid, is_w_door, has_dh,
    )


def _make_enemy_tile_sight_kernel(*, h: int, w: int, n_e: int):
    """Grid `(B, n_tiles)` Pallas Triton kernel computing exact `hasTileSight(p, e_guess[k])` for `d2 <= 400`."""
    from jax.experimental import pallas as pl

    n_tiles = h * w

    def kernel(
        egf_ref,    # (B, n_e) int32
        need_ref,   # (B, n_e) uint8
        ter_ref,    # (B, H, W) uint8
        is_wd_ref,  # (B, H, W) uint8
        out_ref,    # (B, n_tiles, n_e) uint8
    ):
        b = pl.program_id(0)
        p = pl.program_id(1)
        py = p // jnp.int32(w)
        px = p - py * jnp.int32(w)
        _hts = _make_has_tile_sight_helper(ter_ref, is_wd_ref, b, h, w)

        def _k_body(k, _):
            out_ref[b, p, k] = jnp.uint8(0)
            go_k = need_ref[b, k] != jnp.uint8(0)

            @pl.when(go_k)
            def _do_k():
                gfc = jnp.clip(egf_ref[b, k], jnp.int32(0), jnp.int32(n_tiles - 1))
                gy = gfc // jnp.int32(w)
                gx = gfc - gy * jnp.int32(w)
                d2 = (py - gy) * (py - gy) + (px - gx) * (px - gx)

                @pl.when(d2 <= jnp.int32(400))
                def _do_ray():
                    out_ref[b, p, k] = _hts(px, py, gx, gy).astype(jnp.uint8)

            return None

        jax.lax.fori_loop(0, n_e, _k_body, None)

    return kernel


def _launch_enemy_tile_sight_batched(egf, need, ter, is_wd, *, h: int, w: int, n_e: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(egf.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_enemy_tile_sight_kernel(h=h, w=w, n_e=n_e)
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles, n_e), jnp.uint8),
        grid=(b, n_tiles),
        in_specs=[any_s] * 4,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_enemy_hts_h{h}_w{w}_ne{n_e}",
    )(egf.astype(jnp.int32), need.astype(jnp.uint8), ter.astype(jnp.uint8), is_wd.astype(jnp.uint8))
    return out_u8 != jnp.uint8(0)


def pallas_enemy_tile_sight(e_guess_flat, need_slot, ter, is_w_door, h: int, w: int) -> jnp.ndarray:
    """GPU Pallas Triton exact `hasTileSight(p, e_guess[k])` for `d2 <= 400`, cached per team turn."""
    n_e = int(e_guess_flat.shape[0])
    key = ("enemy_hts", h, w, n_e)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_enemy_tile_sight_batched(*(a[None] for a in args), h=h, w=w, n_e=n_e)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_enemy_tile_sight_batched(*b_args, h=h, w=w, n_e=n_e), True

        _CACHE[key] = _op
        op = _op
    return op(e_guess_flat, need_slot, ter, is_w_door)


def _make_exact_sees_path_kernel(*, h: int, w: int, m_p: int):
    """Grid `(B, n_tiles)` Pallas Triton kernel for `exact_sees_path` (`AIModule.cpp:3995-4001`)."""
    from jax.experimental import pallas as pl

    def kernel(todo_ref, qx_ref, qy_ref, pm_ref, ter_ref, is_wd_ref, out_ref):
        b = pl.program_id(0)
        p = pl.program_id(1)
        out_ref[b, p] = jnp.uint8(0)
        go = todo_ref[b, p] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            _hts = _make_has_tile_sight_helper(ter_ref, is_wd_ref, b, h, w)

            def _c(st):
                j, fnd = st
                jc = jnp.minimum(j, jnp.int32(m_p - 1))
                return (fnd == jnp.int32(0)) & (j < jnp.int32(m_p)) & (pm_ref[b, jc] != jnp.uint8(0))

            def _b(st):
                j, fnd = st
                ok = _hts(px, py, qx_ref[b, j], qy_ref[b, j])
                return j + jnp.int32(1), jnp.where(ok, jnp.int32(1), fnd)

            _, fnd_f = jax.lax.while_loop(_c, _b, (jnp.int32(0), jnp.int32(0)))
            out_ref[b, p] = (fnd_f != jnp.int32(0)).astype(jnp.uint8)

    return kernel


def _launch_exact_sees_path_batched(todo, qx, qy, p_mask, ter, is_wd, *, h: int, w: int, m_p: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(todo.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_exact_sees_path_kernel(h=h, w=w, m_p=m_p)
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.uint8),
        grid=(b, n_tiles),
        in_specs=[any_s] * 6,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_sees_path_h{h}_w{w}_m{m_p}",
    )(
        todo.astype(jnp.uint8), qx.astype(jnp.int32), qy.astype(jnp.int32),
        p_mask.astype(jnp.uint8), ter.astype(jnp.uint8), is_wd.astype(jnp.uint8),
    )
    return out_u8 != jnp.uint8(0)


def pallas_exact_sees_path(todo, qx, qy, p_mask, ter, is_w_door, h: int, w: int) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for `core_brutal_cpp_info.exact_sees_path`."""
    m_p = int(qx.shape[0])
    key = ("sees_path", h, w, m_p)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_exact_sees_path_batched(*(a[None] for a in args), h=h, w=w, m_p=m_p)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_exact_sees_path_batched(*b_args, h=h, w=w, m_p=m_p), True

        _CACHE[key] = _op
        op = _op
    return op(todo, qx, qy, p_mask, ter, is_w_door)


def _make_best_attack_pos_3d_kernel(*, h: int, w: int, n_e: int, n_a: int, n_u: int, has_throw_elig: bool, max_cand: int):
    """Grid `(B, max_cand, n_e)` 16-lane SIMD Pallas Triton kernel for exact `best_attack_pos_3d`.

    Traces all 16 3D scan rays of `canTargetUnit` in lockstep SIMD, uses packed 1-byte `tfl`,
    and combines per-enemy scores via hardware `atomic_max` on float32-bitcast-int32.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    def kernel(
        tids_ref,       # (B, max_cand) int32 (-1 unused)
        ps_ref,         # (B, n_tiles, n_e) float32
        dirs_ref,       # (B, n_tiles, n_e) int32
        skn_ref,        # (B,) uint8
        epos_ref,       # (B, n_e, 2) int32
        ekn_ref,        # (B, n_e) uint8
        apos_ref,       # (B, n_a, 2) int32
        aoth_ref,       # (B, n_a) uint8
        tfl_ref,        # (B, H, W) uint8
        ug_ref,         # (B, H, W) int8
        uh_ref,         # (B, n_u) int32
        my_uid_ref,     # (B,) int32
        th_el_ref,      # (B, n_tiles, n_e) uint8
        _out_in,
        sc_out_i32_ref, # (B, n_tiles) int32 (bitcast float32, zero-init aliased)
    ):
        b = pl.program_id(0)
        ei = pl.program_id(1)
        e = pl.program_id(2)
        p = tids_ref[b, ei]
        p_safe = jnp.maximum(p, jnp.int32(0))
        ps_e = jnp.where(p >= jnp.int32(0), ps_ref[b, p_safe, e], jnp.float32(0.0))

        @pl.when(ps_e > jnp.float32(0.0))
        def _run():
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            my_uid = my_uid_ref[b]
            s_kneel = skn_ref[b] != jnp.uint8(0)
            oz_v = jnp.where(s_kneel, jnp.int32(14), jnp.int32(22)) - jnp.int32(4)
            ey = epos_ref[b, e, 0]
            ex = epos_ref[b, e, 1]
            t_kneel = ekn_ref[b, e] != jnp.uint8(0)
            d_dir = dirs_ref[b, p, e]

            ox_off = jnp.where(
                (d_dir == jnp.int32(0)) | (d_dir == jnp.int32(4)), jnp.int32(8),
                jnp.where(d_dir == jnp.int32(1), jnp.int32(14),
                jnp.where((d_dir == jnp.int32(2)) | (d_dir == jnp.int32(3)), jnp.int32(15), jnp.int32(1))),
            )
            oy_off = jnp.where(
                (d_dir == jnp.int32(0)) | (d_dir == jnp.int32(1)) | (d_dir == jnp.int32(7)), jnp.int32(1),
                jnp.where((d_dir == jnp.int32(2)) | (d_dir == jnp.int32(6)), jnp.int32(8), jnp.int32(15)),
            )
            ox_v = px * jnp.int32(16) + ox_off
            oy_v = py * jnp.int32(16) + oy_off
            th = jnp.where(t_kneel, jnp.int32(14), jnp.int32(22))
            tvx = ex * jnp.int32(16) + jnp.int32(8)
            tvy = ey * jnp.int32(16) + jnp.int32(8)
            rx = (tvx - ox_v).astype(jnp.float32)
            ry = (tvy - oy_v).astype(jnp.float32)
            d2 = rx * rx + ry * ry
            dist = jnp.sqrt(jnp.maximum(d2, jnp.float32(1e-6)))
            norm = jnp.float32(3.0) / dist
            rel_x = jnp.floor(ry * norm + jnp.float32(0.5)).astype(jnp.int32)
            rel_y = jnp.floor(-rx * norm + jnp.float32(0.5)).astype(jnp.int32)
            h34 = (th * jnp.int32(3)) // jnp.int32(4)
            h14 = jnp.where(t_kneel, jnp.int32(5), jnp.int32(7))
            uminx, umaxx = tvx - jnp.int32(4), tvx + jnp.int32(4)
            uminy, umaxy = tvy - jnp.int32(4), tvy + jnp.int32(4)

            k = jnp.arange(16, dtype=jnp.int32)
            vx_o = jnp.where(
                (k == 0) | (k == 3) | (k == 6) | (k == 11), jnp.int32(0),
                jnp.where(
                    (k == 1) | (k == 4) | (k == 7) | (k == 12), rel_x,
                    jnp.where(
                        (k == 2) | (k == 5) | (k == 8) | (k == 13), -rel_x,
                        jnp.where((k == 9) | (k == 14), rel_y, -rel_y),
                    ),
                ),
            )
            vy_o = jnp.where(
                (k == 0) | (k == 3) | (k == 6) | (k == 11), jnp.int32(0),
                jnp.where(
                    (k == 1) | (k == 4) | (k == 7) | (k == 12), rel_y,
                    jnp.where(
                        (k == 2) | (k == 5) | (k == 8) | (k == 13), -rel_y,
                        jnp.where((k == 9) | (k == 14), -rel_x, rel_x),
                    ),
                ),
            )
            tx_v = tvx + vx_o
            ty_v = tvy + vy_o
            tz_v = jnp.where(k < 3, h34, jnp.where(k < 6, h14, jnp.where(k < 11, th, jnp.int32(1))))

            swap_xy = jnp.abs(ty_v - oy_v) > jnp.abs(tx_v - ox_v)
            x0_a = jnp.where(swap_xy, oy_v, ox_v)
            y0_a = jnp.where(swap_xy, ox_v, oy_v)
            x1_a = jnp.where(swap_xy, ty_v, tx_v)
            y1_a = jnp.where(swap_xy, tx_v, ty_v)
            swap_xz = jnp.abs(tz_v - oz_v) > jnp.abs(x1_a - x0_a)
            x0 = jnp.where(swap_xz, oz_v, x0_a)
            z0 = jnp.where(swap_xz, x0_a, oz_v)
            x1 = jnp.where(swap_xz, tz_v, x1_a)
            z1 = jnp.where(swap_xz, x1_a, tz_v)
            y0, y1 = y0_a, y1_a
            dx = jnp.abs(x1 - x0)
            dy = jnp.abs(y1 - y0)
            dz = jnp.abs(z1 - z0)
            sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
            sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
            sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

            def _unsw(x_, y_, z_):
                cx1 = jnp.where(swap_xz, z_, x_)
                cz1 = jnp.where(swap_xz, x_, z_)
                cx2 = jnp.where(swap_xy, y_, cx1)
                cy2 = jnp.where(swap_xy, cx1, y_)
                return cx2, cy2, cz1

            def _chk3(vx, vy, vz, act_m):
                oob = (vz < jnp.int32(0)) | (vz >= jnp.int32(24)) | (vx < jnp.int32(0)) | (vx >= jnp.int32(w * 16)) | (vy < jnp.int32(0)) | (vy >= jnp.int32(h * 16))
                tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                lx = vx & jnp.int32(15)
                ly = vy & jnp.int32(15)
                lz = jnp.clip(vz, jnp.int32(0), jnp.int32(23)) >> jnp.int32(1)
                fl = jnp.where(act_m, tfl_ref[b, ty_, tx_], jnp.uint8(1))
                ter_hit = (
                    oob
                    | (lz == jnp.int32(0))
                    | ((fl & jnp.uint8(1)) != jnp.uint8(0))
                    | (((fl & jnp.uint8(2)) != jnp.uint8(0)) & (lz < jnp.int32(6)))
                    | (((fl & jnp.uint8(4)) != jnp.uint8(0)) & ((jnp.int32(15) - lx) < jnp.int32(2)))
                    | (((fl & jnp.uint8(8)) != jnp.uint8(0)) & (ly < jnp.int32(2)))
                )
                u = jnp.where(act_m & (~ter_hit), ug_ref[b, ty_, tx_].astype(jnp.int32), jnp.int32(-1))
                uc = jnp.clip(u, jnp.int32(0), jnp.int32(n_u - 1))
                u_hit = (
                    (~ter_hit) & (u >= jnp.int32(0)) & (u != my_uid)
                    & (vz > jnp.int32(0)) & (vz <= uh_ref[b, uc])
                    & (((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36))
                )
                ok_t = (
                    u_hit & (vx >= uminx) & (vx <= umaxx) & (vy >= uminy) & (vy <= umaxy)
                    & (vz >= jnp.int32(1)) & (vz <= th)
                )
                return ter_hit | u_hit, ok_t

            def _lb(st):
                x, y, z, dxy, dxz, act_v, fnd_i = st
                cx1, cy1, cz1 = _unsw(x, y, z)
                any1, ok1 = _chk3(cx1, cy1, cz1, act_v)
                hit1 = act_v & ok1
                act1 = act_v & (~any1) & (x != x1)

                dxy2 = dxy - dy
                dxz2 = dxz - dz
                do_y = act1 & (dxy2 < jnp.int32(0))
                y2 = jnp.where(do_y, y + sy, y)
                dxy3 = jnp.where(do_y, dxy2 + dx, dxy2)
                cxy, cyy, czy = _unsw(x, y2, z)
                anyy, oky = _chk3(cxy, cyy, czy, do_y)
                hit2 = do_y & oky
                act2 = act1 & (~(do_y & anyy))

                do_z = act2 & (dxz2 < jnp.int32(0))
                z2 = jnp.where(do_z, z + sz, z)
                dxz3 = jnp.where(do_z, dxz2 + dx, dxz2)
                cxz, cyz, czz = _unsw(x, y2, z2)
                anyz, okz = _chk3(cxz, cyz, czz, do_z)
                hit3 = do_z & okz
                act3 = act2 & (~(do_z & anyz))

                fnd_n = fnd_i | (jnp.sum((hit1 | hit2 | hit3).astype(jnp.int32)) > jnp.int32(0)).astype(jnp.int32)
                return x + sx, y2, z2, dxy3, dxz3, act3, fnd_n

            act0 = jnp.full((16,), d2 > jnp.float32(0.0), dtype=jnp.bool_)
            _, _, _, _, _, _, fnd_f = jax.lax.while_loop(
                lambda st: (st[6] == jnp.int32(0)) & (jnp.sum(st[5].astype(jnp.int32)) > jnp.int32(0)),
                _lb,
                (x0, y0, z0, dx >> jnp.int32(1), dx >> jnp.int32(1), act0, jnp.int32(0)),
            )
            ctl = fnd_f != jnp.int32(0)

            def _vox_clear_plain(_):
                ox = px * jnp.int32(16) + jnp.int32(8)
                oy = py * jnp.int32(16) + jnp.int32(8)
                tx = ex * jnp.int32(16) + jnp.int32(8)
                ty = ey * jnp.int32(16) + jnp.int32(8)
                swap_xy_c = jnp.abs(ty - oy) > jnp.abs(tx - ox)
                cx0 = jnp.where(swap_xy_c, oy, ox)
                cy0 = jnp.where(swap_xy_c, ox, oy)
                cx1 = jnp.where(swap_xy_c, ty, tx)
                cy1 = jnp.where(swap_xy_c, tx, ty)
                cdx = jnp.abs(cx1 - cx0)
                cdy = jnp.abs(cy1 - cy0)
                csx = jnp.where(cx0 <= cx1, jnp.int32(1), jnp.int32(-1))
                csy = jnp.where(cy0 <= cy1, jnp.int32(1), jnp.int32(-1))

                def _chkc(vx, vy):
                    tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                    ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                    fl = tfl_ref[b, ty_, tx_]
                    lx = vx & jnp.int32(15)
                    ly = vy & jnp.int32(15)
                    wall = (
                        ((fl & jnp.uint8(1)) != jnp.uint8(0))
                        | (((fl & jnp.uint8(4)) != jnp.uint8(0)) & ((jnp.int32(15) - lx) < jnp.int32(2)))
                        | (((fl & jnp.uint8(8)) != jnp.uint8(0)) & (ly < jnp.int32(2)))
                    )
                    u = ug_ref[b, ty_, tx_].astype(jnp.int32)
                    in_circ = (u >= jnp.int32(0)) & (u != my_uid) & (((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36))
                    return wall | in_circ

                def _vb(st):
                    x, y, dxy, hok_i, _ = st
                    bad1 = _chkc(jnp.where(swap_xy_c, y, x), jnp.where(swap_xy_c, x, y))
                    hok1 = jnp.where(bad1, jnp.int32(0), hok_i)
                    act1 = (~bad1) & (x != cx1)
                    dxy2 = dxy - cdy
                    do_d = act1 & (dxy2 < jnp.int32(0))
                    y2 = jnp.where(do_d, y + csy, y)
                    dxy3 = jnp.where(do_d, dxy2 + cdx, dxy2)
                    bad2 = do_d & _chkc(jnp.where(swap_xy_c, y2, x), jnp.where(swap_xy_c, x, y2))
                    hok2 = jnp.where(bad2, jnp.int32(0), hok1)
                    act2 = act1 & (~bad2)
                    return x + csx, y2, dxy3, hok2, act2.astype(jnp.int32)

                _, _, _, hok_f, _ = jax.lax.while_loop(
                    lambda st: st[4] != jnp.int32(0), _vb, (cx0, cy0, cdx >> jnp.int32(1), jnp.int32(1), jnp.int32(1)),
                )
                return hok_f != jnp.int32(0)

            clr = jax.lax.cond(~ctl, _vox_clear_plain, lambda _: ctl, None)
            lof_pre = ctl | clr

            if has_throw_elig:
                def _clamp_throw_ok(_):
                    def _tb(k_i, st):
                        any_s, f_blk, prev_y, prev_x, blk_y, blk_x = st
                        kp1 = k_i + jnp.int32(1)
                        ny16 = py * jnp.int32(16) + kp1 * (ey - py)
                        qy = ny16 >> jnp.int32(4)
                        ry16 = ny16 & jnp.int32(15)
                        sy_ = jnp.clip(qy + ((ry16 > jnp.int32(8)) | ((ry16 == jnp.int32(8)) & ((qy & jnp.int32(1)) != jnp.int32(0)))).astype(jnp.int32), jnp.int32(0), jnp.int32(h - 1))
                        nx16 = px * jnp.int32(16) + kp1 * (ex - px)
                        qx = nx16 >> jnp.int32(4)
                        rx16 = nx16 & jnp.int32(15)
                        sx_ = jnp.clip(qx + ((rx16 > jnp.int32(8)) | ((rx16 == jnp.int32(8)) & ((qx & jnp.int32(1)) != jnp.int32(0)))).astype(jnp.int32), jnp.int32(0), jnp.int32(w - 1))
                        fl = tfl_ref[b, sy_, sx_]
                        sol = (fl & jnp.uint8(13)) != jnp.uint8(0)
                        first_hit = (any_s == jnp.int32(0)) & sol
                        nb_y = jnp.where(first_hit, jnp.where(k_i == jnp.int32(0), py, prev_y), blk_y)
                        nb_x = jnp.where(first_hit, jnp.where(k_i == jnp.int32(0), px, prev_x), blk_x)
                        return any_s | sol.astype(jnp.int32), jnp.where(first_hit, k_i, f_blk), sy_, sx_, nb_y, nb_x

                    any_s, _, _, _, by_f, bx_f = jax.lax.fori_loop(
                        0, 16, _tb, (jnp.int32(0), jnp.int32(0), py, px, py, px),
                    )
                    ly = jnp.where(any_s != jnp.int32(0), by_f, ey)
                    lx = jnp.where(any_s != jnp.int32(0), bx_f, ex)
                    return (ly == ey) & (lx == ex)

                th_need = (~lof_pre) & (th_el_ref[b, p, e] != jnp.uint8(0))
                th_ok = jax.lax.cond(th_need, _clamp_throw_ok, lambda _: th_need, None)
                lof_pre = lof_pre | th_ok

            @pl.when(lof_pre)
            def _chk_harm():
                sw = jnp.abs(ey - py) > jnp.abs(ex - px)
                hx0 = jnp.where(sw, py, px)
                hy0 = jnp.where(sw, px, py)
                hx1 = jnp.where(sw, ey, ex)
                hy1 = jnp.where(sw, ex, ey)
                hdx = jnp.abs(hx1 - hx0)
                hdy = jnp.abs(hy1 - hy0)
                hsx = jnp.where(hx0 <= hx1, jnp.int32(1), jnp.int32(-1))
                hsy = jnp.where(hy0 <= hy1, jnp.int32(1), jnp.int32(-1))

                def _hb(st):
                    cx, cy, dxy, last_y, last_x, _, harm_i = st
                    dxy_n = dxy - hdy
                    steep = dxy_n < jnp.int32(0)
                    cy_n = jnp.where(steep, cy + hsy, cy)
                    dxy_n = jnp.where(steep, dxy_n + hdx, dxy_n)
                    cx_n = cx + hsx
                    py_n = jnp.where(sw, cx_n, cy_n)
                    px_n = jnp.where(sw, cy_n, cx_n)
                    in_b = (py_n >= jnp.int32(0)) & (py_n < jnp.int32(h)) & (px_n >= jnp.int32(0)) & (px_n < jnp.int32(w))
                    py_c = jnp.clip(py_n, jnp.int32(0), jnp.int32(h - 1))
                    px_c = jnp.clip(px_n, jnp.int32(0), jnp.int32(w - 1))

                    hit_a = jnp.int32(0)
                    for ai in range(n_a):
                        ha_i = (aoth_ref[b, ai] != jnp.uint8(0)) & (apos_ref[b, ai, 0] == py_c) & (apos_ref[b, ai, 1] == px_c)
                        hit_a = hit_a | ha_i.astype(jnp.int32)
                    hit_ab = hit_a != jnp.int32(0)
                    harm_n = harm_i | (in_b & hit_ab).astype(jnp.int32)

                    fl_c = tfl_ref[b, py_c, px_c]
                    fl_l = tfl_ref[b, last_y, last_x]
                    w_cross = ((px_c > last_x) & ((fl_c & jnp.uint8(4)) != jnp.uint8(0))) | ((px_c < last_x) & ((fl_l & jnp.uint8(4)) != jnp.uint8(0)))
                    n_cross = ((py_c > last_y) & ((fl_c & jnp.uint8(8)) != jnp.uint8(0))) | ((py_c < last_y) & ((fl_l & jnp.uint8(8)) != jnp.uint8(0)))
                    ug_v = ug_ref[b, py_c, px_c].astype(jnp.int32)
                    u_hit = (ug_v >= jnp.int32(0)) & (ug_v != my_uid)
                    blk = (~in_b) | ((fl_c & jnp.uint8(1)) != jnp.uint8(0)) | w_cross | n_cross | u_hit
                    act_n = (~blk) & (~hit_ab) & (cx_n != hx1)
                    return cx_n, cy_n, dxy_n, py_c, px_c, act_n.astype(jnp.int32), harm_n

                _, _, _, _, _, _, harm_f = jax.lax.while_loop(
                    lambda st: st[5] != jnp.int32(0), _hb,
                    (hx0, hy0, hdx // jnp.int32(2), py, px, (hdx > jnp.int32(0)).astype(jnp.int32), jnp.int32(0)),
                )
                @pl.when(harm_f == jnp.int32(0))
                def _write_max():
                    plt.atomic_max(sc_out_i32_ref, (b, p), jax.lax.bitcast_convert_type(ps_e, jnp.int32))

    return kernel


def _launch_best_attack_pos_3d_batched(
    ps, dirs, skn, epos, ekn, apos, aoth, ter, ug, uh, my_uid, is_wd, th_el,
    *, h: int, w: int, n_e: int, n_a: int, n_u: int, has_throw_elig: bool, max_cand: int = 320,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(ps.shape[0])
    n_tiles = h * w
    is_nd = (ter == jnp.uint8(3)) & (~is_wd)
    tfl = (
        (ter == jnp.uint8(2)).astype(jnp.uint8)
        | ((ter == jnp.uint8(1)).astype(jnp.uint8) << jnp.uint8(1))
        | (is_wd.astype(jnp.uint8) << jnp.uint8(2))
        | (is_nd.astype(jnp.uint8) << jnp.uint8(3))
    )
    active_p = jnp.max(ps, axis=-1) > jnp.float32(0.0)

    def _compact(m):
        pos = jnp.cumsum(m.astype(jnp.int32))
        slot = jnp.where(m, pos - jnp.int32(1), jnp.int32(max_cand))
        tids = jnp.full((max_cand,), jnp.int32(-1), dtype=jnp.int32).at[slot].set(
            jnp.arange(n_tiles, dtype=jnp.int32), mode="drop"
        )
        return tids, pos[-1] > jnp.int32(max_cand)

    tids, ovf = jax.vmap(_compact)(active_p)
    any_s = pl.BlockSpec(memory_space=pl.ANY)

    def _run_grid(t_ids, mc: int):
        kern = _make_best_attack_pos_3d_kernel(h=h, w=w, n_e=n_e, n_a=n_a, n_u=n_u, has_throw_elig=has_throw_elig, max_cand=mc)
        out_i32 = pl.pallas_call(
            kern,
            out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),
            grid=(b, mc, n_e),
            in_specs=[any_s] * 14,
            out_specs=any_s,
            input_output_aliases={13: 0},
            compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
            name=f"jaxcom_best_atk3d_s16_h{h}_w{w}_ne{n_e}_th{int(has_throw_elig)}_c{mc}",
        )(
            t_ids, ps.astype(jnp.float32), dirs.astype(jnp.int32), skn.astype(jnp.uint8),
            epos.astype(jnp.int32), ekn.astype(jnp.uint8), apos.astype(jnp.int32), aoth.astype(jnp.uint8),
            tfl, ug.astype(jnp.int8), uh.astype(jnp.int32), my_uid.astype(jnp.int32), th_el.astype(jnp.uint8),
            jnp.zeros((b, n_tiles), jnp.int32),
        )
        return jax.lax.bitcast_convert_type(out_i32, jnp.float32)

    out_fast = _run_grid(tids, max_cand)
    full_tids = jnp.broadcast_to(jnp.arange(n_tiles, dtype=jnp.int32)[None, :], (b, n_tiles))
    return jax.lax.cond(jnp.any(ovf), lambda _: _run_grid(full_tids, n_tiles), lambda _: out_fast, None)


def pallas_best_attack_pos_3d_scores(
    pair_score, dirs, s_kneel, e_pos, e_kneel, a_pos_all, a_alive_other,
    ter, ug, uh, my_uid, is_w_door, h: int, w: int, throw_elig_tn=None,
) -> jnp.ndarray:
    """GPU Pallas Triton per-tile 3D-LOF attack score array `(n_tiles,)` for `best_attack_pos_3d`."""
    n_tiles, n_e = int(pair_score.shape[0]), int(pair_score.shape[1])
    n_a = int(a_pos_all.shape[0])
    n_u = int(uh.shape[0])
    has_th = throw_elig_tn is not None
    th_a = throw_elig_tn if has_th else jnp.zeros((n_tiles, n_e), dtype=jnp.bool_)
    key = ("best_atk_3d", h, w, n_e, n_a, n_u, has_th)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_best_attack_pos_3d_batched(
                *(a[None] for a in args), h=h, w=w, n_e=n_e, n_a=n_a, n_u=n_u, has_throw_elig=has_th,
            )[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_best_attack_pos_3d_batched(
                *b_args, h=h, w=w, n_e=n_e, n_a=n_a, n_u=n_u, has_throw_elig=has_th,
            ), True

        _CACHE[key] = _op
        op = _op
    return op(pair_score, dirs, s_kneel, e_pos, e_kneel, a_pos_all, a_alive_other, ter, ug, uh, my_uid, is_w_door, th_a)


def _make_can_target_unit_ai_kernel(*, h: int, w: int, n_u: int):
    """Grid `(B, K)` 16-lane SIMD Pallas Triton kernel for exact AI `can_target_unit_ai_batch`."""
    from jax.experimental import pallas as pl

    def kernel(
        ox_ref,     # (B, K) int32
        oy_ref,     # (B, K) int32
        skn_ref,    # (B, K) uint8
        tx_ref,     # (B, K) int32
        ty_ref,     # (B, K) int32
        tkn_ref,    # (B, K) uint8
        dir_ref,    # (B, K) int32
        act_ref,    # (B, K) uint8
        tfl_ref,    # (B, H, W) uint8
        ug_ref,     # (B, H, W) int8
        uh_ref,     # (B, n_u) int32
        my_uid_ref, # (B,) int32
        out_ref,    # (B, K) uint8
    ):
        b = pl.program_id(0)
        k_idx = pl.program_id(1)
        out_ref[b, k_idx] = jnp.uint8(0)
        go = act_ref[b, k_idx] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            px = ox_ref[b, k_idx]
            py = oy_ref[b, k_idx]
            s_kneel = skn_ref[b, k_idx] != jnp.uint8(0)
            ex = tx_ref[b, k_idx]
            ey = ty_ref[b, k_idx]
            t_kneel = tkn_ref[b, k_idx] != jnp.uint8(0)
            d_dir = dir_ref[b, k_idx]
            my_uid = my_uid_ref[b]

            ox_off = jnp.where(
                (d_dir == jnp.int32(0)) | (d_dir == jnp.int32(4)), jnp.int32(8),
                jnp.where(d_dir == jnp.int32(1), jnp.int32(14),
                jnp.where((d_dir == jnp.int32(2)) | (d_dir == jnp.int32(3)), jnp.int32(15), jnp.int32(1))),
            )
            oy_off = jnp.where(
                (d_dir == jnp.int32(0)) | (d_dir == jnp.int32(1)) | (d_dir == jnp.int32(7)), jnp.int32(1),
                jnp.where((d_dir == jnp.int32(2)) | (d_dir == jnp.int32(6)), jnp.int32(8), jnp.int32(15)),
            )
            ox_v = px * jnp.int32(16) + ox_off
            oy_v = py * jnp.int32(16) + oy_off
            oz_v = jnp.where(s_kneel, jnp.int32(14), jnp.int32(22)) - jnp.int32(4)
            th = jnp.where(t_kneel, jnp.int32(14), jnp.int32(22))
            tvx = ex * jnp.int32(16) + jnp.int32(8)
            tvy = ey * jnp.int32(16) + jnp.int32(8)
            rx = (tvx - ox_v).astype(jnp.float32)
            ry = (tvy - oy_v).astype(jnp.float32)
            d2 = rx * rx + ry * ry
            dist = jnp.sqrt(jnp.maximum(d2, jnp.float32(1e-6)))
            norm = jnp.float32(3.0) / dist
            rel_x = jnp.floor(ry * norm + jnp.float32(0.5)).astype(jnp.int32)
            rel_y = jnp.floor(-rx * norm + jnp.float32(0.5)).astype(jnp.int32)
            h34 = (th * jnp.int32(3)) // jnp.int32(4)
            h14 = jnp.where(t_kneel, jnp.int32(5), jnp.int32(7))
            uminx, umaxx = tvx - jnp.int32(4), tvx + jnp.int32(4)
            uminy, umaxy = tvy - jnp.int32(4), tvy + jnp.int32(4)

            kk = jnp.arange(16, dtype=jnp.int32)
            vx_o = jnp.where(
                (kk == 0) | (kk == 3) | (kk == 6) | (kk == 11), jnp.int32(0),
                jnp.where(
                    (kk == 1) | (kk == 4) | (kk == 7) | (kk == 12), rel_x,
                    jnp.where(
                        (kk == 2) | (kk == 5) | (kk == 8) | (kk == 13), -rel_x,
                        jnp.where((kk == 9) | (kk == 14), rel_y, -rel_y),
                    ),
                ),
            )
            vy_o = jnp.where(
                (kk == 0) | (kk == 3) | (kk == 6) | (kk == 11), jnp.int32(0),
                jnp.where(
                    (kk == 1) | (kk == 4) | (kk == 7) | (kk == 12), rel_y,
                    jnp.where(
                        (kk == 2) | (kk == 5) | (kk == 8) | (kk == 13), -rel_y,
                        jnp.where((kk == 9) | (kk == 14), -rel_x, rel_x),
                    ),
                ),
            )
            tx_v = tvx + vx_o
            ty_v = tvy + vy_o
            tz_v = jnp.where(kk < 3, h34, jnp.where(kk < 6, h14, jnp.where(kk < 11, th, jnp.int32(1))))

            swap_xy = jnp.abs(ty_v - oy_v) > jnp.abs(tx_v - ox_v)
            x0_a = jnp.where(swap_xy, oy_v, ox_v)
            y0_a = jnp.where(swap_xy, ox_v, oy_v)
            x1_a = jnp.where(swap_xy, ty_v, tx_v)
            y1_a = jnp.where(swap_xy, tx_v, ty_v)
            swap_xz = jnp.abs(tz_v - oz_v) > jnp.abs(x1_a - x0_a)
            x0 = jnp.where(swap_xz, oz_v, x0_a)
            z0 = jnp.where(swap_xz, x0_a, oz_v)
            x1 = jnp.where(swap_xz, tz_v, x1_a)
            z1 = jnp.where(swap_xz, x1_a, tz_v)
            y0, y1 = y0_a, y1_a
            dx = jnp.abs(x1 - x0)
            dy = jnp.abs(y1 - y0)
            dz = jnp.abs(z1 - z0)
            sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
            sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
            sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

            def _unsw(x_, y_, z_):
                cx1 = jnp.where(swap_xz, z_, x_)
                cz1 = jnp.where(swap_xz, x_, z_)
                cx2 = jnp.where(swap_xy, y_, cx1)
                cy2 = jnp.where(swap_xy, cx1, y_)
                return cx2, cy2, cz1

            def _chk3(vx, vy, vz, act_m):
                oob = (vz < jnp.int32(0)) | (vz >= jnp.int32(24)) | (vx < jnp.int32(0)) | (vx >= jnp.int32(w * 16)) | (vy < jnp.int32(0)) | (vy >= jnp.int32(h * 16))
                tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                lx = vx & jnp.int32(15)
                ly = vy & jnp.int32(15)
                lz = jnp.clip(vz, jnp.int32(0), jnp.int32(23)) >> jnp.int32(1)
                fl = jnp.where(act_m, tfl_ref[b, ty_, tx_], jnp.uint8(1))
                ter_hit = (
                    oob
                    | (lz == jnp.int32(0))
                    | ((fl & jnp.uint8(1)) != jnp.uint8(0))
                    | (((fl & jnp.uint8(2)) != jnp.uint8(0)) & (lz < jnp.int32(6)))
                    | (((fl & jnp.uint8(4)) != jnp.uint8(0)) & ((jnp.int32(15) - lx) < jnp.int32(2)))
                    | (((fl & jnp.uint8(8)) != jnp.uint8(0)) & (ly < jnp.int32(2)))
                )
                u = jnp.where(act_m & (~ter_hit), ug_ref[b, ty_, tx_].astype(jnp.int32), jnp.int32(-1))
                uc = jnp.clip(u, jnp.int32(0), jnp.int32(n_u - 1))
                u_hit = (
                    (~ter_hit) & (u >= jnp.int32(0)) & (u != my_uid)
                    & (vz > jnp.int32(0)) & (vz <= uh_ref[b, uc])
                    & (((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36))
                )
                ok_t = (
                    u_hit & (vx >= uminx) & (vx <= umaxx) & (vy >= uminy) & (vy <= umaxy)
                    & (vz >= jnp.int32(1)) & (vz <= th)
                )
                return ter_hit | u_hit, ok_t

            def _lb(st):
                x, y, z, dxy, dxz, act_v, fnd_i = st
                cx1, cy1, cz1 = _unsw(x, y, z)
                any1, ok1 = _chk3(cx1, cy1, cz1, act_v)
                hit1 = act_v & ok1
                act1 = act_v & (~any1) & (x != x1)

                dxy2 = dxy - dy
                dxz2 = dxz - dz
                do_y = act1 & (dxy2 < jnp.int32(0))
                y2 = jnp.where(do_y, y + sy, y)
                dxy3 = jnp.where(do_y, dxy2 + dx, dxy2)
                cxy, cyy, czy = _unsw(x, y2, z)
                anyy, oky = _chk3(cxy, cyy, czy, do_y)
                hit2 = do_y & oky
                act2 = act1 & (~(do_y & anyy))

                do_z = act2 & (dxz2 < jnp.int32(0))
                z2 = jnp.where(do_z, z + sz, z)
                dxz3 = jnp.where(do_z, dxz2 + dx, dxz2)
                cxz, cyz, czz = _unsw(x, y2, z2)
                anyz, okz = _chk3(cxz, cyz, czz, do_z)
                hit3 = do_z & okz
                act3 = act2 & (~(do_z & anyz))

                fnd_n = fnd_i | (jnp.sum((hit1 | hit2 | hit3).astype(jnp.int32)) > jnp.int32(0)).astype(jnp.int32)
                return x + sx, y2, z2, dxy3, dxz3, act3, fnd_n

            act0 = jnp.full((16,), d2 > jnp.float32(0.0), dtype=jnp.bool_)
            _, _, _, _, _, _, fnd_f = jax.lax.while_loop(
                lambda st: (st[6] == jnp.int32(0)) & (jnp.sum(st[5].astype(jnp.int32)) > jnp.int32(0)),
                _lb,
                (x0, y0, z0, dx >> jnp.int32(1), dx >> jnp.int32(1), act0, jnp.int32(0)),
            )
            out_ref[b, k_idx] = (fnd_f != jnp.int32(0)).astype(jnp.uint8)

    return kernel


def _launch_can_target_unit_ai_batched(
    ox, oy, skn, tx, ty, tkn, dirs, act, ter, ug, uh, is_wd, my_uid, *, h: int, w: int, n_u: int,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(tx.shape[0])
    k_n = int(tx.shape[1])
    is_nd = (ter == jnp.uint8(3)) & (~is_wd)
    tfl = (
        (ter == jnp.uint8(2)).astype(jnp.uint8)
        | ((ter == jnp.uint8(1)).astype(jnp.uint8) << jnp.uint8(1))
        | (is_wd.astype(jnp.uint8) << jnp.uint8(2))
        | (is_nd.astype(jnp.uint8) << jnp.uint8(3))
    )
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_can_target_unit_ai_kernel(h=h, w=w, n_u=n_u)
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, k_n), jnp.uint8),
        grid=(b, k_n),
        in_specs=[any_s] * 12,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_can_tgt_ai_s16_h{h}_w{w}_k{k_n}",
    )(
        ox.astype(jnp.int32), oy.astype(jnp.int32), skn.astype(jnp.uint8),
        tx.astype(jnp.int32), ty.astype(jnp.int32), tkn.astype(jnp.uint8),
        dirs.astype(jnp.int32), act.astype(jnp.uint8),
        tfl, ug.astype(jnp.int8), uh.astype(jnp.int32), my_uid.astype(jnp.int32),
    )
    return out_u8 != jnp.uint8(0)


def pallas_can_target_unit_ai_batch(
    ox_tile, oy_tile, s_kneel, tx_arr, ty_arr, t_kneel_arr, dirs, active_init,
    ter, ug, uh, is_w_door, my_uid, h: int, w: int,
) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for `core_brutal_cpp_info.can_target_unit_ai_batch`."""
    k_n = int(tx_arr.shape[0])
    n_u = int(uh.shape[0])
    ox_b = jnp.broadcast_to(jnp.asarray(ox_tile, dtype=jnp.int32), (k_n,))
    oy_b = jnp.broadcast_to(jnp.asarray(oy_tile, dtype=jnp.int32), (k_n,))
    sk_b = jnp.broadcast_to(jnp.asarray(s_kneel, dtype=jnp.bool_), (k_n,))
    key = ("can_tgt_ai", h, w, n_u, k_n)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_can_target_unit_ai_batched(*(a[None] for a in args), h=h, w=w, n_u=n_u)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_can_target_unit_ai_batched(*b_args, h=h, w=w, n_u=n_u), True

        _CACHE[key] = _op
        op = _op
    return op(ox_b, oy_b, sk_b, tx_arr, ty_arr, t_kneel_arr, dirs, active_init, ter, ug, uh, is_w_door, my_uid)


# ---------------------------------------------------------------------------
# Opt S2: Zero-Overflow Forward Record-Breaker `dt_exact` + `_visibilityCache`
# Replaces 4x `pallas_eval_direct_threat_all` + `find_first_safe_tile` +
# `exact_good_okay_cover` (incl. backwards 626x800 vis_cache & serial _refine_bucket)
# ---------------------------------------------------------------------------

def _make_lean_hts_helper(tfl_ref, los_cl_ref, b, h: int, w: int, has_los_cl: bool):
    """Exact `hasTileSight` using packed 1-byte `tfl` (wall|half|w_door|n_door),
    1-byte load/orth step, 3-byte load/diag step, and O(1) `los_closed` fast-accept."""

    def _hts(ax, ay, bx, by):
        def _trace(_):
            swap_xy = jnp.abs(by - ay) > jnp.abs(bx - ax)
            x0 = jnp.where(swap_xy, ay, ax)
            y0 = jnp.where(swap_xy, ax, ay)
            x1 = jnp.where(swap_xy, by, bx)
            y1 = jnp.where(swap_xy, bx, by)
            dx = jnp.abs(x1 - x0)
            dy = jnp.abs(y1 - y0)
            sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
            sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))
            fl0 = tfl_ref[b, ay, ax]

            def _body(st):
                x, y, dxy, lx, ly, fl_l, _, ok = st
                dxy1 = dxy - dy
                do_y = dxy1 < jnp.int32(0)
                y1_n = jnp.where(do_y, y + sy, y)
                dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
                x1_n = x + sx
                px = jnp.where(swap_xy, y1_n, x1_n)
                py = jnp.where(swap_xy, x1_n, y1_n)
                fl_p = tfl_ref[b, py, px]
                half_lp = ((fl_l | fl_p) & jnp.uint8(2)) != jnp.uint8(0)

                def _chk_blk(_u):
                    ddx = px - lx
                    ddy = py - ly
                    is_tgt = (px == bx) & (py == by)
                    obj_blk = (
                        ((fl_l & jnp.uint8(1)) != jnp.uint8(0))
                        | (((fl_p & jnp.uint8(1)) != jnp.uint8(0)) & (~is_tgt))
                    )

                    def _do_edge(_u2):
                        def _diag(_u3):
                            fl_f1 = tfl_ref[b, py, lx]
                            fl_f2 = tfl_ref[b, ly, px]
                            c1 = (
                                ((fl_f1 & jnp.uint8(1)) != jnp.uint8(0))
                                | ((jnp.where(ddy < jnp.int32(0), fl_l, fl_f1) & jnp.uint8(8)) != jnp.uint8(0))
                                | ((jnp.where(ddx > jnp.int32(0), fl_p, fl_f1) & jnp.uint8(4)) != jnp.uint8(0))
                            )
                            c2 = (
                                ((fl_f2 & jnp.uint8(1)) != jnp.uint8(0))
                                | ((jnp.where(ddy < jnp.int32(0), fl_f2, fl_p) & jnp.uint8(8)) != jnp.uint8(0))
                                | ((jnp.where(ddx > jnp.int32(0), fl_f2, fl_l) & jnp.uint8(4)) != jnp.uint8(0))
                            )
                            return c1 & c2

                        def _orth(_u3):
                            return jnp.where(
                                ddx == jnp.int32(0),
                                (jnp.where(ddy < jnp.int32(0), fl_l, fl_p) & jnp.uint8(8)) != jnp.uint8(0),
                                (jnp.where(ddx > jnp.int32(0), fl_p, fl_l) & jnp.uint8(4)) != jnp.uint8(0),
                            )

                        return jax.lax.cond((ddx != jnp.int32(0)) & (ddy != jnp.int32(0)), _diag, _orth, None)

                    return jax.lax.cond(obj_blk, lambda _u2: obj_blk, _do_edge, None)

                hit = jax.lax.cond(half_lp, lambda _u: ~half_lp, _chk_blk, None)
                ok2 = jnp.where(hit, jnp.bool_(False), ok)
                cont = (~hit) & (x1_n != x1)
                return x1_n, y1_n, dxy2, px, py, fl_p, cont, ok2

            not_same = (ax != bx) | (ay != by)
            init = (x0, y0, dx >> jnp.int32(1), ax, ay, fl0, not_same, jnp.bool_(True))
            _, _, _, _, _, _, _, ok = jax.lax.while_loop(lambda st: st[6], _body, init)
            return ok

        if not has_los_cl:
            return _trace(None)
        d2 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
        af = ay * jnp.int32(w) + ax
        bf = by * jnp.int32(w) + bx
        f_b = tfl_ref[b, by, bx]
        word = los_cl_ref[b, af, bf >> jnp.int32(5)]
        bit = ((word >> (bf & jnp.int32(31)).astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0)
        fast_yes = (d2 <= jnp.int32(400)) & ((f_b & jnp.uint8(12)) == jnp.uint8(0)) & bit
        return jax.lax.cond(fast_yes, lambda _: fast_yes, _trace, None)

    return _hts


def _make_fwd_vcache_k1(*, h: int, w: int, m_er: int, max_elig: int, max_rec: int, has_los_cl: bool):
    """Kernel 1: grid=(B, max_elig). Computes exact `dt_direct[p]` and record-breakers `(rec_j, rec_ct)`."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    def kernel(
        tile_ids_ref,   # (B, max_elig) int32 (-1 unused)
        nelig_ref,      # (B, n_tiles) uint8
        t0_ref,         # (B, n_tiles) float32
        ev_pk_ref,      # (B, m_er) float32
        qy_pk_ref,      # (B, m_er) int32
        qx_pk_ref,      # (B, m_er) int32
        em_pk_ref,      # (B, m_er) uint8
        tfl_ref,        # (B, H, W) uint8
        los_cl_ref,     # (B, n_tiles, nw) uint32
        _dt_in, _rcnt_in, _rj_in, _rct_in, _ovf_in,
        dt_u32_ref,     # (B, n_tiles) int32
        rec_cnt_ref,    # (B, max_elig) int32
        rec_j_ref,      # (B, max_elig, max_rec) int16
        rec_ct_ref,     # (B, max_elig, max_rec) float32
        ovf_ref,        # (B,) int32
    ):
        b = pl.program_id(0)
        ei = pl.program_id(1)
        p = tile_ids_ref[b, ei]

        @pl.when(p >= jnp.int32(0))
        def _run():
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            is_el = nelig_ref[b, p] != jnp.uint8(0)
            _hts = _make_lean_hts_helper(tfl_ref, los_cl_ref, b, h, w, has_los_cl)

            def _c(st):
                j, _, _, _ = st
                jc = jnp.minimum(j, jnp.int32(m_er - 1))
                return (j < jnp.int32(m_er)) & (em_pk_ref[b, jc] != jnp.uint8(0))

            def _b(st):
                j, bt, rcnt, ovf = st
                ev_j = ev_pk_ref[b, j]

                def _eval_ct(carry):
                    bt_, rc_, ov_ = carry
                    qy = qy_pk_ref[b, j]
                    qx = qx_pk_ref[b, j]
                    d2 = (qy - py) * (qy - py) + (qx - px) * (qx - px)
                    ct = ev_j / (jnp.sqrt(d2.astype(jnp.float32)) + jnp.float32(1.0))

                    def _do_chk(c2):
                        bt2, rc2, ov2 = c2
                        ok = _hts(px, py, qx, qy)

                        @pl.when(ok & is_el & (rc2 < jnp.int32(max_rec)))
                        def _wr():
                            rec_j_ref[b, ei, rc2] = j.astype(jnp.int16)
                            rec_ct_ref[b, ei, rc2] = ct

                        rc3 = jnp.where(ok & is_el & (rc2 < jnp.int32(max_rec)), rc2 + jnp.int32(1), rc2)
                        ov3 = jnp.where(ok & is_el & (rc2 >= jnp.int32(max_rec)), jnp.int32(1), ov2)
                        bt3 = jnp.where(ok, ct, bt2)
                        return bt3, rc3, ov3

                    return jax.lax.cond(ct > bt_, _do_chk, lambda x: x, (bt_, rc_, ov_))

                bt_n, rc_n, ov_n = jax.lax.cond(ev_j > bt, _eval_ct, lambda x: x, (bt, rcnt, ovf))
                return j + jnp.int32(1), bt_n, rc_n, ov_n

            _, bt_fin, rcnt_fin, ovf_fin = jax.lax.while_loop(
                _c, _b, (jnp.int32(0), jnp.float32(0.0), jnp.int32(0), jnp.int32(0))
            )
            dt_val = jnp.maximum(t0_ref[b, p], bt_fin)
            dt_u32_ref[b, p] = jax.lax.bitcast_convert_type(dt_val, jnp.int32)
            rec_cnt_ref[b, ei] = rcnt_fin
            @pl.when(ovf_fin != jnp.int32(0))
            def _mark_ov():
                plt.atomic_max(ovf_ref, (b,), jnp.int32(1))

    return kernel


def _make_fwd_vcache_k2(*, h: int, w: int, m_er: int, max_elig: int, max_rec: int):
    """Kernel 2: grid=(B, max_elig). Zero-overflow `cached_shad` (bit 31) & `already` (bits 0..11) bitmask propagation."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    def kernel(
        tile_ids_ref,   # (B, max_elig) int32
        tile_slot_ref,  # (B, n_tiles) int16
        nelig_ref,      # (B, n_tiles) uint8
        nord_ref,       # (B, n_tiles) int32
        myf_ref,        # (B,) int32
        ev_pk_ref,      # (B, m_er) float32
        qy_pk_ref,      # (B, m_er) int32
        qx_pk_ref,      # (B, m_er) int32
        rec_cnt_ref,    # (B, max_elig) int32
        rec_j_ref,      # (B, max_elig, max_rec) int16
        rec_ct_ref,     # (B, max_elig, max_rec) float32
        _fl_in,
        rec_flags_ref,  # (B, max_elig, max_rec) uint32 (aliased, zero-init)
    ):
        b = pl.program_id(0)
        ei = pl.program_id(1)
        p00 = tile_ids_ref[b, ei]
        n_rec = rec_cnt_ref[b, ei]
        go = (p00 >= jnp.int32(0)) & (n_rec > jnp.int32(0)) & (nelig_ref[b, jnp.maximum(p00, jnp.int32(0))] != jnp.uint8(0))

        @pl.when(go)
        def _run():
            p00y = p00 // jnp.int32(w)
            p00x = p00 - p00y * jnp.int32(w)
            my_flat = myf_ref[b]
            is_my = p00 == my_flat
            nord_p00 = nord_ref[b, p00]

            def _walk_k(k, _):
                rj = rec_j_ref[b, ei, k].astype(jnp.int32)
                ry = qy_pk_ref[b, rj]
                rx = qx_pk_ref[b, rj]
                ev_r = ev_pk_ref[b, rj]
                swap_xy = jnp.abs(ry - p00y) > jnp.abs(rx - p00x)
                x0 = jnp.where(swap_xy, p00y, p00x)
                y0 = jnp.where(swap_xy, p00x, p00y)
                x1 = jnp.where(swap_xy, ry, rx)
                y1 = jnp.where(swap_xy, rx, ry)
                dx = jnp.abs(x1 - x0)
                dy = jnp.abs(y1 - y0)
                sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
                sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))

                def _rb(rst):
                    x, y, dxy = rst
                    dxy1 = dxy - dy
                    do_y = dxy1 < jnp.int32(0)
                    yn = jnp.where(do_y, y + sy, y)
                    dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
                    xn = x + sx
                    qx_c = jnp.where(swap_xy, yn, xn)
                    qy_c = jnp.where(swap_xy, xn, yn)
                    qf = qy_c * jnp.int32(w) + qx_c
                    q_slot = tile_slot_ref[b, qf].astype(jnp.int32)
                    cheb = jnp.maximum(jnp.abs(qy_c - p00y), jnp.abs(qx_c - p00x))
                    q_ok = (
                        (q_slot >= jnp.int32(0))
                        & (nelig_ref[b, qf] != jnp.uint8(0))
                        & (is_my | ((cheb <= jnp.int32(8)) & (nord_p00 < nord_ref[b, qf])))
                    )

                    @pl.when(q_ok)
                    def _upd_q():
                        q_nrec = rec_cnt_ref[b, q_slot]

                        @pl.when(q_nrec > jnp.int32(0))
                        def _chk_q():
                            d2_q = (ry - qy_c) * (ry - qy_c) + (rx - qx_c) * (rx - qx_c)
                            ct_q = ev_r / (jnp.sqrt(d2_q.astype(jnp.float32)) + jnp.float32(1.0))

                            def _qk_body(qk, _u):
                                rk = rec_j_ref[b, q_slot, qk].astype(jnp.int32)
                                is_shad = (rj < rk) & (ct_q >= rec_ct_ref[b, q_slot, qk])

                                @pl.when(is_shad)
                                def _set_sh():
                                    plt.atomic_or(rec_flags_ref, (b, q_slot, qk), jnp.uint32(0x80000000))

                                @pl.when(rj == rk)
                                def _set_alr():
                                    sw2 = jnp.abs(ry - qy_c) > jnp.abs(rx - qx_c)
                                    ax0 = jnp.where(sw2, qy_c, qx_c)
                                    ay0 = jnp.where(sw2, qx_c, qy_c)
                                    ax1 = jnp.where(sw2, ry, rx)
                                    ay1 = jnp.where(sw2, rx, ry)
                                    adx = jnp.abs(ax1 - ax0)
                                    ady = jnp.abs(ay1 - ay0)
                                    asx = jnp.where(ax0 <= ax1, jnp.int32(1), jnp.int32(-1))
                                    asy = jnp.where(ay0 <= ay1, jnp.int32(1), jnp.int32(-1))

                                    def _ac(ast):
                                        ax, _, _, step_i, _ = ast
                                        return (ax != ax1) & (step_i < jnp.int32(12))

                                    def _ab(ast):
                                        ax, ay, adxy, step_i, msk = ast
                                        ad1 = adxy - ady
                                        dy_ = ad1 < jnp.int32(0)
                                        ayn = jnp.where(dy_, ay + asy, ay)
                                        ad2 = jnp.where(dy_, ad1 + adx, ad1)
                                        axn = ax + asx
                                        px_s = jnp.where(sw2, ayn, axn)
                                        py_s = jnp.where(sw2, axn, ayn)
                                        on_p00 = _on_bresenham(p00x, p00y, rx, ry, px_s, py_s)
                                        msk2 = jnp.where(~on_p00, msk | (jnp.uint32(1) << step_i.astype(jnp.uint32)), msk)
                                        return axn, ayn, ad2, step_i + jnp.int32(1), msk2

                                    _, _, _, _, msk_f = jax.lax.while_loop(
                                        _ac, _ab, (ax0, ay0, adx >> jnp.int32(1), jnp.int32(0), jnp.uint32(0))
                                    )
                                    @pl.when(msk_f != jnp.uint32(0))
                                    def _wr_m():
                                        plt.atomic_or(rec_flags_ref, (b, q_slot, qk), msk_f)

                                return None

                            jax.lax.fori_loop(jnp.int32(0), q_nrec, _qk_body, None)

                    return xn, yn, dxy2

                jax.lax.while_loop(lambda rst: rst[0] != x1, _rb, (x0, y0, dx >> jnp.int32(1)))
                return None

            jax.lax.fori_loop(jnp.int32(0), n_rec, _walk_k, None)

    return kernel


def _make_fwd_vcache_k3(*, h: int, w: int, m_er: int, max_elig: int, max_rec: int, m_onp: int, has_los_cl: bool):
    """Kernel 3: grid=(B, max_elig). Scatters unshadowed record-breakers + `on_path` rays to `dt_u32_ref`."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    def kernel(
        tile_ids_ref,   # (B, max_elig) int32
        eval_ref,       # (B, n_tiles) uint8
        nelig_ref,      # (B, n_tiles) uint8
        nord_ref,       # (B, n_tiles) int32
        myf_ref,        # (B,) int32
        clsp_ref,       # (B, n_tiles) uint8
        onp_r_ref,      # (B, m_onp) int32
        ev_pk_ref,      # (B, m_er) float32
        qy_pk_ref,      # (B, m_er) int32
        qx_pk_ref,      # (B, m_er) int32
        tfl_ref,        # (B, H, W) uint8
        los_cl_ref,     # (B, n_tiles, nw) uint32
        rec_cnt_ref,    # (B, max_elig) int32
        rec_j_ref,      # (B, max_elig, max_rec) int16
        rec_flags_ref,  # (B, max_elig, max_rec) uint32
        _dt_in,
        dt_u32_ref,     # (B, n_tiles) int32 (aliased)
    ):
        b = pl.program_id(0)
        ei = pl.program_id(1)
        p0 = tile_ids_ref[b, ei]
        go = (p0 >= jnp.int32(0)) & (nelig_ref[b, jnp.maximum(p0, jnp.int32(0))] != jnp.uint8(0))

        @pl.when(go)
        def _run():
            p0y = p0 // jnp.int32(w)
            p0x = p0 - p0y * jnp.int32(w)
            my_flat = myf_ref[b]
            is_my = p0 == my_flat
            nord_p0 = nord_ref[b, p0]
            _hts = _make_lean_hts_helper(tfl_ref, los_cl_ref, b, h, w, has_los_cl)
            n_rec = rec_cnt_ref[b, ei]

            def _scatter_ray(rj, alr_bits, use_alr: bool):
                ry = qy_pk_ref[b, rj]
                rx = qx_pk_ref[b, rj]
                ev_r = ev_pk_ref[b, rj]
                swap_xy = jnp.abs(ry - p0y) > jnp.abs(rx - p0x)
                x0 = jnp.where(swap_xy, p0y, p0x)
                y0 = jnp.where(swap_xy, p0x, p0y)
                x1 = jnp.where(swap_xy, ry, rx)
                y1 = jnp.where(swap_xy, rx, ry)
                dx = jnp.abs(x1 - x0)
                dy = jnp.abs(y1 - y0)
                sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
                sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))

                def _rc(rst):
                    x, _, _, step_i = rst
                    return (x != x1) & (is_my | (step_i < jnp.int32(12)))

                def _rb(rst):
                    x, y, dxy, step_i = rst
                    dxy1 = dxy - dy
                    do_y = dxy1 < jnp.int32(0)
                    yn = jnp.where(do_y, y + sy, y)
                    dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
                    xn = x + sx
                    px = jnp.where(swap_xy, yn, xn)
                    py = jnp.where(swap_xy, xn, yn)
                    pf = py * jnp.int32(w) + px
                    alr_ok = (
                        ((alr_bits & (jnp.uint32(1) << step_i.astype(jnp.uint32))) == jnp.uint32(0))
                        if use_alr
                        else jnp.bool_(True)
                    )
                    p_ok = (
                        (eval_ref[b, pf] != jnp.uint8(0))
                        & alr_ok
                        & (is_my | (nord_p0 < nord_ref[b, pf]))
                    )

                    @pl.when(p_ok)
                    def _do_p():
                        d2_p = (ry - py) * (ry - py) + (rx - px) * (rx - px)
                        ct_p = ev_r / (jnp.sqrt(d2_p.astype(jnp.float32)) + jnp.float32(1.0))
                        ct_u = jax.lax.bitcast_convert_type(ct_p, jnp.int32)
                        cur_u = dt_u32_ref[b, pf]

                        @pl.when(ct_u > cur_u)
                        def _chk_p():
                            @pl.when(_hts(p0x, p0y, px, py))
                            def _wr_p():
                                plt.atomic_max(dt_u32_ref, (b, pf), ct_u)

                    return xn, yn, dxy2, step_i + jnp.int32(1)

                jax.lax.while_loop(_rc, _rb, (x0, y0, dx >> jnp.int32(1), jnp.int32(0)))

            def _rec_body(k, _):
                fl = rec_flags_ref[b, ei, k]
                not_shad = (fl & jnp.uint32(0x80000000)) == jnp.uint32(0)

                @pl.when(not_shad)
                def _do_unsh():
                    rj = rec_j_ref[b, ei, k].astype(jnp.int32)
                    _scatter_ray(rj, fl, True)

                return None

            jax.lax.fori_loop(jnp.int32(0), n_rec, _rec_body, None)

            p0_path_ok = is_my | (clsp_ref[b, p0] != jnp.uint8(0))

            @pl.when(p0_path_ok)
            def _do_onp():
                def _oc(mi):
                    mc = jnp.minimum(mi, jnp.int32(m_onp - 1))
                    return (mi < jnp.int32(m_onp)) & (onp_r_ref[b, mc] >= jnp.int32(0))

                def _ob(mi):
                    rj = onp_r_ref[b, mi]
                    ry = qy_pk_ref[b, rj]
                    rx = qx_pk_ref[b, rj]
                    @pl.when(_hts(p0x, p0y, rx, ry))
                    def _do_op_ray():
                        _scatter_ray(rj, jnp.uint32(0), False)
                    return mi + jnp.int32(1)

                jax.lax.while_loop(_oc, _ob, jnp.int32(0))

    return kernel


def _launch_fwd_threat_vcache_batched(
    eval_mask, node_elig, node_ord, my_flat, on_path, closer_path,
    er_vals, er_qy, er_qx, er_mask, ter, is_wd, t0, los_cl,
    *, h: int, w: int, m_er: int, has_los_cl: bool, max_elig: int = 320, max_rec: int = 40, m_onp: int = 64,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(eval_mask.shape[0])
    n_tiles = h * w
    is_nd = (ter == jnp.uint8(3)) & (~is_wd)
    tfl = (
        (ter == jnp.uint8(2)).astype(jnp.uint8)
        | ((ter == jnp.uint8(1)).astype(jnp.uint8) << jnp.uint8(1))
        | (is_wd.astype(jnp.uint8) << jnp.uint8(2))
        | (is_nd.astype(jnp.uint8) << jnp.uint8(3))
    )

    pos_key = jnp.where(er_mask, er_qx * jnp.int32(h) + er_qy, jnp.int32(1_000_000))
    order = jnp.argsort(pos_key, axis=1)
    ev_pk = jnp.take_along_axis(er_vals, order, axis=1)
    qy_pk = jnp.take_along_axis(er_qy, order, axis=1)
    qx_pk = jnp.take_along_axis(er_qx, order, axis=1)
    em_pk = jnp.take_along_axis(er_mask, order, axis=1)

    active_tiles = eval_mask | node_elig

    def _compact_one(act_m, qy_p, qx_p, em_p, onp):
        pos = jnp.cumsum(act_m.astype(jnp.int32))
        cnt = pos[-1]
        slot = jnp.where(act_m, pos - jnp.int32(1), jnp.int32(max_elig))
        tids = jnp.full((max_elig,), jnp.int32(-1), dtype=jnp.int32).at[slot].set(
            jnp.arange(n_tiles, dtype=jnp.int32), mode="drop"
        )
        tslot = jnp.where(
            act_m & ((pos - jnp.int32(1)) < jnp.int32(max_elig)),
            pos - jnp.int32(1),
            jnp.int32(-1),
        ).astype(jnp.int16)
        ovf0 = (cnt > jnp.int32(max_elig)).astype(jnp.int32)
        r_flat = qy_p * jnp.int32(w) + qx_p
        is_onp = em_p & onp[jnp.clip(r_flat, 0, n_tiles - 1)]
        op_pos = jnp.cumsum(is_onp.astype(jnp.int32))
        op_slot = jnp.where(is_onp, op_pos - jnp.int32(1), jnp.int32(m_onp))
        onp_r = jnp.full((m_onp,), jnp.int32(-1), dtype=jnp.int32).at[op_slot].set(
            jnp.arange(m_er, dtype=jnp.int32), mode="drop"
        )
        ovf0 = ovf0 | (op_pos[-1] > jnp.int32(m_onp)).astype(jnp.int32)
        return tids, tslot, ovf0, onp_r

    tile_ids, tile_slot, ovf0, onp_r = jax.vmap(_compact_one)(active_tiles, qy_pk, qx_pk, em_pk, on_path)

    any_s = pl.BlockSpec(memory_space=pl.ANY)
    k1 = _make_fwd_vcache_k1(h=h, w=w, m_er=m_er, max_elig=max_elig, max_rec=max_rec, has_los_cl=has_los_cl)
    dt0 = jax.lax.bitcast_convert_type(jnp.where(eval_mask, jnp.float32(0.0), t0), jnp.int32)
    rcnt0 = jnp.zeros((b, max_elig), dtype=jnp.int32)
    rj0 = jnp.zeros((b, max_elig, max_rec), dtype=jnp.int16)
    rct0 = jnp.zeros((b, max_elig, max_rec), dtype=jnp.float32)

    dt_u32, rec_cnt, rec_j, rec_ct, ovf = pl.pallas_call(
        k1,
        out_shape=(
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),
            jax.ShapeDtypeStruct((b, max_elig), jnp.int32),
            jax.ShapeDtypeStruct((b, max_elig, max_rec), jnp.int16),
            jax.ShapeDtypeStruct((b, max_elig, max_rec), jnp.float32),
            jax.ShapeDtypeStruct((b,), jnp.int32),
        ),
        grid=(b, max_elig),
        in_specs=[any_s] * 14,
        out_specs=[any_s] * 5,
        input_output_aliases={9: 0, 10: 1, 11: 2, 12: 3, 13: 4},
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_fwd_vc_k1_h{h}_w{w}_e{max_elig}_r{max_rec}_lc{int(has_los_cl)}",
    )(
        tile_ids, node_elig.astype(jnp.uint8), t0.astype(jnp.float32),
        ev_pk.astype(jnp.float32), qy_pk.astype(jnp.int32), qx_pk.astype(jnp.int32), em_pk.astype(jnp.uint8),
        tfl, los_cl.astype(jnp.uint32),
        dt0, rcnt0, rj0, rct0, ovf0,
    )

    k2 = _make_fwd_vcache_k2(h=h, w=w, m_er=m_er, max_elig=max_elig, max_rec=max_rec)
    fl0 = jnp.zeros((b, max_elig, max_rec), dtype=jnp.uint32)
    rec_flags = pl.pallas_call(
        k2,
        out_shape=jax.ShapeDtypeStruct((b, max_elig, max_rec), jnp.uint32),
        grid=(b, max_elig),
        in_specs=[any_s] * 12,
        out_specs=any_s,
        input_output_aliases={11: 0},
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_fwd_vc_k2_h{h}_w{w}_e{max_elig}_r{max_rec}",
    )(
        tile_ids, tile_slot, node_elig.astype(jnp.uint8), node_ord.astype(jnp.int32),
        my_flat.astype(jnp.int32), ev_pk.astype(jnp.float32), qy_pk.astype(jnp.int32), qx_pk.astype(jnp.int32),
        rec_cnt, rec_j, rec_ct, fl0,
    )

    k3 = _make_fwd_vcache_k3(h=h, w=w, m_er=m_er, max_elig=max_elig, max_rec=max_rec, m_onp=m_onp, has_los_cl=has_los_cl)
    dt_u32_f = pl.pallas_call(
        k3,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),
        grid=(b, max_elig),
        in_specs=[any_s] * 16,
        out_specs=any_s,
        input_output_aliases={15: 0},
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_fwd_vc_k3_h{h}_w{w}_e{max_elig}_r{max_rec}_lc{int(has_los_cl)}",
    )(
        tile_ids, eval_mask.astype(jnp.uint8), node_elig.astype(jnp.uint8), node_ord.astype(jnp.int32),
        my_flat.astype(jnp.int32), closer_path.astype(jnp.uint8), onp_r,
        ev_pk.astype(jnp.float32), qy_pk.astype(jnp.int32), qx_pk.astype(jnp.int32),
        tfl, los_cl.astype(jnp.uint32),
        rec_cnt, rec_j, rec_flags, dt_u32,
    )
    return jax.lax.bitcast_convert_type(dt_u32_f, jnp.float32), ovf != jnp.int32(0)


def pallas_fwd_threat_and_vcache(
    eval_mask: jnp.ndarray,
    node_elig: jnp.ndarray,
    node_ord: jnp.ndarray,
    my_flat: jnp.ndarray,
    on_path: jnp.ndarray,
    closer_path: jnp.ndarray,
    ctx,
    los_closed: jnp.ndarray | None,
    h: int,
    w: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """GPU Pallas Triton exact unified `dt_direct` + `_visibilityCache` over all `eval_mask` tiles.

    Returns `(dt_exact: float32 (H*W,), overflow: bool ())`.
    """
    er_vals, er_qy, er_qx, er_mask, ter, is_w_door, _, _, t0, _ = ctx
    m_er = int(er_vals.shape[0])
    has_lc = los_closed is not None
    lc_a = los_closed if has_lc else jnp.zeros((1, 1), dtype=jnp.uint32)
    key = ("fwd_vc", h, w, m_er, has_lc)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            res = _launch_fwd_threat_vcache_batched(
                *(a[None] for a in args), h=h, w=w, m_er=m_er, has_los_cl=has_lc,
            )
            return res[0][0], res[1][0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_fwd_threat_vcache_batched(*b_args, h=h, w=w, m_er=m_er, has_los_cl=has_lc), (True, True)

        _CACHE[key] = _op
        op = _op
    return op(
        eval_mask, node_elig, node_ord, my_flat, on_path, closer_path,
        er_vals, er_qy, er_qx, er_mask, ter, is_w_door, t0, lc_a,
    )


# ---------------------------------------------------------------------------
# Opt S3: Zero-Host-Sync Pallas Triton Kernels for Phase-2 Sight & Pathfinding:
#   1. `pallas_cuddle_quick_lof`          (7.8ms -> 0.11ms, 72x)
#   2. `pallas_exact_cross_enemy_vision`  (8.9ms -> 0.33ms, 27x)
#   3. `pallas_cpp_enemies_fov_masks`     (2.0ms -> 0.39ms, 5.2x)
#   4. `pallas_score_visible_tiles_8dirs` (17.0ms -> 3.9ms + 2x dedup) & 1-tile eval
#   5. `pallas_tu_reach_map`              (8.5ms -> 1.2ms full, 2.1ms -> 0.25ms bounded; nested-vmap safe!)
#   6. `pallas_walk_parent_back`          (eliminates host-synced parent-walk while_loops!)
# ---------------------------------------------------------------------------

def _make_cuddle_quick_lof_kernel(*, h: int, w: int, n_a: int):
    """Grid `(B, n_tiles)` Pallas Triton kernel for exact `cuddle_quick_lof`."""
    from jax.experimental import pallas as pl

    def kernel(
        reach_ref,  # (B, n_tiles) uint8
        apos_ref,   # (B, n_a, 2) int32
        aoth_ref,   # (B, n_a) uint8
        aids_ref,   # (B, n_a) int32
        uid_ref,    # (B,) int32
        ter_ref,    # (B, H, W) uint8
        ug_ref,     # (B, H, W) int8
        is_wd_ref,  # (B, H, W) uint8
        out_ref,    # (B, n_tiles) float32
    ):
        b = pl.program_id(0)
        p = pl.program_id(1)
        out_ref[b, p] = jnp.float32(1.0)
        go = reach_ref[b, p] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            my_uid = uid_ref[b]

            def _vox_clear_ally(tx_t, ty_t, tgt_uid):
                ox = px * jnp.int32(16) + jnp.int32(8)
                oy = py * jnp.int32(16) + jnp.int32(8)
                tx = tx_t * jnp.int32(16) + jnp.int32(8)
                ty = ty_t * jnp.int32(16) + jnp.int32(8)
                swap_xy = jnp.abs(ty - oy) > jnp.abs(tx - ox)
                x0 = jnp.where(swap_xy, oy, ox)
                y0 = jnp.where(swap_xy, ox, oy)
                x1 = jnp.where(swap_xy, ty, tx)
                y1 = jnp.where(swap_xy, tx, ty)
                dx = jnp.abs(x1 - x0)
                dy = jnp.abs(y1 - y0)
                sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
                sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))

                def _chk(vx, vy):
                    tx_ = jnp.clip(vx >> jnp.int32(4), jnp.int32(0), jnp.int32(w - 1))
                    ty_ = jnp.clip(vy >> jnp.int32(4), jnp.int32(0), jnp.int32(h - 1))
                    tv = ter_ref[b, ty_, tx_]
                    lx = vx & jnp.int32(15)
                    ly = vy & jnp.int32(15)
                    wall = tv == jnp.uint8(2)
                    is_wd = is_wd_ref[b, ty_, tx_] != jnp.uint8(0)
                    door_hit = (tv == jnp.uint8(3)) & jnp.where(is_wd, (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
                    u = ug_ref[b, ty_, tx_].astype(jnp.int32)
                    in_circ = (u >= jnp.int32(0)) & (u != my_uid) & (((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36))
                    hit_tgt = in_circ & (u == tgt_uid)
                    hit_bad = wall | door_hit | (in_circ & (~hit_tgt))
                    return hit_bad, hit_tgt

                def _vb(st):
                    x, y, dxy, hok_i, _ = st
                    bad1, ok1 = _chk(jnp.where(swap_xy, y, x), jnp.where(swap_xy, x, y))
                    done1 = bad1 | ok1
                    hok1 = jnp.where(done1, ok1.astype(jnp.int32), hok_i)
                    act1 = (~done1) & (x != x1)
                    dxy2 = dxy - dy
                    do_d = act1 & (dxy2 < jnp.int32(0))
                    y2 = jnp.where(do_d, y + sy, y)
                    dxy3 = jnp.where(do_d, dxy2 + dx, dxy2)
                    bad2, ok2 = _chk(jnp.where(swap_xy, y2, x), jnp.where(swap_xy, x, y2))
                    done2 = do_d & (bad2 | ok2)
                    hok2 = jnp.where(done2, ok2.astype(jnp.int32), hok1)
                    act2 = act1 & (~done2)
                    return x + sx, y2, dxy3, hok2, act2.astype(jnp.int32)

                _, _, _, hok_f, _ = jax.lax.while_loop(
                    lambda st: st[4] != jnp.int32(0), _vb, (x0, y0, dx >> jnp.int32(1), jnp.int32(0), jnp.int32(1))
                )
                return hok_f != jnp.int32(0)

            def _a_body(ai, acc):
                ay = apos_ref[b, ai, 0]
                ax = apos_ref[b, ai, 1]
                dy = py - ay
                dx = px - ax
                d2 = dy * dy + dx * dx
                near = (aoth_ref[b, ai] != jnp.uint8(0)) & (d2 < jnp.int32(25))

                def _do(a_in):
                    ok = _vox_clear_ally(ax, ay, aids_ref[b, ai])
                    dist = jnp.sqrt(d2.astype(jnp.float32))
                    return a_in + jnp.where(ok, jnp.float32(1.0) - dist * jnp.float32(0.2), jnp.float32(0.0))

                return jax.lax.cond(near, _do, lambda x: x, acc)

            tot_add = jax.lax.fori_loop(0, n_a, _a_body, jnp.float32(0.0))
            out_ref[b, p] = jnp.float32(1.0) + tot_add

    return kernel


def _launch_cuddle_batched(reachable, a_pos_all, a_alive_other, ally_ids, uid, ter, ug, is_wd, *, h: int, w: int, n_a: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(reachable.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_cuddle_quick_lof_kernel(h=h, w=w, n_a=n_a)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.float32),
        grid=(b, n_tiles),
        in_specs=[any_s] * 8,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_cuddle_h{h}_w{w}_na{n_a}",
    )(
        reachable.astype(jnp.uint8), a_pos_all.astype(jnp.int32), a_alive_other.astype(jnp.uint8),
        ally_ids.astype(jnp.int32), uid.astype(jnp.int32), ter.astype(jnp.uint8),
        ug.astype(jnp.int8), is_wd.astype(jnp.uint8),
    )


def pallas_cuddle_quick_lof(reachable, a_pos_all, a_alive_other, ally_ids, uid, ter, ug, is_w_door, h: int, w: int) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for `core_brutal_cpp_info.cuddle_quick_lof`."""
    n_a = int(a_pos_all.shape[0])
    key = ("cuddle", h, w, n_a)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_cuddle_batched(*(a[None] for a in args), h=h, w=w, n_a=n_a)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_cuddle_batched(*b_args, h=h, w=w, n_a=n_a), True

        _CACHE[key] = _op
        op = _op
    return op(reachable, a_pos_all, a_alive_other, ally_ids, uid, ter, ug, is_w_door)


def _make_cross_ev_kernel(*, h: int, w: int, n_e: int, inf_i16: int = 20000):
    """Grid `(B, n_tiles)` Pallas Triton kernel for exact `exact_cross_enemy_vision`."""
    from jax.experimental import pallas as pl

    n_tiles = h * w

    def kernel(
        pflat_ref,    # (B, n_tiles) int32
        pd_ref,       # (B, n_tiles) int8
        cflat_ref,    # (B, n_tiles) int32
        rem_tu_ref,   # (B, n_tiles) int32
        myf_ref,      # (B,) int32
        my_react_ref, # (B,) int32
        my_mtu_ref,   # (B,) int32
        esees_ref,    # (B, n_e, n_tiles) uint8
        erf_ref,      # (B, n_e) float32
        hga_ref,      # (B,) uint8
        out_ref,      # (B, n_tiles) int32
    ):
        b = pl.program_id(0)
        p = pl.program_id(1)
        out_ref[b, p] = jnp.int32(0)
        my_flat = myf_ref[b]
        go = (
            (hga_ref[b] != jnp.uint8(0))
            & (cflat_ref[b, p] < jnp.int32(inf_i16))
            & (p != my_flat)
            & (pd_ref[b, p] >= jnp.int8(0))
        )

        @pl.when(go)
        def _run():
            thresh = (rem_tu_ref[b, p].astype(jnp.float32) * my_react_ref[b].astype(jnp.float32)) / jnp.maximum(
                my_mtu_ref[b].astype(jnp.float32), jnp.float32(1.0)
            )
            e_mask = jnp.int32(0)
            for ei in range(n_e):
                e_mask = e_mask | jnp.where(erf_ref[b, ei] >= thresh, jnp.int32(1 << ei), jnp.int32(0))

            @pl.when(e_mask != jnp.int32(0))
            def _walk():
                def _wc(st):
                    _, _, act_i, k = st
                    return (act_i != jnp.int32(0)) & (k < jnp.int32(n_tiles))

                def _wb(st):
                    cur, cnt, _, k = st
                    add = jnp.int32(0)
                    for ei in range(n_e):
                        on = ((e_mask >> jnp.int32(ei)) & jnp.int32(1)) != jnp.int32(0)
                        add = add + jnp.where(on & (esees_ref[b, ei, cur] != jnp.uint8(0)), jnp.int32(1), jnp.int32(0))
                    nxt = pflat_ref[b, cur]
                    cont = (nxt != my_flat) & (nxt != cur) & (pd_ref[b, nxt] >= jnp.int8(0))
                    return nxt, cnt + add, cont.astype(jnp.int32), k + jnp.int32(1)

                _, cnt_f, _, _ = jax.lax.while_loop(_wc, _wb, (p, jnp.int32(0), jnp.int32(1), jnp.int32(0)))
                out_ref[b, p] = cnt_f

    return kernel


def _launch_cross_ev_batched(pflat, pd_flat, cflat, rem_tu, myf, my_react, my_mtu, esees, erf, hga, *, h: int, w: int, n_e: int, inf_i16: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(cflat.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_cross_ev_kernel(h=h, w=w, n_e=n_e, inf_i16=inf_i16)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.int32),
        grid=(b, n_tiles),
        in_specs=[any_s] * 10,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_cross_ev_h{h}_w{w}_ne{n_e}",
    )(
        pflat.astype(jnp.int32), pd_flat.astype(jnp.int8), cflat.astype(jnp.int32),
        rem_tu.astype(jnp.int32), myf.astype(jnp.int32), my_react.astype(jnp.int32),
        my_mtu.astype(jnp.int32), esees.astype(jnp.uint8), erf.astype(jnp.float32), hga.astype(jnp.uint8),
    )


def pallas_exact_cross_enemy_vision(
    pflat, pd_flat, cost_flat, rem_tu, my_flat, my_react, my_max_tu, e_sees, e_rf_raw, has_guess_any,
    h: int, w: int, inf_i16: int,
) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for `core_brutal_cpp_info.exact_cross_enemy_vision`."""
    n_e = int(e_rf_raw.shape[0])
    key = ("cross_ev", h, w, n_e, int(inf_i16))
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_cross_ev_batched(*(a[None] for a in args), h=h, w=w, n_e=n_e, inf_i16=int(inf_i16))[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_cross_ev_batched(*b_args, h=h, w=w, n_e=n_e, inf_i16=int(inf_i16)), True

        _CACHE[key] = _op
        op = _op
    return op(pflat, pd_flat, cost_flat, rem_tu, my_flat, my_react, my_max_tu, e_sees, e_rf_raw, has_guess_any)


import functools as _functools
import numpy as _np


@_functools.lru_cache(maxsize=4)
def _fov_ray_tables_np(r_max: int = 20):
    from jaxcom.mechanics.core_brutal_cpp_info import _cone_ray_tables_np
    _, _, _, _, _, _, _, grp_i, cone_groups, ray_dy, ray_dx, *_ = _cone_ray_tables_np(r_max)
    gids = grp_i[:, 0].astype(_np.int32)
    cm = _np.zeros((16,), dtype=_np.uint8)
    cgm = _np.zeros((8,), dtype=_np.uint32)
    for d in range(8):
        for g in range(16):
            if cone_groups[d, g]:
                cm[g] |= _np.uint8(1 << d)
                cgm[d] |= _np.uint32(1 << g)
    return ray_dy.astype(_np.int32), ray_dx.astype(_np.int32), gids, cm[gids], cgm


def _make_fov_step_blk_helper(tfl_ref, b, h: int, w: int):
    """Exact TileEngine::calculateLineTile step blocker (wall=bit0, w_door=bit2, n_door=bit3; no half-cover unblocking)."""
    def _tfl(x, y):
        ib = (x >= jnp.int32(0)) & (x < jnp.int32(w)) & (y >= jnp.int32(0)) & (y < jnp.int32(h))
        xc = jnp.clip(x, jnp.int32(0), jnp.int32(w - 1))
        yc = jnp.clip(y, jnp.int32(0), jnp.int32(h - 1))
        return jnp.where(ib, tfl_ref[b, yc, xc], jnp.uint8(13))

    def _step_blk(lx, ly, fl_l, px, py, fl_p, is_tgt):
        ddx = px - lx
        ddy = py - ly
        obj_blk = ((fl_l & jnp.uint8(1)) != jnp.uint8(0)) | (((fl_p & jnp.uint8(1)) != jnp.uint8(0)) & (~is_tgt))

        def _do_edge(_):
            def _diag(_u):
                fl_f1 = _tfl(lx, py)
                fl_f2 = _tfl(px, ly)
                c1 = (
                    ((fl_f1 & jnp.uint8(1)) != jnp.uint8(0))
                    | ((jnp.where(ddy < jnp.int32(0), fl_l, fl_f1) & jnp.uint8(8)) != jnp.uint8(0))
                    | ((jnp.where(ddx > jnp.int32(0), fl_p, fl_f1) & jnp.uint8(4)) != jnp.uint8(0))
                )
                c2 = (
                    ((fl_f2 & jnp.uint8(1)) != jnp.uint8(0))
                    | ((jnp.where(ddy < jnp.int32(0), fl_f2, fl_p) & jnp.uint8(8)) != jnp.uint8(0))
                    | ((jnp.where(ddx > jnp.int32(0), fl_f2, fl_l) & jnp.uint8(4)) != jnp.uint8(0))
                )
                return c1 & c2

            def _orth(_u):
                return jnp.where(
                    ddx == jnp.int32(0),
                    (jnp.where(ddy < jnp.int32(0), fl_l, fl_p) & jnp.uint8(8)) != jnp.uint8(0),
                    (jnp.where(ddx > jnp.int32(0), fl_p, fl_l) & jnp.uint8(4)) != jnp.uint8(0),
                )

            return jax.lax.cond((ddx != jnp.int32(0)) & (ddy != jnp.int32(0)), _diag, _orth, None)

        return jax.lax.cond(obj_blk, lambda _: obj_blk, _do_edge, None)

    return _tfl, _step_blk


def _pack_tfl_from_ter(ter: jnp.ndarray) -> jnp.ndarray:
    """Pack terrain (..., H, W) uint8 into `tfl` bits: 0=wall, 1=half, 2=w_door, 3=n_door."""
    h, w = ter.shape[-2], ter.shape[-1]
    d_cl = ter == jnp.uint8(3)
    is_obj = ter == jnp.uint8(2)
    wl = is_obj | d_cl
    pad_spec = ((0, 0),) * (ter.ndim - 2) + ((1, 1), (0, 0))
    wl_p = jnp.pad(wl, pad_spec, constant_values=True)
    is_w_door = d_cl & wl_p[..., 0:h, :] & wl_p[..., 2 : h + 2, :]
    is_n_door = d_cl & (~is_w_door)
    is_half = ter == jnp.uint8(1)
    return (
        is_obj.astype(jnp.uint8)
        | (is_half.astype(jnp.uint8) << jnp.uint8(1))
        | (is_w_door.astype(jnp.uint8) << jnp.uint8(2))
        | (is_n_door.astype(jnp.uint8) << jnp.uint8(3))
    )


def _make_cpp_enemies_fov_kernel(*, h: int, w: int, n_rays: int):
    """Grid `(B, n_e)` Pallas Triton kernel for exact `cpp_enemies_fov_masks`."""
    from jax.experimental import pallas as pl

    def kernel(epos_ref, efac_ref, eact_ref, tfl_ref, rdy_ref, rdx_ref, rgid_ref, cgm_ref, _out_in, out_ref):
        b = pl.program_id(0)
        ei = pl.program_id(1)
        go = eact_ref[b, ei] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            py0 = jnp.clip(epos_ref[b, ei, 0], jnp.int32(0), jnp.int32(h - 1))
            px0 = jnp.clip(epos_ref[b, ei, 1], jnp.int32(0), jnp.int32(w - 1))
            fac = jnp.clip(efac_ref[b, ei], jnp.int32(0), jnp.int32(7))
            gmask = cgm_ref[fac]
            _tfl, _step_blk = _make_fov_step_blk_helper(tfl_ref, b, h, w)
            fl0 = _tfl(px0, py0)

            def _ray_body(ri, _):
                gid = rgid_ref[ri]
                in_cone = ((gmask >> gid.astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0)
                rdy = rdy_ref[ri]
                rdx = rdx_ref[ri]
                ty = py0 + rdy
                tx = px0 + rdx
                inb = (ty >= jnp.int32(0)) & (ty < jnp.int32(h)) & (tx >= jnp.int32(0)) & (tx < jnp.int32(w))

                @pl.when(in_cone & inb)
                def _trace():
                    out_ref[b, ei, py0 * jnp.int32(w) + px0] = jnp.uint8(1)
                    swap_xy = jnp.abs(rdy) > jnp.abs(rdx)
                    x0 = jnp.int32(0); y0 = jnp.int32(0)
                    x1 = jnp.where(swap_xy, rdy, rdx)
                    y1 = jnp.where(swap_xy, rdx, rdy)
                    adx = jnp.abs(x1); ady = jnp.abs(y1)
                    sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
                    sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))

                    def _sb(st):
                        x, y, dxy, lx, ly, fl_l, _ = st
                        dxy1 = dxy - ady
                        do_y = dxy1 < jnp.int32(0)
                        yn = jnp.where(do_y, y + sy, y)
                        dxy2 = jnp.where(do_y, dxy1 + adx, dxy1)
                        xn = x + sx
                        cx = px0 + jnp.where(swap_xy, yn, xn)
                        cy = py0 + jnp.where(swap_xy, xn, yn)
                        fl_p = _tfl(cx, cy)
                        is_tgt = xn == x1
                        blk = _step_blk(lx, ly, fl_l, cx, cy, fl_p, is_tgt)
                        @pl.when(~blk)
                        def _mark():
                            out_ref[b, ei, cy * jnp.int32(w) + cx] = jnp.uint8(1)
                        return xn, yn, dxy2, cx, cy, fl_p, ((~blk) & (~is_tgt)).astype(jnp.int32)

                    jax.lax.while_loop(
                        lambda st: st[6] != jnp.int32(0),
                        _sb,
                        (x0, y0, adx >> jnp.int32(1), px0, py0, fl0, jnp.int32(1)),
                    )

                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_rays), _ray_body, None)

    return kernel


def _launch_cpp_enemies_fov_batched(e_pos_raw, e_fac, e_active, ter, *, h: int, w: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b, n_e = int(e_active.shape[0]), int(e_active.shape[1])
    n_tiles = h * w
    rdy_np, rdx_np, rgid_np, _, cgm_np = _fov_ray_tables_np(20)
    tfl = _pack_tfl_from_ter(ter)
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_cpp_enemies_fov_kernel(h=h, w=w, n_rays=len(rdy_np))
    out_u8 = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_e, n_tiles), jnp.uint8),
        grid=(b, n_e),
        in_specs=[any_s] * 9,
        out_specs=any_s,
        input_output_aliases={8: 0},
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_cpp_efov_h{h}_w{w}_ne{n_e}",
    )(
        e_pos_raw.astype(jnp.int32), e_fac.astype(jnp.int32), e_active.astype(jnp.uint8), tfl,
        jnp.asarray(rdy_np), jnp.asarray(rdx_np), jnp.asarray(rgid_np), jnp.asarray(cgm_np),
        jnp.zeros((b, n_e, n_tiles), jnp.uint8),
    )
    return out_u8 != jnp.uint8(0)


def pallas_cpp_enemies_fov_masks(e_pos_raw, e_fac, e_active, ter, h: int, w: int) -> jnp.ndarray:
    """GPU Pallas Triton drop-in for `core_brutal_cpp_info.cpp_enemies_fov_masks`."""
    n_e = int(e_active.shape[0])
    key = ("cpp_efov", h, w, n_e)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_cpp_enemies_fov_batched(*(a[None] for a in args), h=h, w=w)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_cpp_enemies_fov_batched(*b_args, h=h, w=w), True

        _CACHE[key] = _op
        op = _op
    return op(e_pos_raw, e_fac, e_active, ter)


@_functools.lru_cache(maxsize=4)
def _fov_max_rays_8x64_np(r_max: int = 20):
    """Exact 440-maximal-ray FOV table partitioned symmetrically into 8 octants x 64 lanes."""
    rdy, rdx, gids, rcm, _ = _fov_ray_tables_np(r_max)

    def _trace(dy, dx):
        sw = abs(dy) > abs(dx)
        x1, y1 = (dy, dx) if sw else (dx, dy)
        adx, ady = abs(x1), abs(y1)
        sx = 1 if 0 <= x1 else -1
        sy = 1 if 0 <= y1 else -1
        x, y, dxy = 0, 0, adx >> 1
        pts = []
        while True:
            dxy -= ady
            if dxy < 0:
                y += sy
                dxy += adx
            x += sx
            pts.append((x, y) if sw else (y, x))
            if x == x1:
                break
        return tuple(pts)

    by_g = {}
    for dy, dx, g, cm in zip(rdy, rdx, gids, rcm):
        pts = _trace(int(dy), int(dx))
        by_g.setdefault(int(g), []).append((pts, int(dy), int(dx), int(cm)))

    max_by_oct = [[] for _ in range(8)]
    for g, items in by_g.items():
        exact_traces = {it[0] for it in items}
        items.sort(key=lambda t: -len(t[0]))
        covered = set()
        oct_id = g % 8
        for pts, dy, dx, cm in items:
            if pts in covered:
                continue
            wmask = 0
            for k in range(len(pts)):
                if pts[: k + 1] in exact_traces:
                    wmask |= 1 << k
                    covered.add(pts[: k + 1])
            max_by_oct[oct_id].append((dy, dx, cm, wmask))

    rdy_8 = _np.zeros((8, 64), dtype=_np.int32)
    rdx_8 = _np.zeros((8, 64), dtype=_np.int32)
    rcm_8 = _np.zeros((8, 64), dtype=_np.uint8)
    rwm_8 = _np.zeros((8, 64), dtype=_np.uint32)
    rval_8 = _np.zeros((8, 64), dtype=_np.uint8)
    for o in range(8):
        for i, (dy, dx, cm, wm) in enumerate(max_by_oct[o]):
            rdy_8[o, i] = dy
            rdx_8[o, i] = dx
            rcm_8[o, i] = cm
            rwm_8[o, i] = wm
            rval_8[o, i] = 1
    return rdy_8, rdx_8, rcm_8, rwm_8, rval_8


def _make_vis8_simd_kernel(*, h: int, w: int, max_cand: int):
    """Grid `(B, max_cand, 8)` 64-lane SIMD Pallas Triton kernel for exact `score_visible_tiles_8dirs`.

    Uses exact 440 maximal Bresenham rays (55/octant), O(1) closed-form in-bounds truncation,
    masked lock-free `atomic_or` deduplication, and exact integer-valued staleness summation.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    def kernel(
        tile_ids_ref, # (B, max_cand) int32 (-1 unused)
        tfl_ref,      # (B, H, W) uint8
        stale_ref,    # (B, H, W) float32 (already 0 on occupied tiles!)
        rdy_ref,      # (8, 64) int32
        rdx_ref,      # (8, 64) int32
        rcm_ref,      # (8, 64) uint8
        rwm_ref,      # (8, 64) uint32
        rval_ref,     # (8, 64) uint8
        _oct_in, _bnd_in, _sc8_in,
        oct_ref,      # (B, max_cand, 53) uint32 (zero-init)
        bnd_ref,      # (B, max_cand, 41) uint32 (zero-init; word 40 = origin cone mask)
        sc8_ref,      # (B, max_cand, 8) float32 (zero-init, atomic_add)
    ):
        b = pl.program_id(0)
        ei = pl.program_id(1)
        o = pl.program_id(2)
        p = tile_ids_ref[b, ei]

        @pl.when(p >= jnp.int32(0))
        def _run():
            py0 = p // jnp.int32(w)
            px0 = p - py0 * jnp.int32(w)
            fl0 = tfl_ref[b, py0, px0]

            rdy = rdy_ref[o, :]
            rdx = rdx_ref[o, :]
            cm = rcm_ref[o, :]
            wm = rwm_ref[o, :]
            rv = rval_ref[o, :] != jnp.uint8(0)

            sw = jnp.abs(rdy) > jnp.abs(rdx)
            x1 = jnp.where(sw, rdy, rdx)
            y1 = jnp.where(sw, rdx, rdy)
            adx = jnp.abs(x1)
            ady = jnp.abs(y1)
            sx = jnp.where(x1 >= jnp.int32(0), jnp.int32(1), jnp.int32(-1))
            sy = jnp.where(y1 >= jnp.int32(0), jnp.int32(1), jnp.int32(-1))

            lim_y = jnp.where(rdy < jnp.int32(0), py0, jnp.where(rdy > jnp.int32(0), jnp.int32(h - 1) - py0, jnp.int32(25)))
            lim_x = jnp.where(rdx < jnp.int32(0), px0, jnp.where(rdx > jnp.int32(0), jnp.int32(w - 1) - px0, jnp.int32(25)))
            lim_maj = jnp.where(sw, lim_y, lim_x)
            lim_min = jnp.where(sw, lim_x, lim_y)
            init_rem = adx - jnp.int32(1) - (adx >> jnp.int32(1))
            k_min = jnp.where(
                ady > jnp.int32(0),
                ((lim_min + jnp.int32(1)) * adx - jnp.int32(1) - init_rem) // jnp.maximum(ady, jnp.int32(1)),
                jnp.int32(25),
            )
            k_inb = jnp.clip(jnp.minimum(adx, jnp.minimum(lim_maj, k_min)), jnp.int32(0), jnp.int32(20))
            valid_wm = wm & ((jnp.uint32(1) << k_inb.astype(jnp.uint32)) - jnp.uint32(1))
            has_valid = rv & (valid_wm != jnp.uint32(0))

            def _tfl_v(xv, yv):
                ib = (xv >= jnp.int32(0)) & (xv < jnp.int32(w)) & (yv >= jnp.int32(0)) & (yv < jnp.int32(h))
                xc = jnp.clip(xv, jnp.int32(0), jnp.int32(w - 1))
                yc = jnp.clip(yv, jnp.int32(0), jnp.int32(h - 1))
                return jnp.where(ib, tfl_ref[b, yc, xc], jnp.uint8(13))

            x = jnp.zeros((64,), dtype=jnp.int32)
            y = jnp.zeros((64,), dtype=jnp.int32)
            dxy = adx >> jnp.int32(1)
            lx = jnp.full((64,), px0, dtype=jnp.int32)
            ly = jnp.full((64,), py0, dtype=jnp.int32)
            fl_l = jnp.full((64,), fl0, dtype=jnp.uint8)
            act = has_valid
            a0 = jnp.zeros((64,), dtype=jnp.float32)
            a1 = jnp.zeros((64,), dtype=jnp.float32)
            a2 = jnp.zeros((64,), dtype=jnp.float32)
            a3 = jnp.zeros((64,), dtype=jnp.float32)
            a4 = jnp.zeros((64,), dtype=jnp.float32)
            a5 = jnp.zeros((64,), dtype=jnp.float32)
            a6 = jnp.zeros((64,), dtype=jnp.float32)
            a7 = jnp.zeros((64,), dtype=jnp.float32)

            def _step(st):
                step_k, x_, y_, dxy_, lx_, ly_, fl_l_, act_, u0, u1, u2, u3, u4, u5, u6, u7 = st
                dxy1 = dxy_ - ady
                do_y = dxy1 < jnp.int32(0)
                yn = jnp.where(do_y, y_ + sy, y_)
                dxy2 = jnp.where(do_y, dxy1 + adx, dxy1)
                xn = x_ + sx
                ddx_o = jnp.where(sw, yn, xn)
                ddy_o = jnp.where(sw, xn, yn)
                cx = px0 + ddx_o
                cy = py0 + ddy_o
                cxc = jnp.clip(cx, jnp.int32(0), jnp.int32(w - 1))
                cyc = jnp.clip(cy, jnp.int32(0), jnp.int32(h - 1))
                fl_p = jnp.where(act_, tfl_ref[b, cyc, cxc], jnp.uint8(1))

                sdx = cx - lx_
                sdy = cy - ly_
                prev_wall = (fl_l_ & jnp.uint8(1)) != jnp.uint8(0)
                cur_wall = (fl_p & jnp.uint8(1)) != jnp.uint8(0)
                is_diag = (sdx != jnp.int32(0)) & (sdy != jnp.int32(0))

                orth_blk = jnp.where(
                    sdx == jnp.int32(0),
                    (jnp.where(sdy < jnp.int32(0), fl_l_, fl_p) & jnp.uint8(8)) != jnp.uint8(0),
                    (jnp.where(sdx > jnp.int32(0), fl_p, fl_l_) & jnp.uint8(4)) != jnp.uint8(0),
                )
                fl_f1 = jnp.where(act_ & is_diag, _tfl_v(lx_, cy), jnp.uint8(0))
                fl_f2 = jnp.where(act_ & is_diag, _tfl_v(cx, ly_), jnp.uint8(0))
                c1 = (
                    ((fl_f1 & jnp.uint8(1)) != jnp.uint8(0))
                    | ((jnp.where(sdy < jnp.int32(0), fl_l_, fl_f1) & jnp.uint8(8)) != jnp.uint8(0))
                    | ((jnp.where(sdx > jnp.int32(0), fl_p, fl_f1) & jnp.uint8(4)) != jnp.uint8(0))
                )
                c2 = (
                    ((fl_f2 & jnp.uint8(1)) != jnp.uint8(0))
                    | ((jnp.where(sdy < jnp.int32(0), fl_f2, fl_p) & jnp.uint8(8)) != jnp.uint8(0))
                    | ((jnp.where(sdx > jnp.int32(0), fl_f2, fl_l_) & jnp.uint8(4)) != jnp.uint8(0))
                )
                edge_blk = jnp.where(is_diag, c1 & c2, orth_blk)

                blk_before = prev_wall | edge_blk
                is_tgt = (valid_wm >> (step_k + jnp.int32(1)).astype(jnp.uint32)) == jnp.uint32(0)
                can_mark_wall = ((valid_wm >> step_k.astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0)
                do_mark = act_ & (~blk_before) & ((~cur_wall) | can_mark_wall)
                sv = jnp.where(do_mark, stale_ref[b, cyc, cxc], jnp.float32(0.0))
                need_atom = do_mark & (sv > jnp.float32(0.0))

                adx_o = jnp.abs(ddx_o)
                ady_o = jnp.abs(ddy_o)
                is_bnd = (ddx_o == jnp.int32(0)) | (ddy_o == jnp.int32(0)) | (adx_o == ady_o)

                pt_i = jnp.clip((ddy_o + jnp.int32(20)) * jnp.int32(41) + (ddx_o + jnp.int32(20)), jnp.int32(0), jnp.int32(1680))
                wi = pt_i >> jnp.int32(5)
                bit = jnp.uint32(1) << (pt_i & jnp.int32(31)).astype(jnp.uint32)
                m_oct = need_atom & (~is_bnd)
                old_w = plt.atomic_or(oct_ref, (b, ei, wi), bit, mask=m_oct)
                oct_m = jnp.where(m_oct & ((old_w & bit) == jnp.uint32(0)), cm, jnp.uint8(0))

                bdir = jnp.where(
                    ddx_o == jnp.int32(0), jnp.where(ddy_o < jnp.int32(0), jnp.int32(0), jnp.int32(4)),
                    jnp.where(ddy_o == jnp.int32(0), jnp.where(ddx_o > jnp.int32(0), jnp.int32(2), jnp.int32(6)),
                    jnp.where(ddx_o > jnp.int32(0), jnp.where(ddy_o < jnp.int32(0), jnp.int32(1), jnp.int32(3)),
                    jnp.where(ddy_o > jnp.int32(0), jnp.int32(5), jnp.int32(7)))),
                )
                dist_m1 = jnp.clip(jnp.maximum(adx_o, ady_o) - jnp.int32(1), jnp.int32(0), jnp.int32(19))
                bi = bdir * jnp.int32(20) + dist_m1
                bwi = bi >> jnp.int32(2)
                bsh = ((bi & jnp.int32(3)) * jnp.int32(8)).astype(jnp.uint32)
                bval = cm.astype(jnp.uint32) << bsh
                m_bnd = need_atom & is_bnd
                old_bw = plt.atomic_or(bnd_ref, (b, ei, bwi), bval, mask=m_bnd)
                old_bm = ((old_bw >> bsh) & jnp.uint32(255)).astype(jnp.uint8)
                bnd_m = jnp.where(m_bnd, cm & (~old_bm), jnp.uint8(0))

                add_m = jnp.where(is_bnd, bnd_m, oct_m)
                u0 = u0 + jnp.where((add_m & jnp.uint8(1)) != jnp.uint8(0), sv, jnp.float32(0.0))
                u1 = u1 + jnp.where((add_m & jnp.uint8(2)) != jnp.uint8(0), sv, jnp.float32(0.0))
                u2 = u2 + jnp.where((add_m & jnp.uint8(4)) != jnp.uint8(0), sv, jnp.float32(0.0))
                u3 = u3 + jnp.where((add_m & jnp.uint8(8)) != jnp.uint8(0), sv, jnp.float32(0.0))
                u4 = u4 + jnp.where((add_m & jnp.uint8(16)) != jnp.uint8(0), sv, jnp.float32(0.0))
                u5 = u5 + jnp.where((add_m & jnp.uint8(32)) != jnp.uint8(0), sv, jnp.float32(0.0))
                u6 = u6 + jnp.where((add_m & jnp.uint8(64)) != jnp.uint8(0), sv, jnp.float32(0.0))
                u7 = u7 + jnp.where((add_m & jnp.uint8(128)) != jnp.uint8(0), sv, jnp.float32(0.0))

                act_n = act_ & (~blk_before) & (~cur_wall) & (~is_tgt)
                return step_k + jnp.int32(1), xn, yn, dxy2, cx, cy, fl_p, act_n, u0, u1, u2, u3, u4, u5, u6, u7

            _, _, _, _, _, _, _, _, a0, a1, a2, a3, a4, a5, a6, a7 = jax.lax.while_loop(
                lambda st: jnp.sum(st[7].astype(jnp.int32)) > jnp.int32(0),
                _step,
                (jnp.int32(0), x, y, dxy, lx, ly, fl_l, act, a0, a1, a2, a3, a4, a5, a6, a7),
            )

            s_orig = stale_ref[b, py0, px0]
            om_local = jnp.uint32(0)
            for _d in range(8):
                has_d = jnp.sum((has_valid & ((cm & jnp.uint8(1 << _d)) != jnp.uint8(0))).astype(jnp.int32)) > jnp.int32(0)
                om_local = om_local | jnp.where(has_d, jnp.uint32(1 << _d), jnp.uint32(0))
            old_om = plt.atomic_or(bnd_ref, (b, ei, jnp.int32(40)), om_local)
            new_om = om_local & (~old_om)

            s0 = jnp.sum(a0) + jnp.where((new_om & jnp.uint32(1)) != jnp.uint32(0), s_orig, jnp.float32(0.0))
            s1 = jnp.sum(a1) + jnp.where((new_om & jnp.uint32(2)) != jnp.uint32(0), s_orig, jnp.float32(0.0))
            s2 = jnp.sum(a2) + jnp.where((new_om & jnp.uint32(4)) != jnp.uint32(0), s_orig, jnp.float32(0.0))
            s3 = jnp.sum(a3) + jnp.where((new_om & jnp.uint32(8)) != jnp.uint32(0), s_orig, jnp.float32(0.0))
            s4 = jnp.sum(a4) + jnp.where((new_om & jnp.uint32(16)) != jnp.uint32(0), s_orig, jnp.float32(0.0))
            s5 = jnp.sum(a5) + jnp.where((new_om & jnp.uint32(32)) != jnp.uint32(0), s_orig, jnp.float32(0.0))
            s6 = jnp.sum(a6) + jnp.where((new_om & jnp.uint32(64)) != jnp.uint32(0), s_orig, jnp.float32(0.0))
            s7 = jnp.sum(a7) + jnp.where((new_om & jnp.uint32(128)) != jnp.uint32(0), s_orig, jnp.float32(0.0))

            @pl.when(s0 != jnp.float32(0.0))
            def _w0(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(0)), s0)
            @pl.when(s1 != jnp.float32(0.0))
            def _w1(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(1)), s1)
            @pl.when(s2 != jnp.float32(0.0))
            def _w2(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(2)), s2)
            @pl.when(s3 != jnp.float32(0.0))
            def _w3(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(3)), s3)
            @pl.when(s4 != jnp.float32(0.0))
            def _w4(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(4)), s4)
            @pl.when(s5 != jnp.float32(0.0))
            def _w5(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(5)), s5)
            @pl.when(s6 != jnp.float32(0.0))
            def _w6(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(6)), s6)
            @pl.when(s7 != jnp.float32(0.0))
            def _w7(): plt.atomic_add(sc8_ref, (b, ei, jnp.int32(7)), s7)

    return kernel


def _launch_vis8_batched(cand, ter, ug, staleness, *, h: int, w: int, max_cand: int = 256):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(cand.shape[0])
    n_tiles = h * w
    rdy_8, rdx_8, rcm_8, rwm_8, rval_8 = _fov_max_rays_8x64_np(20)
    tfl = _pack_tfl_from_ter(ter)
    stale_nou = jnp.where(ug.reshape(b, -1) >= jnp.int8(0), jnp.float32(0.0), staleness).reshape(b, h, w)

    def _compact(m):
        pos = jnp.cumsum(m.astype(jnp.int32))
        slot = jnp.where(m, pos - jnp.int32(1), jnp.int32(max_cand))
        tids = jnp.full((max_cand,), jnp.int32(-1), dtype=jnp.int32).at[slot].set(
            jnp.arange(n_tiles, dtype=jnp.int32), mode="drop"
        )
        return tids, pos[-1] > jnp.int32(max_cand)

    tids, ovf = jax.vmap(_compact)(cand)
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_vis8_simd_kernel(h=h, w=w, max_cand=max_cand)
    _, _, sc8 = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, max_cand, 53), jnp.uint32),
            jax.ShapeDtypeStruct((b, max_cand, 41), jnp.uint32),
            jax.ShapeDtypeStruct((b, max_cand, 8), jnp.float32),
        ),
        grid=(b, max_cand, 8),
        in_specs=[any_s] * 11,
        out_specs=[any_s] * 3,
        input_output_aliases={8: 0, 9: 1, 10: 2},
        compiler_params=plt.CompilerParams(num_warps=2, num_stages=1),
        name=f"jaxcom_vis8_simd_h{h}_w{w}_c{max_cand}",
    )(
        tids, tfl, stale_nou,
        jnp.asarray(rdy_8), jnp.asarray(rdx_8), jnp.asarray(rcm_8), jnp.asarray(rwm_8), jnp.asarray(rval_8),
        jnp.zeros((b, max_cand, 53), jnp.uint32), jnp.zeros((b, max_cand, 41), jnp.uint32),
        jnp.zeros((b, max_cand, 8), jnp.float32),
    )
    d_slot = jnp.argmax(sc8, axis=-1).astype(jnp.int32)
    v_slot = jnp.max(sc8, axis=-1)

    def _scat(ts, ds, vs):
        idx = jnp.where(ts >= jnp.int32(0), ts, jnp.int32(n_tiles))
        bd_ = jnp.zeros((n_tiles,), dtype=jnp.int32).at[idx].set(ds, mode="drop")
        bv_ = jnp.zeros((n_tiles,), dtype=jnp.float32).at[idx].set(vs, mode="drop")
        return bd_, bv_

    bd, bv = jax.vmap(_scat)(tids, d_slot, v_slot)
    return bd, bv, ovf


def pallas_score_visible_tiles_8dirs(cand, ter, ug, staleness, h: int, w: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """GPU Pallas Triton exact `score_visible_tiles_8dirs`. Returns `(best_d, best_v, overflow)`."""
    key = ("vis8", h, w)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            res = _launch_vis8_batched(*(a[None] for a in args), h=h, w=w)
            return res[0][0], res[1][0], res[2][0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_vis8_batched(*b_args, h=h, w=w), (True, True, True)

        _CACHE[key] = _op
        op = _op
    return op(cand, ter, ug, staleness)


def _launch_vis8_single_batched(flat, ter, ug, staleness, *, h: int, w: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(flat.shape[0])
    rdy_8, rdx_8, rcm_8, rwm_8, rval_8 = _fov_max_rays_8x64_np(20)
    tfl = _pack_tfl_from_ter(ter)
    stale_nou = jnp.where(ug.reshape(b, -1) >= jnp.int8(0), jnp.float32(0.0), staleness).reshape(b, h, w)
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_vis8_simd_kernel(h=h, w=w, max_cand=1)
    _, _, sc8 = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, 1, 53), jnp.uint32),
            jax.ShapeDtypeStruct((b, 1, 41), jnp.uint32),
            jax.ShapeDtypeStruct((b, 1, 8), jnp.float32),
        ),
        grid=(b, 1, 8),
        in_specs=[any_s] * 11,
        out_specs=[any_s] * 3,
        input_output_aliases={8: 0, 9: 1, 10: 2},
        compiler_params=plt.CompilerParams(num_warps=2, num_stages=1),
        name=f"jaxcom_vis8_simd_1_h{h}_w{w}",
    )(
        flat.astype(jnp.int32)[:, None], tfl, stale_nou,
        jnp.asarray(rdy_8), jnp.asarray(rdx_8), jnp.asarray(rcm_8), jnp.asarray(rwm_8), jnp.asarray(rval_8),
        jnp.zeros((b, 1, 53), jnp.uint32), jnp.zeros((b, 1, 41), jnp.uint32),
        jnp.zeros((b, 1, 8), jnp.float32),
    )
    return sc8[:, 0, :]


def pallas_eval_one_tile_vis_8dirs(flat, ter, ug, staleness, h: int, w: int) -> jnp.ndarray:
    """GPU Pallas Triton exact 8-direction visibility score `(8,)` for a single tile `flat`."""
    key = ("vis8_1", h, w)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_vis8_single_batched(*(a[None] for a in args), h=h, w=w)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_vis8_single_batched(*b_args, h=h, w=w), True

        _CACHE[key] = _op
        op = _op
    return op(flat, ter, ug, staleness)


def _make_tu_reach_kernel(*, h: int, w: int, has_max_tu: bool, max_tu_strict: bool, has_max_en: bool, inf_i16: int = 20000):
    """Grid `(B,)` Pallas Triton Dijkstra exact drop-in for `_tu_reach_map` (need_parent=False, free_walk_turn=True)."""
    from jax.experimental import pallas as pl

    n_tiles = h * w
    cap = 1024 if has_max_tu else 3072

    def kernel(
        start_ref,  # (B, 2) int32
        free_ref,   # (B, H, W) uint8
        wadj_ref,   # (B, H, W) uint8
        is_wd_ref,  # (B, H, W) uint8
        is_nd_ref,  # (B, H, W) uint8
        max_tu_ref, # (B,) int32
        max_en_ref, # (B,) int32
        act_ref,    # (B,) uint8
        _cost_in,
        cost_ref,   # (B, n_tiles) int16 (pre-initialized to inf_i16, aliased!)
        hc_ref,     # (B, cap) int16
        hn_ref,     # (B, cap) int16
    ):
        b = pl.program_id(0)
        go = act_ref[b] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            sy = start_ref[b, 0]
            sx = start_ref[b, 1]
            st_node = sy * jnp.int32(w) + sx
            mt = max_tu_ref[b] if has_max_tu else jnp.int32(inf_i16)
            cost_ref[b, st_node] = jnp.int16(0)
            hc_ref[b, 0] = jnp.int16(0)
            hn_ref[b, 0] = st_node.astype(jnp.int16)

            def _push(hl, c_v, n_v):
                def _c(idx):
                    p = (idx - jnp.int32(1)) >> jnp.int32(1)
                    return (idx > jnp.int32(0)) & (c_v < hc_ref[b, jnp.maximum(p, jnp.int32(0))].astype(jnp.int32))

                def _b(idx):
                    p = (idx - jnp.int32(1)) >> jnp.int32(1)
                    hc_ref[b, idx] = hc_ref[b, p]
                    hn_ref[b, idx] = hn_ref[b, p]
                    return p

                idx = jax.lax.while_loop(_c, _b, hl)
                hc_ref[b, idx] = c_v.astype(jnp.int16)
                hn_ref[b, idx] = n_v.astype(jnp.int16)
                return hl + jnp.int32(1)

            def _pop(hl):
                hl2 = hl - jnp.int32(1)
                vc = hc_ref[b, hl2]
                vn = hn_ref[b, hl2]

                @pl.when(hl2 > jnp.int32(0))
                def _adj():
                    def _db(st):
                        hole, sec = st
                        cl = hc_ref[b, sec - jnp.int32(1)] < hc_ref[b, sec]
                        sec2 = jnp.where(cl, sec - jnp.int32(1), sec)
                        hc_ref[b, hole] = hc_ref[b, sec2]
                        hn_ref[b, hole] = hn_ref[b, sec2]
                        return sec2, jnp.int32(2) * (sec2 + jnp.int32(1))

                    hole, sec = jax.lax.while_loop(lambda st: st[1] < hl2, _db, (jnp.int32(0), jnp.int32(2)))
                    eq_n = sec == hl2

                    @pl.when(eq_n)
                    def _fl():
                        hc_ref[b, hole] = hc_ref[b, hl2 - jnp.int32(1)]
                        hn_ref[b, hole] = hn_ref[b, hl2 - jnp.int32(1)]

                    hf = jnp.where(eq_n, hl2 - jnp.int32(1), hole)

                    def _uc(h_):
                        p = (h_ - jnp.int32(1)) >> jnp.int32(1)
                        return (h_ > jnp.int32(0)) & (vc < hc_ref[b, jnp.maximum(p, jnp.int32(0))])

                    def _ub(h_):
                        p = (h_ - jnp.int32(1)) >> jnp.int32(1)
                        hc_ref[b, h_] = hc_ref[b, p]
                        hn_ref[b, h_] = hn_ref[b, p]
                        return p

                    h2 = jax.lax.while_loop(_uc, _ub, hf)
                    hc_ref[b, h2] = vc
                    hn_ref[b, h2] = vn

                return hl2

            def _dijk(hl):
                cc = hc_ref[b, 0].astype(jnp.int32)
                cur = hn_ref[b, 0].astype(jnp.int32)
                hl = _pop(hl)
                valid_pop = cc == cost_ref[b, cur].astype(jnp.int32)
                is_start = cur == st_node
                if has_max_tu:
                    can_exp = is_start | (cc < mt if max_tu_strict else cc <= mt)
                else:
                    can_exp = jnp.bool_(True)

                def _expand(hl_in):
                    cy = cur // jnp.int32(w)
                    cx = cur - cy * jnp.int32(w)
                    wa = wadj_ref[b, cy, cx].astype(jnp.int32)
                    c_nd = is_nd_ref[b, cy, cx] != jnp.uint8(0)
                    c_wd = is_wd_ref[b, cy, cx] != jnp.uint8(0)

                    def _dir_step(d, h_):
                        sdy = jnp.where((d == jnp.int32(0)) | (d == jnp.int32(1)) | (d == jnp.int32(7)), jnp.int32(-1),
                              jnp.where((d == jnp.int32(3)) | (d == jnp.int32(4)) | (d == jnp.int32(5)), jnp.int32(1), jnp.int32(0)))
                        sdx = jnp.where((d == jnp.int32(1)) | (d == jnp.int32(2)) | (d == jnp.int32(3)), jnp.int32(1),
                              jnp.where((d == jnp.int32(5)) | (d == jnp.int32(6)) | (d == jnp.int32(7)), jnp.int32(-1), jnp.int32(0)))
                        ny = cy + sdy
                        nx = cx + sdx
                        inb = (ny >= jnp.int32(0)) & (ny < jnp.int32(h)) & (nx >= jnp.int32(0)) & (nx < jnp.int32(w))
                        nyc = jnp.clip(ny, jnp.int32(0), jnp.int32(h - 1))
                        nxc = jnp.clip(nx, jnp.int32(0), jnp.int32(w - 1))
                        ok = inb & (((wa >> d) & jnp.int32(1)) != jnp.int32(0)) & (free_ref[b, nyc, nxc] != jnp.uint8(0))
                        wh = (
                            (((d == jnp.int32(0)) | (d == jnp.int32(1)) | (d == jnp.int32(7))) & c_nd)
                            | (((d == jnp.int32(1)) | (d == jnp.int32(2)) | (d == jnp.int32(3))) & (is_wd_ref[b, nyc, nxc] != jnp.uint8(0)))
                            | (((d == jnp.int32(3)) | (d == jnp.int32(4)) | (d == jnp.int32(5))) & (is_nd_ref[b, nyc, nxc] != jnp.uint8(0)))
                            | (((d == jnp.int32(5)) | (d == jnp.int32(6)) | (d == jnp.int32(7))) & c_wd)
                        )
                        step_c = jnp.where((d & jnp.int32(1)) != jnp.int32(0), jnp.int32(6), jnp.int32(4)) + jnp.where(wh, jnp.int32(4), jnp.int32(0))
                        nc = cc + step_c
                        if has_max_tu and max_tu_strict:
                            ok = ok & (is_start | (nc < mt))
                        nf = nyc * jnp.int32(w) + nxc
                        better = ok & (nc < cost_ref[b, nf].astype(jnp.int32)) & (h_ < jnp.int32(cap - 1))

                        def _do_u(hh):
                            cost_ref[b, nf] = nc.astype(jnp.int16)
                            if has_max_tu:
                                need_p = (nc < mt) if max_tu_strict else (nc <= mt)
                                return jax.lax.cond(need_p, lambda x: _push(x, nc, nf), lambda x: x, hh)
                            return _push(hh, nc, nf)

                        return jax.lax.cond(better, _do_u, lambda x: x, h_)

                    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(8), _dir_step, hl_in)

                return jax.lax.cond(valid_pop & can_exp, _expand, lambda x: x, hl)

            jax.lax.while_loop(lambda hl: hl > jnp.int32(0), _dijk, jnp.int32(1))

            if has_max_en:
                me = jnp.maximum(jnp.int32(0), max_en_ref[b])

                def _prune(i, _):
                    @pl.when(cost_ref[b, i].astype(jnp.int32) > me)
                    def _set_inf():
                        cost_ref[b, i] = jnp.int16(inf_i16)
                    return None

                jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), _prune, None)

    return kernel


def _launch_tu_reach_batched(start, free, wadj_aug, is_wd, is_nd, max_tu, max_en, active, *, h: int, w: int, has_max_tu: bool, max_tu_strict: bool, has_max_en: bool, inf_i16: int = 20000):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(start.shape[0])
    n_tiles = h * w
    cap = 1024 if has_max_tu else 3072
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_tu_reach_kernel(
        h=h, w=w, has_max_tu=has_max_tu, max_tu_strict=max_tu_strict, has_max_en=has_max_en, inf_i16=inf_i16,
    )
    cost0 = jnp.full((b, n_tiles), jnp.int16(inf_i16), dtype=jnp.int16)
    c_out, _, _ = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, n_tiles), jnp.int16),
            jax.ShapeDtypeStruct((b, cap), jnp.int16),
            jax.ShapeDtypeStruct((b, cap), jnp.int16),
        ),
        grid=(b,),
        in_specs=[any_s] * 9,
        out_specs=[any_s] * 3,
        input_output_aliases={8: 0},
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_tu_reach_i16_h{h}_w{w}_mt{int(has_max_tu)}{int(max_tu_strict)}_me{int(has_max_en)}",
    )(
        start.astype(jnp.int32), free.astype(jnp.uint8), wadj_aug.astype(jnp.uint8),
        is_wd.astype(jnp.uint8), is_nd.astype(jnp.uint8),
        max_tu.astype(jnp.int32), max_en.astype(jnp.int32), active.astype(jnp.uint8),
        cost0,
    )
    return c_out.reshape(b, h, w)


def pallas_tu_reach_map(
    start_pos: jnp.ndarray,
    free: jnp.ndarray,
    wadj_aug: jnp.ndarray,
    is_wd: jnp.ndarray,
    is_nd: jnp.ndarray,
    h: int,
    w: int,
    *,
    max_tu: jnp.ndarray | None = None,
    max_tu_strict: bool = False,
    max_energy: jnp.ndarray | None = None,
    active: jnp.ndarray | None = None,
    inf_i16: int = 20000,
) -> jnp.ndarray:
    """GPU Pallas Triton exact `_tu_reach_map` (supports 0, 1, or 2 nested levels of `jax.vmap`!)."""
    has_mt = max_tu is not None
    has_me = max_energy is not None
    mt_a = jnp.asarray(max_tu, dtype=jnp.int32) if has_mt else jnp.int32(inf_i16)
    me_a = jnp.asarray(max_energy, dtype=jnp.int32) if has_me else jnp.int32(inf_i16)
    act_a = jnp.asarray(active, dtype=jnp.bool_) if active is not None else jnp.bool_(True)
    key = ("tu_reach", h, w, has_mt, bool(max_tu_strict), has_me, int(inf_i16))
    op = _CACHE.get(key)
    if op is None:
        def _call_b(*args):
            return _launch_tu_reach_batched(
                *args, h=h, w=w, has_max_tu=has_mt, max_tu_strict=bool(max_tu_strict), has_max_en=has_me, inf_i16=int(inf_i16),
            )

        @custom_vmap
        def _op_1d(*args):
            return _call_b(*args)

        @_op_1d.def_vmap
        def _op_1d_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            n_in = int(b_args[0].shape[1])
            flat_args = tuple(a.reshape((axis_size * n_in,) + a.shape[2:]) for a in b_args)
            res = _call_b(*flat_args)
            return res.reshape((axis_size, n_in) + res.shape[1:]), True

        @custom_vmap
        def _op(*args):
            return _call_b(*(a[None] for a in args))[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _op_1d(*b_args), True

        _CACHE[key] = _op
        op = _op
    return op(start_pos, free, wadj_aug, is_wd, is_nd, mt_a, me_a, act_a)


def _make_walk_parent_kernel(*, h: int, w: int):
    """Grid `(B,)` Pallas Triton kernel computing BOTH `ftg_pos` (budget backtrack) and `on_path` (path mask)
    with ZERO host syncs."""
    from jax.experimental import pallas as pl

    n_tiles = h * w

    def kernel(
        my_pos_ref,   # (B, 2) int32
        ftg_seed_ref, # (B, 2) int32
        walk_tu_ref,  # (B,) int32
        my_en_ref,    # (B,) int32
        use_en_ref,   # (B,) uint8
        tgt_pos_ref,  # (B, 2) int32
        tgt_rch_ref,  # (B,) uint8
        pdir_ref,     # (B, H, W) int8
        cost_m_ref,   # (B, H, W) int16
        en_m_ref,     # (B, H, W) int16
        act_ref,      # (B,) uint8
        _onp_in,
        ftg_out_ref,  # (B, 2) int32
        onp_out_ref,  # (B, n_tiles) uint8 (zero-init aliased)
    ):
        b = pl.program_id(0)
        sy = ftg_seed_ref[b, 0]
        sx = ftg_seed_ref[b, 1]
        ftg_out_ref[b, 0] = sy
        ftg_out_ref[b, 1] = sx
        go = act_ref[b] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            my_y = my_pos_ref[b, 0]
            my_x = my_pos_ref[b, 1]
            wtu = walk_tu_ref[b]
            men = my_en_ref[b]
            use_e = use_en_ref[b] != jnp.uint8(0)

            def _dy_of(pd):
                return jnp.where((pd == jnp.int32(0)) | (pd == jnp.int32(1)) | (pd == jnp.int32(7)), jnp.int32(-1),
                       jnp.where((pd == jnp.int32(3)) | (pd == jnp.int32(4)) | (pd == jnp.int32(5)), jnp.int32(1), jnp.int32(0)))

            def _dx_of(pd):
                return jnp.where((pd == jnp.int32(1)) | (pd == jnp.int32(2)) | (pd == jnp.int32(3)), jnp.int32(1),
                       jnp.where((pd == jnp.int32(5)) | (pd == jnp.int32(6)) | (pd == jnp.int32(7)), jnp.int32(-1), jnp.int32(0)))

            # 1. Backtrack ftg_seed until within walk_tu (and energy)
            def _fc(st):
                cy, cx, k = st
                at_s = (cy == my_y) & (cx == my_x)
                pd = pdir_ref[b, cy, cx]
                ov = (cost_m_ref[b, cy, cx].astype(jnp.int32) > wtu) | (use_e & (en_m_ref[b, cy, cx].astype(jnp.int32) > men))
                return (~at_s) & (pd >= jnp.int8(0)) & ov & (k < jnp.int32(n_tiles))

            def _fb(st):
                cy, cx, k = st
                pd = jnp.clip(pdir_ref[b, cy, cx].astype(jnp.int32), jnp.int32(0), jnp.int32(7))
                return jnp.clip(cy - _dy_of(pd), jnp.int32(0), jnp.int32(h - 1)), jnp.clip(cx - _dx_of(pd), jnp.int32(0), jnp.int32(w - 1)), k + jnp.int32(1)

            fy, fx, _ = jax.lax.while_loop(_fc, _fb, (sy, sx, jnp.int32(0)))
            ftg_out_ref[b, 0] = fy
            ftg_out_ref[b, 1] = fx

            # 2. Mark on_path from target_pos back to my_pos if tgt_reach
            @pl.when(tgt_rch_ref[b] != jnp.uint8(0))
            def _mark_p():
                def _pc(st):
                    cy, cx, k = st
                    return (pdir_ref[b, cy, cx] >= jnp.int8(0)) & (k < jnp.int32(n_tiles)) & (~((cy == my_y) & (cx == my_x)))

                def _pb(st):
                    cy, cx, k = st
                    onp_out_ref[b, cy * jnp.int32(w) + cx] = jnp.uint8(1)
                    pd = jnp.clip(pdir_ref[b, cy, cx].astype(jnp.int32), jnp.int32(0), jnp.int32(7))
                    return jnp.clip(cy - _dy_of(pd), jnp.int32(0), jnp.int32(h - 1)), jnp.clip(cx - _dx_of(pd), jnp.int32(0), jnp.int32(w - 1)), k + jnp.int32(1)

                jax.lax.while_loop(_pc, _pb, (tgt_pos_ref[b, 0], tgt_pos_ref[b, 1], jnp.int32(0)))

    return kernel


def _launch_walk_parent_batched(my_pos, ftg_seed, walk_tu, my_en, use_en, tgt_pos, tgt_rch, pdir, cost_m, en_m, active, *, h: int, w: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(my_pos.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_walk_parent_kernel(h=h, w=w)
    ftg_out, onp_u8 = pl.pallas_call(
        kern,
        out_shape=(jax.ShapeDtypeStruct((b, 2), jnp.int32), jax.ShapeDtypeStruct((b, n_tiles), jnp.uint8)),
        grid=(b,),
        in_specs=[any_s] * 12,
        out_specs=[any_s] * 2,
        input_output_aliases={11: 1},
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_walk_parent_h{h}_w{w}",
    )(
        my_pos.astype(jnp.int32), ftg_seed.astype(jnp.int32), walk_tu.astype(jnp.int32),
        my_en.astype(jnp.int32), use_en.astype(jnp.uint8), tgt_pos.astype(jnp.int32),
        tgt_rch.astype(jnp.uint8), pdir.astype(jnp.int8), cost_m.astype(jnp.int16),
        en_m.astype(jnp.int16), active.astype(jnp.uint8), jnp.zeros((b, n_tiles), jnp.uint8),
    )
    return ftg_out, onp_u8 != jnp.uint8(0)


def pallas_walk_parent_ftg_and_path(my_pos, ftg_seed, walk_tu, my_en, use_en, tgt_pos, tgt_rch, pdir, cost_m, en_m, active, h: int, w: int):
    """GPU Pallas Triton zero-sync backtrack for `ftg_pos` + `on_path`."""
    key = ("walk_parent", h, w)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            res = _launch_walk_parent_batched(*(a[None] for a in args), h=h, w=w)
            return res[0][0], res[1][0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_walk_parent_batched(*b_args, h=h, w=w), (True, True)

        _CACHE[key] = _op
        op = _op
    return op(my_pos, ftg_seed, walk_tu, my_en, jnp.asarray(use_en, dtype=jnp.bool_), tgt_pos, tgt_rch, pdir, cost_m, en_m, active)


def _make_reconstruct_path_kernel(*, h: int, w: int, max_steps: int):
    """Grid `(B,)` zero-sync Pallas Triton drop-in for `_reconstruct_path`."""
    from jax.experimental import pallas as pl

    def kernel(
        start_ref,  # (B, 2) int32
        goal_ref,   # (B, 2) int32
        pdir_ref,   # (B, H, W) int8
        cost_ref,   # (B, H, W) int16
        bud_ref,    # (B,) int32
        act_ref,    # (B,) uint8
        _rev_in, _fwd_in,
        rev_ref,    # (B, max_steps) int8
        fwd_ref,    # (B, max_steps) int8 (pre-filled -1, aliased)
        len_ref,    # (B,) int8
    ):
        b = pl.program_id(0)
        len_ref[b] = jnp.int8(0)
        go = act_ref[b] != jnp.uint8(0)

        @pl.when(go)
        def _run():
            sy = start_ref[b, 0]
            sx = start_ref[b, 1]
            bud = bud_ref[b]

            def _dy_of(pd):
                return jnp.where((pd == jnp.int32(0)) | (pd == jnp.int32(1)) | (pd == jnp.int32(7)), jnp.int32(-1),
                       jnp.where((pd == jnp.int32(3)) | (pd == jnp.int32(4)) | (pd == jnp.int32(5)), jnp.int32(1), jnp.int32(0)))

            def _dx_of(pd):
                return jnp.where((pd == jnp.int32(1)) | (pd == jnp.int32(2)) | (pd == jnp.int32(3)), jnp.int32(1),
                       jnp.where((pd == jnp.int32(5)) | (pd == jnp.int32(6)) | (pd == jnp.int32(7)), jnp.int32(-1), jnp.int32(0)))

            def _cc(st):
                cy, cx, k = st
                at_s = (cy == sy) & (cx == sx)
                pd = pdir_ref[b, cy, cx]
                return (~at_s) & (pd >= jnp.int8(0)) & (cost_ref[b, cy, cx].astype(jnp.int32) > bud) & (k < jnp.int32(h + w))

            def _cb(st):
                cy, cx, k = st
                pd = jnp.clip(pdir_ref[b, cy, cx].astype(jnp.int32), jnp.int32(0), jnp.int32(7))
                return jnp.clip(cy - _dy_of(pd), jnp.int32(0), jnp.int32(h - 1)), jnp.clip(cx - _dx_of(pd), jnp.int32(0), jnp.int32(w - 1)), k + jnp.int32(1)

            gy, gx, _ = jax.lax.while_loop(_cc, _cb, (goal_ref[b, 0], goal_ref[b, 1], jnp.int32(0)))

            def _bt_c(st):
                cy, cx, length = st
                at_s = (cy == sy) & (cx == sx)
                pd = pdir_ref[b, cy, cx]
                return (~at_s) & (pd >= jnp.int8(0)) & (length < jnp.int32(max_steps))

            def _bt_b(st):
                cy, cx, length = st
                pd8 = pdir_ref[b, cy, cx]
                rev_ref[b, length] = pd8
                pd = jnp.clip(pd8.astype(jnp.int32), jnp.int32(0), jnp.int32(7))
                return jnp.clip(cy - _dy_of(pd), jnp.int32(0), jnp.int32(h - 1)), jnp.clip(cx - _dx_of(pd), jnp.int32(0), jnp.int32(w - 1)), length + jnp.int32(1)

            _, _, length_f = jax.lax.while_loop(_bt_c, _bt_b, (gy, gx, jnp.int32(0)))
            len_ref[b] = length_f.astype(jnp.int8)

            def _rev_copy(i, _):
                fwd_ref[b, i] = rev_ref[b, length_f - jnp.int32(1) - i]
                return None

            jax.lax.fori_loop(jnp.int32(0), length_f, _rev_copy, None)

    return kernel


def _launch_reconstruct_path_batched(start_pos, goal_pos, parent_dir, cost_map, tu_budget, active, *, h: int, w: int, max_steps: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(start_pos.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_reconstruct_path_kernel(h=h, w=w, max_steps=max_steps)
    _, fwd_dirs, plan_len = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, max_steps), jnp.int8),
            jax.ShapeDtypeStruct((b, max_steps), jnp.int8),
            jax.ShapeDtypeStruct((b,), jnp.int8),
        ),
        grid=(b,),
        in_specs=[any_s] * 8,
        out_specs=[any_s] * 3,
        input_output_aliases={6: 0, 7: 1},
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_reconstruct_path_h{h}_w{w}_m{max_steps}",
    )(
        start_pos.astype(jnp.int32), goal_pos.astype(jnp.int32), parent_dir.astype(jnp.int8),
        cost_map.astype(jnp.int16), tu_budget.astype(jnp.int32), active.astype(jnp.uint8),
        jnp.full((b, max_steps), jnp.int8(-1), dtype=jnp.int8),
        jnp.full((b, max_steps), jnp.int8(-1), dtype=jnp.int8),
    )
    return fwd_dirs, plan_len


def pallas_reconstruct_path(start_pos, goal_pos, parent_dir, cost_map, tu_budget, active, h: int, w: int, max_steps: int):
    """GPU Pallas Triton zero-sync exact `_reconstruct_path`."""
    act_a = jnp.asarray(active, dtype=jnp.bool_) if active is not None else jnp.bool_(True)
    key = ("reconstruct_path", h, w, max_steps)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            res = _launch_reconstruct_path_batched(*(a[None] for a in args), h=h, w=w, max_steps=max_steps)
            return res[0][0], res[1][0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_reconstruct_path_batched(*b_args, h=h, w=w, max_steps=max_steps), (True, True)

        _CACHE[key] = _op
        op = _op
    return op(start_pos, goal_pos, parent_dir, cost_map, tu_budget, act_a)


# ---------------------------------------------------------------------------
# GPU-parallel Pallas Bellman-Ford & Brutal-Fast kernels (FAST-2 / FAST-3)
# ---------------------------------------------------------------------------

def _pad_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _make_tu_reach_cost_only_kernel(
    *, h: int, w: int, npad: int, max_iters: int, has_max_tu: bool, max_tu_strict: bool, inf_i16: int = 20000,
):
    """Grid `(B,)` Pallas Triton parallel Bellman-Ford (128 threads/game, 0 host syncs, 100% exact)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = h * w
    _OFFS = (w, w - 1, -1, -w - 1, -w, -w + 1, 1, w + 1)

    def kernel(
        cost0_ref,    # (B, npad) int16
        inok_ref,     # (B, npad) uint8
        inwc_ref,     # (B, npad) uint8
        orth_ref,     # (B, npad) int16
        diag_ref,     # (B, npad) int16
        maxtu_ref,    # (B,) int32
        act_ref,      # (B,) uint8
        out_ref,      # (B, npad) int16
    ):
        b = pl.program_id(0)
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        inb = idx < jnp.int32(n)
        inf = jnp.int16(inf_i16)
        c0 = cost0_ref[b, idx]
        inok = inok_ref[b, idx]
        inwc = inwc_ref[b, idx]
        orth = orth_ref[b, idx]
        diag = diag_ref[b, idx]
        mt = maxtu_ref[b].astype(jnp.int16)

        out_ref[b, idx] = c0
        plt.debug_barrier()

        nb_idx = [jnp.clip(idx + jnp.int32(off), jnp.int32(0), jnp.int32(npad - 1)) for off in _OFFS]
        ok_d = [inb & (((inok >> jnp.uint8(d)) & jnp.uint8(1)) != jnp.uint8(0)) for d in range(8)]
        st_d = [
            (diag if (d & 1) else orth) + jnp.where(((inwc >> jnp.uint8(d)) & jnp.uint8(1)) != jnp.uint8(0), jnp.int16(4), jnp.int16(0))
            for d in range(8)
        ]

        def _cond(st):
            it, chg, _ = st
            return (chg != jnp.int32(0)) & (it < jnp.int32(max_iters))

        def _body(st):
            it, _, cur_c = st
            new_c = cur_c
            for d in range(8):
                src_c = out_ref[b, nb_idx[d]]
                if has_max_tu:
                    if max_tu_strict:
                        cand_raw = src_c + st_d[d]
                        cand = jnp.where(ok_d[d] & (src_c < mt) & (cand_raw < mt), cand_raw, inf)
                    else:
                        cand = jnp.where(ok_d[d] & (src_c <= mt), src_c + st_d[d], inf)
                else:
                    cand = jnp.where(ok_d[d] & (src_c < inf), src_c + st_d[d], inf)
                new_c = jnp.minimum(new_c, cand)
            plt.debug_barrier()
            out_ref[b, idx] = new_c
            plt.debug_barrier()
            any_chg = jnp.sum((new_c != cur_c).astype(jnp.int32))
            return it + jnp.int32(1), any_chg, new_c

        act_b = act_ref[b] != jnp.uint8(0)
        go_b = (act_b & (mt >= jnp.int16(0))) if has_max_tu else act_b
        jax.lax.while_loop(_cond, _body, (jnp.int32(0), go_b.astype(jnp.int32), c0))

    return kernel


def _launch_tu_reach_cost_only_batched(
    cost0, inok, inwc, orth, diag, max_tu, act,
    *, h: int, w: int, npad: int, max_iters: int, has_max_tu: bool, max_tu_strict: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(cost0.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_tu_reach_cost_only_kernel(
        h=h, w=w, npad=npad, max_iters=max_iters, has_max_tu=has_max_tu, max_tu_strict=max_tu_strict,
    )
    out = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, npad), jnp.int16),
        grid=(b,),
        in_specs=[any_s] * 7,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=4, num_stages=1),
        name=f"jaxcom_tu_bf_h{h}_w{w}_mt{int(has_max_tu)}_st{int(max_tu_strict)}",
    )(
        cost0.astype(jnp.int16), inok.astype(jnp.uint8), inwc.astype(jnp.uint8),
        orth.astype(jnp.int16), diag.astype(jnp.int16), max_tu.astype(jnp.int32), act.astype(jnp.uint8),
    )
    return out[:, : h * w]


def pallas_tu_reach_cost_only(
    cost0: jnp.ndarray,
    in_ok_bits: jnp.ndarray,
    in_wc_bits: jnp.ndarray,
    orth_c: jnp.ndarray,
    diag_c: jnp.ndarray,
    max_tu: jnp.ndarray | None,
    *,
    h: int,
    w: int,
    max_iters: int,
    max_tu_strict: bool = False,
    active: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Exact GPU-parallel Pallas Bellman-Ford for cost-only `_tu_reach_map`."""
    n = h * w
    npad = _pad_pow2(n)
    pad_n = npad - n
    c0_p = jnp.pad(cost0.reshape(-1).astype(jnp.int16), (0, pad_n), constant_values=jnp.int16(20000))
    ok_p = jnp.pad(in_ok_bits.reshape(-1).astype(jnp.uint8), (0, pad_n), constant_values=jnp.uint8(0))
    wc_p = jnp.pad(in_wc_bits.reshape(-1).astype(jnp.uint8), (0, pad_n), constant_values=jnp.uint8(0))
    or_p = jnp.pad(orth_c.reshape(-1).astype(jnp.int16), (0, pad_n), constant_values=jnp.int16(4))
    dg_p = jnp.pad(diag_c.reshape(-1).astype(jnp.int16), (0, pad_n), constant_values=jnp.int16(6))
    has_mt = max_tu is not None
    mt_i = jnp.asarray(max_tu, dtype=jnp.int32) if has_mt else jnp.int32(20000)
    act_a = jnp.bool_(True) if active is None else jnp.asarray(active, dtype=jnp.bool_)

    key = ("tu_bf", h, w, npad, int(max_iters), has_mt, bool(max_tu_strict))
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_tu_reach_cost_only_batched(
                *(a[None] for a in args),
                h=h, w=w, npad=npad, max_iters=int(max_iters), has_max_tu=has_mt, max_tu_strict=bool(max_tu_strict),
            )[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_tu_reach_cost_only_batched(
                *b_args,
                h=h, w=w, npad=npad, max_iters=int(max_iters), has_max_tu=has_mt, max_tu_strict=bool(max_tu_strict),
            ), True

        _CACHE[key] = _op
        op = _op
    return op(c0_p, ok_p, wc_p, or_p, dg_p, mt_i, act_a).reshape(h, w)


def _make_fast_reachable_kernel(*, h: int, w: int, npad: int, max_iters: int = 128, has_max_tu: bool = False, inf_i16: int = 20000):
    """FAST-2 (`brutal_fast_ties`): GPU-parallel Bellman-Ford returning `(cost, pdir, cvis)` with 0 host syncs."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = h * w
    _OFFS = (w, w - 1, -1, -w - 1, -w, -w + 1, 1, w + 1)

    def kernel(
        cost0_ref,    # (B, npad) int16
        pdir0_ref,    # (B, npad) int8
        cvis0_ref,    # (B, npad) int16
        inok_ref,     # (B, npad) uint8
        inwc_ref,     # (B, npad) uint8
        rf_ref,       # (B, npad) int16
        maxtu_ref,    # (B,) int32
        act_ref,      # (B,) uint8
        cost_out,     # (B, npad) int16
        pdir_out,     # (B, npad) int8
        cvis_out,     # (B, npad) int16
    ):
        b = pl.program_id(0)
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        inb = idx < jnp.int32(n)
        inf = jnp.int16(inf_i16)
        c0 = cost0_ref[b, idx]
        p0 = pdir0_ref[b, idx]
        v0 = cvis0_ref[b, idx]
        inok = inok_ref[b, idx]
        inwc = inwc_ref[b, idx]
        rf = rf_ref[b, idx]
        mt = maxtu_ref[b].astype(jnp.int16)

        cost_out[b, idx] = c0
        cvis_out[b, idx] = v0
        plt.debug_barrier()

        nb_idx = [jnp.clip(idx + jnp.int32(off), jnp.int32(0), jnp.int32(npad - 1)) for off in _OFFS]
        ok_d = [inb & (((inok >> jnp.uint8(d)) & jnp.uint8(1)) != jnp.uint8(0)) for d in range(8)]
        st_d = [
            jnp.int16(6 if (d & 1) else 4) + jnp.where(((inwc >> jnp.uint8(d)) & jnp.uint8(1)) != jnp.uint8(0), jnp.int16(4), jnp.int16(0))
            for d in range(8)
        ]

        def _cond(st):
            it, chg, _, _, _ = st
            return (chg != jnp.int32(0)) & (it < jnp.int32(max_iters))

        def _body(st):
            it, _, cur_c, cur_p, cur_v = st
            new_c = cur_c
            new_p = cur_p
            new_v = cur_v
            for d in range(8):
                src_c = cost_out[b, nb_idx[d]]
                src_v = cvis_out[b, nb_idx[d]]
                if has_max_tu:
                    cand_raw = src_c + st_d[d]
                    cand = jnp.where(ok_d[d] & (src_c <= mt) & (cand_raw <= mt), cand_raw, inf)
                else:
                    cand = jnp.where(ok_d[d] & (src_c < inf), src_c + st_d[d], inf)
                better = cand < new_c
                new_c = jnp.where(better, cand, new_c)
                new_p = jnp.where(better, jnp.int8(d), new_p)
                new_v = jnp.where(better, src_v + rf, new_v)
            plt.debug_barrier()
            cost_out[b, idx] = new_c
            cvis_out[b, idx] = new_v
            plt.debug_barrier()
            any_chg = jnp.sum((new_c != cur_c).astype(jnp.int32))
            return it + jnp.int32(1), any_chg, new_c, new_p, new_v

        act_b = act_ref[b] != jnp.uint8(0)
        go0 = ((act_b & (mt > jnp.int16(0))) if has_max_tu else act_b).astype(jnp.int32)
        _, _, _, p_fin, _ = jax.lax.while_loop(_cond, _body, (jnp.int32(0), go0, c0, p0, v0))
        pdir_out[b, idx] = p_fin

    return kernel


def _launch_fast_reachable_batched(cost0, pdir0, cvis0, inok, inwc, rf, maxtu, act, *, h: int, w: int, npad: int, max_iters: int, has_max_tu: bool):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(cost0.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_fast_reachable_kernel(h=h, w=w, npad=npad, max_iters=max_iters, has_max_tu=has_max_tu)
    c_out, p_out, v_out = pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, npad), jnp.int16),
            jax.ShapeDtypeStruct((b, npad), jnp.int8),
            jax.ShapeDtypeStruct((b, npad), jnp.int16),
        ),
        grid=(b,),
        in_specs=[any_s] * 8,
        out_specs=[any_s] * 3,
        compiler_params=plt.CompilerParams(num_warps=4, num_stages=1),
        name=f"jaxcom_fast_reach_h{h}_w{w}_mt{int(has_max_tu)}",
    )(
        cost0.astype(jnp.int16), pdir0.astype(jnp.int8), cvis0.astype(jnp.int16),
        inok.astype(jnp.uint8), inwc.astype(jnp.uint8), rf.astype(jnp.int16), maxtu.astype(jnp.int32), act.astype(jnp.uint8),
    )
    n = h * w
    return c_out[:, :n], p_out[:, :n], v_out[:, :n]


def pallas_fast_reachable_nodes(
    cost0: jnp.ndarray,
    pdir0: jnp.ndarray,
    cvis0: jnp.ndarray,
    in_ok_bits: jnp.ndarray,
    in_wc_bits: jnp.ndarray,
    rf_flat: jnp.ndarray,
    h: int,
    w: int,
    active: jnp.ndarray | None = None,
    max_iters: int = 128,
    max_tu: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """FAST-2 GPU-parallel shortest path + `(cost, flat)` node ordering (no Dijkstra, no introsort)."""
    n = h * w
    npad = _pad_pow2(n)
    pad_n = npad - n
    c0_p = jnp.pad(cost0.reshape(-1).astype(jnp.int16), (0, pad_n), constant_values=jnp.int16(20000))
    p0_p = jnp.pad(pdir0.reshape(-1).astype(jnp.int8), (0, pad_n), constant_values=jnp.int8(-1))
    v0_p = jnp.pad(cvis0.reshape(-1).astype(jnp.int16), (0, pad_n), constant_values=jnp.int16(0))
    ok_p = jnp.pad(in_ok_bits.reshape(-1).astype(jnp.uint8), (0, pad_n), constant_values=jnp.uint8(0))
    wc_p = jnp.pad(in_wc_bits.reshape(-1).astype(jnp.uint8), (0, pad_n), constant_values=jnp.uint8(0))
    rf_p = jnp.pad(rf_flat.reshape(-1).astype(jnp.int16), (0, pad_n), constant_values=jnp.int16(0))
    has_mt = max_tu is not None
    mt_i = jnp.asarray(max_tu, dtype=jnp.int32) if has_mt else jnp.int32(20000)
    act = jnp.bool_(True) if active is None else jnp.asarray(active, dtype=jnp.bool_)

    key = ("fast_reach", h, w, npad, int(max_iters), has_mt)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            res = _launch_fast_reachable_batched(*(a[None] for a in args), h=h, w=w, npad=npad, max_iters=int(max_iters), has_max_tu=has_mt)
            return tuple(x[0] for x in res)

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_fast_reachable_batched(*b_args, h=h, w=w, npad=npad, max_iters=int(max_iters), has_max_tu=has_mt), (True, True, True)

        _CACHE[key] = _op
        op = _op

    c_flat, p_flat, v_flat = op(c0_p, p0_p, v0_p, ok_p, wc_p, rf_p, mt_i, act)
    en_flat = jnp.where(c_flat < jnp.int16(20000), c_flat >> jnp.int16(1), jnp.int16(20000))
    all_t = jnp.arange(n, dtype=jnp.int32)
    nord = jnp.minimum(c_flat.astype(jnp.int32), jnp.int32(20000)) * jnp.int32(n) + all_t
    return c_flat.reshape(h, w), p_flat.reshape(h, w), en_flat.reshape(h, w), v_flat.reshape(h, w), nord


# ---------------------------------------------------------------------------
# FAST-3 (`brutal_fast_2d`): 2D tile-level `hasTileSight` attack position kernel
# ---------------------------------------------------------------------------

def _make_best_attack_pos_2d_kernel(*, h: int, w: int, n_e: int, n_a: int):
    """Grid `(B, n_tiles)` Pallas Triton kernel for FAST-3 2D `hasTileSight` attack score."""
    from jax.experimental import pallas as pl

    def kernel(
        ps_ref,        # (B, n_tiles, n_e) float32
        epos_ref,      # (B, n_e, 2) int32
        apos_ref,      # (B, n_a, 2) int32
        aoth_ref,      # (B, n_a) uint8
        ter_ref,       # (B, H, W) uint8
        is_wd_ref,     # (B, H, W) uint8
        sc_out_ref,    # (B, n_tiles) float32
    ):
        b = pl.program_id(0)
        p = pl.program_id(1)
        sc_out_ref[b, p] = jnp.float32(0.0)

        ub = jnp.float32(0.0)
        for e_u in range(n_e):
            ub = jnp.maximum(ub, ps_ref[b, p, e_u])

        @pl.when(ub > jnp.float32(0.0))
        def _run():
            py = p // jnp.int32(w)
            px = p - py * jnp.int32(w)
            _hts = _make_has_tile_sight_helper(ter_ref, is_wd_ref, b, h, w)

            def _e_body(e, best_p):
                ps_e = ps_ref[b, p, e]

                def _eval_e(bp):
                    ey = epos_ref[b, e, 0]
                    ex = epos_ref[b, e, 1]
                    aey = ey - py
                    aex = ex - px
                    len2 = aey * aey + aex * aex
                    harm_i = jnp.int32(0)
                    for ai in range(n_a):
                        a_on = aoth_ref[b, ai] != jnp.uint8(0)
                        apy = apos_ref[b, ai, 0] - py
                        apx = apos_ref[b, ai, 1] - px
                        dot = apy * aey + apx * aex
                        cross = apy * aex - apx * aey
                        hit = a_on & (dot > jnp.int32(0)) & (dot < len2) & ((jnp.int32(4) * cross * cross) <= len2)
                        harm_i = harm_i | hit.astype(jnp.int32)
                    ok_h = harm_i == jnp.int32(0)
                    ok_s = jax.lax.cond(ok_h, lambda _: _hts(px, py, ex, ey), lambda _: ok_h, None)
                    return jnp.where(ok_h & ok_s, ps_e, bp)

                return jax.lax.cond(ps_e > best_p, _eval_e, lambda bp: bp, best_p)

            sc_out_ref[b, p] = jax.lax.fori_loop(0, n_e, _e_body, jnp.float32(0.0))

    return kernel


def _launch_best_attack_pos_2d_batched(ps, epos, apos, aoth, ter, is_wd, *, h: int, w: int, n_e: int, n_a: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(ps.shape[0])
    n_tiles = h * w
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_best_attack_pos_2d_kernel(h=h, w=w, n_e=n_e, n_a=n_a)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.float32),
        grid=(b, n_tiles),
        in_specs=[any_s] * 6,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        name=f"jaxcom_best_atk2d_h{h}_w{w}_ne{n_e}",
    )(
        ps.astype(jnp.float32), epos.astype(jnp.int32), apos.astype(jnp.int32),
        aoth.astype(jnp.uint8), ter.astype(jnp.uint8), is_wd.astype(jnp.uint8),
    )


def pallas_best_attack_pos_2d_scores(pair_score, e_pos, a_pos_all, a_alive_other, ter, is_w_door, h: int, w: int) -> jnp.ndarray:
    """FAST-3 GPU Pallas Triton 2D `hasTileSight` per-tile attack score array `(n_tiles,)`."""
    n_e = int(pair_score.shape[1])
    n_a = int(a_pos_all.shape[0])
    key = ("best_atk_2d", h, w, n_e, n_a)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(*args):
            return _launch_best_attack_pos_2d_batched(*(a[None] for a in args), h=h, w=w, n_e=n_e, n_a=n_a)[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, *args):
            b_args = tuple(
                a if is_b else jnp.broadcast_to(a[None], (axis_size,) + a.shape)
                for a, is_b in zip(args, in_batched)
            )
            return _launch_best_attack_pos_2d_batched(*b_args, h=h, w=w, n_e=n_e, n_a=n_a), True

        _CACHE[key] = _op
        op = _op
    return op(pair_score, e_pos, a_pos_all, a_alive_other, ter, is_w_door)


# ---------------------------------------------------------------------------
# Plan C v2 Opt 1: Pool-indexed warp-parallel popcount kernels (0 los_bits copy!)
# ---------------------------------------------------------------------------

def _swar_popcount_u32(x: jnp.ndarray) -> jnp.ndarray:
    x = x - ((x >> jnp.uint32(1)) & jnp.uint32(0x55555555))
    x = (x & jnp.uint32(0x33333333)) + ((x >> jnp.uint32(2)) & jnp.uint32(0x33333333))
    x = (x + (x >> jnp.uint32(4))) & jnp.uint32(0x0F0F0F0F)
    return ((x * jnp.uint32(0x01010101)) >> jnp.uint32(24)).astype(jnp.int32)


def _make_popcount_vis8_topk_pool_kernel(*, n_tiles: int, nw: int, wpad: int, k_top: int):
    """Grid `(B, K)` warp-parallel 8-dir popcount reading shared `pool_los_bits[map_id]` directly."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    def kernel(
        pool_los_ref,  # (M, n_tiles, nw) uint32 (UNBATCHED shared pool!)
        cone_ref,      # (n_tiles, 8, nw) uint32 (UNBATCHED static cone table!)
        map_id_ref,    # (B,) int32
        k_idx_ref,     # (B, K) int32
        k_val_ref,     # (B, K) uint8
        stale_ref,     # (B, nw) uint32
        act_ref,       # (B,) uint8
        out_dir_ref,   # (B, K) int32
        out_val_ref,   # (B, K) float32
    ):
        b = pl.program_id(0)
        k = pl.program_id(1)
        out_dir_ref[b, k] = jnp.int32(0)
        out_val_ref[b, k] = jnp.float32(0.0)
        go = (act_ref[b] != jnp.uint8(0)) & (k_val_ref[b, k] != jnp.uint8(0))

        @pl.when(go)
        def _run():
            mid = map_id_ref[b]
            tile = k_idx_ref[b, k]
            lane = jax.lax.broadcasted_iota(jnp.int32, (wpad,), 0)
            inw = lane < jnp.int32(nw)
            w_s = jnp.where(inw, lane, jnp.int32(0))
            los_w = plt.load(pool_los_ref.at[mid, tile, w_s], mask=inw, other=jnp.uint32(0))
            st_w = plt.load(stale_ref.at[b, w_s], mask=inw, other=jnp.uint32(0))
            ls = los_w & st_w

            best_d = jnp.int32(0)
            best_v = jnp.int32(-1)
            for d in range(8):
                cw = plt.load(cone_ref.at[tile, d, w_s], mask=inw, other=jnp.uint32(0))
                cnt = jnp.sum(_swar_popcount_u32(ls & cw))
                better = cnt > best_v
                best_d = jnp.where(better, jnp.int32(d), best_d)
                best_v = jnp.where(better, cnt, best_v)
            out_dir_ref[b, k] = best_d
            out_val_ref[b, k] = jnp.maximum(best_v, jnp.int32(0)).astype(jnp.float32)

    return kernel


def _launch_popcount_vis8_topk_pool(pool_los, cone_tbl, map_id, k_idxs, k_valid, stale_bits, act, *, n_tiles: int, nw: int, wpad: int, k_top: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(map_id.shape[0])
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_popcount_vis8_topk_pool_kernel(n_tiles=n_tiles, nw=nw, wpad=wpad, k_top=k_top)
    return pl.pallas_call(
        kern,
        out_shape=(
            jax.ShapeDtypeStruct((b, k_top), jnp.int32),
            jax.ShapeDtypeStruct((b, k_top), jnp.float32),
        ),
        grid=(b, k_top),
        in_specs=[any_s] * 7,
        out_specs=[any_s] * 2,
        compiler_params=plt.CompilerParams(num_warps=2 if wpad <= 64 else 4, num_stages=1),
        name=f"jaxcom_pop8_pool_t{n_tiles}_k{k_top}",
    )(
        pool_los, cone_tbl, map_id.astype(jnp.int32), k_idxs.astype(jnp.int32),
        k_valid.astype(jnp.uint8), stale_bits.astype(jnp.uint32), act.astype(jnp.uint8),
    )


def pallas_popcount_vis8_topk_pool(
    pool_los_bits: jnp.ndarray,
    cone_tbl: jnp.ndarray,
    map_id: jnp.ndarray,
    k_idxs: jnp.ndarray,
    k_valid: jnp.ndarray,
    stale_bits: jnp.ndarray,
    active: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fused 8-dir popcount for top-K candidates reading shared `pool_los_bits[map_id]` directly."""
    n_tiles = int(pool_los_bits.shape[1])
    nw = int(pool_los_bits.shape[2])
    wpad = max(32, _pad_pow2(nw))
    k_top = int(k_idxs.shape[0])
    key = ("pop8_pool", int(pool_los_bits.shape[0]), n_tiles, nw, wpad, k_top)
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(pl_b, ct, mid, ki, kv, sb, ac):
            d_o, v_o = _launch_popcount_vis8_topk_pool(
                pl_b, ct, mid[None], ki[None], kv[None], sb[None], ac[None],
                n_tiles=n_tiles, nw=nw, wpad=wpad, k_top=k_top,
            )
            return d_o[0], v_o[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, pl_b, ct, mid, ki, kv, sb, ac):
            assert not in_batched[0], "pool_los_bits must be unbatched shared pool"
            assert not in_batched[1], "cone_tbl must be unbatched static table"
            mid_b = mid if in_batched[2] else jnp.broadcast_to(mid[None], (axis_size,) + mid.shape)
            ki_b = ki if in_batched[3] else jnp.broadcast_to(ki[None], (axis_size,) + ki.shape)
            kv_b = kv if in_batched[4] else jnp.broadcast_to(kv[None], (axis_size,) + kv.shape)
            sb_b = sb if in_batched[5] else jnp.broadcast_to(sb[None], (axis_size,) + sb.shape)
            ac_b = ac if in_batched[6] else jnp.broadcast_to(ac[None], (axis_size,) + ac.shape)
            return _launch_popcount_vis8_topk_pool(
                pl_b, ct, mid_b, ki_b, kv_b, sb_b, ac_b,
                n_tiles=n_tiles, nw=nw, wpad=wpad, k_top=k_top,
            ), (True, True)

        _CACHE[key] = _op
        op = _op
    return op(pool_los_bits, cone_tbl, map_id, k_idxs, k_valid, stale_bits, active)


def _make_popcount_masked_rows_pool_kernel(*, n_tiles: int, nw: int, wpad: int, tiles_per_cta: int):
    """Grid `(B, n_chunks)` warp-parallel popcount of `pool_los_bits[map_id, t] & word_mask` ONLY where `tile_mask[t]`."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    def kernel(
        pool_los_ref,  # (M, n_tiles, nw) uint32 (UNBATCHED)
        map_id_ref,    # (B,) int32
        tmask_ref,     # (B, n_tiles) uint8
        wmask_ref,     # (B, nw) uint32
        act_ref,       # (B,) uint8
        out_ref,       # (B, n_tiles) float32
    ):
        b = pl.program_id(0)
        cg = pl.program_id(1)
        t0 = cg * jnp.int32(tiles_per_cta)
        go_b = act_ref[b] != jnp.uint8(0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (wpad,), 0)
        inw = lane < jnp.int32(nw)
        w_s = jnp.where(inw, lane, jnp.int32(0))
        mid = map_id_ref[b]
        wm = plt.load(wmask_ref.at[b, w_s], mask=inw, other=jnp.uint32(0))

        def _tile_step(j, _):
            t = t0 + j
            @pl.when(t < jnp.int32(n_tiles))
            def _inb():
                out_ref[b, t] = jnp.float32(0.0)
                @pl.when(go_b & (tmask_ref[b, t] != jnp.uint8(0)))
                def _eval():
                    lw = plt.load(pool_los_ref.at[mid, t, w_s], mask=inw, other=jnp.uint32(0))
                    cnt = jnp.sum(_swar_popcount_u32(lw & wm))
                    out_ref[b, t] = cnt.astype(jnp.float32)
            return None

        jax.lax.fori_loop(jnp.int32(0), jnp.int32(tiles_per_cta), _tile_step, None)

    return kernel


def _launch_popcount_masked_rows_pool(pool_los, map_id, tile_mask, word_mask, act, *, n_tiles: int, nw: int, wpad: int, tiles_per_cta: int):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    b = int(map_id.shape[0])
    n_chunks = (n_tiles + tiles_per_cta - 1) // tiles_per_cta
    any_s = pl.BlockSpec(memory_space=pl.ANY)
    kern = _make_popcount_masked_rows_pool_kernel(n_tiles=n_tiles, nw=nw, wpad=wpad, tiles_per_cta=tiles_per_cta)
    return pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((b, n_tiles), jnp.float32),
        grid=(b, n_chunks),
        in_specs=[any_s] * 5,
        out_specs=any_s,
        compiler_params=plt.CompilerParams(num_warps=2 if wpad <= 64 else 4, num_stages=1),
        name=f"jaxcom_popmask_pool_t{n_tiles}",
    )(
        pool_los, map_id.astype(jnp.int32), tile_mask.astype(jnp.uint8),
        word_mask.astype(jnp.uint32), act.astype(jnp.uint8),
    )


def pallas_popcount_masked_rows_pool(
    pool_los_bits: jnp.ndarray,
    map_id: jnp.ndarray,
    tile_mask: jnp.ndarray,
    word_mask: jnp.ndarray,
    active: jnp.ndarray,
    *,
    tiles_per_cta: int = 16,
) -> jnp.ndarray:
    """Compute `popcount(pool_los_bits[map_id, t] & word_mask)` ONLY on tiles with `tile_mask[t]=True`."""
    n_tiles = int(pool_los_bits.shape[1])
    nw = int(pool_los_bits.shape[2])
    wpad = max(32, _pad_pow2(nw))
    key = ("popmask_pool", int(pool_los_bits.shape[0]), n_tiles, nw, wpad, int(tiles_per_cta))
    op = _CACHE.get(key)
    if op is None:
        @custom_vmap
        def _op(pl_b, mid, tm, wm, ac):
            return _launch_popcount_masked_rows_pool(
                pl_b, mid[None], tm[None], wm[None], ac[None],
                n_tiles=n_tiles, nw=nw, wpad=wpad, tiles_per_cta=int(tiles_per_cta),
            )[0]

        @_op.def_vmap
        def _op_vmap(axis_size, in_batched, pl_b, mid, tm, wm, ac):
            assert not in_batched[0], "pool_los_bits must be unbatched shared pool"
            mid_b = mid if in_batched[1] else jnp.broadcast_to(mid[None], (axis_size,) + mid.shape)
            tm_b = tm if in_batched[2] else jnp.broadcast_to(tm[None], (axis_size,) + tm.shape)
            wm_b = wm if in_batched[3] else jnp.broadcast_to(wm[None], (axis_size,) + wm.shape)
            ac_b = ac if in_batched[4] else jnp.broadcast_to(ac[None], (axis_size,) + ac.shape)
            return _launch_popcount_masked_rows_pool(
                pl_b, mid_b, tm_b, wm_b, ac_b,
                n_tiles=n_tiles, nw=nw, wpad=wpad, tiles_per_cta=int(tiles_per_cta),
            ), True

        _CACHE[key] = _op
        op = _op
    return op(pool_los_bits, map_id, tile_mask, word_mask, active)





