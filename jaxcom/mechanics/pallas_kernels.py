"""Pallas (Triton backend) GPU kernels for the hot ray-casting loops of the full game (pure performance).

Every kernel reproduces its jnp reference bit-for-bit (same integer sample coordinates, same integer / float
operations); the jnp reference stays the implementation on CPU / TPU and when ``JAXCOM_PALLAS=0``.

Exactness notes (checked exhaustively for every centre / offset on maps up to 64x64, ptools/blastcheck.py):
  * DDA samples ``floor((u + 0.5) + d * t)`` and blast samples ``round(c + t * (y - c))`` give the same integers
    with or without FMA contraction, and the blast samples never hit an exact .5 tie, so
    ``floor(x + 0.5) == round_half_even(x)`` there.
"""

from __future__ import annotations

import os

import numpy as np
import jax
import jax.numpy as jnp

_ENV_FLAG = os.environ.get("JAXCOM_PALLAS", "1") != "0"
_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"   # CPU unit tests of the kernels only


def pallas_enabled() -> bool:
    """Static (trace-time) switch: Pallas kernels only on the GPU backend."""
    if not _ENV_FLAG:
        return False
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # pragma: no cover
        return False


def _tparams(num_warps: int):
    from jax.experimental.pallas import triton as plt
    return plt.CompilerParams(num_warps=num_warps, num_stages=1)


def _barrier():
    """Block-wide barrier between a store and dependent loads of other lanes (no-op in sequential interpret mode)."""
    if not _INTERPRET:
        from jax.experimental.pallas import triton as plt
        plt.debug_barrier()


def _pad_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


# ---------------------------------------------------------------------------------------------------------------
# Edge-wall HE blast penalty (edge_walls.blast_edge_penalty)
# ---------------------------------------------------------------------------------------------------------------
_N_BLAST = 24
_BLAST_TS = [float(v) for v in np.linspace(0.0, 1.0, _N_BLAST + 2, dtype=np.float32)]


def _blast_vals(he_ref, cy, cx, ty, tx, L: int, h: int, w: int):
    """(L,) float32 edge-wall blast penalty of the ray centre -> (ty, tx) (per-lane integer tile coordinates)."""
    cyf = cy.astype(jnp.float32)
    cxf = cx.astype(jnp.float32)
    dyf = ty.astype(jnp.float32) - cyf
    dxf = tx.astype(jnp.float32) - cxf
    py = jnp.zeros((L,), jnp.int32) + cy
    px = jnp.zeros((L,), jnp.int32) + cx
    pc = he_ref[py * w + px]
    acc = jnp.zeros((L,), jnp.int32)
    for k in range(1, _N_BLAST + 2):
        t = jnp.float32(_BLAST_TS[k])
        qy = jnp.clip(jnp.floor(cyf + t * dyf + jnp.float32(0.5)).astype(jnp.int32), 0, h - 1)
        qx = jnp.clip(jnp.floor(cxf + t * dxf + jnp.float32(0.5)).astype(jnp.int32), 0, w - 1)
        qc = he_ref[qy * w + qx]
        dy = jnp.clip(qy - py, -1, 1)
        dx = jnp.clip(qx - px, -1, 1)
        vsh = jnp.where(dy < 0, 0, 16)          # side 0 (N) / 2 (S), 8 bits per side
        hsh = jnp.where(dx > 0, 8, 24)          # side 1 (E) / 3 (W)
        pv = (pc >> vsh) & 255
        ph = (pc >> hsh) & 255
        qhb = (qc >> (32 - hsh)) & 255          # 4 - hd
        qvb = (qc >> (16 - vsh)) & 255          # 2 - vd
        orth_v = (dx == 0) & (dy != 0)
        orth_h = (dy == 0) & (dx != 0)
        diag = (dx != 0) & (dy != 0)
        blk = jnp.where(orth_v, pv, jnp.where(orth_h, ph, jnp.where(diag, (pv + qhb) // 2 + (ph + qvb) // 2, 0)))
        acc = acc + blk
        pc, py, px = qc, qy, qx
    return jnp.float32(2.0) * acc.astype(jnp.float32)


def _blast_kernel_factory(h: int, w: int, npad: int):
    def kernel(he_ref, c_ref, o_ref):
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        ty = idx // w
        tx = idx - ty * w
        o_ref[...] = _blast_vals(he_ref, c_ref[0], c_ref[1], ty, tx, npad, h, w)

    return kernel


_BLAST_CHUNK = 1024


def _blast_win_kernel_factory(h: int, w: int, nout: int, r: int):
    from jax.experimental import pallas as pl

    n = h * w
    wl = _pad_pow2(2 * r + 1)
    L = wl * wl

    def kernel(he_ref, c_ref, o_ref):
        cy = c_ref[0]
        cx = c_ref[1]
        full = c_ref[2]
        o_ref[...] = jnp.zeros((nout,), jnp.float32)
        _barrier()

        @pl.when(full == 0)
        def _window():
            lane = jax.lax.broadcasted_iota(jnp.int32, (L,), 0)
            oy = lane // wl - r
            ox = lane - (lane // wl) * wl - r
            ty = cy + oy
            tx = cx + ox
            ok = (oy <= r) & (ox <= r) & (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
            v = _blast_vals(he_ref, cy, cx, jnp.clip(ty, 0, h - 1), jnp.clip(tx, 0, w - 1), L, h, w)
            _store(o_ref, jnp.where(ok, ty * w + tx, n), v, ok)

        @pl.when(full != 0)
        def _full():
            for c in range((n + _BLAST_CHUNK - 1) // _BLAST_CHUNK):
                idx = c * _BLAST_CHUNK + jax.lax.broadcasted_iota(jnp.int32, (_BLAST_CHUNK,), 0)
                ok = idx < n
                ty = idx // w
                tx = idx - ty * w
                v = _blast_vals(he_ref, cy, cx, ty, tx, _BLAST_CHUNK, h, w)
                _store(o_ref, jnp.where(ok, idx, n), v, ok)

    return kernel


def _store(o_ref, idx, val, mask):
    from jax.experimental.pallas import triton as plt
    plt.store(o_ref.at[idx], val, mask=mask)


def blast_edge_penalty_window_pallas(he4: jnp.ndarray, center: jnp.ndarray, full: jnp.ndarray, r: int) -> jnp.ndarray:
    """edge_walls._blast_edge_penalty_windowed in one kernel: the blast_edge_penalty values on the (2r+1)^2 window
    around `center` (0 elsewhere), or on the whole map where `full` (per game, no batch-wide conditional)."""
    from jax.experimental import pallas as pl

    _, h, w = he4.shape
    n = h * w
    npad = _pad_pow2(n)
    nout = _pad_pow2(n + 1)
    he = he4.astype(jnp.int32).reshape(4, n)
    packed = he[0] | (he[1] << 8) | (he[2] << 16) | (he[3] << 24)
    packed = jnp.pad(packed, (0, npad - n))
    c3 = jnp.stack([center[0].astype(jnp.int32), center[1].astype(jnp.int32), jnp.asarray(full).astype(jnp.int32)])
    out = pl.pallas_call(
        _blast_win_kernel_factory(h, w, nout, int(r)),
        out_shape=jax.ShapeDtypeStruct((nout,), jnp.float32),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_blast_edge_win",
    )(packed, c3)
    return out[:n].reshape(h, w)


def blast_edge_penalty_pallas(he4: jnp.ndarray, center: jnp.ndarray) -> jnp.ndarray:
    """he4: (4, H, W) int HE_Block per side [N, E, S, W]; center (2,) int. Returns (H, W) float32 penalty
    identical to edge_walls.blast_edge_penalty."""
    from jax.experimental import pallas as pl

    _, h, w = he4.shape
    n = h * w
    npad = _pad_pow2(n)
    he = he4.astype(jnp.int32).reshape(4, n)
    packed = he[0] | (he[1] << 8) | (he[2] << 16) | (he[3] << 24)
    packed = jnp.pad(packed, (0, npad - n))
    out = pl.pallas_call(
        _blast_kernel_factory(h, w, npad),
        out_shape=jax.ShapeDtypeStruct((npad,), jnp.float32),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_blast_edge",
    )(packed, center.astype(jnp.int32))
    return out[:n].reshape(h, w)


# ---------------------------------------------------------------------------------------------------------------
# Unit field of view, DDA path of los.fast_unit_tile_visibility (maps > 16x16), incl. edge walls / smoke / dark
# ---------------------------------------------------------------------------------------------------------------
_DDA22 = [float(v) for v in np.linspace(0.0, 1.0, 22, dtype=np.float32)]   # [0, 20 interior samples, 1]
_FOV_SOLID = 1          # bit 0: LOS-blocking full-tile object (TILE_FULL_WALL / TILE_DOOR_CLOSED) == edge B_SELF
_FOV_EDGE_MASK = 0x1FE  # bits 1..8: edge-wall B_LOS (1..4) and B_NB (5..8) bits
_FOV_DARK = 1 << 9      # bit 9: eff_shade > MAX_DARKNESS_TO_SEE_UNITS
_FOV_SMOKE_SH = 16      # bits 16..23: smoke // 3


_FOV_M = 512            # lanes per unit: the 90-degree cone x radius-20 disc has <= 335 tiles (incl. own tile)
_FOV_OFF_BIAS = 32
_FOV_OWN_LANE = _FOV_M - 1


def _fov_cone_table() -> np.ndarray:
    """(8 * _FOV_M,) int32: per facing, the (dy, dx) offsets of the 90-degree view cone within distance 20,
    encoded (dy + 32) * 64 + (dx + 32); -1 = unused lane. Only these tiles can be visible (besides the own-tile
    rule), so the kernel evaluates them instead of every map tile (same per-tile arithmetic, bit-exact)."""
    r = np.arange(-20, 21)
    dy, dx = np.meshgrid(r, r, indexing="ij")
    adx, ady = np.abs(dx), np.abs(dy)
    rng = dy * dy + dx * dx <= 400
    cones = [(dy <= 0) & (adx <= -dy), (dy <= 0) & (dx >= 0), (dx >= 0) & (ady <= dx), (dy >= 0) & (dx >= 0),
             (dy >= 0) & (adx <= dy), (dy >= 0) & (dx <= 0), (dx <= 0) & (ady <= -dx), (dy <= 0) & (dx <= 0)]
    tab = np.full((8, _FOV_M), -1, np.int32)
    for f, c in enumerate(cones):
        sel = c & rng
        code = ((dy[sel] + _FOV_OFF_BIAS) * 64 + (dx[sel] + _FOV_OFF_BIAS)).astype(np.int32)
        assert code.size < _FOV_OWN_LANE
        tab[f, :code.size] = code
    return tab.reshape(-1)


def _fov_kernel_factory(h, w, npad, use_edges, use_dark, near_smoke_halving, oxce_night, use_smoke=True):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = h * w
    nout = _pad_pow2(n + 1)
    M = _FOV_M

    def kernel(tile_ref, unit_ref, tab_ref, o_ref):
        uy = unit_ref[0]
        ux = unit_ref[1]
        facing = unit_ref[2]
        uflags = unit_ref[3]
        alive = (uflags & 1) != 0
        darkvis = (uflags & 2) != 0
        o_ref[...] = jnp.zeros((nout,), jnp.int8)
        _barrier()

        @pl.when(alive)       # dead units see nothing: skip the rays
        def _live():
            lane = jax.lax.broadcasted_iota(jnp.int32, (M,), 0)
            code = tab_ref[jnp.clip(facing, 0, 7) * M + lane]
            dy = code // 64 - _FOV_OFF_BIAS
            dx = code - (code // 64) * 64 - _FOV_OFF_BIAS
            ty = uy + dy
            tx = ux + dx
            inmap = (code >= 0) & (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
            idx = jnp.where(inmap, ty * w + tx, 0)
            d2 = dy * dy + dx * dx
            dist = jnp.sqrt(d2.astype(jnp.float32) + jnp.float32(1e-6))
            u_flat = uy * w + ux
            ayf = uy.astype(jnp.float32) + jnp.float32(0.5)
            axf = ux.astype(jnp.float32) + jnp.float32(0.5)
            dyf = dy.astype(jnp.float32)
            dxf = dx.astype(jnp.float32)
            wall = jnp.zeros((M,), jnp.bool_)
            if use_edges:
                py = jnp.zeros((M,), jnp.int32) + uy
                px = jnp.zeros((M,), jnp.int32) + ux
                pc = tile_ref[jnp.clip(py * w + px, 0, npad - 1)]
                edge = jnp.zeros((M,), jnp.bool_)
            if use_smoke:
                prev_r = jnp.full((M,), -1, jnp.int32)
                pen = jnp.zeros((M,), jnp.float32)
            k_end = 22 if use_edges else 21
            for k in range(1, k_end):
                t = jnp.float32(_DDA22[k])
                sy = jnp.clip(jnp.floor(ayf + dyf * t).astype(jnp.int32), 0, h - 1)
                sx = jnp.clip(jnp.floor(axf + dxf * t).astype(jnp.int32), 0, w - 1)
                r = sy * w + sx
                qc = tile_ref[r]
                if use_edges:
                    sdy = jnp.clip(sy - py, -1, 1)
                    sdx = jnp.clip(sx - px, -1, 1)
                    vsh = jnp.where(sdy < 0, 0, 2)
                    hsh = jnp.where(sdx > 0, 1, 3)
                    pv = (pc >> (1 + vsh)) & 1
                    ph = (pc >> (1 + hsh)) & 1
                    qhb = (qc >> (5 - hsh)) & 1          # B_LOS + (4 - hd)
                    qvb = (qc >> (3 - vsh)) & 1          # B_LOS + (2 - vd)
                    nv = (pc >> (5 + vsh)) & 1
                    nh = (pc >> (5 + hsh)) & 1
                    path_v = pv | qhb | nv
                    path_h = ph | qvb | nh
                    orth_v = (sdx == 0) & (sdy != 0)
                    orth_h = (sdy == 0) & (sdx != 0)
                    diag = (sdx != 0) & (sdy != 0)
                    edge = edge | (orth_v & (pv > 0)) | (orth_h & (ph > 0)) | (diag & ((path_v & path_h) > 0))
                    pc, py, px = qc, sy, sx
                if k <= 20:
                    interior = (r != u_flat) & (r != idx)
                    wall = wall | (interior & ((qc & _FOV_SOLID) != 0))
                    if use_smoke:
                        uniq = interior & (r != prev_r)
                        base = ((qc >> _FOV_SMOKE_SH) & 255).astype(jnp.float32)
                        if near_smoke_halving:
                            sd2 = (sy - uy) * (sy - uy) + (sx - ux) * (sx - ux)
                            base = jnp.where(sd2 <= 4, base * jnp.float32(0.5), base)
                        pen = pen + jnp.where(uniq, base, jnp.float32(0.0))
                        prev_r = r
            eff = (dist + pen) if use_smoke else dist
            vis = ((~wall) & (~edge)) if use_edges else (~wall)
            if use_dark:
                own = tile_ref[idx]
                is_dark = (~darkvis) & ((own & _FOV_DARK) != 0)
                maxv = jnp.where(is_dark, jnp.float32(9.0), jnp.float32(20.0))
                if oxce_night and use_smoke:
                    eff = jnp.where(is_dark, dist + pen * (jnp.float32(9.0) / jnp.float32(20.0)), eff)
                vis = vis & (eff <= maxv)
            else:
                vis = vis & (eff <= jnp.float32(20.0))
            vis = (vis | (idx == u_flat)) & alive
            # own-tile rule of the dense kernel (vis | idx == u_flat) & alive, also for off-map unit coordinates
            own_lane = lane == _FOV_OWN_LANE
            own_ok = own_lane & (u_flat >= 0) & (u_flat < n)
            idx = jnp.where(own_lane, jnp.clip(u_flat, 0, npad - 1), idx)
            vis = jnp.where(own_lane, alive, vis)
            ok = (inmap & ~own_lane) | own_ok
            # masked lanes target the scratch tile n (outside the map, sliced away) so interpret mode is exact too
            plt.store(o_ref.at[jnp.where(ok, idx, n)], vis.astype(jnp.int8), mask=ok)

    return kernel


def fov_tile_word(terrain, smoke, eff_shade=None, edge_code=None, use_smoke=True):
    """(npad,) int32 per-tile word read by the FOV kernel (see _FOV_* bits)."""
    from jaxcom.state import TILE_FULL_WALL, TILE_DOOR_CLOSED
    h, w = terrain.shape
    n = h * w
    t = terrain.reshape(-1)
    if use_smoke:
        word = ((t == TILE_FULL_WALL) | (t == TILE_DOOR_CLOSED)).astype(jnp.int32)
        word = word | ((smoke.reshape(-1) // 3).astype(jnp.int32) << _FOV_SMOKE_SH)
    else:
        word = (t == TILE_FULL_WALL).astype(jnp.int32)
    if edge_code is not None:
        word = word | (edge_code.reshape(-1).astype(jnp.int32) & _FOV_EDGE_MASK)
    if eff_shade is not None:
        word = word | jnp.where(eff_shade.reshape(-1) > 9, _FOV_DARK, 0).astype(jnp.int32)
    return jnp.pad(word, (0, _pad_pow2(n) - n))


def fov_units_pallas(terrain, smoke, unit_pos, unit_facing, unit_alive, eff_shade=None, has_darkvision=None,
                     near_smoke_halving=False, oxce_night_smoke_scale=False, edge_code=None, use_smoke=True):
    """(U, H, W) bool: los.fast_unit_tile_visibility (DDA path) for U units at once, bit-exact.
    unit_pos (U, 2), unit_facing/unit_alive/has_darkvision (U,)."""
    from jax.experimental import pallas as pl

    h, w = terrain.shape
    n = h * w
    npad = _pad_pow2(n)
    nout = _pad_pow2(n + 1)
    u = unit_pos.shape[0]
    use_dark = (eff_shade is not None) and (has_darkvision is not None)
    word = fov_tile_word(terrain, smoke, eff_shade if use_dark else None, edge_code, use_smoke=use_smoke)
    dv = jnp.broadcast_to(jnp.asarray(has_darkvision, jnp.bool_), (u,)) if use_dark else jnp.zeros((u,), jnp.bool_)
    flags = unit_alive.astype(jnp.int32) | (dv.astype(jnp.int32) << 1)
    units = jnp.stack([unit_pos[:, 0].astype(jnp.int32), unit_pos[:, 1].astype(jnp.int32),
                       unit_facing.astype(jnp.int32), flags], axis=1)                      # (U, 4)
    out = pl.pallas_call(
        _fov_kernel_factory(h, w, npad, edge_code is not None, use_dark, bool(near_smoke_halving),
                            bool(oxce_night_smoke_scale), use_smoke=bool(use_smoke)),
        out_shape=jax.ShapeDtypeStruct((u, nout), jnp.int8),
        grid=(u,),
        in_specs=[pl.BlockSpec((npad,), lambda i: (0,)), pl.BlockSpec((None, 4), lambda i: (i, 0)),
                  pl.BlockSpec((8 * _FOV_M,), lambda i: (0,))],
        out_specs=pl.BlockSpec((None, nout), lambda i: (i, 0)),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_fov_cone" if use_smoke else "jaxcom_fov_cone_core",
    )(word, units, jnp.asarray(_fov_cone_table()))
    return out[:, :n].reshape(u, h, w) != 0


# ---------------------------------------------------------------------------------------------------------------
# Terrain HE blast ray penalty (explosives.compute_linear_blast_map / compute_blast_attenuation_map)
# ---------------------------------------------------------------------------------------------------------------
# Samples round(c + (k/9) * (y - c)), k = 1..8: 2*k*d = 9*odd is impossible, so no sample is within 1/18 of a .5
# tie and floor(x + 0.5) == round_half_even(x) with or without FMA contraction.
_TB_TS = [float(v) for v in (np.arange(1, 9, dtype=np.float32) / np.float32(9.0))]


def _tblast_kernel_factory(h: int, w: int, npad: int, wall: int, door: int, half: int):
    def kernel(t_ref, c_ref, o_ref):
        cy = c_ref[0]
        cx = c_ref[1]
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        ty = idx // w
        tx = idx - ty * w
        cyf = cy.astype(jnp.float32)
        cxf = cx.astype(jnp.float32)
        dyf = ty.astype(jnp.float32) - cyf
        dxf = tx.astype(jnp.float32) - cxf
        hw = jnp.zeros((npad,), jnp.bool_)
        hc = jnp.zeros((npad,), jnp.bool_)
        for t in _TB_TS:
            tt = jnp.float32(t)
            qy = jnp.clip(jnp.floor(cyf + tt * dyf + jnp.float32(0.5)).astype(jnp.int32), 0, h - 1)
            qx = jnp.clip(jnp.floor(cxf + tt * dxf + jnp.float32(0.5)).astype(jnp.int32), 0, w - 1)
            inter = ~(((qy == cy) & (qx == cx)) | ((qy == ty) & (qx == tx)))
            ts = t_ref[qy * w + qx]
            hw = hw | (inter & ((ts == wall) | (ts == door)))
            hc = hc | (inter & (ts == half))
        o_ref[...] = jnp.where(hw, jnp.float32(90.0), jnp.where(hc, jnp.float32(20.0), jnp.float32(0.0)))

    return kernel


def terrain_blast_penalty_pallas(terrain: jnp.ndarray, center: jnp.ndarray) -> jnp.ndarray:
    """(H, W) float32 in {0, 20, 90}: wall / closed door / half-cover HEBlock on the strictly intermediate samples
    of the 8-sample blast ray centre -> tile, identical to explosives.compute_blast_attenuation_map's penalty."""
    from jax.experimental import pallas as pl
    from jaxcom.state import TILE_FULL_WALL, TILE_DOOR_CLOSED, TILE_HALF_COVER

    h, w = terrain.shape
    n = h * w
    npad = _pad_pow2(n)
    tf = jnp.pad(terrain.reshape(-1).astype(jnp.int32), (0, npad - n))
    out = pl.pallas_call(
        _tblast_kernel_factory(h, w, npad, int(TILE_FULL_WALL), int(TILE_DOOR_CLOSED), int(TILE_HALF_COVER)),
        out_shape=jax.ShapeDtypeStruct((npad,), jnp.float32),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_terrain_blast",
    )(tf, jnp.asarray(center).astype(jnp.int32))
    return out[:n].reshape(h, w)


# ---------------------------------------------------------------------------------------------------------------
# Blaster-bomb missile BFS distance field (equipment.blaster_missile_distance_field): all relaxation sweeps in one
# kernel launch (the jnp version is one fused kernel per sweep). The field ping-pongs through the output buffer;
# a block barrier separates each sweep's store from the next sweep's neighbour loads (one program per field).
# ---------------------------------------------------------------------------------------------------------------
def _bfs_kernel_factory(h: int, w: int, npad: int, iters: int):
    from jax.experimental.pallas import triton as plt

    n = h * w

    def kernel(pass_ref, s_ref, o_ref):
        inf = jnp.float32(64.0)
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        y = idx // w
        x = idx - y * w
        inb = idx < n
        passable = pass_ref[...] != 0
        sy = s_ref[0]
        sx = s_ref[1]
        sy = jnp.where(sy < 0, sy + h, sy)          # jnp .at[] index normalisation, out-of-range -> dropped
        sx = jnp.where(sx < 0, sx + w, sx)
        start = jnp.where((sy >= 0) & (sy < h) & (sx >= 0) & (sx < w), sy * w + sx, -1)
        d = jnp.where(idx == start, jnp.float32(0.0), inf)
        up_ok = inb & (y > 0)
        dn_ok = inb & (y < h - 1)
        lf_ok = x > 0
        rt_ok = x < w - 1

        def nb(ok, off):
            j = jnp.clip(idx + off, 0, npad - 1)
            return jnp.where(ok, o_ref[j], inf)

        for _ in range(iters):
            o_ref[...] = d
            _barrier()
            orth = jnp.minimum(jnp.minimum(nb(up_ok, -w), nb(dn_ok, w)),
                               jnp.minimum(nb(inb & lf_ok, -1), nb(inb & rt_ok, 1))) + jnp.float32(1.0)
            diag = jnp.minimum(jnp.minimum(nb(up_ok & lf_ok, -w - 1), nb(up_ok & rt_ok, -w + 1)),
                               jnp.minimum(nb(dn_ok & lf_ok, w - 1), nb(dn_ok & rt_ok, w + 1))) + jnp.float32(1.4)
            _barrier()
            d = jnp.where(passable, jnp.minimum(d, jnp.minimum(orth, diag)), inf)
        o_ref[...] = d

    return kernel


def blaster_bfs_pallas(passable: jnp.ndarray, start_pos: jnp.ndarray, iters: int) -> jnp.ndarray:
    """(H, W) float32, identical to equipment.blaster_missile_distance_field (passable = not wall / closed door)."""
    from jax.experimental import pallas as pl

    h, w = passable.shape
    n = h * w
    npad = _pad_pow2(n)
    pf = jnp.pad(passable.reshape(-1).astype(jnp.int32), (0, npad - n))
    out = pl.pallas_call(
        _bfs_kernel_factory(h, w, npad, int(iters)),
        out_shape=jax.ShapeDtypeStruct((npad,), jnp.float32),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_blaster_bfs",
    )(pf, jnp.asarray(start_pos).astype(jnp.int32))
    return out[:n].reshape(h, w)


# ---------------------------------------------------------------------------------------------------------------
# Fire / lamp radial light (lighting._jfa_fire_light): the 5 jump-flooding passes x 8 neighbours in ONE kernel
# (the jnp version is ~40 select fusions per call). Same strict-< neighbour order, same sentinel, same rounding.
# ---------------------------------------------------------------------------------------------------------------
_JFA_INF = 10000
_JFA_PACK = 1 << 15


def _jfa_kernel_factory(h: int, w: int, npad: int, power: int):
    from jax.experimental.pallas import triton as plt

    n = h * w
    inf = _JFA_INF

    def kernel(f_ref, o_ref):
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        ys = idx // w
        xs = idx - ys * w
        has_f = (f_ref[...] != 0) & (idx < n)
        cy = jnp.where(has_f, ys, inf)
        cx = jnp.where(has_f, xs, inf)
        for stride in (8, 4, 2, 1, 1):
            o_ref[...] = cy * _JFA_PACK + cx
            _barrier()
            by, bx = cy, cx
            bd2 = (cy - ys) * (cy - ys) + (cx - xs) * (cx - xs)
            for dy in (-stride, 0, stride):
                for dx in (-stride, 0, stride):
                    if dy == 0 and dx == 0:
                        continue
                    ok = (ys + dy >= 0) & (ys + dy < h) & (xs + dx >= 0) & (xs + dx < w) & (idx < n)
                    j = jnp.where(ok, idx + dy * w + dx, 0)
                    code = o_ref[j]
                    ny = jnp.where(ok, code // _JFA_PACK, inf)
                    nx = jnp.where(ok, code - (code // _JFA_PACK) * _JFA_PACK, inf)
                    d2 = (ny - ys) * (ny - ys) + (nx - xs) * (nx - xs)
                    better = d2 < bd2
                    by = jnp.where(better, ny, by)
                    bx = jnp.where(better, nx, bx)
                    bd2 = jnp.where(better, d2, bd2)
            _barrier()
            cy, cx = by, bx
        d2 = ((cy - ys) * (cy - ys) + (cx - xs) * (cx - xs)).astype(jnp.float32)
        # sqrt of an integer is never within float error of a .5 tie, so floor(x + 0.5) == round-half-even(x)
        dist = jnp.floor(jnp.sqrt(d2) + jnp.float32(0.5)).astype(jnp.int32)
        valid = cy < (inf // 2)
        o_ref[...] = jnp.where(valid, jnp.maximum(jnp.int32(0), jnp.int32(power) - dist), jnp.int32(0))

    return kernel


def jfa_fire_light_pallas(fire: jnp.ndarray, power: int) -> jnp.ndarray:
    """(H, W) int32, identical to lighting._jfa_fire_light(fire)."""
    from jax.experimental import pallas as pl

    h, w = fire.shape
    n = h * w
    npad = _pad_pow2(n)
    f = jnp.pad((fire.reshape(-1) > 0).astype(jnp.int32), (0, npad - n))
    out = pl.pallas_call(
        _jfa_kernel_factory(h, w, npad, int(power)),
        out_shape=jax.ShapeDtypeStruct((npad,), jnp.int32),
        compiler_params=_tparams(4),
        interpret=_INTERPRET,
        name="jaxcom_jfa_light",
    )(f)
    return out[:n].reshape(h, w)


# ---------------------------------------------------------------------------------------------------------------
# Single-ray line of sight (los.fast_has_los, DDA path incl. edge walls / smoke / near-smoke halving): one warp per
# ray, lane k evaluates DDA sample k (and re-derives sample k - 1 for the edge transition / duplicate test), then
# lane reductions. vmap over shooters / targets / games becomes the kernel grid.
# ---------------------------------------------------------------------------------------------------------------
_LOS_L = 32


def _los_ts_table() -> np.ndarray:
    """(32,) float32: the 22 DDA parameters [0, 20 interior, 1] exactly as used by los.py / edge_walls.py."""
    from jaxcom.mechanics import edge_walls as _EW
    from jaxcom.mechanics import los as _LOS
    t22 = np.asarray(_EW._DDA_TS, np.float32)
    assert t22.shape == (22,) and np.array_equal(t22[1:21], np.asarray(_LOS._DDA_TS, np.float32))
    tab = np.zeros((_LOS_L,), np.float32)
    tab[:22] = t22
    return tab


def _los_kernel_factory(h: int, w: int, use_edges: bool, near_smoke_halving: bool, use_smoke: bool = True):
    L = _LOS_L

    def kernel(word_ref, p_ref, f_ref, tab_ref, o_ref):
        ay = p_ref[0]
        ax = p_ref[1]
        by = p_ref[2]
        bx = p_ref[3]
        a_flat = p_ref[4]
        b_flat = p_ref[5]
        lim = f_ref[0]
        lane = jax.lax.broadcasted_iota(jnp.int32, (L,), 0)
        t = tab_ref[lane]
        ayf = ay.astype(jnp.float32) + jnp.float32(0.5)
        axf = ax.astype(jnp.float32) + jnp.float32(0.5)
        dyf = by.astype(jnp.float32) - ay.astype(jnp.float32)
        dxf = bx.astype(jnp.float32) - ax.astype(jnp.float32)
        sy = jnp.clip(jnp.floor(ayf + t * dyf).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.floor(axf + t * dxf).astype(jnp.int32), 0, w - 1)
        r = sy * w + sx
        qc = word_ref[r]
        is_int = (lane >= 1) & (lane <= 20)
        interior = is_int & (r != a_flat) & (r != b_flat)
        wall = jnp.max(jnp.where(interior & ((qc & _FOV_SOLID) != 0), 1, 0))
        blocked = wall > 0
        if use_smoke or use_edges:
            tp = tab_ref[jnp.maximum(lane - 1, 0)]
            py = jnp.clip(jnp.floor(ayf + tp * dyf).astype(jnp.int32), 0, h - 1)
            px = jnp.clip(jnp.floor(axf + tp * dxf).astype(jnp.int32), 0, w - 1)
            rp = py * w + px
        if use_smoke:
            hs = p_ref[6] != 0
            prev = jnp.where(lane == 1, -1, rp)
            uniq = interior & (r != prev)
            base = ((qc >> _FOV_SMOKE_SH) & 255).astype(jnp.float32)
            if near_smoke_halving:
                sd2 = (sy - ay) * (sy - ay) + (sx - ax) * (sx - ax)
                base = jnp.where(sd2 <= 4, base * jnp.float32(0.5), base)
            pen = jnp.sum(jnp.where(uniq, base, jnp.float32(0.0)))
            pen = jnp.where(hs, pen, jnp.float32(0.0))
        if use_edges:
            pc = word_ref[rp]
            sdy = jnp.clip(sy - py, -1, 1)
            sdx = jnp.clip(sx - px, -1, 1)
            vsh = jnp.where(sdy < 0, 0, 2)
            hsh = jnp.where(sdx > 0, 1, 3)
            pv = (pc >> (1 + vsh)) & 1
            ph = (pc >> (1 + hsh)) & 1
            qhb = (qc >> (5 - hsh)) & 1
            qvb = (qc >> (3 - vsh)) & 1
            nv = (pc >> (5 + vsh)) & 1
            nh = (pc >> (5 + hsh)) & 1
            path_v = pv | qhb | nv
            path_h = ph | qvb | nh
            orth_v = (sdx == 0) & (sdy != 0)
            orth_h = (sdy == 0) & (sdx != 0)
            diag = (sdx != 0) & (sdy != 0)
            blk = (orth_v & (pv > 0)) | (orth_h & (ph > 0)) | (diag & ((path_v & path_h) > 0))
            is_tr = (lane >= 1) & (lane <= 21)
            blocked = blocked | (jnp.max(jnp.where(is_tr & blk, 1, 0)) > 0)
        d2 = dyf * dyf + dxf * dxf
        dist = jnp.sqrt(d2 + jnp.float32(1e-6))
        eff = (dist + pen) if use_smoke else dist
        ok = (d2 <= jnp.float32(400.0)) & (~blocked) & (eff <= lim)
        res = (a_flat == b_flat) | ok
        o_ref[...] = jnp.zeros((L,), jnp.int32) + res.astype(jnp.int32)

    return kernel


def los_ray_pallas(terrain_flat, smoke_flat, h: int, w: int, a_flat, b_flat, lim_d, has_smoke,
                   near_smoke_halving: bool = False, edge_code=None, use_smoke: bool = True):
    """Scalar bool, identical to the DDA path of los.fast_unit_tile_visibility's sibling los.fast_has_los."""
    from jax.experimental import pallas as pl
    from jaxcom.state import TILE_FULL_WALL, TILE_DOOR_CLOSED

    n = h * w
    npad = _pad_pow2(n)
    t = terrain_flat.reshape(-1)
    if use_smoke:
        word = ((t == TILE_FULL_WALL) | (t == TILE_DOOR_CLOSED)).astype(jnp.int32)
        if has_smoke is not False:
            word = word | ((smoke_flat.reshape(-1) // 3).astype(jnp.int32) << _FOV_SMOKE_SH)
    else:
        word = (t == TILE_FULL_WALL).astype(jnp.int32)
    if edge_code is not None:
        word = word | (edge_code.reshape(-1).astype(jnp.int32) & _FOV_EDGE_MASK)
    word = jnp.pad(word, (0, npad - n))
    a = jnp.asarray(a_flat).astype(jnp.int32)
    b = jnp.asarray(b_flat).astype(jnp.int32)
    hs = jnp.int32(0) if not use_smoke else jnp.asarray(has_smoke, jnp.bool_).astype(jnp.int32)
    p = jnp.stack([a // w, a % w, b // w, b % w, a, b, hs, jnp.int32(0)])
    f = jnp.stack([jnp.asarray(lim_d, jnp.float32), jnp.float32(0.0)])
    out = pl.pallas_call(
        _los_kernel_factory(h, w, edge_code is not None, bool(near_smoke_halving), use_smoke=bool(use_smoke)),
        out_shape=jax.ShapeDtypeStruct((_LOS_L,), jnp.int32),
        compiler_params=_tparams(1),
        interpret=_INTERPRET,
        name="jaxcom_los_ray" if use_smoke else "jaxcom_los_ray_core",
    )(word, p, f, jnp.asarray(_los_ts_table()))
    return out[0] != 0
