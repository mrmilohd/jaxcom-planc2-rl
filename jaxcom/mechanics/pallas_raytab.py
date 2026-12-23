"""FOV Triton kernel driven by the shared precomputed ray program (SPEED_BACKLOG R3.5, ray_tables.py).

Same lanes, tile words and per-sample arithmetic as pallas_kernels._fov_kernel_factory (the cone kernel), but the
per-sample DDA (2 float FMAs + floor + clips + step / interior / uniqueness / near-smoke tests) is replaced by one
coalesced load of a precomputed int32 word per (facing, k, lane). Exact: the sample offsets are translation
invariant (ray_tables.verify() == 0) and for every lane whose target is on the map every sample lies between the
observer and the target, so the clips of the reference are no-ops there; other lanes are never stored.
Enabled with JAXCOM_RAYTAB=1 (default off until timed on the GPU)."""

from __future__ import annotations

import os

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.mechanics import pallas_kernels as PK
from jaxcom.mechanics import ray_tables as RT

_RAYTAB = os.environ.get("JAXCOM_RAYTAB", "0") == "1"


def raytab_enabled() -> bool:
    return _RAYTAB and PK.pallas_enabled()


def _program():
    cone = PK._fov_cone_table()
    return cone, RT.fov_ray_program(PK._FOV_M, PK._FOV_OFF_BIAS, cone.tobytes())


def _fov_rt_kernel_factory(h, w, npad, use_edges, use_dark, near_smoke_halving, oxce_night):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = h * w
    nout = PK._pad_pow2(n + 1)
    M = PK._FOV_M
    NK = RT.N_T - 1

    def kernel(tile_ref, unit_ref, tab_ref, prog_ref, o_ref):
        uy = unit_ref[0]
        ux = unit_ref[1]
        facing = unit_ref[2]
        uflags = unit_ref[3]
        alive = (uflags & 1) != 0
        darkvis = (uflags & 2) != 0
        o_ref[...] = jnp.zeros((nout,), jnp.int8)
        PK._barrier()

        @pl.when(alive)
        def _live():
            lane = jax.lax.broadcasted_iota(jnp.int32, (M,), 0)
            fc = jnp.clip(facing, 0, 7)
            code = tab_ref[fc * M + lane]
            dy = code // 64 - PK._FOV_OFF_BIAS
            dx = code - (code // 64) * 64 - PK._FOV_OFF_BIAS
            ty = uy + dy
            tx = ux + dx
            inmap = (code >= 0) & (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
            idx = jnp.where(inmap, ty * w + tx, 0)
            d2 = dy * dy + dx * dx
            dist = jnp.sqrt(d2.astype(jnp.float32) + jnp.float32(1e-6))
            u_flat = uy * w + ux
            pc = tile_ref[jnp.clip(jnp.zeros((M,), jnp.int32) + u_flat, 0, npad - 1)]
            wall = jnp.zeros((M,), jnp.bool_)
            edge = jnp.zeros((M,), jnp.bool_)
            pen = jnp.zeros((M,), jnp.float32)
            pbase = fc * (NK * M) + lane
            for k in range(1, NK + 1):
                wd = prog_ref[pbase + (k - 1) * M]
                oy = ((wd >> RT.RP_OY) & 63) - 32
                ox = ((wd >> RT.RP_OX) & 63) - 32
                r = jnp.clip((uy + oy) * w + (ux + ox), 0, npad - 1)
                qc = tile_ref[r]
                if use_edges:
                    sdy = ((wd >> RT.RP_SDY) & 3) - 1
                    sdx = ((wd >> RT.RP_SDX) & 3) - 1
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
                    edge = edge | (orth_v & (pv > 0)) | (orth_h & (ph > 0)) | (diag & ((path_v & path_h) > 0))
                if k <= 20:
                    interior = ((wd >> RT.RP_INT) & 1) != 0
                    uniq = ((wd >> RT.RP_UNIQ) & 1) != 0
                    wall = wall | (interior & ((qc & PK._FOV_SOLID) != 0))
                    base = ((qc >> PK._FOV_SMOKE_SH) & 255).astype(jnp.float32)
                    if near_smoke_halving:
                        near = ((wd >> RT.RP_NEAR) & 1) != 0
                        base = jnp.where(near, base * jnp.float32(0.5), base)
                    pen = pen + jnp.where(uniq, base, jnp.float32(0.0))
                pc = qc
            eff = dist + pen
            vis = (~wall) & (~edge)
            if use_dark:
                own = tile_ref[idx]
                is_dark = (~darkvis) & ((own & PK._FOV_DARK) != 0)
                maxv = jnp.where(is_dark, jnp.float32(9.0), jnp.float32(20.0))
                if oxce_night:
                    eff = jnp.where(is_dark, dist + pen * (jnp.float32(9.0) / jnp.float32(20.0)), eff)
                vis = vis & (eff <= maxv)
            else:
                vis = vis & (eff <= jnp.float32(20.0))
            vis = (vis | (idx == u_flat)) & alive
            own_lane = lane == PK._FOV_OWN_LANE
            own_ok = own_lane & (u_flat >= 0) & (u_flat < n)
            idx = jnp.where(own_lane, jnp.clip(u_flat, 0, npad - 1), idx)
            vis = jnp.where(own_lane, alive, vis)
            ok = (inmap & ~own_lane) | own_ok
            plt.store(o_ref.at[jnp.where(ok, idx, n)], vis.astype(jnp.int8), mask=ok)

    return kernel


def fov_units_raytab_pallas(terrain, smoke, unit_pos, unit_facing, unit_alive, eff_shade=None, has_darkvision=None,
                            near_smoke_halving=False, oxce_night_smoke_scale=False, edge_code=None):
    """Drop-in for pallas_kernels.fov_units_pallas (same arguments, same (U, H, W) bool result)."""
    from jax.experimental import pallas as pl

    h, w = terrain.shape
    assert h <= 64 and w <= 64, "ray program is exact for maps up to 64x64"
    n = h * w
    npad = PK._pad_pow2(n)
    nout = PK._pad_pow2(n + 1)
    u = unit_pos.shape[0]
    use_dark = (eff_shade is not None) and (has_darkvision is not None)
    word = PK.fov_tile_word(terrain, smoke, eff_shade if use_dark else None, edge_code)
    dv = jnp.broadcast_to(jnp.asarray(has_darkvision, jnp.bool_), (u,)) if use_dark else jnp.zeros((u,), jnp.bool_)
    flags = unit_alive.astype(jnp.int32) | (dv.astype(jnp.int32) << 1)
    units = jnp.stack([unit_pos[:, 0].astype(jnp.int32), unit_pos[:, 1].astype(jnp.int32),
                       unit_facing.astype(jnp.int32), flags], axis=1)
    cone, prog = _program()
    npg = PK._pad_pow2(prog.shape[0])
    prog = np.pad(prog, (0, npg - prog.shape[0]))
    out = pl.pallas_call(
        _fov_rt_kernel_factory(h, w, npad, edge_code is not None, use_dark, bool(near_smoke_halving),
                               bool(oxce_night_smoke_scale)),
        out_shape=jax.ShapeDtypeStruct((u, nout), jnp.int8),
        grid=(u,),
        in_specs=[pl.BlockSpec((npad,), lambda i: (0,)), pl.BlockSpec((None, 4), lambda i: (i, 0)),
                  pl.BlockSpec((8 * PK._FOV_M,), lambda i: (0,)), pl.BlockSpec((npg,), lambda i: (0,))],
        out_specs=pl.BlockSpec((None, nout), lambda i: (i, 0)),
        compiler_params=PK._tparams(4),
        interpret=PK._INTERPRET,
        name="jaxcom_fov_raytab",
    )(word, units, jnp.asarray(cone), jnp.asarray(prog))
    return out[:, :n].reshape(u, h, w) != 0
