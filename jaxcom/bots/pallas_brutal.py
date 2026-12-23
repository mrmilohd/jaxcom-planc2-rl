"""Pallas (Triton backend) GPU kernels for Brutal AI tactical maps (R5.24, bit-exact).

Two standalone fused single-launch Triton kernels:
  1. `reach_tu_pallas`: replaces `brutal_ai._compute_enemy_reach_tu` (10-iter enemy TU reachability
     + 6-iter friend TU reachability = 16 full-grid pad/min/edge-wall sweeps -> 1 launch each)
     with fused seed scatter, in-register edge-wall move blocking (no external `move_block_masks`
     allocation), and on-device `@pl.when(any_seed)` skip (zero host D2H syncs).
  2. `discover_threat_grid_pallas`: computes `brutal_ai_discover_threat` (8 rays x 10 steps with
     edge-wall Stop_LOS blockage) across the full (H, W) map in 1 single kernel launch with
     on-device `@pl.when(has_reach_ge15)` skip — replacing up to 464 per-tile calls/game
     (pos + 8 move dirs + 49 7x7 cells across 8 units) inside `brutal_ai_action`.

Switches:
  - `JAXCOM_PALLAS=0` or `JAXCOM_PALLAS_BRUTAL=0`: disable (use jnp reference).
  - `JAXCOM_PALLAS_INTERPRET=1`: run Pallas kernels in CPU interpret mode for unit testing.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

from jaxcom.state import TILE_FULL_WALL, TILE_HALF_COVER, TILE_DOOR_CLOSED
from jaxcom.mechanics import edge_walls as EW

_ENV_PALLAS = os.environ.get("JAXCOM_PALLAS", "1") != "0"
_ENV_BRUTAL = os.environ.get("JAXCOM_PALLAS_BRUTAL", "1") != "0"
_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"
_REACH_WARPS = int(os.environ.get("JAXCOM_REACH_WARPS", "4"))
_DISC_WARPS = int(os.environ.get("JAXCOM_DISC_WARPS", "4"))

# OpenXcom 8-direction offsets: 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW
_DIR_OFFS = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def pallas_brutal_enabled() -> bool:
    """Static (trace-time) switch: enabled on GPU unless disabled via env, or when interpret=1."""
    if not (_ENV_PALLAS and _ENV_BRUTAL):
        return False
    if _INTERPRET:
        return True
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # pragma: no cover
        return False


def _tparams(num_warps: int):
    from jax.experimental.pallas import triton as plt
    return plt.CompilerParams(num_warps=num_warps, num_stages=1)


def _barrier():
    """Block-wide barrier between store and dependent neighbour loads (no-op in interpret mode)."""
    if not _INTERPRET:
        from jax.experimental.pallas import triton as plt
        plt.debug_barrier()


def _pad_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


# -------------------------------------------------------------------------------------------------
# Kernel 1: Fused single-launch TU reachability Bellman-Ford (_compute_enemy_reach_tu)
# -------------------------------------------------------------------------------------------------
def _reach_tu_kernel_factory(h: int, w: int, npad: int, n_units: int, iters: int, has_edge: bool):
    from jax.experimental import pallas as pl

    n = h * w
    wall = int(TILE_FULL_WALL)
    half = int(TILE_HALF_COVER)
    b_move = int(EW.B_MOVE)

    def _run_body(t_ref, ey_ref, ex_ref, stu_ref, ec_ref, o_ref):
        idx = jax.lax.broadcasted_iota(jnp.int32, (npad,), 0)
        y = idx // w
        x = idx - y * w
        inb = idx < n
        idx_c = jnp.minimum(idx, n - 1)
        tt = t_ref[idx_c].astype(jnp.int32)
        walkable = inb & (tt != wall) & (tt != half)

        # Scatter max(seed_tu) for all n_units directly into r (matches jnp .at[ey, ex].max(seed_tu))
        r = jnp.zeros((npad,), dtype=jnp.float32)
        for k in range(n_units):
            ey = ey_ref[k]
            ex = ex_ref[k]
            ey_n = jnp.where(ey < 0, ey + h, ey)
            ex_n = jnp.where(ex < 0, ex + w, ex)
            in_m = (ey_n >= 0) & (ey_n < h) & (ex_n >= 0) & (ex_n < w)
            ef = jnp.where(in_m, ey_n * w + ex_n, -1)
            r = jnp.where(idx == ef, jnp.maximum(r, stu_ref[k]), r)

        up_ok = inb & (y > 0)
        dn_ok = inb & (y < h - 1)
        lf_ok = inb & (x > 0)
        rt_ok = inb & (x < w - 1)

        # Precompute 8-dir edge-wall move_block_masks bits in registers ONCE (exact match with EW.move_block_masks)
        if has_edge:
            c0 = ec_ref[idx_c].astype(jnp.int32)
            pv_n = (c0 >> (b_move + 0)) & 1
            ph_e = (c0 >> (b_move + 1)) & 1
            pv_s = (c0 >> (b_move + 2)) & 1
            ph_w = (c0 >> (b_move + 3)) & 1

            def _cq(ok, off):
                j = jnp.where(ok, idx + off, 0)
                return jnp.where(ok, ec_ref[j].astype(jnp.int32), jnp.int32(0))

            c_ne = _cq(up_ok & rt_ok, -w + 1)
            c_se = _cq(dn_ok & rt_ok, w + 1)
            c_sw = _cq(dn_ok & lf_ok, w - 1)
            c_nw = _cq(up_ok & lf_ok, -w - 1)

            ok_n = up_ok & (pv_n == 0)
            ok_e = rt_ok & (ph_e == 0)
            ok_s = dn_ok & (pv_s == 0)
            ok_w = lf_ok & (ph_w == 0)
            ok_ne = up_ok & rt_ok & ((pv_n | ph_e | ((c_ne >> (b_move + 3)) & 1) | ((c_ne >> (b_move + 2)) & 1)) == 0)
            ok_se = dn_ok & rt_ok & ((pv_s | ph_e | ((c_se >> (b_move + 3)) & 1) | ((c_se >> (b_move + 0)) & 1)) == 0)
            ok_sw = dn_ok & lf_ok & ((pv_s | ph_w | ((c_sw >> (b_move + 1)) & 1) | ((c_sw >> (b_move + 0)) & 1)) == 0)
            ok_nw = up_ok & lf_ok & ((pv_n | ph_w | ((c_nw >> (b_move + 1)) & 1) | ((c_nw >> (b_move + 2)) & 1)) == 0)
        else:
            ok_n = up_ok
            ok_e = rt_ok
            ok_s = dn_ok
            ok_w = lf_ok
            ok_ne = up_ok & rt_ok
            ok_se = dn_ok & rt_ok
            ok_sw = dn_ok & lf_ok
            ok_nw = up_ok & lf_ok

        z = jnp.float32(0.0)

        def _nb(ok, off):
            j = jnp.clip(idx + off, 0, npad - 1)
            return jnp.where(ok, o_ref[j], z)

        for _ in range(iters):
            o_ref[...] = r
            _barrier()
            cand_o = jnp.maximum(
                jnp.maximum(_nb(ok_n, -w), _nb(ok_s, w)),
                jnp.maximum(_nb(ok_w, -1), _nb(ok_e, 1)),
            ) - jnp.float32(4.0)
            cand_d = jnp.maximum(
                jnp.maximum(_nb(ok_nw, -w - 1), _nb(ok_ne, -w + 1)),
                jnp.maximum(_nb(ok_sw, w - 1), _nb(ok_se, w + 1)),
            ) - jnp.float32(6.0)
            _barrier()
            nr = jnp.maximum(r, jnp.maximum(cand_o, cand_d))
            r = jnp.where(walkable, jnp.maximum(nr, z), z)

        o_ref[...] = r

    def kernel(t_ref, ey_ref, ex_ref, stu_ref, any_ref, ec_ref, o_ref):
        has_seed = any_ref[0] > 0

        @pl.when(has_seed)
        def _():
            _run_body(t_ref, ey_ref, ex_ref, stu_ref, ec_ref, o_ref)

        @pl.when(jnp.logical_not(has_seed))
        def _():
            o_ref[...] = jnp.zeros((npad,), dtype=jnp.float32)

    return kernel


def reach_tu_pallas(
    terrain: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_vis: jnp.ndarray,
    e_max_tu: jnp.ndarray,
    iters: int = 10,
    edge_code: jnp.ndarray | None = None,
    num_warps: int | None = None,
) -> jnp.ndarray:
    """(H, W) float32, bit-exact match with `brutal_ai._compute_enemy_reach_tu`."""
    from jax.experimental import pallas as pl

    h, w = terrain.shape
    n = h * w
    npad = _pad_pow2(n)
    n_units = int(e_pos.shape[0])
    has_edge = edge_code is not None

    tf = terrain.reshape(-1)
    ey = e_pos[:, 0].astype(jnp.int32)
    ex = e_pos[:, 1].astype(jnp.int32)
    seed_tu = jnp.where(e_vis, e_max_tu.astype(jnp.float32), jnp.float32(0.0))
    any_seed = (jnp.max(seed_tu) > jnp.float32(0.0)).astype(jnp.int32)[None]
    ec_flat = edge_code.reshape(-1) if has_edge else jnp.zeros((1,), dtype=jnp.int32)

    out = pl.pallas_call(
        _reach_tu_kernel_factory(h, w, npad, n_units, int(iters), has_edge),
        out_shape=jax.ShapeDtypeStruct((npad,), jnp.float32),
        compiler_params=_tparams(_REACH_WARPS if num_warps is None else int(num_warps)),
        interpret=_INTERPRET,
        name="jaxcom_reach_tu",
    )(tf, ey, ex, seed_tu, any_seed, ec_flat)
    return out[:n].reshape(h, w)


# -------------------------------------------------------------------------------------------------
# Kernel 2: Fused single-launch grid discoverThreat (brutal_ai_discover_threat for all (H, W))
# -------------------------------------------------------------------------------------------------
_DISC_BLOCK = 128


def _discover_threat_kernel_factory(h: int, w: int, has_edge: bool):
    from jax.experimental import pallas as pl

    n = h * w
    wall = int(TILE_FULL_WALL)
    door = int(TILE_DOOR_CLOSED)
    b_los = int(EW.B_LOS)
    blk_sz = _DISC_BLOCK

    def _run_block(bi, t_ref, smk_ref, rtu_ref, ec_ref, denom_ref, o_ref):
        idx = bi * blk_sz + jax.lax.broadcasted_iota(jnp.int32, (blk_sz,), 0)
        inb_tile = idx < n
        idx_c = jnp.minimum(idx, n - 1)
        y0 = idx_c // w
        x0 = idx_c - y0 * w
        if has_edge:
            c_start = ec_ref[idx_c].astype(jnp.int32)
        best = jnp.zeros((blk_sz,), dtype=jnp.float32)

        for dy, dx in _DIR_OFFS:
            seen_blk = jnp.zeros((blk_sz,), dtype=jnp.bool_)
            if has_edge:
                pc = c_start
                vd = 0 if dy < 0 else 2
                hd = 1 if dx > 0 else 3
                sh_pv = b_los + vd
                sh_ph = b_los + hd
                sh_qhb = b_los + (4 - hd)
                sh_qvb = b_los + (2 - vd)
            for k in range(1, 11):
                ry = y0 + dy * k
                rx = x0 + dx * k
                in_b = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
                cy = jnp.clip(ry, 0, h - 1)
                cx = jnp.clip(rx, 0, w - 1)
                cfl = cy * w + cx
                t_r = t_ref[cfl].astype(jnp.int32)
                s_r = smk_ref[cfl].astype(jnp.int32)
                step_blk = (~in_b) | (t_r == wall) | (t_r == door) | (s_r >= 6)
                if has_edge:
                    qc = ec_ref[cfl].astype(jnp.int32)
                    if dx == 0:
                        eb = ((pc >> sh_pv) & 1) > 0
                    elif dy == 0:
                        eb = ((pc >> sh_ph) & 1) > 0
                    else:
                        pv = (pc >> sh_pv) & 1
                        ph = (pc >> sh_ph) & 1
                        qhb = (qc >> sh_qhb) & 1
                        qvb = (qc >> sh_qvb) & 1
                        eb = ((pv | qhb) & (ph | qvb)) > 0
                    step_blk = step_blk | eb
                    pc = qc
                seen_blk = seen_blk | step_blk
                clear = in_b & (~seen_blk)
                rtu = rtu_ref[cfl]
                th = jnp.where(
                    clear & (rtu >= jnp.float32(15.0)),
                    rtu / denom_ref[k - 1],
                    jnp.float32(0.0),
                )
                best = jnp.maximum(best, th)

        o_ref[...] = jnp.where(inb_tile, best, jnp.float32(0.0))

    def kernel(t_ref, smk_ref, rtu_ref, has_ref, ec_ref, denom_ref, o_ref):
        bi = pl.program_id(0)
        has_t = has_ref[0] > 0

        @pl.when(has_t)
        def _():
            _run_block(bi, t_ref, smk_ref, rtu_ref, ec_ref, denom_ref, o_ref)

        @pl.when(jnp.logical_not(has_t))
        def _():
            o_ref[...] = jnp.zeros((blk_sz,), dtype=jnp.float32)

    return kernel


def discover_threat_grid_pallas(
    terrain: jnp.ndarray,
    smoke: jnp.ndarray,
    enemy_reach_tu: jnp.ndarray,
    edge_code: jnp.ndarray | None = None,
    num_warps: int | None = None,
) -> jnp.ndarray:
    """(H, W) float32, bit-exact match with vmapped `brutal_ai_discover_threat` on every tile."""
    from jax.experimental import pallas as pl

    h, w = terrain.shape
    n = h * w
    blk_sz = _DISC_BLOCK
    n_blocks = (n + blk_sz - 1) // blk_sz
    has_edge = edge_code is not None

    tf = terrain.reshape(-1)
    sf = smoke.reshape(-1)
    rf = enemy_reach_tu.reshape(-1).astype(jnp.float32)
    has_t = (jnp.max(rf) >= jnp.float32(15.0)).astype(jnp.int32)[None]
    ec_flat = edge_code.reshape(-1) if has_edge else jnp.zeros((1,), dtype=jnp.int32)
    denoms = jnp.arange(2, 12, dtype=jnp.float32)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    out_spec = pl.BlockSpec((blk_sz,), lambda bi: (bi,))

    out = pl.pallas_call(
        _discover_threat_kernel_factory(h, w, has_edge),
        out_shape=jax.ShapeDtypeStruct((n_blocks * blk_sz,), jnp.float32),
        grid=(n_blocks,),
        in_specs=[any_spec, any_spec, any_spec, any_spec, any_spec, any_spec],
        out_specs=out_spec,
        compiler_params=_tparams(_DISC_WARPS if num_warps is None else int(num_warps)),
        interpret=_INTERPRET,
        name="jaxcom_discover_threat_grid",
    )(tf, sf, rf, has_t, ec_flat, denoms)
    return out[:n].reshape(h, w)
