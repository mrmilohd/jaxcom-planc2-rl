"""Fused Pallas (Triton backend) GPU kernel for env.get_obs_for_team spatial + priv_spatial planes (R5.13).

Replaces ~50 separate per-plane / last-writer-scatter / concatenate kernels (1.55-3.46 ms/step at B=512-1024,
largest non-FOV GPU kernel) with ONE fused Triton kernel that writes directly into the exact (H, W, C_sp) and
(H, W, C_pr) float32 output buffers (zero intermediate planes, zero concat, zero padding waste).

Bit-exact with the jnp reference in JaxComEnv.get_obs_for_team (same IEEE-754 float32 divisions, same
last-writer-wins over 0..n-1 for 1x1 and 2x2 footprints, same edge-wall exploration shifts).
Disable with ``JAXCOM_PALLAS_OBS=0`` or ``JAXCOM_PALLAS=0``; test on CPU with ``JAXCOM_PALLAS_INTERPRET=1``.
"""

from __future__ import annotations

import os
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import (
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
)
from jaxcom.mechanics import edge_walls as _EW

_ENV_PALLAS = os.environ.get("JAXCOM_PALLAS", "1") != "0"
_ENV_OBS = os.environ.get("JAXCOM_PALLAS_OBS", "1") != "0"
_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"

# Precomputed uint8 bitmask per edge-wall part_id matching edge_walls.obs_channels & priv_channels:
# bit0: wall stops LOS (not closed door)
# bit1: partial cover OR impassable non-LOS-blocking
# bit2: closed door
# bit3: priv blocks movement or LOS (part_id > 0)
_OBS_BITS_NP = (
    ((_EW.STOP_LOS_NP & (~_EW.CLOSED_DOOR_NP)).astype(np.uint8) << 0)
    | ((_EW.COVER_NP | ((_EW.TU_WALK_NP >= 255) & (~_EW.STOP_LOS_NP))).astype(np.uint8) << 1)
    | (_EW.CLOSED_DOOR_NP.astype(np.uint8) << 2)
    | (((np.arange(len(_EW._ROWS)) > 0) & (_EW.STOP_LOS_NP | (_EW.TU_WALK_NP >= 255))).astype(np.uint8) << 3)
)
_OBS_BITS = jnp.asarray(_OBS_BITS_NP, dtype=jnp.uint8)

_BLOCK = 128
# XLA jit algebraic-simplifier folds f32 / 15.0 and f32 / 6.0 into f32 * (1.0f / d) (verified bit-for-bit against
# integ/fullref.npz: 15/15 match on smoke/light and 4/4 on fire). Multiplying by the exact f32 reciprocal matches
# jitted jnp/fullref.npz to the last bit AND avoids slow f32 division in Triton.
_INV_15 = float(np.float32(1.0) / np.float32(15.0))
_INV_6 = float(np.float32(1.0) / np.float32(6.0))
_INV_2 = float(np.float32(0.5))


def pallas_obs_enabled() -> bool:
    """Static trace-time switch: enabled on GPU (or CPU when JAXCOM_PALLAS_INTERPRET=1) unless disabled."""
    if not (_ENV_PALLAS and _ENV_OBS):
        return False
    if _INTERPRET:
        return True
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # pragma: no cover
        return False


def _obs_kernel_factory(
    h: int,
    w: int,
    n_units: int,
    n_civs: int,
    large_fp: bool,
    use_edges: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n_tiles = h * w
    c_sp = 25 if use_edges else 19
    c_pr = 10 if use_edges else 8
    t_open_v = int(TILE_OPEN)
    t_cov_v = int(TILE_HALF_COVER)
    t_wall_v = int(TILE_FULL_WALL)
    t_door_v = int(TILE_DOOR_CLOSED)

    def kernel(
        terr_ref, smoke_ref, fire_ref, prox_ref, elev_ref,
        exp_ref, vis_ref, lse_ref, shade_ref, team_ref,
        a_int_ref, a_flt_ref, e_int_ref, e_flt_ref, c_int_ref,
        ew_ref, en_ref, obits_ref,
        sp_out_ref, pr_out_ref,
    ):
        pid = pl.program_id(0)
        idx = pid * _BLOCK + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK,), 0)
        ok = idx < n_tiles
        safe_idx = jnp.where(ok, idx, jnp.int32(0))
        ty = safe_idx // w
        tx = safe_idx - ty * w

        # Load per-tile state fields (coalesced 128-lane vector loads)
        terr = plt.load(terr_ref.at[safe_idx], mask=ok, other=jnp.uint8(0)).astype(jnp.int32)
        smoke = plt.load(smoke_ref.at[safe_idx], mask=ok, other=jnp.uint8(0)).astype(jnp.float32)
        fire = plt.load(fire_ref.at[safe_idx], mask=ok, other=jnp.uint8(0)).astype(jnp.float32)
        prox = plt.load(prox_ref.at[safe_idx], mask=ok, other=jnp.int8(-1)).astype(jnp.int32)
        elev = plt.load(elev_ref.at[safe_idx], mask=ok, other=jnp.int32(0)).astype(jnp.float32)
        exp_b = plt.load(exp_ref.at[safe_idx], mask=ok, other=jnp.int8(0)) != jnp.int8(0)
        vis_b = plt.load(vis_ref.at[safe_idx], mask=ok, other=jnp.int8(0)) != jnp.int8(0)
        lse = plt.load(lse_ref.at[safe_idx], mask=ok, other=jnp.float32(0.0))
        eff_sh = plt.load(shade_ref.at[safe_idx], mask=ok, other=jnp.int32(0)).astype(jnp.float32)
        team_v = team_ref[0]

        zero = jnp.zeros((_BLOCK,), dtype=jnp.float32)
        one = jnp.ones((_BLOCK,), dtype=jnp.float32)

        # Last-writer-wins ally unit planes (i = 0 .. n_units - 1, exact sequential overwrite order)
        a_p = zero
        a_hp = zero
        a_tu = zero
        a_kn = zero
        for i in range(n_units):
            uy = a_int_ref[i * 3 + 0]
            ux = a_int_ref[i * 3 + 1]
            fl = a_int_ref[i * 3 + 2]
            u_ok = (fl & jnp.int32(1)) != jnp.int32(0)
            if large_fp:
                u_lg = (fl & jnp.int32(2)) != jnp.int32(0)
                h1 = (ty == uy) & (tx == ux)
                h2 = (ty >= uy) & (ty <= uy + jnp.int32(1)) & (tx >= ux) & (tx <= ux + jnp.int32(1))
                hit = u_ok & jnp.where(u_lg, h2, h1)
            else:
                hit = u_ok & (ty == uy) & (tx == ux)
            a_p = jnp.where(hit, one, a_p)
            a_hp = jnp.where(hit, a_flt_ref[i * 3 + 0], a_hp)
            a_tu = jnp.where(hit, a_flt_ref[i * 3 + 1], a_tu)
            a_kn = jnp.where(hit, a_flt_ref[i * 3 + 2], a_kn)

        # Last-writer-wins enemy (visible + privileged) unit planes
        e_p = zero
        e_hp = zero
        pe_p = zero
        pe_hp = zero
        pe_tu = zero
        pe_kn = zero
        pe_sin = zero
        pe_cos = zero
        for i in range(n_units):
            uy = e_int_ref[i * 3 + 0]
            ux = e_int_ref[i * 3 + 1]
            fl = e_int_ref[i * 3 + 2]
            u_ok = (fl & jnp.int32(1)) != jnp.int32(0)
            u_vis_ok = (fl & jnp.int32(2)) != jnp.int32(0)
            if large_fp:
                u_lg = (fl & jnp.int32(4)) != jnp.int32(0)
                h1 = (ty == uy) & (tx == ux)
                h2 = (ty >= uy) & (ty <= uy + jnp.int32(1)) & (tx >= ux) & (tx <= ux + jnp.int32(1))
                in_fp = jnp.where(u_lg, h2, h1)
            else:
                in_fp = (ty == uy) & (tx == ux)
            hp_v = e_flt_ref[i * 5 + 0]
            hit_e = u_vis_ok & in_fp
            e_p = jnp.where(hit_e, one, e_p)
            e_hp = jnp.where(hit_e, hp_v, e_hp)
            hit_pe = u_ok & in_fp
            pe_p = jnp.where(hit_pe, one, pe_p)
            pe_hp = jnp.where(hit_pe, hp_v, pe_hp)
            pe_tu = jnp.where(hit_pe, e_flt_ref[i * 5 + 1], pe_tu)
            pe_kn = jnp.where(hit_pe, e_flt_ref[i * 5 + 2], pe_kn)
            pe_sin = jnp.where(hit_pe, e_flt_ref[i * 5 + 3], pe_sin)
            pe_cos = jnp.where(hit_pe, e_flt_ref[i * 5 + 4], pe_cos)

        # Civilian presence map (OR over n_civs)
        civ_hit = jnp.zeros((_BLOCK,), dtype=jnp.bool_)
        for i in range(n_civs):
            cy = c_int_ref[i * 3 + 0]
            cx = c_int_ref[i * 3 + 1]
            cok = c_int_ref[i * 3 + 2] != jnp.int32(0)
            civ_hit = civ_hit | (cok & (ty == cy) & (tx == cx))
        civ_map = jnp.where(civ_hit, one, zero)

        # Terrain & hazard channels (exact IEEE-754 float32 arithmetic matching env.py)
        is_open = terr == jnp.int32(t_open_v)
        is_cov = terr == jnp.int32(t_cov_v)
        is_wall = terr == jnp.int32(t_wall_v)
        is_door = terr == jnp.int32(t_door_v)

        base_sp = safe_idx * jnp.int32(c_sp)
        plt.store(sp_out_ref.at[base_sp + 0], (is_open & exp_b).astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 1], (is_cov & exp_b).astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 2], (is_wall & exp_b).astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 3], exp_b.astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 4], vis_b.astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 5], lse, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 6], a_p, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 7], a_hp, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 8], a_tu, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 9], a_kn, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 10], e_p, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 11], e_hp, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 12], jnp.where(exp_b, smoke * jnp.float32(_INV_15), zero), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 13], (is_door & exp_b).astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 14], jnp.where(exp_b, (jnp.float32(15.0) - eff_sh) * jnp.float32(_INV_15), zero), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 15], jnp.where(exp_b, fire * jnp.float32(_INV_6), zero), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 16], jnp.where((prox == team_v) | (vis_b & (prox >= jnp.int32(0))), one, zero), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 17], jnp.where(exp_b, elev * jnp.float32(_INV_2), zero), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 18], civ_map, mask=ok)

        base_pr = safe_idx * jnp.int32(c_pr)
        plt.store(pr_out_ref.at[base_pr + 0], is_cov.astype(jnp.float32), mask=ok)
        plt.store(pr_out_ref.at[base_pr + 1], (is_wall | is_door).astype(jnp.float32), mask=ok)
        plt.store(pr_out_ref.at[base_pr + 2], pe_p, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 3], pe_hp, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 4], pe_tu, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 5], pe_kn, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 6], pe_sin, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 7], pe_cos, mask=ok)

        if use_edges:
            has_w = ok & (tx > jnp.int32(0))
            has_n = ok & (ty > jnp.int32(0))
            exp_w = has_w & (plt.load(exp_ref.at[jnp.where(has_w, safe_idx - jnp.int32(1), jnp.int32(0))], mask=has_w, other=jnp.int8(0)) != jnp.int8(0))
            exp_n = has_n & (plt.load(exp_ref.at[jnp.where(has_n, safe_idx - jnp.int32(w), jnp.int32(0))], mask=has_n, other=jnp.int8(0)) != jnp.int8(0))
            ex_w = exp_b | exp_w
            ex_n = exp_b | exp_n

            ew_id = plt.load(ew_ref.at[safe_idx], mask=ok, other=jnp.uint8(0)).astype(jnp.int32)
            en_id = plt.load(en_ref.at[safe_idx], mask=ok, other=jnp.uint8(0)).astype(jnp.int32)
            bw = plt.load(obits_ref.at[ew_id], mask=ok, other=jnp.uint8(0)).astype(jnp.int32)
            bn = plt.load(obits_ref.at[en_id], mask=ok, other=jnp.uint8(0)).astype(jnp.int32)

            plt.store(sp_out_ref.at[base_sp + 19], (((bw & jnp.int32(1)) != 0) & ex_w).astype(jnp.float32), mask=ok)
            plt.store(sp_out_ref.at[base_sp + 20], (((bn & jnp.int32(1)) != 0) & ex_n).astype(jnp.float32), mask=ok)
            plt.store(sp_out_ref.at[base_sp + 21], (((bw & jnp.int32(2)) != 0) & ex_w).astype(jnp.float32), mask=ok)
            plt.store(sp_out_ref.at[base_sp + 22], (((bn & jnp.int32(2)) != 0) & ex_n).astype(jnp.float32), mask=ok)
            plt.store(sp_out_ref.at[base_sp + 23], (((bw & jnp.int32(4)) != 0) & ex_w).astype(jnp.float32), mask=ok)
            plt.store(sp_out_ref.at[base_sp + 24], (((bn & jnp.int32(4)) != 0) & ex_n).astype(jnp.float32), mask=ok)

            plt.store(pr_out_ref.at[base_pr + 8], ((bw & jnp.int32(8)) != 0).astype(jnp.float32), mask=ok)
            plt.store(pr_out_ref.at[base_pr + 9], ((bn & jnp.int32(8)) != 0).astype(jnp.float32), mask=ok)

    return kernel


def obs_spatial_pallas(
    terrain: jnp.ndarray,
    smoke: jnp.ndarray,
    fire: jnp.ndarray,
    prox_mine: jnp.ndarray,
    terrain_elev: jnp.ndarray,
    exp: jnp.ndarray,
    vis: jnp.ndarray,
    lse: jnp.ndarray,
    eff_shade: jnp.ndarray,
    team: jnp.ndarray,
    a_pos: jnp.ndarray,
    a_large: jnp.ndarray,
    a_ok: jnp.ndarray,
    a_hp: jnp.ndarray,
    a_tu: jnp.ndarray,
    a_kn: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_large: jnp.ndarray,
    e_ok: jnp.ndarray,
    e_vis_ok: jnp.ndarray,
    e_hp: jnp.ndarray,
    e_tu: jnp.ndarray,
    e_kn: jnp.ndarray,
    e_sin: jnp.ndarray,
    e_cos: jnp.ndarray,
    civ_pos: jnp.ndarray,
    civ_ok: jnp.ndarray,
    edge_w: jnp.ndarray | None,
    edge_n: jnp.ndarray | None,
    large_fp: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute (spatial[H, W, C_sp], priv_spatial[H, W, C_pr]) float32 in one fused Triton kernel launch."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    h, w = terrain.shape
    n_tiles = h * w
    n_units = a_pos.shape[0]
    n_civs = civ_pos.shape[0]
    use_edges = (edge_w is not None) and (edge_n is not None)
    c_sp = 25 if use_edges else 19
    c_pr = 10 if use_edges else 8

    # Pack small per-unit & per-civ descriptors into flat 1D buffers (O(N) bytes)
    ay = jnp.clip(a_pos[:, 0].astype(jnp.int32), 0, h - 1)
    ax = jnp.clip(a_pos[:, 1].astype(jnp.int32), 0, w - 1)
    afl = a_ok.astype(jnp.int32) | (a_large.astype(jnp.int32) << 1)
    a_int = jnp.stack([ay, ax, afl], axis=-1).reshape(-1)
    a_flt = jnp.stack([a_hp, a_tu, a_kn], axis=-1).astype(jnp.float32).reshape(-1)

    ey = jnp.clip(e_pos[:, 0].astype(jnp.int32), 0, h - 1)
    ex = jnp.clip(e_pos[:, 1].astype(jnp.int32), 0, w - 1)
    efl = e_ok.astype(jnp.int32) | (e_vis_ok.astype(jnp.int32) << 1) | (e_large.astype(jnp.int32) << 2)
    e_int = jnp.stack([ey, ex, efl], axis=-1).reshape(-1)
    e_flt = jnp.stack([e_hp, e_tu, e_kn, e_sin, e_cos], axis=-1).astype(jnp.float32).reshape(-1)

    cy = jnp.clip(civ_pos[:, 0].astype(jnp.int32), 0, h - 1)
    cx = jnp.clip(civ_pos[:, 1].astype(jnp.int32), 0, w - 1)
    c_int = jnp.stack([cy, cx, civ_ok.astype(jnp.int32)], axis=-1).reshape(-1)

    ew_flat = edge_w.reshape(-1).astype(jnp.uint8) if use_edges else jnp.zeros((1,), dtype=jnp.uint8)
    en_flat = edge_n.reshape(-1).astype(jnp.uint8) if use_edges else jnp.zeros((1,), dtype=jnp.uint8)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    n_blocks = (n_tiles + _BLOCK - 1) // _BLOCK

    sp_flat, pr_flat = pl.pallas_call(
        _obs_kernel_factory(h, w, n_units, n_civs, bool(large_fp), bool(use_edges)),
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles * c_sp,), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles * c_pr,), jnp.float32),
        ),
        grid=(n_blocks,),
        in_specs=[any_spec] * 18,
        out_specs=(any_spec, any_spec),
        compiler_params=plt.CompilerParams(num_warps=4, num_stages=1),
        interpret=_INTERPRET,
        name="jaxcom_obs_spatial",
    )(
        terrain.reshape(-1).astype(jnp.uint8),
        smoke.reshape(-1).astype(jnp.uint8),
        fire.reshape(-1).astype(jnp.uint8),
        prox_mine.reshape(-1).astype(jnp.int8),
        terrain_elev.reshape(-1).astype(jnp.int32),
        exp.reshape(-1).astype(jnp.int8),
        vis.reshape(-1).astype(jnp.int8),
        lse.reshape(-1).astype(jnp.float32),
        eff_shade.reshape(-1).astype(jnp.int32),
        jnp.asarray(team, dtype=jnp.int32).reshape(1),
        a_int,
        a_flt,
        e_int,
        e_flt,
        c_int,
        ew_flat,
        en_flat,
        _OBS_BITS,
    )
    return sp_flat.reshape(h, w, c_sp), pr_flat.reshape(h, w, c_pr)


def _obs_core_kernel_factory(h: int, w: int, n_units: int, use_bitsets: bool = True):
    """Fused Pallas/Triton kernel for JaxCom-Core spatial (H, W, 13) + priv_spatial (H, W, 8).

    Reads compact uint32 visibility/explored/light bitsets directly when use_bitsets=True
    (8x smaller HBM read than bool grids) and statically drops smoke, fire, prox_mine,
    terrain_elev, eff_shade, doors, civilians, 2x2 footprints, and edge walls.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n_tiles = h * w
    c_sp = 13
    c_pr = 8
    t_open_v = int(TILE_OPEN)
    t_cov_v = int(TILE_HALF_COVER)
    t_wall_v = int(TILE_FULL_WALL)

    def kernel(
        terr_ref, exp_ref, vis_ref, lit_ref, lse_ref,
        a_int_ref, a_flt_ref, e_int_ref, e_flt_ref,
        sp_out_ref, pr_out_ref,
    ):
        pid = pl.program_id(0)
        idx = pid * _BLOCK + jax.lax.broadcasted_iota(jnp.int32, (_BLOCK,), 0)
        ok = idx < n_tiles
        safe_idx = jnp.where(ok, idx, jnp.int32(0))
        ty = safe_idx // w
        tx = safe_idx - ty * w

        terr = plt.load(terr_ref.at[safe_idx], mask=ok, other=jnp.uint8(0)).astype(jnp.int32)
        if use_bitsets:
            w_idx = safe_idx >> jnp.int32(5)
            b_sh = (safe_idx & jnp.int32(31)).astype(jnp.uint32)
            exp_b = ((plt.load(exp_ref.at[w_idx], mask=ok, other=jnp.uint32(0)) >> b_sh) & jnp.uint32(1)) != jnp.uint32(0)
            vis_b = ((plt.load(vis_ref.at[w_idx], mask=ok, other=jnp.uint32(0)) >> b_sh) & jnp.uint32(1)) != jnp.uint32(0)
            lit_b = ((plt.load(lit_ref.at[w_idx], mask=ok, other=jnp.uint32(0)) >> b_sh) & jnp.uint32(1)) != jnp.uint32(0)
        else:
            exp_b = plt.load(exp_ref.at[safe_idx], mask=ok, other=jnp.int8(0)) != jnp.int8(0)
            vis_b = plt.load(vis_ref.at[safe_idx], mask=ok, other=jnp.int8(0)) != jnp.int8(0)
            lit_b = plt.load(lit_ref.at[safe_idx], mask=ok, other=jnp.int8(0)) != jnp.int8(0)
        lse = plt.load(lse_ref.at[safe_idx], mask=ok, other=jnp.float32(0.0))

        zero = jnp.zeros((_BLOCK,), dtype=jnp.float32)
        one = jnp.ones((_BLOCK,), dtype=jnp.float32)

        a_p = zero
        a_hp = zero
        a_tu = zero
        a_kn = zero
        for i in range(n_units):
            uy = a_int_ref[i * 3 + 0]
            ux = a_int_ref[i * 3 + 1]
            u_ok = a_int_ref[i * 3 + 2] != jnp.int32(0)
            hit = u_ok & (ty == uy) & (tx == ux)
            a_p = jnp.where(hit, one, a_p)
            a_hp = jnp.where(hit, a_flt_ref[i * 3 + 0], a_hp)
            a_tu = jnp.where(hit, a_flt_ref[i * 3 + 1], a_tu)
            a_kn = jnp.where(hit, a_flt_ref[i * 3 + 2], a_kn)

        e_p = zero
        e_hp = zero
        pe_p = zero
        pe_hp = zero
        pe_tu = zero
        pe_kn = zero
        pe_sin = zero
        pe_cos = zero
        for i in range(n_units):
            uy = e_int_ref[i * 3 + 0]
            ux = e_int_ref[i * 3 + 1]
            fl = e_int_ref[i * 3 + 2]
            u_ok = (fl & jnp.int32(1)) != jnp.int32(0)
            u_vis_ok = (fl & jnp.int32(2)) != jnp.int32(0)
            in_fp = (ty == uy) & (tx == ux)
            hp_v = e_flt_ref[i * 5 + 0]
            hit_e = u_vis_ok & in_fp
            e_p = jnp.where(hit_e, one, e_p)
            e_hp = jnp.where(hit_e, hp_v, e_hp)
            hit_pe = u_ok & in_fp
            pe_p = jnp.where(hit_pe, one, pe_p)
            pe_hp = jnp.where(hit_pe, hp_v, pe_hp)
            pe_tu = jnp.where(hit_pe, e_flt_ref[i * 5 + 1], pe_tu)
            pe_kn = jnp.where(hit_pe, e_flt_ref[i * 5 + 2], pe_kn)
            pe_sin = jnp.where(hit_pe, e_flt_ref[i * 5 + 3], pe_sin)
            pe_cos = jnp.where(hit_pe, e_flt_ref[i * 5 + 4], pe_cos)

        is_open = terr == jnp.int32(t_open_v)
        is_cov = terr == jnp.int32(t_cov_v)
        is_wall = terr == jnp.int32(t_wall_v)

        base_sp = safe_idx * jnp.int32(c_sp)
        plt.store(sp_out_ref.at[base_sp + 0], (is_open & exp_b).astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 1], (is_cov & exp_b).astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 2], (is_wall & exp_b).astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 3], exp_b.astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 4], vis_b.astype(jnp.float32), mask=ok)
        plt.store(sp_out_ref.at[base_sp + 5], lse, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 6], a_p, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 7], a_hp, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 8], a_tu, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 9], a_kn, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 10], e_p, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 11], e_hp, mask=ok)
        plt.store(sp_out_ref.at[base_sp + 12], (lit_b & exp_b).astype(jnp.float32), mask=ok)

        base_pr = safe_idx * jnp.int32(c_pr)
        plt.store(pr_out_ref.at[base_pr + 0], is_cov.astype(jnp.float32), mask=ok)
        plt.store(pr_out_ref.at[base_pr + 1], is_wall.astype(jnp.float32), mask=ok)
        plt.store(pr_out_ref.at[base_pr + 2], pe_p, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 3], pe_hp, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 4], pe_tu, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 5], pe_kn, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 6], pe_sin, mask=ok)
        plt.store(pr_out_ref.at[base_pr + 7], pe_cos, mask=ok)

    return kernel


def obs_spatial_core_pallas(
    terrain: jnp.ndarray,
    exp: jnp.ndarray,
    vis: jnp.ndarray,
    lit: jnp.ndarray,
    lse: jnp.ndarray,
    a_pos: jnp.ndarray,
    a_ok: jnp.ndarray,
    a_hp: jnp.ndarray,
    a_tu: jnp.ndarray,
    a_kn: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_ok: jnp.ndarray,
    e_vis_ok: jnp.ndarray,
    e_hp: jnp.ndarray,
    e_tu: jnp.ndarray,
    e_kn: jnp.ndarray,
    e_sin: jnp.ndarray,
    e_cos: jnp.ndarray,
    *,
    use_bitsets: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute Core (spatial[H, W, 13], priv_spatial[H, W, 8]) float32 in one fused Triton kernel launch."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    h, w = terrain.shape
    n_tiles = h * w
    n_units = a_pos.shape[0]
    c_sp = 13
    c_pr = 8

    ay = jnp.clip(a_pos[:, 0].astype(jnp.int32), 0, h - 1)
    ax = jnp.clip(a_pos[:, 1].astype(jnp.int32), 0, w - 1)
    a_int = jnp.stack([ay, ax, a_ok.astype(jnp.int32)], axis=-1).reshape(-1)
    a_flt = jnp.stack([a_hp, a_tu, a_kn], axis=-1).astype(jnp.float32).reshape(-1)

    ey = jnp.clip(e_pos[:, 0].astype(jnp.int32), 0, h - 1)
    ex = jnp.clip(e_pos[:, 1].astype(jnp.int32), 0, w - 1)
    efl = e_ok.astype(jnp.int32) | (e_vis_ok.astype(jnp.int32) << 1)
    e_int = jnp.stack([ey, ex, efl], axis=-1).reshape(-1)
    e_flt = jnp.stack([e_hp, e_tu, e_kn, e_sin, e_cos], axis=-1).astype(jnp.float32).reshape(-1)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    n_blocks = (n_tiles + _BLOCK - 1) // _BLOCK

    if use_bitsets:
        exp_in = exp.reshape(-1).astype(jnp.uint32)
        vis_in = vis.reshape(-1).astype(jnp.uint32)
        lit_in = lit.reshape(-1).astype(jnp.uint32)
    else:
        exp_in = exp.reshape(-1).astype(jnp.int8)
        vis_in = vis.reshape(-1).astype(jnp.int8)
        lit_in = lit.reshape(-1).astype(jnp.int8)

    sp_flat, pr_flat = pl.pallas_call(
        _obs_core_kernel_factory(h, w, n_units, use_bitsets=bool(use_bitsets)),
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles * c_sp,), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles * c_pr,), jnp.float32),
        ),
        grid=(n_blocks,),
        in_specs=[any_spec] * 9,
        out_specs=(any_spec, any_spec),
        compiler_params=plt.CompilerParams(num_warps=4, num_stages=1),
        interpret=_INTERPRET,
        name="jaxcom_obs_spatial_core_bits" if use_bitsets else "jaxcom_obs_spatial_core",
    )(
        terrain.reshape(-1).astype(jnp.uint8),
        exp_in,
        vis_in,
        lit_in,
        lse.reshape(-1).astype(jnp.float32),
        a_int,
        a_flt,
        e_int,
        e_flt,
    )
    return sp_flat.reshape(h, w, c_sp), pr_flat.reshape(h, w, c_pr)
