"""Fused Pallas (Triton backend) GPU kernel for env.get_action_mask ray queries (R5.26).

Replaces all per-step action-mask ray casts on DDA maps (>16x16, 2D) with ONE single Triton kernel launch:
  - 8x8x4 = 256 2x2-footprint shooting LOS rays (with smoke & edge walls)
  - 8x8   =  64 blind-fire shooting LOS rays (shared tile-0 DDA with footprint tile 0!)
  - 8x8   =  64 HE grenade throw-arc rays (exact integer round-half-even DDA)
  - 8     =   8 proximity-mine throw-arc rays (exact integer round-half-even DDA)

Every inactive ally/enemy/tile/weapon/grenade check is skipped on-device via @pl.when (ZERO host D2H syncs!).
Grid = (n_units,) with num_warps=1 (1 warp = 32 lanes per ally unit, exact 22-sample LOS and 15-sample arc).

Bit-exact with los.fast_has_los + edge_walls.los_edge_blocked + explosives.validate_throw_arc.
Disable with ``JAXCOM_PALLAS_MASK=0`` or ``JAXCOM_PALLAS=0``; test on CPU with ``JAXCOM_PALLAS_INTERPRET=1``.
"""

from __future__ import annotations

import os
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.mechanics.los import MAX_VIEW_DISTANCE, MAX_VIEW_DISTANCE_SQR
from jaxcom.mechanics import edge_walls as _EW

_ENV_PALLAS = os.environ.get("JAXCOM_PALLAS", "1") != "0"
_ENV_MASK = os.environ.get("JAXCOM_PALLAS_MASK", "1") != "0"
_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"

# 32-lane tables for 22-point DDA (t_k = k/21 for k=0..21; padded to 32)
_T22_NP = np.zeros((32,), dtype=np.float32)
_T22_NP[:22] = np.linspace(0.0, 1.0, 22, dtype=np.float32)
_T22_NEXT_NP = np.zeros((32,), dtype=np.float32)
_T22_NEXT_NP[:21] = _T22_NP[1:22]
_T22_PREV_NP = np.zeros((32,), dtype=np.float32)
_T22_PREV_NP[1:22] = _T22_NP[0:21]

_T22 = _T22_NP  # numpy: module may be first imported inside a jit trace (jnp.asarray here leaked tracers)
_T22_NEXT = _T22_NEXT_NP
_T22_PREV = _T22_PREV_NP


def pallas_mask_rays_enabled(use_table: bool, multi_storey: bool) -> bool:
    """Static trace-time switch: enabled on GPU (or CPU interpret) for 2D DDA maps."""
    if use_table or multi_storey:
        return False
    if not (_ENV_PALLAS and _ENV_MASK):
        return False
    if _INTERPRET:
        return True
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # pragma: no cover
        return False


def _mask_rays_kernel_factory(
    h: int,
    w: int,
    n: int,
    large_fp: bool,
    use_free_fire: bool,
    use_edges: bool,
    use_throw_arc: bool,
    use_smoke: bool = True,
    use_prox: bool = True,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    t_wall = int(TILE_FULL_WALL)
    t_door = int(TILE_DOOR_CLOSED)
    max_d_f = float(MAX_VIEW_DISTANCE)
    max_d2_f = float(MAX_VIEW_DISTANCE_SQR)

    def _los_ray_32(
        ay, ax, by, bx, has_smoke_flag,
        terr_ref, smk_ref, ecode8_ref, t22_ref, t22n_ref, t22p_ref,
        lane,
    ):
        """Compute (los_vis, los_blind) for ray (ay, ax) -> (by, bx) in one 32-lane warp."""
        a_flat = ay * w + ax
        b_flat = by * w + bx
        same = a_flat == b_flat

        ayf = ay.astype(jnp.float32)
        axf = ax.astype(jnp.float32)
        dyf = (by - ay).astype(jnp.float32)
        dxf = (bx - ax).astype(jnp.float32)
        d2f = dyf * dyf + dxf * dxf
        dist = jnp.sqrt(d2f + jnp.float32(1e-6))

        tk = t22_ref[...]
        sy = jnp.clip(jnp.floor(ayf + jnp.float32(0.5) + tk * dyf).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.floor(axf + jnp.float32(0.5) + tk * dxf).astype(jnp.int32), 0, w - 1)
        s_flat = sy * w + sx

        # Interior samples: k = 1..20 (identical to los._DDA_TS = linspace(0, 1, 22)[1:-1])
        m20 = (lane >= jnp.int32(1)) & (lane <= jnp.int32(20))
        interior = m20 & (s_flat != a_flat) & (s_flat != b_flat)

        tv = plt.load(terr_ref.at[jnp.where(m20, s_flat, jnp.int32(0))], mask=m20, other=jnp.uint8(0)).astype(jnp.int32)
        w_hit = interior & ((tv == jnp.int32(t_wall)) | (tv == jnp.int32(t_door)))
        wall_blk = jnp.max(w_hit.astype(jnp.int32)) > jnp.int32(0)

        if use_edges:
            # 21 transitions k -> k+1 (k = 0..20) matching edge_walls.los_edge_blocked bit-for-bit
            m21 = lane < jnp.int32(21)
            tkn = t22n_ref[...]
            sy_q = jnp.clip(jnp.floor(ayf + jnp.float32(0.5) + tkn * dyf).astype(jnp.int32), 0, h - 1)
            sx_q = jnp.clip(jnp.floor(axf + jnp.float32(0.5) + tkn * dxf).astype(jnp.int32), 0, w - 1)
            q_flat = sy_q * w + sx_q
            cp = plt.load(ecode8_ref.at[jnp.where(m21, s_flat, jnp.int32(0))], mask=m21, other=jnp.uint8(0)).astype(jnp.int32)
            cq = plt.load(ecode8_ref.at[jnp.where(m21, q_flat, jnp.int32(0))], mask=m21, other=jnp.uint8(0)).astype(jnp.int32)
            dys = sy_q - sy
            dxs = sx_q - sx
            vd = jnp.where(dys < jnp.int32(0), jnp.int32(0), jnp.int32(2))
            hd = jnp.where(dxs > jnp.int32(0), jnp.int32(1), jnp.int32(3))
            pv = (cp >> vd) & jnp.int32(1)
            ph = (cp >> hd) & jnp.int32(1)
            qhb = (cq >> (jnp.int32(4) - hd)) & jnp.int32(1)
            qvb = (cq >> (jnp.int32(2) - vd)) & jnp.int32(1)
            nv = (cp >> (jnp.int32(4) + vd)) & jnp.int32(1)
            nh = (cp >> (jnp.int32(4) + hd)) & jnp.int32(1)
            path_v = pv | qhb | nv
            path_h = ph | qvb | nh
            dy_nz = dys != jnp.int32(0)
            dx_nz = dxs != jnp.int32(0)
            e_hit = m21 & (
                ((~dx_nz) & dy_nz & (pv > jnp.int32(0)))
                | ((~dy_nz) & dx_nz & (ph > jnp.int32(0)))
                | (dx_nz & dy_nz & ((path_v & path_h) > jnp.int32(0)))
            )
            wall_blk = wall_blk | (jnp.max(e_hit.astype(jnp.int32)) > jnp.int32(0))

        # Smoke penalty (near_smoke_halving=False in get_action_mask; exact integer sum -> float32)
        if use_smoke:
            tkp = t22p_ref[...]
            sy_p = jnp.clip(jnp.floor(ayf + jnp.float32(0.5) + tkp * dyf).astype(jnp.int32), 0, h - 1)
            sx_p = jnp.clip(jnp.floor(axf + jnp.float32(0.5) + tkp * dxf).astype(jnp.int32), 0, w - 1)
            prev_f = jnp.where(lane == jnp.int32(1), jnp.int32(-1), sy_p * w + sx_p)
            uniq = interior & (s_flat != prev_f)
            sv = plt.load(smk_ref.at[jnp.where(uniq, s_flat, jnp.int32(0))], mask=uniq, other=jnp.uint8(0)).astype(jnp.int32)
            s_pen = jnp.where(has_smoke_flag, jnp.sum(jnp.where(uniq, sv // jnp.int32(3), jnp.int32(0))).astype(jnp.float32), jnp.float32(0.0))
            in_r = d2f <= jnp.float32(max_d2_f)
            los_vis = same | (in_r & (~wall_blk) & ((dist + s_pen) <= jnp.float32(max_d_f)))
            los_blind = same | (in_r & (~wall_blk) & (dist <= jnp.float32(max_d_f)))
            return los_vis, los_blind

        in_r = d2f <= jnp.float32(max_d2_f)
        los_vis = same | (in_r & (~wall_blk) & (dist <= jnp.float32(max_d_f)))
        return los_vis, los_vis

    def _throw_arc_32(ay, ax, ty, tx, max_r, terr_ref, lane):
        """Exact validate_throw_arc(terrain, [ay, ax], [ty, tx], ...) using exact integer round-half-even."""
        cy = jnp.clip(ty, 0, h - 1)
        cx = jnp.clip(tx, 0, w - 1)
        tgt_t = terr_ref[cy * w + cx].astype(jnp.int32)
        tgt_ok = (tgt_t != jnp.int32(t_wall)) & (tgt_t != jnp.int32(t_door))

        dy_i = ty - ay
        dx_i = tx - ax
        dist = jnp.sqrt((dy_i * dy_i + dx_i * dx_i).astype(jnp.float32))
        in_r = dist <= max_r

        # 15 samples k = 1..15 with exact integer round-half-even of (a + (k/16)*(c - a))
        m15 = (lane >= jnp.int32(1)) & (lane <= jnp.int32(15))
        num_y = jnp.int32(16) * ay + lane * (cy - ay)
        qy = num_y >> jnp.int32(4)
        ry = num_y & jnp.int32(15)
        sy = jnp.clip(qy + ((ry > jnp.int32(8)) | ((ry == jnp.int32(8)) & ((qy & jnp.int32(1)) == jnp.int32(1)))).astype(jnp.int32), 0, h - 1)

        num_x = jnp.int32(16) * ax + lane * (cx - ax)
        qx = num_x >> jnp.int32(4)
        rx = num_x & jnp.int32(15)
        sx = jnp.clip(qx + ((rx > jnp.int32(8)) | ((rx == jnp.int32(8)) & ((qx & jnp.int32(1)) == jnp.int32(1)))).astype(jnp.int32), 0, w - 1)

        is_inter = m15 & (~(((sy == ay) & (sx == ax)) | ((sy == cy) & (sx == cx))))
        ts = plt.load(terr_ref.at[jnp.where(is_inter, sy * w + sx, jnp.int32(0))], mask=is_inter, other=jnp.uint8(0)).astype(jnp.int32)
        blk = jnp.max((is_inter & ((ts == jnp.int32(t_wall)) | (ts == jnp.int32(t_door)))).astype(jnp.int32)) > jnp.int32(0)
        return tgt_ok & in_r & (~blk)

    def kernel(
        terr_ref, smk_ref, ecode8_ref, vis_ref, lse_ref,
        a_int_ref, a_flt_ref, e_int_ref, meta_ref,
        t22_ref, t22n_ref, t22p_ref,
        o_los_ref, o_he_ref, o_prox_ref,
    ):
        u = pl.program_id(0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (32,), 0)

        # Zero outputs owned by ally u
        for e in range(n):
            o_los_ref[u * n + e] = jnp.int8(0)
            o_he_ref[u * n + e] = jnp.int8(0)
        o_prox_ref[u] = jnp.int8(0)

        ay = a_int_ref[u * 6 + 0]
        ax = a_int_ref[u * 6 + 1]
        max_r_sq = a_int_ref[u * 6 + 2]
        a_fl = a_int_ref[u * 6 + 3]
        prox_py = a_int_ref[u * 6 + 4]
        prox_px = a_int_ref[u * 6 + 5]
        he_max_r = a_flt_ref[u * 2 + 0]
        prox_max_r = a_flt_ref[u * 2 + 1]

        u_alive = (a_fl & jnp.int32(1)) != jnp.int32(0)
        u_has_ammo = (a_fl & jnp.int32(2)) != jnp.int32(0)
        u_has_he = (a_fl & jnp.int32(4)) != jnp.int32(0)
        u_has_prox = (a_fl & jnp.int32(8)) != jnp.int32(0)
        has_smoke_flag = meta_ref[0] != jnp.int32(0)

        @pl.when(u_alive)
        def _alive_u():
            # 1. Shooting LOS (vis 4-tile footprint + shared blind-fire)
            @pl.when(u_has_ammo)
            def _shoot_u():
                for e in range(n):
                    ey = e_int_ref[e * 3 + 0]
                    ex = e_int_ref[e * 3 + 1]
                    efl = e_int_ref[e * 3 + 2]
                    e_alive = (efl & jnp.int32(1)) != jnp.int32(0)
                    e_lrg = (efl & jnp.int32(2)) != jnp.int32(0)

                    tv0 = vis_ref[ey * w + ex] != jnp.int8(0)
                    d2_0 = (ey - ay) * (ey - ay) + (ex - ax) * (ex - ax)
                    in_r0 = d2_0 <= max_r_sq
                    e_blind = (lse_ref[ey * w + ex] > jnp.float32(0.05)) if use_free_fire else jnp.bool_(False)
                    need_t0 = e_alive & in_r0 & (tv0 | e_blind)

                    @pl.when(need_t0)
                    def _t0():
                        lv0, lb0 = _los_ray_32(
                            ay, ax, ey, ex, has_smoke_flag,
                            terr_ref, smk_ref, ecode8_ref, t22_ref, t22n_ref, t22p_ref, lane,
                        )
                        ok0 = (tv0 & lv0) | (e_blind & lb0)
                        o_los_ref[u * n + e] = ok0.astype(jnp.int8)

                    if large_fp:
                        for oy, ox in ((0, 1), (1, 0), (1, 1)):
                            tyk = jnp.minimum(jnp.int32(h - 1), ey + jnp.int32(oy))
                            txk = jnp.minimum(jnp.int32(w - 1), ex + jnp.int32(ox))
                            tvk = vis_ref[tyk * w + txk] != jnp.int8(0)
                            d2k = (tyk - ay) * (tyk - ay) + (txk - ax) * (txk - ax)
                            need_k = e_alive & e_lrg & tvk & (d2k <= max_r_sq) & (o_los_ref[u * n + e] == jnp.int8(0))

                            @pl.when(need_k)
                            def _tk():
                                lvk, _ = _los_ray_32(
                                    ay, ax, tyk, txk, has_smoke_flag,
                                    terr_ref, smk_ref, ecode8_ref, t22_ref, t22n_ref, t22p_ref, lane,
                                )
                                o_los_ref[u * n + e] = lvk.astype(jnp.int8)

            # 2. HE grenade throw arcs + proximity-mine throw arc
            if use_throw_arc:
                @pl.when(u_has_he)
                def _he_u():
                    for e in range(n):
                        ey = e_int_ref[e * 3 + 0]
                        ex = e_int_ref[e * 3 + 1]
                        efl = e_int_ref[e * 3 + 2]
                        e_he_cand = (efl & jnp.int32(4)) != jnp.int32(0)
                        d2_e = (ey - ay) * (ey - ay) + (ex - ax) * (ex - ax)
                        need_he = e_he_cand & (d2_e >= jnp.int32(4))

                        @pl.when(need_he)
                        def _he_e():
                            ok_h = _throw_arc_32(ay, ax, ey, ex, he_max_r, terr_ref, lane)
                            o_he_ref[u * n + e] = ok_h.astype(jnp.int8)

                if use_prox:
                    @pl.when(u_has_prox)
                    def _prox_u():
                        ok_p = _throw_arc_32(ay, ax, prox_py, prox_px, prox_max_r, terr_ref, lane)
                        o_prox_ref[u] = ok_p.astype(jnp.int8)

    return kernel


def mask_rays_pallas(
    terrain_flat: jnp.ndarray,
    smoke_flat: jnp.ndarray,
    vis_team: jnp.ndarray,
    lse_team: jnp.ndarray,
    ec_flat: jnp.ndarray | None,
    has_smoke: jnp.ndarray,
    a_pos: jnp.ndarray,
    a_alive: jnp.ndarray,
    a_has_ammo: jnp.ndarray,
    a_max_r_sq: jnp.ndarray,
    a_has_he: jnp.ndarray,
    a_has_prox: jnp.ndarray,
    a_he_max_r: jnp.ndarray,
    a_prox_max_r: jnp.ndarray,
    a_prox_py: jnp.ndarray,
    a_prox_px: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_alive: jnp.ndarray,
    e_is_large: jnp.ndarray,
    e_he_vis_alive: jnp.ndarray,
    h: int,
    w: int,
    large_fp: bool,
    use_free_fire: bool,
    use_throw_arc: bool,
    use_smoke: bool = True,
    use_prox: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute (any_los_ok[N, N], he_arc_ok[N, N], prox_arc_ok[N]) bool in ONE Triton kernel launch."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = a_pos.shape[0]
    use_edges = ec_flat is not None
    if use_edges:
        # Low 8 bits of (ec_flat >> B_LOS) pack B_LOS (bits 0..3) and B_NB (bits 4..7)
        ecode8 = ((ec_flat >> jnp.int32(_EW.B_LOS)) & jnp.int32(0xFF)).astype(jnp.uint8)
    else:
        ecode8 = jnp.zeros((1,), dtype=jnp.uint8)

    a_fl = (
        a_alive.astype(jnp.int32)
        | (a_has_ammo.astype(jnp.int32) << 1)
        | (a_has_he.astype(jnp.int32) << 2)
        | (a_has_prox.astype(jnp.int32) << 3)
    )
    a_int = jnp.stack([
        a_pos[:, 0].astype(jnp.int32),
        a_pos[:, 1].astype(jnp.int32),
        a_max_r_sq.astype(jnp.int32),
        a_fl,
        a_prox_py.astype(jnp.int32),
        a_prox_px.astype(jnp.int32),
    ], axis=-1).reshape(-1)
    a_flt = jnp.stack([a_he_max_r.astype(jnp.float32), a_prox_max_r.astype(jnp.float32)], axis=-1).reshape(-1)

    e_fl = (
        e_alive.astype(jnp.int32)
        | (e_is_large.astype(jnp.int32) << 1)
        | (e_he_vis_alive.astype(jnp.int32) << 2)
    )
    e_int = jnp.stack([e_pos[:, 0].astype(jnp.int32), e_pos[:, 1].astype(jnp.int32), e_fl], axis=-1).reshape(-1)
    meta = jnp.asarray(has_smoke, dtype=jnp.int32).reshape(1)

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    o_los, o_he, o_prox = pl.pallas_call(
        _mask_rays_kernel_factory(
            h, w, n, bool(large_fp), bool(use_free_fire), bool(use_edges), bool(use_throw_arc),
            use_smoke=bool(use_smoke), use_prox=bool(use_prox),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((n * n,), jnp.int8),
            jax.ShapeDtypeStruct((n * n,), jnp.int8),
            jax.ShapeDtypeStruct((n,), jnp.int8),
        ),
        grid=(n,),
        in_specs=[any_spec] * 9 + [pl.BlockSpec((32,), lambda _: (0,))] * 3,
        out_specs=(any_spec, any_spec, any_spec),
        compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
        interpret=_INTERPRET,
        name="jaxcom_mask_rays" if use_smoke else "jaxcom_mask_rays_core",
    )(
        terrain_flat.astype(jnp.uint8),
        smoke_flat.astype(jnp.uint8) if use_smoke else jnp.zeros((1,), dtype=jnp.uint8),
        ecode8,
        vis_team.reshape(-1).astype(jnp.int8),
        lse_team.reshape(-1).astype(jnp.float32) if use_free_fire else jnp.zeros((1,), dtype=jnp.float32),
        a_int,
        a_flt,
        e_int,
        meta,
        jnp.asarray(_T22),
        jnp.asarray(_T22_NEXT),
        jnp.asarray(_T22_PREV),
    )
    return (o_los.reshape(n, n) != 0), (o_he.reshape(n, n) != 0), (o_prox != 0)
