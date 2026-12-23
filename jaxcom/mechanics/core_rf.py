"""JaxCom-Core v4 exact OpenXcom reaction fire module.

Implements OpenXcom-faithful reaction fire for JaxCom-Core behind a default-OFF
flag (`params.core_exact_rf`, enabled in the append-only `core_v4_rf` preset):
  - No 2-shot / 3-shot cap: `lax.while_loop` (safety cap `CORE_EXACT_RF_MAX_ITERS = 16`)
    loops while any eligible enemy reactor beats or ties the actor's reaction score,
    with 0 iterations when no reactor qualifies.
  - Exact OpenXcom `BattleUnit::getReactionScore = (reactions * tu) / max(1, max_tu)`.
  - Exact OpenXcom TU check: `unit_tu > snap_tu` (strictly greater, TileEngine.cpp:1018).
  - Exact unconscious / panic handling: unconscious units (actor or reactor) cannot
    trigger or fire RF; panicked units CAN still reaction-fire if alive, conscious,
    and holding sufficient TUs (TileEngine.cpp:898-905).
  - Batch-size invariant RNG/state preservation: inactive games in a vmapped batch
    are left byte-for-byte untouched while other games continue their RF loop.
  - Full `unit_visible` FoW refresh for all turned reactors (>2 supported).
  - Pure-NumPy oracle (`pick_core_reactor_exact_np`, `simulate_core_rf_picks_np`)
    for bit-exact verification against the JAX implementation.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.mechanics.batching import compact_gwhen
from jaxcom.mechanics.combat import MODE_SNAP, get_action_tu_cost, resolve_fire_action
from jaxcom.mechanics.core_tables import has_los_bitset, test_bit, unpack_bits_hw
from jaxcom.mechanics.los import (
    fast_has_los,
    has_los,
    in_view_sector,
    pack_tile_bitmask,
)
from jaxcom.state import (
    TILE_DOOR_CLOSED,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    EnvParams,
    EnvState,
)


# Safety cap for uncapped OpenXcom reaction fire while_loop (removes the 2/3-shot cap).
# Every shot deducts snap_tu from the reactor, lowering its reaction_score until
# no reactor qualifies or the actor dies/falls unconscious.
CORE_EXACT_RF_MAX_ITERS = 16

_CPP_DIR_X_SHIFT = (8, 14, 15, 15, 8, 1, 1, 1)
_CPP_DIR_Y_SHIFT = (1, 1, 8, 15, 15, 15, 8, 1)
_CPP_HEIGHT_FROM_CENTER = (0, -2, 2, -4, 4, -6, 6, -8, 8, -10, 10, -12, 12)


def _cpp_get_direction_to(oy: jnp.ndarray, ox: jnp.ndarray, ty: jnp.ndarray, tx: jnp.ndarray) -> jnp.ndarray:
    """Exact TileEngine::getDirectionTo (TileEngine.cpp:6332-6374)."""
    dx = (tx - ox).astype(jnp.float32)
    dy = (ty - oy).astype(jnp.float32)
    angle = jnp.arctan2(dx, -dy)
    p4 = jnp.float32(0.7853981633974483)  # M_PI_4
    pie0 = p4 * jnp.float32(3.5)
    pie1 = p4 * jnp.float32(2.5)
    pie2 = p4 * jnp.float32(1.5)
    pie3 = p4 * jnp.float32(0.5)
    d = jnp.int32(0)
    d = jnp.where(angle < -pie3, jnp.int32(7), d)
    d = jnp.where(angle < -pie2, jnp.int32(6), d)
    d = jnp.where(angle < -pie1, jnp.int32(5), d)
    d = jnp.where(angle > pie3, jnp.int32(1), d)
    d = jnp.where(angle > pie2, jnp.int32(2), d)
    d = jnp.where(angle > pie1, jnp.int32(3), d)
    d = jnp.where((angle > pie0) | (angle < -pie0), jnp.int32(4), d)
    return d


def _cpp_prep_voxel_geom(cur_st: EnvState):
    """Precompute per-tile door orientation and per-unit cylinder height/radius/alive."""
    ter = cur_st.terrain
    h_t = ter.shape[0]
    door = ter == jnp.uint8(TILE_DOOR_CLOSED)
    wl = (ter == jnp.uint8(TILE_FULL_WALL)) | door
    wl_pad = jnp.pad(wl, ((1, 1), (0, 0)), constant_values=True)
    is_w_door = door & wl_pad[0:h_t, :] & wl_pad[2 : h_t + 2, :]
    uh = jnp.where(cur_st.unit_kneeling, jnp.int32(14), jnp.int32(22))
    n_units = cur_st.unit_alive.shape[0]
    if cur_st.unit_armor_id is not None:
        is_sec = cur_st.unit_armor_id.astype(jnp.int32) == jnp.int32(3)
        u_r = jnp.where(is_sec, jnp.int32(2), jnp.int32(3))
    else:
        u_r = jnp.full((n_units,), jnp.int32(3), dtype=jnp.int32)
    u_r2 = (jnp.int32(2) * u_r) ** 2
    u_alive = cur_st.unit_alive
    if cur_st.unit_unconscious is not None:
        u_alive = u_alive & (~cur_st.unit_unconscious)
    return is_w_door, uh, u_r, u_r2, u_alive


def _cpp_voxel_check_rf(
    vx: jnp.ndarray,
    vy: jnp.ndarray,
    vz: jnp.ndarray,
    ter: jnp.ndarray,
    ug: jnp.ndarray,
    uh: jnp.ndarray,
    u_r2: jnp.ndarray,
    u_alive: jnp.ndarray,
    is_w_door: jnp.ndarray,
    excl_u: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact TileEngine::voxelCheck (TileEngine.cpp:5002-5100) for RF visibility & LOF."""
    h, w = ter.shape
    oob = (vx < 0) | (vx >= w * 16) | (vy < 0) | (vy >= h * 16) | (vz < 0) | (vz >= 96)
    in_ground_z = (~oob) & (vz < 24)
    tx_ = jnp.clip(vx >> 4, 0, w - 1)
    ty_ = jnp.clip(vy >> 4, 0, h - 1)
    lx = vx & 15
    ly = vy & 15
    lz = jnp.clip(vz, 0, 23) >> 1
    tv = ter[ty_, tx_]
    thit = in_ground_z & (
        (lz == 0)
        | (tv == jnp.uint8(TILE_FULL_WALL))
        | ((tv == jnp.uint8(TILE_HALF_COVER)) & (lz < 6))
        | ((tv == jnp.uint8(TILE_DOOR_CLOSED)) & jnp.where(is_w_door[ty_, tx_], (15 - lx) < 2, ly < 2))
    )
    ceil_hit = (~oob) & (vz >= 24) & ((vz % 24) == 0)
    u = ug[ty_, tx_].astype(jnp.int32)
    u_clip = jnp.clip(u, 0, uh.shape[0] - 1)
    uhit = (
        in_ground_z
        & (~thit)
        & (u >= 0)
        & (u != excl_u)
        & u_alive[u_clip]
        & (vz > 0)
        & (vz <= uh[u_clip])
        & (((2 * lx - 15) ** 2 + (2 * ly - 15) ** 2) <= u_r2[u_clip])
    )
    return oob | thit | ceil_hit | uhit, (~oob) & uhit


def _cpp_calc_line_unit(
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    oz: jnp.ndarray,
    tx: jnp.ndarray,
    ty: jnp.ndarray,
    tz: jnp.ndarray,
    ter: jnp.ndarray,
    ug: jnp.ndarray,
    uh: jnp.ndarray,
    u_r2: jnp.ndarray,
    u_alive: jnp.ndarray,
    is_w_door: jnp.ndarray,
    excl_u: jnp.ndarray,
    track_dist: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact TileEngine::calculateLineHelper + calculateLineVoxel (TileEngine.cpp:100-158, 1800-1857, 4845-4880).

    Returns `(hit_unit, imp_x, imp_y, imp_z, dist_voxels_int)`.
    """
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

    def _push(pt, p0, p1, prev2, prev1, n_pts, vdist):
        if not track_dist:
            return p0, p1, prev2, prev1, n_pts, vdist
        px, py, pz = pt
        d01 = jnp.sqrt(
            ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2).astype(jnp.float32)
        )
        d_cur = jnp.sqrt(
            ((px - prev2[0]) ** 2 + (py - prev2[1]) ** 2 + (pz - prev2[2]) ** 2).astype(jnp.float32)
        )
        d_first = jnp.sqrt(
            ((px - p0[0]) ** 2 + (py - p0[1]) ** 2 + (pz - p0[2]) ** 2).astype(jnp.float32)
        )
        # TileEngine.h:64-78 trajectoryStepSize:
        # pos==0 -> 0; pos==1 or pos==2 -> dist(traj[1], traj[0]); pos>2 -> 0.5 * dist(traj[pos], traj[pos-2])
        step = jnp.where(
            n_pts == 0,
            jnp.float32(0.0),
            jnp.where(
                n_pts == 1,
                d_first,
                jnp.where(n_pts == 2, d01, jnp.float32(0.5) * d_cur),
            ),
        )
        np0 = (jnp.where(n_pts == 0, px, p0[0]), jnp.where(n_pts == 0, py, p0[1]), jnp.where(n_pts == 0, pz, p0[2]))
        np1 = (jnp.where(n_pts == 1, px, p1[0]), jnp.where(n_pts == 1, py, p1[1]), jnp.where(n_pts == 1, pz, p1[2]))
        return np0, np1, prev1, pt, n_pts + jnp.int32(1), vdist + step

    def _cond(st):
        return st[5]

    def _body(st):
        x, y, z, dxy, dxz, _, _, _, _, _, p0, p1, prev2, prev1, n_pts, vdist = st
        pt0 = _unswap(x, y, z)
        p0, p1, prev2, prev1, n_pts, vdist = _push(pt0, p0, p1, prev2, prev1, n_pts, vdist)
        h0, u0 = _cpp_voxel_check_rf(pt0[0], pt0[1], pt0[2], ter, ug, uh, u_r2, u_alive, is_w_door, excl_u)

        at_end = x == x1
        cont0 = (~h0) & (~at_end)

        dxy1 = dxy - ady
        sy_cond = dxy1 < 0
        y1_s = jnp.where(sy_cond, y + sy, y)
        ndxy = jnp.where(sy_cond, dxy1 + adx, dxy1)
        pt1 = _unswap(x, y1_s, z)
        do1 = cont0 & sy_cond
        h1_raw, u1_raw = _cpp_voxel_check_rf(pt1[0], pt1[1], pt1[2], ter, ug, uh, u_r2, u_alive, is_w_door, excl_u)
        h1 = do1 & h1_raw
        u1 = h1 & u1_raw
        if track_dist:
            # TileEngine.cpp:133: calculateLineVoxel(storeTrajectory=true) pushes pt1 whenever do1 holds
            p0d1, p1d1, pv2d1, pv1d1, npd1, vdd1 = _push(pt1, p0, p1, prev2, prev1, n_pts, vdist)
            p0 = jax.tree_util.tree_map(lambda a, b: jnp.where(do1, a, b), p0d1, p0)
            p1 = jax.tree_util.tree_map(lambda a, b: jnp.where(do1, a, b), p1d1, p1)
            prev2 = jax.tree_util.tree_map(lambda a, b: jnp.where(do1, a, b), pv2d1, prev2)
            prev1 = jax.tree_util.tree_map(lambda a, b: jnp.where(do1, a, b), pv1d1, prev1)
            n_pts = jnp.where(do1, npd1, n_pts)
            vdist = jnp.where(do1, vdd1, vdist)

        cont1 = cont0 & (~h1)
        dxz1 = dxz - adz
        sz_cond = dxz1 < 0
        z1_s = jnp.where(sz_cond, z + sz, z)
        ndxz = jnp.where(sz_cond, dxz1 + adx, dxz1)
        pt2 = _unswap(x, y1_s, z1_s)
        do2 = cont1 & sz_cond
        h2_raw, u2_raw = _cpp_voxel_check_rf(pt2[0], pt2[1], pt2[2], ter, ug, uh, u_r2, u_alive, is_w_door, excl_u)
        h2 = do2 & h2_raw
        u2 = h2 & u2_raw
        if track_dist:
            # TileEngine.cpp:146: calculateLineVoxel(storeTrajectory=true) pushes pt2 whenever do2 holds
            p0d2, p1d2, pv2d2, pv1d2, npd2, vdd2 = _push(pt2, p0, p1, prev2, prev1, n_pts, vdist)
            p0 = jax.tree_util.tree_map(lambda a, b: jnp.where(do2, a, b), p0d2, p0)
            p1 = jax.tree_util.tree_map(lambda a, b: jnp.where(do2, a, b), p1d2, p1)
            prev2 = jax.tree_util.tree_map(lambda a, b: jnp.where(do2, a, b), pv2d2, prev2)
            prev1 = jax.tree_util.tree_map(lambda a, b: jnp.where(do2, a, b), pv1d2, prev1)
            n_pts = jnp.where(do2, npd2, n_pts)
            vdist = jnp.where(do2, vdd2, vdist)

        cont_next = cont1 & (~h2)
        hit_u = jnp.where(h0, u0, jnp.where(h1, u1, u2))
        ix = jnp.where(h0, pt0[0], jnp.where(h1, pt1[0], pt2[0]))
        iy = jnp.where(h0, pt0[1], jnp.where(h1, pt1[1], pt2[1]))
        iz = jnp.where(h0, pt0[2], jnp.where(h1, pt1[2], pt2[2]))
        return (
            x + sx, y1_s, z1_s, ndxy, ndxz, cont_next, hit_u, ix, iy, iz,
            p0, p1, prev2, prev1, n_pts, vdist,
        )

    zp = (ox, oy, oz)
    init = (
        x0, y0, z0, adx >> 1, adx >> 1, jnp.bool_(True), jnp.bool_(False),
        jnp.int32(0), jnp.int32(0), jnp.int32(0),
        zp, zp, zp, zp, jnp.int32(0), jnp.float32(0.0),
    )
    res = jax.lax.while_loop(_cond, _body, init)
    return res[6], res[7], res[8], res[9], res[15].astype(jnp.int32)


def _cpp_can_target_unit(
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    oz: jnp.ndarray,
    ay: jnp.ndarray,
    ax: jnp.ndarray,
    a_kn: jnp.ndarray,
    a_r: jnp.ndarray,
    is_player: jnp.ndarray,
    ter: jnp.ndarray,
    ug: jnp.ndarray,
    uh: jnp.ndarray,
    u_r2: jnp.ndarray,
    u_alive: jnp.ndarray,
    is_w_door: jnp.ndarray,
    excl_u: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact TileEngine::canTargetUnit (TileEngine.cpp:2354-2588)."""
    hr = jnp.where(a_kn, jnp.int32(14), jnp.int32(22))
    tvx = ax * jnp.int32(16) + jnp.int32(8)
    tvy = ay * jnp.int32(16) + jnp.int32(8)
    ubox = a_r + jnp.int32(1)
    uminx, umaxx = tvx - ubox, tvx + ubox
    uminy, umaxy = tvy - ubox, tvy + ubox
    rx = (tvx - ox).astype(jnp.float32)
    ry = (tvy - oy).astype(jnp.float32)
    dist2d = jnp.sqrt(rx * rx + ry * ry)
    ok_d = dist2d > jnp.float32(0.0)
    safe_d = jnp.maximum(dist2d, jnp.float32(1.0))

    # Player offsets (max 7) vs AI offsets (max 5) unified into 13x7=91 table
    n2 = (a_r - jnp.int32(1)).astype(jnp.float32) / safe_d
    n3 = a_r.astype(jnp.float32) / safe_d
    kx2 = jnp.floor(ry * n2 + jnp.float32(0.5)).astype(jnp.int32)
    ky2 = jnp.floor((-rx) * n2 + jnp.float32(0.5)).astype(jnp.int32)
    kx3 = jnp.floor(ry * n3 + jnp.float32(0.5)).astype(jnp.int32)
    ky3 = jnp.floor((-rx) * n3 + jnp.float32(0.5)).astype(jnp.int32)

    aim_above = oz > hr
    pl_vx = jnp.stack([jnp.int32(0), kx2, -kx2, kx3, -kx3, ky3, -ky3])
    pl_vy = jnp.stack([jnp.int32(0), ky2, -ky2, ky3, -ky3, -kx3, kx3])
    ai_vx = jnp.stack([jnp.int32(0), kx3, -kx3, ky3, -ky3, jnp.int32(0), jnp.int32(0)])
    ai_vy = jnp.stack([jnp.int32(0), ky3, -ky3, -kx3, kx3, jnp.int32(0), jnp.int32(0)])

    hfc = jnp.asarray(_CPP_HEIGHT_FROM_CENTER, dtype=jnp.int32)
    tc = hr >> 1
    tc = tc + ((hr - tc) & 1)
    hc_raw = hr >> 1
    hc = jnp.minimum(jnp.int32(12), hc_raw + (hc_raw & 1))
    pl_zs = tc + hfc  # shape (13,)

    ai_h34 = (hr * jnp.int32(3)) >> 2
    ai_h14 = jnp.int32(1) + jnp.ceil(hr.astype(jnp.float32) * jnp.float32(0.25)).astype(jnp.int32)
    ai_zs = jnp.zeros((13,), dtype=jnp.int32).at[0].set(ai_h34).at[1].set(ai_h14).at[2].set(hr).at[3].set(jnp.int32(1))

    hi_idx = jnp.arange(13, dtype=jnp.int32)[:, None]
    vi_idx = jnp.arange(7, dtype=jnp.int32)[None, :]
    pl_pc = jnp.where(aim_above, jnp.int32(7), jnp.int32(5))
    pl_z_ok = (hi_idx <= hc) & (pl_zs[:, None] >= 1) & (pl_zs[:, None] <= hr)
    pl_tb = aim_above & (vi_idx >= (pl_pc - 2)) & (pl_zs[:, None] > 2) & (pl_zs[:, None] < hr)
    pl_act = pl_z_ok & (vi_idx < pl_pc) & (~pl_tb)

    ai_act = (hi_idx < 4) & (vi_idx < 5) & (~((hi_idx < 2) & (vi_idx > 2)))

    vx_off = jnp.where(is_player, pl_vx, ai_vx)[None, :]
    vy_off = jnp.where(is_player, pl_vy, ai_vy)[None, :]
    sz_mat = jnp.where(is_player, pl_zs, ai_zs)[:, None]
    sx_flat = (tvx + vx_off * jnp.ones((13, 1), dtype=jnp.int32)).reshape(-1)
    sy_flat = (tvy + vy_off * jnp.ones((13, 1), dtype=jnp.int32)).reshape(-1)
    sz_flat = (sz_mat * jnp.ones((1, 7), dtype=jnp.int32)).reshape(-1)
    act_flat = (jnp.where(is_player, pl_act, ai_act) & ok_d).reshape(-1)

    def _cond(st):
        k, found, _, _, _ = st
        return (~found) & (k < jnp.int32(91))

    def _body(st):
        k, _, _, _, _ = st
        a = act_flat[k]
        sx, sy, sz = sx_flat[k], sy_flat[k], sz_flat[k]

        def _trace(_):
            hu, ix, iy, iz, _ = _cpp_calc_line_unit(
                ox, oy, oz, sx, sy, sz, ter, ug, uh, u_r2, u_alive, is_w_door, excl_u, track_dist=False,
            )
            box_ok = (ix >= uminx) & (ix <= umaxx) & (iy >= uminy) & (iy <= umaxy) & (iz >= 1) & (iz <= hr)
            return hu & box_ok

        hit = jax.lax.cond(a, _trace, lambda _: jnp.bool_(False), None)
        return k + jnp.int32(1), hit, sx, sy, sz

    _, found, f_sx, f_sy, f_sz = jax.lax.while_loop(
        _cond, _body, (jnp.int32(0), jnp.bool_(False), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
    )
    return found, f_sx, f_sy, f_sz


def _cpp_visible_3d(
    cur_st: EnvState,
    viewer_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    uh: jnp.ndarray,
    u_r: jnp.ndarray,
    u_r2: jnp.ndarray,
    u_alive: jnp.ndarray,
    is_w_door: jnp.ndarray,
) -> jnp.ndarray:
    """Exact C++ TileEngine::visible (TileEngine.cpp:1868-1945, globalShade=0 -> maxVoxel=324)."""
    by, bx = cur_st.unit_pos[viewer_idx, 0], cur_st.unit_pos[viewer_idx, 1]
    ay, ax = cur_st.unit_pos[target_idx, 0], cur_st.unit_pos[target_idx, 1]
    b_kn = cur_st.unit_kneeling[viewer_idx]
    a_kn = cur_st.unit_kneeling[target_idx]
    is_player = cur_st.unit_team[viewer_idx] == jnp.int32(0)
    ter = cur_st.terrain
    ug = cur_st.unit_grid
    sox = bx * jnp.int32(16) + jnp.int32(8)
    soy = by * jnp.int32(16) + jnp.int32(8)
    soz = jnp.where(b_kn, jnp.int32(14), jnp.int32(22)) - jnp.int32(1)
    vis_ok, svx, svy, svz = _cpp_can_target_unit(
        sox, soy, soz, ay, ax, a_kn, u_r[target_idx], is_player, ter, ug, uh, u_r2, u_alive, is_w_door, viewer_idx,
    )

    def _chk_dist(_):
        _, _, _, _, vdist = _cpp_calc_line_unit(
            sox, soy, soz, svx, svy, svz, ter, ug, uh, u_r2, u_alive, is_w_door, viewer_idx, track_dist=True,
        )
        return jnp.int32(324) - vdist > jnp.int32(0)

    return jax.lax.cond(vis_ok, _chk_dist, lambda _: jnp.bool_(False), None)


def _cpp_can_react_3d(
    cur_st: EnvState,
    cand_idx: jnp.ndarray,
    actor_idx: jnp.ndarray,
    uh: jnp.ndarray,
    u_r: jnp.ndarray,
    u_r2: jnp.ndarray,
    u_alive: jnp.ndarray,
    is_w_door: jnp.ndarray,
) -> jnp.ndarray:
    """Exact C++ TileEngine::getSpottingUnits visible() + canTargetUnit(getOriginVoxel) check (TileEngine.cpp:1868-1945, 2964-2969)."""
    vis_ok = _cpp_visible_3d(cur_st, cand_idx, actor_idx, uh, u_r, u_r2, u_alive, is_w_door)

    def _chk_lof(_):
        by, bx = cur_st.unit_pos[cand_idx, 0], cur_st.unit_pos[cand_idx, 1]
        ay, ax = cur_st.unit_pos[actor_idx, 0], cur_st.unit_pos[actor_idx, 1]
        b_kn = cur_st.unit_kneeling[cand_idx]
        a_kn = cur_st.unit_kneeling[actor_idx]
        is_player = cur_st.unit_team[cand_idx] == jnp.int32(0)
        d = _cpp_get_direction_to(by, bx, ay, ax)
        dx_sh = jnp.asarray(_CPP_DIR_X_SHIFT, dtype=jnp.int32)
        dy_sh = jnp.asarray(_CPP_DIR_Y_SHIFT, dtype=jnp.int32)
        lox = bx * jnp.int32(16) + dx_sh[d]
        loy = by * jnp.int32(16) + dy_sh[d]
        loz = jnp.where(b_kn, jnp.int32(14), jnp.int32(22)) - jnp.int32(4)
        lof_ok, _, _, _ = _cpp_can_target_unit(
            lox, loy, loz, ay, ax, a_kn, u_r[actor_idx], is_player,
            cur_st.terrain, cur_st.unit_grid, uh, u_r2, u_alive, is_w_door, cand_idx,
        )
        return lof_ok

    return jax.lax.cond(vis_ok, _chk_lof, lambda _: jnp.bool_(False), None)


def _select_tree(pred: jnp.ndarray, a: Any, b: Any) -> Any:
    """Elementwise select over a pytree, skipping identical leaves."""
    return jax.tree_util.tree_map(
        lambda x, y: x if x is y else jnp.where(pred, x, y), a, b
    )


def core_reaction_score(
    reactions: jnp.ndarray, tu: jnp.ndarray, max_tu: jnp.ndarray
) -> jnp.ndarray:
    """Exact OpenXcom BattleUnit::getReactionScore = (reactions * tu) / max(1, max_tu)."""
    return (reactions.astype(jnp.float32) * tu.astype(jnp.float32)) / jnp.maximum(
        jnp.float32(1.0), max_tu.astype(jnp.float32)
    )


def register_core_rf_presets(
    core_presets: dict[str, dict[str, Any]],
    core_preset_aliases: dict[str, str],
    default_squad_by_size: dict[int, tuple[int, ...]],
) -> None:
    """Append-only registration of Core v4 exact reaction fire presets."""
    core_presets["core_v4_rf"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "core_exact_rf": True,
    }


def apply_core_rf_preset_kw(kw: dict[str, Any], spec: dict[str, Any]) -> None:
    """Apply preset-level `core_exact_rf` setting (default False for all legacy presets)."""
    if spec.get("core_exact_rf", False):
        kw["core_exact_rf"] = True


def pick_core_reactor_exact(
    cur_st: EnvState,
    params: EnvParams,
    actor_idx: jnp.ndarray,
    enabled: jnp.ndarray,
    geom=None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pick the highest-reaction-score eligible enemy reactor under OpenXcom rules.

    Eligibility criteria (all must hold):
      1. `enabled` is True and actor is alive and conscious (`~unit_unconscious`).
      2. Reactor is an enemy (`unit_team != actor_team`), alive, and conscious
         (panicked units CAN still reaction-fire per OpenXcom TileEngine.cpp:898-905).
      3. Reactor has `snap_tu > 0` and strictly `unit_tu > snap_tu` (TileEngine.cpp:1018).
      4. Reactor has `unit_ammo > 0` (when `params.enable_reload` is True).
      5. Squared distance `d2 <= max_range^2`.
      6. Reactor sees the actor (`core_unit_vis_bits` or view-cone + LOS) OR
         was hit (`unit_got_hit`) with unobstructed LOS to the actor (retaliation spin).
      7. `actor_score <= reactor_score` where `score = (reactions * tu) / max(1, max_tu)`.

    Returns `(best_idx, should_fire)`.
    """
    n_units = cur_st.unit_alive.shape[0]
    h_map, w_map = cur_st.terrain.shape

    actor_alive = cur_st.unit_alive[actor_idx]
    if cur_st.unit_unconscious is not None:
        actor_alive = actor_alive & (~cur_st.unit_unconscious[actor_idx])
    if params.core_cpp_rules and cur_st.unit_stun is not None:
        actor_alive = actor_alive & (cur_st.unit_stun[actor_idx] < cur_st.unit_hp[actor_idx])
    actor_team = cur_st.unit_team[actor_idx]
    actor_pos = cur_st.unit_pos[actor_idx]
    a_flat = actor_pos[0] * jnp.int32(w_map) + actor_pos[1]
    actor_score = core_reaction_score(
        cur_st.unit_reactions[actor_idx],
        cur_st.unit_tu[actor_idx],
        cur_st.unit_max_tu[actor_idx],
    )

    is_enemy = cur_st.unit_team != actor_team
    alive = cur_st.unit_alive
    if cur_st.unit_unconscious is not None:
        alive = alive & (~cur_st.unit_unconscious)
    if params.core_cpp_rules and cur_st.unit_stun is not None:
        alive = alive & (cur_st.unit_stun < cur_st.unit_hp)
    wids = cur_st.unit_weapon_id
    snap_tus = jax.vmap(get_action_tu_cost)(
        cur_st.unit_max_tu, params.rules.weapon_tu_snap[wids]
    )
    # Xilmi OXCE BattlescapeGame.cpp:107 (haveTU): unit_tu >= snap_tu
    has_tu = (snap_tus > 0) & (cur_st.unit_tu >= snap_tus)
    has_ammo = (
        (cur_st.unit_ammo > 0)
        if params.enable_reload
        else jnp.ones((n_units,), dtype=jnp.bool_)
    )
    # --- V4 HOOK core_v4_full begin ---
    if params.enable_reload and params.core_weapon_set != "classic":
        from jaxcom.mechanics.core_v4_full import core_rf_has_ammo_xcom1
        has_ammo = core_rf_has_ammo_xcom1(has_ammo, params, wids)
    # --- V4 HOOK core_v4_full end ---
    max_rs = params.rules.weapon_max_range[wids]
    d2 = jnp.sum((cur_st.unit_pos - actor_pos[None, :]) ** 2, axis=-1)
    sc_all = jax.vmap(core_reaction_score)(
        cur_st.unit_reactions, cur_st.unit_tu, cur_st.unit_max_tu
    )

    if params.core_cpp_rules:
        from jaxcom.mechanics.pallas_voxel_3d import pallas_rf_cpp_check, pallas_voxel_enabled

        d2_ok = d2 <= jnp.minimum(max_rs * max_rs, jnp.int32(400))
        in_view_s = jax.vmap(lambda up, f: in_view_sector(up, f, actor_pos))(
            cur_st.unit_pos, cur_st.unit_facing
        )
        rf_view_ok = in_view_s | cur_st.unit_got_hit
        if params.core_lighting_v4:
            from jaxcom.mechanics.core_lighting import core_retal_light_ok
            rf_view_ok = rf_view_ok & core_retal_light_ok(cur_st, params, actor_pos, d2)
        pre_elig = (
            enabled
            & actor_alive
            & is_enemy
            & alive
            & has_tu
            & has_ammo
            & d2_ok
            & rf_view_ok
            & (sc_all > jnp.float32(0.001))  # TileEngine.cpp:3150 rejects reactionScore <= 0.001
            & (actor_score <= sc_all)
        )

        if pallas_voxel_enabled():
            from jaxcom.mechanics.batching import gcond as _rf_gcond_p
            elig_3d = _rf_gcond_p(
                jnp.any(pre_elig),
                lambda _: pre_elig & pallas_rf_cpp_check(cur_st, actor_idx, pre_elig, check_lof=True),
                lambda _: jnp.zeros_like(pre_elig),
                None,
            )
            sh_fin = jnp.any(elig_3d)
            bi_3d = jnp.argmax(jnp.where(elig_3d, sc_all, jnp.float32(-1.0))).astype(jnp.int32)
            return jnp.where(sh_fin, bi_3d, jnp.int32(0)), sh_fin

        def _pick_3d(_unused):
            is_w_door, uh, u_r, u_r2, u_alive = _cpp_prep_voxel_geom(cur_st)

            def _c(st):
                rem, found, _ = st
                return (~found) & jnp.any(rem)

            def _b(st):
                rem, _, _ = st
                ci = jnp.argmax(jnp.where(rem, sc_all, jnp.float32(-1.0)))
                ok = _cpp_can_react_3d(cur_st, ci, actor_idx, uh, u_r, u_r2, u_alive, is_w_door)
                return rem.at[ci].set(False), ok, ci

            _, found, best_i = jax.lax.while_loop(
                _c, _b, (pre_elig, jnp.bool_(False), jnp.int32(0)),
            )
            return found, best_i

        sh_3d, bi_3d = compact_gwhen(
            jnp.any(pre_elig),
            _pick_3d,
            (jnp.bool_(False), jnp.int32(0)),
        )
        sh_fin = sh_3d & jnp.any(pre_elig)
        return jnp.where(sh_fin, bi_3d, jnp.int32(0)), sh_fin

    if cur_st.core_unit_vis_bits is not None and cur_st.core_los_bits is not None:
        sees_actor = jax.vmap(lambda b: test_bit(b, a_flat))(cur_st.core_unit_vis_bits)
        u_flats = cur_st.unit_pos[:, 0] * jnp.int32(w_map) + cur_st.unit_pos[:, 1]
        retal_los = cur_st.unit_got_hit & jax.vmap(
            lambda uf: has_los_bitset(cur_st.core_los_bits, uf, a_flat)
        )(u_flats)
        # --- V4 HOOK lighting begin ---
        if params.core_lighting_v4:
            from jaxcom.mechanics.core_lighting import core_retal_light_ok
            retal_los = retal_los & core_retal_light_ok(cur_st, params, actor_pos, d2)
        # --- V4 HOOK lighting end ---
        # --- V4 HOOK core_v4_full begin ---
        if params.enable_core_doors and cur_st.core_los_bits_closed is not None:
            from jaxcom.mechanics.core_v4_full import core_rf_retal_los_doors
            retal_los = core_rf_retal_los_doors(retal_los, cur_st, u_flats, a_flat, w_map)
        # --- V4 HOOK core_v4_full end ---
        can_see = sees_actor | retal_los
    else:
        in_cone = (
            jax.vmap(lambda up, f: in_view_sector(up, f, actor_pos))(
                cur_st.unit_pos, cur_st.unit_facing
            )
            | cur_st.unit_got_hit
        )
        if geom is not None:
            t_flat = cur_st.terrain.reshape(-1)
            s_flat = cur_st.smoke.reshape(-1)
            wall_bits = (
                pack_tile_bitmask(t_flat == 2, geom.ray_bitmask.shape[-1])
                if geom.use_table
                else None
            )
            los_all = jax.vmap(
                lambda up: fast_has_los(
                    geom,
                    t_flat,
                    s_flat,
                    up[0] * w_map + up[1],
                    a_flat,
                    wall_bits=wall_bits,
                    has_smoke=False,
                )
            )(cur_st.unit_pos)
        else:
            los_all = jax.vmap(
                lambda up: has_los(cur_st.terrain, cur_st.smoke, up, actor_pos)
            )(cur_st.unit_pos)
        can_see = in_cone & los_all

    final_elig = (
        enabled
        & actor_alive
        & is_enemy
        & alive
        & has_tu
        & has_ammo
        & (d2 <= max_rs * max_rs)
        & can_see
        & (sc_all > jnp.float32(0.001))  # TileEngine.cpp:3150 rejects reactionScore <= 0.001
        & (actor_score <= sc_all)
    )
    scores = jnp.where(final_elig, sc_all, jnp.float32(-1.0))
    best_idx = jnp.argmax(scores)
    best_score = scores[best_idx]
    should_fire = (best_score > jnp.float32(0.001)) & (actor_score <= best_score)
    return best_idx, should_fire


def check_core_reaction_fire_exact(
    state: EnvState,
    params: EnvParams,
    actor_idx: jnp.ndarray,
    geom=None,
    act=True,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """Uncapped OpenXcom-exact reaction fire loop for JaxCom-Core.

    Uses `lax.while_loop` (up to `CORE_EXACT_RF_MAX_ITERS` shots) with zero
    iterations when no reactor qualifies, and batch-invariant `select_tree`
    preservation so inactive games in a vmapped batch are completely untouched.
    """
    if not params.enable_reaction_fire:
        return state, jnp.int32(0), jnp.int32(0)

    enabled = jnp.asarray(params.enable_reaction_fire, dtype=jnp.bool_) & jnp.asarray(
        act, dtype=jnp.bool_
    )
    bi0, sh0 = pick_core_reactor_exact(state, params, actor_idx, enabled, geom=geom)
    go0 = enabled & sh0

    def _cond(carry):
        _, _, _, _, go, it = carry
        return go & (it < jnp.int32(CORE_EXACT_RF_MAX_ITERS))

    def _body(carry):
        cur_st, tot_dmg, tot_kill, bi, go, it = carry

        def _do_rf_step(c_in):
            st_c, td_c, tk_c, bi_c, go_c = c_in
            sn, d_i, k_i = resolve_fire_action(
                st_c,
                params,
                bi_c,
                actor_idx,
                jnp.int32(MODE_SNAP),
                jnp.bool_(True),
                act=go_c,
                max_pellets=1,
            )
            # Preserve entire state (including rng) unchanged for inactive games in a vmapped batch.
            next_st = _select_tree(go_c, sn, st_c)
            next_dmg = td_c + jnp.where(go_c, d_i, jnp.int32(0))
            next_kill = tk_c + jnp.where(go_c, k_i, jnp.int32(0))
            bi_n, sh_n = pick_core_reactor_exact(
                next_st, params, actor_idx, enabled, geom=geom
            )
            go_n = go_c & sh_n
            return next_st, next_dmg, next_kill, bi_n, go_n

        next_st, next_dmg, next_kill, bi_n, go_n = compact_gwhen(
            go,
            _do_rf_step,
            (cur_st, tot_dmg, tot_kill, bi, go),
            min_k=32,
            frac=16,
        )
        return next_st, next_dmg, next_kill, bi_n, go_n, it + jnp.int32(1)

    fin_st, fin_dmg, fin_kill, _, _, _ = jax.lax.while_loop(
        _cond,
        _body,
        (state, jnp.int32(0), jnp.int32(0), bi0, go0, jnp.int32(0)),
    )
    return fin_st, fin_dmg, fin_kill


def refresh_core_rf_unit_visible(
    s_after: EnvState,
    uvis_bits_fin: jnp.ndarray,
    rf_turned: jnp.ndarray,
    uid: jnp.ndarray,
    h_c: int,
    w_c: int,
) -> jnp.ndarray:
    """Sync `unit_visible` for the acting unit and ALL reactors that turned during RF.

    Legacy Core only unpacked up to 2 turned reactors (`r0`, `r1`). With uncapped
    exact RF, 3+ reactors may turn in a single step; this unpacks every turned
    reactor cleanly and branchlessly.
    """
    n_units = s_after.unit_alive.shape[0]
    need_unpack = rf_turned | (jnp.arange(n_units, dtype=jnp.int32) == uid)
    all_uvis = unpack_bits_hw(uvis_bits_fin, h_c, w_c)
    uvis = jnp.where(need_unpack[:, None, None], all_uvis, s_after.unit_visible)
    return uvis & s_after.unit_alive[:, None, None]


# ---------------------------------------------------------------------------
# Pure-NumPy Oracle (bit-exact reference for unit tests & verification)
# ---------------------------------------------------------------------------


def core_reaction_score_np(reactions: int, tu: int, max_tu: int) -> np.float32:
    """Exact OpenXcom BattleUnit::getReactionScore in float32."""
    return np.float32(
        (np.float32(reactions) * np.float32(tu))
        / np.float32(max(1.0, float(max_tu)))
    )


def get_action_tu_cost_np(max_tu: int, tu_pct: int) -> int:
    """Exact integer TU cost matching `jaxcom.mechanics.movement.get_action_tu_cost`."""
    return int((int(max_tu) * int(tu_pct)) // 100)


def pick_core_reactor_exact_np(
    *,
    actor_idx: int,
    unit_alive: np.ndarray,
    unit_unconscious: np.ndarray | None,
    unit_team: np.ndarray,
    unit_pos: np.ndarray,
    unit_reactions: np.ndarray,
    unit_tu: np.ndarray,
    unit_max_tu: np.ndarray,
    unit_weapon_id: np.ndarray,
    unit_ammo: np.ndarray,
    unit_got_hit: np.ndarray,
    weapon_tu_snap: np.ndarray,
    weapon_max_range: np.ndarray,
    sees_actor: np.ndarray,
    retal_los: np.ndarray,
    enable_reload: bool = True,
    enabled: bool = True,
) -> tuple[int, bool]:
    """Pure-NumPy oracle for `pick_core_reactor_exact`."""
    n = int(unit_alive.shape[0])
    actor_ok = bool(enabled) and bool(unit_alive[actor_idx])
    if unit_unconscious is not None:
        actor_ok = actor_ok and (not bool(unit_unconscious[actor_idx]))

    actor_team = int(unit_team[actor_idx])
    actor_pos = unit_pos[actor_idx]
    actor_score = core_reaction_score_np(
        int(unit_reactions[actor_idx]),
        int(unit_tu[actor_idx]),
        int(unit_max_tu[actor_idx]),
    )

    scores = np.full((n,), np.float32(-1.0), dtype=np.float32)
    for u in range(n):
        if not actor_ok:
            continue
        if int(unit_team[u]) == actor_team:
            continue
        if not bool(unit_alive[u]):
            continue
        if unit_unconscious is not None and bool(unit_unconscious[u]):
            continue
        wid = int(unit_weapon_id[u])
        snap_tu = get_action_tu_cost_np(int(unit_max_tu[u]), int(weapon_tu_snap[wid]))
        if not (snap_tu > 0 and int(unit_tu[u]) >= snap_tu):
            continue
        if enable_reload and int(unit_ammo[u]) <= 0:
            continue
        dy = int(unit_pos[u, 0]) - int(actor_pos[0])
        dx = int(unit_pos[u, 1]) - int(actor_pos[1])
        max_r = int(weapon_max_range[wid])
        if dy * dy + dx * dx > max_r * max_r:
            continue
        can_see = bool(sees_actor[u]) or (bool(unit_got_hit[u]) and bool(retal_los[u]))
        if not can_see:
            continue
        sc = core_reaction_score_np(
            int(unit_reactions[u]), int(unit_tu[u]), int(unit_max_tu[u])
        )
        if sc > np.float32(0.001) and actor_score <= sc:
            scores[u] = sc

    best_idx = int(np.argmax(scores))
    best_score = scores[best_idx]
    should_fire = bool(best_score > np.float32(0.001) and actor_score <= best_score)
    return best_idx, should_fire


def simulate_core_rf_picks_np(
    *,
    actor_idx: int,
    unit_alive: np.ndarray,
    unit_unconscious: np.ndarray | None,
    unit_team: np.ndarray,
    unit_pos: np.ndarray,
    unit_reactions: np.ndarray,
    unit_tu: np.ndarray,
    unit_max_tu: np.ndarray,
    unit_weapon_id: np.ndarray,
    unit_ammo: np.ndarray,
    unit_got_hit: np.ndarray,
    weapon_tu_snap: np.ndarray,
    weapon_max_range: np.ndarray,
    sees_actor: np.ndarray,
    retal_los: np.ndarray,
    enable_reload: bool = True,
    max_iters: int = CORE_EXACT_RF_MAX_ITERS,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Simulate the exact reactor pick sequence assuming the actor survives all shots.

    Returns `(fired_reactor_indices, final_tu, final_ammo)`.
    """
    tu = np.array(unit_tu, dtype=np.int32, copy=True)
    ammo = np.array(unit_ammo, dtype=np.int32, copy=True)
    fired: list[int] = []
    for _ in range(max_iters):
        bi, sh = pick_core_reactor_exact_np(
            actor_idx=actor_idx,
            unit_alive=unit_alive,
            unit_unconscious=unit_unconscious,
            unit_team=unit_team,
            unit_pos=unit_pos,
            unit_reactions=unit_reactions,
            unit_tu=tu,
            unit_max_tu=unit_max_tu,
            unit_weapon_id=unit_weapon_id,
            unit_ammo=ammo,
            unit_got_hit=unit_got_hit,
            weapon_tu_snap=weapon_tu_snap,
            weapon_max_range=weapon_max_range,
            sees_actor=sees_actor,
            retal_los=retal_los,
            enable_reload=enable_reload,
            enabled=True,
        )
        if not sh:
            break
        fired.append(bi)
        wid = int(unit_weapon_id[bi])
        snap_tu = get_action_tu_cost_np(int(unit_max_tu[bi]), int(weapon_tu_snap[wid]))
        tu[bi] = max(0, int(tu[bi]) - snap_tu)
        if enable_reload:
            ammo[bi] = max(0, int(ammo[bi]) - 1)
    return fired, tu, ammo
