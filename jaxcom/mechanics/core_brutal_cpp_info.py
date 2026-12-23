"""Brutal-AI pieces that read hidden state exactly where the C++ does (flag `core_brutal_cpp_info`).

All functions mirror Xilmi_OpenXcom src/Battlescape/AIModule.cpp line by line.
"""
from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np


def _vox_clear_batch(ox_tile, oy_tile, tx_tile, ty_tile, active_init, ignore_tgt, tgt_uid, ter, ug, my_uid, is_w_door, h, w):
    """Vectorized TileEngine::calculateLineVoxel at z=12 (TileEngine.cpp:4833, Mod_headless.cpp:5560)."""
    import jax

    ox = ox_tile * 16 + 8
    oy = oy_tile * 16 + 8
    tx = tx_tile * 16 + 8
    ty = ty_tile * 16 + 8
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
        tx_ = jnp.clip(vx >> 4, 0, w - 1)
        ty_ = jnp.clip(vy >> 4, 0, h - 1)
        tv = ter[ty_, tx_]
        lx = vx & 15
        ly = vy & 15
        wall = tv == jnp.uint8(2)
        door_hit = (tv == jnp.uint8(3)) & jnp.where(is_w_door[ty_, tx_], (15 - lx) < 2, ly < 2)
        u = ug[ty_, tx_].astype(jnp.int32)
        in_circ = (u >= 0) & (u != my_uid) & (((2 * lx - 15) ** 2 + (2 * ly - 15) ** 2) <= 36)
        hit_tgt = in_circ & ignore_tgt & (u == tgt_uid)
        hit_bad = wall | door_hit | (in_circ & (~hit_tgt))
        return hit_bad, hit_tgt

    def _cond(st):
        return jnp.any(st[4])

    def _body(st):
        x, y, dxy, hit_ok, active = st
        cx = jnp.where(swap_xy, y, x)
        cy = jnp.where(swap_xy, x, y)
        bad1, ok1 = _chk(cx, cy)
        done1 = active & (bad1 | ok1)
        hit_ok = jnp.where(done1, ok1, hit_ok)
        active1 = active & (~done1) & (x != x1)

        dxy2 = dxy - dy
        do_drift = active1 & (dxy2 < 0)
        y2 = jnp.where(do_drift, y + sy, y)
        dxy3 = jnp.where(do_drift, dxy2 + dx, dxy2)
        cxd = jnp.where(swap_xy, y2, x)
        cyd = jnp.where(swap_xy, x, y2)
        bad2, ok2 = _chk(cxd, cyd)
        done2 = do_drift & (bad2 | ok2)
        hit_ok = jnp.where(done2, ok2, hit_ok)
        active2 = active1 & (~done2)

        return (x + sx, y2, dxy3, hit_ok, active2)

    init = (x0, y0, dx >> 1, jnp.broadcast_to(~jnp.asarray(ignore_tgt, dtype=jnp.bool_), active_init.shape), active_init)
    _, _, _, hit_ok, _ = jax.lax.while_loop(_cond, _body, init)
    return hit_ok


def enemy_should_be_visible(
    src_los, d_src, view_d, e_has_guess, e_alive, e_guess_flat, e_true_flat, tgt_los,
    dp_cand, target_pos, enemy_ids, ter, ug, my_uid, is_w_door, h, w,
    precomputed_hts: bool = False,
):
    """AIModule.cpp:3821-3838: for every non-out enemy with a last-spotted tile, tile sight to it and within view:
    guess == true position -> quickLineOfFire(pos, unit); stale guess -> clearSight(pos, targetPosition)."""
    import jax
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_enemy_should_be_visible

    if pallas_brutal_full_enabled():
        return pallas_enemy_should_be_visible(
            src_los, d_src, view_d, e_has_guess, e_alive, e_guess_flat, e_true_flat,
            dp_cand, target_pos, enemy_ids, ter, ug, my_uid, is_w_door, h, w,
            precomputed_hts=precomputed_hts,
        )

    ok = (e_has_guess & e_alive)[None, :] & src_los & (d_src <= view_d)
    n_tiles = h * w
    # AIModule.cpp:3824: hasTileSight(pos, unitPosition) treats closed doors as opaque (not masked in los_bits)
    is_wall_esv = ter == jnp.uint8(2)
    is_half_esv = ter == jnp.uint8(1)
    n_e_esv = ok.shape[1]

    def _filter_doors(ok_in):
        todo_d = dp_cand[:, None] & (e_has_guess & e_alive)[None, :] & (d_src <= view_d)
        b_d = 32

        def _db(st):
            td, o_cur = st
            flt = td.reshape(-1)
            _, fidx = jax.lax.top_k(flt.astype(jnp.int32), b_d)
            msk = flt[fidx]
            pi = fidx // n_e_esv
            ki = fidx - pi * n_e_esv
            py_d = pi // w
            px_d = pi - py_d * w
            gf = jnp.clip(e_guess_flat[ki], 0, n_tiles - 1)
            gy_d = gf // w
            gx_d = gf - gy_d * w
            sight = has_tile_sight_batch(px_d, py_d, gx_d, gy_d, msk, ter, is_w_door, is_wall_esv, is_half_esv, h, w)
            o_cur = o_cur.at[pi, ki].set(jnp.where(msk, sight, o_cur[pi, ki]))
            return td.at[pi, ki].set(False), o_cur

        _, o_out = jax.lax.while_loop(lambda st: jnp.any(st[0]), _db, (todo_d, ok_in))
        return o_out

    from jaxcom.mechanics.batching import gwhen as _cbi_gwhen

    if not precomputed_hts:
        _need_door_f = jnp.any((ter == jnp.uint8(1)) | (ter == jnp.uint8(3))) & jnp.any(dp_cand) & jnp.any(e_has_guess & e_alive)
        ok = _cbi_gwhen(
            _need_door_f,
            lambda o: _filter_doors(jnp.where(_need_door_f, o, jnp.bool_(False))),
            ok,
        )
    exact = (e_guess_flat == e_true_flat)[None, :]
    esv_cnt = jnp.zeros((n_tiles,), dtype=jnp.int32)

    # AIModule.cpp:3836: clearSight(pos, targetPosition) has no 20-tile cap
    stale_todo = dp_cand & jnp.any(ok & (~exact), axis=1)
    b1 = 16

    def _sb(st):
        todo, cnt = st
        _, idxs = jax.lax.top_k(todo.astype(jnp.int32), b1)
        mask = todo[idxs]
        oy = idxs // w
        ox = idxs - oy * w
        tx = jnp.full((b1,), target_pos[1], dtype=jnp.int32)
        ty = jnp.full((b1,), target_pos[0], dtype=jnp.int32)
        res = _vox_clear_batch(
            ox, oy, tx, ty, mask, jnp.zeros((b1,), jnp.bool_), jnp.full((b1,), -1, jnp.int32),
            ter, ug, my_uid, is_w_door, h, w,
        )
        cnt = cnt.at[idxs].add((mask & res).astype(jnp.int32))
        todo = todo.at[idxs].set(False)
        return todo, cnt

    _, esv_cnt = jax.lax.while_loop(lambda st: jnp.any(st[0]), _sb, (stale_todo, esv_cnt))

    n_e = ok.shape[1]
    exact_todo = dp_cand[:, None] & ok & exact & (esv_cnt[:, None] == 0)
    b2 = 8

    def _eb(st):
        et, cnt = st
        flat_et = et.reshape(-1)
        _, fidxs = jax.lax.top_k(flat_et.astype(jnp.int32), b2)
        mask = flat_et[fidxs]
        p_idx = fidxs // n_e
        k_idx = fidxs - p_idx * n_e
        oy = p_idx // w
        ox = p_idx - oy * w
        ef = jnp.clip(e_true_flat[k_idx], 0, n_tiles - 1)
        ty = ef // w
        tx = ef - ty * w
        res = _vox_clear_batch(
            ox, oy, tx, ty, mask, jnp.ones((b2,), jnp.bool_), enemy_ids[k_idx].astype(jnp.int32),
            ter, ug, my_uid, is_w_door, h, w,
        )
        cnt = cnt.at[p_idx].add((mask & res).astype(jnp.int32))
        et = et.at[p_idx, k_idx].set(False) & (cnt[:, None] == 0)
        return et, cnt

    _, esv_cnt = jax.lax.while_loop(lambda st: jnp.any(st[0]), _eb, (exact_todo, esv_cnt))
    return esv_cnt > 0


def enemy_loop_peak_dir(src_los, e_has_guess, e_alive, src_y, src_x, tile_y, tile_x, my_facing, dir_fn):
    """AIModule.cpp:3789, 3825-3827: bestPeakDirectionFromPos = direction to the LAST enemy (unit order)
    whose last-spotted tile has tile sight from pos; otherwise the current unit direction."""
    ok = (e_has_guess & e_alive)[None, :] & src_los
    n = ok.shape[1]
    last = jnp.max(jnp.where(ok, jnp.arange(n, dtype=jnp.int32)[None, :], jnp.int32(-1)), axis=1)
    lj = jnp.clip(last, 0, n - 1)
    d = dir_fn(src_y[lj] - tile_y, src_x[lj] - tile_x).astype(jnp.int32)
    return jnp.where(last >= 0, d, my_facing.astype(jnp.int32))


@functools.lru_cache(maxsize=4)
def _cone_ray_tables_np(r_max: int = 20):
    """Precompute TileEngine::calculateLineTile trajectories for all (dx, dy) with dx^2+dy^2 <= r_max^2,
    partitioned into 16 angular sectors (8 boundary rays + 8 open octants) for exact visibleTilesFrom."""
    win = 2 * r_max + 1
    c = r_max

    def group_id(dx, dy):
        if dx == 0 and dy < 0: return 0
        if dx > 0 and dx == -dy: return 1
        if dy == 0 and dx > 0: return 2
        if dx > 0 and dx == dy: return 3
        if dx == 0 and dy > 0: return 4
        if dy > 0 and -dx == dy: return 5
        if dy == 0 and dx < 0: return 6
        if dx < 0 and dx == dy: return 7
        if dy < 0 and 0 < dx < -dy: return 8
        if dx > 0 and 0 < -dy < dx: return 9
        if dx > 0 and 0 < dy < dx: return 10
        if dy > 0 and 0 < dx < dy: return 11
        if dy > 0 and 0 < -dx < dy: return 12
        if dx < 0 and 0 < dy < -dx: return 13
        if dx < 0 and 0 < -dy < -dx: return 14
        return 15

    cone_groups = np.zeros((8, 16), dtype=bool)
    for d in range(8):
        cone_groups[(d - 1) % 8, d] = True
        cone_groups[d, d] = True
        cone_groups[(d + 1) % 8, d] = True
        cone_groups[d, 8 + d] = True
        cone_groups[(d + 1) % 8, 8 + d] = True

    pts_list, prev_list, f1_list, f2_list = [], [], [], []
    diag_list, tgt_list, valid_list, grp_list, dy_list, dx_list = [], [], [], [], [], []
    pr43_list, pt43_list, nk0_list = [], [], []
    oi_list, ob_list, c1n_list, c1w_list, c1o_list, c2n_list, c2w_list, c2o_list = [], [], [], [], [], [], [], []
    w43 = win + 2
    r2 = r_max * r_max
    for dy in range(-r_max, r_max + 1):
        for dx in range(-r_max, r_max + 1):
            if dx * dx + dy * dy > r2 or (dx == 0 and dy == 0):
                continue
            gid = group_id(dx, dy)
            x0, y0, x1, y1 = 0, 0, dx, dy
            swap_xy = abs(y1) > abs(x1)
            if swap_xy:
                x0, y0 = y0, x0
                x1, y1 = y1, x1
            adx, ady = abs(x1), abs(y1)
            drift = adx // 2
            sx = 1 if x0 <= x1 else -1
            sy = 1 if y0 <= y1 else -1
            y, x = y0, x0
            last_x, last_y = 0, 0
            p_row = np.full((r_max + 1,), c * win + c, dtype=np.int32)
            pr_row = np.full((r_max + 1,), c * win + c, dtype=np.int32)
            f1_row = np.full((r_max + 1,), c * win + c, dtype=np.int32)
            f2_row = np.full((r_max + 1,), c * win + c, dtype=np.int32)
            dg_row = np.zeros((r_max + 1,), dtype=bool)
            tg_row = np.zeros((r_max + 1,), dtype=bool)
            vl_row = np.zeros((r_max + 1,), dtype=bool)
            pr43_row = np.full((r_max + 1,), (c + 1) * w43 + (c + 1), dtype=np.int32)
            pt43_row = np.full((r_max + 1,), (c + 1) * w43 + (c + 1), dtype=np.int32)
            nk0_row = np.zeros((r_max + 1,), dtype=bool)
            oi_row = np.zeros((r_max + 1,), dtype=np.int32)
            ob_row = np.zeros((r_max + 1,), dtype=np.uint8)
            c1n_row = np.zeros((r_max + 1,), dtype=np.int32)
            c1w_row = np.zeros((r_max + 1,), dtype=np.int32)
            c1o_row = np.zeros((r_max + 1,), dtype=np.int32)
            c2n_row = np.zeros((r_max + 1,), dtype=np.int32)
            c2w_row = np.zeros((r_max + 1,), dtype=np.int32)
            c2o_row = np.zeros((r_max + 1,), dtype=np.int32)
            for k in range(r_max + 1):
                cx, cy = (y, x) if swap_xy else (x, y)
                p_row[k] = (c + cy) * win + (c + cx)
                pr_row[k] = (c + last_y) * win + (c + last_x)
                f1_row[k] = (c + cy) * win + (c + last_x)
                f2_row[k] = (c + last_y) * win + (c + cx)
                dg_row[k] = (k > 0) and (cx != last_x) and (cy != last_y)
                vl_row[k] = True
                oy, ox = c + 1 + last_y, c + 1 + last_x
                ty, tx = c + 1 + cy, c + 1 + cx
                pr43_row[k] = oy * w43 + ox
                pt43_row[k] = ty * w43 + tx
                ddx, ddy = cx - last_x, cy - last_y
                nk0_row[k] = (ddx != 0) or (ddy != 0)
                if ddx == 0 and ddy < 0:
                    oi_row[k], ob_row[k] = oy * w43 + ox, 4
                elif ddx == 0 and ddy > 0:
                    oi_row[k], ob_row[k] = ty * w43 + tx, 4
                elif ddy == 0 and ddx > 0:
                    oi_row[k], ob_row[k] = ty * w43 + tx, 2
                elif ddy == 0 and ddx < 0:
                    oi_row[k], ob_row[k] = oy * w43 + ox, 2
                elif ddx > 0 and ddy < 0:
                    c1n_row[k], c1w_row[k], c1o_row[k] = oy * w43 + ox, ty * w43 + tx, (oy - 1) * w43 + ox
                    c2n_row[k], c2w_row[k], c2o_row[k] = oy * w43 + (ox + 1), oy * w43 + (ox + 1), oy * w43 + (ox + 1)
                elif ddx > 0 and ddy > 0:
                    c1n_row[k], c1w_row[k], c1o_row[k] = (oy + 1) * w43 + ox, ty * w43 + tx, (oy + 1) * w43 + ox
                    c2n_row[k], c2w_row[k], c2o_row[k] = ty * w43 + tx, oy * w43 + (ox + 1), oy * w43 + (ox + 1)
                elif ddx < 0 and ddy > 0:
                    c1n_row[k], c1w_row[k], c1o_row[k] = (oy + 1) * w43 + ox, (oy + 1) * w43 + ox, (oy + 1) * w43 + ox
                    c2n_row[k], c2w_row[k], c2o_row[k] = ty * w43 + tx, oy * w43 + ox, oy * w43 + (ox - 1)
                elif ddx < 0 and ddy < 0:
                    c1n_row[k], c1w_row[k], c1o_row[k] = oy * w43 + ox, (oy - 1) * w43 + ox, (oy - 1) * w43 + ox
                    c2n_row[k], c2w_row[k], c2o_row[k] = oy * w43 + (ox - 1), oy * w43 + ox, oy * w43 + (ox - 1)
                if x == x1:
                    tg_row[k] = True
                    break
                last_x, last_y = cx, cy
                drift -= ady
                if drift < 0:
                    y += sy
                    drift += adx
                x += sx
            pts_list.append(p_row)
            prev_list.append(pr_row)
            f1_list.append(f1_row)
            f2_list.append(f2_row)
            diag_list.append(dg_row)
            tgt_list.append(tg_row)
            valid_list.append(vl_row)
            grp_list.append(gid)
            dy_list.append(dy)
            dx_list.append(dx)
            pr43_list.append(pr43_row)
            pt43_list.append(pt43_row)
            nk0_list.append(nk0_row)
            oi_list.append(oi_row)
            ob_list.append(ob_row)
            c1n_list.append(c1n_row)
            c1w_list.append(c1w_row)
            c1o_list.append(c1o_row)
            c2n_list.append(c2n_row)
            c2w_list.append(c2w_row)
            c2o_list.append(c2o_row)

    return (
        np.stack(pts_list), np.stack(prev_list), np.stack(f1_list), np.stack(f2_list),
        np.stack(diag_list), np.stack(tgt_list), np.stack(valid_list),
        np.array(grp_list, dtype=np.int32)[:, None], cone_groups,
        np.array(dy_list, dtype=np.int32), np.array(dx_list, dtype=np.int32),
        np.stack(pr43_list), np.stack(pt43_list), np.stack(nk0_list),
        np.stack(oi_list), np.stack(ob_list),
        np.stack(c1n_list), np.stack(c1w_list), np.stack(c1o_list),
        np.stack(c2n_list), np.stack(c2w_list), np.stack(c2o_list),
    )


def _pad_vis_flags(ter, h, w):
    d_cl = ter == jnp.uint8(3)
    is_obj = ter == jnp.uint8(2)
    wl = is_obj | d_cl
    wl_p = jnp.pad(wl, 1, constant_values=True)
    is_w_door = d_cl & wl_p[0:h, 1 : w + 1] & wl_p[2 : h + 2, 1 : w + 1]
    is_n_door = d_cl & (~is_w_door)
    is_half = ter == jnp.uint8(1)
    flags = (
        is_obj.astype(jnp.uint8)
        | (is_w_door.astype(jnp.uint8) << jnp.uint8(1))
        | (is_n_door.astype(jnp.uint8) << jnp.uint8(2))
        | (is_half.astype(jnp.uint8) << jnp.uint8(3))
    )
    return jnp.pad(flags, 21, constant_values=jnp.uint8(7))


def _pad_vis_inputs(ter, ug, staleness, h, w):
    pad_f = _pad_vis_flags(ter, h, w)
    stale_nou = jnp.where(ug.reshape(-1) >= 0, jnp.float32(0.0), staleness).reshape(h, w)
    pad_s = jnp.pad(stale_nou, 20, constant_values=jnp.float32(0.0))
    return pad_f, pad_s


def _tile_grp_vis(py, px, pad_f, tbls, h, w):
    """Exact TileEngine::calculateLineTile 16-octant visibility from `(py, px)` over the 41x41 window."""
    import jax

    (pt_i, _, _, _, dg_b, tg_b, vl_b, grp_i, _, ray_dy, ray_dx,
     pr43, pt43, nk0_b, o_idx, o_bit, c1n_i, c1w_i, c1o_i, c2n_i, c2w_i, c2o_i) = tbls
    pf = jax.lax.dynamic_slice(pad_f, (py, px), (43, 43)).reshape(-1)
    inb = (py + ray_dy >= 0) & (py + ray_dy < h) & (px + ray_dx >= 0) & (px + ray_dx < w)
    fl_pr = pf[pr43]
    fl_pt = pf[pt43]
    b_orth = (pf[o_idx] & o_bit) != jnp.uint8(0)
    c1 = ((pf[c1n_i] & jnp.uint8(4)) | (pf[c1w_i] & jnp.uint8(2)) | (pf[c1o_i] & jnp.uint8(1))) != jnp.uint8(0)
    c2 = ((pf[c2n_i] & jnp.uint8(4)) | (pf[c2w_i] & jnp.uint8(2)) | (pf[c2o_i] & jnp.uint8(1))) != jnp.uint8(0)
    b_diag = dg_b & c1 & c2
    b_tile = ((fl_pr & jnp.uint8(1)) != jnp.uint8(0)) | (((fl_pt & jnp.uint8(1)) != jnp.uint8(0)) & (~tg_b))
    blk = vl_b & nk0_b & (b_orth | b_diag | b_tile)
    vis_step = vl_b & inb[:, None] & (jnp.cumsum(blk, axis=1) == 0)
    return jnp.zeros((16, 41 * 41), dtype=jnp.bool_).at[grp_i, pt_i].max(vis_step)


def _eval_one_tile_vis_8dirs(p, pad_f, pad_s, tbls, h, w):
    """Exact TileEngine::visibleTilesFrom + AIModule::scoreVisibleTiles over 8 dirs for one tile (TileEngine.cpp:6741-6845)."""
    import jax

    cone_grp = tbls[8]
    py = p // w
    px = p - py * w
    ps = jax.lax.dynamic_slice(pad_s, (py, px), (41, 41)).reshape(-1)
    grp_vis = _tile_grp_vis(py, px, pad_f, tbls, h, w)
    cone_vis = jnp.stack(
        [
            grp_vis[(d - 1) % 8] | grp_vis[d] | grp_vis[(d + 1) % 8] | grp_vis[8 + d] | grp_vis[8 + ((d - 1) % 8)]
            for d in range(8)
        ],
        axis=0,
    )
    return jnp.matmul(cone_vis.astype(jnp.float32), ps)


def cpp_enemies_fov_masks(e_pos_raw, e_fac, e_active, ter, h, w):
    """Exact TileEngine::calculateTilesInFOV (TileEngine.cpp:1512-1638, oracle_main.cpp:89-90,311) for active enemies:
    half-cover (ter==1) has visionBlock=0, closed doors (ter==3) are directional edges, and all Bresenham
    trajectory tiles before wall impact are visible."""
    import jax

    n = e_pos_raw.shape[0]
    nt = h * w
    out0 = jnp.zeros((n, nt), dtype=jnp.bool_)

    def _run(_):
        tbls = tuple(jnp.asarray(x) for x in _cone_ray_tables_np(20))
        cone_grp = tbls[8]
        pad_f = _pad_vis_flags(ter, h, w)
        z_pad = jnp.zeros((h + 40, w + 40), dtype=jnp.bool_)

        def _body(st):
            todo, out = st
            k = jnp.argmax(todo).astype(jnp.int32)
            py = jnp.clip(e_pos_raw[k, 0], 0, h - 1)
            px = jnp.clip(e_pos_raw[k, 1], 0, w - 1)
            fac = jnp.clip(e_fac[k], 0, 7)
            grp_vis = _tile_grp_vis(py, px, pad_f, tbls, h, w)
            cv_2d = jnp.any(grp_vis & cone_grp[fac][:, None], axis=0).reshape(41, 41)
            full_2d = jax.lax.dynamic_update_slice(z_pad, cv_2d, (py, px))[20 : 20 + h, 20 : 20 + w]
            return todo.at[k].set(False), out.at[k].set(full_2d.reshape(-1))

        _, out = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (e_active, out0))
        return out

    from jaxcom.mechanics.batching import gcond as _cbi_gcond_ef
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_cpp_enemies_fov_masks

    if pallas_brutal_full_enabled():
        return _cbi_gcond_ef(
            jnp.any(e_active),
            lambda _: pallas_cpp_enemies_fov_masks(e_pos_raw, e_fac, e_active, ter, h, w),
            lambda _: out0,
            None,
        )

    return _cbi_gcond_ef(jnp.any(e_active), _run, lambda _: out0, None)


def score_visible_tiles_8dirs(cand, ter, ug, staleness, h, w):
    """Exact TileEngine::visibleTilesFrom + AIModule::scoreVisibleTiles across 8 dirs for `cand` tiles only."""
    import jax
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_score_visible_tiles_8dirs

    def _pure_jax(_):
        tbls = tuple(jnp.asarray(x) for x in _cone_ray_tables_np(20))
        pad_w, pad_s = _pad_vis_inputs(ter, ug, staleness, h, w)
        b = 16
        n_tiles = h * w
        best_d = jnp.zeros((n_tiles,), dtype=jnp.int32)
        best_v = jnp.zeros((n_tiles,), dtype=jnp.float32)

        def _body(st):
            todo, bd, bv = st
            _, idxs = jax.lax.top_k(todo.astype(jnp.int32), b)
            mask = todo[idxs]
            sc8 = jax.vmap(lambda p: _eval_one_tile_vis_8dirs(p, pad_w, pad_s, tbls, h, w))(idxs)
            d_b = jnp.argmax(sc8, axis=1).astype(jnp.int32)
            v_b = jnp.max(sc8, axis=1)
            bd = bd.at[idxs].set(jnp.where(mask, d_b, bd[idxs]))
            bv = bv.at[idxs].set(jnp.where(mask, v_b, bv[idxs]))
            return todo.at[idxs].set(False), bd, bv

        _, best_d, best_v = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (cand, best_d, best_v))
        return best_d, best_v

    if pallas_brutal_full_enabled():
        from jaxcom.mechanics.batching import gcond as _cbi_gcond_v8

        bd, bv, ovf = pallas_score_visible_tiles_8dirs(cand, ter, ug, staleness, h, w)
        return _cbi_gcond_v8(ovf, _pure_jax, lambda _: (bd, bv), None)

    return _pure_jax(None)


def new_visible_tiles(staleness, flat, direction, ter, ug, h, w):
    """AIModule.cpp:4353 + 6894-6902: scoreVisibleTiles(visibleTilesFrom(unit, flat, direction, true)),
    using exact Bresenham trajectory sweep and skipping unit-occupied tiles (TileEngine.cpp:6816-6835)."""
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_eval_one_tile_vis_8dirs

    if pallas_brutal_full_enabled():
        return pallas_eval_one_tile_vis_8dirs(flat, ter, ug, staleness, h, w)[direction]
    tbls = tuple(jnp.asarray(x) for x in _cone_ray_tables_np(20))
    pad_w, pad_s = _pad_vis_inputs(ter, ug, staleness, h, w)
    return _eval_one_tile_vis_8dirs(flat, pad_w, pad_s, tbls, h, w)[direction]


def final_have_tu_to_attack(best_atk_sc, dismiss_atk, my_tu, my_facing, my_pos, target_pos, min_attack_tu, min_hide_tu, dir_fn):
    """AIModule.cpp:4322-4347 final haveTUToAttack. With no attack position bestAttackPosition == myPos, so
    moveTU = 0 and attackTU = snap TU + getTurnCostTowards(targetPosition) + _tuCostToReachClosestPositionToBreakLos."""
    want = dir_fn(target_pos[0] - my_pos[0], target_pos[1] - my_pos[1]).astype(jnp.int32)
    # AIModule.cpp:5570 + BattleUnit.cpp:91,1266: getTurnCostTowards reads _faceDirection (always -1 outside strafe)
    steps = jnp.abs(jnp.int32(-1) - want)
    steps = jnp.where(steps > 4, 8 - steps, steps)
    steps = jnp.where((target_pos[0] == my_pos[0]) & (target_pos[1] == my_pos[1]), jnp.int32(0), steps)
    hide = jnp.where(min_hide_tu != jnp.int32(-1), min_hide_tu, jnp.int32(0))
    no_atk = jnp.int32(0) <= my_tu - (min_attack_tu + steps + hide)
    return jnp.where(best_atk_sc > jnp.float32(0.0), ~dismiss_atk, no_atk)


def best_indirect_peak(staleness, cand, my_facing, rem_tu, ter, ug, h, w, node_ord=None, vis8_cache=None):
    """AIModule.cpp:4029-4060, 4274-4279: indirectPeakScore = highestVisibleTiles * remainingTimeUnits over the
    8 view cones (first strict max in node_ord), skipped when the best cone is the current direction. Returns the
    first best tile's (score, flat, direction); bestIndirectPeak updates peakDirection like bestDirectPeak does."""
    if vis8_cache is not None:
        best_d, best_v = vis8_cache
    else:
        best_d, best_v = score_visible_tiles_8dirs(cand, ter, ug, staleness, h, w)
    ind = jnp.where(cand & (best_d != my_facing) & (best_v > jnp.float32(0.0)), best_v * rem_tu.astype(jnp.float32), jnp.float32(0.0))
    f = ordered_argmax(ind, node_ord) if node_ord is not None else jnp.argmax(ind).astype(jnp.int32)
    return ind[f], f, best_d[f]


def exact_cross_enemy_vision(
    parent_dir, cost_flat, rem_tu, all_t, my_flat, my_react, my_max_tu,
    e_alive_raw, e_has_ammo, e_has_tu, e_fov_b, e_rf_raw, e_pos_raw,
    tile_y, tile_x, view_d, has_guess_any, dir_dy, dir_dx, inf_i16, h, w,
):
    """Exact AIModule.cpp:3943-3967, 6106-6130, 6694-6721 crossEnemyVision along getPositionsOnPathTo(pos):
    counts alive armed enemies whose FOV covers path tiles within viewDistance and whose reactionScore >=
    (remainingTimeUnits * my_react) / my_max_tu."""
    import jax
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_exact_cross_enemy_vision

    n = e_alive_raw.shape[0]
    nt = h * w
    gy = jnp.arange(h, dtype=jnp.int32)[:, None]
    gx = jnp.arange(w, dtype=jnp.int32)[None, :]
    pd_i = parent_dir.astype(jnp.int32)
    pd_s = jnp.clip(pd_i, 0, 7)
    pflat = (jnp.clip(gy - dir_dy[pd_s], 0, h - 1) * jnp.int32(w) + jnp.clip(gx - dir_dx[pd_s], 0, w - 1)).reshape(-1)
    pd_flat = pd_i.reshape(-1)

    d2 = (tile_y[None, :].astype(jnp.float32) - e_pos_raw[:, 0:1].astype(jnp.float32)) ** 2 + (
        tile_x[None, :].astype(jnp.float32) - e_pos_raw[:, 1:2].astype(jnp.float32)
    ) ** 2
    e_sees = (e_alive_raw & e_has_ammo & e_has_tu)[:, None] & e_fov_b & (jnp.sqrt(d2) <= view_d)

    if pallas_brutal_full_enabled():
        return pallas_exact_cross_enemy_vision(
            pflat, pd_flat, cost_flat, rem_tu, my_flat, my_react, my_max_tu,
            e_sees, e_rf_raw, has_guess_any, h, w, int(inf_i16),
        )

    act0 = (cost_flat < jnp.int32(inf_i16)) & (all_t != my_flat) & (pd_flat >= jnp.int32(0)) & has_guess_any
    cnt0 = jnp.zeros((n, nt), dtype=jnp.int16)

    def _body(st):
        cur, act, cnt, k = st
        cnt = cnt + jnp.where(act[None, :], e_sees[:, cur].astype(jnp.int16), jnp.int16(0))
        nxt = pflat[cur]
        nact = act & (nxt != my_flat) & (nxt != cur) & (pd_flat[nxt] >= jnp.int32(0)) & (k < jnp.int32(nt))
        return nxt, nact, cnt, k + jnp.int32(1)

    _, _, cnt_f, _ = jax.lax.while_loop(lambda st: jnp.any(st[1]), _body, (all_t, act0, cnt0, jnp.int32(0)))
    thresh = (rem_tu.astype(jnp.float32) * my_react.astype(jnp.float32)) / jnp.maximum(my_max_tu.astype(jnp.float32), jnp.float32(1.0))
    return jnp.sum(jnp.where(e_rf_raw[:, None] >= thresh[None, :], cnt_f.astype(jnp.int32), jnp.int32(0)), axis=0)


def best_cone_dir(staleness, flat, ter, ug, h, w):
    """AIModule.cpp:4033-4041: bestPeakDirectionFromPos of one tile = first of the 8 view cones with the
    highest scoreVisibleTiles (the MoveEvaluation.bestDirection that peekPreserve faces, 4404, 4585-4590)."""
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_eval_one_tile_vis_8dirs

    if pallas_brutal_full_enabled():
        sc = pallas_eval_one_tile_vis_8dirs(flat, ter, ug, staleness, h, w)
        return jnp.argmax(sc).astype(jnp.int32)
    tbls = tuple(jnp.asarray(x) for x in _cone_ray_tables_np(20))
    pad_w, pad_s = _pad_vis_inputs(ter, ug, staleness, h, w)
    sc = _eval_one_tile_vis_8dirs(flat, pad_w, pad_s, tbls, h, w)
    return jnp.argmax(sc).astype(jnp.int32)


def has_tile_sight_batch(ax, ay, bx, by, active_init, ter, is_w_door, is_wall, is_half, h, w):
    """Vectorized exact C++ AIModule::hasTileSight (TileEngine.cpp:4216-4368, 4768-4820, AIModule.cpp:6619-6650):
    unbounded R, minLightBlock=10 (half cover unblocks), and directional O_WESTWALL/O_NORTHWALL doors."""
    import jax

    swap_xy = jnp.abs(by - ay) > jnp.abs(bx - ax)
    x0 = jnp.where(swap_xy, ay, ax)
    y0 = jnp.where(swap_xy, ax, ay)
    x1 = jnp.where(swap_xy, by, bx)
    y1 = jnp.where(swap_xy, bx, by)
    dx = jnp.abs(x1 - x0)
    dy = jnp.abs(y1 - y0)
    sx = jnp.where(x0 <= x1, jnp.int32(1), jnp.int32(-1))
    sy = jnp.where(y0 <= y1, jnp.int32(1), jnp.int32(-1))

    def _edge_w(x_, y_):
        ib = (x_ >= 0) & (x_ < w) & (y_ >= 0) & (y_ < h)
        return jnp.where(ib, is_w_door[jnp.clip(y_, 0, h - 1), jnp.clip(x_, 0, w - 1)], jnp.bool_(True))

    def _edge_n(x_, y_):
        ib = (x_ >= 0) & (x_ < w) & (y_ >= 0) & (y_ < h)
        yc = jnp.clip(y_, 0, h - 1)
        xc = jnp.clip(x_, 0, w - 1)
        return jnp.where(ib, (ter[yc, xc] == jnp.uint8(3)) & (~is_w_door[yc, xc]), jnp.bool_(True))

    def _obj(x_, y_):
        ib = (x_ >= 0) & (x_ < w) & (y_ >= 0) & (y_ < h)
        return jnp.where(ib, is_wall[jnp.clip(y_, 0, h - 1), jnp.clip(x_, 0, w - 1)], jnp.bool_(True))

    def _step_blk(lx, ly, px, py):
        ddx = px - lx
        ddy = py - ly
        b_n = _edge_n(lx, ly)
        b_e = _edge_w(px, py)
        b_s = _edge_n(px, py)
        b_w = _edge_w(lx, ly)
        b_ne = (_edge_n(lx, ly) | _edge_w(px, py) | _obj(lx, ly - 1)) & (_edge_n(lx + 1, ly) | _edge_w(lx + 1, ly) | _obj(lx + 1, ly))
        b_se = (_edge_n(lx, ly + 1) | _edge_w(px, py) | _obj(lx, ly + 1)) & (_edge_w(lx + 1, ly) | _edge_n(px, py) | _obj(lx + 1, ly))
        b_sw = (_edge_n(lx, ly + 1) | _edge_w(lx, ly + 1) | _obj(lx, ly + 1)) & (_edge_w(lx, ly) | _edge_n(px, py) | _obj(lx - 1, ly))
        b_nw = (_edge_n(lx, ly) | _edge_w(lx, ly - 1) | _obj(lx, ly - 1)) & (_edge_w(lx, ly) | _edge_n(lx - 1, ly) | _obj(lx - 1, ly))
        blk = jnp.where(
            ddx == 0,
            jnp.where(ddy < 0, b_n, b_s),
            jnp.where(
                ddy == 0,
                jnp.where(ddx > 0, b_e, b_w),
                jnp.where(ddx > 0, jnp.where(ddy < 0, b_ne, b_se), jnp.where(ddy > 0, b_sw, b_nw)),
            ),
        )
        is_tgt = (px == bx) & (py == by)
        blk = blk | _obj(lx, ly) | (_obj(px, py) & (~is_tgt))
        half_lp = is_half[jnp.clip(ly, 0, h - 1), jnp.clip(lx, 0, w - 1)] | is_half[jnp.clip(py, 0, h - 1), jnp.clip(px, 0, w - 1)]
        return blk & (~half_lp)

    def _body(st):
        x, y, dxy, lx, ly, active, ok = st
        dxy1 = dxy - dy
        do_y = dxy1 < 0
        y1_n = jnp.where(do_y, y + sy, y)
        dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
        x1_n = x + sx
        px = jnp.where(swap_xy, y1_n, x1_n)
        py = jnp.where(swap_xy, x1_n, y1_n)
        hit = active & _step_blk(lx, ly, px, py)
        ok = jnp.where(hit, jnp.bool_(False), ok)
        active = active & (~(hit | (x1_n == x1)))
        return (x1_n, y1_n, dxy2, px, py, active, ok)

    not_same = (ax != bx) | (ay != by)
    init = (x0, y0, dx >> 1, ax, ay, active_init & not_same, jnp.ones_like(active_init))
    _, _, _, _, _, _, ok = jax.lax.while_loop(lambda st: jnp.any(st[5]), _body, init)
    return ok


def exact_sees_path(cand, tu_to_tgt, my_flat, on_path, ter, is_w_door, h, w):
    """AIModule.cpp:3995-4001: true for `cand` tiles closer to travelTarget with hasTileSight to any `on_path` tile."""
    import jax

    n_tiles = h * w
    is_wall = ter == jnp.uint8(2)
    is_half = ter == jnp.uint8(1)
    m_p = min(64, n_tiles)
    p_vals, p_idxs = jax.lax.top_k(on_path.astype(jnp.int32), m_p)
    p_mask = p_vals > 0
    qy = p_idxs // w
    qx = p_idxs - qy * w
    todo0 = cand & (tu_to_tgt < tu_to_tgt[my_flat]) & jnp.any(p_mask)
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_exact_sees_path
    if pallas_brutal_full_enabled():
        return pallas_exact_sees_path(todo0, qx, qy, p_mask, ter, is_w_door, h, w)
    out0 = jnp.zeros((n_tiles,), dtype=jnp.bool_)

    def _body(st):
        todo, out = st
        p = jnp.argmax(todo).astype(jnp.int32)
        py = p // w
        px = p - py * w
        ok = has_tile_sight_batch(
            jnp.full((m_p,), px, jnp.int32), jnp.full((m_p,), py, jnp.int32),
            qx, qy, p_mask, ter, is_w_door, is_wall, is_half, h, w,
        )
        out = out.at[p].set(jnp.any(p_mask & ok))
        return todo.at[p].set(False), out

    _, out = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (todo0, out0))
    return out


def prepare_threat_ctx(enemy_reach, los_open, los_closed, ter, is_w_door, tile_y, tile_x, base_discover_fn, h, w):
    """Precompute exact discoverThreat lookup state with guaranteed lower-bound `t0`."""
    import jax

    er_f = enemy_reach.astype(jnp.float32)
    d_cl = ter == jnp.uint8(3)
    er_nondoor = jnp.where(d_cl.reshape(-1), jnp.float32(0.0), er_f)
    from jaxcom.mechanics.batching import gcond as _ptc_gcond
    _has_er_nd = jnp.any(er_nondoor > jnp.float32(0.0))
    _z_t0 = jnp.zeros((h * w,), dtype=jnp.float32)
    if los_closed is not None:
        t0 = _ptc_gcond(_has_er_nd, lambda _: base_discover_fn(los_closed, er_nondoor, tile_y, tile_x, w), lambda _: _z_t0, None)
    elif los_open is not None:
        _go_t0 = _has_er_nd & (~jnp.any(d_cl))
        t0 = _ptc_gcond(_go_t0, lambda _: base_discover_fn(los_open, er_nondoor, tile_y, tile_x, w), lambda _: _z_t0, None)
    else:
        t0 = _z_t0

    m_q = min(800, h * w)
    er_vals, er_idxs = jax.lax.top_k(er_f, m_q)
    er_qy = er_idxs // w
    er_qx = er_idxs - er_qy * w
    er_mask = er_vals > jnp.float32(0.0)
    is_wall = ter == jnp.uint8(2)
    is_half = ter == jnp.uint8(1)
    pure_wall_los = (~jnp.any(d_cl)) & (~jnp.any(is_half))
    return (er_vals, er_qy, er_qx, er_mask, ter, is_w_door, is_wall, is_half, t0, pure_wall_los)


def _eval_single_tile_threat(p, ctx, t_init, stop_on_any, h, w):
    """Exact AIModule.cpp:4091-4104 discoverThreat for one tile `p` via descending threat-bound early exit."""
    import jax

    er_vals, er_qy, er_qx, er_mask, ter, is_w_door, is_wall, is_half, _, pure_wall_los = ctx
    py = p // w
    px = p - py * w
    dist2 = (er_qy - py) ** 2 + (er_qx - px) ** 2
    dist = jnp.sqrt(dist2.astype(jnp.float32))
    valid_q = er_mask & (~(pure_wall_los & (dist2 <= jnp.int32(400))))
    sc_q = jnp.where(valid_q, er_vals / (dist + jnp.float32(1.0)), jnp.float32(0.0))
    b_q = min(64, int(er_vals.shape[0]))

    def _q_cond(qst):
        rem_sc, best_t = qst
        done = (best_t > jnp.float32(0.0)) if stop_on_any else jnp.bool_(False)
        return (~done) & (jnp.max(rem_sc) > best_t)

    def _q_body(qst):
        rem_sc, best_t = qst
        vals, q_loc = jax.lax.top_k(rem_sc, b_q)
        act = vals > best_t
        ok = has_tile_sight_batch(
            jnp.full((b_q,), px, jnp.int32), jnp.full((b_q,), py, jnp.int32),
            er_qx[q_loc], er_qy[q_loc], act, ter, is_w_door, is_wall, is_half, h, w,
        )
        best_t = jnp.maximum(best_t, jnp.max(jnp.where(act & ok, vals, jnp.float32(0.0))))
        return rem_sc.at[q_loc].set(jnp.float32(0.0)), best_t

    _, best_t = jax.lax.while_loop(_q_cond, _q_body, (sc_q, t_init))
    return best_t


def ordered_argmax(score_arr, node_ord=None, mask=None):
    """Maximize `score_arr` (over `mask` if given), breaking exact ties by `node_ord` ascending."""
    sc = jnp.where(mask, score_arr, jnp.float32(-1e9)) if mask is not None else score_arr
    if node_ord is None:
        return jnp.argmax(sc).astype(jnp.int32)
    mx = jnp.max(sc)
    tie_m = (sc == mx) if mask is None else (mask & (sc == mx))
    return jnp.where(
        mx > jnp.float32(-1e8),
        jnp.argmin(jnp.where(tie_m, node_ord, jnp.int32(2_000_000_000))).astype(jnp.int32),
        jnp.argmax(sc).astype(jnp.int32),
    )


_VCACHE_R = 12
_VCACHE_OFFS = tuple((dy, dx) for dy in range(-8, 9) for dx in range(-8, 9))
_VCACHE_DYS = tuple(o[0] for o in _VCACHE_OFFS)
_VCACHE_DXS = tuple(o[1] for o in _VCACHE_OFFS)
_VCACHE12_OFFS = tuple((dy, dx) for dy in range(-_VCACHE_R, _VCACHE_R + 1) for dx in range(-_VCACHE_R, _VCACHE_R + 1))
_VCACHE12_DYS = tuple(o[0] for o in _VCACHE12_OFFS)
_VCACHE12_DXS = tuple(o[1] for o in _VCACHE12_OFFS)
_VCACHE12_CHEB = tuple(float(max(abs(o[0]), abs(o[1]))) for o in _VCACHE12_OFFS)


def _vis_cache_eval(p, ctx, cost_flat, my_flat, t_init, stop_on_any, h, w, node_ord=None, node_elig=None, on_path=None, closer_path=None, active=None):
    """Exact AIModule.cpp:6623-6648 setVisibilityCache check for tile `p`: scans earlier nodes `p0`
    (cheb<=12 or start `my_flat`) with `hasTileSight(p0, r)` passing through `p`, accounting for
    early cache hits and cached shadowing from even earlier nodes `p00 -> p0 -> r` (`AIModule.cpp:4101, 6623`)."""
    import jax
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_vis_cache_eval_batch
    from jaxcom.mechanics.batching import gcond as _vc_gcond

    if pallas_brutal_full_enabled():
        act = jnp.bool_(True) if active is None else jnp.asarray(active, dtype=jnp.bool_)
        return pallas_vis_cache_eval_batch(
            p, act, t_init, ctx, cost_flat, my_flat, stop_on_any, h, w,
            node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path,
        )

    er_vals, er_qy, er_qx, er_mask, ter, is_w_door, is_wall, is_half, _, _ = ctx
    py = p // w
    px = p - py * w
    c_p = cost_flat[p]
    m_y = my_flat // w
    m_x = my_flat - m_y * w
    n_vc = len(_VCACHE12_OFFS)

    dys = jnp.asarray(_VCACHE12_DYS, dtype=jnp.int32)
    dxs = jnp.asarray(_VCACHE12_DXS, dtype=jnp.int32)
    p0y = jnp.concatenate([py + dys, m_y[None]])
    p0x = jnp.concatenate([px + dxs, m_x[None]])
    inb = (p0y >= 0) & (p0y < h) & (p0x >= 0) & (p0x < w)
    p0y_c = jnp.clip(p0y, 0, h - 1)
    p0x_c = jnp.clip(p0x, 0, w - 1)
    p0_f = p0y_c * w + p0x_c
    my_far = jnp.maximum(jnp.abs(m_y - py), jnp.abs(m_x - px)) > jnp.int32(_VCACHE_R)
    # AIModule.cpp:3750-4153: only nodes ordered before p in _allPathFindingNodes can populate cache before p
    ord_ok = (node_ord[p0_f] < node_ord[p]) if node_ord is not None else (cost_flat[p0_f] <= c_p)
    elig_ok = node_elig[p0_f] if node_elig is not None else jnp.bool_(True)
    valid_p0 = inb & (p0_f != p) & ord_ok & elig_ok
    valid_p0 = valid_p0.at[n_vc].set((my_flat != p) & my_far & (node_elig[my_flat] if node_elig is not None else jnp.bool_(True)))

    # Filter p0 that cannot even reach p unblocked (short <=12-tile rays)
    p0_sees_p = has_tile_sight_batch(
        p0x_c, p0y_c, jnp.full((n_vc + 1,), px, jnp.int32), jnp.full((n_vc + 1,), py, jnp.int32),
        valid_p0, ter, is_w_door, is_wall, is_half, h, w,
    )
    valid_p0 = valid_p0 & p0_sees_p

    def _search(_):
        dy_r = er_qy[None, :] - p0y_c[:, None]
        dx_r = er_qx[None, :] - p0x_c[:, None]
        swap = jnp.abs(dy_r) > jnp.abs(dx_r)
        ax0 = jnp.where(swap, p0y_c[:, None], p0x_c[:, None])
        ay0 = jnp.where(swap, p0x_c[:, None], p0y_c[:, None])
        ax1 = jnp.where(swap, er_qy[None, :], er_qx[None, :])
        ay1 = jnp.where(swap, er_qx[None, :], er_qy[None, :])
        apx = jnp.where(swap, py, px)
        apy = jnp.where(swap, px, py)
        dx = jnp.abs(ax1 - ax0)
        dy = jnp.abs(ay1 - ay0)
        sx = jnp.where(ax0 <= ax1, jnp.int32(1), jnp.int32(-1))
        sy = jnp.where(ay0 <= ay1, jnp.int32(1), jnp.int32(-1))
        k = (apx - ax0) * sx
        dx_s = jnp.maximum(dx, jnp.int32(1))
        m = (k * dy + ((dx_s - jnp.int32(1)) >> 1)) // dx_s
        on_bres = (k > jnp.int32(0)) & (k <= dx) & (apy == ay0 + sy * m)
        cand_mat = valid_p0[:, None] & er_mask[None, :] & on_bres

        dist_r = jnp.sqrt((dy_r * dy_r + dx_r * dx_r).astype(jnp.float32))
        ct_mat = er_vals[None, :] / (dist_r + jnp.float32(1.0))
        ct_flat = ct_mat.reshape(-1)
        dist_p = jnp.sqrt(((er_qy - py) ** 2 + (er_qx - px) ** 2).astype(jnp.float32))
        ct_p = er_vals / (dist_p + jnp.float32(1.0))
        ct_p_flat = jnp.broadcast_to(ct_p[None, :], cand_mat.shape).reshape(-1)

        if stop_on_any:
            cheb = jnp.asarray(_VCACHE12_CHEB + (float(_VCACHE_R + 1),), dtype=jnp.float32)
            prio = jnp.where(cand_mat, (jnp.float32(float(_VCACHE_R + 2)) - cheb[:, None]) * jnp.float32(1000.0) + ct_mat, jnp.float32(0.0)).reshape(-1)
        else:
            cand_mat = cand_mat & (ct_p[None, :] > t_init)
            prio = jnp.where(cand_mat, ct_p[None, :], jnp.float32(0.0)).reshape(-1)

        p0x_f = jnp.broadcast_to(p0x_c[:, None], cand_mat.shape).reshape(-1)
        p0y_f = jnp.broadcast_to(p0y_c[:, None], cand_mat.shape).reshape(-1)
        rqx_f = jnp.broadcast_to(er_qx[None, :], cand_mat.shape).reshape(-1)
        rqy_f = jnp.broadcast_to(er_qy[None, :], cand_mat.shape).reshape(-1)
        p0f_b = jnp.broadcast_to(p0_f[:, None], cand_mat.shape).reshape(-1)
        rfl_b = jnp.broadcast_to((er_qy * w + er_qx)[None, :], cand_mat.shape).reshape(-1)
        pos_keys = er_qx * h + er_qy
        b_c = min(64, int(prio.shape[0]))
        b_e = min(16, int(er_vals.shape[0]))
        dys_s = jnp.asarray(_VCACHE_DYS, dtype=jnp.int32)
        dxs_s = jnp.asarray(_VCACHE_DXS, dtype=jnp.int32)

        def _dir_shadowed(qx0, qy0, rkx, rky, ct_r, act_f=None):
            # AIModule.cpp:4101: earlier PositionComparator (x,y) r' with ct(p0, r') >= ct_r shadows r
            rk_hit = rkx * h + rky
            d2 = (er_qy - qy0) ** 2 + (er_qx - qx0) ** 2
            ct_all = er_vals / (jnp.sqrt(d2.astype(jnp.float32)) + jnp.float32(1.0))
            gate_e = er_mask & (pos_keys < rk_hit) & (ct_all >= ct_r)
            if act_f is not None:
                gate_e = gate_e & act_f
            sc_e = jnp.where(gate_e, ct_all, jnp.float32(0.0))

            def _ec(st):
                return (~st[1]) & (jnp.max(st[0]) > jnp.float32(0.0))

            def _eb(st):
                rm_e, _ = st
                v_e, l_e = jax.lax.top_k(rm_e, b_e)
                a_e = v_e > jnp.float32(0.0)
                ok_e = has_tile_sight_batch(
                    jnp.full((b_e,), qx0, jnp.int32), jnp.full((b_e,), qy0, jnp.int32),
                    er_qx[l_e], er_qy[l_e], a_e, ter, is_w_door, is_wall, is_half, h, w,
                )
                return rm_e.at[l_e].set(jnp.float32(0.0)), jnp.any(a_e & ok_e)

            _, shad = jax.lax.while_loop(_ec, _eb, (sc_e, jnp.bool_(False)))
            return shad

        def _any_p00_cached(px0, py0, rxs, rys, active_r, excl_p, act_f=None):
            # AIModule.cpp:6623, 6643-6648: check if an earlier node p00 (ord[p00] < ord[p0]) unshadowed-saw r
            # along a ray passing through p0 (and optionally skipping p00 that also caches p directly).
            pf0 = py0 * w + px0
            p00y = jnp.concatenate([py0 + dys_s, m_y[None]])
            p00x = jnp.concatenate([px0 + dxs_s, m_x[None]])
            inb00 = (p00y >= 0) & (p00y < h) & (p00x >= 0) & (p00x < w)
            p00y_c = jnp.clip(p00y, 0, h - 1)
            p00x_c = jnp.clip(p00x, 0, w - 1)
            p00_f = p00y_c * w + p00x_c
            my_far00 = jnp.maximum(jnp.abs(m_y - py0), jnp.abs(m_x - px0)) > jnp.int32(8)
            ord_ok00 = (node_ord[p00_f] < node_ord[pf0]) if node_ord is not None else (cost_flat[p00_f] <= cost_flat[pf0])
            elig_ok00 = node_elig[p00_f] if node_elig is not None else jnp.bool_(True)
            v00 = inb00 & (p00_f != pf0) & ord_ok00 & elig_ok00
            v00 = v00.at[289].set((my_flat != pf0) & my_far00 & (node_elig[my_flat] if node_elig is not None else jnp.bool_(True)))

            dy2 = rys[None, :] - p00y_c[:, None]
            dx2 = rxs[None, :] - p00x_c[:, None]
            sw2 = jnp.abs(dy2) > jnp.abs(dx2)
            bx0 = jnp.where(sw2, p00y_c[:, None], p00x_c[:, None])
            by0 = jnp.where(sw2, p00x_c[:, None], p00y_c[:, None])
            bx1 = jnp.where(sw2, rys[None, :], rxs[None, :])
            by1 = jnp.where(sw2, rxs[None, :], rys[None, :])
            bpx = jnp.where(sw2, py0, px0)
            bpy = jnp.where(sw2, px0, py0)
            ddx = jnp.abs(bx1 - bx0)
            ddy = jnp.abs(by1 - by0)
            ssx = jnp.where(bx0 <= bx1, jnp.int32(1), jnp.int32(-1))
            ssy = jnp.where(by0 <= by1, jnp.int32(1), jnp.int32(-1))
            kk = (bpx - bx0) * ssx
            ddx_s = jnp.maximum(ddx, jnp.int32(1))
            mm = (kk * ddy + ((ddx_s - jnp.int32(1)) >> 1)) // ddx_s
            on_b2 = v00[:, None] & active_r[None, :] & (kk > jnp.int32(0)) & (kk <= ddx) & (bpy == by0 + ssy * mm)
            if excl_p:
                qpx = jnp.where(sw2, py, px)
                qpy = jnp.where(sw2, px, py)
                kkp = (qpx - bx0) * ssx
                mmp = (kkp * ddy + ((ddx_s - jnp.int32(1)) >> 1)) // ddx_s
                on_b2 = on_b2 & (~((kkp > jnp.int32(0)) & (kkp <= ddx) & (qpy == by0 + ssy * mmp)))

            b00 = 16
            p00x_flat = jnp.broadcast_to(p00x_c[:, None], on_b2.shape).reshape(-1)
            p00y_flat = jnp.broadcast_to(p00y_c[:, None], on_b2.shape).reshape(-1)
            rx_flat = jnp.broadcast_to(rxs[None, :], on_b2.shape).reshape(-1)
            ry_flat = jnp.broadcast_to(rys[None, :], on_b2.shape).reshape(-1)
            todo0 = on_b2.reshape(-1)
            if act_f is not None:
                todo0 = todo0 & act_f

            def _c0(s):
                return (~s[1]) & jnp.any(s[0])

            def _b0(s):
                td, hit0 = s
                _, loc0 = jax.lax.top_k(td.astype(jnp.int32), b00)
                a0 = td[loc0]
                ok0 = has_tile_sight_batch(p00x_flat[loc0], p00y_flat[loc0], rx_flat[loc0], ry_flat[loc0], a0, ter, is_w_door, is_wall, is_half, h, w)
                hits0 = a0 & ok0

                def _chk_unshad_00(_):
                    def _uc(ust):
                        rem_h, acc = ust
                        return (~acc) & jnp.any(rem_h)

                    def _ub(ust):
                        rem_h, acc = ust
                        i = jnp.argmax(rem_h).astype(jnp.int32)
                        h_on = rem_h[i]
                        rx_i, ry_i = rx_flat[loc0[i]], ry_flat[loc0[i]]
                        px_i, py_i = p00x_flat[loc0[i]], p00y_flat[loc0[i]]
                        er_i = er_vals[jnp.argmax((er_qy == ry_i) & (er_qx == rx_i))]
                        ct_i = er_i / (jnp.sqrt(((ry_i - py_i) ** 2 + (rx_i - px_i) ** 2).astype(jnp.float32)) + jnp.float32(1.0))
                        ok_i = h_on & (~_dir_shadowed(px_i, py_i, rx_i, ry_i, ct_i, act_f=h_on))
                        return rem_h.at[i].set(False), acc | ok_i

                    _, acc_f = jax.lax.while_loop(_uc, _ub, (hits0, jnp.bool_(False)))
                    return acc_f

                unsh = _vc_gcond(jnp.any(hits0), _chk_unshad_00, lambda _: jnp.bool_(False), None)
                return td.at[loc0].set(False), hit0 | unsh

            _, hit_any = jax.lax.while_loop(_c0, _b0, (todo0, jnp.bool_(False)))
            return hit_any

        def _not_shadowed(px0, py0, rkx, rky, ct_h, act_f):
            # AIModule.cpp:6623: skip if (p0, r) already hit cache via p00 -> p0 -> r (without hitting p)
            already = _any_p00_cached(px0, py0, jnp.array([rkx], jnp.int32), jnp.array([rky], jnp.int32), jnp.array([True]), excl_p=True, act_f=act_f)
            need_sh = act_f & (~already)

            def _chk_shad(_):
                # AIModule.cpp:4101 + PositionComparator (x,y): p0 skips r if an earlier r' already has ct >= ct_h (direct or cached)
                rk_hit = rkx * h + rky
                d2 = (er_qy - py0) ** 2 + (er_qx - px0) ** 2
                ct_all = er_vals / (jnp.sqrt(d2.astype(jnp.float32)) + jnp.float32(1.0))
                sc_e = jnp.where(need_sh & er_mask & (pos_keys < rk_hit) & (ct_all >= ct_h), ct_all, jnp.float32(0.0))

                def _ec(st):
                    return (~st[1]) & (jnp.max(st[0]) > jnp.float32(0.0))

                def _eb(st):
                    rm_e, _ = st
                    v_e, l_e = jax.lax.top_k(rm_e, b_e)
                    a_e = v_e > jnp.float32(0.0)
                    ok_e = has_tile_sight_batch(
                        jnp.full((b_e,), px0, jnp.int32), jnp.full((b_e,), py0, jnp.int32),
                        er_qx[l_e], er_qy[l_e], a_e, ter, is_w_door, is_wall, is_half, h, w,
                    )
                    dir_s = jnp.any(a_e & ok_e)
                    need_cac = (~dir_s) & jnp.any(a_e & (~ok_e))
                    cac_s = _vc_gcond(
                        need_cac,
                        lambda __: _any_p00_cached(px0, py0, er_qx[l_e], er_qy[l_e], a_e & (~ok_e), excl_p=False, act_f=need_cac),
                        lambda __: jnp.bool_(False),
                        None,
                    )
                    return rm_e.at[l_e].set(jnp.float32(0.0)), dir_s | cac_s

                _, shad = jax.lax.while_loop(_ec, _eb, (sc_e, jnp.bool_(False)))
                return ~shad

            return _vc_gcond(need_sh, _chk_shad, lambda _: jnp.bool_(False), None)

        def _ccond(cst):
            rem_p, hit, cur_t = cst
            if stop_on_any:
                return (~hit) & (jnp.max(rem_p) > jnp.float32(0.0))
            return jnp.max(rem_p) > cur_t

        def _cbody(cst):
            rem_p, hit, cur_t = cst
            vals, loc = jax.lax.top_k(rem_p, b_c)
            act = vals > (jnp.float32(0.0) if stop_on_any else cur_t)
            ok = has_tile_sight_batch(p0x_f[loc], p0y_f[loc], rqx_f[loc], rqy_f[loc], act, ter, is_w_door, is_wall, is_half, h, w)
            hits = act & ok
            any_h = jnp.any(hits)
            h_i = jnp.argmax(hits)
            real_hit = _vc_gcond(
                any_h,
                # AIModule.cpp:3744, 3999: hasTileSight along pathToEnemyPositions runs unshadowed before 4101
                lambda _: (
                    (on_path[rfl_b[loc[h_i]]] & ((p0f_b[loc[h_i]] == my_flat) | (closer_path[p0f_b[loc[h_i]]] if closer_path is not None else jnp.bool_(False))))
                    if on_path is not None
                    else jnp.bool_(False)
                ) | _not_shadowed(p0x_f[loc[h_i]], p0y_f[loc[h_i]], rqx_f[loc[h_i]], rqy_f[loc[h_i]], ct_flat[loc[h_i]], any_h),
                lambda _: jnp.bool_(False),
                None,
            )
            keep_other = any_h & (~real_hit) & hits & (jnp.arange(b_c, dtype=jnp.int32) != h_i)
            upd = jnp.where(keep_other, rem_p[loc], jnp.float32(0.0))
            new_t = jnp.where(real_hit, jnp.maximum(cur_t, ct_p_flat[loc[h_i]]), cur_t)
            return rem_p.at[loc].set(upd), hit | real_hit, new_t

        prio_eff = jnp.where(active, prio, jnp.float32(0.0)) if active is not None else prio
        _, hit, best_t = jax.lax.while_loop(_ccond, _cbody, (prio_eff, jnp.bool_(False), t_init))
        return hit, best_t

    _vc_go = jnp.any(valid_p0) & jnp.any(er_mask)
    if active is not None:
        _vc_go = _vc_go & jnp.asarray(active, dtype=jnp.bool_)
    return _vc_gcond(_vc_go, _search, lambda _: (jnp.bool_(False), t_init), None)


def _has_vis_cache_threat(p, ctx, cost_flat, my_flat, h, w, node_ord=None, node_elig=None, on_path=None, closer_path=None, active=None):
    """Exact AIModule.cpp:6643-6648 setVisibilityCache check for tile `p`."""
    hit, _ = _vis_cache_eval(
        p, ctx, cost_flat, my_flat, jnp.float32(0.0), True, h, w,
        node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path, active=active,
    )
    return hit


def find_first_safe_tile(ctx, cand_mask, score_arr, h, w, node_ord=None, cost_flat=None, my_flat=None, node_elig=None, on_path=None, closer_path=None):
    """Test `cand_mask` tiles in descending `score_arr` order; stop at first tile with exact discoverThreat == 0."""
    import jax
    from jaxcom.bots.pallas_brutal_full import (
        pallas_brutal_full_enabled,
        pallas_eval_direct_threat_all,
        pallas_vis_cache_eval_batch,
    )
    from jaxcom.mechanics.batching import gcond as _ff_gcond

    t0 = ctx[8]
    rem0 = cand_mask & (t0 == jnp.float32(0.0))

    if pallas_brutal_full_enabled():
        dt_all = pallas_eval_direct_threat_all(rem0, ctx, h, w)
        cand_safe0 = rem0 & (dt_all == jnp.float32(0.0))
        all_p = jnp.arange(h * w, dtype=jnp.int32)
        if cost_flat is not None and my_flat is not None:
            # Stage 1: check top-1 direct-safe candidate (~94% hit rate, avoids checking rest!)
            has_c0 = jnp.any(cand_safe0)
            p1 = ordered_argmax(score_arr, node_ord, cand_safe0)
            h1, _ = pallas_vis_cache_eval_batch(
                p1, has_c0, jnp.float32(0.0), ctx, cost_flat, my_flat, True, h, w,
                node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path,
            )
            p1_safe = has_c0 & (~h1)
            rem_c1 = cand_safe0.at[p1].set(False)
            need_rest = has_c0 & h1 & jnp.any(rem_c1)

            def _do_rest(_):
                vc_rest, _ = pallas_vis_cache_eval_batch(
                    all_p, rem_c1 & need_rest, jnp.zeros((h * w,), dtype=jnp.float32), ctx, cost_flat, my_flat, True, h, w,
                    node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path,
                )
                is_s = rem_c1 & need_rest & (~vc_rest)
                fr = jnp.any(is_s)
                pr = jnp.where(fr, ordered_argmax(score_arr, node_ord, is_s), jnp.int32(0))
                return fr, pr

            f_rest, p_rest = _ff_gcond(need_rest, _do_rest, lambda _: (jnp.bool_(False), jnp.int32(0)), None)
            found = jnp.where(p1_safe, jnp.bool_(True), f_rest)
            best_p = jnp.where(p1_safe, p1, p_rest)
        else:
            found = jnp.any(cand_safe0)
            best_p = jnp.where(found, ordered_argmax(score_arr, node_ord, cand_safe0), jnp.int32(0))

        bs = score_arr[best_p]
        if node_ord is not None:
            tie_before = jnp.where(bs > jnp.float32(-1e8), node_ord < node_ord[best_p], all_p < best_p)
        else:
            tie_before = all_p < best_p
        before_best = (score_arr > bs) | ((score_arr == bs) & tie_before)
        proved_unsafe = jnp.where(found, rem0 & before_best, rem0)
        return found, best_p, proved_unsafe

    unsafe0 = jnp.zeros_like(cand_mask)

    def _c(st):
        rm, found, _, _ = st
        return (~found) & jnp.any(rm)

    def _b(st):
        rm, found_cur, _, uns = st
        p = ordered_argmax(score_arr, node_ord, rm)
        active_lane = (~found_cur) & rm[p]
        th = _eval_single_tile_threat(p, ctx, jnp.float32(0.0), True, h, w)
        safe = (th == jnp.float32(0.0)) & active_lane
        if cost_flat is not None and my_flat is not None:
            safe = _ff_gcond(
                safe,
                lambda _: ~_has_vis_cache_threat(p, ctx, cost_flat, my_flat, h, w, node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path, active=safe),
                lambda _: jnp.bool_(False),
                None,
            )
        return rm.at[p].set(False), safe, jnp.where(safe, p, jnp.int32(0)), uns.at[p].set(~safe)

    _, found, best_p, proved_unsafe = jax.lax.while_loop(_c, _b, (rem0, jnp.bool_(False), jnp.int32(0), unsafe0))
    return found, best_p, proved_unsafe


def exact_good_okay_cover(ctx, rem_all, door_demote, base_great, tie_brk, cuddle_mod, h, w, node_ord=None, cost_flat=None, my_flat=None, node_elig=None, on_path=None, closer_path=None):
    """Evaluate exact discoverThreat (including AIModule.cpp:6643-6648 _visibilityCache) over `rem_all`."""
    import jax
    from jaxcom.bots.pallas_brutal_full import (
        pallas_brutal_full_enabled,
        pallas_eval_direct_threat_all,
        pallas_vis_cache_eval_batch,
    )

    t0 = ctx[8]
    use_pallas = pallas_brutal_full_enabled()
    if use_pallas:
        dt_exact = pallas_eval_direct_threat_all(rem_all, ctx, h, w)
    else:
        def _tb(st):
            rm, dt_arr = st
            p = jnp.argmax(rm).astype(jnp.int32)
            th = _eval_single_tile_threat(p, ctx, t0[p], False, h, w)
            return rm.at[p].set(False), dt_arr.at[p].set(th)

        _, dt_exact = jax.lax.while_loop(lambda st: jnp.any(st[0]), _tb, (rem_all, t0))
    z_mask = jnp.zeros_like(rem_all)
    if cost_flat is not None and my_flat is not None:
        # AIModule.cpp:4101, 6643-6648: evaluate _visibilityCache on all direct-zero tiles (~has_th) first
        z_mask = rem_all & (dt_exact <= jnp.float32(0.0))
        if use_pallas:
            all_p = jnp.arange(h * w, dtype=jnp.int32)
            _, dt_z = pallas_vis_cache_eval_batch(
                all_p, z_mask, jnp.zeros((h * w,), dtype=jnp.float32), ctx, cost_flat, my_flat, False, h, w,
                node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path,
            )
            dt_exact = jnp.where(z_mask, dt_z, dt_exact)
        else:
            def _zb(st):
                rm_z, dt_a = st
                p = jnp.argmax(rm_z).astype(jnp.int32)
                _, dt_p = _vis_cache_eval(
                    p, ctx, cost_flat, my_flat, jnp.float32(0.0), False, h, w,
                    node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path,
                )
                return rm_z.at[p].set(False), dt_a.at[p].set(dt_p)

            _, dt_exact = jax.lax.while_loop(lambda st: jnp.any(st[0]), _zb, (z_mask, dt_exact))

    has_th = dt_exact > jnp.float32(0.0)
    bgood = (jnp.float32(100.0) / jnp.maximum(dt_exact, jnp.float32(1e-4)) + tie_brk) / cuddle_mod
    gd_arr = jnp.where(
        rem_all & (~has_th) & door_demote,
        base_great,
        jnp.where(rem_all & has_th & (~door_demote), bgood, jnp.float32(0.0)),
    )
    ok_arr = jnp.where(rem_all & has_th & door_demote, bgood, jnp.float32(0.0))

    if cost_flat is not None and my_flat is not None:
        def _refine_bucket(arr, unrefined_cand):
            # Cache hits can only increase dt_exact (lower score), so arr is a tight upper bound for unrefined_cand.
            rem0 = unrefined_cand & (arr > jnp.float32(0.0))
            ex_mask = (~unrefined_cand) & (arr > jnp.float32(0.0))
            ex_f = ordered_argmax(arr, node_ord, ex_mask) if node_ord is not None else jnp.argmax(jnp.where(ex_mask, arr, jnp.float32(0.0))).astype(jnp.int32)
            has_ex = jnp.any(ex_mask)
            best_f0 = jnp.where(has_ex, ex_f, jnp.int32(0))
            best_s0 = jnp.where(has_ex, arr[ex_f], jnp.float32(0.0))

            def _rc(st):
                rm, _, ar, _, bs = st
                rem_max = jnp.max(jnp.where(rm, ar, jnp.float32(0.0)))
                return jnp.any(rm) & (rem_max >= bs) & (rem_max > jnp.float32(0.0))

            def _rb(st):
                rm, dt_a, ar, bf, bs = st
                p = ordered_argmax(ar, node_ord, rm) if node_ord is not None else jnp.argmax(jnp.where(rm, ar, jnp.float32(-1.0))).astype(jnp.int32)
                act_p = rm[p] & (ar[p] >= bs) & (ar[p] > jnp.float32(0.0))
                _, dt_p = _vis_cache_eval(
                    p, ctx, cost_flat, my_flat, dt_a[p], False, h, w,
                    node_ord=node_ord, node_elig=node_elig, on_path=on_path, closer_path=closer_path,
                    active=act_p,
                )
                sc_p = (jnp.float32(100.0) / jnp.maximum(dt_p, jnp.float32(1e-4)) + tie_brk[p]) / cuddle_mod[p]
                better = (sc_p > bs) | ((sc_p == bs) & ((node_ord[p] < node_ord[bf]) if node_ord is not None else (p < bf))) | (bs <= jnp.float32(0.0))
                return rm.at[p].set(False), dt_a.at[p].set(dt_p), ar.at[p].set(sc_p), jnp.where(better, p, bf), jnp.where(better, sc_p, bs)

            _, dt_o, ar_o, bf_o, bs_o = jax.lax.while_loop(_rc, _rb, (rem0, dt_exact, arr, best_f0, best_s0))
            return dt_o, ar_o, bf_o, bs_o

        from jaxcom.mechanics.batching import gcond as _eg_gcond

        dt_exact, gd_arr, bgd_f, bgd_s = _refine_bucket(gd_arr, rem_all & has_th & (~door_demote) & (~z_mask))
        _need_ok_ref = bgd_s <= jnp.float32(0.0)
        dt_exact, ok_arr, bok_f, bok_s = _eg_gcond(
            _need_ok_ref,
            lambda _: _refine_bucket(ok_arr, rem_all & has_th & door_demote & (~z_mask) & _need_ok_ref),
            lambda _: (dt_exact, ok_arr, jnp.int32(0), jnp.float32(0.0)),
            None,
        )
        return dt_exact, gd_arr, bgd_f, bgd_s, ok_arr, bok_f, bok_s

    bgd_f = ordered_argmax(gd_arr, node_ord) if node_ord is not None else jnp.argmax(gd_arr).astype(jnp.int32)
    bok_f = ordered_argmax(ok_arr, node_ord) if node_ord is not None else jnp.argmax(ok_arr).astype(jnp.int32)
    return dt_exact, gd_arr, bgd_f, gd_arr[bgd_f], ok_arr, bok_f, ok_arr[bok_f]


def west_door_mask(ter, h, w):
    """West-wall closed door mask (`oracle_main.cpp:116`): closed door with wall/door/OOB N & S."""
    door = ter == jnp.uint8(3)
    wl = (ter == jnp.uint8(2)) | door
    wl_pad = jnp.pad(wl, ((1, 1), (0, 0)), constant_values=True)
    return door & wl_pad[0:h, :] & wl_pad[2 : h + 2, :]


def _vox_3d_can_hit_unit_batch(
    ox_v, oy_v, oz_v, tx_v, ty_v, tz_v, uminx, umaxx, uminy, umaxy, th,
    ter, ug, uh, is_w_door, my_uid, active_init, h, w,
):
    """Vectorized 3D `TileEngine::calculateLineVoxel` for `canTargetUnit` (`TileEngine.cpp:60-159, 4833-5098`)."""
    import jax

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

    def _chk(vx, vy, vz):
        oob = (vz < 0) | (vz >= 24) | (vx < 0) | (vx >= w * 16) | (vy < 0) | (vy >= h * 16)
        tx_ = jnp.clip(vx >> 4, 0, w - 1)
        ty_ = jnp.clip(vy >> 4, 0, h - 1)
        lx = vx & 15
        ly = vy & 15
        lz = jnp.clip(vz, 0, 23) >> 1
        tv = ter[ty_, tx_]
        floor_hit = lz == 0
        wall_hit = tv == jnp.uint8(2)
        half_hit = (tv == jnp.uint8(1)) & (lz < 6)
        door_hit = (tv == jnp.uint8(3)) & jnp.where(is_w_door[ty_, tx_], (15 - lx) < 2, ly < 2)
        ter_hit = oob | floor_hit | wall_hit | half_hit | door_hit
        u = ug[ty_, tx_].astype(jnp.int32)
        u_hit = (
            (~ter_hit)
            & (u >= 0)
            & (u != my_uid)
            & (vz > 0)
            & (vz <= uh[jnp.clip(u, 0, uh.shape[0] - 1)])
            & (((2 * lx - 15) ** 2 + (2 * ly - 15) ** 2) <= 36)
        )
        ok_tgt = (
            u_hit
            & (vx >= uminx)
            & (vx <= umaxx)
            & (vy >= uminy)
            & (vy <= umaxy)
            & (vz >= 1)
            & (vz <= th)
        )
        return (ter_hit | u_hit), ok_tgt

    def _unswap(x_, y_, z_):
        cx1 = jnp.where(swap_xz, z_, x_)
        cz1 = jnp.where(swap_xz, x_, z_)
        cx2 = jnp.where(swap_xy, y_, cx1)
        cy2 = jnp.where(swap_xy, cx1, y_)
        return cx2, cy2, cz1

    def _cond(st):
        return jnp.any(st[6])

    def _body(st):
        x, y, z, dxy, dxz, hit_ok, active = st
        cx1, cy1, cz1 = _unswap(x, y, z)
        any1, ok1 = _chk(cx1, cy1, cz1)
        done1 = active & any1
        hit_ok = jnp.where(done1, ok1, hit_ok)
        act1 = active & (~done1) & (x != x1)

        dxy2 = dxy - dy
        dxz2 = dxz - dz
        do_y = act1 & (dxy2 < 0)
        y2 = jnp.where(do_y, y + sy, y)
        dxy3 = jnp.where(do_y, dxy2 + dx, dxy2)
        cxy, cyy, czy = _unswap(x, y2, z)
        anyy, oky = _chk(cxy, cyy, czy)
        doney = do_y & anyy
        hit_ok = jnp.where(doney, oky, hit_ok)
        act2 = act1 & (~doney)

        do_z = act2 & (dxz2 < 0)
        z2 = jnp.where(do_z, z + sz, z)
        dxz3 = jnp.where(do_z, dxz2 + dx, dxz2)
        cxz, cyz, czz = _unswap(x, y2, z2)
        anyz, okz = _chk(cxz, cyz, czz)
        donez = do_z & anyz
        hit_ok = jnp.where(donez, okz, hit_ok)
        act3 = act2 & (~donez)

        return (x + sx, y2, z2, dxy3, dxz3, hit_ok, act3)

    init = (x0, y0, z0, dx >> 1, dx >> 1, jnp.zeros_like(active_init), active_init)
    _, _, _, _, _, hit_ok, _ = jax.lax.while_loop(_cond, _body, init)
    return hit_ok


def can_target_unit_ai_batch(
    ox_tile, oy_tile, s_kneel, tx_arr, ty_arr, t_kneel_arr, active_init, ter, ug, uh, my_uid, dir_fn, h, w,
):
    """Exact AI-branch `TileEngine::canTargetUnit` (`TileEngine.cpp:2527-2587, 6394-6502`, `AIModule.cpp:1426, 5367`)."""
    import jax
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_can_target_unit_ai_batch

    is_w_door = west_door_mask(ter, h, w)
    dirs = dir_fn(ty_arr - oy_tile, tx_arr - ox_tile)
    if pallas_brutal_full_enabled():
        return pallas_can_target_unit_ai_batch(
            ox_tile, oy_tile, s_kneel, tx_arr, ty_arr, t_kneel_arr, dirs, active_init,
            ter, ug, uh, is_w_door, my_uid, h, w,
        )
    shift_x = jnp.array([8, 14, 15, 15, 8, 1, 1, 1], dtype=jnp.int32)
    shift_y = jnp.array([1, 1, 8, 15, 15, 15, 8, 1], dtype=jnp.int32)
    ox_v = ox_tile * 16 + shift_x[dirs]
    oy_v = oy_tile * 16 + shift_y[dirs]
    oz_v = jnp.where(s_kneel, jnp.int32(14), jnp.int32(22)) - jnp.int32(4)

    th = jnp.where(t_kneel_arr, jnp.int32(14), jnp.int32(22))
    tvx = tx_arr * 16 + 8
    tvy = ty_arr * 16 + 8
    rx = (tvx - ox_v).astype(jnp.float32)
    ry = (tvy - oy_v).astype(jnp.float32)
    d2 = rx * rx + ry * ry
    dist = jnp.sqrt(jnp.maximum(d2, jnp.float32(1e-6)))
    norm = jnp.float32(3.0) / dist
    rel_x = jnp.floor(ry * norm + jnp.float32(0.5)).astype(jnp.int32)
    rel_y = jnp.floor(-rx * norm + jnp.float32(0.5)).astype(jnp.int32)

    zero = jnp.zeros_like(rel_x)
    # 16 scan points matching AI horizontalSlices (4) x verticalSlices (3, 3, 5, 5)
    vox_seq = jnp.stack(
        [zero, rel_x, -rel_x, zero, rel_x, -rel_x,
         zero, rel_x, -rel_x, rel_y, -rel_y, zero, rel_x, -rel_x, rel_y, -rel_y],
        axis=0,
    )  # (16, N)
    voy_seq = jnp.stack(
        [zero, rel_y, -rel_y, zero, rel_y, -rel_y,
         zero, rel_y, -rel_y, -rel_x, rel_x, zero, rel_y, -rel_y, -rel_x, rel_x],
        axis=0,
    )  # (16, N)
    h34 = (th * 3) // 4
    h14 = jnp.where(t_kneel_arr, jnp.int32(5), jnp.int32(7))  # 1 + ceil(th * 0.25)
    ones = jnp.ones_like(th)
    sz_seq = jnp.stack(
        [h34, h34, h34, h14, h14, h14,
         th, th, th, th, th, ones, ones, ones, ones, ones],
        axis=0,
    )  # (16, N)

    uminx, umaxx = tvx - 4, tvx + 4
    uminy, umaxy = tvy - 4, tvy + 4
    need0 = active_init & (d2 > jnp.float32(0.0))

    def _cond(st):
        k, need, _ = st
        return (k < jnp.int32(16)) & jnp.any(need)

    def _body(st):
        k, need, found = st
        ok = _vox_3d_can_hit_unit_batch(
            ox_v, oy_v, oz_v, tvx + vox_seq[k], tvy + voy_seq[k], sz_seq[k],
            uminx, umaxx, uminy, umaxy, th, ter, ug, uh, is_w_door, my_uid, need, h, w,
        )
        found2 = found | ok
        return k + jnp.int32(1), need & (~ok), found2

    _, _, found = jax.lax.while_loop(_cond, _body, (jnp.int32(0), need0, jnp.zeros_like(need0)))
    return found


_CUDDLE_OFFS = tuple((dy, dx) for dy in range(-4, 5) for dx in range(-4, 5) if dy * dy + dx * dx < 25)
_CUDDLE_DYS = tuple(o[0] for o in _CUDDLE_OFFS)
_CUDDLE_DXS = tuple(o[1] for o in _CUDDLE_OFFS)


def cuddle_quick_lof(reachable, a_pos_all, a_alive_other, ally_ids, uid, ter, ug, is_w_door, h, w):
    """Exact C++ cuddleAvoidModifier using 3D z=12 quickLineOfFire (AIModule.cpp:3810-3817, 5503-5541)."""
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_cuddle_quick_lof

    if pallas_brutal_full_enabled():
        return pallas_cuddle_quick_lof(reachable, a_pos_all, a_alive_other, ally_ids, uid, ter, ug, is_w_door, h, w)
    dys = jnp.asarray(_CUDDLE_DYS, dtype=jnp.int32)
    dxs = jnp.asarray(_CUDDLE_DXS, dtype=jnp.int32)
    dists = jnp.sqrt((dys * dys + dxs * dxs).astype(jnp.float32))
    ty = a_pos_all[:, 0:1] + dys[None, :]
    tx = a_pos_all[:, 1:2] + dxs[None, :]
    in_b = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    ty_c = jnp.clip(ty, 0, h - 1)
    tx_c = jnp.clip(tx, 0, w - 1)
    t_flat = ty_c * w + tx_c
    active = a_alive_other[:, None] & in_b & reachable[t_flat]
    ay = jnp.broadcast_to(a_pos_all[:, 0:1], ty.shape)
    ax = jnp.broadcast_to(a_pos_all[:, 1:2], tx.shape)
    tuid = jnp.broadcast_to(ally_ids[:, None], ty.shape)
    ok = _vox_clear_batch(
        tx_c.reshape(-1), ty_c.reshape(-1), ax.reshape(-1), ay.reshape(-1),
        active.reshape(-1), jnp.ones((ty.size,), dtype=jnp.bool_),
        tuid.reshape(-1), ter, ug, uid, is_w_door, h, w,
    ).reshape(ty.shape)
    add_per_pair = jnp.where(active & ok, jnp.float32(1.0) - dists[None, :] * jnp.float32(0.2), jnp.float32(0.0))
    cuddle_add = jnp.zeros((h * w,), dtype=jnp.float32).at[t_flat.reshape(-1)].add(add_per_pair.reshape(-1))
    return jnp.float32(1.0) + cuddle_add


def undamaged_armor_4(state, params):
    """Undamaged 4-side armor `[FRONT, RIGHT, REAR, LEFT]` for every unit (`AIModule.cpp:5284-5298, 7110-7124`)."""
    if getattr(state, "unit_armor_id", None) is None:
        return state.unit_armor.astype(jnp.int32)
    rules = params.rules
    armor_tbl = rules.armor_sides_exact if params.enable_exact_damage_types else rules.armor_sides
    aid = jnp.clip(state.unit_armor_id.astype(jnp.int32), 0, armor_tbl.shape[0] - 1)
    base4 = armor_tbl[aid].astype(jnp.int32)
    if bool(params.enable_core_species) and getattr(state, "unit_species", None) is not None:
        from jaxcom.mechanics.core_species import CORE_SPECIES_ARMOR
        sp_arr = jnp.asarray(CORE_SPECIES_ARMOR, dtype=jnp.int32)
        sp = state.unit_species.astype(jnp.int32)
        use_sp = (state.unit_armor_id == jnp.int32(0)) & (sp > jnp.int32(0))
        base4 = jnp.where(use_sp[:, None], sp_arr[jnp.clip(sp, 0, sp_arr.shape[0] - 1)], base4)
    return jnp.maximum(base4, state.unit_armor.astype(jnp.int32))


def undamaged_under_armor(state, params):
    """Undamaged under-armor for every unit (`AIModule.cpp:5298, 7124`)."""
    if getattr(state, "unit_armor_id", None) is not None and hasattr(params.rules, "armor_under"):
        aid = jnp.clip(state.unit_armor_id.astype(jnp.int32), 0, params.rules.armor_under.shape[0] - 1)
        return params.rules.armor_under[aid].astype(jnp.int32)
    if getattr(state, "unit_under_armor", None) is not None:
        return state.unit_under_armor.astype(jnp.int32)
    return jnp.zeros((state.unit_pos.shape[0],), dtype=jnp.int32)


def projectile_harm_friends_batch(
    ox_tile, oy_tile, tx_tile, ty_tile, a_pos_all, a_alive_other, active_init, ter, ug, my_uid, is_w_door, h, w,
):
    """Exact `AIModule::projectileMayHarmFriends` (`AIModule.cpp:6268-6290`) via `calculateLineTile`."""
    import jax
    from jaxcom.state import TILE_FULL_WALL, TILE_DOOR_CLOSED

    is_n_door = (ter == jnp.uint8(TILE_DOOR_CLOSED)) & (~is_w_door)
    sw = jnp.abs(ty_tile - oy_tile) > jnp.abs(tx_tile - ox_tile)
    cx0 = jnp.where(sw, oy_tile, ox_tile)
    cy0 = jnp.where(sw, ox_tile, oy_tile)
    cx1 = jnp.where(sw, ty_tile, tx_tile)
    cy1 = jnp.where(sw, tx_tile, ty_tile)
    dx = jnp.abs(cx1 - cx0)
    dy = jnp.abs(cy1 - cy0)
    sx = jnp.where(cx0 <= cx1, jnp.int32(1), jnp.int32(-1))
    sy = jnp.where(cy0 <= cy1, jnp.int32(1), jnp.int32(-1))
    dxy0 = dx // jnp.int32(2)
    active0 = active_init & (dx > jnp.int32(0))
    harm0 = jnp.zeros_like(active0)

    def _cond(st):
        _, _, _, _, active, _ = st
        return jnp.any(active)

    def _body(st):
        cx, cy, dxy, last_yx, active, harm = st
        last_y, last_x = last_yx
        dxy_n = dxy - dy
        steep = dxy_n < jnp.int32(0)
        cy_n = jnp.where(steep, cy + sy, cy)
        dxy_n = jnp.where(steep, dxy_n + dx, dxy_n)
        cx_n = cx + sx

        py = jnp.where(sw, cx_n, cy_n)
        px = jnp.where(sw, cy_n, cx_n)
        in_b = (py >= 0) & (py < h) & (px >= 0) & (px < w)
        py_c = jnp.clip(py, 0, h - 1)
        px_c = jnp.clip(px, 0, w - 1)

        hit_ally = jnp.any(
            a_alive_other[None, :] & (a_pos_all[None, :, 0] == py_c[:, None]) & (a_pos_all[None, :, 1] == px_c[:, None]),
            axis=1,
        )
        harm_n = harm | (active & in_b & hit_ally)

        w_cross = (
            ((px_c > last_x) & is_w_door[py_c, px_c])
            | ((px_c < last_x) & is_w_door[last_y, last_x])
        )
        n_cross = (
            ((py_c > last_y) & is_n_door[py_c, px_c])
            | ((py_c < last_y) & is_n_door[last_y, last_x])
        )
        u_hit = (ug[py_c, px_c] >= jnp.int8(0)) & (ug[py_c, px_c].astype(jnp.int32) != my_uid)
        blocked = (~in_b) | (ter[py_c, px_c] == jnp.uint8(TILE_FULL_WALL)) | w_cross | n_cross | u_hit
        active_n = active & (~blocked) & (~hit_ally) & (cx_n != cx1)
        return (
            jnp.where(active, cx_n, cx),
            jnp.where(active, cy_n, cy),
            jnp.where(active, dxy_n, dxy),
            (jnp.where(active, py_c, last_y), jnp.where(active, px_c, last_x)),
            active_n,
            harm_n,
        )

    _, _, _, _, _, harm = jax.lax.while_loop(
        _cond, _body, (cx0, cy0, dxy0, (oy_tile, ox_tile), active0, harm0),
    )
    return harm


def best_attack_pos_3d(
    pair_score,
    node_ord,
    s_kneel,
    e_pos,
    e_kneel,
    a_pos_all,
    a_alive_other,
    ter,
    ug,
    uh,
    my_uid,
    is_w_door,
    dir_fn,
    h,
    w,
    throw_elig_tn=None,
):
    """Exact lazy 3D-LOF `attackScore` max (`AIModule.cpp:3858-3886, 3969-3988`).

    Evaluates descending `(ub_tile, -node_ord)` batches of 8 tiles using `canTargetUnit || clearSight`
    (plus optional `validateArcingShot` grenade throw) and `~projectileMayHarmFriends`, stopping once
    no remaining tile can beat or tie-win `best_sc`.
    """
    import jax
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_best_attack_pos_3d_scores

    n_tiles, n_e = pair_score.shape
    if pallas_brutal_full_enabled():
        ty = jnp.repeat(jnp.arange(h, dtype=jnp.int32), w)
        tx = jnp.tile(jnp.arange(w, dtype=jnp.int32), h)
        dirs = dir_fn(
            e_pos[None, :, 0].astype(jnp.int32) - ty[:, None],
            e_pos[None, :, 1].astype(jnp.int32) - tx[:, None],
        ).astype(jnp.int32)
        sc_out = pallas_best_attack_pos_3d_scores(
            pair_score, dirs, s_kneel, e_pos, e_kneel, a_pos_all, a_alive_other,
            ter, ug, uh, my_uid, is_w_door, h, w, throw_elig_tn=throw_elig_tn,
        )
        has_any = jnp.any(sc_out > jnp.float32(0.0))
        best_f = jnp.where(has_any, ordered_argmax(sc_out, node_ord, mask=(sc_out > jnp.float32(0.0))), jnp.int32(0))
        best_sc = jnp.where(has_any, sc_out[best_f], jnp.float32(0.0))
        return best_f, best_sc, sc_out
    ub_tile = jnp.max(pair_score, axis=1)
    sorted_tiles = jnp.lexsort((node_ord, -ub_tile)).astype(jnp.int32)
    B = 8
    sorted_p = jnp.concatenate([sorted_tiles, jnp.zeros((B,), dtype=jnp.int32)])
    sc_out0 = ub_tile

    def _cond(st):
        s, _, best_sc, _ = st
        top_ub = ub_tile[sorted_p[s]]
        return (s < jnp.int32(n_tiles)) & (top_ub >= best_sc) & (top_ub > jnp.float32(0.0))

    def _body(st):
        s, best_f, best_sc, sc_out = st
        batch_t = jax.lax.dynamic_slice(sorted_p, (s,), (B,))
        valid_b = (s + jnp.arange(B, dtype=jnp.int32)) < jnp.int32(n_tiles)
        ps_b = pair_score[batch_t]  # (B, N)
        pair_cand = valid_b[:, None] & (ps_b > jnp.float32(0.0)) & (ps_b >= best_sc)

        by = batch_t // jnp.int32(w)
        bx = batch_t - by * jnp.int32(w)
        ox = jnp.broadcast_to(bx[:, None], (B, n_e)).reshape(-1)
        oy = jnp.broadcast_to(by[:, None], (B, n_e)).reshape(-1)
        tx = jnp.broadcast_to(e_pos[None, :, 1].astype(jnp.int32), (B, n_e)).reshape(-1)
        ty = jnp.broadcast_to(e_pos[None, :, 0].astype(jnp.int32), (B, n_e)).reshape(-1)
        ek = jnp.broadcast_to(e_kneel[None, :], (B, n_e)).reshape(-1)
        act_flat = pair_cand.reshape(-1)

        ctl = can_target_unit_ai_batch(
            ox, oy, s_kneel, tx, ty, ek, act_flat, ter, ug, uh, my_uid, dir_fn, h, w,
        )
        clr = _vox_clear_batch(
            ox, oy, tx, ty, act_flat & (~ctl), jnp.bool_(False), jnp.int32(-1), ter, ug, my_uid, is_w_door, h, w,
        )
        lof_pre = ctl | clr
        if throw_elig_tn is not None:
            from jaxcom.mechanics.explosives import clamp_throw_to_wall
            th_act = pair_cand & throw_elig_tn[batch_t] & (~lof_pre.reshape(B, n_e))
            def _check_arc(on, ay, ax, ey, ex):
                return jax.lax.cond(
                    on,
                    lambda _: jnp.all(clamp_throw_to_wall(ter, jnp.array([ay, ax], dtype=jnp.int32), jnp.array([ey, ex], dtype=jnp.int32)) == jnp.array([ey, ex], dtype=jnp.int32)),
                    lambda _: jnp.bool_(False),
                    operand=None,
                )
            th_ok = jax.vmap(_check_arc)(th_act.reshape(-1), oy, ox, ty, tx)
            lof_pre = lof_pre | th_ok

        harm = projectile_harm_friends_batch(
            ox, oy, tx, ty, a_pos_all, a_alive_other, act_flat & lof_pre, ter, ug, my_uid, is_w_door, h, w,
        )
        lof_ok = (lof_pre & (~harm)).reshape(B, n_e)
        sc_b = jnp.max(jnp.where(lof_ok, ps_b, jnp.float32(0.0)), axis=1)

        loc_i = ordered_argmax(sc_b, node_ord[batch_t], mask=valid_b)
        cand_t = batch_t[loc_i]
        cand_sc = sc_b[loc_i]
        take = valid_b[loc_i] & (cand_sc > jnp.float32(0.0)) & (
            (cand_sc > best_sc) | ((cand_sc == best_sc) & ((best_sc == jnp.float32(0.0)) | (node_ord[cand_t] < node_ord[best_f])))
        )
        best_f2 = jnp.where(take, cand_t, best_f)
        best_sc2 = jnp.where(take, cand_sc, best_sc)
        upd_sc = jnp.where(valid_b, sc_b, sc_out[batch_t])
        sc_out2 = sc_out.at[batch_t].set(upd_sc)
        return s + jnp.int32(B), best_f2, best_sc2, sc_out2

    _, best_f, best_sc, sc_out = jax.lax.while_loop(
        _cond, _body, (jnp.int32(0), jnp.int32(0), jnp.float32(0.0), sc_out0),
    )
    return best_f, best_sc, sc_out


from jaxcom.state import TILE_DOOR_CLOSED, TILE_FULL_WALL, TILE_HALF_COVER  # noqa: E402


# --- validateThrow / brutalGrenadeAction (1 floor, oracle_main.cpp initMap(W, H, 1): voxel z < 24) ---------------
def _valid_throw_max_d_f32(oz_v: int) -> float:
    """ProjectileFlyBState::validThrowRange (ProjectileFlyBState.cpp:901-966, strength 30, weight 3) in float32:
    max tile distance for origin z `oz_v` (standing 19, kneeling 11). Same loop the old per-call while_loop ran."""
    d_v = np.float32(0.0)
    cz_v = np.float32(float(oz_v - 2) + 0.5)
    dz_v = np.float32(1.0)
    for _ in range(500):
        if d_v >= np.float32(4000.0):
            break
        d_v = np.float32(d_v + np.float32(8.0))
        cz_v = np.float32(cz_v + (np.float32(-8.0) if dz_v < np.float32(-1.0) else np.float32(dz_v * np.float32(8.0))))
        if (cz_v < np.float32(0.0)) and (dz_v < np.float32(0.0)):
            dz_c = np.float32(max(float(dz_v), -1.0))
            if abs(float(dz_c)) > 1e-10:
                d_v = np.float32(d_v - np.float32(cz_v / dz_c))
            break
        dz_v = np.float32(dz_v - np.float32(0.05))
        if dz_v <= np.float32(-2.0):
            break
    return float(np.float32((d_v + np.float32(8.0)) / np.float32(16.0)))


THROW_MAX_D_STAND = _valid_throw_max_d_f32(19)
THROW_MAX_D_KNEEL = _valid_throw_max_d_f32(11)
_THROW_CURV_BASE = float(max(0.48, 1.73 / (10.0 ** 0.25)))  # TileEngine.cpp:6236 (strength 30 / weight 3)


def validate_throw_one(ter, ug, uh, is_w_door, my_uid, ay, ax, kneel, by, bx, nf, max_vz: int = 24, active=None):
    """C++ `TileEngine::validateThrow` (TileEngine.cpp:6230-6310) + `validThrowRange` for one target tile:
    origin == target, out of map, a full wall or a blocking object (half cover) on the target tile, or out of range
    -> False; otherwise the curvature search with the exact 3D parabola (incl. calculateLineHelper drift voxels)."""
    import jax
    from jaxcom.mechanics.core_he import _cpp_trace_parabola_3d

    h, w = ter.shape
    dir_x = jnp.asarray((8, 14, 15, 15, 8, 1, 1, 1), dtype=jnp.int32)
    dir_y = jnp.asarray((1, 1, 8, 15, 15, 15, 8, 1), dtype=jnp.int32)
    ox_v = ax * jnp.int32(16) + dir_x[nf]
    oy_v = ay * jnp.int32(16) + dir_y[nf]
    oz_v = jnp.where(kneel, jnp.int32(11), jnp.int32(19))
    tx_v = bx * jnp.int32(16) + jnp.int32(8)
    ty_v = by * jnp.int32(16) + jnp.int32(8)
    tz_v = jnp.int32(1)
    max_d = jnp.where(kneel, jnp.float32(THROW_MAX_D_KNEEL), jnp.float32(THROW_MAX_D_STAND))
    d2 = (bx - ax) ** 2 + (by - ay) ** 2
    in_b = (by >= 0) & (by < h) & (bx >= 0) & (bx < w)
    tv = ter[jnp.clip(by, 0, h - 1), jnp.clip(bx, 0, w - 1)]
    ter_ok = in_b & (tv != jnp.uint8(TILE_FULL_WALL)) & (tv != jnp.uint8(TILE_HALF_COVER))
    in_rng = ter_ok & (d2 >= jnp.int32(1)) & (d2 <= jnp.int32(400)) & (jnp.sqrt(d2.astype(jnp.float32)) <= max_d)
    if active is not None:
        in_rng = in_rng & jnp.asarray(active, dtype=jnp.bool_)
    curv0 = jnp.float32(_THROW_CURV_BASE) + jnp.where(kneel, jnp.float32(0.1), jnp.float32(0.0))

    def _cc(st):
        curv, found, k_it = st
        return in_rng & (~found) & (curv < jnp.float32(5.0)) & (k_it < jnp.int32(9))

    def _cb(st):
        curv, _, k_it = st
        hit, ly, lx, oob = _cpp_trace_parabola_3d(
            ox_v, oy_v, oz_v, tx_v, ty_v, tz_v, curv, jnp.int32(0), jnp.int32(0), jnp.int32(0),
            ter, ug, uh, is_w_door, my_uid, max_vz=max_vz,
        )
        ok = hit & (~oob) & (ly == by) & (lx == bx)
        return jnp.where(ok, curv, curv + jnp.float32(0.5)), ok, k_it + jnp.int32(1)

    _, found, _ = jax.lax.while_loop(_cc, _cb, (curv0, jnp.bool_(False), jnp.int32(0)))
    return found


def validate_throw_batch(ax, ay, bx, by, kneel, cand, ter, ug, uh, is_w_door, dir_fn, my_uid, h, w):
    """C++ `TileEngine::validateThrow` (`TileEngine.cpp:161-197, 4894-4934, 6230-6310`,
    `ProjectileFlyBState.cpp:901-966`) for Phase-1 `BA_THROW` legality over target slots.
    One while_loop over the `cand` entries only (no vmap over lax.cond, which XLA turns into select-all)."""
    import jax
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_validate_throw_batch
    from jaxcom.mechanics.batching import gcond as _vt_gcond

    in_b = (by >= 0) & (by < h) & (bx >= 0) & (bx < w)
    tv = ter[jnp.clip(by, 0, h - 1), jnp.clip(bx, 0, w - 1)]
    ter_ok = in_b & (tv != jnp.uint8(TILE_FULL_WALL)) & (tv != jnp.uint8(TILE_HALF_COVER))
    d2 = (bx - ax) ** 2 + (by - ay) ** 2
    cand_f = cand & ter_ok & (d2 >= jnp.int32(1)) & (d2 <= jnp.int32(400))

    if pallas_brutal_full_enabled():
        def _run_p(_):
            nf = dir_fn(by - ay, bx - ax).astype(jnp.int32)
            return pallas_validate_throw_batch(ax, ay, bx, by, nf, kneel, cand_f, ter, ug, uh, is_w_door, my_uid, h, w)

        return _vt_gcond(jnp.any(cand_f), _run_p, lambda _: jnp.zeros_like(cand), None)

    def _body(st):
        rem, out = st
        i = jnp.argmax(rem).astype(jnp.int32)
        nf_i = dir_fn(by[i] - ay, bx[i] - ax).astype(jnp.int32)
        ok = validate_throw_one(ter, ug, uh, is_w_door, my_uid, ay, ax, kneel, by[i], bx[i], nf_i)
        return rem.at[i].set(jnp.bool_(False)), out.at[i].set(ok)

    _, out = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (cand_f, jnp.zeros_like(cand)))
    return out


def _line_reaches_unit_z12(ty, tx, uy, ux, ter, is_w_door, h, w):
    """`calculateLineVoxel(target centre, unit centre, ..., excludeUnit=target, excludeAllBut=unit)` at z = 12
    (TileEngine::voxelTileCenter (8,8,12)) as used by brutalExplosiveEfficacy (AIModule.cpp:5472-5480): only the
    checked unit can be hit (TileEngine.cpp:5064), walls / closed doors block; incl. the y drift voxel (4861-4874).
    True iff the ray reaches the unit (V_UNIT on its tile)."""
    import jax

    x0_0, y0_0 = tx * jnp.int32(16) + jnp.int32(8), ty * jnp.int32(16) + jnp.int32(8)
    x1_0, y1_0 = ux * jnp.int32(16) + jnp.int32(8), uy * jnp.int32(16) + jnp.int32(8)
    sxy = jnp.abs(y1_0 - y0_0) > jnp.abs(x1_0 - x0_0)
    x0, y0 = jnp.where(sxy, y0_0, x0_0), jnp.where(sxy, x0_0, y0_0)
    x1, y1 = jnp.where(sxy, y1_0, x1_0), jnp.where(sxy, x1_0, y1_0)
    adx, ady = jnp.abs(x1 - x0), jnp.abs(y1 - y0)
    sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
    sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))

    def _chk(vx, vy):
        tx_ = jnp.clip(vx >> jnp.int32(4), 0, w - 1)
        ty_ = jnp.clip(vy >> jnp.int32(4), 0, h - 1)
        lx, ly = vx & jnp.int32(15), vy & jnp.int32(15)
        tv = ter[ty_, tx_]
        wall = (tv == jnp.uint8(TILE_FULL_WALL)) | (
            (tv == jnp.uint8(TILE_DOOR_CLOSED)) & jnp.where(is_w_door[ty_, tx_], (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
        )
        disc = ((jnp.int32(2) * lx - jnp.int32(15)) ** 2 + (jnp.int32(2) * ly - jnp.int32(15)) ** 2) <= jnp.int32(36)
        unit = (ty_ == uy) & (tx_ == ux) & disc
        return wall, unit

    def _body(st):
        x, y, dxy, _, _, _ = st
        w0, u0 = _chk(jnp.where(sxy, y, x), jnp.where(sxy, x, y))
        at_end = x == x1
        dxy1 = dxy - ady
        step_y = (~w0) & (~u0) & (~at_end) & (dxy1 < jnp.int32(0))
        ny = jnp.where(dxy1 < jnp.int32(0), y + sy, y)
        ndxy = jnp.where(dxy1 < jnp.int32(0), dxy1 + adx, dxy1)
        w1, u1 = _chk(jnp.where(sxy, ny, x), jnp.where(sxy, x, ny))
        wall = w0 | (step_y & w1)
        unit = (~w0) & (u0 | (step_y & u1))
        return x + sx, ny, ndxy, wall, ~(wall | unit | at_end), unit

    _, _, _, wall, _, unit = jax.lax.while_loop(
        lambda st: st[4], _body, (x0, y0, adx >> jnp.int32(1), jnp.bool_(False), jnp.bool_(True), jnp.bool_(False)),
    )
    return (~wall) & unit


def _grenade_disc_np(radius: int):
    """(dy, dx) of every tile with Position::distance2d <= radius, in C++ scan order `for x for y` (AIModule.cpp:5776-5782)."""
    import math
    return np.asarray(
        [(dy, dx) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)
         if math.ceil(math.sqrt(dx * dx + dy * dy)) <= radius],
        dtype=np.int32,
    )


def brutal_grenade_action(
    my_pos, my_kneel, my_tu, my_uid, tu_before, e_pos_raw, e_valid, a_pos, a_alive, a_alive_other,
    ter, ug, uh, is_w_door, dir_fn, radius: int, h: int, w: int,
    e_center_valid=None,
):
    """C++ `AIModule::brutalGrenadeAction` (AIModule.cpp:5747-5850; aiCheatMode 0, so no last-spotted fallback) with
    `brutalExplosiveEfficacy(pos, unit, radius, true, validOnly=true)` (5419-5495).

    Scans enemies in slot order, then x, then y over the distance2d <= radius disc around each valid enemy; a tile
    wins only with a strictly larger efficacy (first one kept on ties). Branch and bound: validateArcingShot only
    runs for tiles whose efficacy beats the current best. Returns (found, enemy slot e, tile y, tile x)."""
    import jax
    from jaxcom.mechanics.batching import gcond as _bga_gcond

    n = e_pos_raw.shape[0]
    disc = jnp.asarray(_grenade_disc_np(int(radius)), dtype=jnp.int32)
    nd = disc.shape[0]
    m = n * nd
    ay, ax = my_pos[0].astype(jnp.int32), my_pos[1].astype(jnp.int32)
    e_ctr = e_valid if e_center_valid is None else e_center_valid
    # Exact range pre-gate: any tile in e's radius-r disc with d2(my, tile) <= 400 requires d2(my, e) <= (20+r)^2
    max_e_d2 = jnp.int32((20 + int(radius)) ** 2)
    e_d2 = (e_pos_raw[:, 0].astype(jnp.int32) - ay) ** 2 + (e_pos_raw[:, 1].astype(jnp.int32) - ax) ** 2
    e_ctr = e_ctr & (e_d2 <= max_e_d2)

    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_brutal_grenade_fused
    if pallas_brutal_full_enabled():
        return pallas_brutal_grenade_fused(
            ay, ax, my_kneel, my_tu, my_uid.astype(jnp.int32), tu_before,
            e_pos_raw, e_valid, e_ctr, a_pos, a_alive, a_alive_other,
            ter, ug, uh, is_w_door, disc, int(radius), h, w,
        )

    ty_g = (e_pos_raw[:, None, 0].astype(jnp.int32) + disc[None, :, 0]).reshape(-1)
    tx_g = (e_pos_raw[:, None, 1].astype(jnp.int32) + disc[None, :, 1]).reshape(-1)
    e_g = jnp.repeat(jnp.arange(n, dtype=jnp.int32), nd)
    in_b = (ty_g >= 0) & (ty_g < h) & (tx_g >= 0) & (tx_g < w)
    cy, cx = jnp.clip(ty_g, 0, h - 1), jnp.clip(tx_g, 0, w - 1)
    nf_g = dir_fn(ty_g - ay, tx_g - ax).astype(jnp.int32)
    # getTurnCostTowards (AIModule.cpp:5568-5575) reads _faceDirection, which is -1 outside strafing (BattleUnit.cpp:91, 1266)
    ts = jnp.abs(jnp.int32(-1) - nf_g)
    ts = jnp.where(ts > jnp.int32(4), jnp.int32(8) - ts, ts)
    # Exact throw range + target terrain legality (THROW_MAX_D_KNEEL=21.59375 > 20.0, so d2<=400 is exact!)
    d2_g = (cx - ax) ** 2 + (cy - ay) ** 2
    tv_g = ter[cy, cx]
    ter_ok = in_b & (tv_g != jnp.uint8(TILE_FULL_WALL)) & (tv_g != jnp.uint8(TILE_HALF_COVER))
    pre = e_ctr[e_g] & ter_ok & (d2_g >= jnp.int32(1)) & (d2_g <= jnp.int32(400)) & (my_tu >= tu_before + ts)

    # Exact scan-order deduplication without a (H*W,) scatter: tile (cy, cx) from enemy e already had pre==True
    # for an earlier enemy e' < e iff e_ctr[e'] and (cy - ey[e'])^2 + (cx - ex[e'])^2 <= r^2 (ceil(sqrt(d2)) <= r).
    r2_i = jnp.int32(int(radius) * int(radius))
    e_iota = jnp.arange(n, dtype=jnp.int32)
    ed2_all = (e_pos_raw[None, :, 0].astype(jnp.int32) - cy[:, None]) ** 2 + (e_pos_raw[None, :, 1].astype(jnp.int32) - cx[:, None]) ** 2
    seen_earlier = jnp.any(e_ctr[None, :] & (e_iota[None, :] < e_g[:, None]) & (ed2_all <= r2_i), axis=1)
    pre = pre & (~seen_earlier)

    r = jnp.float32(radius)

    def _d2d(py, px, qy, qx):
        return jnp.ceil(jnp.sqrt(((py - qy) ** 2 + (px - qx) ** 2).astype(jnp.float32)))

    def _eff(ty, tx):
        sd = _d2d(ay, ax, ty, tx)
        eff = jnp.where(sd <= r, -(r - sd * jnp.float32(0.5)) / r, jnp.float32(0.0))
        e_on = (e_pos_raw[:, 0] == ty) & (e_pos_raw[:, 1] == tx)
        a_on = a_alive & (a_pos[:, 0] == ty) & (a_pos[:, 1] == tx)
        eff = eff + jnp.where(jnp.any(e_on & e_valid), jnp.float32(1.0), jnp.where(jnp.any(a_on), jnp.float32(-1.0), jnp.float32(0.0)))
        ed = _d2d(e_pos_raw[:, 0], e_pos_raw[:, 1], ty, tx)
        e_c = e_valid & (~e_on) & (ed <= r)
        ad = _d2d(a_pos[:, 0], a_pos[:, 1], ty, tx)
        a_c = a_alive_other & (~a_on) & (ad <= r)

        def _acc_e_b(st):
            rm_e, s_ = st
            j = jnp.argmax(rm_e).astype(jnp.int32)
            ok_j = rm_e[j] & _line_reaches_unit_z12(ty, tx, e_pos_raw[j, 0], e_pos_raw[j, 1], ter, is_w_door, h, w)
            return rm_e.at[j].set(False), s_ + jnp.where(ok_j, (r - ed[j] * jnp.float32(0.5)) / r, jnp.float32(0.0))

        def _acc_a_b(st):
            rm_a, s_ = st
            j = jnp.argmax(rm_a).astype(jnp.int32)
            ok_j = rm_a[j] & _line_reaches_unit_z12(ty, tx, a_pos[j, 0], a_pos[j, 1], ter, is_w_door, h, w)
            return rm_a.at[j].set(False), s_ - ok_j.astype(jnp.float32)

        _, eff = jax.lax.while_loop(lambda st: jnp.any(st[0]), _acc_e_b, (e_c, eff))
        _, eff = jax.lax.while_loop(lambda st: (st[1] > jnp.float32(0.0)) & jnp.any(st[0]), _acc_a_b, (a_c, eff))
        return eff

    def _body(st):
        rem, best, bi = st
        i = jnp.argmax(rem).astype(jnp.int32)
        e_i = _eff(cy[i], cx[i])
        beat = e_i > best
        ok = _bga_gcond(
            beat,
            lambda _: validate_throw_one(ter, ug, uh, is_w_door, my_uid.astype(jnp.int32), ay, ax, my_kneel, cy[i], cx[i], nf_g[i], active=beat),
            lambda _: jnp.bool_(False),
            None,
        )
        upd = beat & ok
        return rem.at[i].set(jnp.bool_(False)), jnp.where(upd, e_i, best), jnp.where(upd, i, bi)

    def _run_cpu(_):
        _, best, bi = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (pre, jnp.float32(0.0), jnp.int32(0)))
        return best > jnp.float32(0.0), e_g[bi], cy[bi], cx[bi]

    return _bga_gcond(
        jnp.any(pre),
        _run_cpu,
        lambda _: (jnp.bool_(False), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
        None,
    )
