"""JaxCom-Core v4 new-sighting rule for reaction fire (flag `EnvParams.core_exact_sight`, default False).

C++ = SupSuper_OpenXcom/src. A walk step that shows the WALKING UNIT an enemy it has not yet seen this turn ends
the walk before checkReactionFire (Battlescape/UnitWalkBState.cpp:64,201-228; Battlescape/TileEngine.cpp:228-230,288-305,348-351).
"Not yet seen this turn" is the per-unit list _unitsSpottedThisTurn:
  - cleared for a side's units when its turn starts (BattleUnit::prepareNewTurn, Savegame/BattleUnit.cpp:1652), then filled
    by recalculateFOV (Savegame/SavedBattleGame.cpp:904-917; TileEngine.cpp:288-305), so enemies in view at the start of the turn are not new;
  - extended whenever the unit sees an enemy, in either side's turn (BattleUnit::addToVisibleUnits, Savegame/BattleUnit.cpp:1423-1444).
Core's old test was "first time ANY unit of the team ever saw this enemy".

`core_spotted_turn[u]` is that list as a bit mask over unit slots.

Not covered: in C++ the turn before a step can already show the enemy, and then the step is not taken at all
(UnitWalkBState.cpp:449-468). Core always completes the step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def seen_mask(state, unit_vis_bits):
    """uint32 (2N,): bit e set when unit u currently sees the living enemy e."""
    w = state.terrain.shape[1]
    n_u = state.unit_team.shape[0]
    flat = state.unit_pos[:, 0] * jnp.int32(w) + state.unit_pos[:, 1]
    see = ((unit_vis_bits[:, flat >> 5] >> (flat & 31).astype(jnp.uint32)[None, :]) & jnp.uint32(1)) != 0
    see = see & state.unit_alive[:, None] & state.unit_alive[None, :] & (state.unit_team[:, None] != state.unit_team[None, :])
    bit = jnp.uint32(1) << jnp.arange(n_u, dtype=jnp.uint32)
    return jnp.sum(jnp.where(see, bit[None, :], jnp.uint32(0)), axis=1, dtype=jnp.uint32)


def init_fields(state):
    return state.replace(core_spotted_turn=seen_mask(state, state.core_unit_vis_bits))


def new_sighting(state, s_mid, uid, walked):
    """The walker sees an enemy that is not on its list."""
    now = seen_mask(s_mid, s_mid.core_unit_vis_bits)[uid]
    return walked & s_mid.unit_alive[uid] & ((now & ~state.core_spotted_turn[uid]) != 0)


def new_sighting_cpp(state, s_mid, uid, walked):
    """Exact C++ 3D UnitWalkBState::think() new-enemy sighting check before checkReactionFire
    (UnitWalkBState.cpp:246-258, TileEngine.cpp:1868-1945).
    """
    from jaxcom.mechanics.batching import compact_gwhen
    from jaxcom.mechanics.core_rf import _cpp_prep_voxel_geom, _cpp_visible_3d
    from jaxcom.mechanics.los import in_view_sector

    n_u = s_mid.unit_team.shape[0]
    u_pos = s_mid.unit_pos[uid]
    u_fac = s_mid.unit_facing[uid]
    u_team = s_mid.unit_team[uid]
    e_alive = s_mid.unit_alive
    if s_mid.unit_unconscious is not None:
        e_alive = e_alive & (~s_mid.unit_unconscious)
    e_hostile = e_alive & (s_mid.unit_team != u_team)
    unseen = (state.core_spotted_turn[uid] & (jnp.uint32(1) << jnp.arange(n_u, dtype=jnp.uint32))) == jnp.uint32(0)
    d2 = jnp.sum((s_mid.unit_pos - u_pos[None, :]) ** 2, axis=-1)
    in_cone = jax.vmap(lambda ep: in_view_sector(u_pos, u_fac, ep))(s_mid.unit_pos)
    cand = walked & s_mid.unit_alive[uid] & e_hostile & unseen & (d2 <= jnp.int32(400)) & in_cone

    from jaxcom.mechanics.pallas_voxel_3d import pallas_rf_cpp_check, pallas_voxel_enabled

    if pallas_voxel_enabled():
        return jnp.any(cand & pallas_rf_cpp_check(s_mid, uid, cand, check_lof=False))

    def _check_3d(_unused):
        is_w_door, uh, u_r, u_r2, u_alive = _cpp_prep_voxel_geom(s_mid)

        def _c(st):
            rem, found = st
            return (~found) & jnp.any(rem)

        def _b(st):
            rem, _ = st
            ei = jnp.argmax(rem)
            ok = _cpp_visible_3d(s_mid, uid, ei, uh, u_r, u_r2, u_alive, is_w_door)
            return rem.at[ei].set(False), ok

        _, found = jax.lax.while_loop(_c, _b, (cand, jnp.bool_(False)))
        return found

    return compact_gwhen(jnp.any(cand), _check_3d, jnp.bool_(False)) & jnp.any(cand)


def remember(prev, s_mid, st):
    """After a step: add what every unit saw before and after reaction fire."""
    return st.replace(core_spotted_turn=prev.core_spotted_turn | seen_mask(s_mid, s_mid.core_unit_vis_bits)
                      | seen_mask(st, st.core_unit_vis_bits))


def begin_turn(st, next_team):
    now = seen_mask(st, st.core_unit_vis_bits)
    return st.replace(core_spotted_turn=jnp.where(st.unit_team == next_team, now, st.core_spotted_turn | now))


_HFC_13 = (0, -2, 2, -4, 4, -6, 6, -8, 8, -10, 10, -12, 12)


def _voxel_check_sight_cpp(state, shooter_idx, py, px, pz):
    """Exact TileEngine::voxelCheck (TileEngine.cpp:5002-5101) for synthetic LOFTEMPS (Mod_headless.cpp:5554-5564).

    Includes O_FLOOR (pz < 2, grules_oracle.cpp:340), TILE_FULL_WALL, TILE_DOOR_CLOSED,
    TILE_HALF_COVER (pz < 12), and living unit cylinders (radius 2 for SECTOID_ARMOR0 else 3).
    """
    from jaxcom.state import TILE_DOOR_CLOSED, TILE_FULL_WALL, TILE_HALF_COVER

    h, w = state.terrain.shape
    tx = px >> jnp.int32(4)
    ty = py >> jnp.int32(4)
    tz = pz // jnp.int32(24)
    oob = (px < 0) | (py < 0) | (pz < 0) | (tx >= w) | (ty >= h) | (tz >= 4)
    cy = jnp.clip(ty, 0, h - 1)
    cx = jnp.clip(tx, 0, w - 1)
    tv = state.terrain[cy, cx]
    in_z0 = (~oob) & (tz == 0)
    lx = px & jnp.int32(15)
    ly = py & jnp.int32(15)
    if getattr(state, "core_door_west", None) is not None and getattr(state, "core_door_north", None) is not None:
        # ng_doors per-edge doors: thin O_WESTWALL (loft 11, (15 - lx) < 2) / O_NORTHWALL (loft 7, ly < 2) voxels
        # (TileEngine.cpp:5050-5053, Mod_headless.cpp:5560), same as core_fire_v4._voxel_check_cpp.
        door_blk = (state.core_door_west[cy, cx] & ((jnp.int32(15) - lx) < jnp.int32(2))) | (
            state.core_door_north[cy, cx] & (ly < jnp.int32(2))
        )
    else:
        # Legacy states without edge-door fields: whole-tile closed door block.
        door_blk = tv == TILE_DOOR_CLOSED
    blk = in_z0 & (
        (pz < jnp.int32(2))
        | (tv == TILE_FULL_WALL)
        | door_blk
        | ((tv == TILE_HALF_COVER) & (pz < jnp.int32(12)))
    )
    uid = state.unit_grid[cy, cx].astype(jnp.int32)
    uid_c = jnp.clip(uid, 0, state.unit_alive.shape[0] - 1)
    u_valid = in_z0 & (uid >= 0) & (uid != shooter_idx) & state.unit_alive[uid_c]
    uh = jnp.where(state.unit_kneeling[uid_c], jnp.int32(14), jnp.int32(22))
    has_aid = getattr(state, "unit_armor_id", None) is not None
    r2_4 = jnp.where(state.unit_armor_id[uid_c] == jnp.int32(3), jnp.int32(16), jnp.int32(36)) if has_aid else jnp.int32(36)
    in_cyl = ((2 * lx - 15) ** 2 + (2 * ly - 15) ** 2) <= r2_4
    hit_u = u_valid & (~blk) & (pz > 0) & (pz <= uh) & in_cyl
    non_empty = oob | blk | hit_u
    return non_empty, hit_u, jnp.where(hit_u, uid, jnp.int32(-1))


def _calc_line_voxel_sight_cpp(state, shooter_idx, oy, ox, oz, ty, tx, tz):
    """Exact TileEngine::calculateLineHelper + voxelCheck (TileEngine.cpp:59-159, 4833-4881)."""
    shooter_idx = jnp.asarray(shooter_idx, dtype=jnp.int32)
    x0, x1 = jnp.asarray(ox, dtype=jnp.int32), jnp.asarray(tx, dtype=jnp.int32)
    y0, y1 = jnp.asarray(oy, dtype=jnp.int32), jnp.asarray(ty, dtype=jnp.int32)
    z0, z1 = jnp.asarray(oz, dtype=jnp.int32), jnp.asarray(tz, dtype=jnp.int32)
    swap_xy = jnp.abs(y1 - y0) > jnp.abs(x1 - x0)
    x0, y0 = jnp.where(swap_xy, y0, x0), jnp.where(swap_xy, x0, y0)
    x1, y1 = jnp.where(swap_xy, y1, x1), jnp.where(swap_xy, x1, y1)
    swap_xz = jnp.abs(z1 - z0) > jnp.abs(x1 - x0)
    x0, z0 = jnp.where(swap_xz, z0, x0), jnp.where(swap_xz, x0, z0)
    x1, z1 = jnp.where(swap_xz, z1, x1), jnp.where(swap_xz, x1, z1)
    dx, dy, dz = jnp.abs(x1 - x0), jnp.abs(y1 - y0), jnp.abs(z1 - z0)
    sx = jnp.where(x0 > x1, jnp.int32(-1), jnp.int32(1))
    sy = jnp.where(y0 > y1, jnp.int32(-1), jnp.int32(1))
    sz = jnp.where(z0 > z1, jnp.int32(-1), jnp.int32(1))

    def _unswap(ux, uy, uz):
        cx, cy, cz = ux, uy, uz
        cx, cz = jnp.where(swap_xz, cz, cx), jnp.where(swap_xz, cx, cz)
        cx, cy = jnp.where(swap_xy, cy, cx), jnp.where(swap_xy, cx, cy)
        return cy, cx, cz

    def _body(carry):
        x, y, z, dxy, dxz, _, _, _ = carry
        py0, px0, pz0 = _unswap(x, y, z)
        ne0, hu0, u0 = _voxel_check_sight_cpp(state, shooter_idx, py0, px0, pz0)
        end0 = ne0 | (x == x1)

        dxy1 = dxy - dy
        dxz1 = dxz - dz
        do_y = (~end0) & (dxy1 < 0)
        y1n = jnp.where(do_y, y + sy, y)
        dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
        py1, px1, pz1 = _unswap(x, y1n, z)
        ne1, hu1, u1 = _voxel_check_sight_cpp(state, shooter_idx, py1, px1, pz1)
        ne1 = do_y & ne1

        do_z = (~end0) & (~ne1) & (dxz1 < 0)
        z1n = jnp.where(do_z, z + sz, z)
        dxz2 = jnp.where(do_z, dxz1 + dx, dxz1)
        py2, px2, pz2 = _unswap(x, y1n, z1n)
        ne2, hu2, u2 = _voxel_check_sight_cpp(state, shooter_idx, py2, px2, pz2)
        ne2 = do_z & ne2

        done = end0 | ne1 | ne2
        hit = jnp.where(ne0, hu0, jnp.where(x == x1, jnp.bool_(False), jnp.where(ne1, hu1, jnp.where(ne2, hu2, jnp.bool_(False)))))
        uid = jnp.where(ne0, u0, jnp.where(x == x1, jnp.int32(-1), jnp.where(ne1, u1, jnp.where(ne2, u2, jnp.int32(-1)))))
        return (x + sx, y1n, z1n, dxy2, dxz2, done, hit, uid)

    init = (x0, y0, z0, dx // jnp.int32(2), dx // jnp.int32(2), jnp.bool_(False), jnp.bool_(False), jnp.int32(-1))
    _, _, _, _, _, _, hit, uid = jax.lax.while_loop(lambda c: ~c[5], _body, init)
    return hit, uid


def can_see_unit_3d_cpp(
    state,
    uid,
    eid,
    standing_eye: jnp.ndarray | None = None,
    max_vox_dist: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Exact C++ TileEngine::visible / getSightOriginVoxel / canTargetUnit
    (TileEngine.cpp:1659-1683, 1741-1945, 2354-2588).

    Unified single while_loop (zero vmap(lax.cond) branch duplication) with
    compacted valid rays and early exit on the first clear voxel (typically ray #0).
    """
    from jaxcom.mechanics.batching import fast_nonzero_1d

    uid = jnp.asarray(uid, dtype=jnp.int32)
    eid = jnp.asarray(eid, dtype=jnp.int32)
    s_pos = state.unit_pos[uid]
    t_pos = state.unit_pos[eid]
    oy = s_pos[0].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8)
    ox = s_pos[1].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8)
    s_stand = (~state.unit_kneeling[uid]) if standing_eye is None else jnp.asarray(standing_eye, dtype=jnp.bool_)
    oz = jnp.where(s_stand, jnp.int32(21), jnp.int32(13))

    ty0 = t_pos[0].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8)
    tx0 = t_pos[1].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8)
    hr = jnp.where(state.unit_kneeling[eid], jnp.int32(14), jnp.int32(22))
    has_aid = getattr(state, "unit_armor_id", None) is not None
    rad = jnp.where(state.unit_armor_id[eid] == jnp.int32(3), jnp.int32(2), jnp.int32(3)) if has_aid else jnp.int32(3)
    rx = (tx0 - ox).astype(jnp.float32)
    ry = (ty0 - oy).astype(jnp.float32)
    nrm = jnp.maximum(jnp.sqrt(rx * rx + ry * ry), jnp.float32(1.0))

    # Build player (up to 91 compacted valid rays) and AI (16 rays, padded to 91) tables
    aim_above = oz > hr
    rel_x2 = jnp.floor(ry * jnp.maximum(jnp.int32(1), rad - 1).astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
    rel_y2 = jnp.floor(-rx * jnp.maximum(jnp.int32(1), rad - 1).astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
    rel_x3 = jnp.floor(ry * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
    rel_y3 = jnp.floor(-rx * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)

    vs_x_p = jnp.stack([jnp.int32(0), rel_x2, -rel_x2, rel_x3, -rel_x3, rel_y3, -rel_y3])
    vs_y_p = jnp.stack([jnp.int32(0), rel_y2, -rel_y2, rel_y3, -rel_y3, -rel_x3, rel_x3])
    tch = hr // jnp.int32(2)
    tch = tch + ((hr - tch) % jnp.int32(2))
    hcnt = hr // jnp.int32(2)
    hcnt = jnp.minimum(jnp.int32(12), hcnt + (hcnt % jnp.int32(2)))
    hfc = jnp.asarray(_HFC_13, dtype=jnp.int32)
    hzs = tch + hfc
    h_idx = jnp.arange(13, dtype=jnp.int32)
    h_valid = (h_idx <= hcnt) & (hzs >= jnp.int32(1)) & (hzs <= hr)

    hi_g = jnp.repeat(jnp.arange(13, dtype=jnp.int32), 7)
    vi_g = jnp.tile(jnp.arange(7, dtype=jnp.int32), 13)
    sz_g = hzs[hi_g]
    v_ok = (vi_g < jnp.int32(5)) | (aim_above & ((sz_g <= jnp.int32(2)) | (sz_g == hr)))
    valid_g = h_valid[hi_g] & v_ok
    p_idx, p_cnt = fast_nonzero_1d(valid_g, 91)
    p_ay = (ty0 + vs_y_p[vi_g])[p_idx]
    p_ax = (tx0 + vs_x_p[vi_g])[p_idx]
    p_az = sz_g[p_idx]

    vs_x_a = jnp.stack([jnp.int32(0), rel_x3, -rel_x3, rel_y3, -rel_y3])
    vs_y_a = jnp.stack([jnp.int32(0), rel_y3, -rel_y3, -rel_x3, rel_x3])
    hs_a = jnp.stack([
        (hr * jnp.int32(3)) // jnp.int32(4),
        jnp.int32(1) + jnp.ceil(hr.astype(jnp.float32) * jnp.float32(0.25)).astype(jnp.int32),
        hr,
        jnp.int32(1),
    ])
    hi_a = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=jnp.int32)
    vi_a = jnp.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=jnp.int32)
    a_ay = jnp.pad(ty0 + vs_y_a[vi_a], (0, 91 - 16), constant_values=ty0)
    a_ax = jnp.pad(tx0 + vs_x_a[vi_a], (0, 91 - 16), constant_values=tx0)
    a_az = jnp.pad(hs_a[hi_a], (0, 91 - 16), constant_values=hs_a[0])

    is_player = state.unit_team[uid] == jnp.int32(0)
    aims_y = jnp.where(is_player, p_ay, a_ay)
    aims_x = jnp.where(is_player, p_ax, a_ax)
    aims_z = jnp.where(is_player, p_az, a_az)
    n_rays = jnp.where(is_player, p_cnt, jnp.int32(16))
    init_sz = jnp.where(is_player, tch, hs_a[0])

    def _cond(c):
        i, found, _, _, _ = c
        return (~found) & (i < n_rays)

    def _body(c):
        i, _, fy, fx, fz = c
        ay, ax, az = aims_y[i], aims_x[i], aims_z[i]
        hit, hu = _calc_line_voxel_sight_cpp(state, uid, oy, ox, oz, ay, ax, az)
        ok = hit & (hu == eid)
        return (i + jnp.int32(1), ok, jnp.where(ok, ay, fy), jnp.where(ok, ax, fx), jnp.where(ok, az, fz))

    _, found, sy, sx, sz = jax.lax.while_loop(
        _cond, _body, (jnp.int32(0), jnp.bool_(False), ty0, tx0, init_sz)
    )
    if max_vox_dist is not None:
        dv = jnp.sqrt(
            (sy - oy).astype(jnp.float32) ** 2
            + (sx - ox).astype(jnp.float32) ** 2
            + (sz - oz).astype(jnp.float32) ** 2
        )
        found = found & (dv < max_vox_dist.astype(jnp.float32))
    return found


def _in_view_sector_pair(dy: jnp.ndarray, dx: jnp.ndarray, facing: jnp.ndarray) -> jnp.ndarray:
    """Exact BattleUnit::checkViewSector (BattleUnit.cpp:5630-5675) for dy=ty-sy, dx=tx-sx."""
    adx = jnp.abs(dx)
    ady = jnp.abs(dy)
    same = (dy == jnp.int32(0)) & (dx == jnp.int32(0))
    return (
        ((facing == 0) & (dy <= 0) & (adx <= -dy))
        | ((facing == 1) & (dy <= 0) & (dx >= 0))
        | ((facing == 2) & (dx >= 0) & (ady <= dx))
        | ((facing == 3) & (dy >= 0) & (dx >= 0))
        | ((facing == 4) & (dy >= 0) & (adx <= dy))
        | ((facing == 5) & (dy >= 0) & (dx <= 0))
        | ((facing == 6) & (dx <= 0) & (ady <= -dx))
        | ((facing == 7) & (dy <= 0) & (dx <= 0))
        | same
    )


def refine_unit_vis_bits_3d(state, params, uvis_bits: jnp.ndarray, active: jnp.ndarray | None = None) -> jnp.ndarray:
    """Refine enemy-unit tile bits in `core_unit_vis_bits` using exact C++ 3D sight
    (TileEngine::calculateUnitsInFOV / visible / canTargetUnit, TileEngine.cpp:1393-1945,2354-2588).

    Empty tiles keep their fast 2D tile-FOV bits; living enemy tiles are set/cleared
    to match exact 3D voxel visibility.
    Uses batch-level `compact_gwhen` + active-only `while_loop` (zero vmap(lax.cond) blowup).
    """
    from jaxcom.mechanics.batching import compact_gwhen

    h, w = state.terrain.shape
    n_u = state.unit_alive.shape[0]
    n_words = uvis_bits.shape[1]

    pos = state.unit_pos
    alive = state.unit_alive
    team = state.unit_team
    facing = state.unit_facing
    flats = pos[:, 0].astype(jnp.int32) * jnp.int32(w) + pos[:, 1].astype(jnp.int32)

    dy = pos[None, :, 0] - pos[:, None, 0]
    dx = pos[None, :, 1] - pos[:, None, 1]
    d2 = dy * dy + dx * dx
    in_cone = _in_view_sector_pair(dy, dx, facing[:, None])
    is_enemy = alive[:, None] & alive[None, :] & (team[:, None] != team[None, :])

    if params.core_lighting_v4 and state.core_lit_bits is not None and state.core_dusk_bits is not None:
        ew = flats >> jnp.int32(5)
        eb = (flats & jnp.int32(31)).astype(jnp.uint32)
        br = ((state.core_lit_bits[ew] >> eb) & jnp.uint32(1)) != jnp.uint32(0)
        dk = ((state.core_dusk_bits[ew] >> eb) & jnp.uint32(1)) != jnp.uint32(0)
        light_ok = br[None, :] | (dk[None, :] & (d2 <= jnp.int32(196))) | (d2 <= jnp.int32(81))
        if params.asymmetric_mode:
            light_ok = jnp.where((team == jnp.int32(1))[:, None], jnp.bool_(True), light_ok)
    elif params.core_night and state.core_lit_bits is not None:
        ew = flats >> jnp.int32(5)
        eb = (flats & jnp.int32(31)).astype(jnp.uint32)
        br = ((state.core_lit_bits[ew] >> eb) & jnp.uint32(1)) != jnp.uint32(0)
        light_ok = br[None, :] | (d2 <= jnp.int32(81))
    else:
        light_ok = jnp.ones((n_u, n_u), dtype=jnp.bool_)

    cand = is_enemy & in_cone & (d2 <= jnp.int32(400)) & light_ok
    if active is not None:
        cand = cand & jnp.asarray(active, dtype=jnp.bool_)

    from jaxcom.mechanics.pallas_voxel_3d import pallas_voxel_enabled, pallas_see_3d_matrix

    if pallas_voxel_enabled():
        see_3d = pallas_see_3d_matrix(state, cand)
    else:
        def _eval_cand(z_mat):
            rem0 = cand.reshape(-1)
            see0 = z_mat.reshape(-1)

            def _body(st):
                rem, see_f = st
                idx = jnp.argmax(rem).astype(jnp.int32)
                u = idx // jnp.int32(n_u)
                e = idx - u * jnp.int32(n_u)
                ok = can_see_unit_3d_cpp(state, u, e, max_vox_dist=jnp.int32(324))
                return rem.at[idx].set(False), see_f.at[idx].set(ok)

            _, see_out = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (rem0, see0))
            return see_out.reshape(n_u, n_u)

        see_3d = compact_gwhen(jnp.any(cand), _eval_cand, jnp.zeros((n_u, n_u), dtype=jnp.bool_), min_k=1, frac=16)

    e_word = flats >> jnp.int32(5)
    e_bit = jnp.uint32(1) << (flats & jnp.int32(31)).astype(jnp.uint32)
    w_idx = jnp.arange(n_words, dtype=jnp.int32)
    # word_match: (n_u, n_words) bool — True where enemy e lives in word w
    word_match = e_word[:, None] == w_idx[None, :]
    e_bit_w = jnp.where(word_match, e_bit[:, None], jnp.uint32(0))  # (n_u, n_words)

    def _update_row(row, is_e_row, see_row):
        clr = jnp.bitwise_or.reduce(jnp.where((is_e_row & (~see_row))[:, None], e_bit_w, jnp.uint32(0)), axis=0)
        st_b = jnp.bitwise_or.reduce(jnp.where((is_e_row & see_row)[:, None], e_bit_w, jnp.uint32(0)), axis=0)
        return (row & (~clr)) | st_b

    refined = jax.vmap(_update_row)(uvis_bits, is_enemy, see_3d)
    return jnp.where(alive[:, None], refined, jnp.uint32(0))


def apply_rf_hit_reveal_3d(state, params, uvis_bits: jnp.ndarray, actor_idx: jnp.ndarray, rf_act: jnp.ndarray) -> jnp.ndarray:
    """TileEngine::checkReactionFire (TileEngine.cpp:2921-2975):
    When RF check runs, a surviving enemy `bu` with `gotHit` that passes reaction-score
    threshold, 20-tile range, `canTargetUnit(getOriginVoxel)`, and `visible(bu, actor)`
    calls `bu->addToVisibleUnits(actor)` even if `bu` lacks TU/ammo to fire back.
    """
    from jaxcom.mechanics.core_fire_v4 import find_aim_cpp
    from jaxcom.mechanics.core_rf import core_reaction_score

    h, w = state.terrain.shape
    n_u = state.unit_alive.shape[0]
    actor_alive = state.unit_alive[actor_idx]
    if state.unit_unconscious is not None:
        actor_alive = actor_alive & (~state.unit_unconscious[actor_idx])
    actor_pos = state.unit_pos[actor_idx]
    a_flat = actor_pos[0].astype(jnp.int32) * jnp.int32(w) + actor_pos[1].astype(jnp.int32)
    a_word = a_flat >> jnp.int32(5)
    a_bit = jnp.uint32(1) << (a_flat & jnp.int32(31)).astype(jnp.uint32)

    actor_score = core_reaction_score(
        state.unit_reactions[actor_idx], state.unit_tu[actor_idx], state.unit_max_tu[actor_idx]
    )
    sc_all = jax.vmap(core_reaction_score)(state.unit_reactions, state.unit_tu, state.unit_max_tu)
    d2 = jnp.sum((state.unit_pos - actor_pos[None, :]) ** 2, axis=-1)
    not_out_thresh = (
        (state.unit_stun < state.unit_hp)
        if getattr(state, "unit_stun", None) is not None
        else jnp.ones((n_u,), dtype=jnp.bool_)
    )
    cand = (
        rf_act
        & actor_alive
        & state.unit_alive
        & not_out_thresh
        & (state.unit_team != state.unit_team[actor_idx])
        & state.unit_got_hit
        & (d2 <= jnp.int32(400))
        & (sc_all > jnp.float32(0.001))
        & (sc_all >= actor_score)
    )
    if params.core_lighting_v4:
        from jaxcom.mechanics.core_lighting import core_retal_light_ok
        cand = cand & core_retal_light_ok(state, params, actor_pos, d2)

    from jaxcom.mechanics.batching import compact_gwhen
    from jaxcom.mechanics.core_fire_v4 import find_aim_cpp_dyn
    from jaxcom.mechanics.pallas_voxel_3d import pallas_voxel_enabled, pallas_lof_matrix_cpp, pallas_see_3d_pairs

    if pallas_voxel_enabled():
        from jaxcom.mechanics.batching import gcond as _cs_gcond_rf

        def _do_pallas_rf(_):
            all_u = jnp.arange(n_u, dtype=jnp.int32)
            act_arr = jnp.asarray(actor_idx, dtype=jnp.int32)[None]
            c_col = cand[:, None]
            lof_ok = pallas_lof_matrix_cpp(state, all_u, act_arr, c_col)[:, 0]
            vis_ok = pallas_see_3d_pairs(state, all_u, act_arr, (cand & lof_ok)[:, None])[:, 0]
            ok_u = cand & lof_ok & vis_ok
            cur_col = uvis_bits[:, a_word]
            return uvis_bits.at[:, a_word].set(jnp.where(ok_u, cur_col | a_bit, cur_col))

        return _cs_gcond_rf(jnp.any(cand), _do_pallas_rf, lambda _: uvis_bits, None)

    def _do_reveal(ub):
        def _body(st):
            rem, arr = st
            u = jnp.argmax(rem).astype(jnp.int32)
            is_pl = state.unit_team[u] == jnp.int32(0)
            lof_ok = find_aim_cpp_dyn(state, u, actor_idx, is_player=is_pl)[0]
            vis_ok = can_see_unit_3d_cpp(state, u, actor_idx, max_vox_dist=jnp.int32(324))
            ok = lof_ok & vis_ok
            cur_w = arr[u, a_word]
            arr = arr.at[u, a_word].set(jnp.where(ok, cur_w | a_bit, cur_w))
            return rem.at[u].set(False), arr

        _, out_ub = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (cand, ub))
        return out_ub

    return compact_gwhen(jnp.any(cand), _do_reveal, uvis_bits, min_k=1, frac=64)


def refresh_state_vis_3d(state, params, active: jnp.ndarray | None = None):
    """Refresh `core_unit_vis_bits`, `core_vis_bits`, `unit_visible`, `visible` with exact 3D sight."""
    from jaxcom.mechanics.core_tables import team_vis_bits_from_units, unpack_bits_hw

    if state.core_unit_vis_bits is None:
        return state
    h, w = state.terrain.shape

    def _do_refresh(st):
        uvis_b = refine_unit_vis_bits_3d(st, params, st.core_unit_vis_bits, active=active)
        tvis_b = team_vis_bits_from_units(uvis_b, st.unit_team, st.unit_alive)
        uvis = unpack_bits_hw(uvis_b, h, w) & st.unit_alive[:, None, None]
        vis = unpack_bits_hw(tvis_b, h, w) if params.enable_fow else st.visible
        return st.replace(
            core_unit_vis_bits=uvis_b,
            core_vis_bits=tvis_b,
            unit_visible=uvis,
            visible=vis,
        )

    if active is not None:
        from jaxcom.mechanics.batching import gwhen as _cs_gwhen_r3
        return _cs_gwhen_r3(jnp.asarray(active, dtype=jnp.bool_), _do_refresh, state)
    return _do_refresh(state)


def _can_see_3d_sight(state, uid, eid, standing_eye: jnp.ndarray) -> jnp.ndarray:
    """Exact 1-voxel 3D visibility check matching TileEngine::visible / canTargetUnit (TileEngine.cpp:1659-1683,1868-1945,2354-2510,4833)."""
    return can_see_unit_3d_cpp(state, uid, eid, standing_eye=standing_eye, max_vox_dist=jnp.int32(324))


def turn_spot_before_walk(state, params, uid, team, d, stand_cost, h: int, w: int, active: jnp.ndarray | None = None):
    """UnitWalkBState.cpp:344-348,427-471 & BattleUnit.cpp:1561-1595:
    Turn 45 deg at a time toward `d`; if any turn step reveals an enemy not in
    `core_spotted_turn[uid]`, abort before stepping and spend only `stand_cost + k_stop` TU.
    """
    from jaxcom.mechanics.batching import compact_gwhen
    from jaxcom.mechanics.core_tables import has_los_bitset

    f0 = state.unit_facing[uid]
    diff = (d - f0) % jnp.int32(8)
    n_steps = jnp.minimum(diff, jnp.int32(8) - diff)
    step_delta = jnp.where((diff >= jnp.int32(1)) & (diff <= jnp.int32(4)), jnp.int32(1), jnp.int32(-1))
    is_panic = (state.core_panic_ctl[0] >= 0) if (getattr(state, "core_panic_ctl", None) is not None) else jnp.bool_(False)

    old_pos = state.unit_pos[uid]
    u_flat = old_pos[0] * jnp.int32(w) + old_pos[1]
    e_pos = state.unit_pos
    e_flats = e_pos[:, 0] * jnp.int32(w) + e_pos[:, 1]
    n_u = state.unit_team.shape[0]
    e_hostile = state.unit_alive & (state.unit_team != team)
    unseen = (state.core_spotted_turn[uid] & (jnp.uint32(1) << jnp.arange(n_u, dtype=jnp.uint32))) == jnp.uint32(0)

    dy = e_pos[:, 0] - old_pos[0]
    dx = e_pos[:, 1] - old_pos[1]
    d2 = dy * dy + dx * dx
    same = (dy == jnp.int32(0)) & (dx == jnp.int32(0))

    if params.core_lighting_v4 and state.core_lit_bits is not None and state.core_dusk_bits is not None:
        ew = e_flats >> jnp.int32(5)
        eb = (e_flats & jnp.int32(31)).astype(jnp.uint32)
        br = ((state.core_lit_bits[ew] >> eb) & jnp.uint32(1)) != jnp.uint32(0)
        dk = ((state.core_dusk_bits[ew] >> eb) & jnp.uint32(1)) != jnp.uint32(0)
        light_ok = br | (dk & (d2 <= jnp.int32(196))) | (d2 <= jnp.int32(81))
        if params.asymmetric_mode:
            light_ok = jnp.where(team == jnp.int32(1), jnp.bool_(True), light_ok)
    elif params.core_night and state.core_lit_bits is not None:
        ew = e_flats >> jnp.int32(5)
        eb = (e_flats & jnp.int32(31)).astype(jnp.uint32)
        br = ((state.core_lit_bits[ew] >> eb) & jnp.uint32(1)) != jnp.uint32(0)
        light_ok = br | (d2 <= jnp.int32(81))
    else:
        light_ok = jnp.bool_(True)

    cand_e = e_hostile & unseen & light_ok & (same | (d2 <= jnp.int32(400)))
    ks = jnp.arange(1, 5, dtype=jnp.int32)
    f_ks = (f0 + ks * step_delta) % jnp.int32(8)
    fk = f_ks[:, None]
    dy_ = dy[None, :]
    dx_ = dx[None, :]
    adx = jnp.abs(dx_)
    ady = jnp.abs(dy_)
    in_cone = (
        ((fk == 0) & (dy_ <= 0) & (adx <= -dy_))
        | ((fk == 1) & (dy_ <= 0) & (dx_ >= 0))
        | ((fk == 2) & (dx_ >= 0) & (ady <= dx_))
        | ((fk == 3) & (dy_ >= 0) & (dx_ >= 0))
        | ((fk == 4) & (dy_ >= 0) & (adx <= dy_))
        | ((fk == 5) & (dy_ >= 0) & (dx_ <= 0))
        | ((fk == 6) & (dx_ <= 0) & (ady <= -dx_))
        | ((fk == 7) & (dy_ <= 0) & (dx_ <= 0))
    ) | same[None, :]
    in_cone_valid = (ks <= n_steps)[:, None] & in_cone
    need_3d_e = cand_e & jnp.any(in_cone_valid, axis=0)
    act_gate = (jnp.bool_(True) if active is None else active) & (~is_panic) & (n_steps > jnp.int32(0)) & jnp.any(need_3d_e)
    standing_eye = jnp.bool_(params.enable_kneel_standup) | (~state.unit_kneeling[uid])

    from jaxcom.mechanics.pallas_voxel_3d import pallas_voxel_enabled, pallas_see_3d_pairs

    if pallas_voxel_enabled():
        from jaxcom.mechanics.batching import gcond as _cs_gcond_ts
        c_row = (act_gate & need_3d_e)[None, :]
        cand_3d = _cs_gcond_ts(
            act_gate,
            lambda _: pallas_see_3d_pairs(
                state,
                jnp.asarray(uid, dtype=jnp.int32)[None],
                jnp.arange(n_u, dtype=jnp.int32),
                c_row,
                standing_eye=standing_eye,
            )[0],
            lambda _: jnp.zeros((n_u,), dtype=jnp.bool_),
            None,
        )
    else:
        def _refine_3d(c_mask):
            def _e_body(e, arr):
                ok = jax.lax.cond(
                    c_mask[e],
                    lambda _: _can_see_3d_sight(state, uid, e, standing_eye),
                    lambda _: jnp.bool_(False),
                    None,
                )
                return arr.at[e].set(ok)
            see_3d = jax.lax.fori_loop(
                jnp.int32(0), jnp.int32(n_u), _e_body, jnp.zeros((n_u,), dtype=jnp.bool_)
            )
            return c_mask & see_3d

        cand_3d = compact_gwhen(act_gate, _refine_3d, need_3d_e, min_k=1, frac=256)
    hit_4 = (ks <= n_steps) & jnp.any(cand_3d[None, :] & in_cone, axis=1)
    stopped = act_gate & jnp.any(hit_4)
    k_stop = jnp.argmax(hit_4).astype(jnp.int32) + jnp.int32(1)
    f_stop = (f0 + k_stop * step_delta) % jnp.int32(8)
    return stopped, f_stop, stand_cost + k_stop


V4_SIGHT_PRESETS = {"core_v4_rf_sight": dict(core_exact_sight=True, core_exact_rf=True)}


def apply_v4_sight(kw, canon: str) -> None:
    """The correction is on in every core_v4_* preset."""
    if canon.startswith("core_v4_"):
        kw["core_exact_sight"] = True
