"""Core v4: OpenXcom shot geometry and per-mode range dropoff (EnvParams.core_ballistics_v4, default OFF).

Ballistics: OXCE Projectile::applyAccuracy (Projectile.cpp:605-760, uniform spread mode 1).
  accuracy   -= 2%/tile beyond the mode limit (auto 7, snap 15, aimed 200)
  deviation   = RNG(0,100) - accuracy; +50 if >= 0 (miss cloud) else +10 (hit cloud); max(1, zShift*dev/200)
  The target voxel is moved inside a disc of radius deviation/2, the line is extended past the target, and
  the first thing it meets is hit: the target, another unit (friend or foe), or a wall / cover.
Voxel approximations (tiles, not LOFTEMPS):
  * units are cylinders: radius 3 voxels, height 22 standing / 14 kneeling (14/22 as in units.rul);
  * walls and closed doors fill their tile; half cover fills its tile up to 12 voxels;
  * muzzle height = unit height - 4 (TileEngine::getOriginVoxel): 18 standing / 10 kneeling;
  * canTargetUnit's voxel scan uses 3 heights x 3 slices of the body, not every voxel (see _find_aim);
  * half cover next to the shooter never stops his own shot (he leans over it); a wall corner grazed by less than
    3 voxels does not stop a shot;
  * terrain is sampled every 4 voxels for 40 tiles. Terrain is never damaged (Core has static terrain).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.state import TILE_DOOR_CLOSED, TILE_FULL_WALL, TILE_HALF_COVER

_BODY_R = 3.0  # armors.rul loftempsSet [3]; BattleUnit::getRadiusVoxels (BattleUnit.cpp:1200)
_STEP_VOX = 4.0
_N_STEPS = 160
_AIM_STEPS = 84  # 21 tiles: Core's longest weapon range is 20
_COVER_H = 12.0
_WALL_SLACK = 0.0  # C++ TileEngine::calculateLineVoxel (TileEngine.cpp:4833): full 16x16 solid wall voxels, no corner slack


def _ray_first_hit(state, shooter_idx, s_pos, s_kneel, aim_vox, n_steps):
    """First unit or terrain on the voxel line from the muzzle at s_pos through aim_vox (y, x, z).
    Units are solved exactly (ray against cylinder); only terrain is sampled, every _STEP_VOX voxels."""
    terrain = state.terrain
    h, w = terrain.shape
    org = jnp.stack([
        s_pos[0] * 16.0 + 8.0, s_pos[1] * 16.0 + 8.0, jnp.where(s_kneel, 10.0, 18.0),
    ]).astype(jnp.float32)
    d = aim_vox - org
    d = d / jnp.maximum(jnp.sqrt(d[0] ** 2 + d[1] ** 2), 1.0)
    # Terrain
    t = (jnp.arange(n_steps, dtype=jnp.float32) + 1.0) * _STEP_VOX
    vy, vx, vz = org[0] + t * d[0], org[1] + t * d[1], org[2] + t * d[2]
    ty, tx = jnp.floor(vy / 16.0).astype(jnp.int32), jnp.floor(vx / 16.0).astype(jnp.int32)
    inb = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    cy, cx = jnp.clip(ty, 0, h - 1), jnp.clip(tx, 0, w - 1)
    ly, lx = vy - cy * 16.0, vx - cx * 16.0
    cheb = jnp.maximum(jnp.abs(cy - s_pos[0]), jnp.abs(cx - s_pos[1]))
    tv = terrain[cy, cx]
    deep = (jnp.minimum(ly, 16.0 - ly) >= _WALL_SLACK) | (jnp.minimum(lx, 16.0 - lx) >= _WALL_SLACK)
    wall = ((tv == TILE_FULL_WALL) | (tv == TILE_DOOR_CLOSED)) & deep & (cheb > 0)
    cover = (tv == TILE_HALF_COVER) & (vz <= _COVER_H) & (cheb > 0)  # TileEngine.cpp:2354: kneeling muzzle (z=10) does not clear adjacent half cover (h=12)
    stop = ~inb | wall | cover | (vz < 0.0)
    t_terr = jnp.where(jnp.any(stop), t[jnp.argmax(stop)], jnp.float32(1e9))
    # Units
    rel = state.unit_pos.astype(jnp.float32) * 16.0 + 8.0 - org[:2]
    along = rel[:, 0] * d[0] + rel[:, 1] * d[1]
    off2 = jnp.sum(rel ** 2, axis=1) - along ** 2
    t_in = along - jnp.sqrt(jnp.maximum(_BODY_R ** 2 - off2, 0.0))
    z_in, z_mid = org[2] + t_in * d[2], org[2] + along * d[2]
    top = jnp.where(state.unit_kneeling, 14.0, 22.0)
    tall = ((z_in >= 0.0) & (z_in <= top)) | ((z_mid >= 0.0) & (z_mid <= top))
    body = state.unit_alive & (jnp.arange(rel.shape[0]) != shooter_idx) & (off2 <= _BODY_R ** 2) & (along > 0.0) & tall
    t_unit = jnp.where(body, t_in, 1e9)
    uid = jnp.argmin(t_unit)
    hit = body[uid] & (t_unit[uid] < t_terr)
    return hit, jnp.where(hit, uid, -1).astype(jnp.int32)


def full_map_ray_steps(h: int, w: int) -> int:
    """Enough 4-voxel ray steps to cross the full map diagonal (Mod/RuleItem.cpp:179 maxRange=200)."""
    return max(_N_STEPS, int(((h * h + w * w) ** 0.5) * 4.0) + 4)


def _find_aim(state, shooter_idx, target_idx, s_kneel=None, aim_steps: int = _AIM_STEPS):
    """canTargetUnit (TileEngine.cpp:2354): first exposed body voxel, scanned in C++ order from the centre out.
    Coarse grid: heights 11 / 13 / 19 standing, 7 / 11 / 13 kneeling; slices centre / left / right (2 voxels). Returns (clear, aim voxel);
    when nothing is exposed the aim is the body centre."""
    s_pos, t_pos = state.unit_pos[shooter_idx], state.unit_pos[target_idx]
    s_kneel = state.unit_kneeling[shooter_idx] if s_kneel is None else s_kneel
    t_kneel = state.unit_kneeling[target_idx]
    dy, dx = (t_pos[0] - s_pos[0]).astype(jnp.float32), (t_pos[1] - s_pos[1]).astype(jnp.float32)
    nrm = jnp.maximum(jnp.sqrt(dy * dy + dx * dx), 1.0)
    zs = jnp.where(t_kneel, jnp.array([7.0, 11.0, 13.0]), jnp.array([11.0, 13.0, 19.0]))
    z = jnp.repeat(zs, 3)
    side = jnp.tile(jnp.array([0.0, -2.0, 2.0]), 3)
    aims = jnp.stack([
        t_pos[0] * 16.0 + 8.0 - side * dx / nrm, t_pos[1] * 16.0 + 8.0 + side * dy / nrm, z,
    ], axis=-1).astype(jnp.float32)
    hit, uid = jax.vmap(
        lambda a: _ray_first_hit(state, shooter_idx, s_pos, s_kneel, a, aim_steps)
    )(aims)
    ok = hit & (uid == target_idx)
    return jnp.any(ok), aims[jnp.argmax(ok)]


def core_lof_clear(state, shooter_idx, target_idx, s_kneel=None, aim_steps: int = _AIM_STEPS):
    """True when some exposed part of the target can be hit first (no friend, wall or cover in the way)."""
    return _find_aim(state, shooter_idx, target_idx, s_kneel, aim_steps=aim_steps)[0]


def core_lof_row(state, shooter_idx, enemy_ids, full_range: bool = False):
    """Action mask: C++ cancels a shot that has no line of fire (Projectile.cpp:395-440, AIModule.cpp:5355)."""
    aim_steps = full_map_ray_steps(*state.terrain.shape) if full_range else _AIM_STEPS
    return jax.vmap(lambda e: core_lof_clear(state, shooter_idx, e, aim_steps=aim_steps))(enemy_ids)


_ORIGIN_X_SHIFT = (8, 14, 15, 15, 8, 1, 1, 1)
_ORIGIN_Y_SHIFT = (1, 1, 8, 15, 15, 15, 8, 1)
_HFC_13 = (0, -2, 2, -4, 4, -6, 6, -8, 8, -10, 10, -12, 12)


def get_origin_voxel_cpp(s_pos, s_kneel, t_pos):
    """TileEngine::getOriginVoxel (TileEngine.cpp:6394-6502, battleRealisticAccuracy=false)."""
    from jaxcom.mechanics.los import direction_to_cpp
    d = direction_to_cpp(t_pos[0] - s_pos[0], t_pos[1] - s_pos[1])
    oy = s_pos[0].astype(jnp.int32) * jnp.int32(16) + jnp.asarray(_ORIGIN_Y_SHIFT, dtype=jnp.int32)[d]
    ox = s_pos[1].astype(jnp.int32) * jnp.int32(16) + jnp.asarray(_ORIGIN_X_SHIFT, dtype=jnp.int32)[d]
    oz = jnp.where(s_kneel, jnp.int32(10), jnp.int32(18))
    return jnp.stack([oy, ox, oz])


def _voxel_check_cpp(state, shooter_idx, py, px, pz):
    """TileEngine::voxelCheck (TileEngine.cpp:5002-5101) for synthetic LOFTEMPS (Mod_headless.cpp:5554-5564)."""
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
    # TileEngine.cpp:5050-5053 & Mod_headless.cpp:5560:
    # O_WESTWALL door (loft=11) occupies (15 - lx) < 2; O_NORTHWALL door (loft=7) occupies ly < 2.
    if getattr(state, "core_door_west", None) is not None and getattr(state, "core_door_north", None) is not None:
        door_blk = (state.core_door_west[cy, cx] & ((jnp.int32(15) - lx) < jnp.int32(2))) | (
            state.core_door_north[cy, cx] & (ly < jnp.int32(2))
        )
    else:
        is_door = tv == TILE_DOOR_CLOSED
        yn = jnp.clip(cy - jnp.int32(1), 0, h - 1)
        ys = jnp.clip(cy + jnp.int32(1), 0, h - 1)
        tn = state.terrain[yn, cx]
        ts = state.terrain[ys, cx]
        wl_n = (cy == jnp.int32(0)) | (tn == TILE_FULL_WALL) | (tn == TILE_DOOR_CLOSED)
        wl_s = (cy == jnp.int32(h - 1)) | (ts == TILE_FULL_WALL) | (ts == TILE_DOOR_CLOSED)
        is_west_d = wl_n & wl_s
        door_blk = is_door & jnp.where(is_west_d, (jnp.int32(15) - lx) < jnp.int32(2), ly < jnp.int32(2))
    blk = in_z0 & ((tv == TILE_FULL_WALL) | ((tv == TILE_HALF_COVER) & (pz < 12)) | door_blk)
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


def calc_line_voxel_cpp_pos(state, shooter_idx, oy, ox, oz, ty, tx, tz):
    """Exact TileEngine::calculateLineHelper + voxelCheck (TileEngine.cpp:59-159, 4833-4881),
    also returning the 3D impact voxel (hit_y, hit_x, hit_z) for BattleUnit::damage (TileEngine.cpp:3734-3738)."""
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
        x, y, z, dxy, dxz, _, _, _, _, _, _ = carry
        py0, px0, pz0 = _unswap(x, y, z)
        ne0, hu0, u0 = _voxel_check_cpp(state, shooter_idx, py0, px0, pz0)
        end0 = ne0 | (x == x1)

        dxy1 = dxy - dy
        dxz1 = dxz - dz
        do_y = (~end0) & (dxy1 < 0)
        y1n = jnp.where(do_y, y + sy, y)
        dxy2 = jnp.where(do_y, dxy1 + dx, dxy1)
        py1, px1, pz1 = _unswap(x, y1n, z)
        ne1, hu1, u1 = _voxel_check_cpp(state, shooter_idx, py1, px1, pz1)
        ne1 = do_y & ne1

        do_z = (~end0) & (~ne1) & (dxz1 < 0)
        z1n = jnp.where(do_z, z + sz, z)
        dxz2 = jnp.where(do_z, dxz1 + dx, dxz1)
        py2, px2, pz2 = _unswap(x, y1n, z1n)
        ne2, hu2, u2 = _voxel_check_cpp(state, shooter_idx, py2, px2, pz2)
        ne2 = do_z & ne2

        done = end0 | ne1 | ne2
        hit = jnp.where(ne0, hu0, jnp.where(x == x1, jnp.bool_(False), jnp.where(ne1, hu1, jnp.where(ne2, hu2, jnp.bool_(False)))))
        uid = jnp.where(ne0, u0, jnp.where(x == x1, jnp.int32(-1), jnp.where(ne1, u1, jnp.where(ne2, u2, jnp.int32(-1)))))
        hy = jnp.where(ne0, py0, jnp.where(ne1, py1, jnp.where(ne2, py2, jnp.int32(-1))))
        hx = jnp.where(ne0, px0, jnp.where(ne1, px1, jnp.where(ne2, px2, jnp.int32(-1))))
        hz = jnp.where(ne0, pz0, jnp.where(ne1, pz1, jnp.where(ne2, pz2, jnp.int32(-1))))
        return (x + sx, y1n, z1n, dxy2, dxz2, done, hit, uid, hy, hx, hz)

    init = (
        x0, y0, z0, dx // jnp.int32(2), dx // jnp.int32(2),
        jnp.bool_(False), jnp.bool_(False), jnp.int32(-1),
        jnp.int32(-1), jnp.int32(-1), jnp.int32(-1),
    )
    _, _, _, _, _, _, hit, uid, hy, hx, hz = jax.lax.while_loop(lambda c: ~c[5], _body, init)
    return hit, uid, hy, hx, hz


def calc_line_voxel_cpp(state, shooter_idx, oy, ox, oz, ty, tx, tz):
    """Exact TileEngine::calculateLineHelper + voxelCheck (TileEngine.cpp:59-159, 4833-4881)."""
    hit, uid, _, _, _ = calc_line_voxel_cpp_pos(state, shooter_idx, oy, ox, oz, ty, tx, tz)
    return hit, uid


def find_aim_cpp_dyn(state, shooter_idx, target_idx, s_kneel=None, is_player=False):
    """Exact TileEngine::canTargetUnit (TileEngine.cpp:2406-2588) with dynamic `is_player`
    support, compacted valid rays, and early-exit `while_loop` (stops on ray #0 when clear)."""
    from jaxcom.mechanics.batching import fast_nonzero_1d

    s_pos, t_pos = state.unit_pos[shooter_idx], state.unit_pos[target_idx]
    s_kneel = state.unit_kneeling[shooter_idx] if s_kneel is None else s_kneel
    t_kneel = state.unit_kneeling[target_idx]
    org = get_origin_voxel_cpp(s_pos, s_kneel, t_pos)
    oy, ox, oz = org[0], org[1], org[2]
    ty0 = t_pos[0].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8)
    tx0 = t_pos[1].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8)
    hr = jnp.where(t_kneel, jnp.int32(14), jnp.int32(22))
    has_aid = getattr(state, "unit_armor_id", None) is not None
    rad = jnp.where(state.unit_armor_id[target_idx] == jnp.int32(3), jnp.int32(2), jnp.int32(3)) if has_aid else jnp.int32(3)
    rx = (tx0 - ox).astype(jnp.float32)
    ry = (ty0 - oy).astype(jnp.float32)
    nrm = jnp.maximum(jnp.sqrt(rx * rx + ry * ry), jnp.float32(1.0))

    if isinstance(is_player, bool):
        if not is_player:
            rel_x = jnp.floor(ry * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
            rel_y = jnp.floor(-rx * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
            vs_x = jnp.array([0, 1, -1, 0, 0], dtype=jnp.int32) * rel_x + jnp.array([0, 0, 0, 1, -1], dtype=jnp.int32) * rel_y
            vs_y = jnp.array([0, 1, -1, 0, 0], dtype=jnp.int32) * rel_y + jnp.array([0, 0, 0, -1, 1], dtype=jnp.int32) * rel_x
            hs = jnp.stack([(hr * 3) // 4, 1 + jnp.ceil(hr.astype(jnp.float32) * 0.25).astype(jnp.int32), hr, jnp.int32(1)])
            hi_idx = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=jnp.int32)
            vi_idx = jnp.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=jnp.int32)
            aims_y = ty0 + vs_y[vi_idx]
            aims_x = tx0 + vs_x[vi_idx]
            aims_z = hs[hi_idx]
            n_rays = jnp.int32(16)
            fb_y, fb_x, fb_z = aims_y[0], aims_x[0], aims_z[0]
        else:
            rel_x2 = jnp.floor(ry * jnp.maximum(jnp.int32(1), rad - 1).astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
            rel_y2 = jnp.floor(-rx * jnp.maximum(jnp.int32(1), rad - 1).astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
            rel_x3 = jnp.floor(ry * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
            rel_y3 = jnp.floor(-rx * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
            vs_x = jnp.stack([jnp.int32(0), rel_x2, -rel_x2, rel_x3, -rel_x3])
            vs_y = jnp.stack([jnp.int32(0), rel_y2, -rel_y2, rel_y3, -rel_y3])
            tch = hr // 2
            tch = tch + ((hr - tch) % 2)
            hcnt = hr // 2
            hcnt = jnp.minimum(jnp.int32(12), hcnt + (hcnt % 2))
            hfc = jnp.asarray(_HFC_13, dtype=jnp.int32)
            hzs = tch + hfc
            h_idx = jnp.arange(13, dtype=jnp.int32)
            h_valid = (h_idx <= hcnt) & (hzs >= 1) & (hzs <= hr)
            hi_g = jnp.repeat(jnp.arange(13, dtype=jnp.int32), 5)
            vi_g = jnp.tile(jnp.arange(5, dtype=jnp.int32), 13)
            valid_ray = h_valid[hi_g]
            p_idx, n_rays = fast_nonzero_1d(valid_ray, 65)
            aims_y = (ty0 + vs_y[vi_g])[p_idx]
            aims_x = (tx0 + vs_x[vi_g])[p_idx]
            aims_z = hzs[hi_g][p_idx]
            fb_y, fb_x, fb_z = ty0, tx0, tch
    else:
        is_pl = jnp.asarray(is_player, dtype=jnp.bool_)
        rel_x2 = jnp.floor(ry * jnp.maximum(jnp.int32(1), rad - 1).astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
        rel_y2 = jnp.floor(-rx * jnp.maximum(jnp.int32(1), rad - 1).astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
        rel_x3 = jnp.floor(ry * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)
        rel_y3 = jnp.floor(-rx * rad.astype(jnp.float32) / nrm + jnp.float32(0.5)).astype(jnp.int32)

        vs_x_p = jnp.stack([jnp.int32(0), rel_x2, -rel_x2, rel_x3, -rel_x3])
        vs_y_p = jnp.stack([jnp.int32(0), rel_y2, -rel_y2, rel_y3, -rel_y3])
        tch = hr // 2
        tch = tch + ((hr - tch) % 2)
        hcnt = hr // 2
        hcnt = jnp.minimum(jnp.int32(12), hcnt + (hcnt % 2))
        hfc = jnp.asarray(_HFC_13, dtype=jnp.int32)
        hzs = tch + hfc
        h_idx = jnp.arange(13, dtype=jnp.int32)
        h_valid = (h_idx <= hcnt) & (hzs >= 1) & (hzs <= hr)
        hi_g = jnp.repeat(jnp.arange(13, dtype=jnp.int32), 5)
        vi_g = jnp.tile(jnp.arange(5, dtype=jnp.int32), 13)
        p_idx, p_cnt = fast_nonzero_1d(h_valid[hi_g], 65)
        p_ay = (ty0 + vs_y_p[vi_g])[p_idx]
        p_ax = (tx0 + vs_x_p[vi_g])[p_idx]
        p_az = hzs[hi_g][p_idx]

        vs_x_a = jnp.array([0, 1, -1, 0, 0], dtype=jnp.int32) * rel_x3 + jnp.array([0, 0, 0, 1, -1], dtype=jnp.int32) * rel_y3
        vs_y_a = jnp.array([0, 1, -1, 0, 0], dtype=jnp.int32) * rel_y3 + jnp.array([0, 0, 0, -1, 1], dtype=jnp.int32) * rel_x3
        hs_a = jnp.stack([(hr * 3) // 4, 1 + jnp.ceil(hr.astype(jnp.float32) * 0.25).astype(jnp.int32), hr, jnp.int32(1)])
        hi_a = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=jnp.int32)
        vi_a = jnp.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=jnp.int32)
        a_ay0 = ty0 + vs_y_a[vi_a]
        a_ax0 = tx0 + vs_x_a[vi_a]
        a_az0 = hs_a[hi_a]
        a_ay = jnp.pad(a_ay0, (0, 65 - 16), constant_values=a_ay0[0])
        a_ax = jnp.pad(a_ax0, (0, 65 - 16), constant_values=a_ax0[0])
        a_az = jnp.pad(a_az0, (0, 65 - 16), constant_values=a_az0[0])

        aims_y = jnp.where(is_pl, p_ay, a_ay)
        aims_x = jnp.where(is_pl, p_ax, a_ax)
        aims_z = jnp.where(is_pl, p_az, a_az)
        n_rays = jnp.where(is_pl, p_cnt, jnp.int32(16))
        fb_y = jnp.where(is_pl, ty0, a_ay0[0])
        fb_x = jnp.where(is_pl, tx0, a_ax0[0])
        fb_z = jnp.where(is_pl, tch, a_az0[0])

    def _cond(c):
        i, found, _, _, _ = c
        return (~found) & (i < n_rays)

    def _body(c):
        i, _, fy, fx, fz = c
        ay, ax, az = aims_y[i], aims_x[i], aims_z[i]
        hit, hu = calc_line_voxel_cpp(state, shooter_idx, oy, ox, oz, ay, ax, az)
        ok = hit & (hu == target_idx)
        return (i + jnp.int32(1), ok, jnp.where(ok, ay, fy), jnp.where(ok, ax, fx), jnp.where(ok, az, fz))

    _, found, fy, fx, fz = jax.lax.while_loop(
        _cond, _body, (jnp.int32(0), jnp.bool_(False), fb_y, fb_x, fb_z)
    )
    return found, jnp.stack([fy, fx, fz])


def find_aim_cpp(state, shooter_idx, target_idx, s_kneel=None, is_player=False):
    """Exact TileEngine::canTargetUnit (TileEngine.cpp:2406-2588)."""
    return find_aim_cpp_dyn(state, shooter_idx, target_idx, s_kneel=s_kneel, is_player=is_player)


def core_lof_clear_cpp(state, shooter_idx, target_idx, s_kneel=None):
    """Exact C++ canTargetUnit LOF check (AIModule uses AI mode, player action uses precise mode)."""
    return find_aim_cpp_dyn(state, shooter_idx, target_idx, s_kneel, is_player=False)[0]


def core_lof_row_cpp(state, shooter_idx, enemy_ids, cand_mask=None):
    """Action mask (core_cpp_rules): exact ProjectileFlyBState.cpp:374-399 canTargetUnit LOF test.
    When `cand_mask` is provided, evaluates 3D LOF ONLY for True candidate entries."""
    from jaxcom.mechanics.batching import compact_gwhen
    from jaxcom.mechanics.pallas_voxel_3d import pallas_voxel_enabled, pallas_lof_matrix_cpp

    if pallas_voxel_enabled():
        cand = jnp.ones((enemy_ids.shape[0],), dtype=jnp.bool_) if cand_mask is None else jnp.asarray(cand_mask, dtype=jnp.bool_)
        return pallas_lof_matrix_cpp(state, jnp.asarray(shooter_idx, dtype=jnp.int32)[None], enemy_ids, cand[None, :])[0]

    is_pl = state.unit_team[shooter_idx] == jnp.int32(0)
    if cand_mask is None:
        return jax.vmap(lambda e: find_aim_cpp_dyn(state, shooter_idx, e, is_player=is_pl)[0])(enemy_ids)

    cand = jnp.asarray(cand_mask, dtype=jnp.bool_)

    def _eval(z_out):
        def _body(st):
            rem, out = st
            ei = jnp.argmax(rem).astype(jnp.int32)
            ok = find_aim_cpp_dyn(state, shooter_idx, enemy_ids[ei], is_player=is_pl)[0]
            return rem.at[ei].set(False), out.at[ei].set(ok)

        _, res = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (cand, z_out))
        return res

    return compact_gwhen(jnp.any(cand), _eval, jnp.zeros_like(cand), min_k=1, frac=16)


def core_lof_matrix_cpp(state, ally_ids, enemy_ids, cand_mat):
    """Batched game-level exact 3D LOF check over `(N, N)` candidate matrix.
    Uses fused Pallas Triton kernel on GPU; `compact_gwhen` + active-only `while_loop` on CPU."""
    from jaxcom.mechanics.batching import compact_gwhen
    from jaxcom.mechanics.pallas_voxel_3d import pallas_voxel_enabled, pallas_lof_matrix_cpp

    cand = jnp.asarray(cand_mat, dtype=jnp.bool_)
    if pallas_voxel_enabled():
        return pallas_lof_matrix_cpp(state, ally_ids, enemy_ids, cand)

    n_a, n_e = cand.shape

    def _eval(z_out):
        rem0 = cand.reshape(-1)
        out0 = z_out.reshape(-1)

        def _body(st):
            rem, out_f = st
            idx = jnp.argmax(rem).astype(jnp.int32)
            u = idx // jnp.int32(n_e)
            e = idx - u * jnp.int32(n_e)
            uid = ally_ids[u]
            eid = enemy_ids[e]
            is_pl = state.unit_team[uid] == jnp.int32(0)
            ok = find_aim_cpp_dyn(state, uid, eid, is_player=is_pl)[0]
            return rem.at[idx].set(False), out_f.at[idx].set(ok)

        _, res = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (rem0, out0))
        return res.reshape(n_a, n_e)

    return compact_gwhen(jnp.any(cand), _eval, jnp.zeros_like(cand), min_k=1, frac=16)


def core_lof_row_masked(state, shooter_idx, enemy_ids, cand_mask, full_range: bool = False):
    """Masked coarse LOF check (used in `action_valid` / non-cpp_rules) skipping False candidates."""
    from jaxcom.mechanics.batching import compact_gwhen

    cand = jnp.asarray(cand_mask, dtype=jnp.bool_)
    aim_steps = full_map_ray_steps(*state.terrain.shape) if full_range else _AIM_STEPS

    def _eval(z_out):
        def _body(st):
            rem, out = st
            ei = jnp.argmax(rem).astype(jnp.int32)
            ok = core_lof_clear(state, shooter_idx, enemy_ids[ei], aim_steps=aim_steps)
            return rem.at[ei].set(False), out.at[ei].set(ok)

        _, res = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (cand, z_out))
        return res

    return compact_gwhen(jnp.any(cand), _eval, jnp.zeros_like(cand), min_k=1, frac=16)


def core_lof_matrix(state, ally_ids, enemy_ids, cand_mat, full_range: bool = False):
    """Game-level masked coarse LOF check over `(N, N)` candidate matrix."""
    from jaxcom.mechanics.batching import compact_gwhen

    cand = jnp.asarray(cand_mat, dtype=jnp.bool_)
    n_a, n_e = cand.shape
    aim_steps = full_map_ray_steps(*state.terrain.shape) if full_range else _AIM_STEPS

    def _eval(z_out):
        rem0 = cand.reshape(-1)
        out0 = z_out.reshape(-1)

        def _body(st):
            rem, out_f = st
            idx = jnp.argmax(rem).astype(jnp.int32)
            u = idx // jnp.int32(n_e)
            e = idx - u * jnp.int32(n_e)
            ok = core_lof_clear(state, ally_ids[u], enemy_ids[e], aim_steps=aim_steps)
            return rem.at[idx].set(False), out_f.at[idx].set(ok)

        _, res = jax.lax.while_loop(lambda st: jnp.any(st[0]), _body, (rem0, out0))
        return res.reshape(n_a, n_e)

    return compact_gwhen(jnp.any(cand), _eval, jnp.zeros_like(cand), min_k=1, frac=16)


def core_mode_accuracy(eff_acc_pct, s_pos, t_pos, mode):
    from jaxcom.mechanics.combat import apply_oxce_range_dropoff

    return apply_oxce_range_dropoff(eff_acc_pct, s_pos, t_pos, mode)


def core_ballistic_hit(key, state, shooter_idx, target_idx, eff_acc_pct, fire_active, full_range: bool = False):
    """Returns (did_hit, struck unit index). On a full miss the index stays target_idx."""
    k_dev, k_rad, k_ang, k_z = jax.random.split(key, 4)
    s_pos, t_pos = state.unit_pos[shooter_idx], state.unit_pos[target_idx]
    s_kneel = state.unit_kneeling[shooter_idx]
    n_steps = full_map_ray_steps(*state.terrain.shape) if full_range else _N_STEPS
    aim_steps = n_steps if full_range else _AIM_STEPS
    _, aim = _find_aim(state, shooter_idx, target_idx, aim_steps=aim_steps)
    dy = jnp.abs(t_pos[0] - s_pos[0]) * 16.0
    dx = jnp.abs(t_pos[1] - s_pos[1]) * 16.0
    dz = jnp.abs(aim[2] - jnp.where(s_kneel, 10.0, 18.0))
    xy = (jnp.minimum(dx, dy) * 0.25 + jnp.maximum(dx, dy)) * 0.839
    zs = jnp.where(xy <= dz, xy * 0.5 + dz, xy + dz * 0.5)
    raw = jax.random.randint(k_dev, (), 0, 101).astype(jnp.float32) - eff_acc_pct.astype(jnp.float32)
    dev = jnp.maximum(1.0, zs * jnp.where(raw >= 0.0, raw + 50.0, raw + 10.0) / 200.0)
    r = 0.5 * dev * jnp.sqrt(jax.random.uniform(k_rad))
    th = 2.0 * jnp.pi * jax.random.uniform(k_ang)
    jz = (jax.random.uniform(k_z) - 0.5) * 0.25 * dev
    aim = aim + jnp.stack([r * jnp.sin(th), r * jnp.cos(th), jz]).astype(jnp.float32)
    hit, uid = _ray_first_hit(state, shooter_idx, s_pos, s_kneel, aim, n_steps)
    hit = hit & fire_active
    return hit, jnp.where(hit, uid, target_idx).astype(jnp.asarray(target_idx).dtype)


def core_friendly_fire_fixup(new_state, net_dmg, killed, shooter_idx, struck_idx):
    """A bullet that struck the shooter's own side earns no damage or kill credit (stats and rewards)."""
    team = new_state.unit_team[shooter_idx]
    ff = new_state.unit_team[struck_idx] == team
    s, m = new_state.stats, jnp.arange(2, dtype=jnp.int32) == team
    sub = lambda a, v: jnp.where(m & ff, a - v.astype(a.dtype), a)
    stats = s.replace(damage_dealt=sub(s.damage_dealt, net_dmg), kills=sub(s.kills, killed))
    return new_state.replace(stats=stats), jnp.where(ff, jnp.int32(0), net_dmg), killed & ~ff
