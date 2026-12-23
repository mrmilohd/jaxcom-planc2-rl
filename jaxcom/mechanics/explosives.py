"""Exact OpenXcom HE Grenades, Smoke Grenades, blast damage, and destructible terrain.

Mirrors OpenXcom/src/Battlescape/TileEngine.cpp (explode) and bin/standard/xcom1/items.rul:
- STR_GRENADE: power=50, DT_HE (50%..150% damage range), BA_THROW=25% TU
- STR_SMOKE_GRENADE: power=60, density=15 smoke cloud blocking LoS via (smoke // 3), BA_THROW=25% TU
"""

from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp
from jaxcom.mechanics import edge_walls as _EW
from jaxcom.state import (
    EnvParams,
    EnvState,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
)
from jaxcom.mechanics.combat import (
    get_action_tu_cost,
    compute_hit_side,
    get_damage_modifier,
    hatch_dead_zombies,
    apply_casualty_morale,
    apply_blast_wounds_and_morale,
    get_carried_body_mask,
    trigger_chained_terrain_explosions,
    clear_blasted_ground_items,
    apply_civilian_kill_morale,
)
from jaxcom.mechanics.los import direction_from_delta
from jaxcom.rules import DT_HE, DT_IN, DT_STUN, SPECIES_ZOMBIE
from jaxcom.mechanics.batching import gcond, gwhen, compact_gwhen, clear_grid_at, clear_grid_footprint, set_at, add_at, scatter_last_writer, place_window_2d

GRENADE_PRIME_TU_PCT = 50    # OpenXcom BattleUnit.cpp:1333-1335 (BA_PRIME = 50% TU)
GRENADE_THROW_TU_PCT = 25
GRENADE_MAX_RANGE = 8
THROW_ITEM_HE = 0            # STR_GRENADE / STR_ALIEN_GRENADE (variable fuse 0..23)
THROW_ITEM_SMOKE = 1         # STR_SMOKE_GRENADE (3x3 smoke cloud, extinguishes fire)
THROW_ITEM_FLARE = 2         # STR_ELECTRO_FLARE (power=15 light, 25% throw TU only)
THROW_ITEM_PROX = 3          # STR_PROXIMITY_GRENADE (3x3 movement trigger mine)


def get_max_throw_range(
    strength: jnp.ndarray,
    weight: jnp.ndarray | int = 3,
    level_voxels: float = 14.0,
) -> jnp.ndarray:
    """OpenXcom ProjectileFlyBState.cpp:660-714 (validThrowRange / getMaxThrowDistance).
    Exact parabolic voxel step model: dz starts at 1.0, drops by (50*weight//strength)/100 per 8 voxels (0.5 tiles).
    Returns maximum horizontal throw range in tiles (float32), capped at 20.0 tiles.
    """
    s = jnp.maximum(jnp.asarray(strength, dtype=jnp.int32), jnp.int32(1))
    w = jnp.maximum(jnp.asarray(weight, dtype=jnp.int32), jnp.int32(1))
    # Integer division matches C++: (double)(50 * weight / strength) / 100
    a = jnp.maximum((jnp.int32(50) * w) // s, jnp.int32(1)).astype(jnp.float32) / 100.0
    b = 8.0 + 4.0 * a
    disc = b * b + 16.0 * a * (level_voxels + 0.5)
    k_ground = (b + jnp.sqrt(jnp.maximum(disc, 0.0))) / (8.0 * a)
    # Also respect dz <= -2.0 falling cutoff (k_fall = 3.0 / a)
    k = jnp.minimum(k_ground, 3.0 / a)
    max_tiles = 0.5 * k + 0.5
    return jnp.clip(max_tiles, 1.0, 20.0)


def validate_throw_arc(
    terrain: jnp.ndarray,
    origin: jnp.ndarray,
    target: jnp.ndarray,
    strength: jnp.ndarray,
    weight: jnp.ndarray | int = 3,
) -> jnp.ndarray:
    """OpenXcom TileEngine.cpp:2989-3067 (validateThrow):
    - Target tile must not be a solid wall or closed door.
    - Distance must be <= get_max_throw_range(strength, weight).
    - No strictly interior tile along the throw path may be TILE_FULL_WALL or TILE_DOOR_CLOSED
      (TILE_HALF_COVER is allowed: grenades arc over low cover!).
    """
    h, w = terrain.shape
    ty = jnp.clip(target[0], 0, h - 1)
    tx = jnp.clip(target[1], 0, w - 1)
    tgt_t = terrain[ty, tx]
    tgt_ok = (tgt_t != TILE_FULL_WALL) & (tgt_t != TILE_DOOR_CLOSED)

    dist = jnp.sqrt(jnp.sum((target - origin).astype(jnp.float32) ** 2))
    max_r = get_max_throw_range(strength, weight)
    in_range = dist <= max_r

    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy = _RT.arc15_samples(h, origin[0], ty)
        sx = _RT.arc15_samples(w, origin[1], tx)
    else:
        ts = jnp.arange(1, 16, dtype=jnp.float32) / 16.0
        sy = jnp.clip(jnp.round(origin[0].astype(jnp.float32) + ts * (ty - origin[0]).astype(jnp.float32)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.round(origin[1].astype(jnp.float32) + ts * (tx - origin[1]).astype(jnp.float32)).astype(jnp.int32), 0, w - 1)
    is_inter = ~(((sy == origin[0]) & (sx == origin[1])) | ((sy == ty) & (sx == tx)))
    t_samp = terrain[sy, sx]
    blocked = jnp.any(is_inter & ((t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)))
    return tgt_ok & in_range & (~blocked)


def clamp_throw_to_wall(
    terrain: jnp.ndarray,
    origin: jnp.ndarray,
    target: jnp.ndarray,
) -> jnp.ndarray:
    """OpenXcom TileEngine.cpp:3035 (Projectile::getPositionFromEnd):
    Trace a directional throw (e.g. Electro-Flare) from origin to target; if a solid wall/closed door
    blocks the path, stop at the last non-wall tile immediately before impact.
    """
    h, w = terrain.shape
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy = _RT.arc16_samples(h, origin[0], target[0])
        sx = _RT.arc16_samples(w, origin[1], target[1])
    else:
        ts = jnp.arange(1, 17, dtype=jnp.float32) / 16.0
        sy = jnp.clip(jnp.round(origin[0].astype(jnp.float32) + ts * (target[0] - origin[0]).astype(jnp.float32)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.round(origin[1].astype(jnp.float32) + ts * (target[1] - origin[1]).astype(jnp.float32)).astype(jnp.int32), 0, w - 1)
    t_samp = terrain[sy, sx]
    is_solid = (t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)
    any_solid = jnp.any(is_solid)
    first_blk = jnp.argmax(is_solid)  # 0..15
    # Last clear tile before first_blk (if first_blk == 0 -> origin)
    last_idx = jnp.maximum(jnp.int32(0), first_blk - 1)
    blk_pos = jnp.where(
        first_blk == 0,
        origin,
        jnp.array([sy[last_idx], sx[last_idx]], dtype=jnp.int32),
    )
    return jnp.where(any_solid, blk_pos, target)


def get_grenade_tu_cost(max_tu: jnp.ndarray, params: EnvParams) -> jnp.ndarray:
    """OpenXcom BattleUnit.cpp:1333-1365, ActionMenuState.cpp:75-79 & xcom1/inventories.rul:54:
    BT_GRENADE / BT_PROXIMITYGRENADE cost floor(max_tu*50/100) [prime] + floor(max_tu*25/100) [throw],
    plus +4 TU belt-to-hand draw (STR_BELT -> STR_LEFT_HAND) under enable_oxce_rf_threshold_and_killer_reveal.
    """
    throw_tu = get_action_tu_cost(max_tu, jnp.int32(GRENADE_THROW_TU_PCT))
    if params.enable_grenade_prime_tu:
        belt_draw = jnp.int32(4) if params.enable_oxce_rf_threshold_and_killer_reveal else jnp.int32(0)
        return get_action_tu_cost(max_tu, jnp.int32(GRENADE_PRIME_TU_PCT)) + throw_tu + belt_draw
    return throw_tu
HE_GRENADE_POWER = 50
HE_BLAST_RADIUS = 2          # 5x5 diamond/circle (distance <= 2)
SMOKE_CLOUD_RADIUS = 1       # 3x3 dense smoke cloud (density 15 -> blocks LoS > 4 tiles)
SMOKE_INITIAL_DENSITY = 15


def damage_terrain_tile(
    terrain: jnp.ndarray,
    terrain_hp: jnp.ndarray,
    ty: jnp.ndarray,
    tx: jnp.ndarray,
    dmg: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Apply damage to a single terrain tile; degrade WALL -> HALF_COVER -> OPEN if HP <= 0.

    Returns (new_terrain, new_terrain_hp, destroyed_flag).
    """
    cur_t = terrain[ty, tx]
    cur_hp = terrain_hp[ty, tx].astype(jnp.int32)
    is_destructible = (cur_t == TILE_FULL_WALL) | (cur_t == TILE_HALF_COVER)
    rem_hp = cur_hp - jnp.where(is_destructible, dmg, jnp.int32(0))
    destroyed = is_destructible & (rem_hp <= 0)

    next_t = jnp.where(
        destroyed,
        jnp.where(cur_t == TILE_FULL_WALL, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)),
        cur_t,
    )
    next_hp = jnp.where(
        destroyed,
        jnp.where(cur_t == TILE_FULL_WALL, jnp.int16(25), jnp.int16(0)),
        jnp.maximum(0, rem_hp).astype(jnp.int16),
    )
    return (
        set_at(terrain, (ty, tx), next_t),
        set_at(terrain_hp, (ty, tx), next_hp),
        destroyed,
    )


def get_throwing_accuracy_exact(
    throwing: jnp.ndarray,
    hp: jnp.ndarray,
    max_hp: jnp.ndarray,
    body_wounds: jnp.ndarray | None,
    dist: jnp.ndarray,
    enable_dropoff: bool = True,
    exact_oxc_mod: bool = False,
) -> jnp.ndarray:
    """OpenXcom BattleUnit.cpp:1506-1571 (getThrowingAccuracy) & OXCE RuleItem.cpp:152,2386-2410 (throwDropoff):
    - Throwing accuracy uses HEAD + RIGHTARM wounds (NOT torso/legs, NO kneel +15% bonus, NO 2H off-hand penalty).
    - When exact_oxc_mod=True (SupSuper BattleUnit.cpp:1570-1580 & OXCE RuleItem.cpp:152):
      acc_mod = max(10, 25 * hp // max_hp + 75 - 10 * (head + rarm)) and no 8-tile dropoff (X-COM 1 default=99).
    - Otherwise uses legacy OXCE throwDropoff (-2%/tile past throwRange=8).
    """
    if body_wounds is not None:
        w_cnt = (body_wounds[0] + body_wounds[2]).astype(jnp.int32)
    else:
        w_cnt = jnp.int32(0)
    if exact_oxc_mod:
        acc_mod_i = jnp.maximum(jnp.int32(10), (25 * hp) // jnp.maximum(max_hp, 1) + 75 - 10 * w_cnt)
        return jnp.clip((throwing.astype(jnp.int32) * acc_mod_i) // 100, jnp.int32(5), jnp.int32(120))
    acc = throwing.astype(jnp.float32)
    hp_ratio = jnp.clip(hp.astype(jnp.float32) / jnp.maximum(max_hp.astype(jnp.float32), 1.0), 0.25, 1.0)
    w_pen = w_cnt.astype(jnp.float32) * jnp.float32(0.10)
    acc_mod = jnp.clip(hp_ratio - w_pen, jnp.float32(0.25), jnp.float32(1.0))
    acc = acc * acc_mod
    if enable_dropoff:
        # OXCE Projectile.cpp:355 & RuleItem.cpp:2386: -2%/tile past throwRange=8
        over = jnp.maximum(jnp.float32(0.0), dist.astype(jnp.float32) - jnp.float32(8.0))
        acc = acc - over * jnp.float32(2.0)
    return jnp.clip(jnp.floor(acc).astype(jnp.int32), jnp.int32(5), jnp.int32(120))


def scatter_throw_target(
    key: jnp.ndarray,
    terrain: jnp.ndarray,
    thrower_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    throwing_acc: jnp.ndarray,
    enable_scatter: jnp.ndarray,
    block_walls: bool = False,
) -> jnp.ndarray:
    """Exact OpenXcom Projectile.cpp#L386 throwing accuracy scatter for grenades/flares/mines."""
    k_roll, k_dy, k_dx = jax.random.split(key, 3)
    h, w = terrain.shape
    dist = jnp.sqrt(jnp.sum((target_pos - thrower_pos).astype(jnp.float32) ** 2))
    # Exact Projectile.cpp#L386: deviation = RNG(0, 100) - throwing_acc; >0 scatters proportionally to dist!
    dev = jax.random.randint(k_roll, (), 0, 101) - throwing_acc
    max_shift = jnp.where(
        enable_scatter & (dev > 0),
        jnp.clip(jnp.round((dist * dev.astype(jnp.float32)) / 220.0).astype(jnp.int32), 1, 2),
        jnp.int32(0),
    )
    sy = jax.random.randint(k_dy, (), -2, 3)
    sx = jax.random.randint(k_dx, (), -2, 3)
    sy = jnp.clip(sy, -max_shift, max_shift)
    sx = jnp.clip(sx, -max_shift, max_shift)
    ny = jnp.clip(target_pos[0] + sy, 0, h - 1)
    nx = jnp.clip(target_pos[1] + sx, 0, w - 1)
    cand = jnp.array([ny, nx], dtype=jnp.int32)
    if block_walls:
        # OpenXcom TileEngine.cpp:3035: scattered throws bounce before solid walls/closed doors instead of phasing through them!
        return clamp_throw_to_wall(terrain, thrower_pos, cand)
    # Don't land inside solid full walls (bounce back to target_pos if wall)
    valid_land = terrain[ny, nx] != TILE_FULL_WALL
    return jnp.where(valid_land, cand, target_pos)


def ray_blast_attenuation(
    terrain: jnp.ndarray,
    center: jnp.ndarray,
    dst: jnp.ndarray,
    base_power: jnp.ndarray,
) -> jnp.ndarray:
    """OpenXcom TileEngine.cpp:1422-1437: ray-based blast attenuation through walls/doors/cover.
    Deducts 2*HEBlock along strictly intermediate tiles between center and dst:
      - TILE_FULL_WALL / TILE_DOOR_CLOSED: -90 power (blocks standard HE grenades, attenuates heavy bombs)
      - TILE_HALF_COVER: -20 power
    The wall/cover tile at dst itself is NOT blocked so blasts still breach walls!
    """
    h, w = terrain.shape
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy = _RT.tblast8_samples(h, center[0], dst[0])
        sx = _RT.tblast8_samples(w, center[1], dst[1])
    else:
        ts = jnp.arange(1, 9, dtype=jnp.float32) / 9.0  # 8 interior samples
        cy = center[0].astype(jnp.float32)
        cx = center[1].astype(jnp.float32)
        dy = dst[0].astype(jnp.float32) - cy
        dx = dst[1].astype(jnp.float32) - cx
        sy = jnp.clip(jnp.round(cy + ts * dy).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.round(cx + ts * dx).astype(jnp.int32), 0, w - 1)
    is_inter = ~(((sy == center[0]) & (sx == center[1])) | ((sy == dst[0]) & (sx == dst[1])))
    t_samp = terrain[sy, sx]
    hit_wall = jnp.any(is_inter & ((t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)))
    hit_cov = jnp.any(is_inter & (t_samp == TILE_HALF_COVER))
    penalty = jnp.where(hit_wall, jnp.float32(90.0), jnp.where(hit_cov, jnp.float32(20.0), jnp.float32(0.0)))
    return jnp.maximum(jnp.float32(0.0), base_power - penalty)


def _terrain_blast_penalty_windowed(terrain: jnp.ndarray, center: jnp.ndarray, r: int) -> jnp.ndarray:
    """Exact 8-sample terrain HEBlock penalty computed only on the (2r+1)x(2r+1) window around center,
    scattered into an (H, W) float32 map (identically 0 outside the window where base blast power <= 0)."""
    h, w = terrain.shape
    cy_i, cx_i = center[0], center[1]
    off = jnp.arange(-r, r + 1, dtype=jnp.int32)
    wy = cy_i + off[:, None] + 0 * off[None, :]
    wx = cx_i + off[None, :] + 0 * off[:, None]
    ok = (wy >= 0) & (wy < h) & (wx >= 0) & (wx < w)
    cyw = jnp.clip(wy, 0, h - 1)
    cxw = jnp.clip(wx, 0, w - 1)
    ts = jnp.arange(1, 9, dtype=jnp.float32)[:, None, None] / 9.0
    cy = cy_i.astype(jnp.float32)
    cx = cx_i.astype(jnp.float32)
    sy = jnp.clip(jnp.round(cy + ts * (cyw[None, :, :].astype(jnp.float32) - cy)).astype(jnp.int32), 0, h - 1)
    sx = jnp.clip(jnp.round(cx + ts * (cxw[None, :, :].astype(jnp.float32) - cx)).astype(jnp.int32), 0, w - 1)
    is_inter = ~(((sy == cy_i) & (sx == cx_i)) | ((sy == cyw[None, :, :]) & (sx == cxw[None, :, :])))
    t_samp = terrain[sy, sx]
    hit_wall = jnp.any(is_inter & ((t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)), axis=0)
    hit_cov = jnp.any(is_inter & (t_samp == TILE_HALF_COVER), axis=0)
    pen_w = jnp.where(hit_wall, jnp.float32(90.0), jnp.where(hit_cov, jnp.float32(20.0), jnp.float32(0.0)))
    return place_window_2d(h, w, pen_w, cy_i, cx_i, r)


def compute_linear_blast_map(
    terrain: jnp.ndarray,
    center: jnp.ndarray,
    power: jnp.ndarray,
    dist: jnp.ndarray,
    wall_block: bool = True,
    is_dt_in: bool | jnp.ndarray = False,
    max_radius: int | None = None,
) -> jnp.ndarray:
    """Exact OpenXcom TileEngine.cpp:1222-1225, 1422-1437 explosion propagation:
    Linear -10/tile distance decay (DT_IN starts at power/2), minus wall/door/cover HEBlock
    along strictly intermediate tiles (90 for wall/closed door, 20 for half-cover).
    """
    eff_start = jnp.where(jnp.asarray(is_dt_in, dtype=jnp.bool_), power * jnp.float32(0.5), power)
    base_p = jnp.maximum(jnp.float32(0.0), eff_start - jnp.float32(10.0) * dist)
    if not wall_block:
        return base_p
    h, w = terrain.shape
    from jaxcom.mechanics import pallas_kernels as _PK
    if _PK.pallas_enabled():
        # Same 8 samples / HEBlock rule in one fused Triton kernel (bit-exact, ptools/t_tblast.py)
        return jnp.maximum(jnp.float32(0.0), base_p - _PK.terrain_blast_penalty_pallas(terrain, center))
    if max_radius is not None and (2 * max_radius + 1) < min(h, w):
        return jnp.maximum(jnp.float32(0.0), base_p - _terrain_blast_penalty_windowed(terrain, center, max_radius))
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy = jnp.moveaxis(_RT.tblast8_row(h, center[0])[:, None, :], -1, 0)  # (8, H, 1)
        sx = jnp.moveaxis(_RT.tblast8_row(w, center[1])[None, :, :], -1, 0)  # (8, 1, W)
    else:
        ts = jnp.arange(1, 9, dtype=jnp.float32)[:, None, None] / 9.0
        cy = center[0].astype(jnp.float32)
        cx = center[1].astype(jnp.float32)
        sy = jnp.clip(jnp.round(cy + ts * (ys[None, :, :].astype(jnp.float32) - cy)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.round(cx + ts * (xs[None, :, :].astype(jnp.float32) - cx)).astype(jnp.int32), 0, w - 1)
    is_inter = ~(((sy == center[0]) & (sx == center[1])) | ((sy == ys[None, :, :]) & (sx == xs[None, :, :])))
    t_samp = terrain[sy, sx]
    hit_wall = jnp.any(is_inter & ((t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)), axis=0)
    hit_cov = jnp.any(is_inter & (t_samp == TILE_HALF_COVER), axis=0)
    penalty = jnp.where(hit_wall, jnp.float32(90.0), jnp.where(hit_cov, jnp.float32(20.0), jnp.float32(0.0)))
    return jnp.maximum(jnp.float32(0.0), base_p - penalty)


def compute_blast_attenuation_map(
    terrain: jnp.ndarray,
    center: jnp.ndarray,
    he_power: jnp.ndarray,
    dist: jnp.ndarray,
    falloff_rate: float = 0.30,
) -> jnp.ndarray:
    """Vectorized (H, W) effective blast power after distance decay and wall/door/cover HEBlock (TileEngine.cpp:1422-1437)."""
    h, w = terrain.shape
    base_p = he_power * jnp.maximum(jnp.float32(0.0), 1.0 - falloff_rate * dist)
    from jaxcom.mechanics import pallas_kernels as _PK
    if _PK.pallas_enabled():
        # Same 8 samples / HEBlock rule in one fused Triton kernel (bit-exact, ptools/t_tblast.py)
        return jnp.maximum(jnp.float32(0.0), base_p - _PK.terrain_blast_penalty_pallas(terrain, center))
    if isinstance(falloff_rate, (int, float)) and falloff_rate > 0.0:
        r_win = max(0, int(math.ceil(1.0 / float(falloff_rate))) - 1)
        if (2 * r_win + 1) < min(h, w) and bool(np.float32(1.0) - np.float32(falloff_rate) * np.float32(r_win + 1) <= np.float32(0.0)):
            return jnp.maximum(jnp.float32(0.0), base_p - _terrain_blast_penalty_windowed(terrain, center, r_win))
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy = jnp.moveaxis(_RT.tblast8_row(h, center[0])[:, None, :], -1, 0)
        sx = jnp.moveaxis(_RT.tblast8_row(w, center[1])[None, :, :], -1, 0)
    else:
        ts = jnp.arange(1, 9, dtype=jnp.float32)[:, None, None] / 9.0  # (8, 1, 1)
        cy = center[0].astype(jnp.float32)
        cx = center[1].astype(jnp.float32)
        sy = jnp.clip(jnp.round(cy + ts * (ys[None, :, :].astype(jnp.float32) - cy)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.round(cx + ts * (xs[None, :, :].astype(jnp.float32) - cx)).astype(jnp.int32), 0, w - 1)
    is_inter = ~(((sy == center[0]) & (sx == center[1])) | ((sy == ys[None, :, :]) & (sx == xs[None, :, :])))
    t_samp = terrain[sy, sx]
    hit_wall = jnp.any(is_inter & ((t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)), axis=0)
    hit_cov = jnp.any(is_inter & (t_samp == TILE_HALF_COVER), axis=0)
    penalty = jnp.where(hit_wall, jnp.float32(90.0), jnp.where(hit_cov, jnp.float32(20.0), jnp.float32(0.0)))
    return jnp.maximum(jnp.float32(0.0), base_p - penalty)


def blast_armor_for_tiles(
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    blast_pos: jnp.ndarray,
    tile_pos: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom TileEngine.cpp:1327-1344 & BattleUnit.cpp:1112-1115:
    Return (armor_val, is_under, side_idx) for each unit tile ``tile_pos`` (shape (N, 2) or (N, 4, 2)).
    - Ground-zero (|dy| < 2 and |dx| < 2) or unit above blast -> SIDE_UNDER armor.
    - Lateral (Chebyshev >= 2) -> directional side armor relative to blast_pos.
    """
    under_arm = state.unit_under_armor if state.unit_under_armor is not None else params.rules.armor_under[state.unit_armor_id]
    n_u = state.unit_alive.shape[0]
    b_elev = state.terrain_elev[blast_pos[0], blast_pos[1]]
    if tile_pos.ndim == 2:
        dy = jnp.abs(tile_pos[:, 0] - blast_pos[0])
        dx = jnp.abs(tile_pos[:, 1] - blast_pos[1])
        u_elev = state.terrain_elev[tile_pos[:, 0], tile_pos[:, 1]] + state.unit_is_flying.astype(jnp.int8)
        is_under = ((dy < 2) & (dx < 2)) | (params.enable_elevation & (u_elev > b_elev))
        keys = jax.random.split(key, n_u)
        sides = jax.vmap(lambda k, tp, f: compute_hit_side(k, blast_pos, tp, f))(keys, tile_pos, state.unit_facing)
        sides = jnp.where(params.enable_directional_armor, sides, jnp.int32(0))
        side_arm = state.unit_armor[jnp.arange(n_u), sides]
        arm_val = jnp.where(is_under, under_arm, side_arm)
        return arm_val, is_under, sides
    else:
        # (N, 4, 2)
        h, w = state.terrain.shape
        cy = jnp.clip(tile_pos[:, :, 0], 0, h - 1)
        cx = jnp.clip(tile_pos[:, :, 1], 0, w - 1)
        dy = jnp.abs(cy - blast_pos[0])
        dx = jnp.abs(cx - blast_pos[1])
        u_elev = state.terrain_elev[cy, cx] + state.unit_is_flying[:, None].astype(jnp.int8)
        is_under = ((dy < 2) & (dx < 2)) | (params.enable_elevation & (u_elev > b_elev))
        keys = jax.random.split(key, n_u * 4).reshape(n_u, 4, -1)
        sides = jax.vmap(
            lambda ku, tpu, f: jax.vmap(lambda k, tp: compute_hit_side(k, blast_pos, tp, f))(ku, tpu)
        )(keys, tile_pos, state.unit_facing)
        sides = jnp.where(params.enable_directional_armor, sides, jnp.int32(0))
        side_arm = jnp.take_along_axis(state.unit_armor, sides, axis=-1)
        arm_val = jnp.where(is_under, under_arm[:, None], side_arm)
        return arm_val, is_under, sides


def _detonate_he_at(
    state: EnvState,
    params: EnvParams,
    t_team: jnp.ndarray,
    target_pos: jnp.ndarray,
    power_override: jnp.ndarray | None = None,
    radius_override: jnp.ndarray | None = None,
    act=True,
    thrower_idx: jnp.ndarray | None = None,  # V4 HOOK morale
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Detonate an HE blast centered at target_pos owned by t_team."""
    if params.core_mode:
        # --- V4 HOOK he begin ---
        if params.core_exact_he:
            from jaxcom.mechanics.core_he import detonate_core_he_at as _v4_detonate_he
            return _v4_detonate_he(state, params, t_team, target_pos, power_override, radius_override, act=act)
        # --- V4 HOOK he end ---
        # Static JaxCom-Core HE grenade: simple instant area damage with optional wall shielding on the 2N unit
        # positions ONLY (100x cheaper than 40x40 terrain blast map!). Statically drops destructible terrain,
        # smoke, fire, unit ignition, civilians, morale, wounds, stun, zombies, ground cleanup, chained blasts.
        rng, k_unit_dmg = jax.random.split(state.rng, 2)
        he_power = (
            power_override
            if power_override is not None
            else jnp.float32(params.rules.he_grenade_power)
        )
        eff_rad = radius_override if radius_override is not None else jnp.float32(float(HE_BLAST_RADIUS) + 0.1)
        fall_u = jnp.float32(0.22) if radius_override is not None else jnp.float32(0.30)
        n_units = state.unit_alive.shape[0]
        u_rolls = jax.random.uniform(k_unit_dmg, (n_units,), minval=0.5, maxval=1.5)
        u_dist = jnp.sqrt(jnp.sum((state.unit_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        u_in_blast = state.unit_alive & (u_dist <= eff_rad)
        base_pu = jnp.where(u_in_blast, he_power * jnp.maximum(0.0, 1.0 - fall_u * u_dist), jnp.float32(0.0))
        if params.enable_wall_blast_block:
            eff_pu = jax.vmap(lambda up, bp: ray_blast_attenuation(state.terrain, target_pos, up, bp))(
                state.unit_pos, base_pu
            )
            u_in_blast = u_in_blast & (eff_pu > 0.0)
        else:
            eff_pu = base_pu
        raw_u_dmg = (eff_pu * u_rolls).astype(jnp.int32)
        eff_armor = state.unit_armor[:, 1]
        net_u_dmg = jnp.where(u_in_blast, jnp.maximum(0, raw_u_dmg - eff_armor), jnp.int32(0))
        new_hp = jnp.maximum(0, state.unit_hp - net_u_dmg)
        killed = u_in_blast & (new_hp <= 0)
        new_alive = state.unit_alive & (~killed)
        new_grid = clear_grid_at(state.unit_grid, state.unit_pos, killed)

        # Simple Core morale on HE damage and kills
        new_morale = state.unit_morale
        if params.enable_morale:
            from jaxcom.core_config import CORE_MORALE_HE_HIT_DROP
            from jaxcom.mechanics.combat import apply_core_casualty_morale

            he_drop = jnp.where(net_u_dmg > 0, jnp.int32(CORE_MORALE_HE_HIT_DROP), jnp.int32(0))
            new_morale = jnp.maximum(jnp.int32(0), state.unit_morale.astype(jnp.int32) - he_drop).astype(state.unit_morale.dtype)
            new_morale = apply_core_casualty_morale(
                new_morale, state.unit_alive, state.unit_team, state.unit_pos,
                state.core_unit_vis_bits, killed, t_team, state.terrain.shape[1],
            )
        # --- V4 HOOK morale begin ---
        if params.core_exact_morale and params.enable_morale:
            from jaxcom.mechanics import core_morale as _v4_mor
            new_morale = _v4_mor.casualty_morale(state.unit_morale, state, killed, jnp.int32(-1) if thrower_idx is None else thrower_idx)
        # --- V4 HOOK morale end ---
        new_core_uvis = state.core_unit_vis_bits
        if new_core_uvis is not None:
            new_core_uvis = jnp.where(killed[:, None], jnp.uint32(0), new_core_uvis)

        is_enemy = state.unit_team != t_team
        is_ally = state.unit_team == t_team
        enemy_dmg = jnp.sum(jnp.where(is_enemy, net_u_dmg, 0)).astype(jnp.int32)
        enemy_kills = jnp.sum(killed & is_enemy).astype(jnp.int32)
        self_dmg = jnp.sum(jnp.where(is_ally, net_u_dmg, 0)).astype(jnp.int32)
        self_kills = jnp.sum(killed & is_ally).astype(jnp.int32)
        stats = state.stats.replace(
            grenade_kills=add_at(state.stats.grenade_kills, t_team, enemy_kills),
            damage_dealt=add_at(state.stats.damage_dealt, t_team, enemy_dmg),
            kills=add_at(state.stats.kills, t_team, enemy_kills),
        )
        new_state = state.replace(
            rng=rng,
            unit_grid=new_grid,
            unit_alive=new_alive,
            unit_hp=new_hp,
            unit_morale=new_morale,
            unit_got_hit=state.unit_got_hit | (net_u_dmg > 0),
            core_unit_vis_bits=new_core_uvis,
            stats=stats,
        )
        # --- V4 HOOK wounds begin ---
        if params.core_wounds:
            from jaxcom.mechanics.core_wounds import apply_blast_wounds as _v4_wounds_blast
            new_state = _v4_wounds_blast(new_state, params, net_u_dmg, u_in_blast)
        # --- V4 HOOK wounds end ---
        # --- V4 HOOK stun begin ---
        if params.core_stun:
            from jaxcom.mechanics.core_stun import apply_blast_stun as _v4_stun_blast
            new_state = _v4_stun_blast(new_state, params, net_u_dmg, u_in_blast, t_team)
        # --- V4 HOOK stun end ---
        return new_state, enemy_dmg, enemy_kills, self_dmg, self_kills

    rng, k_unit_dmg, k_terr, k_fire, k_ign = jax.random.split(state.rng, 5)
    h, w = state.terrain.shape

    he_power = (
        power_override
        if power_override is not None
        else jnp.where(
            params.asymmetric_mode & (t_team == 1),
            jnp.float32(params.rules.alien_grenade_power),
            jnp.float32(params.rules.he_grenade_power),
        )
    )
    dy_g = jnp.arange(h, dtype=jnp.int32)[:, None] - target_pos[0]
    dx_g = jnp.arange(w, dtype=jnp.int32)[None, :] - target_pos[1]
    dist = jnp.sqrt((dy_g * dy_g + dx_g * dx_g).astype(jnp.float32))
    if params.enable_exact_zombify_psi_and_blast:
        # SupSuper RuleItem.cpp:541-556 & TileEngine.cpp:1222-1225,1422-1431:
        # Exact HE/C4 blastRadius=5 (linear -10/tile falloff + wall HEBlock)!
        eff_rad = radius_override if radius_override is not None else jnp.float32(5.0)
        in_blast = dist <= eff_rad
        terr_roll = jax.random.uniform(k_terr, (h, w), minval=0.5, maxval=1.5)
        _he_max_r = (
            max(0, int(math.ceil(max(float(params.rules.he_grenade_power), float(params.rules.alien_grenade_power)) / 10.0)) - 1)
            if power_override is None
            else None
        )
        terr_eff_p = compute_linear_blast_map(
            state.terrain, target_pos, he_power, dist,
            wall_block=params.enable_wall_blast_block, max_radius=_he_max_r,
        )
        unit_eff_p_map = terr_eff_p
        falloff = jnp.maximum(0.0, 1.0 - 10.0 * dist / jnp.maximum(he_power, 1.0))
        fall_u = jnp.float32(10.0) / jnp.maximum(he_power, 1.0)
        terr_dmg = jnp.where(in_blast, (terr_eff_p * terr_roll).astype(jnp.int32), jnp.int32(0))
    else:
        eff_rad = radius_override if radius_override is not None else jnp.float32(float(HE_BLAST_RADIUS) + 0.1)
        fall_t = jnp.float32(0.22) if radius_override is not None else jnp.float32(0.32)
        fall_u = jnp.float32(0.22) if radius_override is not None else jnp.float32(0.30)
        in_blast = dist <= eff_rad
        falloff = jnp.maximum(0.0, 1.0 - fall_t * dist)
        terr_roll = jax.random.uniform(k_terr, (h, w), minval=0.5, maxval=1.5)
        if params.enable_wall_blast_block:
            terr_eff_p = compute_blast_attenuation_map(state.terrain, target_pos, he_power, dist, falloff_rate=fall_t)
            unit_eff_p_map = compute_blast_attenuation_map(state.terrain, target_pos, he_power, dist, falloff_rate=fall_u)
            terr_dmg = jnp.where(in_blast, (terr_eff_p * terr_roll).astype(jnp.int32), jnp.int32(0))
        else:
            unit_eff_p_map = None
            terr_dmg = jnp.where(in_blast, (he_power * falloff * terr_roll).astype(jnp.int32), jnp.int32(0))

    use_edges = params.enable_edge_walls and state.edge_w is not None
    if use_edges:
        # 4-part edge walls: every ray step across a W/N wall part loses 2 * HE_Block (TileEngine.cpp:1430-1437)
        t_base_e = terr_eff_p if (params.enable_exact_zombify_psi_and_blast or params.enable_wall_blast_block) else (he_power * falloff)
        u_base_e = unit_eff_p_map if unit_eff_p_map is not None else jnp.where(
            in_blast, he_power * jnp.maximum(0.0, 1.0 - fall_u * dist), jnp.float32(0.0))
        # both uses clamp max(0, base - e_pen) and e_pen >= 0, so e_pen only matters where a base map is > 0:
        # the windowed evaluation (edge_walls._blast_edge_penalty_windowed) gives identical results
        e_pen = _EW._blast_edge_penalty_windowed(state.edge_w, state.edge_n, target_pos, (t_base_e > 0) | (u_base_e > 0))
        terr_eff_p = jnp.maximum(jnp.float32(0.0), t_base_e - e_pen)
        unit_eff_p_map = jnp.maximum(jnp.float32(0.0), u_base_e - e_pen)
        terr_dmg = jnp.where(in_blast, (terr_eff_p * terr_roll).astype(jnp.int32), jnp.int32(0))
    is_wall = state.terrain == TILE_FULL_WALL
    is_cov = state.terrain == TILE_HALF_COVER
    is_door = state.terrain == TILE_DOOR_CLOSED
    destructible = is_wall | is_cov | is_door
    if params.enable_exact_terrain_armor:
        # OpenXcom TileEngine.cpp:1541-1554 (detonate): blast destroys tile ONLY if eff_power >= 2 * tile_armor (no chipping!)
        t_pow_eff = terr_eff_p if (params.enable_wall_blast_block or use_edges) else (he_power * falloff)
        destroyed_mask = destructible & in_blast & (t_pow_eff >= 2.0 * state.terrain_hp.astype(jnp.float32))
        new_thp_raw = jnp.where(destroyed_mask, jnp.int32(0), state.terrain_hp.astype(jnp.int32))
    else:
        new_thp_raw = state.terrain_hp.astype(jnp.int32) - jnp.where(destructible, terr_dmg, 0)
        destroyed_mask = destructible & (new_thp_raw <= 0)
    n_cover_destroyed = jnp.sum(destroyed_mask).astype(jnp.int32)
    if use_edges:
        # TileEngine::detonate (TileEngine.cpp:1491-1610): W/N walls of each blasted tile and its E/S neighbours
        new_ew_he, new_en_he, n_edge_destroyed = _EW.detonate_edges(
            state.edge_w, state.edge_n, jnp.where(in_blast, terr_eff_p, jnp.float32(0.0))
        )
        n_cover_destroyed = n_cover_destroyed + n_edge_destroyed

    new_terrain = jnp.where(
        destroyed_mask,
        jnp.where(is_wall, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)),
        state.terrain,
    )
    new_terrain_hp = jnp.where(
        destroyed_mask,
        jnp.where(is_wall, jnp.int16(25), jnp.int16(0)),
        jnp.maximum(0, new_thp_raw).astype(jnp.int16),
    )

    n_units = state.unit_alive.shape[0]
    he_dmod = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_HE))
    eff_armor = state.unit_armor[:, 1]
    new_under_arm = state.unit_under_armor
    new_side_arm = state.unit_armor
    if params.enable_large_unit_footprint:
        # OpenXcom TileEngine.cpp:1279-1345: explosions hit each occupied tile of a 2x2 unit independently (up to 4x rolls)
        offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
        u_tiles = state.unit_pos[:, None, :] + offs[None, :, :]  # (N, 4, 2)
        u_dist4 = jnp.sqrt(jnp.sum((u_tiles - target_pos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
        tile_act = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[:, None]
        u_in_blast4 = state.unit_alive[:, None] & tile_act & (u_dist4 <= eff_rad)
        u_rolls4 = jax.random.uniform(k_unit_dmg, (n_units, 4), minval=0.5, maxval=1.5)
        if unit_eff_p_map is not None:
            cy4 = jnp.clip(u_tiles[:, :, 0], 0, h - 1)
            cx4 = jnp.clip(u_tiles[:, :, 1], 0, w - 1)
            eff_p4 = unit_eff_p_map[cy4, cx4]
            u_in_blast4 = u_in_blast4 & (eff_p4 > 0.0)
            raw_u_dmg4 = (eff_p4 * u_rolls4 * he_dmod[:, None]).astype(jnp.int32)
        else:
            u_falloff4 = jnp.maximum(0.0, 1.0 - fall_u * u_dist4)
            raw_u_dmg4 = (he_power * u_falloff4 * u_rolls4 * he_dmod[:, None]).astype(jnp.int32)
        if params.enable_under_armor:
            arm4, is_under4, sides4 = blast_armor_for_tiles(k_unit_dmg, state, params, target_pos, u_tiles)
            net_u_dmg4 = jnp.where(u_in_blast4, jnp.maximum(0, raw_u_dmg4 - arm4), jnp.int32(0))
            wear4 = jnp.where(net_u_dmg4 > 0, (net_u_dmg4 // 10) + 1, jnp.int32(0))
            if new_under_arm is not None:
                under_wear = jnp.sum(jnp.where(is_under4, wear4, jnp.int32(0)), axis=-1)
                new_under_arm = jnp.maximum(0, new_under_arm - under_wear)
            lat_wear = jnp.where(~is_under4, wear4, jnp.int32(0))
            sw4 = jnp.sum(
                jnp.where(sides4[:, :, None] == jnp.arange(4, dtype=jnp.int32)[None, None, :], lat_wear[:, :, None], jnp.int32(0)),
                axis=1,
            )
            new_side_arm = jnp.maximum(0, new_side_arm - sw4)
        else:
            net_u_dmg4 = jnp.where(u_in_blast4, jnp.maximum(0, raw_u_dmg4 - eff_armor[:, None]), jnp.int32(0))
        net_u_dmg = jnp.sum(net_u_dmg4, axis=-1)
        u_in_blast = jnp.any(u_in_blast4, axis=-1)
        u_dist = jnp.min(jnp.where(tile_act, u_dist4, jnp.float32(999.0)), axis=-1)
    else:
        u_rolls = jax.random.uniform(k_unit_dmg, (n_units,), minval=0.5, maxval=1.5)
        u_dist = jnp.sqrt(jnp.sum((state.unit_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        u_in_blast = state.unit_alive & (u_dist <= eff_rad)
        if unit_eff_p_map is not None:
            eff_pu = unit_eff_p_map[state.unit_pos[:, 0], state.unit_pos[:, 1]]
            u_in_blast = u_in_blast & (eff_pu > 0.0)
            raw_u_dmg = (eff_pu * u_rolls * he_dmod).astype(jnp.int32)
        else:
            u_falloff = jnp.maximum(0.0, 1.0 - fall_u * u_dist)
            raw_u_dmg = (he_power * u_falloff * u_rolls * he_dmod).astype(jnp.int32)
        if params.enable_under_armor:
            arm_u, is_under_u, sides_u = blast_armor_for_tiles(k_unit_dmg, state, params, target_pos, state.unit_pos)
            net_u_dmg = jnp.where(u_in_blast, jnp.maximum(0, raw_u_dmg - arm_u), jnp.int32(0))
            wear_u = jnp.where(net_u_dmg > 0, (net_u_dmg // 10) + 1, jnp.int32(0))
            if new_under_arm is not None:
                new_under_arm = jnp.maximum(0, new_under_arm - jnp.where(is_under_u, wear_u, jnp.int32(0)))
            lat_w = jnp.where(~is_under_u, wear_u, jnp.int32(0))
            sw4 = jnp.where(sides_u[:, None] == jnp.arange(4, dtype=jnp.int32)[None, :], lat_w[:, None], jnp.int32(0))
            new_side_arm = jnp.maximum(0, new_side_arm - sw4)
        else:
            net_u_dmg = jnp.where(u_in_blast, jnp.maximum(0, raw_u_dmg - eff_armor), jnp.int32(0))

    new_hp = jnp.maximum(0, state.unit_hp - net_u_dmg)
    killed = u_in_blast & (new_hp <= 0)
    new_alive = state.unit_alive & (~killed)
    new_stun = state.unit_stun
    new_unconc = state.unit_unconscious
    if params.enable_exact_damage_types:
        # OpenXcom BattleUnit.cpp:1198-1202: HE blast deals collateral stun RNG(0, net_dmg // 4) to non-stun-immune units!
        k_cstun = jax.random.fold_in(k_unit_dmg, 77)
        stun_mod_he = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_STUN))
        max_cstun = jnp.maximum(jnp.int32(0), net_u_dmg // 4)
        roll_cs = jnp.floor(jax.random.uniform(k_cstun, (n_units,)) * (max_cstun + 1).astype(jnp.float32)).astype(jnp.int32)
        c_stun = jnp.where(u_in_blast & new_alive & (net_u_dmg > 0) & (stun_mod_he > 0.0), roll_cs, jnp.int32(0))
        new_stun = state.unit_stun + c_stun
        ko_he = new_alive & (new_stun >= new_hp)
        if params.enable_exact_unconscious:
            non_cap_he = state.unit_is_large | (state.unit_species == SPECIES_ZOMBIE)
            new_hp = jnp.where(ko_he & non_cap_he, jnp.int32(0), new_hp)
            killed = killed | (ko_he & non_cap_he)
            ko_he = ko_he & (~non_cap_he)
        new_alive = new_alive & (~ko_he)
        new_unconc = jnp.where(jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & ko_he, jnp.bool_(True), new_unconc)
        killed = killed | ko_he
    if params.enable_exact_unconscious:
        # OpenXcom TileEngine.cpp:1346-1356: HE blast with eff_power > 20 kills uncarried unconscious bodies on ground!
        u_pos_y = state.unit_pos[:, 0]
        u_pos_x = state.unit_pos[:, 1]
        if unit_eff_p_map is not None:
            unc_eff_p = unit_eff_p_map[u_pos_y, u_pos_x]
        else:
            unc_d = jnp.sqrt(jnp.sum((state.unit_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            unc_eff_p = jnp.where(unc_d <= eff_rad, he_power * jnp.maximum(0.0, 1.0 - fall_u * unc_d), jnp.float32(0.0))
        carried_he = get_carried_body_mask(state, params)
        unc_thr_he = jnp.float32(26.0) if params.enable_exact_zombify_psi_and_blast else jnp.float32(20.0)
        unc_killed = state.unit_unconscious & (~state.unit_alive) & (~carried_he) & (unc_eff_p > unc_thr_he)
        new_hp = jnp.where(unc_killed, jnp.int32(0), new_hp)
        new_unconc = new_unconc & (~unc_killed)

    if params.enable_large_unit_footprint:
        new_grid = clear_grid_footprint(state.unit_grid, state.unit_pos, state.unit_is_large, killed)
    else:
        new_grid = clear_grid_at(state.unit_grid, state.unit_pos, killed)

    is_enemy = state.unit_team != t_team
    is_ally = state.unit_team == t_team
    enemy_dmg = jnp.sum(jnp.where(is_enemy, net_u_dmg, 0)).astype(jnp.int32)
    enemy_kills = jnp.sum(killed & is_enemy).astype(jnp.int32)
    self_dmg = jnp.sum(jnp.where(is_ally, net_u_dmg, 0)).astype(jnp.int32)
    self_kills = jnp.sum(killed & is_ally).astype(jnp.int32)

    new_smoke = jnp.minimum(
        15,
        state.smoke.astype(jnp.int32) + jnp.where(dist <= 1.1, jnp.int32(6), jnp.int32(0)),
    ).astype(jnp.uint8)
    if params.enable_oxce_vision_and_flammability and state.tile_flammability is not None and state.tile_fuel is not None:
        # OpenXcom Tile.cpp:599-619: HE ignition respects per-tile flammability (255=fireproof UFO metal!) & fuel
        new_fire = jnp.where(
            params.enable_fire,
            ignite_tiles_by_flammability(
                k_fire, state.fire, state.tile_flammability, state.tile_fuel,
                he_power.astype(jnp.int32), (dist <= 1.1) & (new_terrain != TILE_FULL_WALL),
            ),
            state.fire,
        )
    else:
        ignite = params.enable_fire & (dist <= 1.1) & (new_terrain != TILE_FULL_WALL) & (jax.random.uniform(k_fire, (h, w)) < 0.35)
        new_fire = jnp.where(ignite, jnp.maximum(state.fire, jnp.uint8(3)), state.fire)
    # Stage 5: HE blasts can ignite surviving units inside blast center!
    # TileEngine.cpp:1383 & BattleUnit.cpp:1106: fire-immune armor (DT_IN == 0.0: Power/Flying Suit, Silacoid) NEVER ignites!
    u_ign_rolls = jax.random.randint(k_ign, (n_units,), 0, 5).astype(jnp.int8)
    can_ign_u = (
        (get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_IN)) > 0.0)
        if (params.enable_exact_fire_smoke or params.enable_exact_damage_types)
        else jnp.ones((n_units,), dtype=jnp.bool_)
    )
    new_u_fire = jnp.where(
        params.enable_unit_ignition & u_in_blast & new_alive & can_ign_u & (u_dist <= 1.1) & (u_ign_rolls > 0),
        jnp.maximum(state.unit_fire_turns, u_ign_rolls),
        state.unit_fire_turns,
    )

    civ_dist = jnp.sqrt(jnp.sum((state.civ_pos - target_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
    civ_killed_mask = params.enable_civilians & state.civ_alive & (civ_dist <= eff_rad)
    if unit_eff_p_map is not None:
        civ_killed_mask = civ_killed_mask & (unit_eff_p_map[state.civ_pos[:, 0], state.civ_pos[:, 1]] > 0.0)
    new_civ_alive = state.civ_alive & (~civ_killed_mask)
    n_civ_killed = jnp.sum(civ_killed_mask).astype(jnp.int32)

    stats = state.stats.replace(
        grenade_kills=add_at(state.stats.grenade_kills, t_team, enemy_kills),
        cover_destroyed=add_at(state.stats.cover_destroyed, t_team, n_cover_destroyed),
        damage_dealt=add_at(state.stats.damage_dealt, t_team, enemy_dmg),
        kills=add_at(state.stats.kills, t_team, enemy_kills),
        civilians_killed=add_at(state.stats.civilians_killed, t_team, n_civ_killed),
    )

    init_updates = dict(
        rng=rng,
        terrain=new_terrain,
        terrain_hp=new_terrain_hp,
        smoke=new_smoke,
        fire=new_fire,
        unit_grid=new_grid,
        unit_alive=new_alive,
        unit_unconscious=new_unconc,
        unit_hp=new_hp,
        unit_stun=new_stun,
        unit_armor=new_side_arm,
        unit_fire_turns=new_u_fire,
        unit_got_hit=state.unit_got_hit | (net_u_dmg > 0),
        unit_damaged_this_turn=(
            state.unit_damaged_this_turn | (net_u_dmg > 0)
            if (params.enable_exact_damage_types or params.enable_exact_accuracy or params.enable_exact_unconscious)
            else state.unit_damaged_this_turn
        ),
        civ_alive=new_civ_alive,
        stats=stats,
    )
    if use_edges:
        init_updates["edge_w"] = new_ew_he
        init_updates["edge_n"] = new_en_he
    if params.enable_under_armor and new_under_arm is not None:
        init_updates["unit_under_armor"] = new_under_arm
    if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
        # Pathfinding.cpp:258-559: destroyed walls/cover leave rubble costing 6 TU orth / 9 TU diag!
        rubble_m = destroyed_mask & (is_wall | is_cov)
        init_updates["terrain_tu_cost"] = jnp.where(
            rubble_m, jnp.maximum(state.terrain_tu_cost, jnp.uint8(6)), state.terrain_tu_cost
        )
    if params.enable_static_lamps_and_oxce_hand_detonation and state.static_light_map is not None:
        # OpenXcom TileEngine.cpp:128-140: destroying a street lamp / UFO light extinguishes its light!
        init_updates["static_light_map"] = jnp.where(destroyed_mask, jnp.uint8(0), state.static_light_map)
    _do_ground_clear = (
        (params.enable_exact_unconscious and params.enable_ground_loot and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None)
        or params.enable_exact_throw_facing_and_blast_cleanup
        or params.enable_exact_zombify_psi_and_blast
    )
    if _do_ground_clear:
        g_eff_p = unit_eff_p_map if unit_eff_p_map is not None else jnp.where(in_blast, he_power * jnp.maximum(0.0, 1.0 - 0.30 * dist), jnp.float32(0.0))
        dest_item = in_blast & (g_eff_p > 20.0)
        if (not params.enable_exact_zombify_psi_and_blast) and params.enable_exact_unconscious and params.enable_ground_loot and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None:
            # OpenXcom TileEngine.cpp:1349-1355: HE blast with eff_power > 20 destroys ground items on blasted tiles!
            init_updates["ground_weapon_id"] = jnp.where(dest_item, jnp.int8(-1), state.ground_weapon_id)
            init_updates["ground_weapon_ammo"] = jnp.where(dest_item, jnp.int16(0), state.ground_weapon_ammo)

    new_state = state.replace(**init_updates)
    new_state = apply_blast_wounds_and_morale(
        jax.random.fold_in(k_unit_dmg, 91), new_state, params, net_u_dmg, u_in_blast, new_alive
    )
    if params.enable_exact_zombification:
        # UnitDieBState.cpp:228-236: HE blast killing a Zombie unconditionally hatches a Chryssalid!
        new_state = hatch_dead_zombies(new_state, params, killed)
    if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic or params.enable_exact_civilians:
        morale_after = new_state.unit_morale
        if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
            # BattlescapeGame.cpp:672-729: HE blast kills grant +10 squad morale to winners & drop losers!
            cas_he = (killed & (new_hp <= 0)) if params.enable_exact_throw_facing_and_blast_cleanup else killed
            morale_after = apply_casualty_morale(
                morale_after, state.unit_alive, state.unit_orig_team, state.unit_team,
                state.unit_bravery, state.unit_is_large, params, cas_he, killer_idx=None,
                unit_rank=state.unit_rank,
            )
        if params.enable_exact_civilians:
            # BattlescapeGame.cpp:689-699: X-COM killing civilian -> -10 morale; Alien killing civilian -> +10 morale!
            morale_after = apply_civilian_kill_morale(
                morale_after, new_state.unit_alive, state.unit_orig_team, state.unit_team,
                state.unit_bravery, state.unit_is_large, params, t_team, n_civ_killed,
                killer_idx=None, unit_rank=state.unit_rank,
            )
        new_state = new_state.replace(unit_morale=morale_after)
    if _do_ground_clear:
        if params.enable_exact_zombify_psi_and_blast:
            new_state = clear_blasted_ground_items(new_state, params, dest_item, eff_power_map=jnp.where(in_blast, g_eff_p, jnp.float32(0.0)))
        else:
            new_state = clear_blasted_ground_items(new_state, params, dest_item)
    if params.enable_exact_terrain_armor and new_state.explosive_terrain is not None:
        new_state = trigger_chained_terrain_explosions(new_state, params, destroyed_mask, act=act)
    return new_state, enemy_dmg, enemy_kills, self_dmg, self_kills


def detonate_primed_grenades(
    state: EnvState,
    params: EnvParams,
    act=True,
) -> tuple[EnvState, jnp.ndarray]:
    """Exact OpenXcom BattlescapeGame.cpp#L381: detonate all fuse==0 primed HE grenades at end of turn!
    Returns (new_state, per_team_net_rewards_from_blasts (2,)).

    Up to 4 sequential detonations (unrolled). An iteration with no hot grenade leaves the carry untouched,
    so later iterations are no-ops too: each later iteration is gated (batch-wide) on the previous one firing.
    """
    h, w = state.terrain.shape
    act = jnp.asarray(act, dtype=jnp.bool_)
    if params.enable_static_lamps_and_oxce_hand_detonation and state.unit_primed_grenade is not None:
        # OXCE MeridianOXC BattlescapeGame.cpp:546-563 (explodeInventory):
        # Any alive/unconscious unit ending turn STILL holding a fuse==0 live primed grenade detonates it in-hand!
        n_u_hd = state.unit_alive.shape[0]
        hot_in_hand = (state.unit_alive | state.unit_unconscious) & (state.unit_primed_grenade == 0)

        def _do_hand_det(s_h: EnvState) -> EnvState:
            ngt_h, ngo_h = scatter_last_writer(
                (s_h.ground_grenade_timer, s_h.ground_grenade_owner), s_h.unit_pos, hot_in_hand,
                (jnp.zeros((n_u_hd,), dtype=jnp.int8), s_h.unit_team.astype(jnp.int8)),
            )
            kw_h = dict(
                ground_grenade_timer=ngt_h,
                ground_grenade_owner=ngo_h,
                unit_primed_grenade=jnp.where(hot_in_hand, jnp.int8(-1), s_h.unit_primed_grenade),
                unit_he_grenades=jnp.where(hot_in_hand, jnp.maximum(jnp.int32(0), s_h.unit_he_grenades - jnp.int32(1)), s_h.unit_he_grenades),
            )
            if s_h.unit_offhand_occupied is not None:
                carrying_h = (s_h.unit_carrying_body >= 0) if s_h.unit_carrying_body is not None else jnp.zeros((n_u_hd,), dtype=jnp.bool_)
                kw_h["unit_offhand_occupied"] = jnp.where(hot_in_hand & (~carrying_h), jnp.bool_(False), s_h.unit_offhand_occupied)
            return s_h.replace(**kw_h)

        state = gwhen(act & jnp.any(hot_in_hand), _do_hand_det, state)

    def _boom(carry):
        s_in, r_acc = carry
        hot = s_in.ground_grenade_timer == 0
        idx = jnp.argmax(hot.reshape(-1))
        gy = idx // w
        gx = idx % w
        raw_owner = s_in.ground_grenade_owner[gy, gx].astype(jnp.int32)
        if params.enable_mind_probe_and_c4:
            # Delayed High Explosive C4 encodes owner as team + 2 (0 extra state leaves!) -> power=110, radius=3.5!
            is_c4_det = raw_owner >= 2
            owner = jnp.where(is_c4_det, raw_owner - 2, jnp.clip(raw_owner, 0, 1))
            def_pow = jnp.where(
                params.asymmetric_mode & (owner == 1),
                jnp.float32(params.rules.alien_grenade_power),
                jnp.float32(params.rules.he_grenade_power),
            )
            p_ov = jnp.where(is_c4_det, jnp.float32(110.0), def_pow)
            r_ov = jnp.where(is_c4_det, jnp.float32(3.5), jnp.float32(float(HE_BLAST_RADIUS) + 0.1))
            s_clr = s_in.replace(
                ground_grenade_timer=set_at(s_in.ground_grenade_timer, (gy, gx), jnp.int8(-1)),
                ground_grenade_owner=set_at(s_in.ground_grenade_owner, (gy, gx), jnp.int8(-1)),
            )
            s_o, ed, ek, sd, sk = _detonate_he_at(
                s_clr, params, owner, jnp.array([gy, gx], dtype=jnp.int32),
                power_override=p_ov, radius_override=r_ov,
            )
        else:
            owner = jnp.clip(raw_owner, 0, 1)
            s_clr = s_in.replace(
                ground_grenade_timer=set_at(s_in.ground_grenade_timer, (gy, gx), jnp.int8(-1)),
                ground_grenade_owner=set_at(s_in.ground_grenade_owner, (gy, gx), jnp.int8(-1)),
            )
            s_o, ed, ek, sd, sk = _detonate_he_at(s_clr, params, owner, jnp.array([gy, gx], dtype=jnp.int32))
        r_own = params.alpha_shaping * (
            params.dmg_weight * (ed - sd).astype(jnp.float32)
            + params.kill_weight * ek.astype(jnp.float32)
            - params.death_weight * sk.astype(jnp.float32)
        )
        r_opp = params.alpha_shaping * (
            params.dmg_weight * (sd - ed).astype(jnp.float32)
            + params.kill_weight * sk.astype(jnp.float32)
            - params.death_weight * ek.astype(jnp.float32)
        )
        dr = jnp.where(owner == 0, jnp.array([r_own, r_opp], dtype=jnp.float32), jnp.array([r_opp, r_own], dtype=jnp.float32))
        return s_o, r_acc + dr

    if params.enable_mind_probe_and_c4 or params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_psi_modes_and_grenade_fuse or params.enable_static_lamps_and_oxce_hand_detonation:
        # Trace _boom ONCE via lax.while_loop (O(1) compile size instead of 4x unrolled recursion!)
        # R1.6 (aani_r3): fewer host predicate syncs, same per-game result. The loop condition is the detonation
        # predicate itself (act & hot grenade & it < 4): a game with act unset or no hot grenade would only run
        # no-op iterations (its compact_gwhen predicate is false), so it stops at once; and the former outer
        # gwhen(act & any hot) is the loop's first condition evaluation (0 iterations == untouched operand), so
        # it is dropped (one device->host sync less per call).
        def _go(sc, it):
            return (it < 4) & act & jnp.any(sc.ground_grenade_timer == 0)

        def _wbody(wc):
            sc, rc, it = wc
            # Compacted: only the games that still have a hot grenade run the detonation (the batched while
            # loop discards the body's result for every other game anyway).
            sn, rn = compact_gwhen(_go(sc, it), _boom, (sc, rc))
            return sn, rn, it + jnp.int32(1)

        st_out, r_out, _ = jax.lax.while_loop(
            lambda wc: _go(wc[0], wc[2]), _wbody, (state, jnp.zeros((2,), dtype=jnp.float32), jnp.int32(0))
        )
    else:
        def _det_iter(level, carry):
            has_hot = act & jnp.any(carry[0].ground_grenade_timer == 0)

            def _do(c):
                out = _boom(c)
                if level + 1 < 4:
                    out = _det_iter(level + 1, out)
                return out

            return gwhen(has_hot, _do, carry)

        # Up to 4 primed grenades detonating cleanly per turn end
        st_out, r_out = _det_iter(0, (state, jnp.zeros((2,), dtype=jnp.float32)))
    # Decrement any longer-fuse (>0) grenades on ground AND held in unit hands (BattlescapeGame.cpp:412-415!)
    dec_t = jnp.where(st_out.ground_grenade_timer > 0, st_out.ground_grenade_timer - jnp.int8(1), st_out.ground_grenade_timer)
    kw_dec = dict(ground_grenade_timer=dec_t)
    if (params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and st_out.unit_primed_grenade is not None:
        kw_dec["unit_primed_grenade"] = jnp.where(
            st_out.unit_primed_grenade > 0,
            st_out.unit_primed_grenade - jnp.int8(1),
            st_out.unit_primed_grenade,
        )
    st_out = st_out.replace(**kw_dec)
    return st_out, r_out


def resolve_he_grenade(
    state: EnvState,
    params: EnvParams,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
    fuse_turns: jnp.ndarray | None = None,
    act: jnp.ndarray | bool = True,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Throw an HE grenade at target_pos (with Stage 5 throwing scatter & optional end-of-turn/variable fuse delay!).

    Returns (new_state, enemy_dmg, enemy_kills, self_dmg, self_kills).
    """
    if params.core_mode:
        # --- V4 HOOK he begin ---
        if params.core_exact_he:
            from jaxcom.mechanics.core_he import resolve_core_he_grenade as _v4_resolve_he
            return _v4_resolve_he(state, params, thrower_idx, target_pos, act=act)
        # --- V4 HOOK he end ---
        # Static JaxCom-Core instant HE grenade throw (no fuse delay, no scatter, no pre-primed hand state).
        t_team = state.unit_team[thrower_idx]
        tu_cost = get_grenade_tu_cost(state.unit_max_tu[thrower_idx], params)  # prime+throw under enable_grenade_prime_tu
        tp_he = state.unit_pos[thrower_idx]
        dy_he, dx_he = target_pos[0] - tp_he[0], target_pos[1] - tp_he[1]
        nf_he = jnp.where((dy_he != 0) | (dx_he != 0), direction_from_delta(dy_he, dx_he), state.unit_facing[thrower_idx])
        s_thrown = state.replace(
            unit_tu=set_at(state.unit_tu, thrower_idx, jnp.maximum(0, state.unit_tu[thrower_idx] - tu_cost)),
            unit_he_grenades=set_at(
                state.unit_he_grenades, thrower_idx,
                jnp.maximum(0, state.unit_he_grenades[thrower_idx] - 1),
            ),
            unit_facing=set_at(state.unit_facing, thrower_idx, nf_he),
            stats=state.stats.replace(he_grenades_thrown=add_at(state.stats.he_grenades_thrown, t_team, 1)),
        )
        return _detonate_he_at(s_thrown, params, t_team, target_pos, act=act, thrower_idx=thrower_idx)  # V4 HOOK morale

    rng, k_scat = jax.random.split(state.rng)
    t_team = state.unit_team[thrower_idx]
    throw_only_tu = get_action_tu_cost(state.unit_max_tu[thrower_idx], jnp.int32(GRENADE_THROW_TU_PCT))
    _has_pg_flag = params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation
    pre_primed = (
        (state.unit_primed_grenade[thrower_idx] >= 0)
        if (_has_pg_flag and state.unit_primed_grenade is not None)
        else jnp.bool_(False)
    )
    pre_fuse = (
        jnp.maximum(jnp.int8(0), state.unit_primed_grenade[thrower_idx])
        if (_has_pg_flag and state.unit_primed_grenade is not None)
        else jnp.int8(0)
    )
    if fuse_turns is not None:
        eff_fuse = jnp.where(pre_primed, pre_fuse, jnp.clip(jnp.asarray(fuse_turns, dtype=jnp.int32), 0, 23).astype(jnp.int8))
        has_explicit_fuse = jnp.asarray(fuse_turns, dtype=jnp.int32) > 0
    else:
        eff_fuse = pre_fuse
        has_explicit_fuse = jnp.bool_(False)
    tu_cost = jnp.where(pre_primed, throw_only_tu, get_grenade_tu_cost(state.unit_max_tu[thrower_idx], params))
    if params.enable_oxce_sneak_and_rf_threshold or params.enable_exact_throw_facing_and_blast_cleanup:
        d_th_he = jnp.sqrt(jnp.sum((target_pos - state.unit_pos[thrower_idx]).astype(jnp.float32) ** 2))
        bw_he = state.unit_body_wounds[thrower_idx] if state.unit_body_wounds is not None else None
        eff_th_acc = get_throwing_accuracy_exact(
            state.unit_throwing[thrower_idx], state.unit_hp[thrower_idx], state.unit_max_hp[thrower_idx],
            bw_he, d_th_he, enable_dropoff=True, exact_oxc_mod=params.enable_exact_throw_facing_and_blast_cleanup,
        )
    else:
        eff_th_acc = state.unit_throwing[thrower_idx]
    land_pos = scatter_throw_target(
        k_scat, state.terrain, state.unit_pos[thrower_idx], target_pos,
        eff_th_acc, params.enable_throw_scatter,
        block_walls=params.enable_throw_arc_block,
    )

    use_fuse_delay = jnp.asarray(params.enable_fuse_delay, dtype=jnp.bool_) | (pre_primed & (pre_fuse > 0)) | has_explicit_fuse
    he_updates = dict(
        rng=rng,
        unit_tu=set_at(state.unit_tu, thrower_idx, jnp.maximum(0, state.unit_tu[thrower_idx] - tu_cost)),
        unit_he_grenades=set_at(
            state.unit_he_grenades, thrower_idx,
            jnp.maximum(0, state.unit_he_grenades[thrower_idx] - 1),
        ),
        stats=state.stats.replace(he_grenades_thrown=add_at(state.stats.he_grenades_thrown, t_team, 1)),
        ground_grenade_timer=jnp.where(
            use_fuse_delay,
            set_at(state.ground_grenade_timer, (land_pos[0], land_pos[1]), eff_fuse),
            state.ground_grenade_timer,
        ),
        ground_grenade_owner=jnp.where(
            use_fuse_delay,
            set_at(state.ground_grenade_owner, (land_pos[0], land_pos[1]), t_team.astype(jnp.int8)),
            state.ground_grenade_owner,
        ),
    )
    if params.enable_exact_throw_facing_and_blast_cleanup:
        # SupSuper BattlescapeGame.cpp:270-282: throwing rotates unit facing toward target tile!
        tp_he = state.unit_pos[thrower_idx]
        dy_he, dx_he = target_pos[0] - tp_he[0], target_pos[1] - tp_he[1]
        nf_he = jnp.where((dy_he != 0) | (dx_he != 0), direction_from_delta(dy_he, dx_he), state.unit_facing[thrower_idx])
        he_updates["unit_facing"] = set_at(state.unit_facing, thrower_idx, nf_he)
    if _has_pg_flag and state.unit_primed_grenade is not None:
        he_updates["unit_primed_grenade"] = set_at(state.unit_primed_grenade, thrower_idx, jnp.int8(-1))
        if state.unit_offhand_occupied is not None:
            still_carry = (state.unit_carrying_body[thrower_idx] >= 0) if state.unit_carrying_body is not None else jnp.bool_(False)
            he_updates["unit_offhand_occupied"] = set_at(
                state.unit_offhand_occupied,
                thrower_idx,
                jnp.where(pre_primed & (~still_carry), jnp.bool_(False), state.unit_offhand_occupied[thrower_idx]),
            )
    s_primed = state.replace(**he_updates)

    z0 = jnp.int32(0)
    if isinstance(params.enable_fuse_delay, bool) and params.enable_fuse_delay:
        # R5.6: fuse delay statically on -> the grenade is always primed on the ground, never detonated now.
        return (s_primed, z0, z0, z0, z0)

    # R5.6: forward the per-game detonate predicate so the chained terrain blast is gated on it too.
    det_now_pred = jnp.asarray(act, dtype=jnp.bool_) & (~use_fuse_delay)

    def _det_now(st):
        return _detonate_he_at(st, params, t_team, land_pos, act=det_now_pred)

    return gcond(
        det_now_pred,
        _det_now,
        lambda st: (st, z0, z0, z0, z0),
        s_primed,
    )


def resolve_smoke_grenade(
    state: EnvState,
    params: EnvParams,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
) -> EnvState:
    """Deploy a dense 3x3 OpenXcom Smoke Grenade cloud (density 15 -> blocks LoS > 4 tiles)."""
    h, w = state.terrain.shape
    rng, k_scat = jax.random.split(state.rng)
    t_team = state.unit_team[thrower_idx]
    tu_cost = get_grenade_tu_cost(state.unit_max_tu[thrower_idx], params)
    if params.enable_oxce_sneak_and_rf_threshold or params.enable_exact_throw_facing_and_blast_cleanup:
        d_th_sm = jnp.sqrt(jnp.sum((target_pos - state.unit_pos[thrower_idx]).astype(jnp.float32) ** 2))
        bw_sm = state.unit_body_wounds[thrower_idx] if state.unit_body_wounds is not None else None
        eff_th_sm = get_throwing_accuracy_exact(
            state.unit_throwing[thrower_idx], state.unit_hp[thrower_idx], state.unit_max_hp[thrower_idx],
            bw_sm, d_th_sm, enable_dropoff=True, exact_oxc_mod=params.enable_exact_throw_facing_and_blast_cleanup,
        )
    else:
        eff_th_sm = state.unit_throwing[thrower_idx]
    land_pos = scatter_throw_target(
        k_scat, state.terrain, state.unit_pos[thrower_idx], target_pos,
        eff_th_sm, params.enable_throw_scatter,
        block_walls=params.enable_throw_arc_block,
    )

    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]
    in_cloud = (jnp.abs(ys - land_pos[0]) <= SMOKE_CLOUD_RADIUS) & (jnp.abs(xs - land_pos[1]) <= SMOKE_CLOUD_RADIUS)
    if params.enable_exact_xcom1_rules_and_cqc:
        # OpenXcom TileEngine.cpp:1363-1367: DT_SMOKE sets RNG(7, 15) density on non-wall tiles with smoke < 10 & extinguishes fire!
        rng, k_smk = jax.random.split(rng)
        smk_roll = jax.random.randint(k_smk, (h, w), 7, 16).astype(jnp.uint8)
        can_smk = in_cloud & (state.smoke < jnp.uint8(10)) & (state.terrain != TILE_FULL_WALL)
        new_smoke = jnp.where(can_smk, smk_roll, state.smoke)
        new_fire = jnp.where(can_smk, jnp.uint8(0), state.fire) if params.enable_exact_fire_smoke else state.fire
    else:
        new_smoke = jnp.where(in_cloud, jnp.uint8(SMOKE_INITIAL_DENSITY), state.smoke)
        # OpenXcom TileEngine.cpp:1361-1368: smoke cloud extinguishes fire!
        new_fire = jnp.where(in_cloud, jnp.uint8(0), state.fire) if params.enable_exact_fire_smoke else state.fire

    stats = state.stats.replace(
        smoke_grenades_thrown=add_at(state.stats.smoke_grenades_thrown, t_team, 1),
    )
    sm_updates = dict(
        rng=rng,
        smoke=new_smoke,
        fire=new_fire,
        unit_tu=set_at(state.unit_tu, thrower_idx, jnp.maximum(0, state.unit_tu[thrower_idx] - tu_cost)),
        unit_smoke_grenades=set_at(
            state.unit_smoke_grenades, thrower_idx,
            jnp.maximum(0, state.unit_smoke_grenades[thrower_idx] - 1),
        ),
        stats=stats,
    )
    if params.enable_exact_throw_facing_and_blast_cleanup:
        tp_sm = state.unit_pos[thrower_idx]
        dy_sm, dx_sm = target_pos[0] - tp_sm[0], target_pos[1] - tp_sm[1]
        nf_sm = jnp.where((dy_sm != 0) | (dx_sm != 0), direction_from_delta(dy_sm, dx_sm), state.unit_facing[thrower_idx])
        sm_updates["unit_facing"] = set_at(state.unit_facing, thrower_idx, nf_sm)
    return state.replace(**sm_updates)


def resolve_electro_flare(
    state: EnvState,
    params: EnvParams,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
) -> EnvState:
    """Throw an Electro-Flare (STR_ELECTRO_FLARE, power=15) illuminating dark tiles (TileEngine::addLight)."""
    h, w = state.terrain.shape
    rng, k_scat = jax.random.split(state.rng)
    t_team = state.unit_team[thrower_idx]
    tu_cost = get_action_tu_cost(state.unit_max_tu[thrower_idx], jnp.int32(GRENADE_THROW_TU_PCT))
    flare_power = jnp.int32(params.rules.flare_power)
    if params.enable_oxce_sneak_and_rf_threshold or params.enable_exact_throw_facing_and_blast_cleanup:
        d_th_fl = jnp.sqrt(jnp.sum((target_pos - state.unit_pos[thrower_idx]).astype(jnp.float32) ** 2))
        bw_fl = state.unit_body_wounds[thrower_idx] if state.unit_body_wounds is not None else None
        eff_th_fl = get_throwing_accuracy_exact(
            state.unit_throwing[thrower_idx], state.unit_hp[thrower_idx], state.unit_max_hp[thrower_idx],
            bw_fl, d_th_fl, enable_dropoff=True, exact_oxc_mod=params.enable_exact_throw_facing_and_blast_cleanup,
        )
    else:
        eff_th_fl = state.unit_throwing[thrower_idx]
    land_pos = scatter_throw_target(
        k_scat, state.terrain, state.unit_pos[thrower_idx], target_pos,
        eff_th_fl, params.enable_throw_scatter,
        block_walls=params.enable_throw_arc_block,
    )

    dy2 = (jnp.arange(h, dtype=jnp.int32)[:, None] - land_pos[0]) ** 2
    dx2 = (jnp.arange(w, dtype=jnp.int32)[None, :] - land_pos[1]) ** 2
    dist = jnp.round(jnp.sqrt((dy2 + dx2).astype(jnp.float32))).astype(jnp.int32)
    flare_light = jnp.maximum(jnp.int32(0), flare_power - dist).astype(jnp.int16)
    new_light = jnp.maximum(state.light_map, flare_light)

    stats = state.stats.replace(
        flares_thrown=add_at(state.stats.flares_thrown, t_team, 1),
    )
    fl_updates = dict(
        rng=rng,
        light_map=new_light,
        unit_tu=set_at(state.unit_tu, thrower_idx, jnp.maximum(0, state.unit_tu[thrower_idx] - tu_cost)),
        unit_flares=set_at(state.unit_flares, thrower_idx, jnp.maximum(0, state.unit_flares[thrower_idx] - 1)),
        stats=stats,
    )
    if params.enable_exact_throw_facing_and_blast_cleanup:
        tp_fl = state.unit_pos[thrower_idx]
        dy_fl, dx_fl = target_pos[0] - tp_fl[0], target_pos[1] - tp_fl[1]
        nf_fl = jnp.where((dy_fl != 0) | (dx_fl != 0), direction_from_delta(dy_fl, dx_fl), state.unit_facing[thrower_idx])
        fl_updates["unit_facing"] = set_at(state.unit_facing, thrower_idx, nf_fl)
    return state.replace(**fl_updates)


def resolve_proximity_mine_throw(
    state: EnvState,
    params: EnvParams,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
) -> EnvState:
    """Arm and place a STR_PROXIMITY_GRENADE (power=70, DT_HE) at target_pos (BattlescapeGame.cpp#L2134)."""
    t_team = state.unit_team[thrower_idx]
    tu_cost = get_grenade_tu_cost(state.unit_max_tu[thrower_idx], params)
    rng_pm = state.rng
    land_pm = target_pos
    if params.enable_exact_throw_facing_and_blast_cleanup:
        # SupSuper ProjectileFlyBState.cpp:317-325: thrown proximity mines also scatter with throwing accuracy!
        rng_pm, k_pm_scat = jax.random.split(state.rng)
        d_th_pm = jnp.sqrt(jnp.sum((target_pos - state.unit_pos[thrower_idx]).astype(jnp.float32) ** 2))
        bw_pm = state.unit_body_wounds[thrower_idx] if state.unit_body_wounds is not None else None
        eff_th_pm = get_throwing_accuracy_exact(
            state.unit_throwing[thrower_idx], state.unit_hp[thrower_idx], state.unit_max_hp[thrower_idx],
            bw_pm, d_th_pm, enable_dropoff=True, exact_oxc_mod=True,
        )
        land_pm = scatter_throw_target(
            k_pm_scat, state.terrain, state.unit_pos[thrower_idx], target_pos,
            eff_th_pm, params.enable_throw_scatter,
            block_walls=params.enable_throw_arc_block,
        )
    new_prox = set_at(state.prox_mine, (land_pm[0], land_pm[1]), t_team.astype(jnp.int8))
    stats = state.stats.replace(
        prox_mines_placed=add_at(state.stats.prox_mines_placed, t_team, 1),
    )
    pm_updates = dict(
        rng=rng_pm,
        prox_mine=new_prox,
        unit_tu=set_at(state.unit_tu, thrower_idx, jnp.maximum(0, state.unit_tu[thrower_idx] - tu_cost)),
        unit_prox_mines=set_at(
            state.unit_prox_mines, thrower_idx,
            jnp.maximum(0, state.unit_prox_mines[thrower_idx] - 1),
        ),
        stats=stats,
    )
    if params.enable_exact_throw_facing_and_blast_cleanup:
        tp_pm = state.unit_pos[thrower_idx]
        dy_pm, dx_pm = target_pos[0] - tp_pm[0], target_pos[1] - tp_pm[1]
        nf_pm = jnp.where((dy_pm != 0) | (dx_pm != 0), direction_from_delta(dy_pm, dx_pm), state.unit_facing[thrower_idx])
        pm_updates["unit_facing"] = set_at(state.unit_facing, thrower_idx, nf_pm)
    return state.replace(**pm_updates)


def resolve_throw_unified(
    state: EnvState,
    params: EnvParams,
    thrower_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
    throw_kind: jnp.ndarray,
    fuse_turns: jnp.ndarray | None = None,
    act: jnp.ndarray | bool = True,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Bit-exact unified 2D throw resolver for HE (0), SMOKE (1), FLARE (2), and PROX (3).

    Returns (new_state, enemy_dmg, enemy_kills, self_dmg, self_kills).
    """
    h, w = state.terrain.shape
    tk = jnp.asarray(throw_kind, dtype=jnp.int32)
    is_he = tk == jnp.int32(THROW_ITEM_HE)
    is_smoke = tk == jnp.int32(THROW_ITEM_SMOKE)
    is_flare = tk == jnp.int32(THROW_ITEM_FLARE)
    is_prox = tk == jnp.int32(THROW_ITEM_PROX)

    rng1, k_scat = jax.random.split(state.rng)
    t_team = state.unit_team[thrower_idx]
    t_pos = state.unit_pos[thrower_idx]
    throw_only_tu = get_action_tu_cost(state.unit_max_tu[thrower_idx], jnp.int32(GRENADE_THROW_TU_PCT))
    gren_tu = get_grenade_tu_cost(state.unit_max_tu[thrower_idx], params)

    _has_pg_flag = params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation
    pre_primed = (
        (state.unit_primed_grenade[thrower_idx] >= 0)
        if (_has_pg_flag and state.unit_primed_grenade is not None)
        else jnp.bool_(False)
    )
    pre_fuse = (
        jnp.maximum(jnp.int8(0), state.unit_primed_grenade[thrower_idx])
        if (_has_pg_flag and state.unit_primed_grenade is not None)
        else jnp.int8(0)
    )
    if fuse_turns is not None:
        eff_fuse = jnp.where(pre_primed, pre_fuse, jnp.clip(jnp.asarray(fuse_turns, dtype=jnp.int32), 0, 23).astype(jnp.int8))
        has_explicit_fuse = jnp.asarray(fuse_turns, dtype=jnp.int32) > 0
    else:
        eff_fuse = pre_fuse
        has_explicit_fuse = jnp.bool_(False)
    use_fuse_delay = jnp.asarray(params.enable_fuse_delay, dtype=jnp.bool_) | (pre_primed & (pre_fuse > 0)) | has_explicit_fuse

    tu_cost = jnp.where(is_flare | (is_he & pre_primed), throw_only_tu, gren_tu)

    if params.enable_oxce_sneak_and_rf_threshold or params.enable_exact_throw_facing_and_blast_cleanup:
        d_th = jnp.sqrt(jnp.sum((target_pos - t_pos).astype(jnp.float32) ** 2))
        bw_th = state.unit_body_wounds[thrower_idx] if state.unit_body_wounds is not None else None
        eff_th_acc = get_throwing_accuracy_exact(
            state.unit_throwing[thrower_idx], state.unit_hp[thrower_idx], state.unit_max_hp[thrower_idx],
            bw_th, d_th, enable_dropoff=True, exact_oxc_mod=params.enable_exact_throw_facing_and_blast_cleanup,
        )
    else:
        eff_th_acc = state.unit_throwing[thrower_idx]

    land_scat = scatter_throw_target(
        k_scat, state.terrain, t_pos, target_pos,
        eff_th_acc, params.enable_throw_scatter,
        block_walls=params.enable_throw_arc_block,
    )
    if params.enable_exact_throw_facing_and_blast_cleanup:
        rng_base = rng1
        land_pos = land_scat
    else:
        rng_base = jnp.where(is_prox, state.rng, rng1)
        land_pos = jnp.where(is_prox, target_pos, land_scat)

    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")

    in_cloud = (jnp.abs(ys - land_pos[0]) <= SMOKE_CLOUD_RADIUS) & (jnp.abs(xs - land_pos[1]) <= SMOKE_CLOUD_RADIUS)
    if params.enable_exact_xcom1_rules_and_cqc:
        rng_smk, k_smk = jax.random.split(rng1)
        smk_roll = jax.random.randint(k_smk, (h, w), 7, 16).astype(jnp.uint8)
        can_smk = is_smoke & in_cloud & (state.smoke < jnp.uint8(10)) & (state.terrain != TILE_FULL_WALL)
        new_smoke = jnp.where(can_smk, smk_roll, state.smoke)
        new_fire = jnp.where(can_smk, jnp.uint8(0), state.fire) if params.enable_exact_fire_smoke else state.fire
        rng_post = jnp.where(is_smoke, rng_smk, rng_base)
    else:
        smk_mask = is_smoke & in_cloud
        new_smoke = jnp.where(smk_mask, jnp.uint8(SMOKE_INITIAL_DENSITY), state.smoke)
        new_fire = jnp.where(smk_mask, jnp.uint8(0), state.fire) if params.enable_exact_fire_smoke else state.fire
        rng_post = rng_base

    flare_power = jnp.int32(params.rules.flare_power)
    fl_dist = jnp.round(jnp.sqrt(((ys - land_pos[0]) ** 2 + (xs - land_pos[1]) ** 2).astype(jnp.float32))).astype(jnp.int32)
    flare_light = jnp.maximum(jnp.int32(0), flare_power - fl_dist).astype(jnp.int16)
    new_light = jnp.where(is_flare, jnp.maximum(state.light_map, flare_light), state.light_map)

    new_prox = jnp.where(
        is_prox,
        set_at(state.prox_mine, (land_pos[0], land_pos[1]), t_team.astype(jnp.int8)),
        state.prox_mine,
    )

    prime_on_ground = is_he & use_fuse_delay
    new_gt = jnp.where(
        prime_on_ground,
        set_at(state.ground_grenade_timer, (land_pos[0], land_pos[1]), eff_fuse),
        state.ground_grenade_timer,
    )
    new_go = jnp.where(
        prime_on_ground,
        set_at(state.ground_grenade_owner, (land_pos[0], land_pos[1]), t_team.astype(jnp.int8)),
        state.ground_grenade_owner,
    )

    stats = state.stats.replace(
        he_grenades_thrown=add_at(state.stats.he_grenades_thrown, t_team, is_he.astype(jnp.int32)),
        smoke_grenades_thrown=add_at(state.stats.smoke_grenades_thrown, t_team, is_smoke.astype(jnp.int32)),
        flares_thrown=add_at(state.stats.flares_thrown, t_team, is_flare.astype(jnp.int32)),
        prox_mines_placed=add_at(state.stats.prox_mines_placed, t_team, is_prox.astype(jnp.int32)),
    )

    base_updates = dict(
        rng=rng_post,
        smoke=new_smoke,
        fire=new_fire,
        light_map=new_light,
        prox_mine=new_prox,
        ground_grenade_timer=new_gt,
        ground_grenade_owner=new_go,
        unit_tu=set_at(state.unit_tu, thrower_idx, jnp.maximum(0, state.unit_tu[thrower_idx] - tu_cost)),
        unit_he_grenades=set_at(
            state.unit_he_grenades, thrower_idx,
            jnp.where(is_he, jnp.maximum(0, state.unit_he_grenades[thrower_idx] - 1), state.unit_he_grenades[thrower_idx]),
        ),
        unit_smoke_grenades=set_at(
            state.unit_smoke_grenades, thrower_idx,
            jnp.where(is_smoke, jnp.maximum(0, state.unit_smoke_grenades[thrower_idx] - 1), state.unit_smoke_grenades[thrower_idx]),
        ),
        unit_flares=set_at(
            state.unit_flares, thrower_idx,
            jnp.where(is_flare, jnp.maximum(0, state.unit_flares[thrower_idx] - 1), state.unit_flares[thrower_idx]),
        ),
        unit_prox_mines=set_at(
            state.unit_prox_mines, thrower_idx,
            jnp.where(is_prox, jnp.maximum(0, state.unit_prox_mines[thrower_idx] - 1), state.unit_prox_mines[thrower_idx]),
        ),
        stats=stats,
    )
    if params.enable_exact_throw_facing_and_blast_cleanup:
        dy_th, dx_th = target_pos[0] - t_pos[0], target_pos[1] - t_pos[1]
        nf_th = jnp.where((dy_th != 0) | (dx_th != 0), direction_from_delta(dy_th, dx_th), state.unit_facing[thrower_idx])
        base_updates["unit_facing"] = set_at(state.unit_facing, thrower_idx, nf_th)
    if _has_pg_flag and state.unit_primed_grenade is not None:
        base_updates["unit_primed_grenade"] = set_at(
            state.unit_primed_grenade,
            thrower_idx,
            jnp.where(is_he, jnp.int8(-1), state.unit_primed_grenade[thrower_idx]),
        )
        if state.unit_offhand_occupied is not None:
            still_carry = (state.unit_carrying_body[thrower_idx] >= 0) if state.unit_carrying_body is not None else jnp.bool_(False)
            base_updates["unit_offhand_occupied"] = set_at(
                state.unit_offhand_occupied,
                thrower_idx,
                jnp.where(is_he & pre_primed & (~still_carry), jnp.bool_(False), state.unit_offhand_occupied[thrower_idx]),
            )

    s_base = state.replace(**base_updates)
    z0 = jnp.int32(0)
    if isinstance(params.enable_fuse_delay, bool) and params.enable_fuse_delay:
        return (s_base, z0, z0, z0, z0)
    return gcond(
        jnp.asarray(act, dtype=jnp.bool_) & is_he & (~use_fuse_delay),
        lambda st: _detonate_he_at(st, params, t_team, land_pos),
        lambda st: (st, z0, z0, z0, z0),
        s_base,
    )


def check_proximity_mine_trigger(
    state: EnvState,
    params: EnvParams,
    mover_idx: jnp.ndarray,
    act=True,
    force_ground: bool | jnp.ndarray = False,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """Exact OpenXcom BattlescapeGame::checkForProximityGrenades:
    Detonates any armed proximity mine in the 3x3 neighborhood of mover_idx!
    Returns (new_state, dmg_to_mover_team, kills_to_mover_team).
    """
    h, w = state.terrain.shape
    pos = state.unit_pos[mover_idx]
    mover_team = state.unit_team[mover_idx]

    # Check only the 4x4 (16-tile) or 3x3 (9-tile) neighborhood in row-major order (exact tie-break with full grid).
    if params.enable_large_unit_footprint:
        _dy = jnp.array([-1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=jnp.int32)
        _dx = jnp.array([-1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2], dtype=jnp.int32)
        _is_sm = (_dy <= 1) & (_dx <= 1)
        win_ok = jnp.where(state.unit_is_large[mover_idx], jnp.ones((16,), dtype=jnp.bool_), _is_sm)
    else:
        _dy = jnp.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=jnp.int32)
        _dx = jnp.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=jnp.int32)
        win_ok = jnp.ones((9,), dtype=jnp.bool_)
    ny_w = pos[0] + _dy
    nx_w = pos[1] + _dx
    inb_w = (ny_w >= 0) & (ny_w < h) & (nx_w >= 0) & (nx_w < w)
    cy_w = jnp.clip(ny_w, 0, h - 1)
    cx_w = jnp.clip(nx_w, 0, w - 1)
    cand_w = win_ok & inb_w & (state.prox_mine[cy_w, cx_w] >= 0)
    # Exact OpenXcom BattlescapeGame.cpp:2134-2169: on single-floor ground (Z=0), even flying-capable species trigger proximity mines!
    if params.enable_exact_zombify_psi_and_blast:
        is_flying_pm = jnp.bool_(False)
    else:
        is_flying_pm = state.unit_is_flying[mover_idx] & (~jnp.asarray(force_ground, dtype=jnp.bool_))
    triggered = params.enable_proximity_mines & state.unit_alive[mover_idx] & (~is_flying_pm) & jnp.any(cand_w)

    def _detonate(st: EnvState):
        best_k = jnp.argmax(cand_w)
        my = cy_w[best_k]
        mx = cx_w[best_k]
        mine_owner = st.prox_mine[my, mx].astype(jnp.int32)
        new_prox_mine = set_at(st.prox_mine, (my, mx), jnp.int8(-1))

        rng, k_u, k_t = jax.random.split(st.rng, 3)
        power = jnp.float32(params.rules.prox_grenade_power)

        ys = jnp.arange(h, dtype=jnp.int32)[:, None]
        xs = jnp.arange(w, dtype=jnp.int32)[None, :]
        dist = jnp.sqrt(((ys - my) ** 2 + (xs - mx) ** 2).astype(jnp.float32))
        mine_pos = jnp.array([my, mx], dtype=jnp.int32)
        terr_roll_m = jax.random.uniform(k_t, (h, w), minval=0.5, maxval=1.5)
        if params.enable_exact_zombify_psi_and_blast:
            eff_rad_pm = jnp.float32(5.0)
            in_blast = dist <= eff_rad_pm
            _pm_max_r = max(0, int(math.ceil(float(params.rules.prox_grenade_power) / 10.0)) - 1)
            terr_eff_m = compute_linear_blast_map(
                st.terrain, mine_pos, power, dist,
                wall_block=params.enable_wall_blast_block, max_radius=_pm_max_r,
            )
            unit_eff_m = terr_eff_m
            falloff = jnp.maximum(0.0, 1.0 - 10.0 * dist / jnp.maximum(power, 1.0))
            terr_dmg = jnp.where(in_blast, (terr_eff_m * terr_roll_m).astype(jnp.int32), 0)
        else:
            eff_rad_pm = jnp.float32(float(HE_BLAST_RADIUS) + 0.1)
            in_blast = dist <= eff_rad_pm
            falloff = jnp.maximum(0.0, 1.0 - 0.32 * dist)
            if params.enable_wall_blast_block:
                terr_eff_m = compute_blast_attenuation_map(st.terrain, mine_pos, power, dist, falloff_rate=0.32)
                unit_eff_m = compute_blast_attenuation_map(st.terrain, mine_pos, power, dist, falloff_rate=0.30)
                terr_dmg = jnp.where(in_blast, (terr_eff_m * terr_roll_m).astype(jnp.int32), 0)
            else:
                unit_eff_m = None
                terr_dmg = jnp.where(in_blast, (power * falloff * terr_roll_m).astype(jnp.int32), 0)
        use_edges_m = params.enable_edge_walls and st.edge_w is not None
        if use_edges_m:
            # edge walls: HE_Block per crossed W/N wall part + TileEngine::detonate on the parts (TileEngine.cpp:1430,1491)
            t_base_m = terr_eff_m if (params.enable_exact_zombify_psi_and_blast or params.enable_wall_blast_block) else (power * falloff)
            u_base_m = unit_eff_m if unit_eff_m is not None else jnp.where(in_blast, power * jnp.maximum(0.0, 1.0 - 0.30 * dist), jnp.float32(0.0))
            terr_eff_m, unit_eff_m, ew_m, en_m, nd_m = _EW.blast_with_edges(st.edge_w, st.edge_n, mine_pos, t_base_m, u_base_m, in_blast)
            terr_dmg = jnp.where(in_blast, (terr_eff_m * terr_roll_m).astype(jnp.int32), 0)
        is_wall = st.terrain == TILE_FULL_WALL
        is_cov = st.terrain == TILE_HALF_COVER
        is_door = st.terrain == TILE_DOOR_CLOSED
        dest = is_wall | is_cov | is_door
        if params.enable_exact_terrain_armor:
            t_pow_m = terr_eff_m if (params.enable_wall_blast_block or use_edges_m) else (power * falloff)
            broken = dest & in_blast & (t_pow_m >= 2.0 * st.terrain_hp.astype(jnp.float32))
            new_thp = jnp.where(broken, jnp.int32(0), st.terrain_hp.astype(jnp.int32))
        else:
            new_thp = st.terrain_hp.astype(jnp.int32) - jnp.where(dest, terr_dmg, 0)
            broken = dest & (new_thp <= 0)
        new_terrain = jnp.where(broken, jnp.where(is_wall, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)), st.terrain)
        new_terrain_hp = jnp.where(broken, jnp.where(is_wall, jnp.int16(25), jnp.int16(0)), jnp.maximum(0, new_thp).astype(jnp.int16))

        n_u = st.unit_alive.shape[0]
        mine_pos = jnp.array([my, mx], dtype=jnp.int32)
        mine_dmod = get_damage_modifier(params, st.unit_armor_id, jnp.int32(DT_HE)) if params.enable_exact_damage_types else jnp.ones((n_u,), dtype=jnp.float32)
        new_under_m = st.unit_under_armor
        new_arm_m = st.unit_armor
        if params.enable_large_unit_footprint:
            offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
            u_tiles = st.unit_pos[:, None, :] + offs[None, :, :]
            u_dist4 = jnp.sqrt(jnp.sum((u_tiles - mine_pos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
            tile_act = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | st.unit_is_large[:, None]
            u_in4 = st.unit_alive[:, None] & tile_act & (u_dist4 <= eff_rad_pm)
            if unit_eff_m is not None:
                cy4 = jnp.clip(u_tiles[:, :, 0], 0, h - 1)
                cx4 = jnp.clip(u_tiles[:, :, 1], 0, w - 1)
                eff_m4 = unit_eff_m[cy4, cx4]
                u_in4 = u_in4 & (eff_m4 > 0.0)
                raw_d4 = (eff_m4 * jax.random.uniform(k_u, (n_u, 4), minval=0.5, maxval=1.5) * mine_dmod[:, None]).astype(jnp.int32)
            else:
                raw_d4 = (power * jnp.maximum(0.0, 1.0 - 0.30 * u_dist4) * jax.random.uniform(k_u, (n_u, 4), minval=0.5, maxval=1.5) * mine_dmod[:, None]).astype(jnp.int32)
            if params.enable_under_armor:
                arm4, is_under4, sides4 = blast_armor_for_tiles(k_u, st, params, mine_pos, u_tiles)
                net_d4 = jnp.where(u_in4, jnp.maximum(0, raw_d4 - arm4), jnp.int32(0))
                wear4 = jnp.where(net_d4 > 0, (net_d4 // 10) + 1, jnp.int32(0))
                if new_under_m is not None:
                    new_under_m = jnp.maximum(0, new_under_m - jnp.sum(jnp.where(is_under4, wear4, jnp.int32(0)), axis=-1))
                lat_w = jnp.where(~is_under4, wear4, jnp.int32(0))
                s_vals = jnp.arange(4, dtype=jnp.int32)[None, None, :]
                new_arm_m = jnp.maximum(0, new_arm_m - jnp.sum(jnp.where(sides4[:, :, None] == s_vals, lat_w[:, :, None], jnp.int32(0)), axis=1))
            else:
                net_d4 = jnp.where(u_in4, jnp.maximum(0, raw_d4 - st.unit_armor[:, 1:2]), jnp.int32(0))
            net_d = jnp.sum(net_d4, axis=-1)
            u_in = jnp.any(u_in4, axis=-1)
        else:
            u_dist = jnp.sqrt(jnp.sum((st.unit_pos - mine_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            u_in = st.unit_alive & (u_dist <= eff_rad_pm)
            if unit_eff_m is not None:
                eff_mu = unit_eff_m[st.unit_pos[:, 0], st.unit_pos[:, 1]]
                u_in = u_in & (eff_mu > 0.0)
                raw_d = (eff_mu * jax.random.uniform(k_u, (n_u,), minval=0.5, maxval=1.5) * mine_dmod).astype(jnp.int32)
            else:
                raw_d = (power * jnp.maximum(0.0, 1.0 - 0.30 * u_dist) * jax.random.uniform(k_u, (n_u,), minval=0.5, maxval=1.5) * mine_dmod).astype(jnp.int32)
            if params.enable_under_armor:
                arm_u, is_under_u, sides_u = blast_armor_for_tiles(k_u, st, params, mine_pos, st.unit_pos)
                net_d = jnp.where(u_in, jnp.maximum(0, raw_d - arm_u), jnp.int32(0))
                wear_u = jnp.where(net_d > 0, (net_d // 10) + 1, jnp.int32(0))
                if new_under_m is not None:
                    new_under_m = jnp.maximum(0, new_under_m - jnp.where(is_under_u, wear_u, jnp.int32(0)))
                lat_w = jnp.where(~is_under_u, wear_u, jnp.int32(0))
                s_vals = jnp.arange(4, dtype=jnp.int32)[None, :]
                new_arm_m = jnp.maximum(0, new_arm_m - jnp.where(sides_u[:, None] == s_vals, lat_w[:, None], jnp.int32(0)))
            else:
                net_d = jnp.where(u_in, jnp.maximum(0, raw_d - st.unit_armor[:, 1]), jnp.int32(0))
        new_hp = jnp.maximum(0, st.unit_hp - net_d)
        killed = u_in & (new_hp <= 0)
        new_alive = st.unit_alive & (~killed)
        new_stun_m = st.unit_stun
        new_unconc_m = st.unit_unconscious
        if params.enable_exact_damage_types:
            k_cstun_m = jax.random.fold_in(k_u, 77)
            stun_mod_pm = get_damage_modifier(params, st.unit_armor_id, jnp.int32(DT_STUN))
            max_cs_m = jnp.maximum(jnp.int32(0), net_d // 4)
            roll_cs_m = jnp.floor(jax.random.uniform(k_cstun_m, (n_u,)) * (max_cs_m + 1).astype(jnp.float32)).astype(jnp.int32)
            c_stun_m = jnp.where(u_in & new_alive & (net_d > 0) & (stun_mod_pm > 0.0), roll_cs_m, jnp.int32(0))
            new_stun_m = st.unit_stun + c_stun_m
            ko_pm = new_alive & (new_stun_m >= new_hp)
            if params.enable_exact_unconscious:
                non_cap_pm = st.unit_is_large | (st.unit_species == SPECIES_ZOMBIE)
                new_hp = jnp.where(ko_pm & non_cap_pm, jnp.int32(0), new_hp)
                killed = killed | (ko_pm & non_cap_pm)
                ko_pm = ko_pm & (~non_cap_pm)
            new_alive = new_alive & (~ko_pm)
            new_unconc_m = jnp.where(jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & ko_pm, jnp.bool_(True), new_unconc_m)
            killed = killed | ko_pm
        if params.enable_exact_unconscious:
            # OpenXcom TileEngine.cpp:1346-1356: prox mine blast power > 20 kills uncarried unconscious bodies!
            if unit_eff_m is not None:
                unc_pm = unit_eff_m[st.unit_pos[:, 0], st.unit_pos[:, 1]]
            else:
                unc_dm = jnp.sqrt(jnp.sum((st.unit_pos - mine_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                unc_pm = jnp.where(unc_dm <= float(HE_BLAST_RADIUS) + 0.1, power * jnp.maximum(0.0, 1.0 - 0.30 * unc_dm), jnp.float32(0.0))
            carried_pm = get_carried_body_mask(st, params)
            unc_thr_pm = jnp.float32(26.0) if params.enable_exact_zombify_psi_and_blast else jnp.float32(20.0)
            unc_km = st.unit_unconscious & (~st.unit_alive) & (~carried_pm) & (unc_pm > unc_thr_pm)
            new_hp = jnp.where(unc_km, jnp.int32(0), new_hp)
            new_unconc_m = new_unconc_m & (~unc_km)

        if params.enable_large_unit_footprint:
            new_grid = clear_grid_footprint(st.unit_grid, st.unit_pos, st.unit_is_large, killed)
        else:
            new_grid = clear_grid_at(st.unit_grid, st.unit_pos, killed)

        mover_dmg = jnp.sum(jnp.where(st.unit_team == mover_team, net_d, 0)).astype(jnp.int32)
        mover_kills = jnp.sum(killed & (st.unit_team == mover_team)).astype(jnp.int32)
        owner_kills = jnp.sum(killed & (st.unit_team != mine_owner)).astype(jnp.int32)
        owner_dmg = jnp.sum(jnp.where(st.unit_team != mine_owner, net_d, 0)).astype(jnp.int32)

        civ_dist_m = jnp.sqrt(jnp.sum((st.civ_pos - mine_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        civ_k_m = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & st.civ_alive & (civ_dist_m <= eff_rad_pm)
        if unit_eff_m is not None:
            civ_k_m = civ_k_m & (unit_eff_m[st.civ_pos[:, 0], st.civ_pos[:, 1]] > 0.0)
        new_civ_alive_m = st.civ_alive & (~civ_k_m) if params.enable_exact_civilians else st.civ_alive
        n_civ_km = jnp.sum(civ_k_m).astype(jnp.int32) if params.enable_exact_civilians else jnp.int32(0)

        stats = st.stats.replace(
            prox_mine_triggers=add_at(st.stats.prox_mine_triggers, mine_owner, 1),
            grenade_kills=add_at(st.stats.grenade_kills, mine_owner, owner_kills),
            damage_dealt=add_at(st.stats.damage_dealt, mine_owner, owner_dmg),
            kills=add_at(st.stats.kills, mine_owner, owner_kills),
            cover_destroyed=add_at(st.stats.cover_destroyed, mine_owner, jnp.sum(broken).astype(jnp.int32) + (nd_m if use_edges_m else 0)),
            civilians_killed=add_at(st.stats.civilians_killed, mine_owner, n_civ_km),
        )
        pm_init_updates = dict(
            rng=rng,
            prox_mine=new_prox_mine,
            terrain=new_terrain,
            terrain_hp=new_terrain_hp,
            unit_grid=new_grid,
            unit_alive=new_alive,
            unit_unconscious=new_unconc_m,
            unit_hp=new_hp,
            unit_stun=new_stun_m,
            unit_armor=new_arm_m,
            unit_got_hit=st.unit_got_hit | (net_d > 0),
            unit_damaged_this_turn=(
                st.unit_damaged_this_turn | (net_d > 0)
                if (params.enable_exact_damage_types or params.enable_exact_accuracy or params.enable_exact_unconscious)
                else st.unit_damaged_this_turn
            ),
            civ_alive=new_civ_alive_m,
            stats=stats,
        )
        if use_edges_m:
            pm_init_updates["edge_w"] = ew_m
            pm_init_updates["edge_n"] = en_m
        if params.enable_under_armor and new_under_m is not None:
            pm_init_updates["unit_under_armor"] = new_under_m
        if params.enable_terrain_tu_costs and st.terrain_tu_cost is not None:
            rubble_pm = broken & (is_wall | is_cov)
            pm_init_updates["terrain_tu_cost"] = jnp.where(
                rubble_pm, jnp.maximum(st.terrain_tu_cost, jnp.uint8(6)), st.terrain_tu_cost
            )
        if params.enable_static_lamps_and_oxce_hand_detonation and st.static_light_map is not None:
            pm_init_updates["static_light_map"] = jnp.where(broken, jnp.uint8(0), st.static_light_map)
        _do_pm_ground_clear = (
            (params.enable_exact_unconscious and params.enable_ground_loot and st.ground_weapon_id is not None and st.ground_weapon_ammo is not None)
            or params.enable_exact_throw_facing_and_blast_cleanup
            or params.enable_exact_zombify_psi_and_blast
        )
        if _do_pm_ground_clear:
            pm_ep = unit_eff_m if unit_eff_m is not None else jnp.where(in_blast, power * jnp.maximum(0.0, 1.0 - 0.30 * dist), jnp.float32(0.0))
            dest_it_pm = in_blast & (pm_ep > 20.0)
            if (not params.enable_exact_zombify_psi_and_blast) and params.enable_exact_unconscious and params.enable_ground_loot and st.ground_weapon_id is not None and st.ground_weapon_ammo is not None:
                pm_init_updates["ground_weapon_id"] = jnp.where(dest_it_pm, jnp.int8(-1), st.ground_weapon_id)
                pm_init_updates["ground_weapon_ammo"] = jnp.where(dest_it_pm, jnp.int16(0), st.ground_weapon_ammo)

        st_out = st.replace(**pm_init_updates)
        st_out = apply_blast_wounds_and_morale(
            jax.random.fold_in(k_u, 91), st_out, params, net_d, u_in, new_alive
        )
        if _do_pm_ground_clear:
            if params.enable_exact_zombify_psi_and_blast:
                st_out = clear_blasted_ground_items(st_out, params, dest_it_pm, eff_power_map=jnp.where(in_blast, pm_ep, jnp.float32(0.0)))
            else:
                st_out = clear_blasted_ground_items(st_out, params, dest_it_pm)
        if params.enable_exact_zombification:
            st_out = hatch_dead_zombies(st_out, params, killed)
        if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic or params.enable_exact_civilians:
            morale_pm = st_out.unit_morale
            if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
                cas_pm = (killed & (new_hp <= 0)) if params.enable_exact_throw_facing_and_blast_cleanup else killed
                morale_pm = apply_casualty_morale(
                    morale_pm, st.unit_alive, st.unit_orig_team, st.unit_team,
                    st.unit_bravery, st.unit_is_large, params, cas_pm, killer_idx=None,
                    unit_rank=st.unit_rank,
                )
            if params.enable_exact_civilians:
                morale_pm = apply_civilian_kill_morale(
                    morale_pm, st_out.unit_alive, st.unit_orig_team, st.unit_team,
                    st.unit_bravery, st.unit_is_large, params, mine_owner, n_civ_km,
                    killer_idx=None, unit_rank=st.unit_rank,
                )
            st_out = st_out.replace(unit_morale=morale_pm)
        if params.enable_exact_terrain_armor and st_out.explosive_terrain is not None:
            st_out = trigger_chained_terrain_explosions(st_out, params, broken)
        return st_out, mover_dmg, mover_kills

    return compact_gwhen(triggered & jnp.asarray(act, dtype=jnp.bool_), lambda c: _detonate(c[0]), (state, jnp.int32(0), jnp.int32(0)))


def ignite_tiles_by_flammability(
    key: jnp.ndarray,
    fire: jnp.ndarray,
    tile_flammability: jnp.ndarray,
    tile_fuel: jnp.ndarray,
    power: jnp.ndarray | int,
    cand_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Exact OpenXcom Tile::ignite(int power) (Savegame/Tile.cpp:599-619):
    - If tile_flammability == 255 or tile_fuel == 0 -> fireproof (never ignites!).
    - Else chance = max(0, power - flammability // 10 + 15); if RNG(0..99) < chance -> fire = fuel + 1.
    """
    flam = tile_flammability.astype(jnp.int32)
    fuel = tile_fuel.astype(jnp.int32)
    p = jnp.maximum(jnp.int32(0), jnp.asarray(power, dtype=jnp.int32) - (flam // 10) + jnp.int32(15))
    roll = jax.random.randint(key, fire.shape, 0, 100)
    do_ign = cand_mask & (fire == 0) & (flam != 255) & (fuel > 0) & (roll < p)
    return jnp.where(do_ign, jnp.minimum(jnp.int32(255), fuel + jnp.int32(1)).astype(jnp.uint8), fire)


def update_fire_and_smoke(
    state: EnvState,
    params: EnvParams,
    is_new_round: jnp.ndarray | bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact OpenXcom TileEngine::checkForSmokeAndFire & SavedBattleGame.cpp:1380-1508.

    When enable_exact_fire_smoke=False (base parity):
      Decay smoke by 2, burn fire tiles (generate density-8 smoke, decrement fire, 15% adjacent spread).
    When enable_exact_fire_smoke=True:
      - Ticks once per full round (is_new_round=True), NOT every half-turn!
      - Smoke decays by -1/round and spreads into 4-neighbor non-wall/non-fire tiles (Tile.cpp:816-819).
      - Burning tiles do NOT overwrite their own tile with LOS-blocking smoke=8; they emit smoke into adjacent tiles.
      - Fire decrements -1 and spreads 15% to 4-neighbor non-wall tiles.
    Returns (new_rng, new_fire, new_smoke).
    """
    h, w = state.terrain.shape
    rng, k_spread = jax.random.split(state.rng)
    if params.enable_exact_fire_smoke:
        do_tick = jnp.asarray(is_new_round, dtype=jnp.bool_)
        any_fire_active = jnp.asarray(params.enable_fire, dtype=jnp.bool_) & jnp.any(state.fire > 0)
        need_fs = do_tick & (any_fire_active | jnp.any(state.smoke > 0))

        def _do_fs(fs_in):
            f_in, s_in = fs_in
            solid = (state.terrain == TILE_FULL_WALL) | (state.terrain == TILE_DOOR_CLOSED)
            has_fire = params.enable_fire & (f_in > 0)

            # 1. Fire decrement + 4-neighbor spread (SavedBattleGame.cpp:1387-1405)
            decayed_fire = jnp.maximum(0, f_in.astype(jnp.int32) - 1).astype(jnp.uint8)
            still_burning = has_fire & (decayed_fire > 0)
            pad_f = jnp.pad(still_burning, 1, constant_values=False)
            adj_fire = pad_f[:-2, 1:-1] | pad_f[2:, 1:-1] | pad_f[1:-1, :-2] | pad_f[1:-1, 2:]
            if params.enable_oxce_vision_and_flammability and state.tile_flammability is not None and state.tile_fuel is not None:
                # OpenXcom Tile.cpp:599-619: spread respects per-tile flammability/fuel (flam=255 is fireproof!)
                next_fire = jnp.where(
                    params.enable_fire,
                    ignite_tiles_by_flammability(
                        k_spread, decayed_fire, state.tile_flammability, state.tile_fuel,
                        jnp.int32(40), adj_fire & (~has_fire) & (~solid),
                    ),
                    f_in,
                )
            else:
                spread_f = adj_fire & (~has_fire) & (~solid) & (jax.random.uniform(k_spread, (h, w)) < 0.15)
                next_fire = jnp.where(params.enable_fire, jnp.where(spread_f, jnp.uint8(2), decayed_fire), f_in)

            # 2. Smoke -1/round decay + 4-neighbor spread + smoke emitted to neighbors of burning tiles
            #    (SavedBattleGame.cpp:1454-1495, Tile.cpp:816-819)
            smk_i = jnp.where(has_fire, jnp.int32(0), s_in.astype(jnp.int32))
            dec_smk = jnp.maximum(0, smk_i - 1)
            # Emit smoke from still-smoking tiles AND adjacent fire tiles (intensity 6 -> neighbor receives 4)
            emit_val = jnp.where(has_fire, jnp.int32(4), dec_smk)
            pad_s = jnp.pad(emit_val, 1, constant_values=0)
            pad_ok = jnp.pad((emit_val > 0) & (~solid), 1, constant_values=False)
            n_sum = (
                jnp.where(pad_ok[:-2, 1:-1], pad_s[:-2, 1:-1], 0)
                + jnp.where(pad_ok[2:, 1:-1], pad_s[2:, 1:-1], 0)
                + jnp.where(pad_ok[1:-1, :-2], pad_s[1:-1, :-2], 0)
                + jnp.where(pad_ok[1:-1, 2:], pad_s[1:-1, 2:], 0)
            )
            n_cnt = (
                pad_ok[:-2, 1:-1].astype(jnp.int32)
                + pad_ok[2:, 1:-1].astype(jnp.int32)
                + pad_ok[1:-1, :-2].astype(jnp.int32)
                + pad_ok[1:-1, 2:].astype(jnp.int32)
            )
            spread_smk = jnp.where(n_cnt > 0, jnp.clip((n_sum // jnp.maximum(n_cnt, 1)) - 1, 0, 15), jnp.int32(0))
            can_recv = (~solid) & (next_fire == 0) & (dec_smk == 0)
            next_smoke = jnp.where(next_fire > 0, jnp.int32(0), jnp.where(can_recv, spread_smk, dec_smk)).astype(jnp.uint8)
            return next_fire, next_smoke

        new_fire, new_smoke = gwhen(need_fs, _do_fs, (state.fire, state.smoke))
        return rng, new_fire, new_smoke

    decayed_smoke = jnp.maximum(0, state.smoke.astype(jnp.int32) - 2).astype(jnp.uint8)

    def _do_fire(_):
        has_fire = state.fire > 0
        # Burning tiles emit dense smoke (density 8) and decrement burn timer
        smoke_with_fire = jnp.where(has_fire, jnp.maximum(decayed_smoke, jnp.uint8(8)), decayed_smoke)
        decayed_fire = jnp.maximum(0, state.fire.astype(jnp.int32) - 1).astype(jnp.uint8)
        # 4-neighbor orthogonal fire spread (15% chance onto non-wall tiles)
        pad_f = jnp.pad(has_fire, 1, constant_values=False)
        adj_fire = pad_f[:-2, 1:-1] | pad_f[2:, 1:-1] | pad_f[1:-1, :-2] | pad_f[1:-1, 2:]
        spread = adj_fire & (~has_fire) & (state.terrain != TILE_FULL_WALL) & (jax.random.uniform(k_spread, (h, w)) < 0.15)
        next_fire = jnp.where(spread, jnp.uint8(2), decayed_fire)
        return next_fire, smoke_with_fire

    # Branch-free (identical to the per-game lax.cond, which vmap turns into a select anyway).
    burn = params.enable_fire & jnp.any(state.fire > 0)
    f_fire, f_smoke = _do_fire(None)
    new_fire = jnp.where(burn, f_fire, state.fire)
    new_smoke = jnp.where(burn, f_smoke, decayed_smoke)
    return rng, new_fire, new_smoke
