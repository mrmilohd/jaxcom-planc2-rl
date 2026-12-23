"""Pure-JAX procedural Skirmish arena generator with real LoS-blocking tactical structures.

Fixes the Turn-0 cross-map shootout issue caught by test_bots.py:
- Places staggered central LoS-blocking buildings/walls (with guaranteed flanking lanes & doorways)
  so opposing squads cannot simply shoot across the map from spawn on Turn 0!
- Adds flanking HALF_COVER sandbags/pillars on both sides to reward cover-taking, flanking,
  corner-clearing, Reaction Fire overwatch, and HE grenade wall breaching.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxcom.state import TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED


def generate_skirmish_map(
    key: jnp.ndarray,
    height: int,
    width: int,
    units_per_team: int,
    wall_density: float = 0.14,
    cover_density: float = 0.16,
    close_start_prob: float = 0.0,
    enable_doors: bool = False,
    enable_elevation: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate a procedural tactical Skirmish map with LoS-breaking bulkheads, doors, & optional 3D elevation."""
    k_b1, k_b2, k_cov, k_close, k_y0, k_y1, k_door = jax.random.split(key, 7)

    terrain = jnp.full((height, width), TILE_OPEN, dtype=jnp.uint8)
    ys = jnp.arange(height, dtype=jnp.int32)[:, None]
    xs = jnp.arange(width, dtype=jnp.int32)[None, :]

    # 1. Build 2 staggered central LoS-blocking wall bulkheads (breaks Turn-0 spawn-to-spawn LoS!)
    mid_x = width // 2
    shift1 = jax.random.randint(k_b1, (), -1, 2)  # -1, 0, +1
    shift2 = jax.random.randint(k_b2, (), -1, 2)
    door_y = jax.random.randint(k_door, (), 2, max(3, height - 2))
    bulkhead_x = jnp.clip(mid_x + shift1, 4, width - 5)
    door_mask = (xs == bulkhead_x) & ((ys == door_y) | (ys == jnp.minimum(height - 2, door_y + 1)))

    # Central bulkhead wall at mid_x + shift1 covering middle rows, with a 2-tile central doorway
    wall_center = (
        (xs == bulkhead_x)
        & (ys >= 1)
        & (ys <= height - 2)
        & (~door_mask)
    )
    # Two staggered wing walls strictly separated from wall_center (blocking Turn-0 diagonal LoS!)
    wing_top = (
        (xs == jnp.clip(mid_x - 3 + shift2, 2, 3))
        & (ys >= 1)
        & (ys <= height // 3 + 1)
    )
    wing_bot = (
        (xs == jnp.clip(mid_x + 3 - shift2, width - 4, width - 3))
        & (ys >= height - 2 - height // 3)
        & (ys <= height - 2)
    )

    terrain = jnp.where(wall_center | wing_top | wing_bot, jnp.uint8(TILE_FULL_WALL), terrain)
    # Stage 3: optional closed interactive bulkhead doors in the 2-tile central doorway!
    terrain = jnp.where(enable_doors & door_mask, jnp.uint8(TILE_DOOR_CLOSED), terrain)

    # 2. Scatter tactical HALF_COVER sandbags/crates in interior combat zone (x in [2..W-3])
    tactical_zone = (xs >= 2) & (xs <= width - 3) & (ys >= 1) & (ys <= height - 2)
    cov_noise = jax.random.uniform(k_cov, (height, width))
    is_cover = tactical_zone & (terrain == TILE_OPEN) & (cov_noise < cover_density)
    terrain = jnp.where(is_cover, jnp.uint8(TILE_HALF_COVER), terrain)

    # Guarantee North (y=0) and South (y=H-1) flanking lanes are ALWAYS passable (no sealed maps!)
    flank_lanes = (ys == 0) | (ys == height - 1)
    terrain = jnp.where(flank_lanes, jnp.uint8(TILE_OPEN), terrain)

    # 3. Choose spawn columns: standard flanks (x=0 vs x=W-2 so 2x2 large units stay strictly in-bounds!) OR DAGS closer contact
    use_close = jax.random.uniform(k_close) < close_start_prob
    x0 = jnp.where(use_close, jnp.maximum(2, width // 4), jnp.int32(0))
    x1 = jnp.where(use_close, jnp.minimum(width - 3, width - 1 - width // 4), jnp.int32(max(1, width - 2)))

    # Keep spawns grouped cleanly in interior rows (1..H-2) behind the staggered bulkheads
    valid_rows = jnp.arange(1, height - 1, dtype=jnp.int32)
    perm0 = jax.random.permutation(k_y0, valid_rows)[:units_per_team]
    perm1 = jax.random.permutation(k_y1, valid_rows)[:units_per_team]

    team0_spawns = jnp.stack([perm0, jnp.full((units_per_team,), x0, dtype=jnp.int32)], axis=-1)
    team1_spawns = jnp.stack([perm1, jnp.full((units_per_team,), x1, dtype=jnp.int32)], axis=-1)

    # Guarantee spawn tiles and immediate exit tile are open (1 vectorized scatter instead of 4)
    clr_y = jnp.concatenate([team0_spawns[:, 0], team1_spawns[:, 0], team0_spawns[:, 0], team1_spawns[:, 0]])
    clr_x = jnp.concatenate([
        team0_spawns[:, 1],
        team1_spawns[:, 1],
        jnp.minimum(width - 1, team0_spawns[:, 1] + 1),
        jnp.maximum(0, team1_spawns[:, 1] - 1),
    ])
    terrain = terrain.at[clr_y, clr_x].set(jnp.uint8(TILE_OPEN))

    # Stage 4: Optional 3D multi-level elevation (2nd-story flanking balconies / rooftops at elev=1)
    # Placed on open interior high-ground flanks so squads fight for vertical sightline dominance!
    elev_mask = (
        jnp.asarray(enable_elevation, dtype=jnp.bool_)
        & (terrain == TILE_OPEN)
        & ((ys == 0) | (ys == height - 1))
        & (xs >= 3)
        & (xs <= width - 4)
    )
    terrain_elev = jnp.where(elev_mask, jnp.int8(1), jnp.int8(0))

    return terrain, terrain_elev, team0_spawns, team1_spawns


def generate_random_ufo_map(
    key: jnp.ndarray,
    height: int,
    width: int,
    enable_doors: bool = True,
    enable_elevation: bool = True,
    return_hull: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pure-JAX OpenXcom-style randomized UFO Crash Site (random UFO position, door sides, barns, & cover!)."""
    k_cy, k_cx, k_d, k_b1, k_b2, k_cov = jax.random.split(key, 6)
    ys = jnp.arange(height, dtype=jnp.int32)[:, None]
    xs = jnp.arange(width, dtype=jnp.int32)[None, :]
    terrain = jnp.full((height, width), TILE_OPEN, dtype=jnp.uint8)
    elev = jnp.zeros((height, width), dtype=jnp.int8)

    # Randomized UFO crash center & hull radii
    ry = max(2, min(6, height // 5))
    rx = max(2, min(6, width // 5))
    cy = jax.random.randint(k_cy, (), ry + 2, max(ry + 3, height - ry - 2))
    cx = jax.random.randint(k_cx, (), rx + 3, max(rx + 4, width - rx - 3))

    in_ufo = (jnp.abs(ys - cy) <= ry) & (jnp.abs(xs - cx) <= rx)
    ufo_border = in_ufo & ((jnp.abs(ys - cy) == ry) | (jnp.abs(xs - cx) == rx))
    ufo_inner = in_ufo & (~ufo_border)

    # Randomize door offsets along W/E/N/S UFO bulkheads (2-tile double sliding doors on >=14x14 so 2x2 units fit!)
    d_off = jax.random.randint(k_d, (4,), -max(1, ry - 2), max(2, ry - 1))
    dw_y = jnp.clip(cy + d_off[0], cy - ry + 1, jnp.maximum(cy - ry + 1, cy + ry - 2))
    de_y = jnp.clip(cy + d_off[1], cy - ry + 1, jnp.maximum(cy - ry + 1, cy + ry - 2))
    dn_x = jnp.clip(cx + d_off[2], cx - rx + 1, jnp.maximum(cx - rx + 1, cx + rx - 2))
    ds_x = jnp.clip(cx + d_off[3], cx - rx + 1, jnp.maximum(cx - rx + 1, cx + rx - 2))
    wide_d = height >= 14 and width >= 14
    door_w = (xs == cx - rx) & ((ys == dw_y) | (wide_d & (ys == dw_y + 1)))
    door_e = (xs == cx + rx) & ((ys == de_y) | (wide_d & (ys == de_y + 1)))
    door_n = (ys == cy - ry) & ((xs == dn_x) | (wide_d & (xs == dn_x + 1)))
    door_s = (ys == cy + ry) & ((xs == ds_x) | (wide_d & (xs == ds_x + 1)))
    ufo_doors = door_w | door_e | ((height >= 16) & (door_n | door_s))

    door_tile = jnp.where(jnp.asarray(enable_doors, dtype=jnp.bool_), jnp.uint8(TILE_DOOR_CLOSED), jnp.uint8(TILE_OPEN))
    terrain = jnp.where(ufo_border, jnp.uint8(TILE_FULL_WALL), terrain)
    terrain = jnp.where(ufo_doors, door_tile, terrain)
    elev = jnp.where(jnp.asarray(enable_elevation, dtype=jnp.bool_) & ufo_inner, jnp.int8(1), elev)

    # Random secondary outbuilding / barn block outside UFO (especially rich on >=16x16 maps!)
    if height >= 14 and width >= 14:
        b_cy = jax.random.randint(k_b1, (), 3, height - 3)
        b_cx = jax.random.randint(k_b2, (), 4, width - 4)
        in_barn = (jnp.abs(ys - b_cy) <= 2) & (jnp.abs(xs - b_cx) <= 2) & (~in_ufo)
        barn_wall = in_barn & ((jnp.abs(ys - b_cy) == 2) | (jnp.abs(xs - b_cx) == 2))
        barn_door = ((ys == b_cy) | (ys == b_cy + 1)) & ((xs == b_cx - 2) | (xs == b_cx + 2)) & (~in_ufo)
        terrain = jnp.where(barn_wall, jnp.uint8(TILE_FULL_WALL), terrain)
        terrain = jnp.where(barn_door, door_tile, terrain)
        elev = jnp.where(jnp.asarray(enable_elevation, dtype=jnp.bool_) & in_barn & (~barn_wall), jnp.int8(1), elev)

    # Randomized hedges, rocks, and crater cover outside hull
    interior = (xs >= 2) & (xs <= width - 3) & (ys >= 1) & (ys <= height - 2)
    cov_r = jax.random.uniform(k_cov, (height, width))
    terrain = jnp.where(interior & (terrain == TILE_OPEN) & (~in_ufo) & (cov_r < 0.14), jnp.uint8(TILE_HALF_COVER), terrain)
    # Keep N/S edge lanes clear
    terrain = jnp.where((ys == 0) | (ys == height - 1), jnp.uint8(TILE_OPEN), terrain)
    if return_hull:
        # enable_edge_walls: the UFO hull outline (for W_UFO walls / D_UFO sliding doors)
        return terrain, elev, in_ufo
    return terrain, elev


def generate_random_urban_map(
    key: jnp.ndarray,
    height: int,
    width: int,
    enable_doors: bool = True,
    enable_elevation: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pure-JAX OpenXcom-style randomized Urban Terror City (random streets, buildings, rooftops, doors, & cars!)."""
    k_sy, k_sx, k_q, k_d, k_car = jax.random.split(key, 5)
    ys = jnp.arange(height, dtype=jnp.int32)[:, None]
    xs = jnp.arange(width, dtype=jnp.int32)[None, :]
    terrain = jnp.full((height, width), TILE_OPEN, dtype=jnp.uint8)
    elev = jnp.zeros((height, width), dtype=jnp.int8)

    # Randomized main cross-boulevard coordinates
    sy = jax.random.randint(k_sy, (), max(3, height // 3), max(4, 2 * height // 3))
    sx = jax.random.randint(k_sx, (), max(4, width // 3), max(5, 2 * width // 3))
    road_half = 2 if height >= 20 else 1

    # Randomize which of the 4 city quadrants have a building vs open plaza/park (always at least 2 buildings!)
    q_on = (jax.random.uniform(k_q, (4,)) < 0.80) | jnp.array([True, False, False, True], dtype=jnp.bool_)

    q_bounds = [
        (1, sy - road_half - 1, 2, sx - road_half - 1),
        (1, sy - road_half - 1, sx + road_half + 1, width - 3),
        (sy + road_half + 1, height - 2, 2, sx - road_half - 1),
        (sy + road_half + 1, height - 2, sx + road_half + 1, width - 3),
    ]
    door_tile = jnp.where(jnp.asarray(enable_doors, dtype=jnp.bool_), jnp.uint8(TILE_DOOR_CLOSED), jnp.uint8(TILE_OPEN))
    d_jit = jax.random.randint(k_d, (4,), -1, 2)
    for qi, (y0, y1, x0, x1) in enumerate(q_bounds):
        valid_q = q_on[qi] & ((y1 - y0) >= 2) & ((x1 - x0) >= 2)
        in_q = valid_q & (ys >= y0) & (ys <= y1) & (xs >= x0) & (xs <= x1)
        q_wall = in_q & ((ys == y0) | (ys == y1) | (xs == x0) | (xs == x1))
        q_in = in_q & (~q_wall)
        # Storefront double doors (2-tile wide on >=14x14 so 2x2 HWP Tanks/Cyberdiscs/Sectopods never get sealed inside!)
        wide_d = height >= 14 and width >= 14
        dy_door = jnp.clip((y0 + y1) // 2 + d_jit[qi], y0 + 1, jnp.maximum(y0 + 1, y1 - 2))
        dx_door = jnp.clip((x0 + x1) // 2 + d_jit[qi], x0 + 1, jnp.maximum(x0 + 1, x1 - 2))
        door_h = in_q & ((ys == y1) if qi < 2 else (ys == y0)) & ((xs == dx_door) | (wide_d & (xs == dx_door + 1) & (xs < x1)))
        door_v = in_q & ((xs == x1) if (qi % 2 == 0) else (xs == x0)) & ((ys == dy_door) | (wide_d & (ys == dy_door + 1) & (ys < y1)))
        terrain = jnp.where(q_wall, jnp.uint8(TILE_FULL_WALL), terrain)
        terrain = jnp.where(door_h | door_v, door_tile, terrain)
        elev = jnp.where(jnp.asarray(enable_elevation, dtype=jnp.bool_) & q_in, jnp.int8(1), elev)

    # Randomized cover cars / barricades along boulevards & plazas
    on_road = (jnp.abs(ys - sy) <= road_half) | (jnp.abs(xs - sx) <= road_half)
    interior = (xs >= 2) & (xs <= width - 3) & (ys >= 1) & (ys <= height - 2)
    car_r = jax.random.uniform(k_car, (height, width))
    terrain = jnp.where(interior & (terrain == TILE_OPEN) & on_road & (car_r < 0.16), jnp.uint8(TILE_HALF_COVER), terrain)
    return terrain, elev
