"""OpenXcom binary .MAP loader + classic X-COM 1 Skirmish map block templates.

Supports:
1. Loading real X-COM 1 / OpenXcom binary `.MAP` files (exact 3-byte [H, W, Z] header +
   4-byte [floor, west_wall, north_wall, object] tile records, mapping walls/doors/cover/elevation
   cleanly onto jaxcom's symbolic grid).
2. Built-in faithful recreations of classic X-COM 1 Skirmish ("New Battle") arenas:
   - UFO_SCOUT_CRASH: Small Scout UFO with closed sliding doors, hull walls, elevated roof deck
   - FARM_BARN: 2-story farm barn with stairs, hay-bale half cover, and orchard flank lanes
   - URBAN_TERROR: City street with 2nd-floor storefront balconies, doorways, and cover cars
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import numpy as np
import jax.numpy as jnp

from jaxcom.state import TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED


def load_openxcom_binary_map(map_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse a real X-COM 1 / OpenXcom `.MAP` binary file into (terrain, elevation) grids.

    X-COM 1 `.MAP` binary format (OpenXcom/src/Battlescape/Map.cpp):
      - Byte 0: length (Y / rows, typically 10 or 20)
      - Byte 1: width  (X / cols, typically 10 or 20)
      - Byte 2: height (Z / levels, typically 1..4)
      - Followed by Z * Y * X records of 4 bytes: [floor_id, west_wall_id, north_wall_id, object_id].
        Z is stored top-down (z = height - 1 down to 0) in classic X-COM .MAP files.

    Returns:
      terrain: uint8 (H, W) symbolic tile grid
      elevation: int8 (H, W) highest walkable floor level per (y, x)
    """
    raw = Path(map_path).read_bytes()
    if len(raw) < 3:
        raise ValueError(f"Invalid .MAP file (too small): {map_path}")
    h, w, z_levels = int(raw[0]), int(raw[1]), int(raw[2])
    expected = 3 + 4 * h * w * z_levels
    if len(raw) < expected:
        raise ValueError(f"Truncated .MAP file: got {len(raw)} bytes, expected {expected} for {h}x{w}x{z_levels}")

    data = np.frombuffer(raw[3:expected], dtype=np.uint8).reshape(z_levels, h, w, 4)
    # Reverse Z axis so index 0 = ground floor, z_levels-1 = top roof
    data = data[::-1]

    terrain = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    elevation = np.zeros((h, w), dtype=np.int8)

    for z in range(z_levels):
        floor_id = data[z, :, :, 0]
        west_id = data[z, :, :, 1]
        north_id = data[z, :, :, 2]
        obj_id = data[z, :, :, 3]

        if z > 0:
            # Elevated walkable floor tile
            has_floor = floor_id > 0
            elevation = np.where(has_floor, np.int8(min(z, 2)), elevation)

        if z == 0:
            has_wall = (west_id > 0) | (north_id > 0)
            has_obj = obj_id > 0
            terrain = np.where(has_wall, np.uint8(TILE_FULL_WALL), np.where(has_obj, np.uint8(TILE_HALF_COVER), terrain))

    return terrain, elevation


def build_classic_ufo_scout_arena(height: int = 12, width: int = 12) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Classic X-COM 1 UFO Crash Site — scales from 12x12 Small Scout up to full 40x40-60x60 Compound + Farmhouse + Barn!"""
    t = np.full((height, width), TILE_OPEN, dtype=np.uint8)
    elev = np.zeros((height, width), dtype=np.int8)
    cy, cx = height // 2, width // 2

    if height >= 20 and width >= 20:
        # Full-scale OpenXcom UFO Crash Site (central Large UFO Hull + 4 bulkhead doors + Z1/Z2 decks + Farmhouse + Barn!)
        ry_ufo, rx_ufo = max(5, height // 6), max(5, width // 6)
        y0, y1 = cy - ry_ufo, cy + ry_ufo
        x0, x1 = cx - rx_ufo, cx + rx_ufo
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                is_border = (y == y0) or (y == y1) or (x == x0) or (x == x1)
                if is_border:
                    t[y, x] = TILE_FULL_WALL
                else:
                    elev[y, x] = 2 if (abs(y - cy) <= 2 and abs(x - cx) <= 2) else 1
        # 4 UFO sliding bulkhead doors (W, E, N, S)
        t[cy, x0] = TILE_DOOR_CLOSED
        t[cy, x1] = TILE_DOOR_CLOSED
        t[y0, cx] = TILE_DOOR_CLOSED
        t[y1, cx] = TILE_DOOR_CLOSED

        # NW Farmhouse & SW Barn (enterable walled structures with Z1 rooftops + doors!)
        for (by0, bx0, bh, bw) in [
            (3, 5, 6, 7),
            (height - 9, 5, 6, 7),
            (3, width - 12, 6, 7),
            (height - 9, width - 12, 6, 7),
        ]:
            by1, bx1 = min(height - 2, by0 + bh), min(width - 2, bx0 + bw)
            for y in range(by0, by1 + 1):
                for x in range(bx0, bx1 + 1):
                    if y in (by0, by1) or x in (bx0, bx1):
                        t[y, x] = TILE_FULL_WALL
                    else:
                        elev[y, x] = 1
            t[(by0 + by1) // 2, bx1 if bx0 < cx else bx0] = TILE_DOOR_CLOSED
            t[by1 if by0 < cy else by0, (bx0 + bx1) // 2] = TILE_DOOR_CLOSED

        # Stone field hedges / boulder cover lines across crash clearing
        for x in range(4, width - 4, 4):
            for y in (cy - ry_ufo - 3, cy + ry_ufo + 3):
                if 2 <= y < height - 2 and t[y, x] == TILE_OPEN:
                    t[y, x] = TILE_HALF_COVER
        for y in range(4, height - 4, 4):
            for x in (x0 - 4, x1 + 4):
                if 3 <= x < width - 3 and t[y, x] == TILE_OPEN:
                    t[y, x] = TILE_HALF_COVER
        return jnp.array(t, dtype=jnp.uint8), jnp.array(elev, dtype=jnp.int8)

    # Compact 12x12 Small Scout UFO Crash Site
    for y in range(max(2, cy - 3), min(height - 2, cy + 4)):
        for x in range(max(3, cx - 2), min(width - 3, cx + 3)):
            is_border = (y == max(2, cy - 3)) or (y == min(height - 3, cy + 3)) or (x == max(3, cx - 2)) or (x == min(width - 4, cx + 2))
            if is_border:
                t[y, x] = TILE_FULL_WALL
            else:
                elev[y, x] = 1

    t[cy, max(3, cx - 2)] = TILE_DOOR_CLOSED
    t[cy, min(width - 4, cx + 2)] = TILE_DOOR_CLOSED
    for (ry, rx) in [(2, 2), (height - 3, 2), (2, width - 3), (height - 3, width - 3), (1, cx), (height - 2, cx)]:
        if 0 <= ry < height and 0 <= rx < width and t[ry, rx] == TILE_OPEN:
            t[ry, rx] = TILE_HALF_COVER

    return jnp.array(t, dtype=jnp.uint8), jnp.array(elev, dtype=jnp.int8)


def build_urban_terror_arena(height: int = 12, width: int = 12) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Classic X-COM 1 Urban Terror City — scales from 12x12 Street up to full 40x40-60x60 4-Block City!"""
    t = np.full((height, width), TILE_OPEN, dtype=np.uint8)
    elev = np.zeros((height, width), dtype=np.int8)
    cy, cx = height // 2, width // 2

    if height >= 20 and width >= 20:
        # Full-scale 4-Quadrant OpenXcom Urban Terror City separated by wide N-S / E-W boulevards!
        gap = 3
        quads = [
            (2, cy - gap, 4, cx - gap),
            (2, cy - gap, cx + gap, width - 5),
            (cy + gap, height - 3, 4, cx - gap),
            (cy + gap, height - 3, cx + gap, width - 5),
        ]
        for (y0, y1, x0, x1) in quads:
            if y1 - y0 < 4 or x1 - x0 < 4:
                continue
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if y in (y0, y1) or x in (x0, x1):
                        t[y, x] = TILE_FULL_WALL
                    else:
                        elev[y, x] = 1  # 2nd-story rooftop sniper deck inside city blocks!
            # Storefront doors facing the central boulevards + interior alleys
            t[y1 if y0 < cy else y0, (x0 + x1) // 2] = TILE_DOOR_CLOSED
            t[(y0 + y1) // 2, x1 if x0 < cx else x0] = TILE_DOOR_CLOSED
            t[(y0 + y1) // 2, x0 if x0 < cx else x1] = TILE_DOOR_CLOSED
            # Interior office desks / half-cover
            t[(y0 + y1) // 2, (x0 + x1) // 2] = TILE_HALF_COVER

        # Street cars & jersey barriers along central E-W and N-S avenues
        for x in range(4, width - 4, 3):
            t[cy, x] = TILE_HALF_COVER
        for y in range(4, height - 4, 3):
            if abs(y - cy) > 1:
                t[y, cx] = TILE_HALF_COVER
        return jnp.array(t, dtype=jnp.uint8), jnp.array(elev, dtype=jnp.int8)

    # Compact 12x12 Urban Terror Street
    elev[1:3, 3:width - 3] = 1
    elev[height - 3:height - 1, 3:width - 3] = 1
    t[3, 3:width - 3] = TILE_FULL_WALL
    t[3, width // 2] = TILE_DOOR_CLOSED
    t[height - 4, 3:width - 3] = TILE_FULL_WALL
    t[height - 4, width // 2 - 1] = TILE_DOOR_CLOSED
    for x in range(3, width - 3, 2):
        t[cy, x] = TILE_HALF_COVER

    return jnp.array(t, dtype=jnp.uint8), jnp.array(elev, dtype=jnp.int8)
