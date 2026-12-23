#!/usr/bin/env python3
"""Convert real OpenXcom X-COM 1 battlescape maps into a JaxCom Core block table.

Reads (read-only) OpenXcom `bin/standard/xcom1/` files:
  - `TERRAIN/*.MCD` (62-byte records, patched via `mcdPatches.rul`)
  - `MAPS/*.MAP` (ground level z=0; for Skyranger craft `PLANE.MAP`, flattens z=1 cabin/hull onto z=0)
  - `ROUTES/*.RMP` (ground-level spawn nodes for UFO_110 and UFO_120)
  - `terrains.rul`, `mapScripts.rul`, `ufos.rul`, `crafts.rul`

Outputs a compressed numpy archive (`jaxcom/mechanics/data/oxc_real_blocks.npz`) with
`block_table` of shape `(NB, 4, 10, 10)` uint8 — the exact same format as
`jaxcom/mechanics/mapgen_blocks.py` (`0=open, 1=half_cover, 2=full_wall, 3=closed_door`).

What is lost in single-level (2D) Core conversion (see MAPS_FINDINGS.md):
  - Upper stories (`z > 0`), roofs, tree canopies, and grav-lifts are dropped.
  - Crafts (`PLANE.MAP`) sit on landing gear at `z=0` with cabin/hull at `z=1`; we project
    `z=1` hull + interior cabin onto `z=0` so the real Skyranger footprint and spawns are intact.
  - OpenXcom thin edge walls (`O_WESTWALL`, `O_NORTHWALL`) become whole-tile walls/doors.
  - Directional `Big_Wall` hacks (values 2..8) collapse to isotropic full walls (`2`).
  - Per-tile TU costs, armor, and flammability collapse to Core's 4 tile codes.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

BS = 10
MAX_SPAWNS = 12
THEMES = ("farm", "forest", "urban", "mount")
DEFAULT_OXC_DIR = "/opt/watchdog/users/mrmilohd/autoresearch/jxaudit/Xilmi_OpenXcom/bin/standard/xcom1"
DEFAULT_OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "jaxcom", "mechanics", "data", "oxc_real_blocks.npz",
)

# Terrains included (all 4 have bundled MCDs; URBAN's missing ROADS aligns at exact size 23,
# 99/99 part-type matches against URBITS + URBAN, and FRNITURE is all interior O_OBJECT).
THEME_SPECS = [
    ("farm", "CULTA"),
    ("forest", "FOREST"),
    ("urban", "URBAN"),
    ("mount", "MOUNT"),
]


def load_mcd_records(oxc_dir: str, name: str, patch_map: dict) -> list[dict]:
    """Load one MCD dataset (62-byte records per MapDataSet.cpp) and apply mcdPatches.rul."""
    if name == "BLANKS":
        return [
            {
                "ufo_door": 0, "stop_los": 0, "no_floor": 0, "big_wall": 0,
                "gravlift": 0, "door": 0, "tu_walk": 4, "armor": 255,
                "light_block": 0, "tile_type": 0, "loft_h": 0,
            }
            for _ in range(2)
        ]
    if name == "ROADS":
        # Exact alignment size = 23 (99/99 matches against URBITS + URBAN in MAPS_FINDINGS.md):
        # 0..13 (IDs 2..15) are road/sidewalk floors; 14..22 (IDs 16..24) are road props (lamps/hydrants).
        floors = [
            {
                "ufo_door": 0, "stop_los": 0, "no_floor": 0, "big_wall": 0,
                "gravlift": 0, "door": 0, "tu_walk": 4, "armor": 50,
                "light_block": 0, "tile_type": 0, "loft_h": 1,
            }
            for _ in range(14)
        ]
        props = [
            {
                "ufo_door": 0, "stop_los": 0, "no_floor": 0, "big_wall": 0,
                "gravlift": 0, "door": 0, "tu_walk": 255, "armor": 30,
                "light_block": 0, "tile_type": 3, "loft_h": 5,
            }
            for _ in range(9)
        ]
        return floors + props
    if name == "FRNITURE":
        # Interior desks/chairs/tables/shelves (IDs >= 162 in URBAN, all O_OBJECT): half cover.
        return [
            {
                "ufo_door": 0, "stop_los": 0, "no_floor": 0, "big_wall": 0,
                "gravlift": 0, "door": 0, "tu_walk": 255, "armor": 20,
                "light_block": 2, "tile_type": 3, "loft_h": 5,
            }
            for _ in range(64)
        ]

    path = os.path.join(oxc_dir, "TERRAIN", f"{name}.MCD")
    data = Path(path).read_bytes()
    if len(data) % 62 != 0:
        raise ValueError(f"Invalid MCD length for {name}: {len(data)}")
    recs = []
    for i in range(len(data) // 62):
        r = data[i * 62 : (i + 1) * 62]
        loft = list(r[8:20])
        loft_h = max((idx + 1 for idx, v in enumerate(loft) if v != 0), default=0)
        recs.append({
            "ufo_door": r[30],
            "stop_los": r[31],
            "no_floor": r[32],
            "big_wall": r[33],
            "gravlift": r[34],
            "door": r[35],
            "tu_walk": r[39],
            "armor": r[42],
            "light_block": r[51],
            "tile_type": r[53],
            "loft_h": loft_h,
        })
    for item in patch_map.get(name, []):
        idx = item["MCDIndex"]
        if 0 <= idx < len(recs):
            if "bigWall" in item:
                recs[idx]["big_wall"] = int(item["bigWall"])
            if "TUWalk" in item:
                recs[idx]["tu_walk"] = int(item["TUWalk"])
            if "noFloor" in item:
                recs[idx]["no_floor"] = int(bool(item["noFloor"]))
            if "LOFTS" in item:
                recs[idx]["loft_h"] = max(
                    (j + 1 for j, v in enumerate(item["LOFTS"]) if v != 0), default=0
                )
    return recs


def load_terrain_dataset(oxc_dir: str, dataset_names: list[str], patch_map: dict) -> list[dict]:
    """Concatenate MCD datasets in RuleTerrain::getMapData() order."""
    out = []
    for nm in dataset_names:
        out.extend(load_mcd_records(oxc_dir, nm, patch_map))
    return out


def classify_part(rec: dict, part: int) -> int:
    """Map one OpenXcom MapData record + TilePart (0=floor, 1=west, 2=north, 3=obj) to Core tile code."""
    if rec["door"] or rec["ufo_door"]:
        return 3
    if part == 0:
        return 2 if rec["tu_walk"] == 255 else 0
    if rec["big_wall"] != 0 or rec["stop_los"]:
        return 2
    if rec["tu_walk"] == 255:
        if rec["loft_h"] >= 8 or rec["light_block"] >= 5:
            return 2
        return 1
    if rec["loft_h"] >= 8 and rec["light_block"] >= 5:
        return 2
    return 0


def convert_map_layer(oxc_dir: str, map_name: str, dataset: list[dict], z_level: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Convert one z-level (0 = ground) of MAPS/<map_name>.MAP to uint8 (sy, sx) Core grid + has_floor mask."""
    raw = Path(os.path.join(oxc_dir, "MAPS", f"{map_name}.MAP")).read_bytes()
    sy, sx, sz = raw[0], raw[1], raw[2]
    if not (0 <= z_level < sz):
        raise ValueError(f"{map_name}: z_level={z_level} out of range [0, {sz})")
    file_z = sz - 1 - z_level
    layer = raw[3 + file_z * sy * sx * 4 : 3 + (file_z + 1) * sy * sx * 4]
    grid = np.zeros((sy, sx), dtype=np.uint8)
    has_floor = np.zeros((sy, sx), dtype=bool)
    n_ds = len(dataset)
    for y in range(sy):
        for x in range(sx):
            off = (y * sx + x) * 4
            if layer[off] > 0:
                has_floor[y, x] = True
            best = 0
            for p in range(4):
                tid = layer[off + p]
                if 0 < tid < n_ds:
                    c = classify_part(dataset[tid], p)
                    # Priority: door (3) > full_wall (2) > half_cover (1) > open (0)
                    if c > best:
                        best = c
            grid[y, x] = best
    return grid, has_floor


def load_rmp_ground_nodes(oxc_dir: str, map_name: str) -> list[tuple[int, int]]:
    """Read ROUTES/<map_name>.RMP and return valid (y, x) nodes at ground level z=0."""
    raw_map = Path(os.path.join(oxc_dir, "MAPS", f"{map_name}.MAP")).read_bytes()
    sy, sx, sz = raw_map[0], raw_map[1], raw_map[2]
    rmp_path = os.path.join(oxc_dir, "ROUTES", f"{map_name}.RMP")
    if not os.path.exists(rmp_path):
        return []
    rmp = Path(rmp_path).read_bytes()
    nodes = []
    seen = set()
    for i in range(len(rmp) // 24):
        v = rmp[i * 24 : (i + 1) * 24]
        py, px, pz = v[0], v[1], sz - 1 - v[2]
        if pz == 0 and 0 <= py < sy and 0 <= px < sx and (py, px) not in seen:
            seen.add((py, px))
            nodes.append((py, px))
    return nodes


def select_spawns(grid: np.ndarray, preferred: list[tuple[int, int]], count: int = MAX_SPAWNS) -> np.ndarray:
    """Pick `count` distinct open (==0) cells from `preferred`, falling back to nearest open cells."""
    h, w = grid.shape
    chosen = []
    seen = set()
    for y, x in preferred:
        if 0 <= y < h and 0 <= x < w and grid[y, x] == 0 and (y, x) not in seen:
            chosen.append((y, x))
            seen.add((y, x))
            if len(chosen) == count:
                return np.array(chosen, dtype=np.int32)
    # Fallback: add open cells closest to the centroid of preferred (or block center)
    if chosen:
        cy = float(np.mean([p[0] for p in chosen]))
        cx = float(np.mean([p[1] for p in chosen]))
    else:
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    cands = [
        ((y - cy) ** 2 + (x - cx) ** 2, y, x)
        for y in range(h)
        for x in range(w)
        if grid[y, x] == 0 and (y, x) not in seen
    ]
    cands.sort()
    for _, y, x in cands:
        chosen.append((y, x))
        if len(chosen) == count:
            break
    assert len(chosen) == count, f"Only found {len(chosen)}/{count} open spawn tiles"
    return np.array(chosen, dtype=np.int32)


def split_quarters(grid_20: np.ndarray) -> list[np.ndarray]:
    assert grid_20.shape == (20, 20), grid_20.shape
    return [
        grid_20[:BS, :BS],
        grid_20[:BS, BS:],
        grid_20[BS:, :BS],
        grid_20[BS:, BS:],
    ]


def ensure_edge_gates(grid_10: np.ndarray) -> np.ndarray:
    """Open a 2-tile gate on any 100% solid full-wall outer edge of a 10x10 fill block.

    OpenXcom thin edge walls (O_NORTHWALL / O_WESTWALL) can form an unbroken 10-tile hedge/wall
    along row 0 or col 0; when tiled onto a Core grid (esp. with 180-deg fair mirroring), four
    such blocks in a row can bisect the map. Opening tiles 4..5 on any fully solid outer edge
    preserves the block's geometry while guaranteeing cross-block connectivity.
    """
    g = grid_10.copy()
    if np.all(g[0, :] == 2):
        g[0, 4:6] = 0
    if np.all(g[BS - 1, :] == 2):
        g[BS - 1, 4:6] = 0
    if np.all(g[:, 0] == 2):
        g[4:6, 0] = 0
    if np.all(g[:, BS - 1] == 2):
        g[4:6, BS - 1] = 0
    return g


def build_oxc_block_library(oxc_dir: str = DEFAULT_OXC_DIR) -> dict[str, np.ndarray]:
    """Build the full numpy block library + spawn tables from OpenXcom standard xcom1 data."""
    terrains_raw = yaml.safe_load(Path(os.path.join(oxc_dir, "terrains.rul")).read_text())["terrains"]
    terrains = {t["name"]: t for t in terrains_raw}
    ufos_raw = yaml.safe_load(Path(os.path.join(oxc_dir, "ufos.rul")).read_text())["ufos"]
    ufos = {u["type"]: u for u in ufos_raw}
    crafts_raw = yaml.safe_load(Path(os.path.join(oxc_dir, "crafts.rul")).read_text())["crafts"]
    crafts = {c["type"]: c for c in crafts_raw}
    patches_raw = yaml.safe_load(Path(os.path.join(oxc_dir, "mcdPatches.rul")).read_text())["MCDPatches"]
    patch_map = {p["type"]: p["data"] for p in patches_raw}

    blocks_10: list[np.ndarray] = []
    block_names: list[str] = []

    theme_10_start = np.zeros(len(THEME_SPECS), dtype=np.int32)
    theme_10_count = np.zeros(len(THEME_SPECS), dtype=np.int32)
    theme_20_start = np.zeros(len(THEME_SPECS), dtype=np.int32)
    theme_20_count = np.zeros(len(THEME_SPECS), dtype=np.int32)

    road_blocks = {}

    for th_idx, (th_label, oxc_name) in enumerate(THEME_SPECS):
        t = terrains[oxc_name]
        ds = load_terrain_dataset(oxc_dir, t["mapDataSets"], patch_map)

        # Separate 10x10 fill blocks, 20x20 blocks, and URBAN road blocks per mapScripts.rul
        fill_10 = []
        blocks_20 = []
        for b_idx, b in enumerate(t["mapBlocks"]):
            bname = b["name"]
            w, l = int(b["width"]), int(b["length"])
            groups = b.get("groups", [0])
            if isinstance(groups, int):
                groups = [groups]
            if oxc_name == "URBAN" and any(g in (2, 3, 4) for g in groups):
                g, _ = convert_map_layer(oxc_dir, bname, ds, 0)
                if 2 in groups:
                    road_blocks["road_h"] = (bname, g)
                elif 3 in groups:
                    road_blocks["road_v"] = (bname, g)
                elif 4 in groups:
                    road_blocks["road_x"] = (bname, g)
                continue
            if oxc_name == "CULTA" and b_idx == 0:
                # mapScripts.rul FARM fillArea explicitly uses blocks [1..18] (skipping CULTA00)
                continue
            if w == 10 and l == 10:
                g, _ = convert_map_layer(oxc_dir, bname, ds, 0)
                fill_10.append((bname, ensure_edge_gates(g)))
            elif w == 20 and l == 20:
                g, _ = convert_map_layer(oxc_dir, bname, ds, 0)
                blocks_20.append((bname, g))

        theme_10_start[th_idx] = len(blocks_10)
        theme_10_count[th_idx] = len(fill_10)
        for bname, g in fill_10:
            blocks_10.append(g)
            block_names.append(f"{th_label}:{bname}")

        theme_20_start[th_idx] = len(blocks_10)
        theme_20_count[th_idx] = len(blocks_20)
        for bname, g in blocks_20:
            for qi, q in enumerate(split_quarters(g)):
                blocks_10.append(q)
                block_names.append(f"{th_label}:{bname}:q{qi}")

    # Roads (from real URBAN00, URBAN01, URBAN02)
    road_h_id = len(blocks_10)
    blocks_10.append(road_blocks["road_h"][1])
    block_names.append(f"road_h:{road_blocks['road_h'][0]}")

    road_v_id = len(blocks_10)
    blocks_10.append(road_blocks["road_v"][1])
    block_names.append(f"road_v:{road_blocks['road_v'][0]}")

    road_x_id = len(blocks_10)
    blocks_10.append(road_blocks["road_x"][1])
    block_names.append(f"road_x:{road_blocks['road_x'][0]}")

    # Craft: STR_SKYRANGER (PLANE.MAP, 10 wide x 20 long -> 2 stacked 10x10 blocks).
    # Project z=1 cabin/hull onto z=0 (z=0 alone has only 4 landing struts + ramp).
    plane_td = crafts["STR_SKYRANGER"]["battlescapeTerrainData"]
    plane_ds = load_terrain_dataset(oxc_dir, plane_td["mapDataSets"], patch_map)
    plane_g1, plane_f1 = convert_map_layer(oxc_dir, "PLANE", plane_ds, z_level=1)
    assert plane_g1.shape == (20, 10), plane_g1.shape
    craft_id = len(blocks_10)
    blocks_10.append(plane_g1[:BS, :BS])
    block_names.append("craft:PLANE:top")
    blocks_10.append(plane_g1[BS:, :BS])
    block_names.append("craft:PLANE:bot")
    plane_cabin = [
        (y, x)
        for y in range(plane_g1.shape[0])
        for x in range(plane_g1.shape[1])
        if plane_f1[y, x] and plane_g1[y, x] == 0
    ]
    sp_craft = select_spawns(plane_g1, plane_cabin, MAX_SPAWNS)

    # Small UFO: STR_MEDIUM_SCOUT (UFO_110, 10x10)
    ufo_s_td = ufos["STR_MEDIUM_SCOUT"]["battlescapeTerrainData"]
    ufo_s_ds = load_terrain_dataset(oxc_dir, ufo_s_td["mapDataSets"], patch_map)
    ufo_s_grid, _ = convert_map_layer(oxc_dir, "UFO_110", ufo_s_ds, z_level=0)
    assert ufo_s_grid.shape == (10, 10), ufo_s_grid.shape
    ufo_s_id = len(blocks_10)
    blocks_10.append(ufo_s_grid)
    block_names.append("ufo_s:UFO_110")
    sp_ufo_s = select_spawns(ufo_s_grid, load_rmp_ground_nodes(oxc_dir, "UFO_110"), MAX_SPAWNS)

    # Medium UFO: STR_LARGE_SCOUT (UFO_120, 20x20 -> 4 quarters)
    ufo_m_td = ufos["STR_LARGE_SCOUT"]["battlescapeTerrainData"]
    ufo_m_ds = load_terrain_dataset(oxc_dir, ufo_m_td["mapDataSets"], patch_map)
    ufo_m_grid, _ = convert_map_layer(oxc_dir, "UFO_120", ufo_m_ds, z_level=0)
    assert ufo_m_grid.shape == (20, 20), ufo_m_grid.shape
    ufo_m_id = len(blocks_10)
    for qi, q in enumerate(split_quarters(ufo_m_grid)):
        blocks_10.append(q)
        block_names.append(f"ufo_m:UFO_120:q{qi}")
    sp_ufo_m = select_spawns(ufo_m_grid, load_rmp_ground_nodes(oxc_dir, "UFO_120"), MAX_SPAWNS)

    # Build (NB, 4, 10, 10) uint8 rotation table (exact same format as mapgen_blocks.py)
    block_table = np.stack(
        [np.stack([np.rot90(b, -r) for r in range(4)]) for b in blocks_10]
    ).astype(np.uint8)
    spawns = np.stack([sp_craft, sp_ufo_s, sp_ufo_m]).astype(np.int32)

    return {
        "block_table": block_table,
        "spawns": spawns,
        "theme_10_start": theme_10_start,
        "theme_10_count": theme_10_count,
        "theme_20_start": theme_20_start,
        "theme_20_count": theme_20_count,
        "road_h_id": np.int32(road_h_id),
        "road_v_id": np.int32(road_v_id),
        "road_x_id": np.int32(road_x_id),
        "craft_id": np.int32(craft_id),
        "ufo_s_id": np.int32(ufo_s_id),
        "ufo_m_id": np.int32(ufo_m_id),
        "block_names": np.array(block_names),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert OpenXcom MAP/MCD files to JaxCom Core block table.")
    ap.add_argument("--oxc-dir", default=DEFAULT_OXC_DIR, help="Path to OpenXcom standard/xcom1 directory")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output .npz path")
    ap.add_argument("--dump-ascii", action="store_true", help="Print ASCII dump of 3 converted maps")
    args = ap.parse_args(argv)

    lib = build_oxc_block_library(args.oxc_dir)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **lib)

    bt = lib["block_table"]
    print(f"Wrote {args.out}: block_table={bt.shape} ({bt.dtype}), spawns={lib['spawns'].shape}")
    for i, th in enumerate(THEMES):
        print(
            f"  theme {i} ({th:6s}): {int(lib['theme_10_count'][i]):2d} x 10x10 blocks, "
            f"{int(lib['theme_20_count'][i]):2d} x 20x20 blocks"
        )

    if args.dump_ascii:
        # Import generator to render 3 full maps for eyeballing
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from jaxcom.mechanics.mapgen_oxc_real import ascii_map, generate_oxc_map_np, map_stats, reachable_share
        for seed, th, label in [(1, 0, "FARM (CULTA)"), (2, 2, "URBAN"), (3, 3, "MOUNT")]:
            t, s0, s1, th_out = generate_oxc_map_np(seed, 40, 40, 8, theme=th, fair=False)
            st = map_stats(t)
            r0 = reachable_share(t, s0[0])
            print(
                f"\n=== Converted OpenXcom Map: {label} (seed={seed}, 40x40) "
                f"dens={st['density']:.2f} full={st['full']:.2f} half={st['half']:.2f} "
                f"doors={(t==3).sum()} reach={r0:.2f} ==="
            )
            print(ascii_map(t, s0, s1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
