"""Block-based OpenXcom-style map generator (map_mode 4..7 in Full, core_map_gen="blocks*" in Core).

Generation LOGIC follows OpenXcom / OXCE (BattlescapeGenerator::generateMap + MapScript):
  - the map is a grid of 10x10 MapBlocks (RuleTerrain/MapBlock), 40x40 = 4x4 blocks, 50x50 = 5x5, 60x60 = 6x6;
  - per-episode script, like OXCE ufo/terror scripts: addCraft (player landing block, col 0),
    addUFO (small 1x1 or medium 2x2 block in the far half), optional addLine roads (row / column of road blocks,
    crossing where they meet), then fillArea with random blocks of the episode's terrain theme (random rotation).
The block CONTENT is our own design (no original X-COM map data): see the ASCII art below.
Tile codes are the engine's: 0 open, 1 half cover (fences, hedges, crates, low rocks; no LOS block),
2 full wall / LOS-blocking object (walls, trees, big rocks, vehicles), 3 closed door.

Fixed shapes, block library = constant (NB, 4 rotations, 10, 10) table, randomness from a counter hash
(lowbias32) of a uint32 seed so the numpy reference (generate_block_map_np) and the JAX version
(generate_block_map) produce bit-identical maps (tests/test_mapgen_blocks.py).

Seeds: training seeds are < 2**31 (env masks the key bits); held-out eval seeds are EVAL_SEED_BASE + i, i < 1024.
How to add a block (for theme writers):
  1. Append a 10x10 ASCII string to FARM / FOREST / URBAN / DESERT (legend in _CH: . open, , crops (open),
     + half cover, # full/LOS-blocking, D door). Keep the outer ring mostly open so neighbours connect, every room
     needs a door or gap, aim for ~25-30 non-open tiles of which ~2/3 full.
  2. Keep K_PER_THEME blocks per theme (raise K_PER_THEME and give every theme that many blocks; _build asserts).
     A new theme = a new list in _build plus THEMES and the `% 4` theme draw in _script.
  3. New special blocks (craft, UFO) need 'S' spawn markers (>= MAX_SPAWNS) and an id in _build.
  4. Run tests/test_mapgen_blocks.py (parity, density 22-35%, spawns open, connectivity) and
     scripts/mapgen_report.py. Block ids change, so maps for a given seed change: re-cut held-out eval numbers.
Modes: fair=False -> player at the craft, enemy in/around the UFO (scenario a);
       fair=True  -> point-symmetric map (right half = left half rotated 180 deg), two mirrored crafts, mirrored
       spawns (scenario b).
"""
from __future__ import annotations

import numpy as np

BS = 10                      # block size (OpenXcom MapBlock = 10x10)
EVAL_SEED_BASE = 0x80000000  # held-out evaluation seeds: EVAL_SEED_BASE + i, i in [0, N_EVAL_SEEDS)
N_EVAL_SEEDS = 1024
MAX_SPAWNS = 12
THEMES = ("farm", "forest", "urban", "desert")
K_PER_THEME = 10
_CH = {".": 0, ",": 0, "S": 0, "+": 1, "#": 2, "D": 3}

FARM = [
"""..........
.++++++++.
.+,,,,,,+.
.+,,,,,,+.
.+,,,,,,..
.+,,,,,,+.
.++++++++.
..........
.##.......
.##.......""",
"""..........
.########.
.#..++..#.
.#......#.
.D......D.
.#.++...#.
.#......#.
.########.
..........
....+.....""",
""".........#
.,,,,,,,.#
.,,,,,,,.#
.,,,,,,,..
.,,,,,,,.#
.........#
###.####.#
..........
.+..++....
.+........""",
"""..........
.###D####.
.#...#..#.
.#.+.D..#.
.#...#.+#.
.###.##D#.
..........
.+.....##.
.+.....##.
..........""",
"""..........
.#..#..#..
..+...+...
...#..#..#
.#..+.....
....#..#..
.#.+...+..
...#..#.#.
..+.......
.#..#...#.""",
"""..........
.++..++...
.++..++.#.
........#.
..#.......
..#..+++..
.......+..
.##.......
.##..++...
..........""",
"""..........
..####....
.##..##...
.#....#.+.
.##..D#.+.
..####..+.
........+.
.++++.+++.
..........
..........""",
"""..........
.+++.++++.
.+......+.
.+..##..+.
.+..##....
.+......+.
.++++.+++.
..........
.#......#.
..........""",
"""..........
.,,,,,,,,.
.,,,,,,,,.
.+++.++++.
.,,,,#,,,.
.,,,,,,,,.
.+++++.++.
.++.....#.
........#.
..##...#..""",
"""..........
.######...
.#....#...
.#.++.#.+.
.#....D...
.######...
..........
...+..##..
...+..##..
..........""",
]

FOREST = [
""".#..#+..#.
.#+...#...
....#...+#
#..+#.#...
.+.....#..
...#.+...#
#+......#.
..#..+#...
#...+...#.
..#...+..#""",
"""#+.#..#.+#
#........+
..+....+..
.#......#.
..........
+...++...#
.#......+.
...#..#...
+#......#+
#.#.+#.#.+""",
"""#.#+.#..#+
..#...#..+
#...#.....
.+.#..#+.#
..#.+.....
#.....#.+.
.#.#+...#.
...#..+...
#.#....+.#
.#..+#...#""",
""".+...#...#
...+++....
.+.....#..
...#......
+#...+++.#
+...#.....
..#....+..
.+++..#...
...#....+#
.#....+...""",
"""##..+..#.#
.+........
..........
#.#..+#..#
.....+....
.#........
...#..+.#.
#.......+#
..#+.#....
#.......+.""",
""".#..#...+.
..........
#.#+##+..#
..#...+...
..D.+.#.#.
..+...#...
#.+#D#+..#
..........
.#..+..#..
#..+...#.#""",
"""..+....#..
.#+#......
..#...+.+.
......++..
#...#.....
.+.......#
...++.#+..
.#....#+..
...#......
#....+..#.""",
"""#.+.#..#.+
.#.#......
+.....#.#.
..+.#..#..
.+...#....
#..+...#.#
..+..#....
#....+.#..
.#.+....#.
..#..+..#.""",
"""#.+.#.#.+#
.#.+.#.#.+
..#.#.+..#
.....#..+.
.+.......#
.....+...#
..........
.+....+...
..........
..........""",
"""..+..#....
.+.....#.+
#..#......
...+++..+.
.#.......#
+...#.#...
..........
.+.+++..#.
...#.....+
#.....#...""",
]

URBAN = [
"""..........
.####D###.
.#..#...#.
.#..D.+.#.
.#..#...#.
.##D#####.
..........
.+.....+..
..........
..........""",
"""..........
.########.
.#......#.
.#.++++.#.
.D......D.
.#......#.
.#.+..+.#.
.####D###.
..........
..+....+..""",
"""..........
.####.###.
.#..#.#.#.
.#..D.D.#.
.####.###.
..........
.###D###..
.#.....#..
.#..+..#..
.#######..""",
""".##....##.
.##.++.##.
.##....##.
..........
.+..##..+.
....##....
..........
.##....##.
.##.++.##.
.##....##.""",
"""..........
.########.
.#..#...#.
.#..D...#.
.##D###D#.
.#......#.
.#.+..+.D.
.########.
..........
..........""",
"""..........
.+..#..+..
..........
..++..++..
.#......#.
.#......#.
..++..++..
..........
.+..#..+..
..........""",
"""..........
.##..##...
..........
.....##.##
..........
.##......+
..........
.##..##...
..........
.+.+.+.+..""",
"""..........
.######...
.#....#...
.#.+..D...
.#....####
.#...+...#
.D.......#
.#########
..........
..........""",
"""..........
..+....+..
..+....+..
..........
.####D###.
.#......#.
.#.++...#.
.########.
..........
....+.....""",
"""..........
.####D####
.#...#...#
.#.+.D.+.#
.#...#...#
.##D###D##
..........
.+..++..+.
..........
..........""",
]

DESERT = [
"""..........
..##...+..
.####.....
..###..++.
...#...+..
.+.....##.
.....+.###
..+..##.#.
....###...
.+.......+""",
"""..+.......
.+...+..#.
......###.
..+..####.
.....+##..
.##.......
.###..+..#
.#.....+##
....+.....
..##....+.""",
"""..........
..####..+.
.######...
.#####..+.
..###.....
.+....+.+.
.......#..
..+...###.
.....+##..
.+........""",
"""..........
..#..+..#.
.......+..
.+..##....
.+.###..+.
....#....#
...+..+.##
..#....+..
.##..+....
.+....##..""",
"""......+...
.##.......
..###..+..
....###...
.+....##..
..+....#..
.....+....
.+...+.##.
..##...##.
...#..+...""",
"""..........
.#.##..+..
.#..+...#.
.#......#.
...##.#...
.+.....+..
.##...#.#.
..#..+..#.
.+...###..
..........""",
"""..........
.++....+..
.......++.
...#...#..
..###.###.
.+.#....+.
.+..##....
.....++...
.##..+#...
..#.......""",
"""..........
.+...+...+
...#...#..
..###.###.
...#...#..
.+...+...+
...#...#..
..##..###.
...#...#..
.+...+....""",
"""..........
..#####...
..#...#.+.
..#.+.D...
..#####.+.
..........
.+.....##.
..+...###.
.......#..
.##..+....""",
"""..........
.###...+..
.##...+...
.......##.
..+...###.
.+.....#..
.##.....+.
.###...+..
..#...##..
......#...""",
]

ROAD_H = """..........
.+..+...+.
..........
.##.......
...##..##.
..........
......##..
.+........
.+..+...+.
.........."""
ROAD_X = """.#......#.
.+......+.
..........
..........
.....##...
..........
..........
..........
.+......+.
.#......#."""
CRAFT = """..........
..######..
.##SSSS##.
.#SSSSSS#.
.#SSSSSS..
.#SSSSSS..
.#SSSSSS#.
.##SSSS##.
..######..
.........."""
UFO_S = """..........
...####...
..##..##..
.##.SS.##.
.D.SSSS.#.
.#.SSSS.D.
.##.SS.##.
..##..##..
...####...
.........."""
UFO_M = """....................
.....##########.....
...###........###...
..##..SS....SS..##..
.##..SSS.##.SSS..##.
.#...SS..##..SS...#.
.#......####......#.
.D.....##..##.....D.
.#..+..#.SS.#..+..#.
.#.....D.SS.D.....#.
.#.....#.SS.#.....#.
.#..+..##..##..+..#.
.#......####......#.
.#...SS..##..SS...#.
.##..SSS.##.SSS..##.
..##..SS....SS..##..
...###........###...
.....##########.....
....................
...................."""


def _parse(s):
    rows = s.split("\n")
    assert all(len(r) == len(rows[0]) for r in rows) and len(rows) == len(rows[0]), s
    return np.array([[_CH[c] for c in r] for r in rows], np.uint8), [(y, x) for y, r in enumerate(rows) for x, c in enumerate(r) if c == "S"]


def _spawn_list(cells):
    idx = np.linspace(0, len(cells) - 1, MAX_SPAWNS).round().astype(int)
    assert len(set(idx.tolist())) == MAX_SPAWNS
    return np.array([cells[i] for i in idx], np.int32)


def _quarters(a):
    return [a[:BS, :BS], a[:BS, BS:], a[BS:, :BS], a[BS:, BS:]]


def _build():
    blocks = []
    for th in (FARM, FOREST, URBAN, DESERT):
        assert len(th) == K_PER_THEME
        blocks += [_parse(b)[0] for b in th]
    ids = {}
    for name, s in (("road_h", ROAD_H), ("road_x", ROAD_X), ("craft", CRAFT), ("ufo_s", UFO_S)):
        ids[name] = len(blocks); blocks.append(_parse(s)[0])
    um, um_sp = _parse(UFO_M)
    ids["ufo_m"] = len(blocks); blocks += _quarters(um)
    tab = np.stack([np.stack([np.rot90(b, -r) for r in range(4)]) for b in blocks]).astype(np.uint8)  # (NB,4,10,10)
    sp = {"craft": _spawn_list(_parse(CRAFT)[1]), "ufo_s": _spawn_list(_parse(UFO_S)[1]), "ufo_m": _spawn_list(um_sp)}
    return tab, ids, sp


BLOCK_TABLE, BLOCK_IDS, SPAWN_TABLE = _build()
ROAD_H_ID, ROAD_X_ID, CRAFT_ID, UFO_S_ID, UFO_M_ID = (BLOCK_IDS[k] for k in ("road_h", "road_x", "craft", "ufo_s", "ufo_m"))
N_DRAWS = 16 + 2 * 6 * 6


# ---------------------------------------------------------------------------------------------------------------
# Shared script (xp = numpy or jax.numpy). Everything is element-wise / gather, so both backends agree bit-exactly.
# ---------------------------------------------------------------------------------------------------------------
def _hash(xp, seed, n):
    x = (xp.asarray(seed, dtype=xp.uint32) ^ (xp.arange(n, dtype=xp.uint32) * xp.uint32(0x9E3779B9))).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16)); x = (x * xp.uint32(0x7FEB352D)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(15)); x = (x * xp.uint32(0x846CA68B)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16))
    x = x ^ (xp.uint32(0x5BD1E995) * (x >> xp.uint32(24))).astype(xp.uint32)  # extra avalanche of low bits
    return x


def _mod(xp, d, m):
    return (d % xp.uint32(m)).astype(xp.int32)


def _script(xp, seed, h, w, n, theme, fair, table, sp_tab):
    assert h == w and h % BS == 0 and 3 <= h // BS <= 6, (h, w)
    assert n <= MAX_SPAWNS
    G = h // BS
    d = _hash(xp, seed, N_DRAWS)
    th = _mod(xp, d[0], 4) if theme < 0 else xp.asarray(theme, dtype=xp.int32)
    gi = xp.arange(G, dtype=xp.int32)[:, None] * xp.ones((1, G), dtype=xp.int32)   # cell row
    gj = xp.ones((G, 1), dtype=xp.int32) * xp.arange(G, dtype=xp.int32)[None, :]   # cell col
    k = gi * G + gj
    # fillArea: theme blocks, random rotation
    blk = th * K_PER_THEME + _mod(xp, d[16 + 2 * k], K_PER_THEME)
    rot = _mod(xp, d[17 + 2 * k], 4)
    # addLine roads (urban always; farm 50%, desert 30%; forest never) + a crossing column (urban 50%)
    road_on = (th == 2) | ((th == 0) & (_mod(xp, d[5], 2) == 0)) | ((th == 3) & (_mod(xp, d[5], 10) < 3))
    rr = _mod(xp, d[6], G)
    rc = 1 + _mod(xp, d[7], G - 2)
    vroad = (th == 2) & (_mod(xp, d[8], 2) == 0) & ~xp.asarray(fair)  # fair: mirroring would double it
    on_h = road_on & (gi == rr)
    on_v = vroad & (gj == rc)
    blk = xp.where(on_h | on_v, xp.where(on_h & on_v, ROAD_X_ID, ROAD_H_ID), blk)
    rot = xp.where(on_h | on_v, xp.where(on_v & ~on_h, 1, _mod(xp, d[9], 2) * 2), rot)
    # addCraft: column 0, random row
    cr = _mod(xp, d[1], G)
    is_craft = (gi == cr) & (gj == 0)
    blk = xp.where(is_craft, CRAFT_ID, blk); rot = xp.where(is_craft, 0, rot)
    # addUFO (scenario a): small 1x1 or medium 2x2 in the far half
    med = _mod(xp, d[2], 2) == 1
    ur = xp.where(med, _mod(xp, d[3], G - 1), _mod(xp, d[3], G))
    uc = G // 2 + xp.where(med, _mod(xp, d[4], G - G // 2 - 1), _mod(xp, d[4], G - G // 2))
    in_m = med & (gi >= ur) & (gi <= ur + 1) & (gj >= uc) & (gj <= uc + 1)
    in_s = (~med) & (gi == ur) & (gj == uc)
    q = (gi - ur) * 2 + (gj - uc)
    blk_a = xp.where(in_m, UFO_M_ID + q, xp.where(in_s, UFO_S_ID, blk))
    rot_a = xp.where(in_m | in_s, 0, rot)
    # fair (scenario b): point-symmetric, cell k' = G*G-1-k takes cell k rotated 180 deg (incl. the craft)
    kc = gj * G + gi                                            # column-major: col 0 (craft) never mirrored
    mir = kc > (G * G - 1 - kc)
    blk_f = xp.where(mir, blk[::-1, ::-1], blk)
    rot_f = xp.where(mir, (rot[::-1, ::-1] + 2) % 4, rot)
    blk = xp.where(fair, blk_f, blk_a)
    rot = xp.where(fair, rot_f, rot_a)
    tiles = table[blk, rot]                                     # (G,G,10,10) gather
    terrain = tiles.transpose(0, 2, 1, 3).reshape(h, w)
    s0 = sp_tab[0][:n] + xp.stack([cr * BS, xp.asarray(0, dtype=xp.int32)])
    s1a = xp.where(med, sp_tab[2][:n], sp_tab[1][:n]) + xp.stack([ur * BS, uc * BS])
    s1f = (h - 1) - s0
    s1 = xp.where(fair, s1f, s1a)
    return terrain.astype(xp.uint8), s0.astype(xp.int32), s1.astype(xp.int32), th


def _sp_np():
    return np.stack([SPAWN_TABLE["craft"], SPAWN_TABLE["ufo_s"], SPAWN_TABLE["ufo_m"]])


def generate_block_map_np(seed, h, w, n, theme=-1, fair=False):
    """Numpy reference. Returns terrain (h,w) uint8, spawns0 (n,2), spawns1 (n,2) [y,x], theme."""
    with np.errstate(over="ignore"):
        t, s0, s1, th = _script(np, np.uint32(seed), h, w, n, theme, np.bool_(fair), BLOCK_TABLE, _sp_np())
    return t, s0, s1, int(th)


def generate_block_map(seed, h, w, n, theme=-1, fair=False):
    """JAX version (jit/vmap friendly; seed uint32 scalar, fair may be traced). Same outputs as the numpy one."""
    import jax.numpy as jnp
    return _script(jnp, jnp.asarray(seed, dtype=jnp.uint32), h, w, n, theme, jnp.asarray(fair),
                   jnp.asarray(BLOCK_TABLE), jnp.asarray(_sp_np()))


def seed_from_key(key, eval_mode=False):
    """Episode seed from a reset PRNG key: train seeds < 2**31, eval seeds EVAL_SEED_BASE + (bits % N_EVAL_SEEDS)."""
    import jax, jax.numpy as jnp
    b = jax.random.bits(key, (), jnp.uint32)
    return jnp.where(eval_mode, jnp.uint32(EVAL_SEED_BASE) + b % jnp.uint32(N_EVAL_SEEDS), b & jnp.uint32(0x7FFFFFFF))


# ---------------------------------------------------------------------------------------------------------------
# Metrics / debug
# ---------------------------------------------------------------------------------------------------------------
_DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def map_stats(t, cap=40):
    """density (tiles != open), full-block share, mean free sight distance over open tiles x 8 dirs
    (march until a full wall/door or the map edge, capped), share of rays broken (by an object) within 12."""
    h, w = t.shape
    block = (t == 2) | (t == 3)
    dist, broke = [], []
    ys, xs = np.nonzero(t == 0)
    for dy, dx in _DIRS:
        for y, x in zip(ys, xs):
            s = 0; yy, xx = y, x; hit = False
            while s < cap:
                yy += dy; xx += dx
                if not (0 <= yy < h and 0 <= xx < w):
                    break
                if block[yy, xx]:
                    hit = True; break
                s += 1
            dist.append(s); broke.append(hit and s <= 12)
    return dict(density=float((t != 0).mean()), full=float(block.mean()), half=float((t == 1).mean()),
                free_sight=float(np.mean(dist)), broken12=float(np.mean(broke)))


def reachable_share(t, start):
    """Share of open/half/door tiles 8-connected (no corner cutting) to `start`."""
    h, w = t.shape
    ok = t != 2
    seen = np.zeros_like(ok); st = [tuple(start)]; seen[tuple(start)] = True
    while st:
        y, x = st.pop()
        for dy, dx in _DIRS:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and ok[yy, xx] and not seen[yy, xx] and ok[y, xx] and ok[yy, x]:
                seen[yy, xx] = True; st.append((yy, xx))
    return float(seen.sum() / ok.sum())


def ascii_map(t, s0=None, s1=None):
    ch = np.array([".", "+", "#", "D"])[t]
    for s, c in ((s0, "A"), (s1, "E")):
        if s is not None:
            for y, x in np.asarray(s):
                ch[y, x] = c
    return "\n".join("".join(r) for r in ch)
