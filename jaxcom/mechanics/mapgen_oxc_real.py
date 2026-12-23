"""Real OpenXcom X-COM 1 battlescape map generator for JaxCom Core (core_map_gen="oxc_real*").

Uses authentic OpenXcom MAP/MCD/RMP data converted by `scripts/oxc_maps.py` into
`jaxcom/mechanics/data/oxc_real_blocks.npz` (same `(NB, 4, 10, 10)` uint8 block table format
as `jaxcom/mechanics/mapgen_blocks.py`).

Themes (MCD-verified outdoor set; see MAPS_FINDINGS.md):
  0: farm   (CULTA01..18, 18 x 10x10 blocks — 100% exact from bundled MCDs)
  1: forest (FOREST00..09 + 20x20 FOREST10..11 — 100% exact from bundled MCDs)
  2: urban  (URBAN03,04,14..18 + 20x20 URBAN05..09 + real roads URBAN00/01/02 — ~98% exact; ROADS/FRNITURE MCDs missing)
  3: mount  (MOUNT00..10 + 20x20 MOUNT11..12 — 100% exact from bundled MCDs)

Craft & UFOs (MCD-verified):
  - Craft:     STR_SKYRANGER (PLANE.MAP, 20x10 -> 2 stacked 10x10 blocks; z=1 cabin/hull projected to z=0)
  - Small UFO: STR_MEDIUM_SCOUT (UFO_110.MAP, 10x10)
  - Med UFO:   STR_LARGE_SCOUT (UFO_120.MAP, 20x20 -> 4 quarters)

Tile codes match JaxCom Core: 0 open, 1 half cover, 2 full wall/LOS-blocking, 3 closed door.
Pure numpy/JAX counter-hash script (`_script`) guarantees bit-identical maps between
`generate_oxc_map_np` and `generate_oxc_map` (jit/vmap friendly).
"""
from __future__ import annotations

import os
import numpy as np

BS = 10
EVAL_SEED_BASE = 0x80000000
N_EVAL_SEEDS = 1024
MAX_SPAWNS = 12
THEMES = ("farm", "forest", "urban", "mount")
N_DRAWS = 32 + 2 * 6 * 6

_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "oxc_real_blocks.npz")


def _load_library(path: str = _DATA_PATH):
    with np.load(path, allow_pickle=False) as z:
        return (
            np.array(z["block_table"], dtype=np.uint8),
            np.array(z["spawns"], dtype=np.int32),
            np.array(z["theme_10_start"], dtype=np.int32),
            np.array(z["theme_10_count"], dtype=np.int32),
            np.array(z["theme_20_start"], dtype=np.int32),
            np.array(z["theme_20_count"], dtype=np.int32),
            int(z["road_h_id"]),
            int(z["road_v_id"]),
            int(z["road_x_id"]),
            int(z["craft_id"]),
            int(z["ufo_s_id"]),
            int(z["ufo_m_id"]),
            [str(x) for x in z["block_names"]],
        )


(
    BLOCK_TABLE,
    SPAWNS_NP,
    THEME_10_START,
    THEME_10_COUNT,
    THEME_20_START,
    THEME_20_COUNT,
    ROAD_H_ID,
    ROAD_V_ID,
    ROAD_X_ID,
    CRAFT_ID,
    UFO_S_ID,
    UFO_M_ID,
    BLOCK_NAMES,
) = _load_library()


# ---------------------------------------------------------------------------------------------------------------
# Shared script (xp = numpy or jax.numpy). Element-wise / gather only -> bit-identical on numpy and JAX.
# ---------------------------------------------------------------------------------------------------------------
def _hash(xp, seed, n):
    x = (xp.asarray(seed, dtype=xp.uint32) ^ (xp.arange(n, dtype=xp.uint32) * xp.uint32(0x9E3779B9))).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16)); x = (x * xp.uint32(0x7FEB352D)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(15)); x = (x * xp.uint32(0x846CA68B)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16))
    x = x ^ (xp.uint32(0x5BD1E995) * (x >> xp.uint32(24))).astype(xp.uint32)
    return x


def _mod(xp, d, m):
    return (d % xp.uint32(m)).astype(xp.int32)


def _try_place_20(xp, blk, rot, occ, gi, gj, G, th, has_20, t20_start, t20_count, d_idx, d_r, d_c):
    """Branchlessly attempt to place one 20x20 block (4 quarters) if all 4 cells are unoccupied."""
    r20 = _mod(xp, d_r, G - 1)
    c20 = _mod(xp, d_c, G - 1)
    in_20 = (gi >= r20) & (gi <= r20 + 1) & (gj >= c20) & (gj <= c20 + 1)
    # Safe count >= 1 for modulo
    cnt = xp.maximum(t20_count[th], xp.int32(1))
    b20_base = t20_start[th] + _mod(xp, d_idx, cnt) * xp.int32(4)
    can_place = has_20 & (~xp.any(occ & in_20))
    q = (gi - r20) * xp.int32(2) + (gj - c20)
    use = can_place & in_20
    blk = xp.where(use, b20_base + q, blk)
    rot = xp.where(use, xp.int32(0), rot)
    occ = occ | use
    return blk, rot, occ


def _script(xp, seed, h, w, n, theme, fair, table, sp_tab, t10_start, t10_count, t20_start, t20_count):
    assert h == w and h % BS == 0 and 2 <= h // BS <= 6, (h, w)
    assert n <= MAX_SPAWNS
    G = h // BS
    d = _hash(xp, seed, N_DRAWS)
    th = _mod(xp, d[0], 4) if theme < 0 else xp.asarray(theme, dtype=xp.int32)
    gi = xp.arange(G, dtype=xp.int32)[:, None] * xp.ones((1, G), dtype=xp.int32)
    gj = xp.ones((G, 1), dtype=xp.int32) * xp.arange(G, dtype=xp.int32)[None, :]
    k = gi * G + gj

    # 1. fillArea: real 10x10 OpenXcom blocks at their native rot=0 orientation
    blk = t10_start[th] + _mod(xp, d[32 + 2 * k], t10_count[th])
    rot = xp.zeros((G, G), dtype=xp.int32)

    # 2. addLine roads (URBAN only, matching mapScripts.rul URBAN: vertical 50%, horizontal 50%, else both)
    is_urban = th == xp.int32(2)
    rmode = _mod(xp, d[5], 4)  # 0,1 -> vert; 2 -> horiz; 3 -> both
    hroad = is_urban & ((rmode >= 2) | xp.asarray(fair))
    vroad = is_urban & ((rmode < 2) | (rmode == 3)) & (~xp.asarray(fair))
    rr = _mod(xp, d[6], G)
    rc = (1 + _mod(xp, d[7], G - 2)) if G >= 3 else xp.int32(1)
    on_h = hroad & (gi == rr)
    on_v = vroad & (gj == rc)
    on_road = on_h | on_v

    # 3. addCraft: real 20x10 Skyranger (2 stacked 10x10 blocks in col 0, rows cr..cr+1)
    cr = _mod(xp, d[1], G - 1) if G > 2 else xp.int32(0)
    is_craft_top = (gi == cr) & (gj == 0)
    is_craft_bot = (gi == cr + 1) & (gj == 0)
    is_craft = is_craft_top | is_craft_bot

    # 4. addUFO (scenario a, fair=False): small 10x10 (UFO_110) or medium 20x20 (UFO_120) in far half
    if G >= 4:
        med = _mod(xp, d[2], 2) == 1
        ur = xp.where(med, _mod(xp, d[3], G - 1), _mod(xp, d[3], G))
        uc = G // 2 + xp.where(med, _mod(xp, d[4], G - G // 2 - 1), _mod(xp, d[4], G - G // 2))
    else:
        med = xp.asarray(False)
        ur = _mod(xp, d[3], G)
        uc = G // 2 + _mod(xp, d[4], G - G // 2)
    in_m = med & (gi >= ur) & (gi <= ur + 1) & (gj >= uc) & (gj <= uc + 1)
    in_s = (~med) & (gi == ur) & (gj == uc)
    in_ufo = in_m | in_s

    # Symmetry mask for fair=True (column-major so col 0 craft is never overwritten)
    kc = gj * G + gi
    mir = kc > (G * G - 1 - kc)

    # 5. addBlock size=2 (real 20x20 blocks for forest/urban/mount on free 2x2 regions)
    occ = is_craft | on_road | xp.where(fair, mir, in_ufo)
    has_20 = (t20_count[th] > xp.int32(0)) & xp.asarray(G >= 3)
    if G >= 3:
        blk, rot, occ = _try_place_20(xp, blk, rot, occ, gi, gj, G, th, has_20, t20_start, t20_count, d[10], d[11], d[12])
        blk, rot, occ = _try_place_20(xp, blk, rot, occ, gi, gj, G, th, has_20, t20_start, t20_count, d[13], d[14], d[15])

    # 6. Stamp roads, craft, UFO
    road_id = xp.where(on_h & on_v, xp.int32(ROAD_X_ID), xp.where(on_v, xp.int32(ROAD_V_ID), xp.int32(ROAD_H_ID)))
    blk = xp.where(on_road, road_id, blk)
    rot = xp.where(on_road, xp.int32(0), rot)

    blk = xp.where(is_craft_top, xp.int32(CRAFT_ID), xp.where(is_craft_bot, xp.int32(CRAFT_ID + 1), blk))
    rot = xp.where(is_craft, xp.int32(0), rot)

    q_ufo = (gi - ur) * xp.int32(2) + (gj - uc)
    blk_a = xp.where(in_m, xp.int32(UFO_M_ID) + q_ufo, xp.where(in_s, xp.int32(UFO_S_ID), blk))
    rot_a = xp.where(in_ufo, xp.int32(0), rot)

    # 7. fair=True point-symmetric mirror (rotates 20x10 Skyranger cleanly to col G-1!)
    blk_f = xp.where(mir, blk[::-1, ::-1], blk)
    rot_f = xp.where(mir, (rot[::-1, ::-1] + xp.int32(2)) % xp.int32(4), rot)

    blk = xp.where(fair, blk_f, blk_a)
    rot = xp.where(fair, rot_f, rot_a)

    tiles = table[blk, rot]  # (G, G, 10, 10)
    terrain = tiles.transpose(0, 2, 1, 3).reshape(h, w)

    s0 = sp_tab[0][:n] + xp.stack([cr * BS, xp.asarray(0, dtype=xp.int32)])
    s1a = xp.where(med, sp_tab[2][:n], sp_tab[1][:n]) + xp.stack([ur * BS, uc * BS])
    s1f = (h - 1) - s0
    s1 = xp.where(fair, s1f, s1a)
    return terrain.astype(xp.uint8), s0.astype(xp.int32), s1.astype(xp.int32), th


def generate_oxc_map_np(seed, h, w, n, theme=-1, fair=False):
    """Numpy reference. Returns terrain (h,w) uint8, spawns0 (n,2), spawns1 (n,2) [y,x], theme."""
    with np.errstate(over="ignore"):
        t, s0, s1, th = _script(
            np, np.uint32(seed), h, w, n, theme, np.bool_(fair),
            BLOCK_TABLE, SPAWNS_NP, THEME_10_START, THEME_10_COUNT, THEME_20_START, THEME_20_COUNT,
        )
    return t, s0, s1, int(th)


def generate_oxc_map(seed, h, w, n, theme=-1, fair=False):
    """JAX version (jit/vmap friendly; bit-identical to generate_oxc_map_np)."""
    import jax.numpy as jnp
    return _script(
        jnp, jnp.asarray(seed, dtype=jnp.uint32), h, w, n, theme, jnp.asarray(fair),
        jnp.asarray(BLOCK_TABLE), jnp.asarray(SPAWNS_NP),
        jnp.asarray(THEME_10_START), jnp.asarray(THEME_10_COUNT),
        jnp.asarray(THEME_20_START), jnp.asarray(THEME_20_COUNT),
    )


def seed_from_key(key, eval_mode=False):
    """Episode seed from a reset PRNG key: train seeds < 2**31, eval seeds EVAL_SEED_BASE + (bits % N_EVAL_SEEDS)."""
    import jax, jax.numpy as jnp
    b = jax.random.bits(key, (), jnp.uint32)
    return jnp.where(eval_mode, jnp.uint32(EVAL_SEED_BASE) + b % jnp.uint32(N_EVAL_SEEDS), b & jnp.uint32(0x7FFFFFFF))


def register_oxc_real_presets(presets: dict, aliases: dict, default_squad_by_size: dict) -> None:
    """Append V5 oxc_real presets (called via V5 hook in core_config.py)."""
    presets["core_v5_oxcmaps"] = {
        "height": 40, "width": 40, "units_per_team": 8,
        "core_night": False, "world_shade": 0,
        "squad": default_squad_by_size[8],
        "map_gen": "oxc_real",
    }
    presets["core_v5_oxcmaps_fair"] = {
        "height": 40, "width": 40, "units_per_team": 8,
        "core_night": False, "world_shade": 0,
        "squad": default_squad_by_size[8],
        "map_gen": "oxc_real_fair",
    }
    aliases.update({
        "v5_oxcmaps": "core_v5_oxcmaps",
        "v5_oxcmaps_fair": "core_v5_oxcmaps_fair",
    })


# ---------------------------------------------------------------------------------------------------------------
# Metrics / debug (matching mapgen_blocks.py)
# ---------------------------------------------------------------------------------------------------------------
_DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def map_stats(t, cap=40):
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
    return dict(
        density=float((t != 0).mean()),
        full=float(block.mean()),
        half=float((t == 1).mean()),
        free_sight=float(np.mean(dist)),
        broken12=float(np.mean(broke)),
    )


def reachable_share(t, start):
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
