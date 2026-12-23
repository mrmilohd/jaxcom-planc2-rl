"""JaxCom-Core spawn rules: Craft landing zone, UFO interior + surroundings, and fair mirrored variant.

Follows OpenXcom / OXCE deployment semantics (`BattlescapeGenerator::deployXCOM` & `deployAliens`)
in a pure, fixed-shape, jit/vmap-friendly design with zero module-level JAX arrays and 100% bit-exact
parity between the pure-NumPy oracle (`resolve_core_spawns_np`) and JAX (`resolve_core_spawns`):

Modes (`core_spawn_mode` on `EnvParams`, default `"legacy"` = OFF):
  - `"legacy"`   : pass through raw mapgen spawns with fixed facings (2=East, 6=West). Default OFF so
                   all existing Core presets (`core_hard`, `core_ref`, etc.) and Full mode stay bit-exact.
  - `"craft_ufo"`:
      * Team 0 (Player): shuffled across the Craft landing-zone (LZ) open spawn tiles, facing out
        the craft ramp (`2`=East for col-0 craft, `6`=West for far-edge craft).
      * Team 1 (Enemy) : split into `n_interior` units inside the UFO (`round(n * ufo_interior_frac)`)
        and `n_exterior = n - n_interior` units in the UFO surroundings (open, non-trapped tiles
        in the exterior patrol ring around the UFO, strictly outside the UFO footprint and outside
        the Craft Turn-0 safe zone, with greedy spacing so exterior guards form a perimeter instead
        of clumping). Enemy units face toward the Craft LZ approach direction.
  - `"fair"`     :
      * Team 0 (Player): shuffled across the Craft LZ open spawn tiles, facing out the craft ramp.
      * Team 1 (Enemy) : exact 180-degree point-symmetric mirror `(H - 1 - y, W - 1 - x)` with
        exact 180-degree opposite facing `(facing0 + 4) % 8` (falling back safely to `spawns1[perm0]`
        if called on a non-point-symmetric map where a mirrored tile is not open).
  - `"auto"`     : resolves to `"fair"` for `blocks_fair*` maps, `"craft_ufo"` for `blocks*` maps,
                   and `"legacy"` for `buildings` / `skirmish` maps.

Module-level JAX arrays are intentionally avoided so importing never initializes the JAX backend.
"""

from __future__ import annotations

from typing import Any

import numpy as np

BS = 10  # OpenXcom MapBlock size (10x10)
TILE_OPEN = 0

CORE_SPAWN_MODES: tuple[str, ...] = ("legacy", "craft_ufo", "fair", "auto")


def resolve_core_spawn_mode(spawn_mode: str, map_gen: str) -> str:
    """Resolve static effective Core spawn mode ('legacy', 'craft_ufo', or 'fair')."""
    mode = str(spawn_mode).strip().lower()
    if mode not in CORE_SPAWN_MODES:
        raise ValueError(
            f"Unknown core_spawn_mode {spawn_mode!r}. Choose from {CORE_SPAWN_MODES}."
        )
    if mode != "auto":
        return mode
    mg = str(map_gen).strip().lower()
    if mg.startswith("blocks"):
        return "fair" if "fair" in mg else "craft_ufo"
    return "legacy"


def compute_ufo_interior_count(n: int, ufo_interior_frac: float) -> int:
    """Static Python integer count of Team 1 units spawned inside the UFO."""
    n = int(n)
    frac = float(ufo_interior_frac)
    if n <= 0 or frac <= 0.0:
        return 0
    if frac >= 1.0:
        return n
    k = int(round(n * frac))
    return max(1, min(n, k))


# ---------------------------------------------------------------------------
# Preset & Env Reset Hooks (called from core_config.py and env.py)
# ---------------------------------------------------------------------------
def register_core_spawn_presets(
    core_presets: dict[str, dict[str, Any]],
    core_preset_aliases: dict[str, str],
    default_squad_by_size: dict[int, tuple[int, ...]],
) -> None:
    """Append Core v4 spawn presets to CORE_PRESETS / CORE_PRESET_ALIASES (append-only)."""
    core_presets["core_v4_craft_ufo"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "map_gen": "blocks",
        "spawn_mode": "craft_ufo",
        "ufo_interior_frac": 0.5,
    }
    core_presets["core_v4_fair"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "map_gen": "blocks_fair",
        "spawn_mode": "fair",
        "ufo_interior_frac": 0.5,
    }
    core_preset_aliases["v4_craft_ufo"] = "core_v4_craft_ufo"
    core_preset_aliases["v4_fair"] = "core_v4_fair"
    core_preset_aliases["craft_ufo"] = "core_v4_craft_ufo"
    core_preset_aliases["fair"] = "core_v4_fair"


def apply_core_spawn_preset_kw(kw: dict[str, Any], spec: dict[str, Any], map_gen: str) -> None:
    """Apply spawn-preset fields to EnvParams kwargs; no-op for existing presets."""
    if "spawn_mode" in spec:
        kw["core_spawn_mode"] = str(spec["spawn_mode"])
    if "ufo_interior_frac" in spec:
        kw["core_ufo_interior_frac"] = float(spec["ufo_interior_frac"])
    if "map_gen" in spec and map_gen == "blocks_fair":
        kw["core_map_gen"] = str(spec["map_gen"])


def apply_core_spawns_hook(k_map, terrain, spawns0, spawns1, unit_pos, unit_facing, params):
    """Env reset hook: returns `(spawns0, spawns1, unit_pos, unit_facing)`.

    When `core_spawn_mode == "legacy"` (default OFF), returns inputs untouched with 0 extra JAX ops.
    """
    eff_mode = resolve_core_spawn_mode(
        getattr(params, "core_spawn_mode", "legacy"),
        getattr(params, "core_map_gen", "blocks_fair"),
    )
    if eff_mode == "legacy":
        return spawns0, spawns1, unit_pos, unit_facing
    import jax
    import jax.numpy as jnp

    sp_seed = jax.random.bits(jax.random.fold_in(k_map, 0x59A0), (), jnp.uint32)
    s0, s1, f0, f1 = resolve_core_spawns(
        sp_seed,
        terrain,
        spawns0,
        spawns1,
        mode=eff_mode,
        ufo_interior_frac=float(getattr(params, "core_ufo_interior_frac", 0.5)),
    )
    return s0, s1, jnp.concatenate([s0, s1], axis=0), jnp.concatenate([f0, f1], axis=0)


# ---------------------------------------------------------------------------
# Deterministic counter-hash (identical to mapgen_blocks.lowbias32)
# ---------------------------------------------------------------------------
def _hash_u32(xp, seed, count: int, salt: int = 0):
    s = (xp.asarray(seed, dtype=xp.uint32) ^ xp.uint32(salt)).astype(xp.uint32)
    x = (s ^ (xp.arange(count, dtype=xp.uint32) * xp.uint32(0x9E3779B9))).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16))
    x = (x * xp.uint32(0x7FEB352D)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(15))
    x = (x * xp.uint32(0x846CA68B)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16))
    x = x ^ (xp.uint32(0x5BD1E995) * (x >> xp.uint32(24))).astype(xp.uint32)
    return x


def _det_perm(xp, seed, n: int, salt: int):
    """Deterministic permutation of range(n), bit-exact across NumPy and JAX."""
    # Pack 24-bit hash in high bits and index in low 8 bits so keys are strictly unique (no tie ambiguity).
    h = _hash_u32(xp, seed, n, salt=salt)
    keys = ((h & xp.uint32(0x00FFFFFF)) << xp.uint32(8)) | xp.arange(n, dtype=xp.uint32)
    return xp.argsort(keys).astype(xp.int32)


def _dir_toward(xp, from_y, from_x, to_y, to_x):
    """Exact 8-way OpenXcom facing (0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW) from (from_y, from_x) to (to_y, to_x).

    Uses pure integer octant thresholds (tan(22.5 deg) ~= 5/12 = 0.4167 vs 0.4142) so NumPy and JAX
    agree bit-exactly without float rounding differences.
    """
    dy = (to_y - from_y).astype(xp.int32)
    dx = (to_x - from_x).astype(xp.int32)
    ay = xp.abs(dy)
    ax = xp.abs(dx)
    # Cardinal vs diagonal: diagonal iff min(ax, ay) * 12 > max(ax, ay) * 5
    is_diag = (xp.minimum(ax, ay) * xp.int32(12)) > (xp.maximum(ax, ay) * xp.int32(5))
    horiz = ax >= ay
    # Cardinal direction
    card = xp.where(
        horiz,
        xp.where(dx >= 0, xp.int32(2), xp.int32(6)),
        xp.where(dy >= 0, xp.int32(4), xp.int32(0)),
    )
    # Diagonal direction
    diag = xp.where(
        dy < 0,
        xp.where(dx >= 0, xp.int32(1), xp.int32(7)),
        xp.where(dx >= 0, xp.int32(3), xp.int32(5)),
    )
    return xp.where(is_diag, diag, card).astype(xp.int32)


def _infer_block_bbox(xp, spawns, h: int, w: int, allow_medium: bool):
    """Infer 10x10 (or 20x20 medium UFO) block bounding box [r0, r1) x [c0, c1) from spawn coordinates."""
    min_y = xp.min(spawns[:, 0])
    max_y = xp.max(spawns[:, 0])
    min_x = xp.min(spawns[:, 1])
    max_x = xp.max(spawns[:, 1])
    r0 = (min_y // xp.int32(BS)) * xp.int32(BS)
    c0 = (min_x // xp.int32(BS)) * xp.int32(BS)
    r1_raw = (max_y // xp.int32(BS) + xp.int32(1)) * xp.int32(BS)
    c1_raw = (max_x // xp.int32(BS) + xp.int32(1)) * xp.int32(BS)
    if allow_medium:
        is_med = ((r1_raw - r0) > xp.int32(BS)) | ((c1_raw - c0) > xp.int32(BS))
        span = xp.where(is_med, xp.int32(2 * BS), xp.int32(BS))
        r1 = xp.minimum(xp.int32(h), r0 + span)
        c1 = xp.minimum(xp.int32(w), c0 + span)
    else:
        r1 = xp.minimum(xp.int32(h), r0 + xp.int32(BS))
        c1 = xp.minimum(xp.int32(w), c0 + xp.int32(BS))
    return r0, r1, c0, c1


def _open_cardinal_neighbors(xp, is_open):
    """Count open 4-neighbors for every tile in `(H, W)` bool grid."""
    h, w = is_open.shape
    z_row = xp.zeros((1, w), dtype=xp.int32)
    z_col = xp.zeros((h, 1), dtype=xp.int32)
    oi = is_open.astype(xp.int32)
    up = xp.concatenate([z_row, oi[:-1, :]], axis=0)
    dn = xp.concatenate([oi[1:, :], z_row], axis=0)
    lt = xp.concatenate([z_col, oi[:, :-1]], axis=1)
    rt = xp.concatenate([oi[:, 1:], z_col], axis=1)
    return up + dn + lt + rt


def _resolve_impl(xp, seed, terrain, spawns0, spawns1, mode: str, ufo_interior_frac: float):
    """Shared NumPy/JAX Core spawn implementation (bit-exact across backends)."""
    h, w = int(terrain.shape[0]), int(terrain.shape[1])
    n = int(spawns0.shape[0])

    if mode == "legacy":
        f0 = xp.full((n,), 2, dtype=xp.int32)
        f1 = xp.full((n,), 6, dtype=xp.int32)
        return spawns0.astype(xp.int32), spawns1.astype(xp.int32), f0, f1

    # 1. Team 0: Craft landing zone — shuffle squad across the craft's open LZ spawn tiles
    #    so class slots (Rifle/Sniper/Shotgun) vary naturally across episodes.
    perm0 = _det_perm(xp, seed, n, salt=0xC4AF7001)
    s0 = spawns0[perm0].astype(xp.int32)

    # Craft bounding box & ramp-out facing (col-0 craft faces East=2; far-edge craft faces West=6)
    cr0, cr1, cc0, cc1 = _infer_block_bbox(xp, s0, h, w, allow_medium=False)
    craft_face = xp.where((cc0 + cc1) <= xp.int32(w), xp.int32(2), xp.int32(6))
    f0 = xp.broadcast_to(craft_face, (n,)).astype(xp.int32)

    if mode == "fair":
        # Exact 180-degree point-symmetric mirror for positions and facings
        s1_y = xp.int32(h - 1) - s0[:, 0]
        s1_x = xp.int32(w - 1) - s0[:, 1]
        s1_mir = xp.stack([s1_y, s1_x], axis=-1).astype(xp.int32)
        mir_open = xp.all(terrain[s1_y, s1_x] == xp.uint8(TILE_OPEN))
        s1 = xp.where(mir_open, s1_mir, spawns1[perm0].astype(xp.int32))
        f1 = ((f0 + xp.int32(4)) % xp.int32(8)).astype(xp.int32)
        return s0, s1, f0, f1

    # 2. Team 1 ("craft_ufo"): UFO interior + surrounding exterior patrol ring
    n_int = compute_ufo_interior_count(n, ufo_interior_frac)
    n_ext = n - n_int

    perm1 = _det_perm(xp, seed, n, salt=0x0F010002)
    s1_shuffled = spawns1[perm1].astype(xp.int32)

    if n_ext == 0:
        s1 = s1_shuffled
    else:
        ur0, ur1, uc0, uc1 = _infer_block_bbox(xp, spawns1, h, w, allow_medium=True)

        ys = xp.arange(h, dtype=xp.int32)[:, None]
        xs = xp.arange(w, dtype=xp.int32)[None, :]

        is_open = terrain == xp.uint8(TILE_OPEN)
        has_exit = _open_cardinal_neighbors(xp, is_open) >= xp.int32(2)

        in_craft = (ys >= cr0) & (ys < cr1) & (xs >= cc0) & (xs < cc1)
        in_ufo = (ys >= ur0) & (ys < ur1) & (xs >= uc0) & (xs < uc1)

        # Chebyshev distance to UFO bounding box (0 inside, >=1 outside)
        dy_ufo = xp.maximum(xp.int32(0), xp.maximum(ur0 - ys, ys - (ur1 - xp.int32(1))))
        dx_ufo = xp.maximum(xp.int32(0), xp.maximum(uc0 - xs, xs - (uc1 - xp.int32(1))))
        d_ufo = xp.maximum(dy_ufo, dx_ufo)

        # Chebyshev distance to Craft bounding box (0 inside, >=1 outside)
        dy_craft = xp.maximum(xp.int32(0), xp.maximum(cr0 - ys, ys - (cr1 - xp.int32(1))))
        dx_craft = xp.maximum(xp.int32(0), xp.maximum(cc0 - xs, xs - (cc1 - xp.int32(1))))
        d_craft = xp.maximum(dy_craft, dx_craft)

        # Ring radius & craft safe-zone distance scale cleanly with map size (20/30/40/50/60)
        ring_outer = xp.int32(10 if min(h, w) >= 40 else (8 if min(h, w) >= 30 else 6))
        safe_dist = xp.int32(max(4, min(10, w // 4)))

        # Priority tiers (higher = strictly preferred):
        #   Tier 4: open, non-trapped, outside UFO, in surrounding ring (1..ring_outer), outside craft safe zone
        #   Tier 3: open, non-trapped, outside UFO, outside craft safe zone (anywhere in far/mid map)
        #   Tier 2: open, outside UFO & outside craft block
        #   Tier 1: open, outside craft block (ultimate fallback on tiny/degenerate maps)
        #   Tier 0: invalid (wall / half-cover / closed door / inside craft)
        tier = xp.where(
            is_open & (~in_ufo) & (~in_craft) & (d_ufo >= xp.int32(1)) & (d_ufo <= ring_outer) & (d_craft >= safe_dist) & has_exit,
            xp.int32(4),
            xp.where(
                is_open & (~in_ufo) & (~in_craft) & (d_craft >= safe_dist) & has_exit,
                xp.int32(3),
                xp.where(
                    is_open & (~in_ufo) & (~in_craft),
                    xp.int32(2),
                    xp.where(is_open & (~in_craft), xp.int32(1), xp.int32(0)),
                ),
            ),
        )

        # Deterministic tie-breaking noise in [0, 32767] + unique flat tile index in low bits
        # Score fits cleanly in signed int32: max = 4 * 2^26 + 32767 * 2048 + 3600 < 2^30
        hw = h * w
        h_noise = (_hash_u32(xp, seed, hw, salt=0xE17E0003) & xp.uint32(0x7FFF)).astype(xp.int32)
        flat_idx = xp.arange(hw, dtype=xp.int32)
        base_score = (
            tier.reshape((hw,)) * xp.int32(1 << 26)
            + h_noise * xp.int32(1 << 11)
            + (flat_idx & xp.int32(0x7FF))
        )
        # Mask out invalid tiles (tier == 0) and any tile already occupied by s0 or interior s1
        neg_inf = xp.int32(-(1 << 30))
        scores = xp.where(tier.reshape((hw,)) > xp.int32(0), base_score, neg_inf)

        # Explicitly forbid s0 tiles and interior s1 tiles (safety guard even if blocks overlap)
        s0_flat = s0[:, 0] * xp.int32(w) + s0[:, 1]
        occ_s0 = xp.any(flat_idx[:, None] == s0_flat[None, :], axis=1)
        scores = xp.where(occ_s0, neg_inf, scores)
        if n_int > 0:
            s1_int = s1_shuffled[:n_int]
            s1i_flat = s1_int[:, 0] * xp.int32(w) + s1_int[:, 1]
            occ_s1i = xp.any(flat_idx[:, None] == s1i_flat[None, :], axis=1)
            scores = xp.where(occ_s1i, neg_inf, scores)

        flat_y = flat_idx // xp.int32(w)
        flat_x = flat_idx % xp.int32(w)

        # Static unrolled greedy selection (n_ext <= 12): picks highest-tier open surrounding tile,
        # marks it taken, and softly penalizes tiles within Chebyshev distance <= 2 so exterior
        # guards spread naturally around the UFO perimeter.
        ext_list = []
        spacing_pen = xp.int32(1 << 25)  # half a tier: prefers spreading within same tier, never drops to invalid
        for _ in range(n_ext):
            best = xp.argmax(scores).astype(xp.int32)
            by = best // xp.int32(w)
            bx = best % xp.int32(w)
            ext_list.append(xp.stack([by, bx], axis=0))
            is_best = flat_idx == best
            near_best = xp.maximum(xp.abs(flat_y - by), xp.abs(flat_x - bx)) <= xp.int32(2)
            scores = xp.where(
                is_best,
                neg_inf,
                xp.where(near_best & (scores > xp.int32(0)), xp.maximum(xp.int32(1), scores - spacing_pen), scores),
            )

        s1_ext = xp.stack(ext_list, axis=0).astype(xp.int32)
        if n_int > 0:
            s1 = xp.concatenate([s1_shuffled[:n_int], s1_ext], axis=0).astype(xp.int32)
        else:
            s1 = s1_ext

    # Enemy facing: face toward Craft LZ center (watching the player approach vector)
    craft_cy = (cr0 + cr1) // xp.int32(2)
    craft_cx = (cc0 + cc1) // xp.int32(2)
    f1 = _dir_toward(xp, s1[:, 0], s1[:, 1], craft_cy, craft_cx)
    return s0, s1, f0, f1


def resolve_core_spawns_np(
    seed: int,
    terrain: np.ndarray,
    spawns0: np.ndarray,
    spawns1: np.ndarray,
    *,
    mode: str = "craft_ufo",
    ufo_interior_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy oracle for Core spawn rules.

    Returns `(spawns0, spawns1, facing0, facing1)` as `int32` arrays of shapes
    `(n, 2), (n, 2), (n,), (n,)`.
    """
    with np.errstate(over="ignore"):
        return _resolve_impl(
            np,
            np.uint32(seed),
            np.asarray(terrain, dtype=np.uint8),
            np.asarray(spawns0, dtype=np.int32),
            np.asarray(spawns1, dtype=np.int32),
            mode=str(mode),
            ufo_interior_frac=float(ufo_interior_frac),
        )


def resolve_core_spawns(
    seed,
    terrain,
    spawns0,
    spawns1,
    *,
    mode: str = "craft_ufo",
    ufo_interior_frac: float = 0.5,
):
    """JAX jit/vmap-friendly Core spawn rules (bit-exact with `resolve_core_spawns_np`).

    Returns `(spawns0, spawns1, facing0, facing1)` as `jnp.int32` arrays of shapes
    `(n, 2), (n, 2), (n,), (n,)`.
    """
    import jax.numpy as jnp

    return _resolve_impl(
        jnp,
        jnp.asarray(seed, dtype=jnp.uint32),
        jnp.asarray(terrain, dtype=jnp.uint8),
        jnp.asarray(spawns0, dtype=jnp.int32),
        jnp.asarray(spawns1, dtype=jnp.int32),
        mode=str(mode),
        ufo_interior_frac=float(ufo_interior_frac),
    )
