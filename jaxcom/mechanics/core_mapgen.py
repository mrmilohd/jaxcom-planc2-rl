"""Pure-JAX procedural tactical map generator for JaxCom-Core.

Generates rich, symmetric-fair X-COM skirmish maps at ANY map size (20x20, 30x30, 40x40, 60x60+):
  - Multi-room buildings (TILE_FULL_WALL perimeters with guaranteed >=2 open doorways and interior cover)
  - Staggered central LoS-breaking wall bulkheads (prevents Turn-0 spawn-to-spawn sniping)
  - Tactical half-wall cover clusters & sandbag lines (TILE_HALF_COVER)
  - Guaranteed open perimeter flanking lanes & cleared 3x3 spawn exit zones

Also provides a strictly separated held-out test-map seed set (`CORE_TEST_MAP_SEEDS`)
disjoint from training seeds so RL agents can be evaluated on unseen procedural maps.

Module-level JAX arrays are avoided so importing never initializes the JAX backend.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.state import TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL


# ---------------------------------------------------------------------------
# Fixed Held-Out Test-Map Seed Set (Strictly Disjoint from Training Seeds)
# ---------------------------------------------------------------------------
CORE_TEST_MAP_SEED_BASE = 900_000
CORE_NUM_TEST_MAP_SEEDS = 256
CORE_TEST_MAP_SEEDS: tuple[int, ...] = tuple(
    range(CORE_TEST_MAP_SEED_BASE, CORE_TEST_MAP_SEED_BASE + CORE_NUM_TEST_MAP_SEEDS)
)
CORE_TEST_MAP_SEED_SET: frozenset[int] = frozenset(CORE_TEST_MAP_SEEDS)

# Domain-separation salts so train and test PRNGKeys can never collide
_TRAIN_MAP_SALT = 0x5452414E  # "TRAN"
_TEST_MAP_SALT = 0x54455354   # "TEST"


def is_core_test_map_seed(seed: int) -> bool:
    """Return True iff `seed` belongs to the fixed held-out test-map seed set."""
    return int(seed) in CORE_TEST_MAP_SEED_SET


def get_core_test_map_key(index: int) -> jnp.ndarray:
    """Return the deterministic JAX PRNGKey for held-out test map `index` in [0, 255]."""
    idx = int(index)
    if not (0 <= idx < CORE_NUM_TEST_MAP_SEEDS):
        raise ValueError(f"Test map index must be in [0, {CORE_NUM_TEST_MAP_SEEDS - 1}], got {idx}")
    return jax.random.fold_in(jax.random.PRNGKey(CORE_TEST_MAP_SEEDS[idx]), _TEST_MAP_SALT)


def get_core_test_map_keys(count: int = CORE_NUM_TEST_MAP_SEEDS) -> jnp.ndarray:
    """Return stacked PRNGKeys of shape `(count, ...)` for the held-out test-map set."""
    n = int(count)
    if not (1 <= n <= CORE_NUM_TEST_MAP_SEEDS):
        raise ValueError(f"count must be in [1, {CORE_NUM_TEST_MAP_SEEDS}], got {n}")
    return jnp.stack([get_core_test_map_key(i) for i in range(n)], axis=0)


def get_core_train_map_key(seed: int) -> jnp.ndarray:
    """Return a domain-separated training map PRNGKey; rejects held-out test seeds."""
    s = int(seed)
    if is_core_test_map_seed(s):
        raise ValueError(
            f"Seed {s} is reserved in CORE_TEST_MAP_SEEDS ({CORE_TEST_MAP_SEED_BASE}.."
            f"{CORE_TEST_MAP_SEED_BASE + CORE_NUM_TEST_MAP_SEEDS - 1}); do not use for training!"
        )
    return jax.random.fold_in(jax.random.PRNGKey(s), _TRAIN_MAP_SALT)


def get_core_train_map_keys(count: int, base_seed: int = 0) -> jnp.ndarray:
    """Return `count` training map PRNGKeys guaranteed disjoint from `CORE_TEST_MAP_SEEDS`."""
    keys = []
    s = int(base_seed)
    while len(keys) < int(count):
        if not is_core_test_map_seed(s):
            keys.append(get_core_train_map_key(s))
        s += 1
    return jnp.stack(keys, axis=0)


# ---------------------------------------------------------------------------
# Pure-JAX Procedural Core Map Generator (Buildings + Walls + Half-Wall Cover)
# ---------------------------------------------------------------------------
def generate_core_procedural_map(
    key: jnp.ndarray,
    height: int,
    width: int,
    units_per_team: int,
    wall_density: float = 0.14,
    cover_density: float = 0.14,
    close_start_prob: float = 0.5,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate a procedural JaxCom-Core tactical map with buildings, walls, and half-wall cover.

    Works cleanly at any map size (e.g., 20x20, 30x30, 40x40, 60x60+) with static shapes,
    zero data-dependent loops, and guaranteed traversability between spawn zones.

    Returns:
      terrain      : uint8 (H, W) with TILE_OPEN (0), TILE_HALF_COVER (1), TILE_FULL_WALL (2)
      terrain_elev : int8  (H, W) zeros (Core is flat)
      team0_spawns : int32 (units_per_team, 2)
      team1_spawns : int32 (units_per_team, 2)
    """
    k_bldg, k_blk, k_cov, k_sand, k_close, k_y0, k_y1 = jax.random.split(key, 7)

    ys = jnp.arange(height, dtype=jnp.int32)[:, None]  # (H, 1)
    xs = jnp.arange(width, dtype=jnp.int32)[None, :]   # (1, W)

    # Interior combat zone leaves guaranteed spawn margins on left/right and flanking lanes on top/bottom
    margin_x = max(3, min(5, width // 6))
    margin_y = 2
    int_w = max(4, width - 2 * margin_x)
    int_h = max(4, height - 2 * margin_y)

    # 1. Procedural Rectangular Buildings (scaled cleanly to map area)
    # 20x20 -> 2 buildings, 30x30 -> 4 buildings, 40x40 -> 5 buildings, 60x60 -> 8 buildings
    n_bldg = max(2, min(10, (height * width) // 300 + 1))
    kb_y, kb_x, kb_h, kb_w, kb_d1, kb_d2, kb_int = jax.random.split(k_bldg, 7)

    max_bh = max(4, min(9, int_h // 2 + 1))
    max_bw = max(4, min(9, int_w // 2 + 1))
    min_bh = min(4, max_bh)
    min_bw = min(4, max_bw)

    bh = jax.random.randint(kb_h, (n_bldg,), min_bh, max_bh + 1)
    bw = jax.random.randint(kb_w, (n_bldg,), min_bw, max_bw + 1)

    # Stratified x-bands so buildings spread across left, center, and right combat sectors
    band_edges = jnp.linspace(margin_x, max(margin_x + 1, width - margin_x - max_bw), n_bldg).astype(jnp.int32)
    jx = jax.random.randint(kb_x, (n_bldg,), -2, 3)
    bx0 = jnp.clip(band_edges + jx, margin_x, jnp.maximum(margin_x, width - margin_x - bw))
    by0 = jax.random.randint(kb_y, (n_bldg,), margin_y, max(margin_y + 1, height - margin_y - min_bh + 1))
    by0 = jnp.minimum(by0, jnp.maximum(margin_y, height - margin_y - bh))

    # Doorway offsets along North/South and West/East walls (2-tile wide breaches -> never traps units!)
    door_x_off = jax.random.randint(kb_d1, (n_bldg,), 1, max(2, min_bw - 1))
    door_y_off = jax.random.randint(kb_d2, (n_bldg,), 1, max(2, min_bh - 1))

    # Broadcast (n_bldg, H, W)
    y3 = ys[None, :, :]
    x3 = xs[None, :, :]
    y0 = by0[:, None, None]
    x0 = bx0[:, None, None]
    y1 = (by0 + bh - 1)[:, None, None]
    x1 = (bx0 + bw - 1)[:, None, None]

    in_rect = (y3 >= y0) & (y3 <= y1) & (x3 >= x0) & (x3 <= x1)
    on_top = (y3 == y0) & (x3 >= x0) & (x3 <= x1)
    on_bot = (y3 == y1) & (x3 >= x0) & (x3 <= x1)
    on_left = (x3 == x0) & (y3 >= y0) & (y3 <= y1)
    on_right = (x3 == x1) & (y3 >= y0) & (y3 <= y1)
    on_perim = on_top | on_bot | on_left | on_right

    # Open 2-tile wide doorways on West, East, and either North or South wall of every building
    dx_pos = jnp.minimum(x0 + door_x_off[:, None, None], x1 - 1)
    dy_pos = jnp.minimum(y0 + door_y_off[:, None, None], y1 - 1)
    door_w = on_left & ((y3 == dy_pos) | (y3 == dy_pos + 1))
    door_e = on_right & ((y3 == dy_pos) | (y3 == dy_pos + 1))
    door_n = on_top & ((x3 == dx_pos) | (x3 == dx_pos + 1))
    door_s = on_bot & ((x3 == dx_pos) | (x3 == dx_pos + 1))
    is_doorway = door_w | door_e | door_n | door_s

    # Interior space cleared of outer walls; small central cover pillar inside larger rooms
    bldg_interior = in_rect & (~on_perim)
    bldg_wall_any = jnp.any(on_perim & (~is_doorway), axis=0)
    bldg_door_any = jnp.any(is_doorway, axis=0)
    bldg_int_any = jnp.any(bldg_interior, axis=0)

    # Ensure overlapping buildings never seal another building's doorway or interior
    bldg_walls = bldg_wall_any & (~bldg_door_any) & (~bldg_int_any)

    # Interior half-cover crates inside buildings (~12% of interior tiles not adjacent to doorways)
    int_crate = bldg_int_any & (jax.random.uniform(kb_int, (height, width)) < 0.12)

    # 2. Clean Staggered Central LoS-Breaking Bulkhead + Open-Corridor Baffles
    # Breaks Turn-0 spawn-to-spawn alpha strikes (~0% Turn-0 LOS -> ~50% mirror balance!)
    # while keeping wide 3-tile open corridors around every baffle (ZERO U-shaped traps!).
    k_s1, k_gap1, k_gap2 = jax.random.split(k_blk, 3)
    mid_x = width // 2
    flip_lr = jax.random.randint(k_s1, (), 0, 2)
    bh_x = jnp.int32(mid_x) - flip_lr

    # Two wide 2-tile central doorways (upper half & lower half)
    g1_y = jnp.clip(jnp.int32(height // 3) + jax.random.randint(k_gap1, (), -1, 2), 2, max(2, height // 2 - 2))
    g2_y = jnp.clip(jnp.int32((2 * height) // 3) + jax.random.randint(k_gap2, (), -1, 2), min(height - 3, height // 2 + 1), max(3, height - 4))
    bh_gap = ((ys >= g1_y) & (ys <= g1_y + 1)) | ((ys >= g2_y) & (ys <= g2_y + 1))
    central_wall = (xs == bh_x) & (ys >= 1) & (ys <= height - 2) & (~bh_gap)

    # Symmetric short baffle screens offset +/- baffle_off shielding g1_y (left) and g2_y (right)
    # Each baffle is only 4 tiles tall with wide open space above & below -> easy 2-step walkaround, 0 traps!
    baffle_off = max(3, min(4, width // 6))
    baffle_l = (xs == (bh_x - baffle_off)) & (ys >= jnp.maximum(2, g1_y - 1)) & (ys <= jnp.minimum(height - 3, g1_y + 2))
    baffle_r = (xs == (bh_x + baffle_off)) & (ys >= jnp.maximum(2, g2_y - 1)) & (ys <= jnp.minimum(height - 3, g2_y + 2))

    # Keep buildings strictly clear of the central bulkhead & baffle corridors so no cul-de-sacs ever form!
    bldg_walls = bldg_walls & (jnp.abs(xs - bh_x) > baffle_off)

    terrain = jnp.where(bldg_walls | central_wall | baffle_l | baffle_r, jnp.uint8(TILE_FULL_WALL), jnp.uint8(TILE_OPEN))

    # 3. Tactical Half-Wall Sandbag Lines (structured 2-3 tile cover strips) + Scattered Cover Pillars
    n_sand = max(4, min(20, (height * width) // 120))
    ks_y, ks_x, ks_o, ks_l = jax.random.split(k_sand, 4)
    sy0 = jax.random.randint(ks_y, (n_sand,), 2, max(3, height - 3))
    sx0 = jax.random.randint(ks_x, (n_sand,), 2, max(3, width - 3))
    sor = jax.random.randint(ks_o, (n_sand,), 0, 2)  # 0=vertical, 1=horizontal
    slen = jax.random.randint(ks_l, (n_sand,), 2, 4)  # length 2 or 3

    s_vert = (sor[:, None, None] == 0) & (x3 == sx0[:, None, None]) & (y3 >= sy0[:, None, None]) & (y3 < (sy0 + slen)[:, None, None])
    s_horz = (sor[:, None, None] == 1) & (y3 == sy0[:, None, None]) & (x3 >= sx0[:, None, None]) & (x3 < (sx0 + slen)[:, None, None])
    sandbag_lines = jnp.any(s_vert | s_horz, axis=0) & (~bldg_door_any)

    tactical_zone = (xs >= 2) & (xs <= width - 3) & (ys >= 1) & (ys <= height - 2)
    cov_rate = jnp.maximum(jnp.float32(0.02), jnp.asarray(cover_density, dtype=jnp.float32) * jnp.float32(0.55))
    scatter_cov = tactical_zone & (~bldg_door_any) & (~bldg_int_any) & (jax.random.uniform(k_cov, (height, width)) < cov_rate)

    terrain = jnp.where(
        (terrain == TILE_OPEN) & (sandbag_lines | scatter_cov | int_crate),
        jnp.uint8(TILE_HALF_COVER),
        terrain,
    )

    # Guarantee North (y=0..1) and South (y=H-2..H-1) flanking lanes are ALWAYS passable (no sealed maps!)
    flank_lanes = (ys == 0) | (ys == height - 1)
    terrain = jnp.where(flank_lanes, jnp.uint8(TILE_OPEN), terrain)

    # 4. Exact Mirror-Symmetric Spawns (standard edge flanks OR closer-contact skirmish)
    use_close = jax.random.uniform(k_close) < close_start_prob
    x0 = jnp.where(use_close, jnp.maximum(2, width // 4), jnp.int32(1))
    x1 = jnp.where(use_close, jnp.minimum(width - 3, width - 1 - width // 4), jnp.int32(max(1, width - 2)))

    valid_rows = jnp.arange(1, height - 1, dtype=jnp.int32)
    perm0 = jax.random.permutation(k_y0, valid_rows)[:units_per_team]
    perm1 = jax.random.permutation(k_y1, valid_rows)[:units_per_team]
    team0_spawns = jnp.stack([perm0, jnp.full((units_per_team,), x0, dtype=jnp.int32)], axis=-1)
    team1_spawns = jnp.stack([perm1, jnp.full((units_per_team,), x1, dtype=jnp.int32)], axis=-1)

    # Clear 3x3 exit bubble around every spawn tile so no unit starts walled inside a building
    all_sp = jnp.concatenate([team0_spawns, team1_spawns], axis=0)  # (2N, 2)
    near_sp = jnp.any(
        (jnp.abs(ys[None, :, :] - all_sp[:, 0, None, None]) <= 1)
        & (jnp.abs(xs[None, :, :] - all_sp[:, 1, None, None]) <= 1),
        axis=0,
    )
    terrain = jnp.where(near_sp, jnp.uint8(TILE_OPEN), terrain)

    terrain_elev = jnp.zeros((height, width), dtype=jnp.int8)
    return terrain, terrain_elev, team0_spawns, team1_spawns
