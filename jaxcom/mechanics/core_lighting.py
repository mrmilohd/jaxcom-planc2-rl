"""JaxCom-Core v4 Dynamic & Ambient Lighting: Day/Dusk/Night, Personal Light & Electro-Flares.

Follows OpenXcom's 3-layer tile lighting model (TileEngine.cpp:72-188 & Tile.cpp:423-456)
with JAX-friendly O(1) bitset visibility masks:

  - Layer 0 (Ambient / Sun):
      layer0 = max(0, 15 - world_shade)
      * Day   (`core_v4_day`):   world_shade = 0  (layer0 = 15 -> eff_shade = 0 everywhere)
      * Dusk  (`core_v4_dusk`):  world_shade = 7  (layer0 =  8 -> unlit eff_shade = 7)
      * Night (`core_v4_night`): world_shade = 12 (layer0 =  3 -> unlit eff_shade = 12)
  - Layer 1 (Terrain Lamps & Electro-Flares):
      layer1 = light_map  (static radial lamps from reset + dynamic Electro-Flares,
                           power = 15, radial falloff max(0, 15 - round(dist)))
  - Layer 2 (Unit Personal Light, when `params.enable_personal_light` is True):
      layer2 = max_u max(0, 15 - round(dist(tile, unit_pos[u])))
      * In `asymmetric_mode=True` (X-COM vs Aliens): conscious/alive Team 0 soldiers emit
        personal light (exact OpenXcom TileEngine.cpp:163-188); Team 1 aliens have darkvision.
      * In `asymmetric_mode=False` (mirrored Core human-vs-human): all alive/conscious
        units emit personal light symmetrically so mirrored matches stay fair.
  - Effective shade:
      eff_shade = clip(15 - max(layer0, layer1, layer2), 0, 15)

Per-light-level sight range table (`CORE_SIGHT_RANGE_BY_SHADE`, indexed by eff_shade 0..15):
  - eff_shade in 0..5   (Day / bright lit)  -> 20 tiles (MAX_VIEW_DISTANCE)
  - eff_shade in 6..9   (Dusk / penumbra)   -> 14 tiles (CORE_DUSK_VISION_DIST)
  - eff_shade in 10..15 (Night / dark)      ->  9 tiles (HUMAN_NIGHT_VISION_DIST)

Bitset representation:
  - `bright_bits` (`state.core_lit_bits`)  = pack(eff_shade <= 5) -> visible up to 20 tiles
  - `dusk_bits`   (`state.core_dusk_bits`) = pack(eff_shade <= 9) -> visible up to 14 tiles
  - Dark tiles (`eff_shade >= 10`)                                -> visible up to  9 tiles (r9_tbl[u])
  - Per-unit FoW = core_los_bits[u] & cone_tbl[u, f] & (bright_bits | (dusk_bits & r14_tbl[u]) | r9_tbl[u])
  - Zero ray marching; in Day mode (`world_shade <= 5`), all lighting attenuation is
    statically skipped.

Module-level JAX arrays are intentionally avoided (NumPy caches only) so importing this
module never initializes the JAX backend.
"""

from __future__ import annotations

import functools
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import EnvParams, EnvState
from jaxcom.mechanics.los import (
    MAX_VIEW_DISTANCE,
    MAX_DARKNESS_TO_SEE_UNITS,
    HUMAN_NIGHT_VISION_DIST,
)
from jaxcom.mechanics.combat import get_action_tu_cost
from jaxcom.mechanics.explosives import (
    GRENADE_THROW_TU_PCT,
    clamp_throw_to_wall,
    resolve_electro_flare,
)

# Exact OpenXcom lighting powers (TileEngine.cpp:166, STR_ELECTRO_FLARE)
CORE_PERSONAL_LIGHT_POWER: int = 15
CORE_FLARE_LIGHT_POWER: int = 15
CORE_STARTING_FLARES: int = 2
CORE_FLARE_THROW_DIST: int = 5

# Ambient shade presets
CORE_SHADE_DAY: int = 0
CORE_SHADE_DUSK: int = 7
CORE_SHADE_NIGHT: int = 12

# Shade tier boundaries and sight ranges (tiles)
CORE_BRIGHT_SHADE_MAX: int = 5                                  # eff_shade 0..5  -> 20 tiles
CORE_DUSK_SHADE_MIN: int = 6                                    # eff_shade 6..9  -> 14 tiles
CORE_DUSK_SHADE_MAX: int = int(MAX_DARKNESS_TO_SEE_UNITS)       # 9
CORE_NIGHT_SHADE_MIN: int = int(MAX_DARKNESS_TO_SEE_UNITS) + 1  # 10..15 -> 9 tiles

CORE_DAY_VISION_DIST: int = int(MAX_VIEW_DISTANCE)              # 20
CORE_DUSK_VISION_DIST: int = int(MAX_VIEW_DISTANCE)             # 20 (TileEngine.cpp:1743,1769-1783: 2-tier 0..9 -> 20, 10..15 -> 9)
CORE_NIGHT_VISION_DIST: int = int(HUMAN_NIGHT_VISION_DIST)      # 9

# Exact 16-entry per-shade sight-range lookup table (indexed by eff_shade in 0..15)
CORE_SIGHT_RANGE_BY_SHADE: tuple[int, ...] = (
    CORE_DAY_VISION_DIST,    # 0
    CORE_DAY_VISION_DIST,    # 1
    CORE_DAY_VISION_DIST,    # 2
    CORE_DAY_VISION_DIST,    # 3
    CORE_DAY_VISION_DIST,    # 4
    CORE_DAY_VISION_DIST,    # 5
    CORE_DUSK_VISION_DIST,   # 6
    CORE_DUSK_VISION_DIST,   # 7
    CORE_DUSK_VISION_DIST,   # 8
    CORE_DUSK_VISION_DIST,   # 9
    CORE_NIGHT_VISION_DIST,  # 10
    CORE_NIGHT_VISION_DIST,  # 11
    CORE_NIGHT_VISION_DIST,  # 12
    CORE_NIGHT_VISION_DIST,  # 13
    CORE_NIGHT_VISION_DIST,  # 14
    CORE_NIGHT_VISION_DIST,  # 15
)

_SIGHT_RANGE_SQ_NP = np.array([r * r for r in CORE_SIGHT_RANGE_BY_SHADE], dtype=np.int32)
_DIR_DY_NP = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)
_DIR_DX_NP = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32)


def is_core_lighting_v4(params: EnvParams) -> bool:
    """Static Python-level predicate: True iff Core v4 lighting is enabled."""
    return bool(getattr(params, "core_lighting_v4", False))


def is_core_flares_v4(params: EnvParams) -> bool:
    """Static Python-level predicate: True iff Core v4 electro-flares are enabled."""
    return is_core_lighting_v4(params) and bool(getattr(params, "core_enable_flares", False))


@functools.lru_cache(maxsize=32)
def range_bits_table_np(h: int, w: int, radius: int) -> np.ndarray:
    """Global constant uint32 (H*W, W_words): bitset of tiles with d^2 <= radius^2."""
    n = h * w
    nw = (n + 31) // 32
    ys = np.arange(n, dtype=np.int32) // w
    xs = np.arange(n, dtype=np.int32) % w
    dy = ys[None, :] - ys[:, None]
    dx = xs[None, :] - xs[:, None]
    m = ((dy * dy + dx * dx) <= int(radius * radius)).astype(np.uint32)
    pad = nw * 32 - n
    if pad > 0:
        m = np.pad(m, ((0, 0), (0, pad)), constant_values=0)
    m = m.reshape(n, nw, 32)
    shifts = np.arange(32, dtype=np.uint32)
    return np.bitwise_or.reduce(m << shifts[None, None, :], axis=-1)


@functools.lru_cache(maxsize=16)
def range14_bits_table_np(h: int, w: int) -> np.ndarray:
    """Global constant uint32 (H*W, W_words): exact dusk-vision range (d^2 <= 196) bitset."""
    return range_bits_table_np(h, w, CORE_DUSK_VISION_DIST)


def pack_bool_hw_to_bits(mask_hw: jnp.ndarray) -> jnp.ndarray:
    """Pack a (H, W) bool array into uint32 (W_words,) bitset."""
    h, w = mask_hw.shape
    n = h * w
    nw = (n + 31) // 32
    flat = mask_hw.reshape(-1).astype(jnp.uint32)
    pad = nw * 32 - n
    if pad > 0:
        flat = jnp.pad(flat, (0, pad), constant_values=jnp.uint32(0))
    shifts = jnp.arange(32, dtype=jnp.uint32)
    return jnp.sum(flat.reshape(nw, 32) << shifts[None, :], axis=-1, dtype=jnp.uint32)


def generate_core_v4_lamp_map(
    rng: jnp.ndarray,
    terrain: jnp.ndarray,
    world_shade: jnp.ndarray,
) -> jnp.ndarray:
    """Generate static per-episode radial street/flood lamps (int16 (H, W), 0..15).

    - In Day (`world_shade <= 5`): returns zeros (ambient sun is already 15).
    - In Dusk (`6 <= world_shade <= 9`): places stratified radial lamps (power=15,
      falloff max(0, 15 - round(dist))) creating bright 20-tile pockets amid 14-tile twilight.
    - In Night (`world_shade >= 10`): places stratified radial lamps creating bright 20-tile
      cores, 14-tile penumbras, and 9-tile dark flanking lanes.
    """
    h, w = terrain.shape
    n_lamps = 4 if h <= 20 else (5 if h <= 30 else 6)
    ys = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs = jnp.arange(w, dtype=jnp.int32)[None, :]

    k1, k2 = jax.random.split(rng)
    ly = jax.random.randint(k1, (n_lamps,), 2, max(3, h - 2))
    band_starts = jnp.linspace(2, max(3, w - 5), n_lamps).astype(jnp.int32)
    jitter_x = jax.random.randint(k2, (n_lamps,), -2, 3)
    lx = jnp.clip(band_starts + jitter_x, 2, max(2, w - 3))

    dy = ys[None, :, :] - ly[:, None, None]
    dx = xs[None, :, :] - lx[:, None, None]
    dist = jnp.round(jnp.sqrt((dy * dy + dx * dx).astype(jnp.float32))).astype(jnp.int32)
    lamp_light = jnp.max(jnp.maximum(jnp.int32(0), jnp.int32(CORE_FLARE_LIGHT_POWER) - dist), axis=0)
    use_lamps = jnp.asarray(world_shade, dtype=jnp.int32) >= jnp.int32(CORE_DUSK_SHADE_MIN)
    return jnp.where(use_lamps, lamp_light.astype(jnp.int16), jnp.zeros((h, w), dtype=jnp.int16))


def _core_personal_light_layer(
    h: int,
    w: int,
    unit_pos: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_alive: jnp.ndarray,
    asymmetric_mode: bool,
    unit_unconscious: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute (H, W) int32 Layer-2 personal light: max_u max(0, 15 - round(dist(tile, u)))."""
    conscious = unit_alive if unit_unconscious is None else (unit_alive & (~unit_unconscious))
    emit = (conscious & (unit_team == 0)) if asymmetric_mode else conscious
    use_i16 = max(h, w) <= 60
    dt = jnp.int16 if use_i16 else jnp.int32
    inf_d2 = dt(10000) if use_i16 else dt(1000000)
    ys = jnp.arange(h, dtype=dt)[None, :]
    xs = jnp.arange(w, dtype=dt)[None, :]
    dy = ys - unit_pos[:, 0:1].astype(dt)
    dx = xs - unit_pos[:, 1:2].astype(dt)
    dy2 = jnp.where(emit[:, None], dy * dy, inf_d2)
    dx2 = dx * dx
    min_d2 = jnp.min(dy2[:, :, None] + dx2[:, None, :], axis=0)
    dist = jnp.round(jnp.sqrt(min_d2.astype(jnp.float32))).astype(jnp.int32)
    return jnp.maximum(jnp.int32(0), jnp.int32(CORE_PERSONAL_LIGHT_POWER) - dist)


def compute_core_effective_shade(
    light_map: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_alive: jnp.ndarray,
    params: EnvParams,
    unit_unconscious: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute (H, W) int32 effective tile shade in [0, 15] for JaxCom-Core v4.

    Combines:
      - Layer 0: ambient sun light `max(0, 15 - world_shade)`
      - Layer 1: `light_map` (static lamps + thrown electro-flares)
      - Layer 2: personal light (when `params.enable_personal_light` is True)
    """
    h, w = light_map.shape
    ws = jnp.asarray(params.world_shade, dtype=jnp.int32)
    layer0 = jnp.maximum(jnp.int32(0), jnp.int32(15) - ws)
    layer1 = light_map.astype(jnp.int32)
    total_light = jnp.maximum(layer0, layer1)
    if params.enable_personal_light:
        layer2 = _core_personal_light_layer(
            h, w, unit_pos, unit_team, unit_alive, bool(params.asymmetric_mode),
            unit_unconscious=unit_unconscious,
        )
        total_light = jnp.maximum(total_light, layer2)
    return jnp.clip(jnp.int32(15) - total_light, jnp.int32(0), jnp.int32(15))


def compute_core_light_bitsets(
    eff_shade: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack (H, W) int32 `eff_shade` into `(bright_bits, dusk_bits)` uint32 `(W_words,)`.

    - `bright_bits`: bit t == 1 iff `eff_shade[t] <= 5` (visible up to 20 tiles)
    - `dusk_bits`:   bit t == 1 iff `eff_shade[t] <= 9` (visible up to 14 tiles)
    """
    bright_bits = pack_bool_hw_to_bits(eff_shade <= jnp.int32(CORE_BRIGHT_SHADE_MAX))
    dusk_bits = pack_bool_hw_to_bits(eff_shade <= jnp.int32(CORE_DUSK_SHADE_MAX))
    return bright_bits, dusk_bits


def sight_range_sq_for_shade(eff_shade: jnp.ndarray) -> jnp.ndarray:
    """O(1) lookup of squared sight range (400 / 196 / 81) for effective shade in 0..15."""
    tbl = jnp.asarray(_SIGHT_RANGE_SQ_NP, dtype=jnp.int32)
    return tbl[jnp.clip(eff_shade.astype(jnp.int32), jnp.int32(0), jnp.int32(15))]


def apply_core_lighting_fov_mask(
    bits: jnp.ndarray,
    u_flat: jnp.ndarray,
    h: int,
    w: int,
    bright_bits: jnp.ndarray,
    dusk_bits: jnp.ndarray,
    r9_tbl: jnp.ndarray,
    has_darkvision: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Apply exact 3-tier per-light-level sight range mask to unit LOS&cone bitset(s).

    - bright tiles (eff_shade <= 5): up to 20 tiles (bright_bits)
    - dusk tiles   (eff_shade <= 9): up to 14 tiles (dusk_bits & r14_tbl[u_flat])
    - dark tiles   (eff_shade >= 10): up to 9 tiles (r9_tbl[u_flat])
    """
    r14_tbl = jnp.asarray(range14_bits_table_np(h, w), dtype=jnp.uint32)
    lit_mask = bright_bits | (dusk_bits & r14_tbl[u_flat]) | r9_tbl[u_flat]
    masked = bits & lit_mask
    if has_darkvision is not None:
        dv = jnp.asarray(has_darkvision, dtype=jnp.bool_)
        if bits.ndim == 2:
            dv = dv[:, None]
        return jnp.where(dv, bits, masked)
    return masked


# ---------------------------------------------------------------------------
# Minimal Hook Entry Points (called from env.py, reaction.py, core_brutal_ai.py)
# ---------------------------------------------------------------------------

def init_core_lighting(
    rng: jnp.ndarray,
    terrain: jnp.ndarray,
    unit_pos: jnp.ndarray,
    unit_facing: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_alive: jnp.ndarray,
    core_los_bits: jnp.ndarray,
    params: EnvParams,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Reset hook: return `(light_map, unit_flares, core_lit_bits, core_dusk_bits, core_unit_vis_bits)`."""
    from jaxcom.mechanics.core_tables import unit_fov_bits

    h, w = terrain.shape
    light_map = generate_core_v4_lamp_map(rng, terrain, params.world_shade)
    n_flares = int(getattr(params, "core_starting_flares", CORE_STARTING_FLARES)) if is_core_flares_v4(params) else 0
    unit_flares = jnp.where(unit_alive, jnp.int32(n_flares), jnp.int32(0))

    eff_shade = compute_core_effective_shade(light_map, unit_pos, unit_team, unit_alive, params)
    bright_bits, dusk_bits = compute_core_light_bitsets(eff_shade)
    u_flats = unit_pos[:, 0] * jnp.int32(w) + unit_pos[:, 1]
    darkvis = (unit_team == 1) if params.asymmetric_mode else None
    uvis_bits = unit_fov_bits(
        core_los_bits, u_flats, unit_facing, unit_alive, h, w,
        core_lit_bits=bright_bits, is_night=True,
        core_dusk_bits=dusk_bits, has_darkvision=darkvis,
    )
    return light_map, unit_flares, bright_bits, dusk_bits, uvis_bits


def core_flare_mask(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    alive: jnp.ndarray,
    tu: jnp.ndarray,
    max_tu: jnp.ndarray,
) -> jnp.ndarray:
    """Action-mask hook for slot 12+4N (Throw Electro-Flare 5 tiles forward)."""
    if not is_core_flares_v4(params):
        return jnp.bool_(False)
    throw_tu = get_action_tu_cost(max_tu, jnp.int32(GRENADE_THROW_TU_PCT))
    is_dim = jnp.asarray(params.world_shade, dtype=jnp.int32) >= jnp.int32(CORE_DUSK_SHADE_MIN)
    return alive & is_dim & (state.unit_flares[uid] > jnp.int32(0)) & (tu >= throw_tu)


def resolve_core_flare_action(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    h: int,
    w: int,
) -> EnvState:
    """Step hook: throw an Electro-Flare 5 tiles forward along facing (clamped to walls)."""
    f = state.unit_facing[uid]
    p = state.unit_pos[uid]
    dir_dy = jnp.asarray(_DIR_DY_NP, dtype=jnp.int32)
    dir_dx = jnp.asarray(_DIR_DX_NP, dtype=jnp.int32)
    fy = jnp.clip(p[0] + dir_dy[f] * jnp.int32(CORE_FLARE_THROW_DIST), 0, h - 1)
    fx = jnp.clip(p[1] + dir_dx[f] * jnp.int32(CORE_FLARE_THROW_DIST), 0, w - 1)
    f_tgt = jnp.array([fy, fx], dtype=jnp.int32)
    if params.enable_throw_arc_block:
        f_tgt = clamp_throw_to_wall(state.terrain, p, f_tgt)
    return resolve_electro_flare(state, params, uid, f_tgt)


def refresh_core_lighting_bits(
    state: EnvState,
    params: EnvParams,
    h: int,
    w: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Step hook: recompute `(bright_bits, dusk_bits, core_unit_vis_bits)` for all units."""
    from jaxcom.mechanics.core_tables import unit_fov_bits

    eff_shade = compute_core_effective_shade(
        state.light_map, state.unit_pos, state.unit_team, state.unit_alive, params,
        unit_unconscious=state.unit_unconscious,
    )
    bright_bits, dusk_bits = compute_core_light_bitsets(eff_shade)
    all_flats = state.unit_pos[:, 0] * jnp.int32(w) + state.unit_pos[:, 1]
    darkvis = (state.unit_team == 1) if params.asymmetric_mode else None
    uvis_bits = unit_fov_bits(
        state.core_los_bits, all_flats, state.unit_facing, state.unit_alive, h, w,
        core_lit_bits=bright_bits, is_night=True,
        core_dusk_bits=dusk_bits, has_darkvision=darkvis,
    )
    return bright_bits, dusk_bits, uvis_bits


def core_retal_light_ok(
    state: EnvState,
    params: EnvParams,
    actor_pos: jnp.ndarray,
    d2: jnp.ndarray,
) -> jnp.ndarray:
    """Reaction-fire hook: check if each unit can see `actor_pos` by lighting range for retaliation.

    Computes effective shade ONLY at the single tile `actor_pos` (16 units vs 16*H*W full grid).
    """
    h, w = state.light_map.shape
    ws = jnp.asarray(params.world_shade, dtype=jnp.int32)
    layer0 = jnp.maximum(jnp.int32(0), jnp.int32(15) - ws)
    layer1 = state.light_map[actor_pos[0], actor_pos[1]].astype(jnp.int32)
    total_light = jnp.maximum(layer0, layer1)
    if params.enable_personal_light:
        conscious = (
            state.unit_alive
            if state.unit_unconscious is None
            else (state.unit_alive & (~state.unit_unconscious))
        )
        emit = (conscious & (state.unit_team == 0)) if bool(params.asymmetric_mode) else conscious
        use_i16 = max(h, w) <= 60
        dt = jnp.int16 if use_i16 else jnp.int32
        inf_d2 = dt(10000) if use_i16 else dt(1000000)
        dy = actor_pos[0].astype(dt) - state.unit_pos[:, 0].astype(dt)
        dx = actor_pos[1].astype(dt) - state.unit_pos[:, 1].astype(dt)
        min_d2 = jnp.min(jnp.where(emit, dy * dy + dx * dx, inf_d2))
        dist = jnp.round(jnp.sqrt(min_d2.astype(jnp.float32))).astype(jnp.int32)
        layer2 = jnp.maximum(jnp.int32(0), jnp.int32(CORE_PERSONAL_LIGHT_POWER) - dist)
        total_light = jnp.maximum(total_light, layer2)
    a_shade = jnp.clip(jnp.int32(15) - total_light, jnp.int32(0), jnp.int32(15))
    max_r2 = sight_range_sq_for_shade(a_shade)
    ok = d2 <= max_r2
    if params.asymmetric_mode:
        ok = ok | (state.unit_team == 1)
    return ok


def score_core_flare_action(
    eff_shade: jnp.ndarray,
    pos: jnp.ndarray,
    facing: jnp.ndarray,
    tu: jnp.ndarray,
    snap_tu: jnp.ndarray,
    any_e_known: jnp.ndarray,
    flare_legal: jnp.ndarray,
    h: int,
    w: int,
    neg_inf: jnp.ndarray,
) -> jnp.ndarray:
    """Core Brutal AI hook: score throwing an electro-flare 5 tiles forward in dusk/night."""
    dir_dy = jnp.asarray(_DIR_DY_NP, dtype=jnp.int32)
    dir_dx = jnp.asarray(_DIR_DX_NP, dtype=jnp.int32)
    fy = jnp.clip(pos[0] + dir_dy[facing] * jnp.int32(CORE_FLARE_THROW_DIST), 0, h - 1)
    fx = jnp.clip(pos[1] + dir_dx[facing] * jnp.int32(CORE_FLARE_THROW_DIST), 0, w - 1)
    tgt_shade = eff_shade[fy, fx]
    # Useful when landing tile is dark (>=10) or dusk (>=6) and unit still has TU to spare
    is_dark = tgt_shade >= jnp.int32(CORE_NIGHT_SHADE_MIN)
    is_dusk = tgt_shade >= jnp.int32(CORE_DUSK_SHADE_MIN)
    useful = (~any_e_known) & is_dusk & (tu >= snap_tu + jnp.int32(12))
    sc = jnp.where(is_dark, jnp.float32(55.0), jnp.float32(32.0))
    return jnp.where(flare_legal & useful, sc, neg_inf)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Oracle (for exact unit tests & verification)
# ---------------------------------------------------------------------------

def oracle_core_effective_shade_np(
    light_map: np.ndarray,
    unit_pos: np.ndarray,
    unit_team: np.ndarray,
    unit_alive: np.ndarray,
    world_shade: int,
    enable_personal_light: bool = True,
    asymmetric_mode: bool = False,
    unit_unconscious: np.ndarray | None = None,
) -> np.ndarray:
    """Pure-NumPy OpenXcom 3-layer effective shade reference oracle."""
    h, w = light_map.shape
    layer0 = np.full((h, w), max(0, 15 - int(world_shade)), dtype=np.int32)
    layer1 = np.asarray(light_map, dtype=np.int32)
    layer2 = np.zeros((h, w), dtype=np.int32)
    if enable_personal_light:
        ys = np.arange(h, dtype=np.int32)[:, None]
        xs = np.arange(w, dtype=np.int32)[None, :]
        for u in range(len(unit_alive)):
            if not bool(unit_alive[u]):
                continue
            if unit_unconscious is not None and bool(unit_unconscious[u]):
                continue
            if asymmetric_mode and int(unit_team[u]) != 0:
                continue
            uy, ux = int(unit_pos[u, 0]), int(unit_pos[u, 1])
            d = np.round(np.sqrt((ys - uy) ** 2 + (xs - ux) ** 2)).astype(np.int32)
            layer2 = np.maximum(layer2, np.maximum(0, CORE_PERSONAL_LIGHT_POWER - d))
    total = np.maximum(layer0, np.maximum(layer1, layer2))
    return np.clip(15 - total, 0, 15).astype(np.int32)


def oracle_sight_range_for_shade_np(eff_shade: np.ndarray) -> np.ndarray:
    """Pure-NumPy per-tile sight range (20 / 14 / 9) from effective shade 0..15."""
    s = np.clip(np.asarray(eff_shade, dtype=np.int32), 0, 15)
    lut = np.array(CORE_SIGHT_RANGE_BY_SHADE, dtype=np.int32)
    return lut[s]
