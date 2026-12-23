"""Full Xilmi Brutal-OXCE `brutalThink` port for JaxCom-Core (`EnvParams.core_brutal_full`, default OFF).

Specification and C++ line citations: `trainspeed/BRUTAL_SPEC.md`.
Source: `~/autoresearch/jxaudit/Xilmi_OpenXcom/src/Battlescape/AIModule.cpp`
  - `AIModule::brutalThink` (:3189-4596)
  - `AIModule::brutalSelectSpottedUnitForSniper` (:4602-4686)
  - `AIModule::brutalScoreFiringMode` (:5121-5408) and `brutalExplosiveEfficacy` (:5419-5501), ported line by line
  - `AIModule::damagePotential` (:6917-7200)
  - `AIModule::getReachableBy` (:6569-6603)
  - `AIModule::getNewTileIDToLookForEnemy` (:6132-6158)

Key properties:
  - TU-bounded reachability over EVERY reachable tile (4/6 costs, plus kneel stand-up / turn / terrain TU),
    computed once per unit activation and cached as a multi-step walk plan in `state.core_ai_mem` (`BrutalMem`).
  - Best attack position over all TU-reachable tiles with enough TU left to fire (`attackScore = remTU * dmgPot`).
  - Peek, fire and retreat to cover via TU reservation (`hide_tu_reserve` / `lastStepCost`).
  - End-of-turn cover and exposure (`greatCoverScore`, `goodCoverScore`, `fallbackScore`) against known and
    guessed enemies using `enemyReachable` and exact `core_los_bits` bitset intersection for `discoverThreat == 0`.
  - Strict Fog-of-War legal tracking of last-seen and guessed enemy positions (zero hidden info leaks).
  - Xilmi unit ordering (doorway priority, then reachable tile count, then distance to known/guessed enemies).
  - Fixed shapes everywhere; zero per-step ray marching (uses `core_los_bits` and `core_walk_adj`).
"""

from __future__ import annotations

import functools
import numpy as np
import jax
import jax.numpy as jnp
from flax import struct

from jaxcom.core_config import CORE_RELOAD_TU, CORE_WPN_KNEEL_PCT
from jaxcom.mechanics.combat import (
    SIDE_FRONT,
    SIDE_LEFT,
    SIDE_REAR,
    SIDE_RIGHT,
    get_action_tu_cost,
)
from jaxcom.mechanics.core_tables import n_words, test_bit
from jaxcom.mechanics.explosives import GRENADE_MAX_RANGE, HE_GRENADE_POWER
from jaxcom.mechanics.los import (
    HUMAN_NIGHT_VISION_DIST,
    MAX_VIEW_DISTANCE,
    direction_from_delta,
    turn_steps,
)
from jaxcom.mechanics.reaction import reaction_score
from jaxcom.state import EnvParams, EnvState, TILE_FULL_WALL, TILE_HALF_COVER, TILE_OPEN, TILE_DOOR_CLOSED

# ---------------------------------------------------------------------------
# Pure-NumPy constants (zero module-level JAX arrays!)
# ---------------------------------------------------------------------------
_DIR_DY_NP = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)
_DIR_DX_NP = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32)
_MOVE_TU_8_NP = np.array([4, 6, 4, 6, 4, 6, 4, 6], dtype=np.int32)
_MAX_PLAN_STEPS = 64  # >= longest TU-reachable path (max TU 255 / 4 TU per step)
_INF_I16 = 20000
_DOOR_OPEN_TU = 0  # Vanilla X-COM 1: walking through a normal door costs 0 extra TU (TileEngine.cpp:4646-4661, Pathfinding.cpp:585-608)
_FAST_TOPK = 32


def _fast_visc(params: EnvParams) -> bool:
    """FAST-1: drop C++ _visibilityCache corner-rounding side-effect (AIModule.cpp:6642-6648)."""
    return bool(getattr(params, "core_brutal_fast", False) or getattr(params, "brutal_fast_visc", False))


def _fast_ties(params: EnvParams) -> bool:
    """FAST-2: (cost, flat) tie-break + GPU-parallel Bellman-Ford instead of serial Dijkstra + GCC std::sort."""
    return bool(getattr(params, "core_brutal_fast", False) or getattr(params, "brutal_fast_ties", False))


def _fast_2d(params: EnvParams) -> bool:
    """FAST-3: 2D tile-level sight in Phase-2 reasoning + enemy-tile-only grenades (env.step stays 3D)."""
    return bool(getattr(params, "core_brutal_fast", False) or getattr(params, "brutal_fast_2d", False))


def _fast_scout_topk(params: EnvParams) -> bool:
    """FAST-4: binary popcount exploration + top-K=32 candidate scoring in Phase-2."""
    return bool(getattr(params, "core_brutal_fast", False) or getattr(params, "brutal_fast_scout_topk", False))


def _topk_mask(mask: jnp.ndarray, score: jnp.ndarray, k: int = _FAST_TOPK) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return `(keep_mask (T,), idxs (K,), valid (K,))` selecting up to `k` highest-scoring True entries of `mask`."""
    n_t = mask.shape[0]
    kk = min(int(k), int(n_t))
    key = jnp.where(mask, score.astype(jnp.float32), jnp.float32(-1e30))
    vals, idxs = jax.lax.top_k(key, kk)
    valid = vals > jnp.float32(-1e29)
    keep = jnp.zeros((n_t,), dtype=jnp.bool_).at[idxs].max(valid)
    return keep, idxs.astype(jnp.int32), valid


def _discover_threat_subset(
    los_bits: jnp.ndarray,
    idxs: jnp.ndarray,
    valid: jnp.ndarray,
    er_val: jnp.ndarray,
    tile_y: jnp.ndarray,
    tile_x: jnp.ndarray,
    w: int,
) -> jnp.ndarray:
    """Exact 2D `discoverThreat` (`AIModule.cpp:4089-4104`) evaluated ONLY on the `K` tiles `idxs`."""
    n_tiles = er_val.shape[0]
    nw = los_bits.shape[1]
    pad = nw * 32 - n_tiles
    val = jnp.pad(er_val.astype(jnp.float32), (0, pad)).reshape(nw, 32)
    src = jnp.arange(nw * 32, dtype=jnp.int32).reshape(nw, 32)
    sy = (src // jnp.int32(w)).astype(jnp.float32)
    sx = (src % jnp.int32(w)).astype(jnp.float32)
    shifts = jnp.arange(32, dtype=jnp.uint32)
    los_k = los_bits[idxs]  # (K, nw)
    ty_k = tile_y[idxs].astype(jnp.float32)[:, None]
    tx_k = tile_x[idxs].astype(jnp.float32)[:, None]

    def body(best, j):
        bits = ((los_k[:, j][:, None] >> shifts[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
        d = jnp.sqrt((ty_k - sy[j][None, :]) ** 2 + (tx_k - sx[j][None, :]) ** 2)
        v = jnp.where(bits & (val[j][None, :] > jnp.float32(0.0)), val[j][None, :] / (d + jnp.float32(1.0)), jnp.float32(0.0))
        return jnp.maximum(best, jnp.max(v, axis=1)), None

    dt_k, _ = jax.lax.scan(body, jnp.zeros((idxs.shape[0],), jnp.float32), jnp.arange(nw))
    return jnp.zeros((n_tiles,), dtype=jnp.float32).at[idxs].set(jnp.where(valid, dt_k, jnp.float32(0.0)))


def _fast_reachable_nodes(
    start_pos: jnp.ndarray,
    wadj: jnp.ndarray,
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    blocked: jnp.ndarray | None = None,
    tile_rf_vis: jnp.ndarray | None = None,
    active: jnp.ndarray | None = None,
    max_tu: jnp.ndarray | None = None,
    static_in_ok: jnp.ndarray | None = None,
    static_in_wc: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """FAST-2 (`brutal_fast_ties`): GPU-parallel Bellman-Ford + `(cost, flat)` node ordering (no Dijkstra, no introsort)."""
    h, w = terrain.shape
    n_tiles = h * w
    inf = jnp.int16(_INF_I16)
    sy, sx = start_pos[0].astype(jnp.int32), start_pos[1].astype(jnp.int32)

    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_fast_reachable_nodes

    if (static_in_ok is not None) and (static_in_wc is not None) and pallas_brutal_full_enabled():
        free = unit_grid < jnp.int8(0)
        if blocked is not None:
            free = free & (~blocked)
        free = free.at[sy, sx].set(True)
        in_ok_bits = jnp.where(free, static_in_ok, jnp.uint8(0))
        in_wc_bits = static_in_wc
        c0 = jnp.full((h, w), inf, dtype=jnp.int16).at[sy, sx].set(jnp.int16(0))
        p0 = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
        v0 = jnp.zeros((h, w), dtype=jnp.int16)
        rf_flat = tile_rf_vis.reshape(-1).astype(jnp.int16) if tile_rf_vis is not None else jnp.zeros((n_tiles,), dtype=jnp.int16)
        m_it = min(48, n_tiles) if max_tu is not None else min(128, n_tiles)
        return pallas_fast_reachable_nodes(
            c0, p0, v0, in_ok_bits, in_wc_bits, rf_flat, h, w,
            active=active, max_iters=m_it, max_tu=max_tu,
        )

    door = terrain == jnp.uint8(TILE_DOOR_CLOSED)
    wl_d = (terrain == jnp.uint8(TILE_FULL_WALL)) | door
    wl_dp = jnp.pad(wl_d, 1, constant_values=True)
    is_w_door = door & wl_dp[0:h, 1 : w + 1] & wl_dp[2 : h + 2, 1 : w + 1]
    is_n_door = door & (~is_w_door)
    w_dp = jnp.pad(is_w_door, 1, constant_values=False)
    n_dp = jnp.pad(is_n_door, 1, constant_values=False)
    is_open = (terrain == jnp.uint8(TILE_OPEN)) | door
    free = is_open & (unit_grid < jnp.int8(0))
    if blocked is not None:
        free = free & (~blocked)
    free = free.at[sy, sx].set(True)

    door_p = jnp.pad(door, 1, constant_values=False)
    open_p = jnp.pad(is_open, 1, constant_values=False)
    wadj_i = wadj.astype(jnp.int32)
    for d in range(8):
        sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
        add = is_open & open_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w] & (door | door_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w])
        if sdy != 0 and sdx != 0:
            add = add & (~wl_dp[1 + sdy : 1 + sdy + h, 1 : 1 + w]) & (~wl_dp[1 : 1 + h, 1 + sdx : 1 + sdx + w])
        wadj_i = wadj_i | (add.astype(jnp.int32) << jnp.int32(d))

    if pallas_brutal_full_enabled():
        wp = jnp.pad(wadj_i, 1, constant_values=jnp.int32(0))
        in_ok_bits = jnp.zeros((h, w), dtype=jnp.uint8)
        in_wc_bits = jnp.zeros((h, w), dtype=jnp.uint8)
        for d in range(8):
            sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
            src_w = wp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
            ok = (((src_w >> jnp.int32(d)) & jnp.int32(1)) != 0) & free
            in_ok_bits = in_ok_bits | (ok.astype(jnp.uint8) << jnp.uint8(d))
            wh = jnp.zeros((h, w), dtype=jnp.bool_)
            if d in (0, 1, 7):
                wh = wh | n_dp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
            if d in (2, 1, 3):
                wh = wh | is_w_door
            if d in (4, 3, 5):
                wh = wh | is_n_door
            if d in (6, 5, 7):
                wh = wh | w_dp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
            in_wc_bits = in_wc_bits | (wh.astype(jnp.uint8) << jnp.uint8(d))
        c0 = jnp.full((h, w), inf, dtype=jnp.int16).at[sy, sx].set(jnp.int16(0))
        p0 = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
        v0 = jnp.zeros((h, w), dtype=jnp.int16)
        rf_flat = tile_rf_vis.reshape(-1).astype(jnp.int16) if tile_rf_vis is not None else jnp.zeros((n_tiles,), dtype=jnp.int16)
        m_it = min(48, n_tiles) if max_tu is not None else min(128, n_tiles)
        return pallas_fast_reachable_nodes(
            c0, p0, v0, in_ok_bits, in_wc_bits, rf_flat, h, w,
            active=active, max_iters=m_it, max_tu=max_tu,
        )

    # CPU / pure-JAX fallback: identical Bellman-Ford relaxation + (cost, flat) node_ord
    cost_m, pdir_m, cvis_m = _tu_reach_map(
        start_pos, jnp.int32(0), jnp.bool_(False), wadj, terrain, unit_grid,
        iters=n_tiles, ignore_units=False, free_walk_turn=True, kneel_standup=False,
        tile_rf_vis=tile_rf_vis, need_parent=True, blocked=blocked, tie_break=False,
        max_tu=jnp.where(jnp.asarray(active, dtype=jnp.bool_), jnp.int32(_INF_I16), jnp.int32(-1)) if active is not None else None,
    )
    en_m = jnp.where(cost_m < inf, cost_m >> jnp.int16(1), inf)
    all_t = jnp.arange(n_tiles, dtype=jnp.int32)
    nord = jnp.minimum(cost_m.reshape(-1).astype(jnp.int32), jnp.int32(_INF_I16)) * jnp.int32(n_tiles) + all_t
    return cost_m, pdir_m, en_m, cvis_m, nord


@struct.dataclass
class BrutalMem:
    """Fixed-shape per-episode memory & cached plan for `core_brutal_full`."""

    # Per-team, per-enemy-slot Fog-legal tracking: (2, N)
    last_seen_flat: jnp.ndarray      # int32 (2, N), -1 if never spotted & no guess yet
    turns_since_seen: jnp.ndarray    # int16 (2, N), 0 when seen this turn
    # Per-team tile exploration turn: (2, H*W)
    last_explored_turn: jnp.ndarray  # int16 (2, H*W), 0 = never seen, turn_count+1 = seen on turn
    # Per-team, per-ally-slot turn execution state: (2, N)
    unit_done: jnp.ndarray           # bool  (2, N), setWantToEndTurn
    allowed_attack: jnp.ndarray      # bool  (2, N), _allowedToCheckAttack
    hide_tu_reserve: jnp.ndarray     # int16 (2, N), _tuCostToReachClosestPositionToBreakLos (-1=none)
    tu_at_reserve: jnp.ndarray       # int16 (2, N), _tuWhenChecking
    contact: jnp.ndarray             # bool  (2, N), unit was in contact this turn
    # Cached multi-step execution plan for currently active team/unit
    active_u: jnp.ndarray            # int8  (), local unit index 0..N-1 (-1=none)
    plan_active: jnp.ndarray         # bool  (), True when cached plan_next_action is valid
    plan_next_action: jnp.ndarray    # int32 (), cached atomic action to emit in O(1)
    plan_expected_pos: jnp.ndarray   # int32 (2,), expected pos of active_u for cache hit
    plan_expected_tu: jnp.ndarray    # int32 (), expected tu of active_u for cache hit
    plan_dirs: jnp.ndarray           # int8  (MAX_PLAN_STEPS,), cached move directions 0..7
    plan_len: jnp.ndarray            # int8  (), number of steps in plan_dirs
    plan_idx: jnp.ndarray            # int8  (), next step index in plan_dirs
    plan_final_facing: jnp.ndarray   # int8  (), -1 or 0..7 facing after walk
    plan_end_after: jnp.ndarray      # bool  (), mark unit_done after walk + facing
    plan_allow_attack_after: jnp.ndarray  # bool (), set allowed_attack=True on arrival
    plan_hide_reserve: jnp.ndarray   # int16 (), hide_tu_reserve to apply on arrival
    # Turn / team transition detection
    turn_seen: jnp.ndarray           # int16 ()
    team_seen: jnp.ndarray           # int8  ()
    prev_vis_enemy_mask: jnp.ndarray # bool  (2, N), enemy visibility at last step (detect new spots)
    # brutalGrenadeAction target tile (flat y*W+x) of a cached HE throw, -1 = throw at the slot's enemy.
    # Default None: memories pickled before this field load with None and are treated as -1 (_norm_tt).
    plan_throw_tile: jnp.ndarray = None  # int32 ()


@struct.dataclass
class BrutalEnemyCache:
    """Explicit per-team-turn enemy-side cache for `core_brutal_full` (ported from `nbr_follow`).

    Kept separate from `EnvState` so `EnvState`'s PyTree leaves & checksums stay 100% identical
    to `exact_v1`. Shared across all ~8 acting units during a Brutal team turn and invalidated
    per-component / per-enemy-slot whenever any dependency changes (turn/team switch, terrain
    change, enemy death/guess change, or enemy facing change from reaction fire).

    When initialized with `fast_mode=True` (for Brutal-Fast), exact-only arrays (`t0`, `er_*`,
    `e_fov_all`, `src_hts_ok`) are set to `None` so memory footprint is only ~34 KB/game.
    """
    valid: jnp.ndarray                        # bool  ()
    team: jnp.ndarray                         # int8  ()
    turn_count: jnp.ndarray                   # int16 ()
    terrain_snap: jnp.ndarray                 # uint8 (H, W)
    # 1. Per-enemy reach maps (getReachableBy(useMaxTUs=true), ignore_units=True in cpp_info)
    e_reach_all: jnp.ndarray                  # int16 (N, H, W)
    e_reach_guess_flat: jnp.ndarray           # int32 (N,)
    e_reach_active: jnp.ndarray               # bool  (N,)
    e_reach_max_tu: jnp.ndarray               # int16 (N,)
    enemy_reach: jnp.ndarray                  # int32 (H*W,)
    # 2. Exact threat context (prepare_threat_ctx) — None in fast_mode
    threat_valid: jnp.ndarray                 # bool  ()
    t0: jnp.ndarray | None = None             # float32 (H*W,)
    er_vals: jnp.ndarray | None = None        # float32 (M_ER,)
    er_qy: jnp.ndarray | None = None          # int32 (M_ER,)
    er_qx: jnp.ndarray | None = None          # int32 (M_ER,)
    er_mask: jnp.ndarray | None = None        # bool  (M_ER,)
    pure_wall_los: jnp.ndarray | None = None  # bool  ()
    # 3. Per-enemy FOV masks (TileEngine::calculateTilesInFOV) — None in fast_mode
    e_fov_all: jnp.ndarray | None = None      # bool  (N, H*W)
    e_fov_valid: jnp.ndarray | None = None    # bool  (N,)
    e_fov_pos: jnp.ndarray | None = None      # int32 (N, 2)
    e_fov_fac: jnp.ndarray | None = None      # int32 (N,)
    # 4. Line of sight from enemy guess tiles (hasTileSight for d2 <= 400) — None in fast_mode
    src_hts_ok: jnp.ndarray | None = None     # bool  (H*W, N)
    src_hts_valid: jnp.ndarray | None = None  # bool  (N,)
    src_hts_guess: jnp.ndarray | None = None  # int32 (N,)


def init_enemy_cache(env, state: EnvState | None = None, *, fast_mode: bool = False) -> BrutalEnemyCache:
    """Create an empty (invalid) `BrutalEnemyCache` for one game (O(1), zero compute)."""
    h, w = env.height, env.width
    n = env.units_per_team
    n_tiles = h * w
    m_er = min(800, n_tiles)
    base_kw = dict(
        valid=jnp.bool_(False),
        team=jnp.int8(-1),
        turn_count=jnp.int16(-1),
        terrain_snap=jnp.zeros((h, w), dtype=jnp.uint8),
        e_reach_all=jnp.zeros((n, h, w), dtype=jnp.int16),
        e_reach_guess_flat=jnp.full((n,), jnp.int32(-1), dtype=jnp.int32),
        e_reach_active=jnp.zeros((n,), dtype=jnp.bool_),
        e_reach_max_tu=jnp.zeros((n,), dtype=jnp.int16),
        enemy_reach=jnp.zeros((n_tiles,), dtype=jnp.int32),
        threat_valid=jnp.bool_(False),
    )
    if fast_mode:
        return BrutalEnemyCache(**base_kw)
    return BrutalEnemyCache(
        **base_kw,
        t0=jnp.zeros((n_tiles,), dtype=jnp.float32),
        er_vals=jnp.zeros((m_er,), dtype=jnp.float32),
        er_qy=jnp.zeros((m_er,), dtype=jnp.int32),
        er_qx=jnp.zeros((m_er,), dtype=jnp.int32),
        er_mask=jnp.zeros((m_er,), dtype=jnp.bool_),
        pure_wall_los=jnp.bool_(False),
        e_fov_all=jnp.zeros((n, n_tiles), dtype=jnp.bool_),
        e_fov_valid=jnp.zeros((n,), dtype=jnp.bool_),
        e_fov_pos=jnp.full((n, 2), jnp.int32(-1), dtype=jnp.int32),
        e_fov_fac=jnp.full((n,), jnp.int32(-1), dtype=jnp.int32),
        src_hts_ok=jnp.zeros((n_tiles, n), dtype=jnp.bool_),
        src_hts_valid=jnp.zeros((n,), dtype=jnp.bool_),
        src_hts_guess=jnp.full((n,), jnp.int32(-1), dtype=jnp.int32),
    )


@functools.lru_cache(maxsize=16)
def _tile_coords_np(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(h * w, dtype=np.int32)
    return idx // w, idx % w


@functools.lru_cache(maxsize=16)
def _spawn_guess_order_np(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Fog-legal opponent-half candidate tiles (team 0 looks right, team 1 looks left).

    Returns (order_t0, order_t1) each int32 (16,) flat tile indices spread across opponent half.
    """
    rows = np.linspace(max(1, h // 8), max(1, h - 1 - h // 8), 4, dtype=np.int32)
    cols_r = np.linspace(max(1, (w * 5) // 8), max(1, w - 2), 4, dtype=np.int32)
    cols_l = (w - 1) - cols_r
    pts_r = np.array([r * w + c for c in cols_r[::-1] for r in rows], dtype=np.int32)
    pts_l = np.array([r * w + c for c in cols_l[::-1] for r in rows], dtype=np.int32)
    return pts_r, pts_l


def _pack_bool_to_words(mask_flat: jnp.ndarray, h: int, w: int) -> jnp.ndarray:
    """Pack bool (H*W,) into uint32 (W_words,)."""
    n_tiles = h * w
    nw = n_words(h, w)
    pad = nw * 32 - n_tiles
    bits = mask_flat.astype(jnp.uint32)
    if pad > 0:
        bits = jnp.pad(bits, (0, pad), constant_values=jnp.uint32(0))
    shifts = jnp.arange(32, dtype=jnp.uint32)
    return jnp.sum(bits.reshape(nw, 32) << shifts[None, :], axis=-1, dtype=jnp.uint32)


def _unpack_words_to_bool(words: jnp.ndarray, n_tiles: int) -> jnp.ndarray:
    """Unpack uint32 (W_words,) into bool (H*W,)."""
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits = ((words[:, None] >> shifts[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
    return bits.reshape(-1)[:n_tiles]


def _build_walk_adj_fallback(terrain: jnp.ndarray, diag_clip: bool) -> jnp.ndarray:
    """Fallback uint8 (H, W) 8-dir walk adjacency if synthetic state lacks core_walk_adj."""
    h, w = terrain.shape
    is_open = (terrain == jnp.uint8(TILE_OPEN)) | (terrain == jnp.uint8(TILE_DOOR_CLOSED))  # C++ paths through doors (AIModule.cpp:3906-3926)
    is_wall = (terrain == jnp.uint8(TILE_FULL_WALL)) | (terrain == jnp.uint8(TILE_DOOR_CLOSED))  # Closed doors also block diagonal corner-clip (Pathfinding.cpp:992-1038)
    op_p = jnp.pad(is_open, 1, constant_values=False)
    wl_p = jnp.pad(is_wall, 1, constant_values=True)
    wadj = jnp.zeros((h, w), dtype=jnp.int32)
    for d in range(8):
        sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
        ok = op_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w]
        if diag_clip and sdy != 0 and sdx != 0:
            c1 = ~wl_p[1 + sdy : 1 + sdy + h, 1 : 1 + w]
            c2 = ~wl_p[1 : 1 + h, 1 + sdx : 1 + sdx + w]
            ok = ok & c1 & c2
        wadj = wadj | (ok.astype(jnp.int32) << jnp.int32(d))
    return wadj.astype(jnp.uint8)


def _cpp_reachable_nodes(
    start_pos: jnp.ndarray,
    wadj: jnp.ndarray,
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    blocked: jnp.ndarray | None = None,
    tile_rf_vis: jnp.ndarray | None = None,
    active: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact `Pathfinding::findReachablePathFindingNodes` (`Pathfinding.cpp:1556-1609`, `PathfindingOpenSet.cpp:50-78`)."""
    h, w = terrain.shape
    n_tiles = h * w
    sy, sx = start_pos[0].astype(jnp.int32), start_pos[1].astype(jnp.int32)
    start = sy * jnp.int32(w) + sx

    door = terrain == jnp.uint8(TILE_DOOR_CLOSED)
    wl_d = (terrain == jnp.uint8(TILE_FULL_WALL)) | door
    wl_dp = jnp.pad(wl_d, 1, constant_values=True)
    is_w_door = door & wl_dp[0:h, 1 : w + 1] & wl_dp[2 : h + 2, 1 : w + 1]
    is_n_door = door & (~is_w_door)

    is_open = (terrain == jnp.uint8(TILE_OPEN)) | door
    free = is_open & (unit_grid < jnp.int8(0))
    if blocked is not None:
        free = free & (~blocked)
    free = free.at[sy, sx].set(True)

    door_p = jnp.pad(door, 1, constant_values=False)
    open_p = jnp.pad(is_open, 1, constant_values=False)
    free_p = jnp.pad(free, 1, constant_values=False)
    wadj_i = wadj.astype(jnp.int32)
    w_door_p = jnp.pad(is_w_door, 1, constant_values=False)
    n_door_p = jnp.pad(is_n_door, 1, constant_values=False)

    nbr_f_list = []
    nbr_c_list = []
    for d in range(8):
        sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
        dst_open = open_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w]
        dst_free = free_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w]
        dst_door = door_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w]
        ok = is_open & dst_free & jnp.where(door | dst_door, dst_open, (((wadj_i >> d) & 1) != 0))
        if sdy != 0 and sdx != 0:
            c1 = ~wl_dp[1 + sdy : 1 + sdy + h, 1 : 1 + w]
            c2 = ~wl_dp[1 : 1 + h, 1 + sdx : 1 + sdx + w]
            ok = ok & c1 & c2
        wcost = jnp.int32(0)
        if d in (0, 1, 7):
            wcost = jnp.where(is_n_door, jnp.int32(4), wcost)
        if d in (2, 1, 3):
            wcost = jnp.where(w_door_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w], jnp.int32(4), wcost)
        if d in (4, 3, 5):
            wcost = jnp.where(n_door_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w], jnp.int32(4), wcost)
        if d in (6, 5, 7):
            wcost = jnp.where(is_w_door, jnp.int32(4), wcost)
        step = jnp.int32(6 if (d & 1) else 4) + wcost
        gy = jnp.arange(h, dtype=jnp.int32)[:, None] + jnp.int32(sdy)
        gx = jnp.arange(w, dtype=jnp.int32)[None, :] + jnp.int32(sdx)
        inb = (gy >= 0) & (gy < h) & (gx >= 0) & (gx < w)
        ok = ok & inb
        nf = jnp.clip(gy, 0, h - 1) * jnp.int32(w) + jnp.clip(gx, 0, w - 1)
        nbr_f_list.append(jnp.where(ok, nf, jnp.int32(-1)).reshape(-1))
        nbr_c_list.append(step.reshape(-1))

    nbr_f = jnp.stack(nbr_f_list, axis=1)
    nbr_c = jnp.stack(nbr_c_list, axis=1)
    rf_flat = tile_rf_vis.reshape(-1).astype(jnp.int16) if tile_rf_vis is not None else jnp.zeros((n_tiles,), dtype=jnp.int16)

    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_cpp_reachable_nodes

    if pallas_brutal_full_enabled():
        return pallas_cpp_reachable_nodes(nbr_f, nbr_c, rf_flat, start, h, w, active=active)

    cap = max(4096, 4 * n_tiles)
    h_cost = jnp.zeros((cap,), dtype=jnp.int32).at[0].set(jnp.int32(0))
    h_node = jnp.zeros((cap,), dtype=jnp.int32).at[0].set(start)
    h_ent = jnp.zeros((cap,), dtype=jnp.int32).at[0].set(jnp.int32(1))

    tu_arr = jnp.full((n_tiles,), jnp.int32(_INF_I16), dtype=jnp.int32).at[start].set(jnp.int32(0))
    en_arr = jnp.full((n_tiles,), jnp.int32(_INF_I16), dtype=jnp.int32).at[start].set(jnp.int32(0))
    pdir = jnp.full((n_tiles,), jnp.int8(-1), dtype=jnp.int8)
    openent = jnp.zeros((n_tiles,), dtype=jnp.int32).at[start].set(jnp.int32(1))
    checked = jnp.zeros((n_tiles,), dtype=jnp.bool_)
    reach = jnp.zeros((n_tiles,), dtype=jnp.int32)
    cvis = jnp.zeros((n_tiles,), dtype=jnp.int16)

    def _heap_push(hc, hn, he, hl, c_val, n_val, e_val):
        def _c2(st):
            hc_, _, _, idx = st
            parent = (idx - 1) >> 1
            return (idx > 0) & (c_val < hc_[jnp.maximum(parent, 0)])

        def _b2(st):
            hc_, hn_, he_, idx = st
            parent = (idx - 1) >> 1
            return (
                hc_.at[idx].set(hc_[parent]),
                hn_.at[idx].set(hn_[parent]),
                he_.at[idx].set(he_[parent]),
                parent,
            )

        hc, hn, he, idx = jax.lax.while_loop(_c2, _b2, (hc, hn, he, hl))
        return hc.at[idx].set(c_val), hn.at[idx].set(n_val), he.at[idx].set(e_val), hl + jnp.int32(1)

    def _heap_pop(hc, hn, he, hl):
        hl2 = hl - jnp.int32(1)
        vc, vn, ve = hc[hl2], hn[hl2], he[hl2]

        def _do_adj(_):
            def _down_b(st):
                hc_, hn_, he_, hole, sec = st
                choose_l = hc_[sec - 1] < hc_[sec]
                sec2 = jnp.where(choose_l, sec - 1, sec)
                return (
                    hc_.at[hole].set(hc_[sec2]),
                    hn_.at[hole].set(hn_[sec2]),
                    he_.at[hole].set(he_[sec2]),
                    sec2,
                    2 * (sec2 + 1),
                )

            hc1, hn1, he1, hole, sec = jax.lax.while_loop(
                lambda st: st[4] < hl2, _down_b, (hc, hn, he, jnp.int32(0), jnp.int32(2))
            )
            eq_n = sec == hl2
            hc1 = jnp.where(eq_n, hc1.at[hole].set(hc1[hl2 - 1]), hc1)
            hn1 = jnp.where(eq_n, hn1.at[hole].set(hn1[hl2 - 1]), hn1)
            he1 = jnp.where(eq_n, he1.at[hole].set(he1[hl2 - 1]), he1)
            hole = jnp.where(eq_n, hl2 - 1, hole)

            def _up_c(st):
                hc_, _, _, h_ = st
                p = (h_ - 1) >> 1
                return (h_ > 0) & (vc < hc_[jnp.maximum(p, 0)])

            def _up_b(st):
                hc_, hn_, he_, h_ = st
                p = (h_ - 1) >> 1
                return (hc_.at[h_].set(hc_[p]), hn_.at[h_].set(hn_[p]), he_.at[h_].set(he_[p]), p)

            hc2, hn2, he2, hole2 = jax.lax.while_loop(_up_c, _up_b, (hc1, hn1, he1, hole))
            return hc2.at[hole2].set(vc), hn2.at[hole2].set(vn), he2.at[hole2].set(ve)

        hc_o, hn_o, he_o = jax.lax.cond(hl2 > 0, _do_adj, lambda _: (hc, hn, he), operand=None)
        return hc_o, hn_o, he_o, hl2

    def _dijk_body(st):
        hc, hn, he, hl, tu, en, pd, oe, chk, rch, rl, cv = st
        cur = hn[0]
        hc, hn, he, hl = _heap_pop(hc, hn, he, hl)
        oe = oe.at[cur].set(jnp.int32(0))
        hc, hn, he, hl = jax.lax.while_loop(
            lambda hst: (hst[3] > 0) & (oe[hst[1][0]] != hst[2][0]),
            lambda hst: _heap_pop(*hst),
            (hc, hn, he, hl),
        )
        tu_c, en_c, cv_c = tu[cur], en[cur], cv[cur]
        chk = chk.at[cur].set(True)
        rch = rch.at[rl].set(cur)
        rl = rl + jnp.int32(1)
        nf_row, nc_row = nbr_f[cur], nbr_c[cur]

        def _nbr_step(d, nst):
            hc_, hn_, he_, hl_, tu_, en_, pd_, oe_, cv_ = nst
            nf = nf_row[d]
            nf_s = jnp.maximum(nf, 0)
            ntu = tu_c + nc_row[d]
            nen = en_c + (nc_row[d] >> 1)
            old_oe = oe_[nf_s]
            better = (nf >= 0) & (~chk[nf_s]) & ((old_oe == 0) | (ntu < tu_[nf_s])) & (hl_ < jnp.int32(cap - 1))

            def _upd(ust):
                hc__, hn__, he__, hl__, tu__, en__, pd__, oe__, cv__ = ust
                tu__ = tu__.at[nf_s].set(ntu)
                en__ = en__.at[nf_s].set(nen)
                pd__ = pd__.at[nf_s].set(jnp.int8(d))
                cv__ = cv__.at[nf_s].set(cv_c + rf_flat[nf_s])
                new_e = old_oe + jnp.int32(1)
                oe__ = oe__.at[nf_s].set(new_e)
                hc__, hn__, he__, hl__ = _heap_push(hc__, hn__, he__, hl__, ntu * 4, nf_s, new_e)
                return hc__, hn__, he__, hl__, tu__, en__, pd__, oe__, cv__

            return jax.lax.cond(better, _upd, lambda x: x, (hc_, hn_, he_, hl_, tu_, en_, pd_, oe_, cv_))

        hc, hn, he, hl, tu, en, pd, oe, cv = jax.lax.fori_loop(
            0, 8, _nbr_step, (hc, hn, he, hl, tu, en, pd, oe, cv)
        )
        return hc, hn, he, hl, tu, en, pd, oe, chk, rch, rl, cv

    _, _, _, _, tu_arr, en_arr, pdir, _, _, reach, r_len, cvis = jax.lax.while_loop(
        lambda st: st[3] > 0,
        _dijk_body,
        (h_cost, h_node, h_ent, jnp.int32(1), tu_arr, en_arr, pdir, openent, checked, reach, jnp.int32(0), cvis),
    )

    r_tu = jnp.where(jnp.arange(n_tiles) < r_len, tu_arr[reach], jnp.int32(0))
    r_en = jnp.where(jnp.arange(n_tiles) < r_len, en_arr[reach], jnp.int32(0))

    def _less_idx(ra, re, i, j):
        return (ra[i] < ra[j]) & (re[i] < re[j])

    def _swap(rc, ra, re, i, j):
        vi, va, ve = rc[i], ra[i], re[i]
        vj, vja, vje = rc[j], ra[j], re[j]
        return rc.at[i].set(vj).at[j].set(vi), ra.at[i].set(vja).at[j].set(va), re.at[i].set(vje).at[j].set(ve)

    def _heapsort_sub(rc, ra, re, f0, l0):
        nn = l0 - f0

        def _sift(rc_, ra_, re_, start_i, end_i):
            def _sb(st):
                rc__, ra__, re__, rt = st
                ch = 2 * rt + 1
                ch2 = jnp.where((ch + 1 < end_i) & _less_idx(ra__, re__, f0 + ch, f0 + ch + 1), ch + 1, ch)
                sw = _less_idx(ra__, re__, f0 + rt, f0 + ch2)
                rc_s, ra_s, re_s = _swap(rc__, ra__, re__, f0 + rt, f0 + ch2)
                return jnp.where(sw, rc_s, rc__), jnp.where(sw, ra_s, ra__), jnp.where(sw, re_s, re__), jnp.where(sw, ch2, end_i)

            r1, r2, r3, _ = jax.lax.while_loop(lambda st: (2 * st[3] + 1) < end_i, _sb, (rc_, ra_, re_, start_i))
            return r1, r2, r3

        rc, ra, re = jax.lax.fori_loop(0, nn // 2, lambda k, bst: _sift(bst[0], bst[1], bst[2], (nn // 2 - 1) - k, nn), (rc, ra, re))
        return jax.lax.fori_loop(
            0,
            jnp.maximum(nn - 1, 0),
            lambda k, pst: _sift(*_swap(pst[0], pst[1], pst[2], f0, f0 + (nn - 1 - k)), jnp.int32(0), nn - 1 - k),
            (rc, ra, re),
        )

    def _introsort(rc, ra, re, n_items):
        max_s = 32
        dl0 = jnp.int32(2) * (jnp.int32(31) - jax.lax.clz(jnp.maximum(n_items, jnp.int32(1))))
        s_f = jnp.zeros((max_s,), dtype=jnp.int32).at[0].set(0)
        s_l = jnp.zeros((max_s,), dtype=jnp.int32).at[0].set(n_items)
        s_d = jnp.zeros((max_s,), dtype=jnp.int32).at[0].set(dl0)
        sp = jnp.where(n_items > 1, jnp.int32(1), jnp.int32(0))

        def _sb(st):
            sf, sl, sd, sp_, rc_, ra_, re_ = st
            sp_ = sp_ - jnp.int32(1)
            f0, l0, d0 = sf[sp_], sl[sp_], sd[sp_]

            def _in_b(ist):
                def _do_hs(hst):
                    _, _, _, _, r1, r2, r3, _, _ = hst
                    r1, r2, r3 = _heapsort_sub(r1, r2, r3, f0, ist[7])
                    return ist[0], ist[1], ist[2], ist[3], r1, r2, r3, f0, jnp.int32(0)

                def _do_part(pst):
                    sf_p, sl_p, sd_p, sp_p, rc_p, ra_p, re_p, li_p, di_p = pst
                    di_p = di_p - jnp.int32(1)
                    mid = f0 + ((li_p - f0) >> 1)
                    a, b, c = f0 + 1, mid, li_p - 1
                    ab = _less_idx(ra_p, re_p, a, b)
                    bc = _less_idx(ra_p, re_p, b, c)
                    ac = _less_idx(ra_p, re_p, a, c)
                    med = jnp.where(ab, jnp.where(bc, b, jnp.where(ac, c, a)), jnp.where(ac, a, jnp.where(bc, c, b)))
                    rc_p, ra_p, re_p = _swap(rc_p, ra_p, re_p, f0, med)

                    def _pstep(qst):
                        pf, pl, prc, pra, pre, _ = qst
                        pf = jax.lax.while_loop(lambda x: _less_idx(pra, pre, x, f0), lambda x: x + 1, pf)
                        pl = pl - 1
                        pl = jax.lax.while_loop(lambda x: _less_idx(pra, pre, f0, x), lambda x: x - 1, pl)
                        do_sw = pf < pl
                        prc2, pra2, pre2 = _swap(prc, pra, pre, pf, pl)
                        return (jnp.where(do_sw, pf + 1, pf), pl, jnp.where(do_sw, prc2, prc), jnp.where(do_sw, pra2, pra), jnp.where(do_sw, pre2, pre), do_sw)

                    cut, _, rc_p, ra_p, re_p, _ = jax.lax.while_loop(lambda p: p[5], _pstep, (f0 + 1, li_p, rc_p, ra_p, re_p, jnp.bool_(True)))
                    return sf_p.at[sp_p].set(cut), sl_p.at[sp_p].set(li_p), sd_p.at[sp_p].set(di_p), sp_p + 1, rc_p, ra_p, re_p, cut, di_p

                return jax.lax.cond(ist[8] == 0, _do_hs, _do_part, ist)

            sf, sl, sd, sp_, rc_, ra_, re_, _, _ = jax.lax.while_loop(
                lambda ist: (ist[7] - f0) > 16, _in_b, (sf, sl, sd, sp_, rc_, ra_, re_, l0, d0)
            )
            return sf, sl, sd, sp_, rc_, ra_, re_

        _, _, _, _, rc, ra, re = jax.lax.while_loop(lambda st: st[3] > 0, _sb, (s_f, s_l, s_d, sp, rc, ra, re))

        thresh = jnp.minimum(jnp.int32(16), n_items)

        def _ins_step(i, ist):
            rc_, ra_, re_ = ist
            vi, va, ve = rc_[i], ra_[i], re_[i]

            def _do_front(_):
                def _sh_f(j, jst):
                    idx = i - j
                    return jst[0].at[idx].set(jst[0][idx - 1]), jst[1].at[idx].set(jst[1][idx - 1]), jst[2].at[idx].set(jst[2][idx - 1])

                r1, r2, r3 = jax.lax.fori_loop(0, i, _sh_f, (rc_, ra_, re_))
                return r1.at[0].set(vi), r2.at[0].set(va), r3.at[0].set(ve)

            def _do_ul(_):
                nxt, r1, r2, r3 = jax.lax.while_loop(
                    lambda ust: (ust[0] > 0) & (va < ra_[ust[0] - 1]) & (ve < re_[ust[0] - 1]),
                    lambda ust: (ust[0] - 1, ust[1].at[ust[0]].set(ust[1][ust[0] - 1]), ust[2].at[ust[0]].set(ust[2][ust[0] - 1]), ust[3].at[ust[0]].set(ust[3][ust[0] - 1])),
                    (i, rc_, ra_, re_),
                )
                return r1.at[nxt].set(vi), r2.at[nxt].set(va), r3.at[nxt].set(ve)

            return jax.lax.cond((va < ra_[0]) & (ve < re_[0]), _do_front, _do_ul, operand=None)

        rc, ra, re = jax.lax.fori_loop(1, thresh, _ins_step, (rc, ra, re))

        def _uins_step(i, ist):
            rc_, ra_, re_ = ist
            vi, va, ve = rc_[i], ra_[i], re_[i]
            nxt, r1, r2, r3 = jax.lax.while_loop(
                lambda ust: (ust[0] > 0) & (va < ra_[ust[0] - 1]) & (ve < re_[ust[0] - 1]),
                lambda ust: (ust[0] - 1, ust[1].at[ust[0]].set(ust[1][ust[0] - 1]), ust[2].at[ust[0]].set(ust[2][ust[0] - 1]), ust[3].at[ust[0]].set(ust[3][ust[0] - 1])),
                (i, rc_, ra_, re_),
            )
            return r1.at[nxt].set(vi), r2.at[nxt].set(va), r3.at[nxt].set(ve)

        rc, ra, re = jax.lax.fori_loop(thresh, n_items, _uins_step, (rc, ra, re))
        return rc

    sorted_reach = _introsort(reach, r_tu, r_en, r_len)
    nord = jnp.full((n_tiles,), jnp.int32(999999), dtype=jnp.int32)
    nord = jax.lax.fori_loop(0, r_len, lambda i, nr: nr.at[sorted_reach[i]].set(i), nord)
    return tu_arr.reshape(h, w).astype(jnp.int16), pdir.reshape(h, w), en_arr.reshape(h, w).astype(jnp.int16), cvis.reshape(h, w), nord


def _tu_reach_map(
    start_pos: jnp.ndarray,
    start_facing: jnp.ndarray,
    start_kneeling: jnp.ndarray,
    wadj: jnp.ndarray,
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    *,
    iters: int,
    ignore_units: bool,
    free_walk_turn: bool,
    kneel_standup: bool,
    tile_rf_vis: jnp.ndarray | None = None,
    terrain_tu: jnp.ndarray | None = None,
    need_parent: bool = True,
    converge: bool = True,
    blocked: jnp.ndarray | None = None,
    max_energy: jnp.ndarray | None = None,
    tie_break: bool = False,
    need_energy: bool = False,
    max_tu: jnp.ndarray | None = None,
    max_tu_strict: bool = False,
    active: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Full-map TU-cost Bellman-Ford from `start_pos` using `core_walk_adj` (4/6 TU costs).

    Matches `Pathfinding::findReachablePathFindingNodes` (`AIModule.cpp:3342, 6582`).
    Returns:
      cost       : int16 (H, W) minimum TU to reach tile (_INF_I16 if unreachable)
      parent_dir : int8  (H, W) incoming direction 0..7 used to enter tile (-1 for start/unreachable)
      cross_vis  : int16 (H, W) path-accumulated count of tiles in enemy RF vision
    """
    h, w = terrain.shape
    inf = jnp.int16(_INF_I16)
    sy, sx = start_pos[0], start_pos[1]
    is_open = (terrain == jnp.uint8(TILE_OPEN)) | (terrain == jnp.uint8(TILE_DOOR_CLOSED))  # C++ paths through doors
    if ignore_units:
        free = is_open
    else:
        free = is_open & (unit_grid < jnp.int8(0))
    if blocked is not None:  # isPathToPositionSave (AIModule.cpp:4881-4946): never step on a known mine
        free = free & (~blocked)
    if (not ignore_units) or (blocked is not None):
        free = free.at[sy, sx].set(True)

    # Closed doors: core_walk_adj treats them as walls, but Pathfinding walks through them (opening them,
    # UnitWalkBState.cpp:353; Pathfinding.cpp:525-568, 608, 992-1038). Add all 8-dir edges into/out of closed doors,
    # respecting diagonal corner-clipping against full walls and closed doors on the two flank tiles,
    # and add wallcost = 4 TU when crossing a closed door's O_NORTHWALL or O_WESTWALL edge.
    door = terrain == jnp.uint8(TILE_DOOR_CLOSED)
    _wl_d = (terrain == jnp.uint8(TILE_FULL_WALL)) | door
    _wl_dp = jnp.pad(_wl_d, 1, constant_values=True)
    _is_w_door = door & _wl_dp[0:h, 1 : w + 1] & _wl_dp[2 : h + 2, 1 : w + 1]
    _is_n_door = door & (~_is_w_door)
    _w_door_p = jnp.pad(_is_w_door, 1, constant_values=False)
    _n_door_p = jnp.pad(_is_n_door, 1, constant_values=False)
    door_p = jnp.pad(door, 1, constant_values=False)
    open_p = jnp.pad(is_open, 1, constant_values=False)
    blk_p = jnp.pad(_wl_d, 1, constant_values=True)
    wadj_i = wadj.astype(jnp.int32)
    for d in range(8):
        sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
        dst_door = door_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w]
        dst_open = open_p[1 + sdy : 1 + sdy + h, 1 + sdx : 1 + sdx + w]
        add = is_open & dst_open & (door | dst_door)
        if sdy != 0 and sdx != 0:
            c1 = ~blk_p[1 + sdy : 1 + sdy + h, 1 : 1 + w]
            c2 = ~blk_p[1 : 1 + h, 1 + sdx : 1 + sdx + w]
            add = add & c1 & c2
        wadj_i = wadj_i | (add.astype(jnp.int32) << jnp.int32(d))
    from jaxcom.bots.pallas_brutal_full import (
        pallas_brutal_full_enabled as _pbf_tur_on,
        pallas_tu_reach_map as _pbf_tur,
        pallas_tu_reach_cost_only as _pbf_tur_bf,
    )
    if (
        _pbf_tur_on()
        and (not need_parent)
        and (tile_rf_vis is None)
        and (not tie_break)
        and (not need_energy)
        and free_walk_turn
        and (not kneel_standup)
        and (terrain_tu is None)
        and (_DOOR_OPEN_TU == 0)
        and converge
        and (iters >= h * w)
        and (max_tu is not None)
    ):
        cost_f = _pbf_tur(
            start_pos, free, wadj_i, _is_w_door, _is_n_door, h, w,
            max_tu=max_tu, max_tu_strict=max_tu_strict, max_energy=max_energy, active=active, inf_i16=_INF_I16,
        )
        return cost_f, jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8), jnp.zeros((h, w), dtype=jnp.int16)
    # Pre-extract 8 directional step-cost grids (Pathfinding.cpp:585-608, 643):
    # cost==0 -> DEFAULT_MOVE_COST(4), preserve 1..3, diag = int(cost * 1.5), cap at MAX_MOVE_COST(100).
    if terrain_tu is not None:
        raw_c = terrain_tu.astype(jnp.int16)
        orth_c = jnp.where(raw_c <= jnp.int16(0), jnp.int16(4), raw_c)
    else:
        orth_c = jnp.full((h, w), jnp.int16(4), dtype=jnp.int16)
    if _DOOR_OPEN_TU != 0:
        orth_c = jnp.where(door, orth_c + jnp.int16(_DOOR_OPEN_TU), orth_c)
    diag_c = (orth_c * jnp.int16(3)) // jnp.int16(2)
    orth_c = jnp.minimum(orth_c, jnp.int16(100))
    diag_c = jnp.minimum(diag_c, jnp.int16(100))

    cost0 = jnp.full((h, w), inf, dtype=jnp.int16).at[sy, sx].set(jnp.int16(0))
    en0 = jnp.full((h, w), inf, dtype=jnp.int16).at[sy, sx].set(jnp.int16(0)) if need_energy else None
    pdir0 = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    cvis0 = jnp.zeros((h, w), dtype=jnp.int16)
    if tie_break:
        gy_tk, gx_tk = _tile_coords_np(h, w)
        _ay_tk = jnp.asarray(gy_tk, dtype=jnp.float32).reshape(h, w) - sy.astype(jnp.float32)
        _ax_tk = jnp.asarray(gx_tk, dtype=jnp.float32).reshape(h, w) - sx.astype(jnp.float32)
        _ang_tk = jnp.arctan2(_ax_tk, -_ay_tk)
        _ang_tk = jnp.where(_ang_tk < jnp.float32(0.0), _ang_tk + jnp.float32(2.0 * np.pi), _ang_tk)
        ang_q8 = jnp.clip(jnp.floor(_ang_tk * jnp.float32(256.0 / (2.0 * np.pi))).astype(jnp.int32), 0, 255)
        tkey0 = jnp.full((h, w), jnp.int32(2_000_000_000), dtype=jnp.int32).at[sy, sx].set(jnp.int32(0))
    else:
        ang_q8 = None
        tkey0 = None

    # Step 1: exact 8 neighbors from start_pos (accounts for kneel stand-up + optional turn cost)
    stand_pen = jnp.where(start_kneeling, jnp.int16(8), jnp.int16(0)) if kneel_standup else jnp.int16(0)
    w_start = wadj_i[sy, sx]
    for d in range(8):
        sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
        ny = sy + jnp.int32(sdy)
        nx = sx + jnp.int32(sdx)
        inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        cy = jnp.clip(ny, 0, h - 1)
        cx = jnp.clip(nx, 0, w - 1)
        ok = inb & (((w_start >> jnp.int32(d)) & jnp.int32(1)) != 0) & free[cy, cx]
        base_c = diag_c[cy, cx] if (d & 1) else orth_c[cy, cx]
        # Pathfinding.cpp:525-568, 608: wallcost = 4 TU when crossing a closed door wall
        _w_hit = jnp.bool_(False)
        if d in (0, 1, 7):
            _w_hit = _w_hit | _is_n_door[sy, sx]
        if d in (2, 1, 3):
            _w_hit = _w_hit | _is_w_door[cy, cx]
        if d in (4, 3, 5):
            _w_hit = _w_hit | _is_n_door[cy, cx]
        if d in (6, 5, 7):
            _w_hit = _w_hit | _is_w_door[sy, sx]
        t_pen = turn_steps(start_facing, jnp.int32(d)).astype(jnp.int16) if not free_walk_turn else jnp.int16(0)
        mv_c = base_c + jnp.where(_w_hit, jnp.int16(4), jnp.int16(0))
        sc = mv_c + stand_pen + t_pen
        cost0 = cost0.at[cy, cx].set(jnp.where(ok, sc, cost0[cy, cx]))
        if need_energy:
            en0 = en0.at[cy, cx].set(jnp.where(ok, mv_c // jnp.int16(2), en0[cy, cx]))
        if tie_break:
            tkey0 = tkey0.at[cy, cx].set(jnp.where(ok, jnp.int32(d), tkey0[cy, cx]))
        if need_parent:
            pdir0 = pdir0.at[cy, cx].set(jnp.where(ok, jnp.int8(d), pdir0[cy, cx]))
        if tile_rf_vis is not None:
            cv_n = tile_rf_vis[cy, cx].astype(jnp.int16)
            cvis0 = cvis0.at[cy, cx].set(jnp.where(ok, cv_n, cvis0[cy, cx]))

    # Pre-extract 8 incoming-edge legality masks (padded neighbor's outgoing bit d).
    # Zero out outgoing edges from start_pos so _relax cannot re-relax start's neighbors
    # without stand_pen / t_pen from Step 1.
    wadj_relax = wadj_i.at[sy, sx].set(jnp.int32(0))
    wp = jnp.pad(wadj_relax, 1, constant_values=jnp.int32(0))
    in_ok = []
    in_wcost = []
    for d in range(8):
        sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
        src_w = wp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
        in_ok.append((((src_w >> jnp.int32(d)) & jnp.int32(1)) != 0) & free)
        # Pathfinding.cpp:525-568, 608: wallcost = 4 TU when crossing a closed door wall
        _wh = jnp.zeros((h, w), dtype=jnp.bool_)
        if d in (0, 1, 7):
            _wh = _wh | _n_door_p[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
        if d in (2, 1, 3):
            _wh = _wh | _is_w_door
        if d in (4, 3, 5):
            _wh = _wh | _is_n_door
        if d in (6, 5, 7):
            _wh = _wh | _w_door_p[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
        in_wcost.append(jnp.where(_wh, jnp.int16(4), jnp.int16(0)))

    rf_i16 = tile_rf_vis.astype(jnp.int16) if tile_rf_vis is not None else None

    def _relax(_, carry):
        cost, pdir, cvis, tkey, en = carry
        cp = jnp.pad(cost, 1, constant_values=inf)
        ep = jnp.pad(en, 1, constant_values=inf) if need_energy else None
        cvp = jnp.pad(cvis, 1, constant_values=jnp.int16(0)) if rf_i16 is not None else None
        aqp = jnp.pad(ang_q8, 1, constant_values=jnp.int32(0)) if tie_break else None
        new_c = cost
        new_e = en
        new_p = pdir
        new_v = cvis
        new_k = tkey
        mt_i16 = max_tu.astype(jnp.int16) if max_tu is not None else None
        for d in range(8):
            sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
            src_c = cp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
            step_c = (diag_c if (d & 1) else orth_c) + in_wcost[d]
            if mt_i16 is not None:
                if max_tu_strict:
                    cand_raw = src_c + step_c
                    cand = jnp.where(in_ok[d] & (src_c < mt_i16) & (cand_raw < mt_i16), cand_raw, inf)
                else:
                    cand = jnp.where(in_ok[d] & (src_c <= mt_i16), src_c + step_c, inf)
            else:
                cand = jnp.where(in_ok[d] & (src_c < inf), src_c + step_c, inf)
            if tie_break:
                src_aq = aqp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
                # Pathfinding.cpp:1575-1600: smaller parent cost pops earlier (diag +6 beats orth +4), then source angle & dir
                cand_k = jnp.minimum(src_c.astype(jnp.int32), jnp.int32(1023)) * jnp.int32(4096) + src_aq * jnp.int32(16) + jnp.int32(d)
                better = (cand < new_c) | ((cand == new_c) & (cand_k < new_k))
                new_k = jnp.where(better, cand_k, new_k)
            else:
                better = cand < new_c
            new_c = jnp.where(better, cand, new_c)
            if need_energy:
                src_e = ep[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
                cand_e = jnp.where(in_ok[d] & (src_c < inf), src_e + (step_c // jnp.int16(2)), inf)
                new_e = jnp.where(better, cand_e, new_e)
            if need_parent:
                new_p = jnp.where(better, jnp.int8(d), new_p)
            if rf_i16 is not None:
                src_v = cvp[1 - sdy : 1 - sdy + h, 1 - sdx : 1 - sdx + w]
                new_v = jnp.where(better, src_v + rf_i16, new_v)
        return new_c, new_p, new_v, new_k, new_e

    init_carry = (cost0, pdir0, cvis0, tkey0 if tie_break else jnp.int32(0), en0 if need_energy else jnp.int16(0))
    if (not need_parent) and (not tie_break) and (not need_energy) and (rf_i16 is None) and converge and _pbf_tur_on():
        in_ok_bits = jnp.zeros((h, w), dtype=jnp.uint8)
        in_wc_bits = jnp.zeros((h, w), dtype=jnp.uint8)
        for d in range(8):
            in_ok_bits = in_ok_bits | (in_ok[d].astype(jnp.uint8) << jnp.uint8(d))
            in_wc_bits = in_wc_bits | ((in_wcost[d] > jnp.int16(0)).astype(jnp.uint8) << jnp.uint8(d))
        cost_f = _pbf_tur_bf(
            cost0, in_ok_bits, in_wc_bits, orth_c, diag_c, max_tu,
            h=h, w=w, max_iters=iters, max_tu_strict=max_tu_strict, active=active,
        )
        out = (cost_f, pdir0, cvis0)
    elif not converge:
        out_f = jax.lax.fori_loop(0, max(0, iters - 1), _relax, init_carry)
        out = (out_f[0], out_f[1], out_f[2])
    else:
        # Exact: relax until no tile improves (= Pathfinding full search), capped at `iters`.
        def _wc(c):
            i, _, changed = c
            go = changed & (i < iters)
            return (go & active) if active is not None else go
        def _wb(c):
            i, carry, _ = c
            nc = _relax(0, carry)
            chg = jnp.any(nc[0] != carry[0]) | (jnp.any(nc[3] != carry[3]) if tie_break else jnp.bool_(False))
            return i + 1, nc, chg
        _, out_f, _ = jax.lax.while_loop(_wc, _wb, (jnp.int32(0), init_carry, jnp.bool_(True)))
        out = (out_f[0], out_f[1], out_f[2])

    if max_energy is not None:
        # Pathfinding.cpp:1588: prune paths exceeding energy budget (start_pos at cost 0 always kept)
        cost_f, pdir_f, cvis_f = out
        me = jnp.maximum(jnp.int16(0), max_energy.astype(jnp.int16))
        over_e = cost_f > me
        cost_f = jnp.where(over_e, inf, cost_f)
        if need_parent:
            pdir_f = jnp.where(over_e, jnp.int8(-1), pdir_f)
        out = (cost_f, pdir_f, cvis_f)
    if need_energy:
        return out[0], out[1], out[2], out_f[4]
    return out


def _reconstruct_path(
    start_pos: jnp.ndarray,
    goal_pos: jnp.ndarray,
    parent_dir: jnp.ndarray,
    cost_map: jnp.ndarray,
    tu_budget: jnp.ndarray,
    active: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Backtrack from `goal_pos` to `start_pos` along `parent_dir`, clamping to `tu_budget`.

    Matches `AIModule::furthestToGoTowards` (`AIModule.cpp:4806-4817`).
    Returns (plan_dirs int8 (MAX_PLAN_STEPS,), plan_len int8 ()).
    """
    dy_t = jnp.asarray(_DIR_DY_NP, dtype=jnp.int32)
    dx_t = jnp.asarray(_DIR_DX_NP, dtype=jnp.int32)
    h, w = parent_dir.shape
    from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled as _pbf_rp_on, pallas_reconstruct_path as _pbf_rp
    if _pbf_rp_on():
        return _pbf_rp(start_pos, goal_pos, parent_dir, cost_map, tu_budget, active, h, w, _MAX_PLAN_STEPS)

    # First walk backward if goal_pos exceeds tu_budget (shouldn't happen for reachable goals, safety clamp)
    def _clamp_cond(cur):
        cy, cx, steps = cur
        at_start = (cy == start_pos[0]) & (cx == start_pos[1])
        pd = parent_dir[cy, cx]
        go = (~at_start) & (pd >= 0) & (cost_map[cy, cx] > tu_budget) & (steps < jnp.int32(h + w))
        return (go & active) if active is not None else go

    def _clamp_body(cur):
        cy, cx, steps = cur
        pd = jnp.clip(parent_dir[cy, cx].astype(jnp.int32), 0, 7)
        ny = jnp.clip(cy - dy_t[pd], 0, h - 1)
        nx = jnp.clip(cx - dx_t[pd], 0, w - 1)
        return ny, nx, steps + jnp.int32(1)

    gy, gx, _ = jax.lax.while_loop(_clamp_cond, _clamp_body, (goal_pos[0], goal_pos[1], jnp.int32(0)))

    # Collect reverse directions up to _MAX_PLAN_STEPS
    rev_dirs = jnp.full((_MAX_PLAN_STEPS,), jnp.int8(-1), dtype=jnp.int8)

    def _bt_step(i, carry):
        cy, cx, rdirs, length, done = carry
        at_start = (cy == start_pos[0]) & (cx == start_pos[1])
        pd = parent_dir[cy, cx]
        valid = (~done) & (~at_start) & (pd >= jnp.int8(0))
        pd_i = jnp.clip(pd.astype(jnp.int32), 0, 7)
        rdirs = rdirs.at[i].set(jnp.where(valid, pd, rdirs[i]))
        ny = jnp.where(valid, jnp.clip(cy - dy_t[pd_i], 0, h - 1), cy)
        nx = jnp.where(valid, jnp.clip(cx - dx_t[pd_i], 0, w - 1), cx)
        length = jnp.where(valid, length + jnp.int32(1), length)
        done = done | (~valid)
        return ny, nx, rdirs, length, done

    _, _, rev_dirs, length, _ = jax.lax.fori_loop(
        0, _MAX_PLAN_STEPS, _bt_step, (gy, gx, rev_dirs, jnp.int32(0), jnp.bool_(False))
    )

    # Reverse rev_dirs[0..length-1] into forward plan_dirs[0..length-1]
    idx = jnp.arange(_MAX_PLAN_STEPS, dtype=jnp.int32)
    src_idx = jnp.clip(length - jnp.int32(1) - idx, 0, _MAX_PLAN_STEPS - 1)
    fwd_dirs = jnp.where(idx < length, rev_dirs[src_idx], jnp.int8(-1))
    return fwd_dirs, length.astype(jnp.int8)


def _expected_hit_side(shooter_y: jnp.ndarray, shooter_x: jnp.ndarray, target_pos: jnp.ndarray, target_facing: jnp.ndarray) -> jnp.ndarray:
    """Deterministic expected hit side (0=front, 1=right, 2=rear, 3=left)."""
    inc = direction_from_delta(shooter_y - target_pos[0], shooter_x - target_pos[1])
    rel = (inc - target_facing) % jnp.int32(8)
    return jnp.where(
        (rel == 0) | (rel == 1) | (rel == 7),
        jnp.int32(SIDE_FRONT),
        jnp.where(rel == 2, jnp.int32(SIDE_RIGHT), jnp.where(rel == 6, jnp.int32(SIDE_LEFT), jnp.int32(SIDE_REAR))),
    )


def _get_direction_to(dy: jnp.ndarray, dx: jnp.ndarray) -> jnp.ndarray:
    """Verbatim `TileEngine::getDirectionTo` (TileEngine.cpp:6332-6374) using `atan2` with pi/8 boundaries."""
    angle = jnp.arctan2(dx.astype(jnp.float32), (-dy).astype(jnp.float32))
    pi4 = jnp.float32(np.pi / 4.0)
    pie0 = pi4 * jnp.float32(3.5)
    pie1 = pi4 * jnp.float32(2.5)
    pie2 = pi4 * jnp.float32(1.5)
    pie3 = pi4 * jnp.float32(0.5)
    return jnp.where(
        (angle > pie0) | (angle < -pie0),
        jnp.int32(4),
        jnp.where(
            angle > pie1,
            jnp.int32(3),
            jnp.where(
                angle > pie2,
                jnp.int32(2),
                jnp.where(
                    angle > pie3,
                    jnp.int32(1),
                    jnp.where(
                        angle < -pie1,
                        jnp.int32(5),
                        jnp.where(
                            angle < -pie2,
                            jnp.int32(6),
                            jnp.where(angle < -pie3, jnp.int32(7), jnp.int32(0)),
                        ),
                    ),
                ),
            ),
        ),
    )


def _side_armor_8(shooter_pos: jnp.ndarray, e_pos: jnp.ndarray, e_facing: jnp.ndarray, e_armor_4: jnp.ndarray) -> jnp.ndarray:
    """`relevantArmor` of brutalScoreFiringMode (AIModule.cpp:5288-5299) via getSideFacingToPosition (:6738-6765).

    Eight relative directions using verbatim TileEngine::getDirectionTo (atan2 pi/8) and
    AIModule::getSideFacingToPosition L/R mapping:
      0=FRONT, 1=LEFT_FRONT, 2=LEFT, 3=LEFT_REAR, 4=REAR, 5=RIGHT_REAR, 6=RIGHT, 7=RIGHT_FRONT.
    e_pos (N, 2), e_facing (N,), e_armor_4 (N, 4) -> (N,) float32.
    """
    inc = _get_direction_to(shooter_pos[0] - e_pos[:, 0], shooter_pos[1] - e_pos[:, 1])
    rel = (inc - e_facing) % jnp.int32(8)
    a = e_armor_4.astype(jnp.float32)
    fr, ri, re, le = a[:, SIDE_FRONT], a[:, SIDE_RIGHT], a[:, SIDE_REAR], a[:, SIDE_LEFT]
    table = jnp.stack([fr, (le + fr) * 0.5, le, (le + re) * 0.5, re, (re + ri) * 0.5, ri, (ri + fr) * 0.5], axis=1)
    return jnp.take_along_axis(table, rel[:, None].astype(jnp.int32), axis=1)[:, 0]


def _damage_type_mod(damage: jnp.ndarray, stun_type: bool) -> jnp.ndarray:
    """`damageTypeMod` (AIModule.cpp:5310-5332) with RuleDamageType defaults (RuleDamageType.cpp:35, Mod.cpp:501-516).

    The getXFinalDamage helpers take `int damage` (truncation). Random terms use exact analytical expectation:
      default (AP/laser/plasma/HE): ToHealth 1, ToArmor 0.1 (std::round half-away-from-zero),
                                    ToWound 1 (VANILLA: P = min(d, 11)/11 of 1..3),
                                    ToStun 0.25 random over 0..d (exact E[std::round(U(0..d)*0.25)]);
      DT_STUN (stun rod):           ToStun 1 (not random), everything else 0.
    """
    di = jnp.floor(jnp.maximum(damage, 0.0))
    d = jnp.maximum(damage, jnp.float32(1e-6))
    if stun_type:
        return di / (2.0 * d)
    di_i = di.astype(jnp.int32)
    health = di / d
    wound = (jnp.minimum(di, 11.0) / 11.0) * 2.0 / d
    # Exact E[std::round(U(0..di) * 0.25)] where std::round(k * 0.25) = (k + 2) // 4
    q = (di_i + jnp.int32(2)) // jnp.int32(4)
    r = (di_i + jnp.int32(2)) % jnp.int32(4)
    stun_sum = jnp.int32(2) * q * (q - jnp.int32(1)) + (r + jnp.int32(1)) * q
    stun = (stun_sum.astype(jnp.float32) / (di + 1.0)) / (2.0 * d)
    # C++ std::round(di * 0.1f) is round-half-away-from-zero (not banker's rounding)
    arm = jnp.floor(di * jnp.float32(0.1) + jnp.float32(0.5))
    arm = jnp.where(arm > 0.0, arm / (3.0 * d), 0.0)
    return health + wound + stun + arm


def _brutal_score_firing_mode(
    acc_pct: jnp.ndarray,
    dist: jnp.ndarray,
    d2: jnp.ndarray,
    upper_limit: float | None,
    max_range: jnp.ndarray | None,
    dropoff_pct: float,
    shots: jnp.ndarray,
    tu_total: jnp.ndarray,
    tu_cost: jnp.ndarray,
    power: jnp.ndarray,
    armor: jnp.ndarray,
    explosion_mod: jnp.ndarray,
    *,
    is_hit: bool,
    stun_type: bool,
    require_full_tu: bool = False,
) -> jnp.ndarray:
    """Line-by-line `AIModule::brutalScoreFiringMode` (AIModule.cpp:5121-5408), vectorised over targets.

    checkLOF=true, reactionCheck=false. LOF / arc validity (5354-5376) and validMeleeRange (5203-5207) are applied by
    the caller through the exact action mask. getNoLOSAccuracyPenalty (5169-5187), shotgun pellets, energy cost and
    `getDangerous()` halving are not modelled by Core weapons (all -1 / 0 / off).
    """
    acc = acc_pct.astype(jnp.float32)  # 5130: getFiringAccuracy (percent)
    dist = dist.astype(jnp.float32)
    if not is_hit and upper_limit is not None:  # 5143-5168: UFO-extender range dropoff (min range 0)
        acc = acc - jnp.maximum(0.0, dist - jnp.float32(upper_limit)) * jnp.float32(dropoff_pct)
    if max_range is not None:  # 5189-5190: isOutOfRange(distanceSq)
        acc = jnp.where(d2.astype(jnp.float32) > (max_range.astype(jnp.float32) ** 2), 0.0, acc)
    tu_cost_f = tu_cost.astype(jnp.float32)
    # 5267 / 5280: damage = power; 5300-5308: (damage * damageRange(2.0) - relevantArmor) / 2, max 0; armorPre = 0
    damage = jnp.maximum(0.0, (power.astype(jnp.float32) * 2.0 - armor) / 2.0)
    dtm = _damage_type_mod(damage, stun_type)
    attacks = tu_total.astype(jnp.float32) / jnp.maximum(tu_cost_f, 1.0)  # 5334
    n_shots = shots.astype(jnp.float32) * attacks  # 5337
    acc = acc / 100.0  # 5341
    if not is_hit:  # 5344-5349: closer-is-better bonus (no battleRealisticAccuracy)
        acc = jnp.where(acc > 0.0, acc + jnp.maximum(1.0 - acc, 0.0) / jnp.maximum(dist, 1.0), acc)
        acc = jnp.minimum(1.0, acc)
    sc = damage * acc * n_shots * explosion_mod * dtm  # 5407
    # AIModule.cpp:5071-5090 (haveTU): require full tu_cost even on multi-shot AUTO when hide reserve is active
    tu_ok = (attacks >= 1.0) if require_full_tu else (n_shots >= 1.0)
    ok = (tu_cost > 0) & (damage > 0.0) & tu_ok  # 5235-5236, 5308-5309, 5338-5339
    return jnp.where(ok, sc, 0.0)


def _brutal_explosive_efficacy_parts(
    tgt_idx: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_known: jnp.ndarray,
    a_pos: jnp.ndarray,
    a_alive_other: jnp.ndarray,
    los_bits: jnp.ndarray | None,
    w: int,
    radius: int,
    *,
    los_bits_closed: jnp.ndarray | None = None,
    door_pos: jnp.ndarray | None = None,
    door_closed: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return `(sum_others, sum_allies)` for `_brutal_explosive_efficacy` so `expl` and `_expl_base_n`
    share one door-LOS pass with bit-identical float32 addition order."""
    r = jnp.float32(radius)
    tpos = e_pos[tgt_idx]
    t_flat = tpos[0] * jnp.int32(w) + tpos[1]

    def d2d(p):
        return jnp.ceil(jnp.sqrt(jnp.sum((p - tpos[None, :]).astype(jnp.float32) ** 2, axis=-1)))

    def line_ok(p):
        if los_bits is None:
            return jnp.ones((p.shape[0],), dtype=jnp.bool_)
        f = p[:, 0] * jnp.int32(w) + p[:, 1]
        if los_bits_closed is not None and door_pos is not None and door_closed is not None:
            from jaxcom.mechanics.core_doors import has_los_core_doors
            return jax.vmap(lambda pf: has_los_core_doors(
                los_bits, los_bits_closed, door_pos, door_closed, t_flat, pf, w,
            ))(f)
        word = los_bits[t_flat][f >> jnp.int32(5)]
        return ((word >> (f & jnp.int32(31)).astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0)

    ed = d2d(e_pos)
    others = e_known & (jnp.arange(e_pos.shape[0]) != tgt_idx) & (ed <= r) & line_ok(e_pos)
    sum_others = jnp.sum(jnp.where(others, (r - ed / 2.0) / r, 0.0))
    ad = d2d(a_pos)
    allies = a_alive_other & (ad <= r) & line_ok(a_pos)
    sum_allies = jnp.sum(allies.astype(jnp.float32))
    return sum_others, sum_allies


def _brutal_explosive_efficacy(
    tgt_idx: jnp.ndarray,
    self_pos: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_known: jnp.ndarray,
    a_pos: jnp.ndarray,
    a_alive_other: jnp.ndarray,
    los_bits: jnp.ndarray | None,
    w: int,
    radius: int,
    *,
    los_bits_closed: jnp.ndarray | None = None,
    door_pos: jnp.ndarray | None = None,
    door_closed: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """`AIModule::brutalExplosiveEfficacy` (AIModule.cpp:5419-5495), grenade=true, target = known enemy `tgt_idx`.

    distance2d = ceil(sqrt) (Position.h:118-121). Only enemies this team can see are counted (Fog-legal; the C++
    reads every unit). The voxel line to each unit (5472-5486) uses door-aware tile LOS when doors are active.
    """
    r = jnp.float32(radius)
    tpos = e_pos[tgt_idx]
    sd = jnp.ceil(jnp.sqrt(jnp.sum((self_pos - tpos).astype(jnp.float32) ** 2)))
    eff = jnp.where(sd <= r, -(r - sd / 2.0) / r, 0.0)  # 5435-5443: own faction -> minus
    eff = eff + 1.0  # 5446-5453: the target (a known enemy)
    sum_others, sum_allies = _brutal_explosive_efficacy_parts(
        tgt_idx, e_pos, e_known, a_pos, a_alive_other, los_bits, w, radius,
        los_bits_closed=los_bits_closed, door_pos=door_pos, door_closed=door_closed,
    )
    eff = eff + sum_others
    eff = eff - sum_allies
    return eff


def _exact_discover_threat(
    los_bits: jnp.ndarray,
    er_val: jnp.ndarray,
    tile_y: jnp.ndarray,
    tile_x: jnp.ndarray,
    w: int,
) -> jnp.ndarray:
    """`discoverThreat` (AIModule.cpp:4089-4104) over EVERY enemyReachable tile, for every tile.

    discoverThreat(pos) = max over reachable r with hasTileSight(pos, r) of value(r) / (distance(r, pos) + 1).
    Scans the LOS table one 32-tile word at a time ((H*W, 32) per step).
    """
    n_tiles = er_val.shape[0]
    nw = los_bits.shape[1]
    pad = nw * 32 - n_tiles
    val = jnp.pad(er_val.astype(jnp.float32), (0, pad)).reshape(nw, 32)
    src = jnp.arange(nw * 32, dtype=jnp.int32).reshape(nw, 32)
    sy = (src // jnp.int32(w)).astype(jnp.float32)
    sx = (src % jnp.int32(w)).astype(jnp.float32)
    shifts = jnp.arange(32, dtype=jnp.uint32)
    ty = tile_y.astype(jnp.float32)[:, None]
    tx = tile_x.astype(jnp.float32)[:, None]

    def body(best, j):
        bits = ((los_bits[:, j][:, None] >> shifts[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
        d = jnp.sqrt((ty - sy[j][None, :]) ** 2 + (tx - sx[j][None, :]) ** 2)
        v = jnp.where(bits & (val[j][None, :] > 0.0), val[j][None, :] / (d + 1.0), 0.0)
        return jnp.maximum(best, jnp.max(v, axis=1)), None

    out, _ = jax.lax.scan(body, jnp.zeros((n_tiles,), jnp.float32), jnp.arange(nw))
    return out


def _damage_potential_grid(
    tile_y: jnp.ndarray,
    tile_x: jnp.ndarray,
    rem_tu: jnp.ndarray,
    u_fire: jnp.ndarray,
    u_power: jnp.ndarray,
    u_acc_snap: jnp.ndarray,
    u_acc_aimed: jnp.ndarray,
    u_acc_auto: jnp.ndarray,
    u_snap_tu: jnp.ndarray,
    u_aimed_tu: jnp.ndarray,
    u_auto_tu: jnp.ndarray,
    u_auto_shots: jnp.ndarray,
    u_max_range: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_hp: jnp.ndarray,
    e_armor_4: jnp.ndarray,
    e_facing: jnp.ndarray,
    e_known: jnp.ndarray,
    has_dir_armor: bool,
    acc_pct_exact=None,
    dir_armor_8: bool = False,
) -> jnp.ndarray:
    """Vectorized `AIModule::damagePotential` (`AIModule.cpp:6917-7200`) over (H*W, N).

    Computes kill-efficiency-capped expected damage + remaining-TU potential across Snap/Aimed/Auto.
    """
    dy = (e_pos[None, :, 0] - tile_y[:, None]).astype(jnp.float32)  # (T, N)
    dx = (e_pos[None, :, 1] - tile_x[:, None]).astype(jnp.float32)
    dist = jnp.sqrt(dy * dy + dx * dx)
    dist1 = jnp.maximum(dist, jnp.float32(1.0))
    in_range = dist <= u_max_range.astype(jnp.float32)

    if has_dir_armor:
        if dir_armor_8:
            # AIModule.cpp:7113-7125: 8-way getSideFacingToPosition with diagonal side averaging
            armor = jax.vmap(
                lambda y, x: _side_armor_8(jnp.array([y, x], dtype=jnp.int32), e_pos, e_facing, e_armor_4),
            )(tile_y, tile_x)
        else:
            side = jax.vmap(
                lambda ep, ef: _expected_hit_side(tile_y, tile_x, ep, ef),
                in_axes=(0, 0),
                out_axes=1,
            )(e_pos, e_facing)  # (T, N)
            # Gather armor for (T, N) from e_armor_4 (N, 4)
            e_idx = jnp.arange(e_pos.shape[0], dtype=jnp.int32)[None, :]
            armor = e_armor_4[e_idx, side].astype(jnp.float32)
    else:
        armor = e_armor_4[:, 0].astype(jnp.float32)[None, :]

    # C++ AIModule.cpp:7134, 7145: damageRangeFactor = 2.0 (DAMAGE_RANGE=100 -> 2*power - armor)/2
    base_dmg = jnp.maximum(jnp.float32(0.0), (jnp.float32(2.0) * u_power.astype(jnp.float32) - armor) * jnp.float32(0.5))
    hp = jnp.maximum(jnp.float32(1.0), e_hp.astype(jnp.float32))[None, :]
    rem_tu_col = rem_tu[:, None].astype(jnp.int32)
    fire_f = u_fire.astype(jnp.float32)

    def _mode_pot(wpn_acc, range_lim, shots, mode_tu):
        p = (fire_f * wpn_acc.astype(jnp.float32)) / jnp.float32(10000.0)
        p = jnp.maximum(jnp.float32(0.0), p - jnp.float32(0.02) * jnp.maximum(jnp.float32(0.0), dist - jnp.float32(range_lim)))
        # --- HOOK cpp_info begin (AIModule.cpp:6988-7013: getFiringAccuracy, no dropoff as Options.cpp:254 default false) ---
        if acc_pct_exact is not None:
            p = acc_pct_exact[range_lim].astype(jnp.float32) / jnp.float32(100.0) * jnp.ones_like(dist)
        # --- HOOK cpp_info end ---
        acc = jnp.where(p > 0.0, jnp.minimum(jnp.float32(1.0), p + jnp.maximum(jnp.float32(1.0) - p, jnp.float32(0.0)) / dist1), jnp.float32(0.0))
        valid_m = (mode_tu > jnp.int32(0)) & in_range & e_known[None, :]
        poss = jnp.where(valid_m, rem_tu_col // jnp.maximum(mode_tu, jnp.int32(1)), jnp.int32(0))
        dpe = base_dmg * acc * shots.astype(jnp.float32)
        # AIModule.cpp:7155-7192: Kill efficiency + soft overkill cap + remaining potential
        act_to_kill = jnp.where(dpe > jnp.float32(1e-4), jnp.ceil(hp / jnp.maximum(dpe, jnp.float32(1e-4))), jnp.float32(999.0))
        used = jnp.minimum(poss.astype(jnp.float32), act_to_kill)
        dmg_to_t = dpe * used
        dmg_to_t = jnp.where(dmg_to_t > hp, hp + (dmg_to_t - hp) * jnp.float32(0.1), dmg_to_t)
        rem_pot = jnp.maximum(jnp.float32(0.0), poss.astype(jnp.float32) - used) * dpe
        return jnp.where((poss >= jnp.int32(1)) & valid_m, dmg_to_t + rem_pot, jnp.float32(0.0))

    p_snap = _mode_pot(u_acc_snap, 15.0, jnp.float32(1.0), u_snap_tu)
    p_aim = _mode_pot(u_acc_aimed, 200.0, jnp.float32(1.0), u_aimed_tu)
    p_auto = _mode_pot(u_acc_auto, 7.0, u_auto_shots.astype(jnp.float32), u_auto_tu)
    return jnp.maximum(jnp.maximum(p_snap, p_aim), p_auto)


def _get_team_vis_mask(env, state: EnvState, params: EnvParams, team: jnp.ndarray) -> jnp.ndarray:
    """Return bool (H*W,) visibility mask for `team`."""
    n_tiles = env.height * env.width
    if state.core_vis_bits is not None and (env.static_fow is True or params.enable_fow):
        return _unpack_words_to_bool(state.core_vis_bits[team], n_tiles)
    return state.visible[team].reshape(-1)


def _init_guess_slots(
    terrain: jnp.ndarray,
    last_seen_flat: jnp.ndarray,
    last_explored_turn: jnp.ndarray,
    team: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """Fill any `last_seen_flat == -1` slots with Fog-legal opponent-side walkable tiles.

    NEVER reads any unseen enemy coordinate (`AIModule.cpp:3390-3395, 6178-6211`).
    """
    n = last_seen_flat.shape[0]
    pts0, pts1 = _spawn_guess_order_np(h, w)
    cand = jnp.where(team == jnp.int32(0), jnp.asarray(pts0, dtype=jnp.int32), jnp.asarray(pts1, dtype=jnp.int32))  # (16,)
    t_flat = terrain.reshape(-1)
    is_open_cand = t_flat[cand] == jnp.uint8(TILE_OPEN)
    # Fallback: any open tile in opponent half if a candidate is a wall
    ty_all, tx_all = _tile_coords_np(h, w)
    opp_half = jnp.where(team == jnp.int32(0), jnp.asarray(tx_all) >= (w // 2), jnp.asarray(tx_all) < (w // 2))
    any_open_opp = jnp.argmax((t_flat == jnp.uint8(TILE_OPEN)) & opp_half).astype(jnp.int32)
    cand_safe = jnp.where(is_open_cand, cand, any_open_opp)

    # Sort candidates by lowest last_explored_turn (prefer unexplored spawn tiles)
    exp_scores = last_explored_turn[cand_safe].astype(jnp.int32) * jnp.int32(32) + jnp.arange(16, dtype=jnp.int32)
    order = jnp.argsort(exp_scores)
    ordered_cands = cand_safe[order]

    slot_idx = jnp.arange(n, dtype=jnp.int32) % jnp.int32(16)
    default_guesses = ordered_cands[slot_idx]
    return jnp.where(last_seen_flat < jnp.int32(0), default_guesses, last_seen_flat)


def _update_tracking(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    team: jnp.ndarray,
    turn_incremented: jnp.ndarray,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
) -> BrutalMem:
    """Fog-legal update of `last_explored_turn`, `last_seen_flat`, `turns_since_seen`.

    Implements `AIModule.cpp:3388-3463` and `getNewTileIDToLookForEnemy` (`:6132-6158`).
    Strictly masks all enemy reads by `e_vis & e_alive` — ZERO hidden info leaks.
    """
    h, w = env.height, env.width
    n = env.units_per_team
    n_tiles = h * w
    _, enemy_ids = env._get_slot_maps(state, params, team)
    turn_now = (state.turn_count + jnp.int32(1)).astype(jnp.int16)

    vis_flat = _get_team_vis_mask(env, state, params, team)  # bool (H*W,)
    lexp_t = jnp.where(vis_flat, turn_now, mem.last_explored_turn[team])

    # Strictly Fog-gated enemy visibility
    e_alive_raw = state.unit_alive[enemy_ids]
    e_pos_raw = state.unit_pos[enemy_ids]
    e_flats_raw = e_pos_raw[:, 0] * jnp.int32(w) + e_pos_raw[:, 1]
    e_vis_tile = vis_flat[jnp.clip(e_flats_raw, 0, n_tiles - 1)]
    e_vis_alive = e_alive_raw & e_vis_tile
    # Mask enemy flats immediately so unseen positions can never be read
    e_flats_safe = jnp.where(e_vis_alive, e_flats_raw, jnp.int32(-1))

    ls_t = mem.last_seen_flat[team]
    tss_t = mem.turns_since_seen[team]

    # Increment turns_since_seen on turn boundary for enemies not currently visible
    # SavedBattleGame.cpp:1576, BattleUnit.h:136: cap at 255
    tss_t = jnp.where(
        turn_incremented & (~e_vis_alive),
        jnp.minimum(tss_t + jnp.int16(1), jnp.int16(255)),
        tss_t,
    )
    # Enemies currently visible: update exact last_seen_flat and reset turns_since_seen = 0
    ls_t = jnp.where(e_vis_alive, e_flats_safe, ls_t)
    tss_t = jnp.where(e_vis_alive, jnp.int16(0), tss_t)

    # Check if any previously spotted/guessed tile was checked with NO visible enemy on it
    # (AIModule.cpp:3420-3462): currently visible & empty, or stale (tss > 0) and explored this turn.
    # Note: AIModule.cpp:3443-3444 suppresses reguess ONLY if an *unseen* enemy is on targetTile
    # (omitted here for strict Fog-legality); another *visible* enemy on ls_t does NOT suppress reguess.
    ls_clamped = jnp.clip(ls_t, 0, n_tiles - 1)
    need_reguess = (ls_t >= jnp.int32(0)) & (~e_vis_alive) & (
        vis_flat[ls_clamped] | ((tss_t > jnp.int16(0)) & (lexp_t[ls_clamped] == turn_now))
    )
    # --- HOOK cpp_info begin (AIModule.cpp:3416-3444, exact incl. hidden-state reads) ---
    if params.core_brutal_cpp_info:
        ally_ids_t, _ = env._get_slot_maps(state, params, team)
        a_flats = state.unit_pos[ally_ids_t][:, 0] * jnp.int32(w) + state.unit_pos[ally_ids_t][:, 1]
        own_on = jnp.any(state.unit_alive[ally_ids_t][None, :] & (a_flats[None, :] == ls_t[:, None]), axis=1)
        checked = (lexp_t[ls_clamped] == turn_now) | own_on
        # 3443: a hidden enemy (any of the target faction) standing on the tile keeps the guess
        hid_on = jnp.any((e_alive_raw & ~e_vis_tile)[None, :] & (e_flats_raw[None, :] == ls_t[:, None]), axis=1)
        need_reguess = (ls_t >= jnp.int32(0)) & (~e_vis_alive) & checked & (~hid_on) & e_alive_raw  # 3372: isOut skipped
    # --- HOOK cpp_info end ---

    # If any slot needs re-guessing (`getNewTileIDToLookForEnemy`, AIModule.cpp:6132-6158),
    # run TU-bounded BFS from its previous guessed position and pick stalest/nearest tile.
    wadj = state.core_walk_adj if state.core_walk_adj is not None else _build_walk_adj_fallback(state.terrain, bool(params.enable_diag_clip))
    terrain_tu = state.terrain_tu_cost if (params.enable_terrain_tu_costs and state.terrain_tu_cost is not None) else None
    is_open_flat = (state.terrain == jnp.uint8(TILE_OPEN)).reshape(-1)
    k_reguess = h * w  # exact: converge (C++ full pathfinding)

    _true_flat = jnp.where(e_alive_raw, e_flats_raw, jnp.int32(-1))

    _use_st_rg = (
        (static_tables is not None)
        and (map_id is not None)
        and (static_tables.dist_walk_half is not None)
        and _fast_ties(params)
    )

    def _reguess_one(prev_flat, tss_i, do_it, emax_i, true_i):
        def _do(_):
            if _use_st_rg:
                from jaxcom.mechanics.map_pool import static_dist_row as _st_drow
                d_u8 = _st_drow(static_tables, map_id, jnp.clip(prev_flat, 0, n_tiles - 1))
                c_flat = jnp.where(d_u8 < jnp.uint8(255), d_u8.astype(jnp.int32) * jnp.int32(2), jnp.int32(_INF_I16))
            else:
                py = prev_flat // jnp.int32(w)
                px = prev_flat - py * jnp.int32(w)
                cost_m, _, _ = _tu_reach_map(
                    jnp.array([py, px], dtype=jnp.int32),
                    jnp.int32(0),
                    jnp.bool_(False),
                    wadj,
                    state.terrain,
                    state.unit_grid,
                    iters=k_reguess,
                    ignore_units=True,
                    free_walk_turn=True,
                    kneel_standup=False,
                    terrain_tu=terrain_tu,
                    need_parent=False,
                    active=do_it,
                )
                c_flat = cost_m.reshape(-1).astype(jnp.int32)
            budget = tss_i.astype(jnp.int32) * emax_i
            cand = is_open_flat & (c_flat <= budget) & (lexp_t < turn_now)
            if params.core_brutal_cpp_info:  # AIModule.cpp:6141-6142: tile->getUnit() != unit
                cand = is_open_flat & (c_flat <= budget) & ((lexp_t < turn_now) | (jnp.arange(n_tiles, dtype=jnp.int32) == true_i))
            # AIModule.cpp:6146: TUCost = pn->tuCost + lastExplored * maxTU
            score = jnp.where(cand, c_flat + lexp_t.astype(jnp.int32) * emax_i, jnp.int32(1_000_000_000))
            best = jnp.argmin(score).astype(jnp.int32)
            return jnp.where(jnp.any(cand), best, jnp.int32(-1))

        return jax.lax.cond(do_it, _do, lambda _: prev_flat, operand=None)

    from jaxcom.mechanics.batching import gcond as _ut_gcond
    ls_t = _ut_gcond(
        jnp.any(need_reguess),
        lambda _: jax.vmap(_reguess_one)(ls_t, tss_t, need_reguess, state.unit_max_tu[enemy_ids].astype(jnp.int32), _true_flat),
        lambda _: ls_t,
        None,
    )

    return mem.replace(
        last_seen_flat=mem.last_seen_flat.at[team].set(ls_t),
        turns_since_seen=mem.turns_since_seen.at[team].set(tss_t),
        last_explored_turn=mem.last_explored_turn.at[team].set(lexp_t),
        prev_vis_enemy_mask=mem.prev_vis_enemy_mask.at[team].set(e_vis_alive),
    )


def _precompute_select_unit_ctx(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    team: jnp.ndarray,
    ally_ids: jnp.ndarray,
    a_eligible: jnp.ndarray,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Precompute turn-invariant `(adj_door, reach_cnt, ran_out, dist_sum)` for `_select_next_unit`."""
    h, w = env.height, env.width
    n = env.units_per_team
    a_pos = state.unit_pos[ally_ids]
    a_tu = state.unit_tu[ally_ids]
    a_facing = state.unit_facing[ally_ids]
    a_kneel = state.unit_kneeling[ally_ids]

    # Doorway priority (AIModule.cpp:3239-3261, TileEngine.cpp:6675-6692: 4-dir orthogonal adjacency)
    if params.enable_core_doors and state.core_door_pos is not None:
        dpos = state.core_door_pos  # (M, 2)
        dvalid = dpos[:, 0] >= 0
        dy_d = jnp.abs(a_pos[:, None, 0] - dpos[None, :, 0])
        dx_d = jnp.abs(a_pos[:, None, 1] - dpos[None, :, 1])
        adj_door = jnp.any(dvalid[None, :] & ((dy_d + dx_d) <= 1), axis=1)
    else:
        adj_door = jnp.zeros((n,), dtype=jnp.bool_)

    # Plan C v2 Opt 1: O(1) static distance table lookup for reach_cnt & ran_out (ZERO BFS!)
    if (
        (static_tables is not None)
        and (map_id is not None)
        and (static_tables.dist_walk_half is not None)
        and _fast_ties(params)
    ):
        from jaxcom.mechanics.map_pool import static_dist_row as _st_drow_sel
        a_flats = jnp.clip(a_pos[:, 0].astype(jnp.int32) * jnp.int32(w) + a_pos[:, 1].astype(jnp.int32), 0, h * w - 1)
        d_rows = _st_drow_sel(static_tables, map_id, a_flats).astype(jnp.int32) * jnp.int32(2)  # (N, H*W)
        unocc_f = (state.unit_grid < jnp.int8(0)).reshape(-1)
        tu_col = a_tu[:, None].astype(jnp.int32)
        if bool(params.enable_stamina) and (state.unit_energy is not None):
            tu_col = jnp.minimum(tu_col, state.unit_energy[ally_ids][:, None].astype(jnp.int32))
        reach_m = (d_rows <= tu_col) & (d_rows < jnp.int32(510)) & (unocc_f[None, :] | (d_rows == jnp.int32(0)))
        reach_cnt = jnp.where(a_eligible, jnp.sum(reach_m, axis=1).astype(jnp.float32), jnp.float32(0.0))
        ran_out = a_eligible & jnp.any((d_rows > tu_col) & (d_rows < jnp.int32(510)) & unocc_f[None, :], axis=1)
    else:
        # Reachable tile count (TU-bounded Dijkstra per unit in one vmap)
        wadj = state.core_walk_adj if state.core_walk_adj is not None else _build_walk_adj_fallback(state.terrain, bool(params.enable_diag_clip))
        terrain_tu = state.terrain_tu_cost if (params.enable_terrain_tu_costs and state.terrain_tu_cost is not None) else None
        k_ord = h * w  # exact: converge (C++ full pathfinding)
        use_stamina = bool(params.enable_stamina) and (state.unit_energy is not None)
        a_energy = state.unit_energy[ally_ids] if use_stamina else jnp.full((n,), jnp.int32(_INF_I16), dtype=jnp.int32)

        # Precompute orth/diag step costs and unoccupied mask for exact Pathfinding.cpp:1588 ranOutOfTUs check
        _ro_free = state.unit_grid < jnp.int8(0)
        if terrain_tu is not None:
            _ro_raw = terrain_tu.astype(jnp.int16)
            _ro_orth = jnp.where(_ro_raw <= jnp.int16(0), jnp.int16(4), _ro_raw)
        else:
            _ro_orth = jnp.full((h, w), jnp.int16(4), dtype=jnp.int16)
        _ro_diag = jnp.minimum((_ro_orth * jnp.int16(3)) // jnp.int16(2), jnp.int16(100))
        _ro_orth = jnp.minimum(_ro_orth, jnp.int16(100))
        _ro_wp = jnp.pad(wadj.astype(jnp.int32), 1, constant_values=jnp.int32(0))
        _ro_in_ok = []
        for _d in range(8):
            _sdy, _sdx = int(_DIR_DY_NP[_d]), int(_DIR_DX_NP[_d])
            _src_w = _ro_wp[1 - _sdy : 1 - _sdy + h, 1 - _sdx : 1 - _sdx + w]
            _ro_in_ok.append((((_src_w >> jnp.int32(_d)) & jnp.int32(1)) != 0) & _ro_free)

        def _reach_cnt(pos, fac, knl, tu_u, en_u, elig):
            def _do(_):
                cm, _, _ = _tu_reach_map(
                    pos,
                    fac,
                    knl,
                    wadj,
                    state.terrain,
                    state.unit_grid,
                    iters=k_ord,
                    ignore_units=False,
                    free_walk_turn=bool(params.enable_free_walk_turn),
                    kneel_standup=bool(params.enable_kneel_standup) and not params.core_brutal_cpp_info,  # Pathfinding.cpp:1524
                    terrain_tu=terrain_tu,
                    need_parent=False,
                    max_energy=en_u if use_stamina else None,
                    max_tu=jnp.where(elig, tu_u, jnp.int32(-1)),
                    active=elig,
                )
                tu_i16 = tu_u.astype(jnp.int16)
                cnt = jnp.sum(cm <= tu_i16).astype(jnp.float32)
                # Pathfinding.cpp:1588-1591: ranOutOfTUs=True whenever Dijkstra pops any tile with
                # cm <= tu and examines any walkable unoccupied neighbor with cm + step_c > tu
                # (checked BEFORE checked[nIdx], so even edges to already-reached tiles set ranOutOfTUs).
                ro = jnp.any((cm > tu_i16) & (cm < jnp.int16(_INF_I16)))
                cm_p = jnp.pad(cm, 1, constant_values=jnp.int16(_INF_I16))
                for _d in range(8):
                    _sdy, _sdx = int(_DIR_DY_NP[_d]), int(_DIR_DX_NP[_d])
                    _src_c = cm_p[1 - _sdy : 1 - _sdy + h, 1 - _sdx : 1 - _sdx + w]
                    _sc = _ro_diag if (_d & 1) else _ro_orth
                    ro = ro | jnp.any(_ro_in_ok[_d] & (_src_c <= tu_i16) & ((_src_c + _sc) > tu_i16))
                return cnt, ro

            return jax.lax.cond(elig, _do, lambda _: (jnp.float32(0.0), jnp.bool_(False)), operand=None)

        reach_cnt, ran_out = jax.vmap(_reach_cnt)(a_pos, a_facing, a_kneel, a_tu, a_energy, a_eligible)

    # Sum of distances to alive known/guessed enemies (0 if directly sees any enemy, AIModule.cpp:3209-3285)
    ls = mem.last_seen_flat[team]  # (N,)
    ls_y = ls // jnp.int32(w)
    ls_x = ls - ls_y * jnp.int32(w)
    enemy_team = jnp.int32(1) - team
    enemy_ids = jnp.where(enemy_team == 0, jnp.arange(n, dtype=jnp.int32), jnp.arange(n, 2 * n, dtype=jnp.int32))
    e_alive = state.unit_alive[enemy_ids]
    dy = (ls_y[None, :] - a_pos[:, None, 0]).astype(jnp.float32)
    dx = (ls_x[None, :] - a_pos[:, None, 1]).astype(jnp.float32)
    dist_sum = jnp.sum(
        jnp.where(e_alive[None, :] & (ls[None, :] >= 0), jnp.sqrt(dy * dy + dx * dx), jnp.float32(0.0)),
        axis=1,
    )
    if state.core_unit_vis_bits is not None:
        e_flats = jnp.clip(state.unit_pos[enemy_ids, 0] * jnp.int32(w) + state.unit_pos[enemy_ids, 1], 0, h * w - 1)
        a_vbits = state.core_unit_vis_bits[ally_ids]  # (N, W_words)
        ew = e_flats >> jnp.int32(5)
        eb = (e_flats & jnp.int32(31)).astype(jnp.uint32)
        sees_e = jnp.any(e_alive[None, :] & (((a_vbits[:, ew] >> eb[None, :]) & jnp.uint32(1)) != jnp.uint32(0)), axis=1)
        dist_sum = jnp.where(sees_e, jnp.float32(0.0), dist_sum)
    return adj_door, reach_cnt, ran_out, dist_sum


def _select_next_unit_from_ctx(
    a_eligible: jnp.ndarray,
    sel_ctx: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
) -> jnp.ndarray:
    """Exact Xilmi pairwise BA_WAIT yield chain from precomputed `(adj_door, reach_cnt, ran_out, dist_sum)`."""
    adj_door, reach_cnt, ran_out, dist_sum = sel_ctx
    n = a_eligible.shape[0]
    first_elig = jnp.argmax(a_eligible).astype(jnp.int32)
    idx_n = jnp.arange(n, dtype=jnp.int32)

    def _yield_step(carry):
        cur, visited, done = carry
        other = a_eligible & (idx_n != cur)
        cur_door = adj_door[cur]
        cur_ro = ran_out[cur]
        cur_rc = reach_cnt[cur]
        cur_ds = dist_sum[cur]
        yields_door = (~cur_door) & adj_door
        yields_tu = (~cur_door) & (~adj_door) & jnp.where(
            ~cur_ro,
            cur_rc < reach_cnt,
            ran_out & (cur_ds > dist_sum),
        )
        yields = other & (yields_door | yields_tu)
        any_yield = jnp.any(yields)
        nxt = jnp.argmax(yields).astype(jnp.int32)
        hit_cycle = any_yield & visited[nxt]
        next_cur = jnp.where(done, cur, jnp.where(any_yield, nxt, cur))
        next_done = done | (~any_yield) | hit_cycle
        next_vis = visited.at[next_cur].set(True)
        return next_cur, next_vis, next_done

    vis0 = jnp.zeros((n,), dtype=jnp.bool_).at[first_elig].set(True)
    sel_u, _, _ = jax.lax.fori_loop(
        0, n, lambda _, c: _yield_step(c), (first_elig, vis0, jnp.bool_(False))
    )
    return sel_u.astype(jnp.int8)


def _select_next_unit(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    team: jnp.ndarray,
    mask: jnp.ndarray,
    ally_ids: jnp.ndarray,
    a_eligible: jnp.ndarray,
) -> jnp.ndarray:
    """Xilmi unit ordering (`AIModule.cpp:3191-3318`):
      1. Doorway-adjacent units first (when doors enabled);
      2. Among units with TU left (`~ran_out`), highest reachable tile count first;
      3. Among low-TU units, smallest sum of distances to known/guessed enemies (0 if directly sees an enemy).
    """
    sel_ctx = _precompute_select_unit_ctx(env, state, params, mem, team, ally_ids, a_eligible)
    return _select_next_unit_from_ctx(a_eligible, sel_ctx)


def _fast_core_basic_mask_u(
    env,
    state: EnvState,
    params: EnvParams,
    ally_ids: jnp.ndarray,
    local_u: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact O(1) Core legality for unit `local_u` on basic slots:
    `(moves_8 [0..7], turns_2 [8..9], can_kneel [10], can_stay [cpp_stay_slot])`.
    100% bit-identical to `env.get_action_mask(state, params, _row_of=local_u)` on those slots
    without running 3D shooting LOF, grenade arc, melee, medikit, or prox checks.
    """
    uid = ally_ids[local_u]
    alive = state.unit_alive[uid] & (~state.done)
    pos = state.unit_pos[uid]
    facing = state.unit_facing[uid]
    tu = state.unit_tu[uid]
    kneeling = state.unit_kneeling[uid]

    dir_bits_8 = jnp.arange(8, dtype=jnp.int32)
    is_diag_8 = (dir_bits_8 & jnp.int32(1)) == jnp.int32(1)
    move_tu_8 = jnp.where(is_diag_8, jnp.int32(6), jnp.int32(4))
    ny = pos[0] + jnp.asarray(_DIR_DY_NP, dtype=jnp.int32)
    nx = pos[1] + jnp.asarray(_DIR_DX_NP, dtype=jnp.int32)
    cy = jnp.clip(ny, 0, env.height - 1)
    cx = jnp.clip(nx, 0, env.width - 1)
    unocc = state.unit_grid[cy, cx] == jnp.int8(-1)
    use_tbl = (state.core_los_bits is not None) and (state.core_walk_adj is not None)
    if use_tbl:
        wadj = state.core_walk_adj[pos[0], pos[1]].astype(jnp.int32)
        walk_ok = (((wadj >> dir_bits_8) & jnp.int32(1)) != jnp.int32(0)) & unocc
    else:
        in_b = (ny >= 0) & (ny < env.height) & (nx >= 0) & (nx < env.width)
        walk_ok = in_b & (state.terrain[cy, cx] == jnp.uint8(TILE_OPEN)) & unocc
        if params.enable_diag_clip:
            c1_blk = state.terrain[pos[0], cx] == jnp.uint8(TILE_FULL_WALL)
            c2_blk = state.terrain[cy, pos[1]] == jnp.uint8(TILE_FULL_WALL)
            walk_ok = walk_ok & ((~is_diag_8) | (~(c1_blk | c2_blk)))
    if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
        raw_m8 = state.terrain_tu_cost[cy, cx].astype(jnp.int32)
        orth_m8 = jnp.where(raw_m8 <= jnp.int32(0), jnp.int32(4), raw_m8)
        diag_m8 = (orth_m8 * jnp.int32(3)) // jnp.int32(2)
        step_tu_8 = jnp.minimum(jnp.int32(100), jnp.where(is_diag_8, diag_m8, orth_m8))
    else:
        step_tu_8 = move_tu_8
    if params.enable_free_walk_turn:
        t_cost = step_tu_8
    else:
        t_cost = jax.vmap(lambda d: turn_steps(facing, d))(dir_bits_8) + step_tu_8
    if params.enable_kneel_standup:
        t_cost = t_cost + jnp.where(kneeling, jnp.int32(8), jnp.int32(0))
    moves = alive & walk_ok & (tu >= t_cost)
    if params.enable_core_doors:
        from jaxcom.mechanics.core_doors import core_doors_move_mask_overlay
        moves = core_doors_move_mask_overlay(
            state, params, pos, facing, tu, alive, moves, env.height, env.width,
            unocc=unocc, t_cost=t_cost,
        )
    if params.core_stamina:
        from jaxcom.mechanics.core_stamina import move_energy_cost
        if params.core_cpp_rules and params.enable_core_doors:
            if getattr(state, "core_door_west", None) is not None and getattr(state, "core_door_north", None) is not None:
                from jaxcom.mechanics.core_doors import edge_door_walk_cross_8
                is_door_8 = edge_door_walk_cross_8(state.core_door_west, state.core_door_north, pos, env.height, env.width)
            else:
                in_b_s = (ny >= 0) & (ny < env.height) & (nx >= 0) & (nx < env.width)
                is_door_8 = in_b_s & (state.terrain[cy, cx] == jnp.uint8(TILE_DOOR_CLOSED))
            eff_eu_8 = move_energy_cost(move_tu_8 + jnp.where(is_door_8, jnp.int32(4), jnp.int32(0)))
        else:
            eff_eu_8 = move_energy_cost(move_tu_8)
        moves = moves & (state.unit_energy[uid] >= eff_eu_8)

    can_turn = alive & (tu >= jnp.int32(1 if params.enable_free_walk_turn else 4))
    turns = jnp.array([can_turn, can_turn], dtype=jnp.bool_)
    kneel_cost = jnp.where(kneeling, jnp.int32(8), jnp.int32(4))
    is_alien_non_kneeler = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (state.unit_orig_team[uid] == jnp.int32(1))
    can_kneel = alive & (~state.unit_is_large[uid]) & (~is_alien_non_kneeler) & (tu >= kneel_cost)
    can_stay = jnp.asarray(bool(params.core_cpp_rules), dtype=jnp.bool_) & alive & (tu >= jnp.int32(1))
    return moves, turns, can_kneel, can_stay


def _tu_cost_to_reach_position(
    target_flat: jnp.ndarray,
    cost_flat: jnp.ndarray,
    los_bits: jnp.ndarray | None,
    h: int,
    w: int,
    terrain: jnp.ndarray | None = None,
    is_w_door: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Verbatim `AIModule::tuCostToReachPosition` (`AIModule.cpp:4688-4722`).

    Returns exact TU cost if `target_flat` is reachable (`cost < _INF_I16`), else the TU cost
    of the closest reachable tile within Euclidean distance < 3 (`dy^2 + dx^2 <= 8`) that has
    tile sight to `target_flat` (breaking distance ties by lowest TU cost, matching Dijkstra pop
    order), or `10000` if no such nearby tile exists.
    """
    n_tiles = h * w
    t_safe = jnp.clip(target_flat, 0, n_tiles - 1)
    exact_c = cost_flat[t_safe]
    ty = t_safe // jnp.int32(w)
    tx = t_safe - ty * jnp.int32(w)

    # 5x5 neighborhood covers every integer offset with dy^2 + dx^2 < 9 (dist < 3.0)
    off = jnp.asarray([-2, -1, 0, 1, 2], dtype=jnp.int32)
    dy = jnp.repeat(off, 5)  # (25,)
    dx = jnp.tile(off, 5)    # (25,)
    d2 = dy * dy + dx * dx   # (25,) in 0..8
    ny = ty + dy
    nx = tx + dx
    in_b = (ny >= 0) & (ny < jnp.int32(h)) & (nx >= 0) & (nx < jnp.int32(w))
    nb_flat = jnp.clip(ny, 0, h - 1) * jnp.int32(w) + jnp.clip(nx, 0, w - 1)
    nb_cost = cost_flat[nb_flat]
    if los_bits is not None:
        t_row = los_bits[t_safe]  # (W_words,)
        has_sight = ((t_row[nb_flat >> jnp.int32(5)] >> (nb_flat & jnp.int32(31)).astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0)
    else:
        has_sight = jnp.ones((25,), dtype=jnp.bool_)
    if terrain is not None and is_w_door is not None:
        def _chk_doors(_):
            from jaxcom.mechanics.core_brutal_cpp_info import has_tile_sight_batch

            act = in_b & (nb_cost < jnp.int32(_INF_I16)) & (d2 > jnp.int32(0)) & has_sight
            return has_sight & ((d2 == jnp.int32(0)) | has_tile_sight_batch(
                jnp.clip(nx, 0, w - 1),
                jnp.clip(ny, 0, h - 1),
                jnp.full((25,), tx, dtype=jnp.int32),
                jnp.full((25,), ty, dtype=jnp.int32),
                act,
                terrain,
                is_w_door,
                terrain == jnp.uint8(TILE_FULL_WALL),
                terrain == jnp.uint8(1),
                h,
                w,
            ))

        from jaxcom.mechanics.batching import gcond as _tcr_gcond
        has_sight = _tcr_gcond(
            (exact_c >= jnp.int32(_INF_I16)) & jnp.any(terrain == jnp.uint8(TILE_DOOR_CLOSED)) & jnp.any(in_b & (nb_cost < jnp.int32(_INF_I16)) & (d2 > jnp.int32(0)) & has_sight),
            _chk_doors,
            lambda _: has_sight,
            None,
        )

    valid = in_b & (nb_cost < jnp.int32(_INF_I16)) & has_sight
    # Minimize (d2, nb_cost, nb_flat) in signed int32: matches C++ strict `< closestDistToTarget` over Dijkstra-ordered nodes
    key = jnp.where(
        valid,
        d2 * jnp.int32(100_000_000)
        + nb_cost * jnp.int32(4096)
        + jnp.minimum(nb_flat, jnp.int32(4095)),
        jnp.int32(2_000_000_000),
    )
    best_k = jnp.argmin(key)
    nearby_c = jnp.where(jnp.any(valid), nb_cost[best_k], jnp.int32(10000))
    return jnp.where(exact_c < jnp.int32(_INF_I16), exact_c, nearby_c)


def _pick_unit_to_walk_to(
    cost_flat: jnp.ndarray,
    los_bits: jnp.ndarray | None,
    e_guess_flat: jnp.ndarray,
    e_tss: jnp.ndarray,
    e_has_guess: jnp.ndarray,
    my_max_tu: jnp.ndarray,
    h: int,
    w: int,
    terrain: jnp.ndarray | None = None,
    is_w_door: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Verbatim `AIModule.cpp:3480, 3489-3494`: pick enemy slot minimizing `tuCostToReachPosition + tss * myMaxTU`."""
    tu_to_g = jax.vmap(lambda gf: _tu_cost_to_reach_position(gf, cost_flat, los_bits, h, w, terrain=terrain, is_w_door=is_w_door))(e_guess_flat)
    walk_path_score = jnp.where(
        e_has_guess,
        tu_to_g + e_tss.astype(jnp.int32) * my_max_tu,
        jnp.int32(1_000_000_000),
    )
    target_e = jnp.argmin(walk_path_score).astype(jnp.int32)
    return target_e, walk_path_score


def _plan_single_unit_once(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    team: jnp.ndarray,
    u: jnp.ndarray,
    mask: jnp.ndarray | None,
    ally_ids: jnp.ndarray,
    enemy_ids: jnp.ndarray,
    lane_active: jnp.ndarray | None = None,
    turn_cache: dict | None = None,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    u_mask_override: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, BrutalMem, jnp.ndarray, jnp.ndarray]:
    """Run one iteration of Xilmi `brutalThink` for local unit `u`."""
    _la = jnp.bool_(True) if lane_active is None else jnp.asarray(lane_active, dtype=jnp.bool_)
    h, w = env.height, env.width
    n = env.units_per_team
    n_tiles = h * w
    k_per_u = env.actions_per_unit
    rules = params.rules
    base_act = u.astype(jnp.int32) * jnp.int32(k_per_u)
    u_mask = u_mask_override if u_mask_override is not None else jax.lax.dynamic_slice(mask, (base_act,), (k_per_u,))
    _use_st = (static_tables is not None) and (map_id is not None) and _fast_2d(params) and _fast_ties(params) and _fast_scout_topk(params)
    _use_st_dist = _use_st and (static_tables.dist_walk_half is not None)

    uid = ally_ids[u]
    my_pos = state.unit_pos[uid]
    my_flat = my_pos[0] * jnp.int32(w) + my_pos[1]
    my_facing = state.unit_facing[uid]
    my_kneel = state.unit_kneeling[uid]
    my_tu = state.unit_tu[uid]
    my_max_tu = state.unit_max_tu[uid]
    my_fire = state.unit_firing[uid]
    my_react = state.unit_reactions[uid]

    if params.core_weapon_set != "classic":
        from jaxcom.mechanics.core_weapons import XCOM1_NUM_WEAPONS
        wid = jnp.clip(state.unit_weapon_id[uid], 0, XCOM1_NUM_WEAPONS - 1)
        u_ammo = jnp.where(rules.weapon_clip_size[wid] < 0, jnp.int32(99), state.unit_ammo[uid]) if params.enable_reload else jnp.int32(12)
    else:
        wid = jnp.clip(state.unit_weapon_id[uid], 0, 2)
        u_ammo = state.unit_ammo[uid] if params.enable_reload else jnp.int32(12)

    u_power = rules.weapon_power[wid]
    u_acc_snap = rules.weapon_acc_snap[wid]
    u_acc_aimed = rules.weapon_acc_aimed[wid]
    u_acc_auto = rules.weapon_acc_auto[wid]
    u_snap_tu = get_action_tu_cost(my_max_tu, rules.weapon_tu_snap[wid])
    u_aimed_tu = get_action_tu_cost(my_max_tu, rules.weapon_tu_aimed[wid])
    u_auto_tu_pct = rules.weapon_tu_auto[wid]
    u_auto_tu = get_action_tu_cost(my_max_tu, u_auto_tu_pct)
    u_auto_shots = jnp.maximum(jnp.int32(1), rules.weapon_auto_shots[wid])
    u_max_range = rules.weapon_max_range[wid]
    _has_main_wpn = (u_ammo > jnp.int32(0)) if params.enable_reload else jnp.bool_(True)
    if params.core_brutal_cpp_info:  # BattleUnit.h:527, AIModule.cpp:3499, 6108: empty finite gun -> maxRange 0
        u_max_range = jnp.where(_has_main_wpn, jnp.int32(200), jnp.int32(0))
    min_attack_tu = jnp.where(u_snap_tu > 0, u_snap_tu, jnp.where(u_aimed_tu > 0, u_aimed_tu, jnp.maximum(u_auto_tu, jnp.int32(1))))

    # Strictly Fog-gated enemy state
    vis_flat = _get_team_vis_mask(env, state, params, team)
    e_alive_raw = state.unit_alive[enemy_ids]
    e_pos_raw = state.unit_pos[enemy_ids]
    e_flats_raw = e_pos_raw[:, 0] * jnp.int32(w) + e_pos_raw[:, 1]
    e_vis = e_alive_raw & vis_flat[jnp.clip(e_flats_raw, 0, n_tiles - 1)]
    _e_vis_now = e_vis  # seen right now (C++ _visibleEnemies / selectNearestTarget), before the spotted-this-turn extension
    # --- HOOK cpp_info begin (AIModule.cpp:3180-3187, brutalValidTarget: a target is valid when getTurnsSinceSeen(faction) == 0,
    # i.e. spotted by any unit of the team this turn, not only when visible now; same rule as env.get_action_mask) ---
    if params.core_brutal_cpp_info:
        e_vis = e_vis | (e_alive_raw & (mem.turns_since_seen[team] == jnp.int16(0)))
    # --- HOOK cpp_info end ---

    e_pos = jnp.where(e_vis[:, None], e_pos_raw, jnp.int32(0))
    e_flats = jnp.where(e_vis, e_flats_raw, jnp.int32(0))
    e_facing = jnp.where(e_vis, state.unit_facing[enemy_ids], jnp.int32(0))
    e_hp = jnp.where(e_vis, state.unit_hp[enemy_ids], jnp.int32(30))
    e_armor_4 = jnp.where(e_vis[:, None], state.unit_armor[enemy_ids], jnp.int32(12))
    if params.core_brutal_cpp_info:
        from jaxcom.mechanics import core_brutal_cpp_info as _cbi
        _undam_4_all = _cbi.undamaged_armor_4(state, params)
        _undam_u_all = _cbi.undamaged_under_armor(state, params)
        e_armor_4 = _undam_4_all[enemy_ids]  # AIModule.cpp:5284-5298, 7110-7124: undamaged armor
    e_react = jnp.where(e_vis, state.unit_reactions[enemy_ids], jnp.int32(0))
    e_tu = jnp.where(e_vis, state.unit_tu[enemy_ids], jnp.int32(0))
    e_max_tu_vis = state.unit_max_tu[enemy_ids]  # C++ getMaxTU(unit): AI knows enemy max TU

    # Known/guessed enemy positions (from Fog-legal BrutalMem)
    e_guess_flat = mem.last_seen_flat[team]  # (N,)
    e_has_guess = e_guess_flat >= jnp.int32(0)
    # --- HOOK cpp_info begin (AIModule.cpp:3372, 3805: isOut enemies are skipped) ---
    if params.core_brutal_cpp_info:
        e_has_guess = e_has_guess & state.unit_alive[enemy_ids]
    # --- HOOK cpp_info end ---
    e_guess_y = jnp.clip(e_guess_flat // jnp.int32(w), 0, h - 1)
    e_guess_x = jnp.clip(e_guess_flat - e_guess_y * jnp.int32(w), 0, w - 1)
    e_guess_pos = jnp.stack([e_guess_y, e_guess_x], axis=-1)
    e_tss = mem.turns_since_seen[team]

    # Reset TU reserve if TU changed unexpectedly (AIModule.cpp:3326-3330)
    hide_res = mem.hide_tu_reserve[team, u]
    tu_at_res = mem.tu_at_reserve[team, u]
    # Keep hide_res if we just arrived at bestAttackPosition (tu_at_res == -1 sentinel) or TU matches
    hide_res = jnp.where((tu_at_res >= jnp.int16(0)) & (tu_at_res != my_tu.astype(jnp.int16)), jnp.int16(-1), hide_res)
    allowed_atk = mem.allowed_attack[team, u]
    in_contact = mem.contact[team, u]
    # --- HOOK cpp_info begin (AIModule.cpp:3349: contact = _unit->getTurnsSinceSeen(_targetFaction) == 0, i.e. the enemy has seen ME) ---
    if params.core_brutal_cpp_info:
        seen_now = _get_team_vis_mask(env, state, params, jnp.int32(1) - team)[my_pos[0].astype(jnp.int32) * jnp.int32(w) + my_pos[1].astype(jnp.int32)]
        in_contact = seen_now | (mem.turns_since_seen[jnp.int32(1) - team, u] == jnp.int16(0))
    # --- HOOK cpp_info end ---

    # ------------------------------------------------------------------
    # PHASE 1: Attack from current position (`AIModule.cpp:3503-3573, 4602-4686`)
    # Exact brutalScoreFiringMode port (+ TU reservation for peek-fire-retreat)
    # ------------------------------------------------------------------
    tu_for_shot = jnp.where(hide_res > jnp.int16(0), jnp.maximum(jnp.int32(0), my_tu - hide_res.astype(jnp.int32)), my_tu)
    # --- HOOK cpp_info begin (AIModule.cpp:5137, 5334: tuTotal = _unit->getTimeUnits(); 4651-4663: hide reserve added to each mode's cost) ---
    _hide_extra = jnp.int32(0)
    if params.core_brutal_cpp_info:
        tu_for_shot = my_tu
        _hide_extra = jnp.where(hide_res > jnp.int16(0), hide_res.astype(jnp.int32), jnp.int32(0))
    # --- HOOK cpp_info end ---
    d2_e = jnp.sum((e_pos - my_pos[None, :]) ** 2, axis=-1)
    dist_e = jnp.sqrt(d2_e.astype(jnp.float32))
    # relevantArmor: side facing the shooter, always (AIModule.cpp:5288-5299)
    armor_e = _side_armor_8(my_pos, e_pos, e_facing, e_armor_4)

    # getFiringAccuracy (BattleUnit.cpp:2804-2899): exact integer chain + getAccuracyModifier (HP/wounds) + 115% kneel
    from jaxcom.mechanics.core_acc_v4 import firing_accuracy_pct as _v4_fire_acc, wounds_for_weapon as _v4_wounds
    my_hp = state.unit_hp[uid]
    my_max_hp = state.unit_max_hp[uid]
    my_two_h = rules.weapon_two_handed[wid]
    my_w_wpn = _v4_wounds(state, uid, my_two_h)
    my_w_1h = _v4_wounds(state, uid, jnp.bool_(False))
    one_n = jnp.ones((n,), jnp.float32)

    # Options::battleUFOExtenderAccuracy defaults to false (Options.cpp:254 -> upperLimit=200 for all modes)
    use_ufo_ext = bool(params.enable_oxce_accuracy_dropoff) and (not bool(params.core_acc_v4))

    def _shot(acc_w, limit_ext, shots, cost):
        acc_p = _v4_fire_acc(my_fire, acc_w, my_kneel, my_hp, my_max_hp, my_w_wpn).astype(jnp.float32)
        lim = limit_ext if use_ufo_ext else 200.0
        cost_eff = jnp.where(cost > jnp.int32(0), cost + _hide_extra, cost)
        return _brutal_score_firing_mode(
            acc_p * one_n, dist_e, d2_e, lim, u_max_range, 2.0, shots,
            tu_for_shot, cost_eff, u_power * one_n, armor_e, one_n, is_hit=False, stun_type=False,
            require_full_tu=bool(params.core_brutal_cpp_info),
        )

    sc_snap = _shot(u_acc_snap, 15.0, jnp.float32(1.0), u_snap_tu)
    sc_aim = _shot(u_acc_aimed, 200.0, jnp.float32(1.0), u_aimed_tu)
    sc_auto = _shot(u_acc_auto, 7.0, u_auto_shots.astype(jnp.float32), u_auto_tu)

    # Mask by exact action_mask legality (guarantees LOF, ammo, range, TU)
    snap_legal = u_mask[11 : 11 + n] & e_vis
    aim_legal = u_mask[11 + n : 11 + 2 * n] & e_vis
    auto_legal = u_mask[11 + 2 * n : 11 + 3 * n] & e_vis
    he_legal = u_mask[11 + 3 * n : 11 + 4 * n] & e_vis

    _my_sees_e = jnp.zeros((n,), dtype=jnp.bool_)
    _e_ctl = jnp.ones((n,), dtype=jnp.bool_)
    _e_al_s = state.unit_alive[enemy_ids]
    _e_pos_s = state.unit_pos[enemy_ids]
    _e_flat_s = jnp.clip(_e_pos_s[:, 0].astype(jnp.int32) * jnp.int32(w) + _e_pos_s[:, 1].astype(jnp.int32), 0, h * w - 1)
    _my_f = my_pos[0].astype(jnp.int32) * jnp.int32(w) + my_pos[1].astype(jnp.int32)
    if params.core_brutal_cpp_info:
        from jaxcom.mechanics.core_brutal_cpp_info import can_target_unit_ai_batch
        if state.core_los_bits is not None:
            from jaxcom.mechanics.core_tables import cone_bits_table_np, range9_bits_table_np
            _cone_s = jnp.asarray(cone_bits_table_np(h, w))
            _los_s = state.core_los_bits
            _ew_s, _eb_s = _e_flat_s >> jnp.int32(5), (_e_flat_s & jnp.int32(31)).astype(jnp.uint32)
            _in_cone_s = ((_cone_s[_my_f, my_facing, _ew_s] >> _eb_s) & jnp.uint32(1)) != jnp.uint32(0)
            if bool(params.enable_core_doors) and (state.core_los_bits_closed is not None) and (state.core_door_pos is not None) and (state.core_door_closed is not None):
                from jaxcom.mechanics.core_doors import has_los_core_doors
                _my_los_e = jax.vmap(lambda ef: has_los_core_doors(
                    state.core_los_bits, state.core_los_bits_closed, state.core_door_pos, state.core_door_closed, _my_f, ef, w,
                ))(_e_flat_s)
            else:
                _my_los_e = ((_los_s[_my_f, _ew_s] >> _eb_s) & jnp.uint32(1)) != jnp.uint32(0)
            _my_sees_e = _e_al_s & _in_cone_s & _my_los_e
            if getattr(params, "core_night", False) and state.core_lit_bits is not None:
                _lit_r9 = state.core_lit_bits | jnp.asarray(range9_bits_table_np(h, w))[_my_f]
                _my_sees_e = _my_sees_e & (((_lit_r9[_ew_s] >> _eb_s) & jnp.uint32(1)) != jnp.uint32(0))
        _ukn = state.unit_kneeling if getattr(state, "unit_kneeling", None) is not None else jnp.zeros((state.unit_pos.shape[0],), dtype=jnp.bool_)
        _uh = jnp.where(_ukn, jnp.int32(14), jnp.int32(22))
        _e_ctl = can_target_unit_ai_batch(
            my_pos[1].astype(jnp.int32), my_pos[0].astype(jnp.int32), my_kneel,
            _e_pos_s[:, 1].astype(jnp.int32), _e_pos_s[:, 0].astype(jnp.int32), _ukn[enemy_ids],
            (e_vis | _my_sees_e) & _la, state.terrain, state.unit_grid, _uh, uid.astype(jnp.int32),
            _get_direction_to, h, w,
        )
        # AIModule.cpp:5367: brutalScoreFiringMode checks TileEngine::canTargetUnit
        snap_legal = snap_legal & _e_ctl
        aim_legal = aim_legal & _e_ctl
        auto_legal = auto_legal & _e_ctl

    # --- HOOK cpp_info begin (AIModule.cpp:5367: C++ scores every valid target that passes canTargetUnit; no env LOF mask) ---
    if params.core_brutal_cpp_info:
        _raw_fire_sc = (sc_snap, sc_aim, sc_auto)
        _cpp_fire_ok = e_vis & _e_ctl
    # --- HOOK cpp_info end ---
    neg = jnp.float32(-1e9)
    sc_snap = jnp.where(snap_legal & (sc_snap > 0.0), sc_snap, neg)
    sc_aim = jnp.where(aim_legal & (sc_aim > 0.0), sc_aim, neg)
    sc_auto = jnp.where(auto_legal & (sc_auto > 0.0), sc_auto, neg)

    a_pos_p1 = state.unit_pos[ally_ids]
    a_alive_oth_p1 = state.unit_alive[ally_ids] & (jnp.arange(n, dtype=jnp.int32) != u.astype(jnp.int32))
    # BA_THROW of the belt HE grenade (AIModule.cpp:5239-5260, 5280-5283), radius 5 (xcom1 STR_GRENADE)
    if params.enable_grenades or params.core_exact_he:
        from jaxcom.mechanics.core_he import CORE_HE_BLAST_RADIUS
        from jaxcom.mechanics.explosives import get_grenade_tu_cost
        if state.unit_under_armor is not None:
            under_raw = state.unit_under_armor[enemy_ids]
        elif getattr(state, "unit_armor_id", None) is not None and hasattr(rules, "armor_under"):
            under_raw = rules.armor_under[state.unit_armor_id[enemy_ids]]
        else:
            under_raw = jnp.zeros((n,), jnp.int32)
        e_under = jnp.where(e_vis, under_raw, jnp.int32(0)).astype(jnp.float32)
        _use_door_los = bool(params.enable_core_doors) and (state.core_los_bits_closed is not None)
        _ex_pos, _ex_known = (e_pos, e_vis)
        if params.core_brutal_cpp_info:  # C++ counts every unit's true position and undamaged under-armor
            _ex_pos = jnp.where(e_vis[:, None], e_pos, state.unit_pos[enemy_ids])
            _ex_known = state.unit_alive[enemy_ids]
            e_under = _undam_u_all[enemy_ids].astype(jnp.float32)
        _has_he_any = (state.unit_he_grenades[uid] > jnp.int32(0)) if getattr(state, "unit_he_grenades", None) is not None else jnp.bool_(True)
        from jaxcom.mechanics.batching import gcond as _bf_gc_ex
        _sum_oth, _sum_all = _bf_gc_ex(
            _has_he_any & _la,
            lambda _: jax.vmap(lambda t: _brutal_explosive_efficacy_parts(
                t, _ex_pos, _ex_known, a_pos_p1, a_alive_oth_p1, state.core_los_bits, w, int(CORE_HE_BLAST_RADIUS),
                los_bits_closed=state.core_los_bits_closed if _use_door_los else None,
                door_pos=state.core_door_pos if _use_door_los else None,
                door_closed=state.core_door_closed if _use_door_los else None,
            ))(jnp.arange(n, dtype=jnp.int32)),
            lambda _: (jnp.zeros((n,), dtype=jnp.float32), jnp.zeros((n,), dtype=jnp.float32)),
            None,
        )
        _r_ex = jnp.float32(int(CORE_HE_BLAST_RADIUS))
        _sd_ex = jnp.ceil(jnp.sqrt(jnp.sum((my_pos[None, :] - _ex_pos).astype(jnp.float32) ** 2, axis=-1)))
        _self_pen_ex = jnp.where(_sd_ex <= _r_ex, -(_r_ex - _sd_ex / 2.0) / _r_ex, 0.0)
        expl = ((_self_pen_ex + 1.0) + _sum_oth) - _sum_all
        he_cost = get_grenade_tu_cost(my_max_tu, params)
        if params.core_brutal_cpp_info:
            # AIModule.cpp:4614-4618: belt-to-hand draw (+4 TU) + prime (50%) + throw (25%) + hide reserve (4653)
            if not params.enable_grenade_prime_tu:
                he_cost = he_cost + get_action_tu_cost(my_max_tu, jnp.int32(50))
            if not params.enable_oxce_rf_threshold_and_killer_reveal:
                he_cost = he_cost + jnp.int32(4)
            _he_cost_p2 = he_cost
            he_cost = he_cost + _hide_extra
            _expl_base_n = ((jnp.float32(0.0) + 1.0) + _sum_oth) - _sum_all
        he_acc_p = _v4_fire_acc(state.unit_throwing[uid], jnp.int32(100), jnp.bool_(False), my_hp, my_max_hp, my_w_1h).astype(jnp.float32)
        sc_he = _brutal_score_firing_mode(
            he_acc_p * one_n, dist_e, d2_e, None, None, 0.0, jnp.float32(1.0),
            tu_for_shot, he_cost, jnp.float32(HE_GRENADE_POWER) * one_n, e_under, expl, is_hit=False, stun_type=False,
            require_full_tu=bool(params.core_brutal_cpp_info),
        )
        # validateArcingShot (AIModule.cpp:5354-5362, 5972ff -> TileEngine::validateThrow): exact 3D parabola check
        if params.core_brutal_cpp_info:
            from jaxcom.mechanics import core_brutal_cpp_info as _cbi
            _e_tv_p1 = state.terrain[jnp.clip(e_pos[:, 0], 0, h - 1), jnp.clip(e_pos[:, 1], 0, w - 1)]
            _e_ter_ok_p1 = (_e_tv_p1 != jnp.uint8(TILE_FULL_WALL)) & (_e_tv_p1 != jnp.uint8(TILE_HALF_COVER))
            _he_cand = _la & he_legal & (expl > 0.0) & (sc_he > 0.0) & _e_ter_ok_p1 & (d2_e >= jnp.int32(1)) & (d2_e <= jnp.int32(400))
            _w_door_p1 = _cbi.west_door_mask(state.terrain, h, w)
            _uh_p1 = jnp.where(
                state.unit_kneeling if getattr(state, "unit_kneeling", None) is not None else jnp.zeros((state.unit_pos.shape[0],), dtype=jnp.bool_),
                jnp.int32(14), jnp.int32(22),
            )
            from jaxcom.mechanics.batching import gcond as _bf_gc_th
            arc_ok = _bf_gc_th(
                jnp.any(_he_cand),
                lambda _: _cbi.validate_throw_batch(
                    my_pos[1].astype(jnp.int32), my_pos[0].astype(jnp.int32),
                    e_pos[:, 1].astype(jnp.int32), e_pos[:, 0].astype(jnp.int32),
                    my_kneel, _he_cand, state.terrain, state.unit_grid, _uh_p1,
                    _w_door_p1, _get_direction_to, uid.astype(jnp.int32), h, w,
                ),
                lambda _: jnp.zeros((n,), dtype=jnp.bool_),
                None,
            )
        else:
            from jaxcom.mechanics.explosives import clamp_throw_to_wall
            land_aim = jax.vmap(lambda tp: clamp_throw_to_wall(state.terrain, my_pos, tp))(e_pos)
            arc_ok = jnp.all(land_aim == e_pos, axis=-1)
        sc_he = jnp.where(he_legal & arc_ok & (expl > 0.0) & (sc_he > 0.0), sc_he, neg)
    else:
        sc_he = jnp.full((n,), neg, dtype=jnp.float32)

    # BA_HIT with the stun rod (AIModule.cpp:5191-5207, 4602-4686): accuracyMelee 100, no dodge, DT_STUN
    melee_slot = 13 + 4 * n
    if params.core_melee:
        m_cost = get_action_tu_cost(my_max_tu, jnp.int32(rules.stun_rod_tu_pct))
        if params.core_brutal_cpp_info:
            m_cost = jnp.where(m_cost > jnp.int32(0), m_cost + _hide_extra, m_cost)
        m_acc_p = _v4_fire_acc(jnp.int32(100), jnp.int32(100), jnp.bool_(False), my_hp, my_max_hp, my_w_1h).astype(jnp.float32)
        sc_m = _brutal_score_firing_mode(
            m_acc_p * one_n, dist_e, d2_e, None, None, 0.0, jnp.float32(1.0), tu_for_shot, m_cost,
            jnp.float32(rules.stun_rod_power) * one_n, armor_e, one_n, is_hit=True, stun_type=True,
        )
        sc_m = jnp.where(e_vis & (d2_e <= 2) & (sc_m > 0.0), sc_m, neg)
        sc_melee = jnp.where(u_mask[melee_slot], jnp.max(sc_m), neg)[None]
    else:
        sc_melee = jnp.full((1,), neg, dtype=jnp.float32)

    all_atk_sc = jnp.concatenate([sc_snap, sc_aim, sc_auto, sc_he, sc_melee], axis=0)  # (4*N+1,)
    best_atk_idx = jnp.argmax(all_atk_sc).astype(jnp.int32)
    best_atk_sc = all_atk_sc[best_atk_idx]
    # --- HOOK cpp_info begin (AIModule.cpp:3400-3401, 3506-3512: at full TU, no attack check without damagePotentialFromCurrentPosition) ---
    if params.core_brutal_cpp_info:
        _acc_x = {lim_: _v4_fire_acc(my_fire, a_, my_kneel, my_hp, my_max_hp, my_w_wpn) for lim_, a_ in ((15.0, u_acc_snap), (200.0, u_acc_aimed), (7.0, u_acc_auto))}
        _dpc = _damage_potential_grid(my_pos[0:1], my_pos[1:2], my_tu[None], my_fire, u_power, u_acc_snap, u_acc_aimed, u_acc_auto, u_snap_tu, u_aimed_tu, u_auto_tu, u_auto_shots, u_max_range, e_pos, e_hp, e_armor_4, e_facing, e_vis, bool(params.enable_directional_armor), acc_pct_exact=_acc_x, dir_armor_8=True)
        _imm = (state.unit_energy[uid] <= 0) if params.core_stamina else jnp.bool_(False)
        # damagePotential also counts the belt grenade (BA_THROW) and melee (BA_HIT) (6917-6936), approximated by
        # their phase-1 scores: only a firearm-mode choice is blocked when the firearm potential is 0
        _gate = (my_tu == my_max_tu) & (jnp.max(_dpc) <= jnp.float32(0.0)) & ~_imm
    # --- HOOK cpp_info end ---
    can_phase1_atk = allowed_atk & (best_atk_sc > jnp.float32(0.0))
    if params.core_brutal_cpp_info:  # --- HOOK cpp_info (3506-3512 gate, see above) ---
        can_phase1_atk = can_phase1_atk & ~(_gate & (best_atk_idx < jnp.int32(3 * n)))
    phase1_act = base_act + jnp.where(best_atk_idx < jnp.int32(4 * n), jnp.int32(11) + best_atk_idx, jnp.int32(melee_slot))

    # Kneel before Aimed/Auto (`AIModule.cpp:3560-3564`)
    is_aim_or_auto = (best_atk_idx >= jnp.int32(n)) & (best_atk_idx < jnp.int32(3 * n))
    shot_cost_chosen = jnp.where(best_atk_idx < jnp.int32(2 * n), u_aimed_tu, u_auto_tu)
    kneel_hide_extra = jnp.where(hide_res > jnp.int16(0), hide_res.astype(jnp.int32) + jnp.int32(8), jnp.int32(0))
    want_kneel = (
        can_phase1_atk
        & is_aim_or_auto
        & (~my_kneel)
        & u_mask[10]
        & (my_tu >= jnp.int32(4) + shot_cost_chosen + kneel_hide_extra)
    )
    if params.core_ballistics_v4 and not params.core_brutal_cpp_info:  # AIModule.cpp:3560-3564: no kneel LOF pre-check
        from jaxcom.mechanics.core_fire_v4 import core_lof_clear
        tgt_e = best_atk_idx % jnp.int32(n)
        want_kneel = want_kneel & core_lof_clear(state, uid, enemy_ids[tgt_e], s_kneel=jnp.bool_(True))

    # --- HOOK cpp_info begin (AIModule.cpp:3533, 3560-3564: C++ picks the best AIMED/AUTO shot by its own target checks and
    # kneels first even when the env LOF mask forbids the standing shot; the port then emits the KNEEL) ---
    _c_kneel = jnp.bool_(False)
    if params.core_brutal_cpp_info:
        _neg_c = jnp.float32(-1e9)
        _c_sc = jnp.concatenate(
            [jnp.where(_cpp_fire_ok & (r_ > 0.0), r_, _neg_c) for r_ in _raw_fire_sc] + [sc_he, sc_melee], axis=0
        )
        _c_i = jnp.argmax(_c_sc).astype(jnp.int32)
        _c_ok = allowed_atk & (_c_sc[_c_i] > jnp.float32(0.0)) & ~(_gate & (_c_i < jnp.int32(3 * n)))
        _c_aa = (_c_i >= jnp.int32(n)) & (_c_i < jnp.int32(3 * n))
        _c_cost = jnp.where(_c_i < jnp.int32(2 * n), u_aimed_tu, u_auto_tu)
        _c_illegal = ~u_mask[jnp.int32(11) + jnp.minimum(_c_i, jnp.int32(4 * n - 1))]
        _c_kneel = (
            _c_ok & _c_aa & _c_illegal & (~my_kneel) & u_mask[10]
            & (my_tu >= jnp.int32(4) + _c_cost + kneel_hide_extra)
        )
        want_kneel = want_kneel | _c_kneel
    # --- HOOK cpp_info end ---
    # Reload when empty magazine (`enable_reload`)
    reload_slot = 11 + 4 * n
    want_reload = (u_ammo <= jnp.int32(0)) & u_mask[reload_slot]
    if params.core_brutal_cpp_info:  # --- HOOK cpp_info: phase 1 has no reload; a belt-grenade throw / melee hit is taken first (AIModule.cpp:3530-3536, 4602ff, 5747ff) ---
        want_reload = want_reload & ~(can_phase1_atk & (best_atk_idx >= jnp.int32(3 * n)))

    # --- HOOK cpp_info begin (AIModule.cpp:3533-3535, 5747-5850: no attack chosen -> brutalGrenadeAction) ---
    # The throw may land on an empty tile near a valid enemy. It is emitted as that enemy's HE slot plus the tile
    # (BrutalMem.plan_throw_tile); env.step(..., throw_tile=...) carries the tile out (Brutal-only path, not in the RL
    # action space).
    _bga_found = jnp.bool_(False)
    _bga_flat = jnp.int32(-1)
    if (not _fast_2d(params)) and params.core_brutal_cpp_info and (params.enable_grenades or params.core_exact_he) and getattr(state, "unit_he_grenades", None) is not None:
        _e_valid_bga = e_alive_raw & e_vis  # brutalValidTarget(target, true): visibleToAnyFriend (3186; e_vis has tss == 0)
        _bga_max_e_d2 = jnp.int32((20 + int(CORE_HE_BLAST_RADIUS)) ** 2)
        _e_bga_d2 = (e_pos_raw[:, 0].astype(jnp.int32) - my_pos[0].astype(jnp.int32)) ** 2 + (e_pos_raw[:, 1].astype(jnp.int32) - my_pos[1].astype(jnp.int32)) ** 2
        _e_valid_bga_rng = _e_valid_bga & (_e_bga_d2 <= _bga_max_e_d2)
        _has_he_bga = (state.unit_he_grenades[uid] > jnp.int32(0)) & (my_tu >= _he_cost_p2)
        # 3506-3512: damagePotentialFromCurrentPosition also counts the grenade, so a grenade-capable unit is not gated
        _bga_gated = _gate & ~(_has_he_bga & jnp.any(_e_valid_bga & (expl > jnp.float32(0.0))))
        _need_bga = _la & allowed_atk & (~_bga_gated) & (~can_phase1_atk) & (~_c_ok) & _has_he_bga & jnp.any(_e_valid_bga_rng)
        from jaxcom.mechanics.batching import gcond as _bf_gc_bga
        _bga_found, _bga_e, _bga_y, _bga_x = _bf_gc_bga(
            _need_bga,
            lambda _: _cbi.brutal_grenade_action(
                my_pos, my_kneel, my_tu, uid, _he_cost_p2, e_pos_raw, _e_valid_bga & _need_bga,
                a_pos_p1, state.unit_alive[ally_ids], a_alive_oth_p1,
                state.terrain, state.unit_grid, _uh_p1, _w_door_p1, _get_direction_to, int(CORE_HE_BLAST_RADIUS), h, w,
                e_center_valid=_e_valid_bga_rng & _need_bga,
            ),
            lambda _: (jnp.bool_(False), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
            None,
        )
        _bga_flat = jnp.where(_bga_found, _bga_y * jnp.int32(w) + _bga_x, jnp.int32(-1))
        can_phase1_atk = can_phase1_atk | _bga_found
        phase1_act = jnp.where(_bga_found, base_act + jnp.int32(11 + 3 * n) + _bga_e, phase1_act)
        want_reload = want_reload & ~_bga_found
    # --- HOOK cpp_info end ---

    # Stand up if kneeling blocks all shots while standing has LOF (`core_brutal_v4.pose_for_shot`)
    want_stand = jnp.bool_(False)
    if params.core_ballistics_v4:
        from jaxcom.mechanics.core_fire_v4 import core_lof_clear
        e_in_r = e_vis & (dist_e <= u_max_range.astype(jnp.float32))
        stand_lof = jax.vmap(lambda eid: core_lof_clear(state, uid, eid, s_kneel=jnp.bool_(False)))(enemy_ids)
        want_stand = my_kneel & u_mask[10] & (~can_phase1_atk) & jnp.any(e_in_r & stand_lof)

    # --- HOOK cpp_info begin (no standalone stand-up, AIModule.cpp:3560-3564; phase-1 turn to face spotter, 1403-1450, 2980, 3402-3410, 3600-3612; TileEngine.cpp:1868-1945) ---
    want_spotter_turn = jnp.bool_(False)
    spotter_turn_act = base_act
    if params.core_brutal_cpp_info:
        want_stand = jnp.bool_(False)
        if state.core_los_bits is not None:
            _e_fac_s = state.unit_facing[enemy_ids].astype(jnp.int32)
            # AIModule.cpp:1403-1450, 2980 & TileEngine.cpp:1868-1945: selectNearestTarget() uses 360-deg TileEngine::visible + canTargetUnit
            _vis_360 = _e_vis_now & (d2_e <= jnp.int32(400))
            if getattr(params, "core_night", False) and state.core_lit_bits is not None:
                _vis_360 = _vis_360 & (((_lit_r9[_ew_s] >> _eb_s) & jnp.uint32(1)) != jnp.uint32(0))
            _i_see_any = jnp.any(_vis_360 & _e_ctl)
            _mw_s, _mb_s = _my_f >> jnp.int32(5), (_my_f & jnp.int32(31)).astype(jnp.uint32)
            if state.core_unit_vis_bits is not None:
                _e_sees_me = _e_al_s & (((state.core_unit_vis_bits[enemy_ids, _mw_s] >> _mb_s) & jnp.uint32(1)) != jnp.uint32(0))
            else:
                _e_in_cone_me = ((_cone_s[_e_flat_s, _e_fac_s, _mw_s] >> _mb_s) & jnp.uint32(1)) != jnp.uint32(0)
                if bool(params.enable_core_doors) and (state.core_los_bits_closed is not None) and (state.core_door_pos is not None) and (state.core_door_closed is not None):
                    from jaxcom.mechanics.core_doors import has_los_core_doors
                    _e_los_me = jax.vmap(lambda ef: has_los_core_doors(
                        state.core_los_bits, state.core_los_bits_closed, state.core_door_pos, state.core_door_closed, ef, _my_f, w,
                    ))(_e_flat_s)
                else:
                    _e_los_me = ((_los_s[_e_flat_s, _mw_s] >> _mb_s) & jnp.uint32(1)) != jnp.uint32(0)
                _e_sees_me = _e_al_s & _e_in_cone_me & _e_los_me
                if getattr(params, "core_night", False) and state.core_lit_bits is not None:
                    _r9_e = state.core_lit_bits[_mw_s] | jnp.asarray(range9_bits_table_np(h, w))[_e_flat_s, _mw_s]
                    _e_sees_me = _e_sees_me & (((_r9_e >> _mb_s) & jnp.uint32(1)) != jnp.uint32(0))
            _vis_to_e = jnp.any(_e_sees_me)
            # AIModule.cpp:3402-3410: `break;` only exits inner visble loop, so last seeing enemy wins
            _first_sp = jnp.argmax(jnp.where(_e_sees_me, jnp.arange(n, dtype=jnp.int32), jnp.int32(-1)))
            _sp_pos = _e_pos_s[_first_sp]
            _sp_dir = _get_direction_to(_sp_pos[0] - my_pos[0], _sp_pos[1] - my_pos[1])
            _sp_diff = (_sp_dir - my_facing) % jnp.int32(8)
            _sp_off = jnp.where(_sp_diff <= jnp.int32(4), jnp.int32(9), jnp.int32(8))
            want_spotter_turn = (~can_phase1_atk) & (~want_reload) & _vis_to_e & (~_i_see_any) & (_sp_diff != jnp.int32(0)) & u_mask[_sp_off]
            spotter_turn_act = base_act + _sp_off
    # --- HOOK cpp_info end ---
    # Check if Phase 1 immediately returns an action (shoot / throw / kneel / stand / reload / spotter turn)
    p1_triggers = can_phase1_atk | want_reload | want_stand | want_spotter_turn | _c_kneel
    p1_action = jnp.where(
        want_reload,
        base_act + jnp.int32(reload_slot),
        jnp.where(
            want_stand | want_kneel,
            base_act + jnp.int32(10),
            jnp.where(want_spotter_turn, spotter_turn_act, phase1_act),
        ),
    )

    def _do_phase1(_):
        # Keep allowed_attack=True and preserve hide_res (tu_at_reserve=-1) so peek-fire-retreat
        # never burns its reserved retreat TU on an extra shot before retreating to cover.
        m2 = mem.replace(
            active_u=u,
            plan_active=jnp.bool_(True),
            plan_next_action=p1_action,
            plan_expected_pos=my_pos,
            plan_expected_tu=my_tu,
            plan_len=jnp.int8(0),
            plan_idx=jnp.int8(0),
            plan_final_facing=jnp.int8(-1),
            plan_end_after=jnp.bool_(False),
            plan_allow_attack_after=jnp.bool_(True),
            plan_hide_reserve=hide_res,
            hide_tu_reserve=mem.hide_tu_reserve.at[team, u].set(hide_res),
            tu_at_reserve=mem.tu_at_reserve.at[team, u].set(jnp.int16(-1)),
            plan_throw_tile=jnp.where(p1_action == phase1_act, _bga_flat, jnp.int32(-1)),
        )
        return p1_action, m2, jnp.bool_(False), jnp.bool_(False)

    # ------------------------------------------------------------------
    # PHASE 2: Full-Map TU-Bounded Tile Search (`AIModule.cpp:3723-4596`)
    # ------------------------------------------------------------------
    _p2_act = _la & (~p1_triggers)

    def _do_phase2(_):
        wadj = state.core_walk_adj if state.core_walk_adj is not None else _build_walk_adj_fallback(state.terrain, bool(params.enable_diag_clip))
        los_bits = (
            static_tables.los_bits[map_id]
            if (_use_st and (static_tables.los_bits is not None))
            else state.core_los_bits
        )  # (H*W, W_words) uint32
        tile_y_np, tile_x_np = _tile_coords_np(h, w)
        tile_y = jnp.asarray(tile_y_np, dtype=jnp.int32)
        tile_x = jnp.asarray(tile_x_np, dtype=jnp.int32)
        nw = n_words(h, w)
        all_t = jnp.arange(n_tiles, dtype=jnp.int32)
        k_walk = h * w  # exact: converge (C++ full pathfinding)
        k_dist = h * w  # exact: converge (C++ full pathfinding)
        terrain_tu = getattr(state, "core_terrain_tu", None) if getattr(params, "core_terrain_tu", False) else None

        # Precompute per-enemy RF visibility count (`crossEnemyVision`, AIModule.cpp:3951-3966)
        my_rf_thresh = (my_tu.astype(jnp.float32) * my_react.astype(jnp.float32)) / jnp.maximum(my_max_tu.astype(jnp.float32), jnp.float32(1.0))
        e_rf_sc = reaction_score(e_react, e_tu, e_max_tu_vis)
        e_rf_active = e_vis & (e_rf_sc >= my_rf_thresh)
        if los_bits is not None:
            e_los_rows = los_bits[e_flats]  # (N, W_words)
            if _fast_2d(params) and params.core_brutal_cpp_info:
                from jaxcom.mechanics.core_tables import unit_fov_bits as _ufov_rf
                _erf_raw_2d = reaction_score(state.unit_reactions[enemy_ids], state.unit_tu[enemy_ids], e_max_tu_vis)
                _e_rf_2d = e_alive_raw & (_erf_raw_2d >= my_rf_thresh)
                _efov_w_2d = _ufov_rf(los_bits, jnp.clip(e_flats_raw, 0, n_tiles - 1), state.unit_facing[enemy_ids].astype(jnp.int32), _e_rf_2d, h, w)
                _efov_b_2d = jax.vmap(lambda row: _unpack_words_to_bool(row, n_tiles))(_efov_w_2d)
                tile_rf_vis = jnp.sum(_efov_b_2d.astype(jnp.int16), axis=0).reshape(h, w)
            else:
                e_los_bool = jax.vmap(lambda row: _unpack_words_to_bool(row, n_tiles))(e_los_rows)  # (N, H*W)
                tile_rf_vis = jnp.sum(jnp.where(e_rf_active[:, None], e_los_bool.astype(jnp.int16), jnp.int16(0)), axis=0).reshape(h, w)
            vis_e_words = jnp.bitwise_or.reduce(
                jnp.where(e_vis[:, None], e_los_rows, jnp.uint32(0)), axis=0
            )
            pos_vis_to_vis_e = _unpack_words_to_bool(vis_e_words, n_tiles)  # (H*W,)
        else:
            tile_rf_vis = jnp.zeros((h, w), dtype=jnp.int16)
            pos_vis_to_vis_e = jnp.zeros((n_tiles,), dtype=jnp.bool_)

        # Known armed mines: never path onto them (isPathToPositionSave, AIModule.cpp:4881-4946)
        if params.core_prox and state.prox_mine is not None:
            from jaxcom.bots.core_brutal_feat import known_mine_danger
            gy, gx = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
            mine_blk = known_mine_danger(state, team, gy, gx) > 0.0
        else:
            mine_blk = None
        # 1. Full-map TU reachability from my_pos (exact 4/6 TU + stand-up + turn + crossEnemyVision)
        _tu_grid = state.unit_grid
        if params.core_brutal_cpp_info:
            # Pathfinding.cpp:907-915: allies always block; enemies only block if spotted this turn (e_vis | e_tss == 0)
            _e_unseen_ug = e_alive_raw & (~(e_vis | (e_tss == jnp.int16(0))))
            _ey_ug = jnp.clip(e_pos_raw[:, 0], 0, h - 1)
            _ex_ug = jnp.clip(e_pos_raw[:, 1], 0, w - 1)
            _cur_ug_e = _tu_grid[_ey_ug, _ex_ug]
            _clr_ug = jnp.zeros((h, w), dtype=jnp.bool_).at[_ey_ug, _ex_ug].max(
                _e_unseen_ug & (_cur_ug_e == enemy_ids.astype(_cur_ug_e.dtype))
            )
            _tu_grid = jnp.where(_clr_ug, jnp.int8(-1), _tu_grid)
        _use_cpp_en = bool(params.core_brutal_cpp_info) and (bool(params.core_stamina) or bool(params.enable_stamina)) and (state.unit_energy is not None)
        _fast_half_en = bool(params.enable_free_walk_turn) and bool(params.core_brutal_cpp_info) and (terrain_tu is None) and (_DOOR_OPEN_TU == 0)
        if params.core_brutal_cpp_info and _fast_half_en:
            if _fast_ties(params):
                cost_m, parent_dir, en_m, cross_vis_m, _node_ord = _fast_reachable_nodes(
                    my_pos, wadj, state.terrain, _tu_grid, blocked=mine_blk, tile_rf_vis=tile_rf_vis, active=_p2_act,
                )
            else:
                cost_m, parent_dir, en_m, cross_vis_m, _node_ord = _cpp_reachable_nodes(
                    my_pos, wadj, state.terrain, _tu_grid, blocked=mine_blk, tile_rf_vis=tile_rf_vis, active=_p2_act,
                )
            cost_m = jnp.where(_p2_act, cost_m, jnp.int16(_INF_I16))
            parent_dir = jnp.where(_p2_act, parent_dir, jnp.int8(-1))
            en_m = jnp.where(_p2_act, en_m, jnp.int16(_INF_I16))
            _node_ord = jnp.where(_p2_act, _node_ord, jnp.int32(999999))
            en_flat = en_m.reshape(-1).astype(jnp.int32) if _use_cpp_en else None
            cost_flat = cost_m.reshape(-1).astype(jnp.int32)
            cross_vis = jnp.where(_p2_act, cross_vis_m.reshape(-1).astype(jnp.int32), jnp.int32(0))
        else:
            if _use_cpp_en and (not _fast_half_en):
                cost_m, parent_dir, cross_vis_m, en_m = _tu_reach_map(
                    my_pos,
                    my_facing,
                    my_kneel,
                    wadj,
                    state.terrain,
                    _tu_grid,
                    iters=k_walk,
                    ignore_units=False,
                    free_walk_turn=bool(params.enable_free_walk_turn),
                    kneel_standup=bool(params.enable_kneel_standup) and not params.core_brutal_cpp_info,  # Pathfinding.cpp:1524
                    tile_rf_vis=tile_rf_vis,
                    terrain_tu=terrain_tu,
                    need_parent=True,
                    blocked=mine_blk,
                    tie_break=bool(params.core_brutal_cpp_info) and (not _fast_ties(params)),
                    need_energy=True,
                )
                en_flat = en_m.reshape(-1).astype(jnp.int32)
            else:
                cost_m, parent_dir, cross_vis_m = _tu_reach_map(
                    my_pos,
                    my_facing,
                    my_kneel,
                    wadj,
                    state.terrain,
                    _tu_grid,
                    iters=k_walk,
                    ignore_units=False,
                    free_walk_turn=bool(params.enable_free_walk_turn),
                    kneel_standup=bool(params.enable_kneel_standup) and not params.core_brutal_cpp_info,  # Pathfinding.cpp:1524
                    tile_rf_vis=tile_rf_vis,
                    terrain_tu=terrain_tu,
                    need_parent=True,
                    blocked=mine_blk,
                    tie_break=bool(params.core_brutal_cpp_info) and (not _fast_ties(params)),
                )
                en_m = (cost_m // jnp.int16(2)) if _use_cpp_en else None
                en_flat = en_m.reshape(-1).astype(jnp.int32) if _use_cpp_en else None
            cost_flat = cost_m.reshape(-1).astype(jnp.int32)
            cross_vis = cross_vis_m.reshape(-1).astype(jnp.int32)
            # Pathfinding::findReachable (Pathfinding.cpp:1608, MinNodeCosts): sort nodes by cost ascending, tie-break CW angle from start
            if params.core_brutal_cpp_info:
                if _fast_ties(params):
                    _node_ord = jnp.minimum(cost_flat, jnp.int32(_INF_I16)) * jnp.int32(n_tiles) + all_t
                else:
                    _ang_no = jnp.arctan2((tile_x - my_pos[1]).astype(jnp.float32), (my_pos[0] - tile_y).astype(jnp.float32))
                    _ang_no = jnp.where(_ang_no < jnp.float32(0.0), _ang_no + jnp.float32(2.0 * np.pi), _ang_no)
                    _ang_q10 = jnp.clip(jnp.floor(_ang_no * jnp.float32(1024.0 / (2.0 * np.pi))).astype(jnp.int32), 0, 1023)
                    _node_ord = jnp.minimum(cost_flat, jnp.int32(511)) * jnp.int32(1024 * 2048) + _ang_q10 * jnp.int32(2048) + all_t
            else:
                _node_ord = None
        if _use_cpp_en:
            # AIModule.cpp:3758, Pathfinding.cpp:690-788: reachable iff tu_cost <= my_tu and energy_cost <= my_energy
            my_energy = state.unit_energy[uid].astype(jnp.int32)
            reachable = (cost_flat <= my_tu) & (en_flat <= my_energy)
        elif bool(params.enable_stamina) and (state.unit_energy is not None):
            my_energy = state.unit_energy[my_uid].astype(jnp.int32)
            reachable = (cost_flat <= my_tu) & (cost_flat <= my_energy)
        else:
            reachable = cost_flat <= my_tu
        reachable = reachable & _p2_act
        rem_tu = jnp.where(_p2_act, jnp.maximum(jnp.int32(0), my_tu - cost_flat), jnp.int32(0))
        if params.core_brutal_cpp_info and los_bits is not None and (not _fast_2d(params)):
            from jaxcom.mechanics import core_brutal_cpp_info as _cbi_cv
            _e_wid_cv = jnp.clip(
                state.unit_weapon_id[enemy_ids],
                0,
                (XCOM1_NUM_WEAPONS - 1) if params.core_weapon_set != "classic" else 2,
            )
            _e_has_ammo_cv = (rules.weapon_clip_size[_e_wid_cv] < 0) | (state.unit_ammo[enemy_ids] > jnp.int32(0)) if params.enable_reload else jnp.ones((n,), dtype=jnp.bool_)
            _es_cv = get_action_tu_cost(e_max_tu_vis, rules.weapon_tu_snap[_e_wid_cv])
            _ea_cv = get_action_tu_cost(e_max_tu_vis, rules.weapon_tu_aimed[_e_wid_cv])
            _eu_cv = get_action_tu_cost(e_max_tu_vis, rules.weapon_tu_auto[_e_wid_cv])
            _e_min_cv = jnp.minimum(
                jnp.where(_es_cv > 0, _es_cv, jnp.int32(9999)),
                jnp.minimum(jnp.where(_ea_cv > 0, _ea_cv, jnp.int32(9999)), jnp.where(_eu_cv > 0, _eu_cv, jnp.int32(9999))),
            )
            # AIModule.cpp:3959, 6106-6116: when !battleUFOExtenderAccuracy, maxExtenderRangeWith ignores enemy TU
            _e_has_tu_cv = (state.unit_tu[enemy_ids] >= jnp.where(_e_min_cv < jnp.int32(9999), _e_min_cv, jnp.int32(1))) if use_ufo_ext else jnp.ones((n,), dtype=jnp.bool_)
            _vd_cv = jnp.float32(HUMAN_NIGHT_VISION_DIST if getattr(params, "core_night", False) else MAX_VIEW_DISTANCE)
            _erf_raw_cv = reaction_score(state.unit_reactions[enemy_ids], state.unit_tu[enemy_ids], e_max_tu_vis)
            _min_rem_cv = jnp.min(jnp.where(reachable, rem_tu, my_tu))
            _min_th_cv = (_min_rem_cv.astype(jnp.float32) * my_react.astype(jnp.float32)) / jnp.maximum(my_max_tu.astype(jnp.float32), jnp.float32(1.0))
            _efov_act_cv = _p2_act & jnp.any(e_has_guess) & e_alive_raw & _e_has_ammo_cv & _e_has_tu_cv & (_erf_raw_cv >= _min_th_cv)
            if turn_cache is not None and ("e_fov_all" in turn_cache):
                _efov_b_cv = jnp.where(_efov_act_cv[:, None], turn_cache["e_fov_all"], jnp.bool_(False))
            else:
                _efov_b_cv = _cbi_cv.cpp_enemies_fov_masks(
                    e_pos_raw.astype(jnp.int32), state.unit_facing[enemy_ids].astype(jnp.int32),
                    _efov_act_cv, state.terrain, h, w,
                )
            cross_vis = _cbi_cv.exact_cross_enemy_vision(
                parent_dir, cost_flat, rem_tu, all_t, my_flat, my_react, my_max_tu,
                e_alive_raw, _e_has_ammo_cv, _e_has_tu_cv, _efov_b_cv, _erf_raw_cv, e_pos_raw,
                tile_y, tile_x, _vd_cv, _p2_act & jnp.any(e_has_guess),
                jnp.asarray(_DIR_DY_NP, dtype=jnp.int32), jnp.asarray(_DIR_DX_NP, dtype=jnp.int32),
                _INF_I16, h, w,
            )

        if params.core_brutal_cpp_info:
            if turn_cache is not None and ("is_w_door" in turn_cache):
                _is_w_door = turn_cache["is_w_door"]
                _d_cl = turn_cache["d_cl"]
            else:
                # TileEngine.cpp:6675-6692 & oracle_main.cpp:116: O_WESTWALL vs O_NORTHWALL closed door orientation
                _d_cl = state.terrain == jnp.uint8(TILE_DOOR_CLOSED)
                _wl = (state.terrain == jnp.uint8(TILE_FULL_WALL)) | _d_cl
                _wl_pad = jnp.pad(_wl, 1, constant_values=True)
                _is_w_door = _d_cl & _wl_pad[0:h, 1 : w + 1] & _wl_pad[2 : h + 2, 1 : w + 1]

        # 2. Pick `unitToWalkTo` (`AIModule.cpp:3480, 3489-3494, 4688-4722`)
        #    Minimize tuCostToReachPosition(myPos -> e_guess_pos) + turnsSinceSeen * myMaxTU
        if _use_st_dist:
            from jaxcom.mechanics.map_pool import static_dist_row as _st_drow_p2, static_dist_pair as _st_dpair_p2
        target_e, _ = _pick_unit_to_walk_to(
            cost_flat, los_bits, e_guess_flat, e_tss, e_has_guess & _p2_act, my_max_tu, h, w,
            terrain=state.terrain if (params.core_brutal_cpp_info and not _fast_2d(params)) else None,
            is_w_door=_is_w_door if (params.core_brutal_cpp_info and not _fast_2d(params)) else None,
        )
        target_pos = e_guess_pos[target_e]

        # 3. `walkToDist` (`AIModule.cpp:3726-3728, 3990-3992, 4691`):
        #    Seed targetNodes at `furthestToGoTowards(target_pos)`: closest tile in allPathFindingNodes
        #    (cost < _INF_I16) to target_pos, backtracked along parent_dir until cost <= my_tu.
        dy_ftg = jnp.asarray(_DIR_DY_NP, dtype=jnp.int32)
        dx_ftg = jnp.asarray(_DIR_DX_NP, dtype=jnp.int32)
        d_to_tgt_i = jnp.floor(
            jnp.sqrt((tile_y - target_pos[0]).astype(jnp.float32) ** 2 + (tile_x - target_pos[1]).astype(jnp.float32) ** 2)
        ).astype(jnp.int32)
        _ftg_walk_tu = my_tu - jnp.where(my_kneel, jnp.int32(8), jnp.int32(0)) if (params.core_brutal_cpp_info and params.enable_kneel_standup) else my_tu
        tgt_flat = target_pos[0] * jnp.int32(w) + target_pos[1]
        ftg_score = jnp.where(cost_flat < jnp.int32(_INF_I16), d_to_tgt_i, jnp.int32(1_000_000))
        if params.core_brutal_cpp_info:
            _ftg_min = jnp.min(ftg_score)
            ftg_seed_flat = jnp.argmin(jnp.where(ftg_score == _ftg_min, _node_ord, jnp.int32(2_000_000_000))).astype(jnp.int32)
        else:
            ftg_seed_flat = jnp.argmin(ftg_score).astype(jnp.int32)
        ftg_seed_y = ftg_seed_flat // jnp.int32(w)
        ftg_seed_x = ftg_seed_flat - ftg_seed_y * jnp.int32(w)

        # AIModule.cpp:4727-4733, 4806: furthestToGoTowards subtracts kneel stand-up (8 TU) and checks energy <= my_energy
        tgt_reach = cost_flat[tgt_flat] < jnp.int32(_INF_I16)
        from jaxcom.bots.pallas_brutal_full import (
            pallas_brutal_full_enabled as _pbf_wp_on,
            pallas_walk_parent_ftg_and_path as _pbf_wp,
        )
        if _pbf_wp_on():
            ftg_pos, on_path = _pbf_wp(
                my_pos,
                jnp.array([ftg_seed_y, ftg_seed_x], dtype=jnp.int32),
                _ftg_walk_tu,
                my_energy,
                _use_cpp_en,
                target_pos,
                tgt_reach,
                parent_dir,
                cost_m,
                en_m if _use_cpp_en else cost_m,
                _p2_act,
                h,
                w,
            )
            _have_on_path = True
        else:
            def _ftg_c(cur):
                cy, cx, k = cur
                at_start = (cy == my_pos[0]) & (cx == my_pos[1])
                pd = parent_dir[cy, cx]
                over_budget = cost_m[cy, cx].astype(jnp.int32) > _ftg_walk_tu
                if _use_cpp_en:
                    over_budget = over_budget | (en_m[cy, cx].astype(jnp.int32) > my_energy)
                return _p2_act & (~at_start) & (pd >= jnp.int8(0)) & over_budget & (k < jnp.int32(n_tiles))

            def _ftg_b(cur):
                cy, cx, k = cur
                pd = jnp.clip(parent_dir[cy, cx].astype(jnp.int32), 0, 7)
                return jnp.clip(cy - dy_ftg[pd], 0, h - 1), jnp.clip(cx - dx_ftg[pd], 0, w - 1), k + jnp.int32(1)

            ftg_y, ftg_x, _ = jax.lax.while_loop(_ftg_c, _ftg_b, (ftg_seed_y, ftg_seed_x, jnp.int32(0)))
            ftg_pos = jnp.array([ftg_y, ftg_x], dtype=jnp.int32)
            _have_on_path = False

        if _use_st_dist:
            _ftg_fl_st = jnp.clip(ftg_pos[0] * jnp.int32(w) + ftg_pos[1], 0, n_tiles - 1)
            _d_ftg_u8 = _st_drow_p2(static_tables, map_id, _ftg_fl_st)
            tu_to_tgt = jnp.where(_d_ftg_u8 < jnp.uint8(255), (_d_ftg_u8.astype(jnp.int32) * jnp.int32(2)).astype(jnp.float32), jnp.float32(10000.0))
        else:
            # AIModule.cpp:3728, Pathfinding.cpp:902-915: targetNodes avoids allies & visible enemies, but not _unit itself
            _tgt_grid = _tu_grid.at[my_pos[0], my_pos[1]].set(jnp.int8(-1)) if params.core_brutal_cpp_info else state.unit_grid
            tu_to_tgt_m, _, _ = _tu_reach_map(
                ftg_pos,
                jnp.int32(0),
                jnp.bool_(False),
                wadj,
                state.terrain,
                _tgt_grid,
                iters=k_dist,
                ignore_units=not params.core_brutal_cpp_info,
                free_walk_turn=True,
                kneel_standup=False,
                terrain_tu=terrain_tu,
                need_parent=False,
                active=_p2_act,
            )
            tu_to_tgt = tu_to_tgt_m.reshape(-1).astype(jnp.float32)
            tu_to_tgt = jnp.where(tu_to_tgt < jnp.float32(_INF_I16 - 1), tu_to_tgt, jnp.float32(10000.0))
        walk_to_dist = jnp.maximum(jnp.float32(1.0), my_max_tu.astype(jnp.float32) + tu_to_tgt)

        # 4. `enemyReachable` (`AIModule.cpp:3465-3476, 6569-6603`)
        #    Batched TU reachability from every known/guessed enemy position (Fog-legal!)
        if turn_cache is not None and ("enemy_reach" in turn_cache):
            enemy_reach = turn_cache["enemy_reach"]
        elif _use_st_dist:
            _eg_safe = jnp.clip(e_guess_flat, 0, n_tiles - 1)
            _ec_u8 = _st_drow_p2(static_tables, map_id, _eg_safe)  # (N, H*W)
            _ec_i32 = jnp.where(_ec_u8 < jnp.uint8(255), _ec_u8.astype(jnp.int32) * jnp.int32(2), jnp.int32(_INF_I16))
            _er_one = jnp.where((e_has_guess & _p2_act)[:, None] & (_ec_i32 < e_max_tu_vis[:, None]), e_max_tu_vis[:, None] - _ec_i32, jnp.int32(0))
            enemy_reach = jnp.sum(_er_one, axis=0, dtype=jnp.int32)
        else:
            k_enemy = h * w  # exact: converge (C++ full pathfinding)
            _er_grid = state.unit_grid

            def _enemy_reach_one(epos, emax_tu, active_g):
                def _do(_):
                    ec, _, _ = _tu_reach_map(
                        epos,
                        jnp.int32(0),
                        jnp.bool_(False),
                        wadj,
                        state.terrain,
                        _er_grid,
                        iters=k_enemy,
                        # AIModule.cpp:3467 + Pathfinding.cpp:899: setIgnoreFriends(true) skips tile->getUnit() check for all units
                        ignore_units=bool(params.core_brutal_cpp_info),
                        free_walk_turn=True,
                        kneel_standup=False,
                        terrain_tu=terrain_tu,
                        need_parent=False,
                        max_tu=jnp.where(active_g, emax_tu, jnp.int32(0)),
                        max_tu_strict=True,
                        active=active_g,
                    )
                    return jnp.maximum(jnp.int16(0), emax_tu.astype(jnp.int16) - ec)

                return jax.lax.cond(active_g, _do, lambda _: jnp.zeros((h, w), dtype=jnp.int16), operand=None)

            # getReachableBy(useMaxTUs=true): getMaxTU(enemy) from its last-spotted / guessed tile (AIModule.cpp:6569-6603)
            e_reach_all = jax.vmap(_enemy_reach_one)(e_guess_pos, e_max_tu_vis, e_has_guess & _p2_act)  # (N, H, W)
            enemy_reach = jnp.sum(e_reach_all, axis=0, dtype=jnp.int32).reshape(-1)  # (H*W,)

        # 5. Exact `discoverThreat == 0` via `core_los_bits` bitset intersection (`AIModule.cpp:4089-4106`)
        if params.core_brutal_cpp_info and los_bits is not None:
            # Computed lazily via exact AIModule::hasTileSight below
            discover_threat = jnp.zeros((n_tiles,), jnp.float32)
            has_any_threat = jnp.zeros((n_tiles,), dtype=jnp.bool_)
        else:
            er_nonzero = enemy_reach > jnp.int32(0)
            er_bits = _pack_bool_to_words(er_nonzero, h, w)  # (W_words,) uint32
            if los_bits is not None:
                has_any_threat = jnp.any((los_bits & er_bits[None, :]) != jnp.uint32(0), axis=1)  # (H*W,)
            else:
                has_any_threat = jnp.zeros((n_tiles,), dtype=jnp.bool_)

            # Exact discoverThreat over every enemyReachable tile (AIModule.cpp:4089-4104)
            if los_bits is not None:
                discover_threat = _exact_discover_threat(los_bits, enemy_reach.astype(jnp.float32), tile_y, tile_x, w)
            else:
                discover_threat = jnp.zeros((n_tiles,), jnp.float32)
            has_any_threat = discover_threat > jnp.float32(0.0)
        # Known/guessed enemy positions: LOS + distance (enemyShouldBeVisible, outOfRangeForShortRangeWeapon)
        src_flats = jnp.clip(e_guess_flat, 0, n_tiles - 1)
        src_y = src_flats // jnp.int32(w)
        src_x = src_flats - src_y * jnp.int32(w)
        if turn_cache is not None and ("d_src" in turn_cache):
            d_src = turn_cache["d_src"]
            src_los = turn_cache["src_los"]
            min_e_dist = turn_cache["min_e_dist"]
        else:
            d_src = jnp.sqrt((tile_y[:, None] - src_y[None, :]).astype(jnp.float32) ** 2 + (tile_x[:, None] - src_x[None, :]).astype(jnp.float32) ** 2)
            if los_bits is not None:
                word_i = src_flats >> jnp.int32(5)
                bit_i = (src_flats & jnp.int32(31)).astype(jnp.uint32)
                src_los = ((los_bits[:, word_i] >> bit_i[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
            else:
                src_los = jnp.ones((n_tiles, n), dtype=jnp.bool_)
            min_e_dist = jnp.min(jnp.where(e_has_guess[None, :], d_src, jnp.float32(40.0)), axis=1)

        # 6. `cuddleAvoidModifier` (`AIModule.cpp:3775, 3810-3817, 4160-4163`): requires quickLineOfFire(pos, ally)
        a_pos_all = state.unit_pos[ally_ids]
        a_alive_other = state.unit_alive[ally_ids] & (jnp.arange(n, dtype=jnp.int32) != u)
        if params.core_brutal_cpp_info and (not _fast_2d(params)):
            from jaxcom.mechanics.core_brutal_cpp_info import cuddle_quick_lof as _cuddle_qlof
            cuddle_mod = _cuddle_qlof(
                reachable, a_pos_all.astype(jnp.int32), a_alive_other, ally_ids.astype(jnp.int32),
                uid.astype(jnp.int32), state.terrain, state.unit_grid, _is_w_door, h, w,
            )
        else:
            d_ally = jnp.sqrt((tile_y[:, None] - a_pos_all[None, :, 0]).astype(jnp.float32) ** 2 + (tile_x[:, None] - a_pos_all[None, :, 1]).astype(jnp.float32) ** 2)
            if los_bits is not None:
                a_flats = jnp.clip(a_pos_all[:, 0] * jnp.int32(w) + a_pos_all[:, 1], 0, n_tiles - 1)
                aw = a_flats >> jnp.int32(5)
                ab = (a_flats & jnp.int32(31)).astype(jnp.uint32)
                ally_los = ((los_bits[:, aw] >> ab[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
            else:
                ally_los = jnp.ones((n_tiles, n), dtype=jnp.bool_)
            cuddle_add = jnp.where(a_alive_other[None, :] & ally_los & (d_ally < jnp.float32(5.0)), jnp.float32(1.0) - d_ally * jnp.float32(0.2), jnp.float32(0.0))
            cuddle_mod = jnp.float32(1.0) + jnp.sum(cuddle_add, axis=1)

        # 7. `attackScore` over ALL reachable tiles (`AIModule.cpp:3969-3988`)
        if params.core_brutal_cpp_info:
            from jaxcom.mechanics import core_brutal_cpp_info as _cbi
            _e_atk_valid = e_alive_raw & (e_tss == jnp.int16(0))  # AIModule.cpp:3848, 6067: brutalValidTarget(unit, true)
            _e_atk_pos = jnp.where(_e_atk_valid[:, None], e_pos_raw, jnp.int32(0))
            _e_atk_fac = jnp.where(_e_atk_valid, state.unit_facing[enemy_ids], jnp.int32(0))
            _e_atk_hp = jnp.where(_e_atk_valid, state.unit_hp[enemy_ids], jnp.int32(30))
            _e_atk_arm = jnp.where(_e_atk_valid[:, None], _undam_4_all[enemy_ids], jnp.int32(12))
            _acc_x2 = {lim_: _v4_fire_acc(my_fire, a_, my_kneel, my_hp, my_max_hp, my_w_wpn) for lim_, a_ in ((15.0, u_acc_snap), (200.0, u_acc_aimed), (7.0, u_acc_auto))}
            dmg_pot_grid = _damage_potential_grid(
                tile_y, tile_x, rem_tu, my_fire, u_power, u_acc_snap, u_acc_aimed, u_acc_auto,
                u_snap_tu, u_aimed_tu, u_auto_tu, u_auto_shots, u_max_range,
                _e_atk_pos, _e_atk_hp, _e_atk_arm, _e_atk_fac, _e_atk_valid,
                bool(params.enable_directional_armor), acc_pct_exact=_acc_x2, dir_armor_8=True,
            )  # (H*W, N)
            has_ammo = (u_ammo > jnp.int32(0)) if params.enable_reload else jnp.bool_(True)
            _comb_pot = jnp.where(has_ammo & _e_atk_valid[None, :], dmg_pot_grid, jnp.float32(0.0))
            _throw_elig_tn = None
            _has_throw_tu = jnp.zeros((n_tiles,), dtype=jnp.bool_)
            if (params.enable_grenades or params.core_exact_he) and (getattr(state, "unit_he_grenades", None) is not None):
                _u_has_he = state.unit_he_grenades[uid] > jnp.int32(0)
                _dy_t = (_e_atk_pos[None, :, 0] - tile_y[:, None]).astype(jnp.float32)
                _dx_t = (_e_atk_pos[None, :, 1] - tile_x[:, None]).astype(jnp.float32)
                _d2_tn = _dy_t * _dy_t + _dx_t * _dx_t
                _dist_t = jnp.sqrt(_d2_tn)
                _dist1_t = jnp.maximum(_dist_t, jnp.float32(1.0))
                _r_he = jnp.float32(CORE_HE_BLAST_RADIUS)
                _sd_tn = jnp.ceil(_dist_t)
                _expl_tn = _expl_base_n[None, :] - jnp.where(_sd_tn <= _r_he, (_r_he - _sd_tn * jnp.float32(0.5)) / _r_he, jnp.float32(0.0))
                _p_he = he_acc_p / jnp.float32(100.0)
                _acc_he = jnp.where(_p_he > jnp.float32(0.0), jnp.minimum(jnp.float32(1.0), _p_he + jnp.maximum(jnp.float32(1.0) - _p_he, jnp.float32(0.0)) / _dist1_t), jnp.float32(0.0))
                _bdmg_he = jnp.maximum(jnp.float32(0.0), (jnp.float32(2.0) * jnp.float32(HE_GRENADE_POWER) - e_under[None, :]) * jnp.float32(0.5))
                _dpe_he = _bdmg_he * _acc_he
                _poss_he = jnp.where(_u_has_he & _e_atk_valid[None, :], rem_tu[:, None] // jnp.maximum(_he_cost_p2, jnp.int32(1)), jnp.int32(0))
                _hp_atk = jnp.maximum(jnp.float32(1.0), _e_atk_hp.astype(jnp.float32))[None, :]
                _ak_he = jnp.where(_dpe_he > jnp.float32(1e-4), jnp.ceil(_hp_atk / jnp.maximum(_dpe_he, jnp.float32(1e-4))), jnp.float32(999.0))
                _used_he = jnp.minimum(_poss_he.astype(jnp.float32), _ak_he)
                _dt_he = _dpe_he * _used_he
                _dt_he = jnp.where(_dt_he > _hp_atk, _hp_atk + (_dt_he - _hp_atk) * jnp.float32(0.1), _dt_he)
                _rem_he = jnp.maximum(jnp.float32(0.0), _poss_he.astype(jnp.float32) - _used_he) * _dpe_he
                _throw_pot = jnp.where((_poss_he >= jnp.int32(1)) & (_expl_tn > jnp.float32(0.0)), (_dt_he + _rem_he) * _expl_tn, jnp.float32(0.0))
                _comb_pot = jnp.maximum(_comb_pot, _throw_pot)
                if (getattr(state, "unit_primed_grenade", None) is not None):
                    _u_primed = state.unit_primed_grenade[uid] >= jnp.int8(0)
                    _he_max_r_sq = jnp.int32(GRENADE_MAX_RANGE * GRENADE_MAX_RANGE)
                    if params.enable_throw_arc_block:
                        from jaxcom.mechanics.explosives import get_max_throw_range
                        _he_rf = get_max_throw_range(jnp.int32(30), weight=3)
                        _he_max_r_sq = jnp.floor(_he_rf * _he_rf).astype(jnp.int32)
                    _throw_elig_tn = _u_primed & _u_has_he & (rem_tu[:, None] >= _he_cost_p2) & _e_atk_valid[None, :] & (_expl_tn > jnp.float32(0.0)) & (_d2_tn <= _he_max_r_sq.astype(jnp.float32)) & (_d2_tn >= jnp.float32(1.0))
                _has_throw_tu = jnp.max(_throw_pot, axis=1) > jnp.float32(0.0)
            cross_pen = (cross_vis > jnp.int32(1)) | ((cross_vis > jnp.int32(0)) & in_contact)
            _comb_capped = jnp.where(cross_pen[:, None], jnp.minimum(_comb_pot, jnp.float32(1.0)), _comb_pot)
            _should_have_able = allowed_atk | ((tu_at_res >= jnp.int16(0)) & (tu_at_res == my_tu.astype(jnp.int16)))
            can_atk_tile = reachable & ((all_t != my_flat) | (~_should_have_able)) & ((rem_tu >= min_attack_tu) | _has_throw_tu)
            _pair_score = jnp.where(
                can_atk_tile[:, None] & _e_atk_valid[None, :] & (_comb_pot > jnp.float32(0.0)),
                rem_tu[:, None].astype(jnp.float32) * _comb_capped,
                jnp.float32(0.0),
            )
            highest_dmg = jnp.where(cross_pen, jnp.minimum(jnp.max(_comb_pot, axis=1), jnp.float32(1.0)), jnp.max(_comb_pot, axis=1))
            attack_score = jnp.max(_pair_score, axis=1)
        else:
            dmg_pot_grid = _damage_potential_grid(
                tile_y,
                tile_x,
                rem_tu,
                my_fire,
                u_power,
                u_acc_snap,
                u_acc_aimed,
                u_acc_auto,
                u_snap_tu,
                u_aimed_tu,
                u_auto_tu,
                u_auto_shots,
                u_max_range,
                e_pos,
                e_hp,
                e_armor_4,
                e_facing,
                e_vis,
                bool(params.enable_directional_armor),
                acc_pct_exact=None,
            )  # (H*W, N)
            if los_bits is not None:
                ew = e_flats >> jnp.int32(5)
                eb = (e_flats & jnp.int32(31)).astype(jnp.uint32)
                los_to_e = ((los_bits[:, ew] >> eb[None, :]) & jnp.uint32(1)) != jnp.uint32(0)  # (H*W, N)
            else:
                los_to_e = jnp.ones((n_tiles, n), dtype=jnp.bool_)
            dmg_with_los = jnp.where(los_to_e & e_vis[None, :], dmg_pot_grid, jnp.float32(0.0))
            highest_dmg = jnp.max(dmg_with_los, axis=1)
            # AIModule.cpp:3973-3974: cap highestDamage to 1.0 when crossing enemy RF vision
            cross_pen = (cross_vis > jnp.int32(1)) | ((cross_vis > jnp.int32(0)) & in_contact)
            highest_dmg = jnp.where(cross_pen, jnp.minimum(highest_dmg, jnp.float32(1.0)), highest_dmg)
            has_ammo = (u_ammo > jnp.int32(0)) if params.enable_reload else jnp.bool_(True)
            can_atk_tile = reachable & (all_t != my_flat) & (rem_tu >= min_attack_tu) & (highest_dmg > jnp.float32(0.0)) & has_ammo
            attack_score = jnp.where(can_atk_tile, rem_tu.astype(jnp.float32) * highest_dmg, jnp.float32(0.0))

        # 8. `directPeakScore` (`AIModule.cpp:3829-3838, 4003-4009`)
        #    Visible enemies + targetPosition (for non-visible guessed enemies)
        view_d = jnp.float32(HUMAN_NIGHT_VISION_DIST if getattr(params, "core_night", False) else MAX_VIEW_DISTANCE)
        e_dp_mask = e_vis | ((jnp.arange(n, dtype=jnp.int32) == target_e) & e_has_guess)
        e_should_be_vis = jnp.any(src_los & e_dp_mask[None, :] & (d_src <= view_d), axis=1)
        out_of_range = min_e_dist > u_max_range.astype(jnp.float32)
        direct_peak = jnp.where(
            reachable & (all_t != my_flat) & (cross_vis <= jnp.int32(1)) & (rem_tu >= min_attack_tu) & e_should_be_vis & (~out_of_range),
            rem_tu.astype(jnp.float32),
            jnp.float32(0.0),
        )
        # --- HOOK cpp_info begin (AIModule.cpp:3821-3838 enemyShouldBeVisible, clearSight/quickLineOfFire; 3789, 3827 bestPeakDirectionFromPos) ---
        if params.core_brutal_cpp_info and los_bits is not None:
            from jaxcom.mechanics import core_brutal_cpp_info as _cbi
            _tf = target_pos[0] * jnp.int32(w) + target_pos[1]
            _tgt_los = ((los_bits[:, _tf >> jnp.int32(5)] >> (_tf & jnp.int32(31)).astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0)
            _e_al = state.unit_alive[enemy_ids]
            _e_true = jnp.where(_e_al, state.unit_pos[enemy_ids, 0] * jnp.int32(w) + state.unit_pos[enemy_ids, 1], jnp.int32(-2))
            _dp_cand = reachable & (all_t != my_flat) & (cross_vis <= jnp.int32(1)) & (rem_tu >= min_attack_tu) & (~out_of_range)
            if _fast_2d(params):
                _dp_los_2d = src_los
                if bool(params.enable_core_doors) and (state.core_door_pos is not None) and (state.core_door_closed is not None):
                    from jaxcom.mechanics.core_doors import mask_fov_bits_by_doors as _mfbd
                    _src_w = _mfbd(
                        los_bits[src_flats], state.core_door_pos, state.core_door_closed, src_flats, h, w,
                        door_w=getattr(state, "core_door_west", None), door_n=getattr(state, "core_door_north", None),
                        terrain=state.terrain, active=_p2_act & jnp.any(_dp_cand) & jnp.any(e_has_guess & _e_al),
                    )
                    _dp_los_2d = jax.vmap(lambda row: _unpack_words_to_bool(row, n_tiles))(_src_w).T
                e_should_be_vis = jnp.any((e_has_guess & _e_al)[None, :] & _dp_los_2d & (d_src <= view_d), axis=1)
                direct_peak = jnp.where(_dp_cand & e_should_be_vis, rem_tu.astype(jnp.float32), jnp.float32(0.0))
            else:
                if _fast_scout_topk(params):
                    _dp_2d_ok = jnp.any((e_has_guess & _e_al)[None, :] & src_los & (d_src <= view_d), axis=1)
                    _dp_rk = rem_tu.astype(jnp.float32) + jnp.where(_dp_2d_ok, jnp.float32(1e6), jnp.float32(0.0))
                    _dp_eval = _topk_mask(_dp_cand, _dp_rk, _FAST_TOPK)[0]
                else:
                    _dp_eval = _dp_cand
                _esv_src_los = turn_cache["src_hts_ok"] if (turn_cache is not None and ("src_hts_ok" in turn_cache)) else src_los
                _esv_pre_hts = (turn_cache is not None) and ("src_hts_ok" in turn_cache)
                e_should_be_vis = _cbi.enemy_should_be_visible(
                    _esv_src_los, d_src, view_d, e_has_guess, _e_al, e_guess_flat, _e_true, _tgt_los,
                    _dp_eval, target_pos.astype(jnp.int32), enemy_ids.astype(jnp.int32),
                    state.terrain, state.unit_grid, uid.astype(jnp.int32), _is_w_door, h, w,
                    precomputed_hts=_esv_pre_hts,
                )
                direct_peak = jnp.where(_dp_eval & e_should_be_vis, rem_tu.astype(jnp.float32), jnp.float32(0.0))
            _dp_dir_t = _cbi.enemy_loop_peak_dir(src_los, e_has_guess, _e_al, src_y, src_x, tile_y, tile_x, my_facing, _get_direction_to)
        # --- HOOK cpp_info end ---

        # Door-adjacent mask for cover demotion & hideTuReserve (`AIModule.cpp:4109-4122, 4153`)
        if params.core_brutal_cpp_info:
            if turn_cache is not None and ("tile_adj_door" in turn_cache):
                tile_adj_door = turn_cache["tile_adj_door"]
            else:
                # TileEngine.cpp:6675-6692: isNextToDoor checks self (N/W door), south tile (N door), east tile (W door)
                _is_n_door = _d_cl & (~_is_w_door)
                _n_pad = jnp.pad(_is_n_door, ((0, 1), (0, 0)), constant_values=False)
                _w_pad = jnp.pad(_is_w_door, ((0, 0), (0, 1)), constant_values=False)
                tile_adj_door_2d = _d_cl | _n_pad[1 : h + 1, :] | _w_pad[:, 1 : w + 1]
                tile_adj_door = tile_adj_door_2d.reshape(-1)
        else:
            door_any = (state.terrain == jnp.uint8(TILE_DOOR_CLOSED))
            if getattr(state, "door_orig_mask", None) is not None:
                door_any = door_any | state.door_orig_mask
            dp_pad = jnp.pad(door_any, 1, constant_values=False)
            tile_adj_door_2d = jnp.zeros((h, w), dtype=jnp.bool_)
            for _dy in (-1, 0, 1):
                for _dx in (-1, 0, 1):
                    tile_adj_door_2d = tile_adj_door_2d | dp_pad[1 + _dy : 1 + _dy + h, 1 + _dx : 1 + _dx + w]
            tile_adj_door = tile_adj_door_2d.reshape(-1)

        # 9. `greatCoverScore`, `goodCoverScore`, `okayCoverScore`, `fallbackScore` (`AIModule.cpp:4087-4163, 4440`)
        valid_cover = ~((_has_main_wpn if params.core_brutal_cpp_info else jnp.bool_(True)) & out_of_range & pos_vis_to_vis_e)
        door_demote = tile_adj_door & (~in_contact)  # AIModule.cpp:4109,4119: !isNextToDoor(tile) || contact
        base_great = jnp.float32(100.0) / walk_to_dist / cuddle_mod
        tie_brk = jnp.where(~out_of_range, jnp.float32(-1.0), jnp.float32(1.0)) / walk_to_dist
        fallback = jnp.where(reachable, base_great, jnp.float32(0.0))

        # Best attack/direct_peak/fallback tiles
        if params.core_brutal_cpp_info:
            from jaxcom.mechanics.core_brutal_cpp_info import ordered_argmax as _o_argmax
            _ps_eval = _pair_score
            if _fast_scout_topk(params):
                _ub_atk = jnp.max(_pair_score, axis=1)
                if los_bits is not None:
                    _ea_fl_rk = jnp.clip(_e_atk_pos[:, 0].astype(jnp.int32) * jnp.int32(w) + _e_atk_pos[:, 1].astype(jnp.int32), 0, n_tiles - 1)
                    _ea_w_rk = _ea_fl_rk >> jnp.int32(5)
                    _ea_b_rk = (_ea_fl_rk & jnp.int32(31)).astype(jnp.uint32)
                    _d2_rk = (_e_atk_pos[None, :, 0].astype(jnp.int32) - tile_y[:, None]) ** 2 + (_e_atk_pos[None, :, 1].astype(jnp.int32) - tile_x[:, None]) ** 2
                    _los_rk = (((los_bits[:, _ea_w_rk] >> _ea_b_rk[None, :]) & jnp.uint32(1)) != jnp.uint32(0)) | (_d2_rk > jnp.int32(400))
                    _ub_los_atk = jnp.max(jnp.where(_los_rk, _pair_score, jnp.float32(0.0)), axis=1)
                    _atk_rk = jnp.where(_ub_los_atk > jnp.float32(0.0), _ub_los_atk + jnp.float32(1e6), _ub_atk)
                else:
                    _atk_rk = _ub_atk
                _atk_k_mask, _, _ = _topk_mask(_ub_atk > jnp.float32(0.0), _atk_rk, _FAST_TOPK)
                _ps_eval = jnp.where(_atk_k_mask[:, None], _pair_score, jnp.float32(0.0))
            if _fast_2d(params) and los_bits is not None:
                from jaxcom.bots.pallas_brutal_full import pallas_brutal_full_enabled, pallas_best_attack_pos_2d_scores
                if pallas_brutal_full_enabled():
                    attack_score = pallas_best_attack_pos_2d_scores(
                        _ps_eval, _e_atk_pos.astype(jnp.int32), a_pos_all.astype(jnp.int32), a_alive_other,
                        state.terrain, _is_w_door, h, w,
                    )
                else:
                    _ea_flats = jnp.clip(_e_atk_pos[:, 0].astype(jnp.int32) * jnp.int32(w) + _e_atk_pos[:, 1].astype(jnp.int32), 0, n_tiles - 1)
                    _ea_w = _ea_flats >> jnp.int32(5)
                    _ea_b = (_ea_flats & jnp.int32(31)).astype(jnp.uint32)
                    _los_atk = ((los_bits[:, _ea_w] >> _ea_b[None, :]) & jnp.uint32(1)) != jnp.uint32(0)

                    def _ally_harm_step(ai, harm_acc):
                        a_on = a_alive_other[ai]
                        ay_a = a_pos_all[ai, 0].astype(jnp.int32)
                        ax_a = a_pos_all[ai, 1].astype(jnp.int32)
                        apy = ay_a - tile_y[:, None]
                        apx = ax_a - tile_x[:, None]
                        aey = _e_atk_pos[None, :, 0].astype(jnp.int32) - tile_y[:, None]
                        aex = _e_atk_pos[None, :, 1].astype(jnp.int32) - tile_x[:, None]
                        dot = apy * aey + apx * aex
                        len2 = aey * aey + aex * aex
                        cross = apy * aex - apx * aey
                        hit = a_on & (dot > jnp.int32(0)) & (dot < len2) & ((jnp.int32(4) * cross * cross) <= len2)
                        return harm_acc | hit

                    _harm_2d = jax.lax.fori_loop(0, n, _ally_harm_step, jnp.zeros((n_tiles, n), dtype=jnp.bool_))
                    attack_score = jnp.max(jnp.where(_los_atk & (~_harm_2d), _ps_eval, jnp.float32(0.0)), axis=1)
                _has_atk_2d = jnp.any(attack_score > jnp.float32(0.0))
                best_atk_flat = jnp.where(_has_atk_2d, _o_argmax(attack_score, _node_ord, mask=(attack_score > jnp.float32(0.0))), jnp.int32(0))
                best_atk_sc2 = jnp.where(_has_atk_2d, attack_score[best_atk_flat], jnp.float32(0.0))
            else:
                best_atk_flat, best_atk_sc2, attack_score = _cbi.best_attack_pos_3d(
                    _ps_eval, _node_ord, my_kneel, _e_atk_pos, _ukn[enemy_ids],
                    a_pos_all.astype(jnp.int32), a_alive_other,
                    state.terrain, state.unit_grid, _uh, uid.astype(jnp.int32),
                    _is_w_door, _get_direction_to, h, w, throw_elig_tn=_throw_elig_tn,
                )
            best_dp_flat = _o_argmax(direct_peak, _node_ord)
            best_fb_flat = _o_argmax(fallback, _node_ord)
        else:
            best_atk_flat = jnp.argmax(attack_score).astype(jnp.int32)
            best_dp_flat = jnp.argmax(direct_peak).astype(jnp.int32)
            best_fb_flat = jnp.argmax(fallback).astype(jnp.int32)
            best_atk_sc2 = attack_score[best_atk_flat]
        best_dp_sc = direct_peak[best_dp_flat]
        best_fb_sc = fallback[best_fb_flat]

        # `lastStepCost`: if parent of best_atk_flat is NOT visible to visible enemies, reserve that step's TU to step back!
        dy_t = jnp.asarray(_DIR_DY_NP, dtype=jnp.int32)
        dx_t = jnp.asarray(_DIR_DX_NP, dtype=jnp.int32)
        ba_y = best_atk_flat // jnp.int32(w)
        ba_x = best_atk_flat - ba_y * jnp.int32(w)
        ba_pd = parent_dir[ba_y, ba_x].astype(jnp.int32)
        ba_pd_safe = jnp.clip(ba_pd, 0, 7)
        prev_y = jnp.clip(ba_y - dy_t[ba_pd_safe], 0, h - 1)
        prev_x = jnp.clip(ba_x - dx_t[ba_pd_safe], 0, w - 1)
        prev_flat = prev_y * jnp.int32(w) + prev_x
        if params.core_brutal_cpp_info and los_bits is not None and (not _fast_2d(params)):
            # AIModule.cpp:3985, 7228: isPositionVisibleToEnemy(prev, false) checks all alive enemies' calculateTilesInFOV
            if turn_cache is not None and ("e_fov_all" in turn_cache):
                _prev_seen_all = jnp.any(jnp.where(e_alive_raw[:, None], turn_cache["e_fov_all"], jnp.bool_(False))[:, prev_flat], axis=0)
                prev_hidden = (ba_pd >= jnp.int32(0)) & (~_prev_seen_all)
            else:
                _prev_seen_cv = jnp.any(_efov_b_cv[:, prev_flat], axis=0)
                _rest_prev_act = e_alive_raw & (~_efov_act_cv)
                from jaxcom.mechanics.batching import gcond as _bf_gc_pr
                _need_pr = _p2_act & (ba_pd >= jnp.int32(0)) & (best_atk_sc2 > jnp.float32(0.0)) & (~_prev_seen_cv) & jnp.any(_rest_prev_act)
                _prev_seen_rest = _bf_gc_pr(
                    _need_pr,
                    lambda _: jnp.any(
                        _cbi.cpp_enemies_fov_masks(
                            e_pos_raw.astype(jnp.int32), state.unit_facing[enemy_ids].astype(jnp.int32),
                            _rest_prev_act & _need_pr, state.terrain, h, w,
                        )[:, prev_flat],
                        axis=0,
                    ),
                    lambda _: jnp.bool_(False),
                    None,
                )
                prev_hidden = (ba_pd >= jnp.int32(0)) & (~(_prev_seen_cv | _prev_seen_rest))
        elif params.core_brutal_cpp_info and (state.core_unit_vis_bits is not None):
            # AIModule.cpp:3985, 7228: isPositionVisibleToEnemy(prev, false) checks all alive enemies' FOV visible tiles
            _e_fov_w = jnp.where(e_alive_raw[:, None], state.core_unit_vis_bits[enemy_ids], jnp.uint32(0))
            _pos_vis_fov = _unpack_words_to_bool(jnp.bitwise_or.reduce(_e_fov_w, axis=0), n_tiles)
            prev_hidden = (ba_pd >= jnp.int32(0)) & (~_pos_vis_fov[prev_flat])
        elif params.core_brutal_cpp_info and los_bits is not None:
            from jaxcom.mechanics.core_tables import unit_fov_bits as _ufov

            _e_raw_fl = jnp.clip(e_flats_raw, 0, n_tiles - 1)
            _e_fov_w = _ufov(los_bits, _e_raw_fl, state.unit_facing[enemy_ids].astype(jnp.int32), e_alive_raw, h, w)
            _pos_vis_fov = _unpack_words_to_bool(jnp.bitwise_or.reduce(_e_fov_w, axis=0), n_tiles)
            prev_hidden = (ba_pd >= jnp.int32(0)) & (~_pos_vis_fov[prev_flat])
        else:
            prev_hidden = (ba_pd >= jnp.int32(0)) & (~pos_vis_to_vis_e[prev_flat])
        last_step_cost = jnp.where(prev_hidden, jnp.maximum(jnp.int32(0), cost_flat[best_atk_flat] - cost_flat[prev_flat]), jnp.int32(0))

        # AIModule.cpp:3738 pathToEnemyPositions = getPositionsOnPathTo(targetPosition, _allPathFindingNodes)
        if not _have_on_path:
            dy_pp = jnp.asarray(_DIR_DY_NP, dtype=jnp.int32)
            dx_pp = jnp.asarray(_DIR_DX_NP, dtype=jnp.int32)

            def _path_c(c):
                cy, cx, _, k = c
                pd = parent_dir[cy, cx]
                return _p2_act & (pd >= jnp.int8(0)) & (k < jnp.int32(n_tiles)) & ~((cy == my_pos[0]) & (cx == my_pos[1]))

            def _path_b(c):
                cy, cx, pm, k = c
                pm = pm.at[cy * jnp.int32(w) + cx].set(True)
                pd = jnp.clip(parent_dir[cy, cx].astype(jnp.int32), 0, 7)
                return jnp.clip(cy - dy_pp[pd], 0, h - 1), jnp.clip(cx - dx_pp[pd], 0, w - 1), pm, k + jnp.int32(1)

            _, _, on_path, _ = jax.lax.while_loop(
                _path_c, _path_b,
                (jnp.where(tgt_reach, target_pos[0], my_pos[0]), jnp.where(tgt_reach, target_pos[1], my_pos[1]),
                 jnp.zeros((n_tiles,), jnp.bool_), jnp.int32(0)),
            )
        from jaxcom.mechanics.batching import gcond as _bf_gc_p2
        _use_exact_cover = bool(params.core_brutal_cpp_info) and (los_bits is not None) and (not _fast_2d(params))
        _vc_cost_flat = None if _fast_visc(params) else cost_flat
        _vc_my_flat = None if _fast_visc(params) else my_flat
        if _use_exact_cover:
            from jaxcom.mechanics import core_brutal_cpp_info as _cbi
            from jaxcom.bots.pallas_brutal_full import (
                pallas_brutal_full_enabled as _pbf_on,
                pallas_fwd_threat_and_vcache as _pbf_fwd_vc,
            )
            _use_fwd_vc = _pbf_on() and (_node_ord is not None) and (not _fast_visc(params)) and (not _fast_scout_topk(params))
            if turn_cache is not None and ("threat_ctx" in turn_cache):
                _threat_ctx = turn_cache["threat_ctx"]
            else:
                _threat_ctx = _cbi.prepare_threat_ctx(
                    enemy_reach, los_bits, getattr(state, "core_los_bits_closed", None),
                    state.terrain, _is_w_door, tile_y, tile_x, _exact_discover_threat, h, w,
                )
            _closer_p = tu_to_tgt < tu_to_tgt[my_flat]
            _elig_vc = reachable & valid_cover
            _los_cl_st = getattr(state, "core_los_bits_closed", None)
            _need_hide = (~in_contact) & (((best_atk_sc2 > jnp.float32(0.0)) & (last_step_cost <= jnp.int32(0))) | (best_dp_sc > jnp.float32(0.0)))
            _hide_cand = reachable & (~tile_adj_door)
            if _fast_scout_topk(params):
                _er_bits_rk = _pack_bool_to_words(enemy_reach > jnp.int32(0), h, w)
                _safe_2d_rk = ~jnp.any((los_bits & _er_bits_rk[None, :]) != jnp.uint32(0), axis=1)
                _hide_rk = -cost_flat.astype(jnp.float32) + jnp.where(_safe_2d_rk, jnp.float32(1e6), jnp.float32(0.0))
                _hide_cand, _, _ = _topk_mask(_hide_cand, _hide_rk, _FAST_TOPK)
            _go_hide = _need_hide & jnp.any(_hide_cand)
            _gc_cand = reachable & valid_cover & (~door_demote)
            if _fast_scout_topk(params):
                _gc_rk = base_great + jnp.where(_safe_2d_rk, jnp.float32(1e6), jnp.float32(0.0))
                _gc_cand, _, _ = _topk_mask(_gc_cand, _gc_rk, _FAST_TOPK)
            if _use_fwd_vc:
                _eff_h_pre = jnp.where(in_contact, jnp.int32(-1), jnp.where(last_step_cost > jnp.int32(0), last_step_cost, jnp.int32(-1)))
                _gce_pre = (
                    (best_atk_sc2 > jnp.float32(0.0))
                    & (~(cost_flat[best_atk_flat] <= (my_tu - (min_attack_tu + jnp.where(_eff_h_pre > jnp.int32(0), _eff_h_pre, jnp.int32(0))))))
                    & jnp.any(_gc_cand)
                )
                _go_dt_early = _go_hide | _gce_pre
                _dt_early, _ovf_early = _bf_gc_p2(
                    _go_dt_early,
                    lambda _: _pbf_fwd_vc(
                        reachable & _go_dt_early, _elig_vc & _go_dt_early, _node_ord, my_flat,
                        on_path, _closer_p, _threat_ctx, _los_cl_st, h, w,
                    ),
                    lambda _: (_threat_ctx[8], jnp.bool_(False)),
                    None,
                )

                def _hide_fast(_):
                    s_m = _hide_cand & _go_hide & (_dt_early == jnp.float32(0.0))
                    fh_ = jnp.any(s_m)
                    bp_ = jnp.where(fh_, _o_argmax(-cost_flat.astype(jnp.float32), _node_ord, s_m), jnp.int32(0))
                    return fh_, bp_

                _fh, _bhp = _bf_gc_p2(
                    _go_hide & _ovf_early,
                    lambda _: _cbi.find_first_safe_tile(
                        _threat_ctx, _hide_cand & _go_hide & _ovf_early, -cost_flat.astype(jnp.float32),
                        h, w, _node_ord, cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc,
                        on_path=on_path, closer_path=_closer_p,
                    )[:2],
                    _hide_fast,
                    None,
                )
            else:
                _fh, _bhp, _ = _bf_gc_p2(
                    _go_hide,
                    lambda _: _cbi.find_first_safe_tile(_threat_ctx, _hide_cand & _go_hide, -cost_flat.astype(jnp.float32), h, w, _node_ord, cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc, on_path=on_path, closer_path=_closer_p),
                    lambda _: (jnp.bool_(False), jnp.int32(0), jnp.zeros((n_tiles,), dtype=jnp.bool_)),
                    None,
                )
            min_hide_tu = jnp.where((~in_contact) & _fh, cost_flat[_bhp], jnp.int32(-1))
        elif params.core_brutal_cpp_info and (los_bits is not None) and _fast_2d(params):
            # FAST-3: 2D tile-level sight (`core_los_bits`) for cover & hide safety
            _er_bits_2d = _pack_bool_to_words(enemy_reach > jnp.int32(0), h, w)
            _th_cnt_2d_cached = None
            if _use_st and (static_tables.los_bits is not None):
                from jaxcom.bots.pallas_brutal_full import (
                    pallas_brutal_full_enabled as _pbf_pop_on,
                    pallas_popcount_masked_rows_pool as _pbf_pop_mask,
                )
                if _pbf_pop_on():
                    _th_cnt_2d_cached = _pbf_pop_mask(static_tables.los_bits, map_id, reachable, _er_bits_2d, _p2_act)
                    has_any_threat = _th_cnt_2d_cached > jnp.float32(0.0)
                else:
                    has_any_threat = jnp.any((los_bits & _er_bits_2d[None, :]) != jnp.uint32(0), axis=1)
            else:
                has_any_threat = jnp.any((los_bits & _er_bits_2d[None, :]) != jnp.uint32(0), axis=1)
            great_cover = jnp.where(reachable & valid_cover & (~has_any_threat) & (~door_demote), base_great, jnp.float32(0.0))
            best_gc_flat = _o_argmax(great_cover, _node_ord)
            best_gc_sc = great_cover[best_gc_flat]
            hide_costs = jnp.where(reachable & (~has_any_threat) & (~tile_adj_door), cost_flat, jnp.int32(_INF_I16))
            min_hide_tu = jnp.min(hide_costs)
            min_hide_tu = jnp.where((~in_contact) & (min_hide_tu < jnp.int32(_INF_I16)), min_hide_tu, jnp.int32(-1))
        else:
            base_good = (jnp.float32(100.0) / jnp.maximum(discover_threat, jnp.float32(1e-4)) + tie_brk) / cuddle_mod
            great_cover = jnp.where(reachable & valid_cover & (~has_any_threat) & (~door_demote), base_great, jnp.float32(0.0))
            good_cover = jnp.where(
                reachable & valid_cover & (~has_any_threat) & door_demote,
                base_great,
                jnp.where(reachable & valid_cover & has_any_threat & (~door_demote), base_good, jnp.float32(0.0)),
            )
            okay_cover = jnp.where(reachable & valid_cover & has_any_threat & door_demote, base_good, jnp.float32(0.0))
            best_gc_flat = jnp.argmax(great_cover).astype(jnp.int32)
            best_gc_sc = great_cover[best_gc_flat]
            best_gd_flat = jnp.argmax(good_cover).astype(jnp.int32)
            best_gd_sc = good_cover[best_gd_flat]
            best_ok_flat = jnp.argmax(okay_cover).astype(jnp.int32)
            best_ok_sc = okay_cover[best_ok_flat]
            # 10. TU Reservation Gate for Peek-Fire-Retreat (`AIModule.cpp:3985-3986, 4153-4158, 4328-4349`)
            hide_costs = jnp.where(reachable & (~has_any_threat) & (~tile_adj_door), cost_flat, jnp.int32(_INF_I16))
            min_hide_tu = jnp.min(hide_costs)
            min_hide_tu = jnp.where((~in_contact) & (min_hide_tu < jnp.int32(_INF_I16)), min_hide_tu, jnp.int32(-1))

        # AIModule.cpp:4153,4330-4337: skip hide reserve when in_contact
        eff_hide_tu = jnp.where(in_contact, jnp.int32(-1), jnp.where(last_step_cost > jnp.int32(0), last_step_cost, min_hide_tu))
        atk_plus_hide = min_attack_tu + jnp.where(eff_hide_tu > jnp.int32(0), eff_hide_tu, jnp.int32(0))
        move_tu_atk = cost_flat[best_atk_flat]
        have_tu_atk_hide = move_tu_atk <= (my_tu - atk_plus_hide)

        if _use_exact_cover:
            _need_gc_early = (best_atk_sc2 > jnp.float32(0.0)) & (~have_tu_atk_hide)
            _go_gce = _need_gc_early & jnp.any(_gc_cand)
            if _use_fwd_vc:
                def _gce_fast(_):
                    s_m = _gc_cand & _go_gce & (_dt_early == jnp.float32(0.0))
                    f_ = jnp.any(s_m)
                    bp_ = jnp.where(f_, _o_argmax(base_great, _node_ord, s_m), jnp.int32(0))
                    return f_, bp_, jnp.zeros((n_tiles,), dtype=jnp.bool_)

                _fgc_e, _bgc_e, _uns_e = _bf_gc_p2(
                    _go_gce & _ovf_early,
                    lambda _: _cbi.find_first_safe_tile(
                        _threat_ctx, _gc_cand & _go_gce & _ovf_early, base_great,
                        h, w, _node_ord, cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc,
                        on_path=on_path, closer_path=_closer_p,
                    ),
                    _gce_fast,
                    None,
                )
            else:
                _fgc_e, _bgc_e, _uns_e = _bf_gc_p2(
                    _go_gce,
                    lambda _: _cbi.find_first_safe_tile(_threat_ctx, _gc_cand & _go_gce, base_great, h, w, _node_ord, cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc, on_path=on_path, closer_path=_closer_p),
                    lambda _: (jnp.bool_(False), jnp.int32(0), jnp.zeros((n_tiles,), dtype=jnp.bool_)),
                    None,
                )
            dismiss_atk = _need_gc_early & _fgc_e
        else:
            # AIModule.cpp:4338-4349: dismiss attack if can't hide afterwards AND greatCover exists
            dismiss_atk = (best_atk_sc2 > jnp.float32(0.0)) & (~have_tu_atk_hide) & (best_gc_sc > jnp.float32(0.0))
        use_atk = (best_atk_sc2 > jnp.float32(0.0)) & (~dismiss_atk)
        # If we CAN hide afterwards, carry eff_hide_tu as plan_hide_reserve; else -1
        new_hide_res = jnp.where(use_atk & have_tu_atk_hide & (eff_hide_tu > jnp.int32(0)), eff_hide_tu, jnp.int32(-1)).astype(jnp.int16)

        # 11. Peek-Preserve Compromise (`AIModule.cpp:4010-4064, 4360-4407`) when !contact and bestAttackScore <= 0
        turn_now = (state.turn_count + jnp.int32(1)).astype(jnp.int16)
        lexp_t = mem.last_explored_turn[team]
        if turn_cache is not None and ("staleness" in turn_cache):
            staleness = turn_cache["staleness"]
            if _fast_scout_topk(params) and (los_bits is not None) and ("vis_stale" in turn_cache):
                vis_stale = turn_cache["vis_stale"]
            else:
                vis_stale = jnp.zeros((n_tiles,), dtype=jnp.float32)
        else:
            staleness = jnp.maximum(jnp.int32(0), turn_now.astype(jnp.int32) - lexp_t.astype(jnp.int32)).astype(jnp.float32)
            if los_bits is not None and ((not params.core_brutal_cpp_info) or (_fast_scout_topk(params) and (not _use_st))):
                stale_bits = _pack_bool_to_words(lexp_t < turn_now, h, w)
                stale_and = los_bits & stale_bits[None, :]
                vis_stale = jnp.sum(jax.lax.population_count(stale_and), axis=1).astype(jnp.float32)
            else:
                vis_stale = jnp.zeros((n_tiles,), dtype=jnp.float32)

        # moveMap.visibleTiles is only filled when myMaxTU == TU or the unit stands next to a door (AIModule.cpp:4011)
        if params.core_brutal_cpp_info:
            next_door = tile_adj_door[my_flat]
        elif params.enable_core_doors and state.core_door_pos is not None:
            dpos = state.core_door_pos
            next_door = jnp.any((dpos[:, 0] >= 0) & (jnp.maximum(jnp.abs(dpos[:, 0] - my_pos[0]), jnp.abs(dpos[:, 1] - my_pos[1])) <= 1))
        else:
            next_door = jnp.bool_(False)
        is_dp_tile = (all_t != my_flat) & e_should_be_vis & (~out_of_range)
        # AIModule.cpp:4012-4027: on 2D ground maps !tile->hasNoFloor() is always true; exclude my_flat (:4047)
        pp_cand = (
            reachable & (~is_dp_tile) & (all_t != my_flat)
            & (cross_vis <= jnp.int32(1)) & (rem_tu >= min_attack_tu)
        )
        want_pp_eval = (~in_contact) & (best_atk_sc2 <= jnp.float32(0.0)) & ((my_tu == my_max_tu) | next_door) & jnp.any(pp_cand)
        from jaxcom.mechanics.batching import gcond as _bf_gc_pp
        _pp_eval_mask = pp_cand
        if params.core_brutal_cpp_info and los_bits is not None:
            _want_ind = _p2_act & (best_dp_sc > jnp.float32(0.0)) & ((my_tu == my_max_tu) | next_door) & jnp.any(pp_cand)
            _need_vis8_any = (_p2_act & want_pp_eval) | _want_ind
            if _fast_scout_topk(params):
                from jaxcom.mechanics.core_tables import cone_bits_table_np as _cone_tbl_fn
                _stale_nou_bits = _pack_bool_to_words((lexp_t < turn_now) & (state.unit_grid.reshape(-1) < jnp.int8(0)), h, w)
                _cone_tbl_fast = jnp.asarray(_cone_tbl_fn(h, w))
                if _use_st and (static_tables.los_bits is not None):
                    from jaxcom.bots.pallas_brutal_full import (
                        pallas_brutal_full_enabled as _pbf_p8_on,
                        pallas_popcount_masked_rows_pool as _pbf_pm_vs,
                        pallas_popcount_vis8_topk_pool as _pbf_p8_pool,
                    )
                    if _pbf_p8_on():
                        _st_bits_p2 = _pack_bool_to_words(lexp_t < turn_now, h, w)
                        vis_stale = _pbf_pm_vs(static_tables.los_bits, map_id, pp_cand, _st_bits_p2, _need_vis8_any)
                _pp_rank = vis_stale * (jnp.float32(1.0) + (tu_to_tgt < tu_to_tgt[my_flat]).astype(jnp.float32)) * rem_tu.astype(jnp.float32) + rem_tu.astype(jnp.float32) * jnp.float32(1e-3)
                _pp_eval_mask, _pp_k_idxs, _pp_k_valid = _topk_mask(pp_cand, _pp_rank, _FAST_TOPK)

                if _use_st and (static_tables.los_bits is not None) and _pbf_p8_on():
                    _dk, _vk = _pbf_p8_pool(
                        static_tables.los_bits, _cone_tbl_fast, map_id, _pp_k_idxs, _pp_k_valid, _stale_nou_bits, _need_vis8_any
                    )
                    _v8_d = jnp.zeros((n_tiles,), dtype=jnp.int32).at[_pp_k_idxs].set(jnp.where(_need_vis8_any & _pp_k_valid, _dk, jnp.int32(0)))
                    _v8_v = jnp.zeros((n_tiles,), dtype=jnp.float32).at[_pp_k_idxs].set(jnp.where(_need_vis8_any & _pp_k_valid, _vk, jnp.float32(0.0)))
                else:
                    def _run_popcount_8dirs(_):
                        _los_k = los_bits[_pp_k_idxs] & _stale_nou_bits[None, :]  # (K, nw)
                        _c_k = _cone_tbl_fast[_pp_k_idxs]                          # (K, 8, nw)
                        _sc8 = jnp.sum(jax.lax.population_count(_los_k[:, None, :] & _c_k), axis=2).astype(jnp.float32)
                        _dk = jnp.argmax(_sc8, axis=1).astype(jnp.int32)
                        _vk = jnp.where(_pp_k_valid, jnp.max(_sc8, axis=1), jnp.float32(0.0))
                        return (
                            jnp.zeros((n_tiles,), dtype=jnp.int32).at[_pp_k_idxs].set(jnp.where(_pp_k_valid, _dk, jnp.int32(0))),
                            jnp.zeros((n_tiles,), dtype=jnp.float32).at[_pp_k_idxs].set(_vk),
                        )

                    # Brutal-Fast: 32-tile popcount is <0.05 ms and ~100% active at B>=64 -> skip D2H gcond sync!
                    _v8_d_raw, _v8_v_raw = _run_popcount_8dirs(None)
                    _v8_d = jnp.where(_need_vis8_any, _v8_d_raw, jnp.int32(0))
                    _v8_v = jnp.where(_need_vis8_any, _v8_v_raw, jnp.float32(0.0))
            else:
                _v8_d, _v8_v = _bf_gc_pp(
                    _need_vis8_any,
                    lambda _: _cbi.score_visible_tiles_8dirs(pp_cand & _need_vis8_any, state.terrain, state.unit_grid, staleness, h, w),
                    lambda _: (jnp.zeros((n_tiles,), dtype=jnp.int32), jnp.zeros((n_tiles,), dtype=jnp.float32)),
                    None,
                )
            _v8_cache = (_v8_d, _v8_v)
        else:
            _want_ind = jnp.bool_(False)
            _v8_cache = None

        def _eval_pp_scores(_):
            if los_bits is not None:
                from jaxcom.mechanics.core_tables import unit_fov_bits
                all_ones = jnp.ones((n_tiles,), dtype=jnp.bool_)
                if params.core_brutal_cpp_info:
                    from jaxcom.mechanics import core_brutal_cpp_info as _cbi
                    _pp_eff = _pp_eval_mask & want_pp_eval
                    if _fast_2d(params):
                        on_path_bits = _pack_bool_to_words(on_path, h, w)
                        sees_path = _pp_eff & (tu_to_tgt < tu_to_tgt[my_flat]) & jnp.any((los_bits & on_path_bits[None, :]) != jnp.uint32(0), axis=1)
                    else:
                        sees_path = _cbi.exact_sees_path(_pp_eff, tu_to_tgt, my_flat, on_path, state.terrain, _is_w_door, h, w)
                    best_d, best_v = _v8_cache
                else:
                    on_path_bits = _pack_bool_to_words(on_path, h, w)
                    sees_path = (tu_to_tgt < tu_to_tgt[my_flat]) & jnp.any((los_bits & on_path_bits[None, :]) != jnp.uint32(0), axis=1)

                    def _dir_score(d_i):
                        fov_w = unit_fov_bits(los_bits, all_t, jnp.full((n_tiles,), d_i, dtype=jnp.int32), all_ones, h, w)
                        fov_b = jax.vmap(lambda row: _unpack_words_to_bool(row, n_tiles))(fov_w)  # (N_tiles, N_tiles)
                        return jnp.matmul(fov_b.astype(jnp.float32), staleness)

                    dir_scores = jax.vmap(_dir_score)(jnp.arange(8, dtype=jnp.int32))  # (8, N_tiles)
                    best_d = jnp.argmax(dir_scores, axis=0).astype(jnp.int32)
                    best_v = jnp.max(dir_scores, axis=0)
                # AIModule.cpp:4047: skip if bestPeakDirectionFromPos == my_facing
                vt = jnp.where(_pp_eval_mask & (best_d != my_facing) & (best_v > jnp.float32(0.0)), best_v, jnp.float32(0.0))
                vt = jnp.where(sees_path, vt * jnp.float32(2.0), vt)
            else:
                vt = jnp.where(pp_cand, vis_stale, jnp.float32(0.0))

            # AIModule.cpp:4364-4406: normalize over all moveMap (all reachable tiles)
            max_sc = jnp.max(jnp.where(reachable, vt, jnp.float32(0.0)))
            min_sc = jnp.min(jnp.where(reachable, vt, jnp.float32(1e9)))
            max_rt = jnp.max(jnp.where(reachable, rem_tu.astype(jnp.float32), jnp.float32(0.0)))
            min_rt = jnp.min(jnp.where(reachable, rem_tu.astype(jnp.float32), jnp.float32(1e9)))
            sc_norm = jnp.where(max_sc > min_sc, (vt - min_sc) / jnp.maximum(max_sc - min_sc, jnp.float32(1.0)), jnp.float32(1.0))
            tu_norm = jnp.where(max_rt > min_rt, (rem_tu.astype(jnp.float32) - min_rt) / jnp.maximum(max_rt - min_rt, jnp.float32(1.0)), jnp.float32(1.0))
            return jnp.where(vt > jnp.float32(0.0), sc_norm * tu_norm, jnp.float32(0.0))

        if _fast_2d(params) and _fast_scout_topk(params):
            pp_score = jnp.where(want_pp_eval, _eval_pp_scores(None), jnp.float32(0.0))
        else:
            pp_score = _bf_gc_pp(want_pp_eval, _eval_pp_scores, lambda _: jnp.zeros((n_tiles,), dtype=jnp.float32), None)
        best_pp_flat = _o_argmax(pp_score, _node_ord) if params.core_brutal_cpp_info else jnp.argmax(pp_score).astype(jnp.int32)
        best_pp_sc = pp_score[best_pp_flat]

        # 12. Travel Target Priority Cascade (`AIModule.cpp:4408-4450`)
        dp_hide_extra = jnp.where(min_hide_tu > jnp.int32(0), min_hide_tu, jnp.int32(0))
        dp_have_tu = cost_flat[best_dp_flat] <= (my_tu - (min_attack_tu + dp_hide_extra))
        use_dp = (~use_atk) & (best_dp_sc > jnp.float32(0.0)) & (vis_stale[best_dp_flat] > jnp.float32(0.0)) & dp_have_tu
        # --- HOOK cpp_info begin (AIModule.cpp:4274-4279 shared peakDirection, 4353 newVisibleTilesDirect, 4322-4347 + 4413 gate) ---
        if params.core_brutal_cpp_info and los_bits is not None:
            if _fast_scout_topk(params):
                _i_sc_r, _i_f_r, _i_d_r = _cbi.best_indirect_peak(staleness, _pp_eval_mask & _want_ind, my_facing, rem_tu, state.terrain, state.unit_grid, h, w, _node_ord, vis8_cache=_v8_cache)
                _i_sc = jnp.where(_want_ind, _i_sc_r, jnp.float32(0.0))
                _i_f = jnp.where(_want_ind, _i_f_r, jnp.int32(0))
                _i_d = jnp.where(_want_ind, _i_d_r, jnp.int32(0))
            else:
                _i_sc, _i_f, _i_d = _bf_gc_pp(_want_ind, lambda _: _cbi.best_indirect_peak(staleness, _pp_eval_mask & _want_ind, my_facing, rem_tu, state.terrain, state.unit_grid, h, w, _node_ord, vis8_cache=_v8_cache), lambda _: (jnp.float32(0.0), jnp.int32(0), jnp.int32(0)), None)
            _peak_dir = jnp.where((_i_sc > jnp.float32(0.0)) & (_node_ord[_i_f] > _node_ord[best_dp_flat]), _i_d, _dp_dir_t[best_dp_flat])
            _have_fin = _cbi.final_have_tu_to_attack(best_atk_sc2, dismiss_atk, my_tu, my_facing, my_pos, target_pos, min_attack_tu, min_hide_tu, _get_direction_to)
            _need_nv = _p2_act & (~use_atk) & (best_dp_sc > jnp.float32(0.0)) & _have_fin
            if _fast_scout_topk(params):
                _new_vis = jnp.where(
                    _need_nv,
                    jnp.sum(jax.lax.population_count(los_bits[best_dp_flat] & _stale_nou_bits & _cone_tbl_fast[best_dp_flat, jnp.clip(_peak_dir, 0, 7)])).astype(jnp.float32),
                    jnp.float32(0.0),
                )
            else:
                _new_vis = _bf_gc_pp(_need_nv, lambda _: _cbi.new_visible_tiles(staleness, best_dp_flat, _peak_dir, state.terrain, state.unit_grid, h, w), lambda _: jnp.float32(0.0), None)
            use_dp = _need_nv & (_new_vis > jnp.float32(0.0))
        # --- HOOK cpp_info end ---
        # AIModule.cpp:4422 + 3363-3382: peekPreserve only if no other friend reaches that tile with more TU left
        # (bestFriendReachable = max over allies of getReachableBy(ally, useMaxTUs=true), friends ignored) than I do
        # (getReachableBy(_unit, useMaxTUs=true): my max TU - path cost from my tile).
        my_team = state.unit_team[uid]
        ug = state.unit_grid
        ug_team = state.unit_team[jnp.clip(ug.astype(jnp.int32), 0, state.unit_team.shape[0] - 1)]
        grid_nofriend = jnp.where((ug >= jnp.int8(0)) & (ug_team == my_team), jnp.int8(-1), ug)
        pp_y = best_pp_flat // jnp.int32(w)
        pp_x = best_pp_flat - pp_y * jnp.int32(w)

        def _friend_rem(aid, active_f):
            def _do(_):
                fc, _, _ = _tu_reach_map(
                    state.unit_pos[aid], state.unit_facing[aid], state.unit_kneeling[aid], wadj, state.terrain,
                    grid_nofriend, iters=h * w, ignore_units=False,
                    free_walk_turn=bool(params.enable_free_walk_turn), kneel_standup=bool(params.enable_kneel_standup) and not params.core_brutal_cpp_info,
                    terrain_tu=terrain_tu, need_parent=False,
                    max_tu=jnp.where(active_f, state.unit_max_tu[aid], jnp.int32(0)),
                    max_tu_strict=True,
                    active=active_f,
                )
                c = fc[pp_y, pp_x].astype(jnp.int32)
                return jnp.where(c < jnp.int32(_INF_I16), state.unit_max_tu[aid] - c, jnp.int32(0))
            return jax.lax.cond(active_f, _do, lambda _: jnp.int32(0), operand=None)

        need_friend = (~use_atk) & (~use_dp) & (best_pp_sc > jnp.float32(0.0))
        if _use_st_dist:
            _a_fl_fr = jnp.clip(a_pos_all[:, 0].astype(jnp.int32) * jnp.int32(w) + a_pos_all[:, 1].astype(jnp.int32), 0, n_tiles - 1)
            _d_fr_u8 = _st_dpair_p2(static_tables, map_id, _a_fl_fr, best_pp_flat)
            _d_fr_i32 = jnp.where(_d_fr_u8 < jnp.uint8(255), _d_fr_u8.astype(jnp.int32) * jnp.int32(2), jnp.int32(_INF_I16))
            _a_mtu_fr = state.unit_max_tu[ally_ids].astype(jnp.int32)
            best_friend_rem = jnp.where(
                need_friend & jnp.any(a_alive_other),
                jnp.max(jnp.where(a_alive_other & (_d_fr_i32 < _a_mtu_fr), _a_mtu_fr - _d_fr_i32, jnp.int32(0))),
                jnp.int32(0),
            )
        else:
            best_friend_rem = _bf_gc_pp(
                need_friend & jnp.any(a_alive_other),
                lambda _: jnp.max(jax.vmap(_friend_rem)(ally_ids, a_alive_other & need_friend)),
                lambda _: jnp.int32(0),
                None,
            )
        best_friend_rem = jnp.maximum(jnp.int32(0), best_friend_rem)
        my_rem_max = my_max_tu - cost_flat[best_pp_flat]
        use_pp = need_friend & (best_friend_rem <= my_rem_max)
        if _use_exact_cover:
            _need_gc_late = (~use_atk) & (~use_dp) & (~use_pp) & (~_need_gc_early)
            _go_gcl = _need_gc_late & jnp.any(_gc_cand)
            _rem_all = reachable & valid_cover
            if _use_fwd_vc:
                _need_cov_any = (~use_atk) & (~use_dp) & (~use_pp) & jnp.any(_rem_all)
                _go_dt_late = _need_cov_any & (~_go_dt_early)
                _dt_late, _ovf_late = _bf_gc_p2(
                    _go_dt_late,
                    lambda _: _pbf_fwd_vc(
                        reachable & _go_dt_late, _elig_vc & _go_dt_late, _node_ord, my_flat,
                        on_path, _closer_p, _threat_ctx, _los_cl_st, h, w,
                    ),
                    lambda _: (_threat_ctx[8], jnp.bool_(False)),
                    None,
                )
                _dt_fin = jnp.where(_go_dt_early, _dt_early, _dt_late)
                _ovf_fin = jnp.where(_go_dt_early, _ovf_early, _ovf_late)

                def _gcl_fast(_):
                    s_m = _gc_cand & _go_gcl & (_dt_fin == jnp.float32(0.0))
                    f_ = jnp.any(s_m)
                    bp_ = jnp.where(f_, _o_argmax(base_great, _node_ord, s_m), jnp.int32(0))
                    return f_, bp_, jnp.zeros((n_tiles,), dtype=jnp.bool_)

                _fgc_l, _bgc_l, _uns_l = _bf_gc_p2(
                    _go_gcl & _ovf_fin,
                    lambda _: _cbi.find_first_safe_tile(
                        _threat_ctx, _gc_cand & _go_gcl & _ovf_fin, base_great,
                        h, w, _node_ord, cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc,
                        on_path=on_path, closer_path=_closer_p,
                    ),
                    _gcl_fast,
                    None,
                )
                _found_gc = jnp.where(_need_gc_early, _fgc_e, _fgc_l)
                best_gc_flat = jnp.where(_need_gc_early, _bgc_e, _bgc_l)
                best_gc_sc = jnp.where(_found_gc, base_great[best_gc_flat], jnp.float32(0.0))
                _need_gd_ok = (~use_atk) & (~use_dp) & (~use_pp) & (~_found_gc)
                _go_gdok = _need_gd_ok & jnp.any(_rem_all)

                def _gdok_fast(_):
                    rm_ = _rem_all & _go_gdok
                    has_th_ = _dt_fin > jnp.float32(0.0)
                    bg_ = (jnp.float32(100.0) / jnp.maximum(_dt_fin, jnp.float32(1e-4)) + tie_brk) / cuddle_mod
                    gd_a = jnp.where(
                        rm_ & (~has_th_) & door_demote,
                        base_great,
                        jnp.where(rm_ & has_th_ & (~door_demote), bg_, jnp.float32(0.0)),
                    )
                    ok_a = jnp.where(rm_ & has_th_ & door_demote, bg_, jnp.float32(0.0))
                    bgd_f_ = _o_argmax(gd_a, _node_ord)
                    bok_f_ = _o_argmax(ok_a, _node_ord)
                    return _dt_fin, gd_a, bgd_f_, gd_a[bgd_f_], ok_a, bok_f_, ok_a[bok_f_]

                discover_threat, good_cover, best_gd_flat, best_gd_sc, okay_cover, best_ok_flat, best_ok_sc = _bf_gc_p2(
                    _go_gdok & _ovf_fin,
                    lambda _: _cbi.exact_good_okay_cover(
                        _threat_ctx, _rem_all & _go_gdok & _ovf_fin, door_demote, base_great, tie_brk, cuddle_mod,
                        h, w, _node_ord, cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc,
                        on_path=on_path, closer_path=_closer_p,
                    ),
                    _gdok_fast,
                    None,
                )
            else:
                _fgc_l, _bgc_l, _uns_l = _bf_gc_p2(
                    _go_gcl,
                    lambda _: _cbi.find_first_safe_tile(_threat_ctx, _gc_cand & _go_gcl, base_great, h, w, _node_ord, cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc, on_path=on_path, closer_path=_closer_p),
                    lambda _: (jnp.bool_(False), jnp.int32(0), jnp.zeros((n_tiles,), dtype=jnp.bool_)),
                    None,
                )
                _found_gc = jnp.where(_need_gc_early, _fgc_e, _fgc_l)
                best_gc_flat = jnp.where(_need_gc_early, _bgc_e, _bgc_l)
                best_gc_sc = jnp.where(_found_gc, base_great[best_gc_flat], jnp.float32(0.0))
                _uns = jnp.where(_need_gc_early, _uns_e, _uns_l)
                great_cover = jnp.where(_found_gc & _gc_cand & (~_uns), base_great, jnp.float32(0.0))
                _need_gd_ok = (~use_atk) & (~use_dp) & (~use_pp) & (~_found_gc)
                if _fast_scout_topk(params):
                    _t0_rk = _threat_ctx[8]
                    _ub_gdok = (
                        jnp.where(~door_demote, jnp.float32(2e6), jnp.float32(0.0))
                        + jnp.where(
                            _t0_rk <= jnp.float32(0.0),
                            jnp.float32(1e6) + base_great,
                            (jnp.float32(100.0) / jnp.maximum(_t0_rk, jnp.float32(1e-4)) + tie_brk) / cuddle_mod,
                        )
                    )
                    _rem_eval, _, _ = _topk_mask(_rem_all, _ub_gdok, _FAST_TOPK)
                else:
                    _rem_eval = _rem_all
                _go_gdok = _need_gd_ok & jnp.any(_rem_eval)
                discover_threat, good_cover, best_gd_flat, best_gd_sc, okay_cover, best_ok_flat, best_ok_sc = _bf_gc_p2(
                    _go_gdok,
                    lambda _: _cbi.exact_good_okay_cover(
                        _threat_ctx, _rem_eval & _go_gdok, door_demote, base_great, tie_brk, cuddle_mod, h, w, _node_ord,
                        cost_flat=_vc_cost_flat, my_flat=_vc_my_flat, node_elig=_elig_vc,
                        on_path=on_path, closer_path=_closer_p,
                    ),
                    lambda _: (_threat_ctx[8], jnp.zeros((n_tiles,), dtype=jnp.float32), jnp.int32(0), jnp.float32(0.0), jnp.zeros((n_tiles,), dtype=jnp.float32), jnp.int32(0), jnp.float32(0.0)),
                    None,
                )
                has_any_threat = (discover_threat > jnp.float32(0.0)) | _uns
        elif params.core_brutal_cpp_info and (los_bits is not None) and _fast_2d(params):
            _need_gd_ok = (~use_atk) & (~use_dp) & (~use_pp) & (best_gc_sc <= jnp.float32(0.0))
            _rem_all = reachable & valid_cover
            _go_gdok = _need_gd_ok & jnp.any(_rem_all)

            def _eval_gdok_2d(_):
                if _fast_scout_topk(params):
                    _th_cnt = (
                        _th_cnt_2d_cached
                        if _th_cnt_2d_cached is not None
                        else jnp.sum(jax.lax.population_count(los_bits & _er_bits_2d[None, :]), axis=1).astype(jnp.float32)
                    )
                    _rk_2d = jnp.where(~door_demote, jnp.float32(1e6), jnp.float32(0.0)) + jnp.float32(1000.0) / (_th_cnt + jnp.float32(1.0)) + base_great
                    _k_mask, _k_idxs, _k_valid = _topk_mask(_rem_all & has_any_threat, _rk_2d, _FAST_TOPK)
                    _dt = _discover_threat_subset(los_bits, _k_idxs, _k_valid, enemy_reach.astype(jnp.float32), tile_y, tile_x, w)
                    _eval_m = _k_mask
                else:
                    _dt = _exact_discover_threat(los_bits, enemy_reach.astype(jnp.float32), tile_y, tile_x, w)
                    _eval_m = _rem_all & has_any_threat
                _bgd = (jnp.float32(100.0) / jnp.maximum(_dt, jnp.float32(1e-4)) + tie_brk) / cuddle_mod
                _gd = jnp.where(
                    _rem_all & (~has_any_threat) & door_demote,
                    base_great,
                    jnp.where(_eval_m & (~door_demote), _bgd, jnp.float32(0.0)),
                )
                _ok = jnp.where(_eval_m & door_demote, _bgd, jnp.float32(0.0))
                _gf = _o_argmax(_gd, _node_ord)
                _of = _o_argmax(_ok, _node_ord)
                return _dt, _gd, _gf, _gd[_gf], _ok, _of, _ok[_of]

            if _fast_scout_topk(params):
                _dt_r, _gd_r, _gf_r, _gs_r, _ok_r, _of_r, _os_r = _eval_gdok_2d(None)
                discover_threat = jnp.where(_go_gdok, _dt_r, jnp.float32(0.0))
                good_cover = jnp.where(_go_gdok, _gd_r, jnp.float32(0.0))
                best_gd_flat = jnp.where(_go_gdok, _gf_r, jnp.int32(0))
                best_gd_sc = jnp.where(_go_gdok, _gs_r, jnp.float32(0.0))
                okay_cover = jnp.where(_go_gdok, _ok_r, jnp.float32(0.0))
                best_ok_flat = jnp.where(_go_gdok, _of_r, jnp.int32(0))
                best_ok_sc = jnp.where(_go_gdok, _os_r, jnp.float32(0.0))
            else:
                discover_threat, good_cover, best_gd_flat, best_gd_sc, okay_cover, best_ok_flat, best_ok_sc = _bf_gc_p2(
                    _go_gdok,
                    _eval_gdok_2d,
                    lambda _: (jnp.zeros((n_tiles,), dtype=jnp.float32), jnp.zeros((n_tiles,), dtype=jnp.float32), jnp.int32(0), jnp.float32(0.0), jnp.zeros((n_tiles,), dtype=jnp.float32), jnp.int32(0), jnp.float32(0.0)),
                    None,
                )
        use_gc = (~use_atk) & (~use_dp) & (~use_pp) & (best_gc_sc > jnp.float32(0.0))
        use_gd = (~use_atk) & (~use_dp) & (~use_pp) & (~use_gc) & (best_gd_sc > jnp.float32(0.0))
        use_ok = (~use_atk) & (~use_dp) & (~use_pp) & (~use_gc) & (~use_gd) & (best_ok_sc > jnp.float32(0.0))
        use_fb = (~use_atk) & (~use_dp) & (~use_pp) & (~use_gc) & (~use_gd) & (~use_ok) & (best_fb_sc > jnp.float32(0.0))

        travel_flat = jnp.where(
            use_atk,
            best_atk_flat,
            jnp.where(
                use_dp,
                best_dp_flat,
                jnp.where(
                    use_pp,
                    best_pp_flat,
                    jnp.where(
                        use_gc,
                        best_gc_flat,
                        jnp.where(
                            use_gd,
                            best_gd_flat,
                            jnp.where(use_ok, best_ok_flat, jnp.where(use_fb, best_fb_flat, my_flat)),
                        ),
                    ),
                ),
            ),
        )
        travel_y = travel_flat // jnp.int32(w)
        travel_x = travel_flat - travel_y * jnp.int32(w)
        travel_pos = jnp.array([travel_y, travel_x], dtype=jnp.int32)

        # AIModule.cpp:4408-4416: _allowedToCheckAttack=true ONLY on ATTACK, not DIRECT_PEAK
        allow_atk_after = use_atk
        end_after = (use_gc | use_gd | use_fb) & (~jnp.any(e_vis)) & (~in_contact)

        # Desired final facing toward target_pos (`AIModule.cpp:4547-4585`)
        f_dir = direction_from_delta(target_pos[0] - travel_y, target_pos[1] - travel_x).astype(jnp.int8)
        final_facing = jnp.where((target_pos[0] == travel_y) & (target_pos[1] == travel_x), jnp.int8(-1), f_dir)
        # --- HOOK cpp_info begin (AIModule.cpp:4551, 4578: TileEngine::getDirectionTo; 4585-4590: indirectPeek faces peakDirection) ---
        if params.core_brutal_cpp_info and los_bits is not None:
            from jaxcom.mechanics import core_brutal_cpp_info as _cbi
            f_dir = _get_direction_to(target_pos[0] - travel_y, target_pos[1] - travel_x).astype(jnp.int8)
            final_facing = jnp.where((target_pos[0] == travel_y) & (target_pos[1] == travel_x), jnp.int8(-1), f_dir)
            if _fast_scout_topk(params):
                final_facing = jnp.where(use_pp, _v8_d[best_pp_flat].astype(jnp.int8), final_facing)
            else:
                final_facing = jnp.where(use_pp, _v8_d[best_pp_flat].astype(jnp.int8), final_facing)
        # --- HOOK cpp_info end ---

        # Reconstruct exact walk path from my_pos to travel_pos
        walk_tu = my_tu
        # --- HOOK cpp_info begin (AIModule.cpp:4727-4733: only furthestToGoTowards pays the stand-up, Pathfinding.cpp:1524 does not) ---
        if params.core_brutal_cpp_info and params.enable_kneel_standup:
            walk_tu = my_tu - jnp.where(my_kneel, jnp.int32(8), jnp.int32(0))
        # --- HOOK cpp_info end ---
        plan_dirs, plan_len = _reconstruct_path(my_pos, travel_pos, parent_dir, cost_m, walk_tu.astype(jnp.int16), active=_p2_act)
        first_dir = jnp.clip(plan_dirs[0].astype(jnp.int32), 0, 7)
        can_walk_first = (plan_len > jnp.int8(0)) & u_mask[first_dir]
        if params.core_stamina:  # energy 0 -> no walking (AIModule.cpp:3355-3360, 3614-3621)
            can_walk_first = can_walk_first & (state.unit_energy[uid] > 0)

        # If already at travel_pos (or can't walk): check if we should stay or turn toward final_facing
        is_stay = jnp.bool_(False)
        stay_slot = jnp.int32(0)
        if params.core_brutal_cpp_info and getattr(env, "enable_cpp_actions", False):
            # --- HOOK cpp_info (AIModule.cpp:4481-4486, 4724-4821): travelTarget != myPos but furthestToGoTowards
            # returns myPos (e.g. kneeling, stand-up cost leaves no step) -> BA_WALK to myPos: no path, 0 TU, the unit
            # keeps its TU and ends its turn (BattlescapeGame.cpp:419-455 setWantToEndTurn) -> STAY ---
            stay_slot = jnp.int32(env.cpp_stay_slot)
            is_stay = (travel_flat != my_flat) & (~can_walk_first) & u_mask[stay_slot]
        turn_diff = (final_facing.astype(jnp.int32) - my_facing) % jnp.int32(8)
        need_turn = (~can_walk_first) & (~is_stay) & (final_facing >= jnp.int8(0)) & (turn_diff != jnp.int32(0))
        if params.core_brutal_cpp_info:
            # AIModule.cpp:4487-4498 & UnitWalkBState.cpp:498: travelTarget == myPos returns BA_NONE (no turn)
            need_turn = need_turn & (travel_flat != my_flat)
        turn_act_off = jnp.where(turn_diff <= jnp.int32(4), jnp.int32(9), jnp.int32(8))  # 9=R(+1), 8=L(-1)
        can_turn_now = need_turn & u_mask[turn_act_off]

        u_done_now = (~can_walk_first) & (~can_turn_now) & (~is_stay)
        act_p2 = jnp.where(
            can_walk_first,
            base_act + first_dir,
            jnp.where(
                is_stay,
                base_act + stay_slot,
                jnp.where(can_turn_now, base_act + turn_act_off, jnp.int32(env.end_turn_action)),
            ),
        )

        # Update BrutalMem with cached walk plan
        rethink_atk = jnp.bool_(False)
        if params.core_brutal_cpp_info:
            rethink_atk = use_atk & (travel_flat == my_flat) & (~_should_have_able)
        m2 = mem.replace(
            active_u=u,
            plan_active=jnp.where(rethink_atk, jnp.bool_(False), ~u_done_now),
            plan_next_action=act_p2,
            plan_expected_pos=my_pos,
            plan_expected_tu=my_tu,
            plan_dirs=plan_dirs,
            plan_len=jnp.where(can_walk_first, plan_len, jnp.int8(0)),
            plan_idx=jnp.int8(0),
            plan_final_facing=jnp.where(is_stay, jnp.int8(-1), final_facing),
            plan_end_after=jnp.where(is_stay, jnp.bool_(True), end_after),
            plan_allow_attack_after=allow_atk_after,
            plan_hide_reserve=new_hide_res,
            allowed_attack=mem.allowed_attack.at[team, u].set(rethink_atk),
            hide_tu_reserve=jnp.where(rethink_atk, mem.hide_tu_reserve, mem.hide_tu_reserve.at[team, u].set(jnp.int16(-1))),
            unit_done=jnp.where(rethink_atk, mem.unit_done, mem.unit_done.at[team, u].set(mem.unit_done[team, u] | u_done_now)),
        )
        return act_p2, m2, u_done_now, rethink_atk

    from jaxcom.mechanics.batching import gcond as _bf_gcond

    return _bf_gcond(_p2_act, _do_phase2, _do_phase1, None)


def cpp_auto_reload(state: EnvState, params: EnvParams, uid: jnp.ndarray, gate=True) -> tuple[EnvState, jnp.ndarray]:
    """BattleUnit::think -> reloadAmmo (BattleUnit.cpp:3676, 4178-4230): before the AI decides, an empty gun is reloaded
    automatically when the unit has the TU (cost getTULoad = 15 = CORE_RELOAD_TU, same bookkeeping as the RELOAD action,
    env.py `_reload_c`; Core reload never consumes a spare clip). AIModule itself never issues a reload."""
    if params.core_weapon_set != "classic":
        from jaxcom.mechanics.core_weapons import XCOM1_NUM_WEAPONS
        wid = jnp.clip(state.unit_weapon_id[uid], 0, XCOM1_NUM_WEAPONS - 1)
    else:
        wid = jnp.clip(state.unit_weapon_id[uid], 0, 2)
    clip = params.rules.weapon_clip_size[wid]
    tu = state.unit_tu[uid]
    do = (jnp.asarray(gate) & state.unit_alive[uid] & (state.unit_ammo[uid] <= 0) & (clip > 0)
          & (tu >= jnp.int32(CORE_RELOAD_TU)))
    s2 = state.replace(
        unit_ammo=state.unit_ammo.at[uid].set(jnp.where(do, jnp.maximum(jnp.int32(1), clip), state.unit_ammo[uid]).astype(state.unit_ammo.dtype)),
        unit_tu=state.unit_tu.at[uid].set(jnp.where(do, tu - jnp.int32(CORE_RELOAD_TU), tu).astype(state.unit_tu.dtype)),
    )
    return s2, do


def brutal_think_reload(env, state: EnvState, params: EnvParams, action: jnp.ndarray, gate=True) -> EnvState:
    """BattleUnit::think() -> reloadAmmo() (BattleUnit.cpp:3674-3680, 4178) for the unit about to act with `action`,
    an action the Brutal-full planner produced for `state`: persists the auto-reload (ammo + 15 TU) in the game state.
    AI side only (env.step(..., brutal_think=...)); a plain game step never does this.
    No-op unless core_brutal_cpp_info & core_brutal_full & enable_reload, the active team is a Brutal-full team
    (core_brutal_full_teams), `gate` holds, and `action` is a unit action other than RELOAD."""
    if not (params.core_brutal_cpp_info and params.core_brutal_full and params.enable_reload):
        return state
    n, k_per_u = env.units_per_team, env.actions_per_unit
    team = state.active_team
    is_end = (action == env.end_turn_action) | (state.team_step_count >= params.max_steps_per_turn)
    ally_ids, _ = env._get_slot_maps(state, params, team)
    uid = ally_ids[jnp.clip(action // k_per_u, 0, n - 1)]
    bf_on = ((jnp.int32(params.core_brutal_full_teams) >> team) & jnp.int32(1)) != jnp.int32(0)
    g = jnp.asarray(gate) & bf_on & (~state.done) & (~is_end) & ((action % k_per_u) != jnp.int32(11 + 4 * n))
    state, _ = cpp_auto_reload(state, params, uid, g)
    return state

def _plan_single_unit(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    team: jnp.ndarray,
    u: jnp.ndarray,
    mask: jnp.ndarray | None,
    ally_ids: jnp.ndarray,
    enemy_ids: jnp.ndarray,
    lane_active: jnp.ndarray | None = None,
    turn_cache: dict | None = None,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    u_mask_override: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, BrutalMem, jnp.ndarray]:
    """Run Xilmi `brutalThink` for local unit `u` (handles up to 1 `BA_RETHINK` at `myPos`).

    Returns:
      action   : int32 () atomic legal action (or end_turn_action if unit is done)
      new_mem  : updated BrutalMem (with cached multi-step plan if walking)
      u_is_done: bool () True iff unit `u` finished its turn without producing an action
    """
    _la = jnp.bool_(True) if lane_active is None else jnp.asarray(lane_active, dtype=jnp.bool_)
    mem = _norm_tt(mem).replace(plan_throw_tile=jnp.int32(-1))
    # --- HOOK cpp_info begin (BattleUnit.cpp:3676 think -> reloadAmmo before AIModule::think; env.step(..., brutal_think=True) persists it) ---
    if params.core_brutal_cpp_info and params.enable_reload:
        from jaxcom.mechanics.batching import gwhen as _bf_gwhen_r
        state, _did = cpp_auto_reload(state, params, ally_ids[u], gate=_la)
        if u_mask_override is not None:
            u_mask_override = _bf_gwhen_r(_did, lambda m: env.get_action_mask(state, params, _row_of=u), u_mask_override)
        else:
            mask = _bf_gwhen_r(_did, lambda m: env.get_action_mask(state, params), mask)
    # --- HOOK cpp_info end ---
    def _step_fn(carry):
        mem_c, _, _, _, rethink_c, it = carry
        step_act = _la & rethink_c & (it < jnp.int32(2))
        act_s, m_s, done_s, rethink_s = _plan_single_unit_once(
            env, state, params, mem_c, team, u, mask, ally_ids, enemy_ids,
            lane_active=step_act, turn_cache=turn_cache,
            static_tables=static_tables, map_id=map_id, u_mask_override=u_mask_override,
        )
        return m_s, act_s, m_s, done_s, rethink_s, it + jnp.int32(1)

    init_carry = (mem, jnp.int32(env.end_turn_action), mem, jnp.bool_(False), jnp.bool_(True), jnp.int32(0))
    _, act_out, m_out, done_out, _, _ = jax.lax.while_loop(
        lambda c: _la & c[4] & (c[5] < jnp.int32(2)),
        _step_fn,
        init_carry,
    )
    return act_out, m_out, done_out


def _build_plan_turn_cache(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    team: jnp.ndarray,
    enemy_ids: jnp.ndarray,
    _pn_act: jnp.ndarray,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    enemy_cache: BrutalEnemyCache | None = None,
):
    """Build turn-and-map invariant `turn_cache` dict (and updated `enemy_cache_out`) for `_plan_next` / `_plan_next_one_step`."""
    h, w = env.height, env.width
    n = env.units_per_team
    n_tiles = h * w
    _use_st_pn = (static_tables is not None) and (map_id is not None) and _fast_2d(params) and _fast_ties(params) and _fast_scout_topk(params)
    _use_st_dist_pn = _use_st_pn and (static_tables.dist_walk_half is not None)
    _los_src_pn = (
        static_tables.los_bits[map_id]
        if (_use_st_pn and (static_tables.los_bits is not None))
        else state.core_los_bits
    )
    _has_ec = enemy_cache is not None
    enemy_cache_out = enemy_cache
    turn_cache = None
    if params.core_brutal_cpp_info and (_los_src_pn is not None):
        from jaxcom.mechanics import core_brutal_cpp_info as _cbi_pn
        from jaxcom.mechanics.batching import gcond as _pn_gcond

        los_bits = _los_src_pn
        wadj = state.core_walk_adj if state.core_walk_adj is not None else _build_walk_adj_fallback(state.terrain, bool(params.enable_diag_clip))
        terrain_tu = state.terrain_tu_cost if (params.enable_terrain_tu_costs and state.terrain_tu_cost is not None) else None
        tile_y_np, tile_x_np = _tile_coords_np(h, w)
        tile_y = jnp.asarray(tile_y_np, dtype=jnp.int32)
        tile_x = jnp.asarray(tile_x_np, dtype=jnp.int32)

        _d_cl = state.terrain == jnp.uint8(TILE_DOOR_CLOSED)
        if _use_st_pn:
            _is_w_door = static_tables.is_w_door[map_id] & _d_cl
            _is_n_door = static_tables.is_n_door[map_id] & _d_cl
            _n_pad = jnp.pad(_is_n_door, ((0, 1), (0, 0)), constant_values=False)
            _w_pad = jnp.pad(_is_w_door, ((0, 0), (0, 1)), constant_values=False)
            tile_adj_door = (_d_cl | _n_pad[1 : h + 1, :] | _w_pad[:, 1 : w + 1]).reshape(-1)
        else:
            _wl = (state.terrain == jnp.uint8(TILE_FULL_WALL)) | _d_cl
            _wl_pad = jnp.pad(_wl, 1, constant_values=True)
            _is_w_door = _d_cl & _wl_pad[0:h, 1 : w + 1] & _wl_pad[2 : h + 2, 1 : w + 1]
            _is_n_door = _d_cl & (~_is_w_door)
            _n_pad = jnp.pad(_is_n_door, ((0, 1), (0, 0)), constant_values=False)
            _w_pad = jnp.pad(_is_w_door, ((0, 0), (0, 1)), constant_values=False)
            tile_adj_door = (_d_cl | _n_pad[1 : h + 1, :] | _w_pad[:, 1 : w + 1]).reshape(-1)

        e_alive_raw = state.unit_alive[enemy_ids]
        e_pos_raw = state.unit_pos[enemy_ids]
        e_guess_flat = mem.last_seen_flat[team]
        e_has_guess = e_alive_raw & (e_guess_flat >= jnp.int32(0))
        e_guess_y = jnp.clip(e_guess_flat, 0, n_tiles - 1) // jnp.int32(w)
        e_guess_x = jnp.clip(e_guess_flat, 0, n_tiles - 1) - e_guess_y * jnp.int32(w)
        e_guess_pos = jnp.stack([e_guess_y, e_guess_x], axis=-1)
        e_max_tu_vis = state.unit_max_tu[enemy_ids].astype(jnp.int32)

        def _compute_er_slots(active_slots):
            if _use_st_dist_pn:
                from jaxcom.mechanics.map_pool import static_dist_row as _st_drow_pn
                _eg_s_pn = jnp.clip(e_guess_flat, 0, n_tiles - 1)
                _ec_u8_pn = _st_drow_pn(static_tables, map_id, _eg_s_pn)  # (N, H*W)
                _ec_i32_pn = jnp.where(_ec_u8_pn < jnp.uint8(255), _ec_u8_pn.astype(jnp.int32) * jnp.int32(2), jnp.int32(_INF_I16))
                _er_one_pn = jnp.where(active_slots[:, None] & (_ec_i32_pn < e_max_tu_vis[:, None]), e_max_tu_vis[:, None] - _ec_i32_pn, jnp.int32(0))
                return _er_one_pn.astype(jnp.int16).reshape(n, h, w)
            else:
                def _er_one_pn(epos, emax_tu, active_g):
                    def _do(_):
                        ec, _, _ = _tu_reach_map(
                            epos, jnp.int32(0), jnp.bool_(False), wadj, state.terrain, state.unit_grid,
                            iters=h * w, ignore_units=True, free_walk_turn=True, kneel_standup=False,
                            terrain_tu=terrain_tu, need_parent=False,
                            max_tu=jnp.where(active_g, emax_tu, jnp.int32(0)), max_tu_strict=True, active=active_g,
                        )
                        return jnp.maximum(jnp.int16(0), emax_tu.astype(jnp.int16) - ec)
                    return jax.lax.cond(active_g, _do, lambda _: jnp.zeros((h, w), dtype=jnp.int16), operand=None)

                return jax.vmap(_er_one_pn)(e_guess_pos, e_max_tu_vis, active_slots)

        if _has_ec:
            _ec_ter_chg = jnp.any(state.terrain != enemy_cache.terrain_snap)
            _ec_base_ok = (
                enemy_cache.valid
                & (enemy_cache.team == team.astype(jnp.int8))
                & (enemy_cache.turn_count == state.turn_count.astype(jnp.int16))
                & (~_ec_ter_chg)
            )
            _emax_i16_ec = e_max_tu_vis.astype(jnp.int16)
            _er_slot_ok = (
                _ec_base_ok
                & (e_has_guess == enemy_cache.e_reach_active)
                & ((~e_has_guess) | ((e_guess_flat == enemy_cache.e_reach_guess_flat) & (_emax_i16_ec == enemy_cache.e_reach_max_tu)))
            )
            _need_er_bfs = _pn_act & e_has_guess & (~_er_slot_ok)
            _e_reach_new = _pn_gcond(
                jnp.any(_need_er_bfs),
                lambda _: _compute_er_slots(_need_er_bfs),
                lambda _: enemy_cache.e_reach_all,
                None,
            )
            e_reach_all = jnp.where(
                e_has_guess[:, None, None],
                jnp.where(_need_er_bfs[:, None, None], _e_reach_new, enemy_cache.e_reach_all),
                jnp.int16(0),
            )
            _ec_er_chg = (~_ec_base_ok) | jnp.any(~_er_slot_ok)
            enemy_reach = jnp.where(
                _pn_act & _ec_er_chg,
                jnp.sum(e_reach_all, axis=0, dtype=jnp.int32).reshape(-1),
                enemy_cache.enemy_reach,
            )
            _ec_er_all_out = jnp.where(_pn_act, e_reach_all, enemy_cache.e_reach_all)
            _ec_er_gf_out = jnp.where(_pn_act, e_guess_flat, enemy_cache.e_reach_guess_flat)
            _ec_er_act_out = jnp.where(_pn_act, e_has_guess, enemy_cache.e_reach_active)
            _ec_er_mtu_out = jnp.where(_pn_act, _emax_i16_ec, enemy_cache.e_reach_max_tu)
            _ec_er_sum_out = jnp.where(_pn_act, enemy_reach, enemy_cache.enemy_reach)
        else:
            e_reach_all = _compute_er_slots(e_has_guess & _pn_act)
            enemy_reach = jnp.sum(e_reach_all, axis=0, dtype=jnp.int32).reshape(-1)

        src_flats = jnp.clip(e_guess_flat, 0, n_tiles - 1)
        src_y = src_flats // jnp.int32(w)
        src_x = src_flats - src_y * jnp.int32(w)
        d_src = jnp.sqrt((tile_y[:, None] - src_y[None, :]).astype(jnp.float32) ** 2 + (tile_x[:, None] - src_x[None, :]).astype(jnp.float32) ** 2)
        word_i = src_flats >> jnp.int32(5)
        bit_i = (src_flats & jnp.int32(31)).astype(jnp.uint32)
        src_los = ((los_bits[:, word_i] >> bit_i[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
        min_e_dist = jnp.min(jnp.where(e_has_guess[None, :], d_src, jnp.float32(40.0)), axis=1)

        _ec_has_exact_fields = _has_ec and (enemy_cache.t0 is not None)
        if not _fast_2d(params):
            if _ec_has_exact_fields:
                _ec_th_ok = _ec_base_ok & enemy_cache.threat_valid & (~_ec_er_chg)
                _need_th = _pn_act & (~_ec_th_ok)

                def _mk_tc(_):
                    c = _cbi_pn.prepare_threat_ctx(
                        enemy_reach, los_bits, getattr(state, "core_los_bits_closed", None),
                        state.terrain, _is_w_door, tile_y, tile_x, _exact_discover_threat, h, w,
                    )
                    return c[0], c[1], c[2], c[3], c[8], c[9]

                _er_v, _er_qy, _er_qx, _er_m, _t0_ec, _pwl_ec = _pn_gcond(
                    _need_th,
                    _mk_tc,
                    lambda _: (enemy_cache.er_vals, enemy_cache.er_qy, enemy_cache.er_qx, enemy_cache.er_mask, enemy_cache.t0, enemy_cache.pure_wall_los),
                    None,
                )
                _threat_ctx = (
                    _er_v, _er_qy, _er_qx, _er_m,
                    state.terrain, _is_w_door, state.terrain == jnp.uint8(2), state.terrain == jnp.uint8(1),
                    _t0_ec, _pwl_ec,
                )
                _ec_th_val_out = jnp.where(_pn_act, jnp.bool_(True), enemy_cache.threat_valid)
                _ec_t0_out = jnp.where(_pn_act, _t0_ec, enemy_cache.t0)
                _ec_erv_out = jnp.where(_pn_act, _er_v, enemy_cache.er_vals)
                _ec_erqy_out = jnp.where(_pn_act, _er_qy, enemy_cache.er_qy)
                _ec_erqx_out = jnp.where(_pn_act, _er_qx, enemy_cache.er_qx)
                _ec_erm_out = jnp.where(_pn_act, _er_m, enemy_cache.er_mask)
                _ec_pwl_out = jnp.where(_pn_act, _pwl_ec, enemy_cache.pure_wall_los)

                _ep_i32 = e_pos_raw.astype(jnp.int32)
                _ef_i32 = state.unit_facing[enemy_ids].astype(jnp.int32)
                _fov_slot_ok = (
                    _ec_base_ok
                    & enemy_cache.e_fov_valid
                    & (_ep_i32[:, 0] == enemy_cache.e_fov_pos[:, 0])
                    & (_ep_i32[:, 1] == enemy_cache.e_fov_pos[:, 1])
                    & (_ef_i32 == enemy_cache.e_fov_fac)
                )
                _need_fov_pn = _pn_act & e_alive_raw & (~_fov_slot_ok)
                _new_fov_pn = _pn_gcond(
                    jnp.any(_need_fov_pn),
                    lambda _: _cbi_pn.cpp_enemies_fov_masks(_ep_i32, _ef_i32, _need_fov_pn, state.terrain, h, w),
                    lambda _: enemy_cache.e_fov_all,
                    None,
                )
                e_fov_all = jnp.where(_need_fov_pn[:, None], _new_fov_pn, enemy_cache.e_fov_all)
                _ec_fov_all_out = jnp.where(_pn_act, e_fov_all, enemy_cache.e_fov_all)
                _ec_fov_val_out = jnp.where(_pn_act, _fov_slot_ok | _need_fov_pn, enemy_cache.e_fov_valid)
                _ec_fov_pos_out = jnp.where(_pn_act, jnp.where(_need_fov_pn[:, None], _ep_i32, enemy_cache.e_fov_pos), enemy_cache.e_fov_pos)
                _ec_fov_fac_out = jnp.where(_pn_act, jnp.where(_need_fov_pn, _ef_i32, enemy_cache.e_fov_fac), enemy_cache.e_fov_fac)

                from jaxcom.bots.pallas_brutal_full import (
                    pallas_brutal_full_enabled as _pbf_hts_on,
                    pallas_enemy_tile_sight as _pbf_enemy_hts,
                )
                if _pbf_hts_on():
                    _has_dh_pn = jnp.any((state.terrain == jnp.uint8(1)) | (state.terrain == jnp.uint8(3)))
                    _hts_slot_ok = _ec_base_ok & enemy_cache.src_hts_valid & (e_guess_flat == enemy_cache.src_hts_guess)
                    _need_hts_pn = _pn_act & _has_dh_pn & e_has_guess & (~_hts_slot_ok)
                    _new_hts_pn = _pn_gcond(
                        jnp.any(_need_hts_pn),
                        lambda _: _pbf_enemy_hts(e_guess_flat, _need_hts_pn, state.terrain, _is_w_door, h, w),
                        lambda _: enemy_cache.src_hts_ok,
                        None,
                    )
                    _hts_merged = jnp.where(_need_hts_pn[None, :], _new_hts_pn, enemy_cache.src_hts_ok)
                    _src_hts_pn = jnp.where(_has_dh_pn, _hts_merged, src_los)
                    _ec_hts_ok_out = jnp.where(_pn_act, _hts_merged, enemy_cache.src_hts_ok)
                    _ec_hts_val_out = jnp.where(_pn_act, _hts_slot_ok | _need_hts_pn, enemy_cache.src_hts_valid)
                    _ec_hts_gf_out = jnp.where(_pn_act, jnp.where(_need_hts_pn, e_guess_flat, enemy_cache.src_hts_guess), enemy_cache.src_hts_guess)
                else:
                    _src_hts_pn = None
                    _ec_hts_ok_out = enemy_cache.src_hts_ok
                    _ec_hts_val_out = enemy_cache.src_hts_valid
                    _ec_hts_gf_out = enemy_cache.src_hts_guess
            else:
                _threat_ctx = _cbi_pn.prepare_threat_ctx(
                    enemy_reach, los_bits, getattr(state, "core_los_bits_closed", None),
                    state.terrain, _is_w_door, tile_y, tile_x, _exact_discover_threat, h, w,
                )
                e_fov_all = _cbi_pn.cpp_enemies_fov_masks(
                    e_pos_raw.astype(jnp.int32), state.unit_facing[enemy_ids].astype(jnp.int32),
                    e_alive_raw & _pn_act, state.terrain, h, w,
                )
                _src_hts_pn = None

        if _has_ec:
            _ec_upd_kw = dict(
                valid=jnp.where(_pn_act, jnp.bool_(True), enemy_cache.valid),
                team=jnp.where(_pn_act, team.astype(jnp.int8), enemy_cache.team),
                turn_count=jnp.where(_pn_act, state.turn_count.astype(jnp.int16), enemy_cache.turn_count),
                terrain_snap=jnp.where(_pn_act, state.terrain, enemy_cache.terrain_snap),
                e_reach_all=_ec_er_all_out,
                e_reach_guess_flat=_ec_er_gf_out,
                e_reach_active=_ec_er_act_out,
                e_reach_max_tu=_ec_er_mtu_out,
                enemy_reach=_ec_er_sum_out,
            )
            if (not _fast_2d(params)) and _ec_has_exact_fields:
                _ec_upd_kw.update(
                    threat_valid=_ec_th_val_out,
                    t0=_ec_t0_out,
                    er_vals=_ec_erv_out,
                    er_qy=_ec_erqy_out,
                    er_qx=_ec_erqx_out,
                    er_mask=_ec_erm_out,
                    pure_wall_los=_ec_pwl_out,
                    e_fov_all=_ec_fov_all_out,
                    e_fov_valid=_ec_fov_val_out,
                    e_fov_pos=_ec_fov_pos_out,
                    e_fov_fac=_ec_fov_fac_out,
                    src_hts_ok=_ec_hts_ok_out,
                    src_hts_valid=_ec_hts_val_out,
                    src_hts_guess=_ec_hts_gf_out,
                )
            enemy_cache_out = enemy_cache.replace(**_ec_upd_kw)

        turn_now = (state.turn_count + jnp.int32(1)).astype(jnp.int16)
        lexp_pn = mem.last_explored_turn[team]
        staleness = jnp.maximum(jnp.int32(0), turn_now.astype(jnp.int32) - lexp_pn.astype(jnp.int32)).astype(jnp.float32)

        turn_cache = {
            "d_cl": _d_cl,
            "is_w_door": _is_w_door,
            "tile_adj_door": tile_adj_door,
            "enemy_reach": enemy_reach,
            "d_src": d_src,
            "src_los": src_los,
            "min_e_dist": min_e_dist,
            "staleness": staleness,
        }
        if not _fast_2d(params):
            turn_cache["threat_ctx"] = _threat_ctx
            turn_cache["e_fov_all"] = e_fov_all
            if _src_hts_pn is not None:
                turn_cache["src_hts_ok"] = _src_hts_pn
        if _fast_scout_topk(params) and (not _use_st_pn):
            _st_bits_pn = _pack_bool_to_words(lexp_pn < turn_now, h, w)
            turn_cache["vis_stale"] = jnp.sum(jax.lax.population_count(los_bits & _st_bits_pn[None, :]), axis=1).astype(jnp.float32)

    return turn_cache, enemy_cache_out


def _plan_next(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    mask: jnp.ndarray | None,
    lane_active: jnp.ndarray | None = None,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    enemy_cache: BrutalEnemyCache | None = None,
):
    """Select active unit and run `brutalThink`, looping over units that finish in place."""
    _la = jnp.bool_(True) if lane_active is None else jnp.asarray(lane_active, dtype=jnp.bool_)
    mem = _norm_tt(mem).replace(plan_throw_tile=jnp.int32(-1))
    n = env.units_per_team
    k_per_u = env.actions_per_unit
    team = state.active_team
    ally_ids, enemy_ids = env._get_slot_maps(state, params, team)

    a_alive = state.unit_alive[ally_ids] & (~state.done)
    a_frozen = state.unit_panicked[ally_ids] if params.enable_morale else jnp.zeros((n,), dtype=jnp.bool_)
    _lazy_row_mask = mask is None
    if _lazy_row_mask:
        # Exact O(1) has_any_act in Core C++ rules (turn/stay/any action requires >= 1 TU)
        has_any_act = a_alive & (state.unit_tu[ally_ids] >= jnp.int32(1))
        if params.core_exact_morale:
            from jaxcom.mechanics import core_morale as _cm_pn
            _p_pend_pn = _cm_pn.pending(state)
            _p_u_pn = state.core_panic_ctl[_cm_pn.UID] % jnp.int32(n)
            has_any_act = jnp.where(_p_pend_pn, jnp.arange(n, dtype=jnp.int32) == _p_u_pn, has_any_act)
    else:
        u_masks = mask[: n * k_per_u].reshape(n, k_per_u)
        has_any_act = jnp.any(u_masks, axis=1)

    _has_ec = enemy_cache is not None
    _pn_act = _la & (~state.done) & jnp.any(a_alive & (~a_frozen) & (~mem.unit_done[team]) & has_any_act)
    turn_cache, enemy_cache_out = _build_plan_turn_cache(
        env, state, params, mem, team, enemy_ids, _pn_act,
        static_tables=static_tables, map_id=map_id, enemy_cache=enemy_cache,
    )

    sel_ctx0 = (
        jnp.zeros((n,), dtype=jnp.bool_),
        jnp.zeros((n,), dtype=jnp.float32),
        jnp.zeros((n,), dtype=jnp.bool_),
        jnp.zeros((n,), dtype=jnp.float32),
    )

    def _cond(carry):
        act, m, found, iters, _, _ = carry
        return _la & (~found) & (iters < jnp.int32(n)) & (~state.done)

    def _body(carry):
        act, m, found, iters, sel_ready, sel_ctx = carry
        iter_act = _la & (~found) & (iters < jnp.int32(n)) & (~state.done)
        elig = iter_act & a_alive & (~a_frozen) & (~m.unit_done[team]) & has_any_act
        any_elig = iter_act & jnp.any(elig)

        def _pick_and_plan(_):
            from jaxcom.mechanics.batching import gwhen as _bf_gwhen_p
            # Keep active_u if still eligible, else select by Xilmi unit ordering (cached across _plan_next iters!)
            cur_ok = (m.active_u >= jnp.int8(0)) & elig[jnp.clip(m.active_u.astype(jnp.int32), 0, n - 1)]
            need_sel = any_elig & (~cur_ok)
            need_pre = need_sel & (~sel_ready)
            sel_ctx_n = _bf_gwhen_p(
                need_pre,
                lambda _: _precompute_select_unit_ctx(
                    env, state, params, m, team, ally_ids, elig & need_pre,
                    static_tables=static_tables, map_id=map_id,
                ),
                sel_ctx,
            )
            sel_ready_n = sel_ready | need_pre
            u_sel = jnp.where(need_sel, _select_next_unit_from_ctx(elig, sel_ctx_n), m.active_u)
            if _lazy_row_mask:
                u_mask_sel = env.get_action_mask(state, params, _row_of=u_sel)
                if params.core_exact_morale:
                    from jaxcom.mechanics import core_morale as _cm_row
                    _pp_r = _cm_row.pending(state)
                    _pu_r = state.core_panic_ctl[_cm_row.UID] % jnp.int32(n)
                    _pl_r = state.core_panic_ctl[_cm_row.ACT]
                    u_mask_sel = jnp.where(
                        _pp_r,
                        (u_sel.astype(jnp.int32) == _pu_r) & (jnp.arange(k_per_u, dtype=jnp.int32) == _pl_r),
                        u_mask_sel,
                    )
            else:
                u_mask_sel = None
            a_u, m_u, u_done = _plan_single_unit(
                env, state, params, m, team, u_sel, mask, ally_ids, enemy_ids,
                lane_active=any_elig, turn_cache=turn_cache,
                static_tables=static_tables, map_id=map_id, u_mask_override=u_mask_sel,
            )
            return a_u, m_u, ~u_done, iters + jnp.int32(1), sel_ready_n, sel_ctx_n

        def _all_done(_):
            m_end = m.replace(
                plan_active=jnp.bool_(True),
                plan_next_action=jnp.int32(env.end_turn_action),
                plan_len=jnp.int8(0),
                plan_idx=jnp.int8(0),
                active_u=jnp.int8(-1),
            )
            return jnp.int32(env.end_turn_action), m_end, jnp.bool_(True), iters + jnp.int32(1), sel_ready, sel_ctx

        from jaxcom.mechanics.batching import gcond as _bf_gcond_e
        return _bf_gcond_e(any_elig, _pick_and_plan, _all_done, None)

    act0 = jnp.int32(env.end_turn_action)
    act, mem_out, _, _, _, _ = jax.lax.while_loop(
        _cond, _body, (act0, mem, jnp.bool_(False), jnp.int32(0), jnp.bool_(False), sel_ctx0)
    )
    if _has_ec:
        return act, mem_out, enemy_cache_out
    return act, mem_out


def _norm_tt(mem: BrutalMem) -> BrutalMem:
    """plan_throw_tile None (memory pickled before the field existed) -> int32 -1."""
    return mem.replace(plan_throw_tile=jnp.int32(-1)) if mem.plan_throw_tile is None else mem


def _reset_turn_state(mem: BrutalMem, team: jnp.ndarray, turn_count: jnp.ndarray) -> BrutalMem:
    """Reset per-turn flags when `active_team` or `turn_count` changes."""
    n = mem.unit_done.shape[1]
    return mem.replace(
        unit_done=mem.unit_done.at[team].set(jnp.zeros((n,), dtype=jnp.bool_)),
        allowed_attack=mem.allowed_attack.at[team].set(jnp.ones((n,), dtype=jnp.bool_)),
        hide_tu_reserve=mem.hide_tu_reserve.at[team].set(jnp.full((n,), jnp.int16(-1), dtype=jnp.int16)),
        tu_at_reserve=mem.tu_at_reserve.at[team].set(jnp.full((n,), jnp.int16(-1), dtype=jnp.int16)),
        contact=mem.contact.at[team].set(jnp.zeros((n,), dtype=jnp.bool_)),
        active_u=jnp.int8(-1),
        plan_active=jnp.bool_(False),
        plan_len=jnp.int8(0),
        plan_idx=jnp.int8(0),
        turn_seen=turn_count.astype(jnp.int16),
        team_seen=team.astype(jnp.int8),
    )


def init_mem(env, params: EnvParams, state: EnvState) -> BrutalMem:
    """Initialize `BrutalMem` at `env.reset()`."""
    h, w = env.height, env.width
    n = env.units_per_team
    n_tiles = h * w
    mem = BrutalMem(
        last_seen_flat=jnp.full((2, n), jnp.int32(-1), dtype=jnp.int32),
        turns_since_seen=jnp.full((2, n), jnp.int16(255 if params.core_brutal_cpp_info else 0), dtype=jnp.int16),  # BattleUnit.cpp:76: 255
        last_explored_turn=jnp.zeros((2, n_tiles), dtype=jnp.int16),
        unit_done=jnp.zeros((2, n), dtype=jnp.bool_),
        allowed_attack=jnp.ones((2, n), dtype=jnp.bool_),
        hide_tu_reserve=jnp.full((2, n), jnp.int16(-1), dtype=jnp.int16),
        tu_at_reserve=jnp.full((2, n), jnp.int16(-1), dtype=jnp.int16),
        contact=jnp.zeros((2, n), dtype=jnp.bool_),
        active_u=jnp.int8(-1),
        plan_active=jnp.bool_(False),
        plan_next_action=jnp.int32(env.end_turn_action),
        plan_expected_pos=jnp.zeros((2,), dtype=jnp.int32),
        plan_expected_tu=jnp.int32(-1),
        plan_dirs=jnp.full((_MAX_PLAN_STEPS,), jnp.int8(-1), dtype=jnp.int8),
        plan_len=jnp.int8(0),
        plan_idx=jnp.int8(0),
        plan_final_facing=jnp.int8(-1),
        plan_end_after=jnp.bool_(False),
        plan_allow_attack_after=jnp.bool_(False),
        plan_hide_reserve=jnp.int16(-1),
        turn_seen=state.turn_count.astype(jnp.int16),
        team_seen=state.active_team.astype(jnp.int8),
        prev_vis_enemy_mask=jnp.zeros((2, n), dtype=jnp.bool_),
        plan_throw_tile=jnp.int32(-1),
    )
    # Initialize Fog-legal visibility & initial spawn guesses for both teams
    mem = _update_tracking(env, state, params, mem, jnp.int32(0), jnp.bool_(False))
    mem = _update_tracking(env, state, params, mem, jnp.int32(1), jnp.bool_(False))
    ls0 = _init_guess_slots(state.terrain, mem.last_seen_flat[0], mem.last_explored_turn[0], jnp.int32(0), h, w)
    ls1 = _init_guess_slots(state.terrain, mem.last_seen_flat[1], mem.last_explored_turn[1], jnp.int32(1), h, w)
    mem = mem.replace(last_seen_flat=jnp.stack([ls0, ls1], axis=0))
    return mem


def post_step(
    env,
    params: EnvParams,
    prev_state: EnvState,
    mem: BrutalMem,
    action: jnp.ndarray,
    next_state: EnvState,
    enemy_cache: BrutalEnemyCache | None = None,
    active_lane: jnp.ndarray | bool = True,
):
    """Update `BrutalMem` after `env.step` and advance or replan the cached walk plan."""
    _has_ec = enemy_cache is not None
    mem = _norm_tt(mem)
    team = next_state.active_team
    turn_inc = next_state.turn_count > prev_state.turn_count
    team_switched = (team.astype(jnp.int8) != mem.team_seen) | turn_inc

    # Detect if a NEW enemy became visible for `team` (interrupts walk plan, matching UnitWalkBState)
    prev_vis_e = mem.prev_vis_enemy_mask[team]
    mem = _update_tracking(env, next_state, params, mem, team, turn_inc)
    new_vis_e = mem.prev_vis_enemy_mask[team]
    spotted_new_enemy = jnp.any(new_vis_e & (~prev_vis_e))
    # --- HOOK cpp_info begin (TileEngine.cpp:1456: the waiting side also resets the counter of every unit it sees) ---
    if params.core_brutal_cpp_info:
        opp = jnp.int32(1) - team
        own_ids, _ = env._get_slot_maps(next_state, params, team)
        own_flat = next_state.unit_pos[own_ids][:, 0].astype(jnp.int32) * jnp.int32(env.width) + next_state.unit_pos[own_ids][:, 1].astype(jnp.int32)
        own_seen = next_state.unit_alive[own_ids] & _get_team_vis_mask(env, next_state, params, opp)[own_flat]
        mem = mem.replace(turns_since_seen=mem.turns_since_seen.at[opp].set(jnp.where(own_seen, jnp.int16(0), mem.turns_since_seen[opp])))
    # --- HOOK cpp_info end ---

    # Reset per-turn state on team/turn change
    mem = jax.lax.cond(
        team_switched,
        lambda m: _reset_turn_state(m, team, next_state.turn_count),
        lambda m: m,
        mem,
    )

    # Check if we should plan for `team` (respects `core_brutal_full_teams` bitmask)
    team_enabled = ((jnp.int32(params.core_brutal_full_teams) >> team) & jnp.int32(1)) != jnp.int32(0)
    ps_act = jnp.asarray(active_lane, dtype=jnp.bool_) & team_enabled & (~next_state.done)

    def _advance_or_replan(m: BrutalMem) -> BrutalMem:
        ally_ids, _ = env._get_slot_maps(next_state, params, team)
        k_per_u = env.actions_per_unit
        u = jnp.clip(m.active_u.astype(jnp.int32), 0, env.units_per_team - 1)
        uid = ally_ids[u]
        cur_pos = next_state.unit_pos[uid]
        cur_tu = next_state.unit_tu[uid]
        cur_facing = next_state.unit_facing[uid]
        u_alive_ok = (m.active_u >= jnp.int8(0)) & next_state.unit_alive[uid] & (~next_state.done)
        if params.enable_morale:
            u_alive_ok = u_alive_ok & (~next_state.unit_panicked[uid])

        # Did we just execute a step from our cached multi-step walk plan?
        was_walk = m.plan_active & (m.plan_len > jnp.int8(0)) & (action == m.plan_next_action) & (~team_switched) & (~spotted_new_enemy) & u_alive_ok
        # Walking into a closed door opens it in place (unit stays): repeat the same step to walk through.
        cur_dir = jnp.clip(m.plan_dirs[jnp.clip(m.plan_idx.astype(jnp.int32), 0, _MAX_PLAN_STEPS - 1)].astype(jnp.int32), 0, 7)
        ty = jnp.clip(m.plan_expected_pos[0] + jnp.asarray(_DIR_DY_NP)[cur_dir], 0, env.height - 1)
        tx = jnp.clip(m.plan_expected_pos[1] + jnp.asarray(_DIR_DX_NP)[cur_dir], 0, env.width - 1)
        opened_door = (
            jnp.all(cur_pos == m.plan_expected_pos)
            & (prev_state.terrain[ty, tx] == jnp.uint8(TILE_DOOR_CLOSED))
            & (next_state.terrain[ty, tx] != jnp.uint8(TILE_DOOR_CLOSED))
        )
        next_idx = jnp.where(opened_door, m.plan_idx, m.plan_idx + jnp.int8(1))
        more_walk_steps = was_walk & (next_idx < m.plan_len)

        # Fast O(1) path continuation: check if next direction is legal without full 3D LOF mask!
        next_dir = jnp.clip(m.plan_dirs[jnp.clip(next_idx.astype(jnp.int32), 0, _MAX_PLAN_STEPS - 1)].astype(jnp.int32), 0, 7)
        next_walk_act = u * jnp.int32(k_per_u) + next_dir
        if params.core_mode:
            moves_u, _, _, _ = _fast_core_basic_mask_u(env, next_state, params, ally_ids, u)
            walk_still_ok = more_walk_steps & moves_u[next_dir]
        else:
            u_row = env.get_action_mask(next_state, params, _row_of=u)
            walk_still_ok = more_walk_steps & u_row[next_dir]
        replan_act = ps_act & (~walk_still_ok)

        def _continue_walk(m_in: BrutalMem) -> BrutalMem:
            return m_in.replace(
                plan_active=jnp.bool_(True),
                plan_next_action=next_walk_act,
                plan_expected_pos=cur_pos,
                plan_expected_tu=cur_tu,
                plan_idx=next_idx,
            )

        def _replan(m_in: BrutalMem) -> BrutalMem:
            # If we just completed a walk plan (arrived at travel_target), apply arrival flags
            arrived = was_walk & (next_idx >= m_in.plan_len)
            m_in = jax.lax.cond(
                arrived,
                lambda mm: mm.replace(
                    allowed_attack=mm.allowed_attack.at[team, u].set(mm.allowed_attack[team, u] | mm.plan_allow_attack_after),
                    hide_tu_reserve=mm.hide_tu_reserve.at[team, u].set(
                        jnp.where(mm.plan_allow_attack_after, mm.plan_hide_reserve, mm.hide_tu_reserve[team, u])
                    ),
                    tu_at_reserve=mm.tu_at_reserve.at[team, u].set(
                        jnp.where(mm.plan_allow_attack_after, jnp.int16(-1), mm.tu_at_reserve[team, u])
                    ),
                    unit_done=mm.unit_done.at[team, u].set(mm.unit_done[team, u] | (mm.plan_end_after & (~spotted_new_enemy))),
                ),
                lambda mm: mm,
                m_in,
            )
            # STAY (BA_WALK to myPos -> BattlescapeGame.cpp:452 setWantToEndTurn(true)): the unit is finished, keeps its TU
            if params.core_brutal_cpp_info and getattr(env, "enable_cpp_actions", False):
                was_stay = (action != jnp.int32(env.end_turn_action)) & ((action % jnp.int32(k_per_u)) == jnp.int32(env.cpp_stay_slot)) & (~team_switched) & u_alive_ok
                m_in = jax.lax.cond(
                    was_stay,
                    lambda mm: mm.replace(unit_done=mm.unit_done.at[team, u].set(jnp.bool_(True)), active_u=jnp.int8(-1)),
                    lambda mm: mm,
                    m_in,
                )
            # If we spotted a new enemy mid-walk, allow Phase 1 attack immediately!
            m_in = jax.lax.cond(
                spotted_new_enemy & u_alive_ok,
                lambda mm: mm.replace(
                    allowed_attack=mm.allowed_attack.at[team, u].set(jnp.bool_(True)),
                    contact=mm.contact.at[team, u].set(jnp.bool_(True)),
                ),
                lambda mm: mm,
                m_in,
            )
            # If current unit finished or died, clear active_u
            m_in = m_in.replace(plan_active=jnp.bool_(False), plan_len=jnp.int8(0), plan_idx=jnp.int8(0))
            full_mask = env.get_action_mask(next_state, params)
            if _has_ec:
                _, m_planned, ec_out = _plan_next(
                    env, next_state, params, m_in, full_mask, lane_active=replan_act, enemy_cache=enemy_cache
                )
                return m_planned, ec_out
            _, m_planned = _plan_next(env, next_state, params, m_in, full_mask, lane_active=replan_act)
            return m_planned

        from jaxcom.mechanics.batching import gcond as _bf_gcond_ps
        if _has_ec:
            return _bf_gcond_ps(replan_act, _replan, lambda m_in: (_continue_walk(m_in), enemy_cache), m)
        return _bf_gcond_ps(replan_act, _replan, _continue_walk, m)

    from jaxcom.mechanics.batching import gcond as _bf_gcond_top
    if _has_ec:
        return _bf_gcond_top(
            ps_act,
            _advance_or_replan,
            lambda m: (m.replace(plan_active=jnp.bool_(False)), enemy_cache),
            mem,
        )
    return _bf_gcond_top(
        ps_act,
        _advance_or_replan,
        lambda m: m.replace(plan_active=jnp.bool_(False)),
        mem,
    )


def full_brutal_action(
    env,
    state: EnvState,
    params: EnvParams,
    action_mask: jnp.ndarray | None = None,
    return_throw_tile: bool = False,
    enemy_cache: BrutalEnemyCache | None = None,
    active_lane: jnp.ndarray | bool = True,
):
    """Return one atomic legal action for `state.active_team` using Xilmi `brutalThink`.

    return_throw_tile: return (action, throw_tile) instead; throw_tile is the flat target tile (y*W+x) of a
    brutalGrenadeAction HE throw (an empty tile near the slot's enemy), else -1. Pass it to
    env.step(..., throw_tile=...) so the throw lands where C++ aims it (the RL action space has no such action).

    Uses the O(1) cached plan in `state.core_ai_mem` when valid (position, TU, team, and legality match);
    otherwise plans on the fly (e.g. first step after reset or mutated test states).
    """
    mem: BrutalMem = _norm_tt(state.core_ai_mem)
    team = state.active_team
    ally_ids, _ = env._get_slot_maps(state, params, team)

    # Validate cached plan hit (O(1) fast path: check 1-unit row mask when action_mask is None!)
    u = jnp.clip(mem.active_u.astype(jnp.int32), 0, env.units_per_team - 1)
    uid = ally_ids[u]
    pos_ok = jnp.all(state.unit_pos[uid] == mem.plan_expected_pos)
    tu_ok = state.unit_tu[uid] == mem.plan_expected_tu
    is_end = mem.plan_next_action == jnp.int32(env.end_turn_action)
    act_idx = jnp.clip(mem.plan_next_action, 0, env.num_actions - 1)
    if action_mask is not None:
        act_legal = action_mask[act_idx]
    elif params.core_mode:
        from jaxcom.mechanics.batching import gcond as _bf_gcond_al
        k_per_u = env.actions_per_unit
        act_u = jnp.clip(act_idx // jnp.int32(k_per_u), 0, env.units_per_team - 1)
        act_loc = jnp.clip(act_idx - act_u * jnp.int32(k_per_u), 0, k_per_u - 1)
        is_end_ge = act_idx >= jnp.int32(env.end_turn_action)
        is_stay_loc = jnp.bool_(getattr(env, "enable_cpp_actions", False)) & (act_loc == jnp.int32(getattr(env, "cpp_stay_slot", -1)))
        is_fast_loc = is_end_ge | (act_loc < jnp.int32(11)) | is_stay_loc
        moves_u, turns_u, kneel_u, stay_u = _fast_core_basic_mask_u(env, state, params, ally_ids, act_u)
        fast_legal = jnp.where(
            is_end_ge, jnp.bool_(True),
            jnp.where(
                act_loc < jnp.int32(8), moves_u[jnp.clip(act_loc, 0, 7)],
                jnp.where(
                    act_loc < jnp.int32(10), turns_u[jnp.clip(act_loc - jnp.int32(8), 0, 1)],
                    jnp.where(act_loc == jnp.int32(10), kneel_u, stay_u),
                ),
            ),
        )
        need_slow = mem.plan_active & (~is_fast_loc)
        slow_legal = _bf_gcond_al(
            need_slow,
            lambda _: env.get_action_mask(state, params, _row_of=act_u)[act_loc],
            lambda _: jnp.bool_(False),
            None,
        )
        act_legal = jnp.where(is_fast_loc, fast_legal, slow_legal)
    else:
        k_per_u = env.actions_per_unit
        act_u = jnp.clip(act_idx // jnp.int32(k_per_u), 0, env.units_per_team - 1)
        act_loc = jnp.clip(act_idx - act_u * jnp.int32(k_per_u), 0, k_per_u - 1)
        u_row = env.get_action_mask(state, params, _row_of=act_u)
        act_legal = jnp.where(act_idx >= jnp.int32(env.end_turn_action), jnp.bool_(True), u_row[act_loc])
    cache_hit = (
        mem.plan_active
        & (mem.team_seen == team.astype(jnp.int8))
        & (mem.turn_seen == state.turn_count.astype(jnp.int16))
        & (is_end | ((mem.active_u >= jnp.int8(0)) & pos_ok & tu_ok))
        & act_legal
    )
    miss_act = jnp.asarray(active_lane, dtype=jnp.bool_) & (~cache_hit)

    from jaxcom.mechanics.batching import gcond as _bf_gcond_fa

    def _hit(_):
        return (mem.plan_next_action, mem.plan_throw_tile, enemy_cache) if enemy_cache is not None else (mem.plan_next_action, mem.plan_throw_tile)

    def _miss(_):
        mask = env.get_action_mask(state, params) if action_mask is None else action_mask
        m = _update_tracking(env, state, params, mem, team, jnp.bool_(False))
        if enemy_cache is not None:
            act, m_out, ec_out = _plan_next(env, state, params, m, mask, lane_active=miss_act, enemy_cache=enemy_cache)
            return act, m_out.plan_throw_tile, ec_out
        act, m_out = _plan_next(env, state, params, m, mask, lane_active=miss_act)
        return act, m_out.plan_throw_tile

    res_fa = _bf_gcond_fa(miss_act, _miss, _hit, None)
    if enemy_cache is not None:
        act, tile, ec_fin = res_fa
        return (act, tile, ec_fin) if return_throw_tile else (act, ec_fin)
    act, tile = res_fa
    return (act, tile) if return_throw_tile else act


def post_step_walk_prep(
    env,
    params: EnvParams,
    prev_state: EnvState,
    mem: BrutalMem,
    action: jnp.ndarray,
    next_state: EnvState,
    plan_teams_mask: jnp.ndarray | None = None,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
) -> tuple[BrutalMem, jnp.ndarray]:
    """O(1) first half of `post_step`: updates tracking, handles walk continuations, and flags games needing replan.

    Bit-exact to `post_step` when followed by `post_step_replan_one` on lanes where `need_replan` is True.
    Walking lanes (`~need_replan`) NEVER invoke `env.get_action_mask` or `_plan_next`.
    """
    mem = _norm_tt(mem)
    team = next_state.active_team
    turn_inc = next_state.turn_count > prev_state.turn_count
    team_switched = (team.astype(jnp.int8) != mem.team_seen) | turn_inc

    prev_vis_e = mem.prev_vis_enemy_mask[team]
    mem = _update_tracking(env, next_state, params, mem, team, turn_inc, static_tables=static_tables, map_id=map_id)
    new_vis_e = mem.prev_vis_enemy_mask[team]
    spotted_new_enemy = jnp.any(new_vis_e & (~prev_vis_e))
    if params.core_brutal_cpp_info:
        opp = jnp.int32(1) - team
        own_ids, _ = env._get_slot_maps(next_state, params, team)
        own_flat = next_state.unit_pos[own_ids][:, 0].astype(jnp.int32) * jnp.int32(env.width) + next_state.unit_pos[own_ids][:, 1].astype(jnp.int32)
        own_seen = next_state.unit_alive[own_ids] & _get_team_vis_mask(env, next_state, params, opp)[own_flat]
        mem = mem.replace(turns_since_seen=mem.turns_since_seen.at[opp].set(jnp.where(own_seen, jnp.int16(0), mem.turns_since_seen[opp])))

    mem = jax.lax.cond(
        team_switched,
        lambda m: _reset_turn_state(m, team, next_state.turn_count),
        lambda m: m,
        mem,
    )

    tmask = jnp.int32(params.core_brutal_full_teams) if plan_teams_mask is None else jnp.asarray(plan_teams_mask, dtype=jnp.int32)
    team_enabled = ((tmask >> team) & jnp.int32(1)) != jnp.int32(0)
    ps_act = team_enabled & (~next_state.done)

    def _active_prep(m: BrutalMem) -> tuple[BrutalMem, jnp.ndarray]:
        ally_ids, _ = env._get_slot_maps(next_state, params, team)
        k_per_u = env.actions_per_unit
        u = jnp.clip(m.active_u.astype(jnp.int32), 0, env.units_per_team - 1)
        uid = ally_ids[u]
        cur_pos = next_state.unit_pos[uid]
        cur_tu = next_state.unit_tu[uid]
        u_alive_ok = (m.active_u >= jnp.int8(0)) & next_state.unit_alive[uid] & (~next_state.done)
        if params.enable_morale:
            u_alive_ok = u_alive_ok & (~next_state.unit_panicked[uid])

        was_walk = m.plan_active & (m.plan_len > jnp.int8(0)) & (action == m.plan_next_action) & (~team_switched) & (~spotted_new_enemy) & u_alive_ok
        cur_dir = jnp.clip(m.plan_dirs[jnp.clip(m.plan_idx.astype(jnp.int32), 0, _MAX_PLAN_STEPS - 1)].astype(jnp.int32), 0, 7)
        ty = jnp.clip(m.plan_expected_pos[0] + jnp.asarray(_DIR_DY_NP)[cur_dir], 0, env.height - 1)
        tx = jnp.clip(m.plan_expected_pos[1] + jnp.asarray(_DIR_DX_NP)[cur_dir], 0, env.width - 1)
        opened_door = (
            jnp.all(cur_pos == m.plan_expected_pos)
            & (prev_state.terrain[ty, tx] == jnp.uint8(TILE_DOOR_CLOSED))
            & (next_state.terrain[ty, tx] != jnp.uint8(TILE_DOOR_CLOSED))
        )
        next_idx = jnp.where(opened_door, m.plan_idx, m.plan_idx + jnp.int8(1))
        more_walk_steps = was_walk & (next_idx < m.plan_len)

        next_dir = jnp.clip(m.plan_dirs[jnp.clip(next_idx.astype(jnp.int32), 0, _MAX_PLAN_STEPS - 1)].astype(jnp.int32), 0, 7)
        next_walk_act = u * jnp.int32(k_per_u) + next_dir
        if params.core_mode:
            moves_u, _, _, _ = _fast_core_basic_mask_u(env, next_state, params, ally_ids, u)
            walk_still_ok = more_walk_steps & moves_u[next_dir]
        else:
            u_row = env.get_action_mask(next_state, params, _row_of=u)
            walk_still_ok = more_walk_steps & u_row[next_dir]
        need_replan = ps_act & (~walk_still_ok)

        def _cont(m_in: BrutalMem) -> BrutalMem:
            return m_in.replace(
                plan_active=jnp.bool_(True),
                plan_next_action=next_walk_act,
                plan_expected_pos=cur_pos,
                plan_expected_tu=cur_tu,
                plan_idx=next_idx,
            )

        def _prep_replan(m_in: BrutalMem) -> BrutalMem:
            arrived = was_walk & (next_idx >= m_in.plan_len)
            m_in = jax.lax.cond(
                arrived,
                lambda mm: mm.replace(
                    allowed_attack=mm.allowed_attack.at[team, u].set(mm.allowed_attack[team, u] | mm.plan_allow_attack_after),
                    hide_tu_reserve=mm.hide_tu_reserve.at[team, u].set(
                        jnp.where(mm.plan_allow_attack_after, mm.plan_hide_reserve, mm.hide_tu_reserve[team, u])
                    ),
                    tu_at_reserve=mm.tu_at_reserve.at[team, u].set(
                        jnp.where(mm.plan_allow_attack_after, jnp.int16(-1), mm.tu_at_reserve[team, u])
                    ),
                    unit_done=mm.unit_done.at[team, u].set(mm.unit_done[team, u] | (mm.plan_end_after & (~spotted_new_enemy))),
                ),
                lambda mm: mm,
                m_in,
            )
            if params.core_brutal_cpp_info and getattr(env, "enable_cpp_actions", False):
                was_stay = (action != jnp.int32(env.end_turn_action)) & ((action % jnp.int32(k_per_u)) == jnp.int32(env.cpp_stay_slot)) & (~team_switched) & u_alive_ok
                m_in = jax.lax.cond(
                    was_stay,
                    lambda mm: mm.replace(unit_done=mm.unit_done.at[team, u].set(jnp.bool_(True)), active_u=jnp.int8(-1)),
                    lambda mm: mm,
                    m_in,
                )
            m_in = jax.lax.cond(
                spotted_new_enemy & u_alive_ok,
                lambda mm: mm.replace(
                    allowed_attack=mm.allowed_attack.at[team, u].set(jnp.bool_(True)),
                    contact=mm.contact.at[team, u].set(jnp.bool_(True)),
                ),
                lambda mm: mm,
                m_in,
            )
            return m_in.replace(plan_active=jnp.bool_(False), plan_len=jnp.int8(0), plan_idx=jnp.int8(0))

        m_out = jax.lax.cond(need_replan, _prep_replan, _cont, m)
        return m_out, need_replan

    return jax.lax.cond(
        ps_act,
        _active_prep,
        lambda m: (m.replace(plan_active=jnp.bool_(False)), jnp.bool_(False)),
        mem,
    )


def post_step_replan_one(
    env,
    params: EnvParams,
    next_state: EnvState,
    mem_in: BrutalMem,
    lane_active: jnp.ndarray | None = None,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    enemy_cache: BrutalEnemyCache | None = None,
):
    """Second half of `post_step`: run `get_action_mask` + `_plan_next` ONLY on compacted replanning lanes."""
    _can_lazy = bool(
        params.core_mode
        and params.core_cpp_rules
        and getattr(env, "enable_cpp_actions", False)
        and params.enable_free_walk_turn
    )
    full_mask = None if _can_lazy else env.get_action_mask(next_state, params)
    if enemy_cache is not None:
        _, m_planned, ec_out = _plan_next(
            env, next_state, params, mem_in, full_mask,
            lane_active=lane_active, static_tables=static_tables, map_id=map_id, enemy_cache=enemy_cache,
        )
        return m_planned, ec_out
    _, m_planned = _plan_next(
        env, next_state, params, mem_in, full_mask,
        lane_active=lane_active, static_tables=static_tables, map_id=map_id,
    )
    return m_planned


def _plan_next_one_step(
    env,
    state: EnvState,
    params: EnvParams,
    mem: BrutalMem,
    mask: jnp.ndarray | None,
    lane_active: jnp.ndarray,
    rethink_u: jnp.ndarray,
    iters_done: jnp.ndarray,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    enemy_cache: BrutalEnemyCache | None = None,
):
    """Plan C v2 Opt 3: Execute EXACTLY ONE step of `_plan_next` + `_plan_single_unit` (ZERO inner while_loops!).

    Hoisting the outer `while_loop(8)` and inner `while_loop(2)` rethink out of `vmap` allows the
    caller (`step_brutal_compacted`) to run Pass 0 on `k_plan` lanes and re-compact only the
    ~2-5% of unfinished/rethink games into a tiny `k_tail=32` chunk! 100% bit-exact to `_plan_next`.
    """
    from jaxcom.mechanics.batching import gcond as _o3_gcond, gwhen as _o3_gwhen

    _la = jnp.asarray(lane_active, dtype=jnp.bool_)
    mem = _norm_tt(mem).replace(plan_throw_tile=jnp.int32(-1))
    n = env.units_per_team
    k_per_u = env.actions_per_unit
    team = state.active_team
    ally_ids, enemy_ids = env._get_slot_maps(state, params, team)

    iter_act = _la & (iters_done < jnp.int32(n)) & (~state.done)
    a_alive = state.unit_alive[ally_ids] & (~state.done)
    a_frozen = state.unit_panicked[ally_ids] if params.enable_morale else jnp.zeros((n,), dtype=jnp.bool_)
    _lazy_row_mask = mask is None
    if _lazy_row_mask:
        has_any_act = a_alive & (state.unit_tu[ally_ids] >= jnp.int32(1))
        if params.core_exact_morale:
            from jaxcom.mechanics import core_morale as _cm_o3
            _p_pend_o3 = _cm_o3.pending(state)
            _p_u_o3 = state.core_panic_ctl[_cm_o3.UID] % jnp.int32(n)
            has_any_act = jnp.where(_p_pend_o3, jnp.arange(n, dtype=jnp.int32) == _p_u_o3, has_any_act)
    else:
        u_masks = mask[: n * k_per_u].reshape(n, k_per_u)
        has_any_act = jnp.any(u_masks, axis=1)

    is_rethink = iter_act & (rethink_u >= jnp.int8(0))
    elig = iter_act & a_alive & (~a_frozen) & (~mem.unit_done[team]) & has_any_act
    any_elig = iter_act & jnp.any(elig)
    do_plan = iter_act & (is_rethink | any_elig)
    do_end = iter_act & (~is_rethink) & (~any_elig)

    _has_ec = enemy_cache is not None
    turn_cache, enemy_cache_out = _build_plan_turn_cache(
        env, state, params, mem, team, enemy_ids, do_plan,
        static_tables=static_tables, map_id=map_id, enemy_cache=enemy_cache,
    )

    sel_ctx0 = (
        jnp.zeros((n,), dtype=jnp.bool_),
        jnp.zeros((n,), dtype=jnp.float32),
        jnp.zeros((n,), dtype=jnp.bool_),
        jnp.zeros((n,), dtype=jnp.float32),
    )

    def _do_unit_step(_):
        cur_ok = (mem.active_u >= jnp.int8(0)) & elig[jnp.clip(mem.active_u.astype(jnp.int32), 0, n - 1)]
        need_sel = do_plan & (~is_rethink) & (~cur_ok)
        sel_ctx_n = _o3_gwhen(
            need_sel,
            lambda _: _precompute_select_unit_ctx(
                env, state, params, mem, team, ally_ids, elig & need_sel,
                static_tables=static_tables, map_id=map_id,
            ),
            sel_ctx0,
        )
        u_sel = jnp.where(
            is_rethink,
            rethink_u.astype(jnp.int8),
            jnp.where(need_sel, _select_next_unit_from_ctx(elig, sel_ctx_n), mem.active_u),
        )
        # Apply cpp_auto_reload BEFORE computing lazy 1-unit action mask (eliminates duplicate mask eval on reload!)
        state_r = state
        mask_r = mask
        if params.core_brutal_cpp_info and params.enable_reload:
            state_r, _did = cpp_auto_reload(state, params, ally_ids[u_sel], gate=do_plan)
            if not _lazy_row_mask:
                mask_r = _o3_gwhen(_did, lambda _: env.get_action_mask(state_r, params), mask)
        if _lazy_row_mask:
            u_mask_sel = env.get_action_mask(state_r, params, _row_of=u_sel)
            if params.core_exact_morale:
                from jaxcom.mechanics import core_morale as _cm_r3
                _pp_r = _cm_r3.pending(state_r)
                _pu_r = state_r.core_panic_ctl[_cm_r3.UID] % jnp.int32(n)
                _pl_r = state_r.core_panic_ctl[_cm_r3.ACT]
                u_mask_sel = jnp.where(
                    _pp_r,
                    (u_sel.astype(jnp.int32) == _pu_r) & (jnp.arange(k_per_u, dtype=jnp.int32) == _pl_r),
                    u_mask_sel,
                )
        else:
            u_mask_sel = None

        _, m_s, done_s, rethink_s = _plan_single_unit_once(
            env, state_r, params, mem, team, u_sel, mask_r, ally_ids, enemy_ids,
            lane_active=do_plan, turn_cache=turn_cache,
            static_tables=static_tables, map_id=map_id, u_mask_override=u_mask_sel,
        )
        go_rethink = (~is_rethink) & rethink_s
        next_ru = jnp.where(go_rethink, u_sel.astype(jnp.int8), jnp.int8(-1))
        next_it = jnp.where(go_rethink, iters_done, iters_done + jnp.int32(1))
        found_now = (~go_rethink) & (~done_s)
        fin_now = found_now | ((~go_rethink) & (next_it >= jnp.int32(n)))
        return m_s, fin_now, next_ru, next_it

    def _no_unit_step(_):
        m_end = mem.replace(
            plan_active=jnp.where(do_end, jnp.bool_(True), mem.plan_active),
            plan_next_action=jnp.where(do_end, jnp.int32(env.end_turn_action), mem.plan_next_action),
            plan_len=jnp.where(do_end, jnp.int8(0), mem.plan_len),
            plan_idx=jnp.where(do_end, jnp.int8(0), mem.plan_idx),
            active_u=jnp.where(do_end, jnp.int8(-1), mem.active_u),
        )
        next_it = jnp.where(do_end, iters_done + jnp.int32(1), iters_done)
        return m_end, jnp.bool_(True), jnp.int8(-1), next_it

    m_out, fin_out, ru_out, it_out = _o3_gcond(do_plan, _do_unit_step, _no_unit_step, None)
    if _has_ec:
        return m_out, fin_out, ru_out, it_out, enemy_cache_out
    return m_out, fin_out, ru_out, it_out


def post_step_replan_one_step(
    env,
    params: EnvParams,
    next_state: EnvState,
    mem_in: BrutalMem,
    lane_active: jnp.ndarray,
    rethink_u: jnp.ndarray,
    iters_done: jnp.ndarray,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    enemy_cache: BrutalEnemyCache | None = None,
):
    """Single-iteration batched replan step for Opt 3 outer re-compaction."""
    _can_lazy = bool(
        params.core_mode
        and params.core_cpp_rules
        and getattr(env, "enable_cpp_actions", False)
        and params.enable_free_walk_turn
    )
    full_mask = None if _can_lazy else env.get_action_mask(next_state, params)
    return _plan_next_one_step(
        env, next_state, params, mem_in, full_mask,
        lane_active=lane_active, rethink_u=rethink_u, iters_done=iters_done,
        static_tables=static_tables, map_id=map_id, enemy_cache=enemy_cache,
    )


def full_brutal_action_cache_check(
    env,
    state: EnvState,
    params: EnvParams,
    active: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """O(1) cache-hit validation for `full_brutal_action`; returns `(act_cached, tt_cached, cache_hit)`."""
    act_lane = jnp.bool_(True) if active is None else jnp.asarray(active, dtype=jnp.bool_)
    mem: BrutalMem = _norm_tt(state.core_ai_mem)
    team = state.active_team
    ally_ids, _ = env._get_slot_maps(state, params, team)
    u = jnp.clip(mem.active_u.astype(jnp.int32), 0, env.units_per_team - 1)
    uid = ally_ids[u]
    pos_ok = jnp.all(state.unit_pos[uid] == mem.plan_expected_pos)
    tu_ok = state.unit_tu[uid] == mem.plan_expected_tu
    is_end = mem.plan_next_action == jnp.int32(env.end_turn_action)
    act_idx = jnp.clip(mem.plan_next_action, 0, env.num_actions - 1)
    if params.core_mode:
        from jaxcom.mechanics.batching import gcond as _bf_gcond_al
        k_per_u = env.actions_per_unit
        act_u = jnp.clip(act_idx // jnp.int32(k_per_u), 0, env.units_per_team - 1)
        act_loc = jnp.clip(act_idx - act_u * jnp.int32(k_per_u), 0, k_per_u - 1)
        is_end_ge = act_idx >= jnp.int32(env.end_turn_action)
        is_stay_loc = jnp.bool_(getattr(env, "enable_cpp_actions", False)) & (act_loc == jnp.int32(getattr(env, "cpp_stay_slot", -1)))
        is_fast_loc = is_end_ge | (act_loc < jnp.int32(11)) | is_stay_loc
        moves_u, turns_u, kneel_u, stay_u = _fast_core_basic_mask_u(env, state, params, ally_ids, act_u)
        fast_legal = jnp.where(
            is_end_ge, jnp.bool_(True),
            jnp.where(
                act_loc < jnp.int32(8), moves_u[jnp.clip(act_loc, 0, 7)],
                jnp.where(
                    act_loc < jnp.int32(10), turns_u[jnp.clip(act_loc - jnp.int32(8), 0, 1)],
                    jnp.where(act_loc == jnp.int32(10), kneel_u, stay_u),
                ),
            ),
        )
        need_slow = act_lane & mem.plan_active & (~is_fast_loc)
        slow_legal = _bf_gcond_al(
            need_slow,
            lambda _: env.get_action_mask(state, params, _row_of=act_u)[act_loc],
            lambda _: jnp.bool_(False),
            None,
        )
        act_legal = jnp.where(is_fast_loc, fast_legal, slow_legal)
    else:
        k_per_u = env.actions_per_unit
        act_u = jnp.clip(act_idx // jnp.int32(k_per_u), 0, env.units_per_team - 1)
        act_loc = jnp.clip(act_idx - act_u * jnp.int32(k_per_u), 0, k_per_u - 1)
        u_row = env.get_action_mask(state, params, _row_of=act_u)
        act_legal = jnp.where(act_idx >= jnp.int32(env.end_turn_action), jnp.bool_(True), u_row[act_loc])
    cache_hit = (
        mem.plan_active
        & (mem.team_seen == team.astype(jnp.int8))
        & (mem.turn_seen == state.turn_count.astype(jnp.int16))
        & (is_end | ((mem.active_u >= jnp.int8(0)) & pos_ok & tu_ok))
        & act_legal
    )
    return mem.plan_next_action, mem.plan_throw_tile, cache_hit


def full_brutal_action_miss_one(
    env,
    state: EnvState,
    params: EnvParams,
    lane_active: jnp.ndarray | None = None,
    static_tables=None,
    map_id: jnp.ndarray | None = None,
    enemy_cache: BrutalEnemyCache | None = None,
):
    """Slow-path planner for `full_brutal_action` called ONLY on compacted cache-miss lanes."""
    mem: BrutalMem = _norm_tt(state.core_ai_mem)
    team = state.active_team
    _can_lazy = bool(
        params.core_mode
        and params.core_cpp_rules
        and getattr(env, "enable_cpp_actions", False)
        and params.enable_free_walk_turn
    )
    mask = None if _can_lazy else env.get_action_mask(state, params)
    m = _update_tracking(env, state, params, mem, team, jnp.bool_(False), static_tables=static_tables, map_id=map_id)
    if enemy_cache is not None:
        act, m_out, ec_out = _plan_next(
            env, state, params, m, mask,
            lane_active=lane_active, static_tables=static_tables, map_id=map_id, enemy_cache=enemy_cache,
        )
        return act, m_out.plan_throw_tile, ec_out
    act, m_out = _plan_next(
        env, state, params, m, mask,
        lane_active=lane_active, static_tables=static_tables, map_id=map_id,
    )
    return act, m_out.plan_throw_tile
