"""JAX-friendly, table-backed Brutal-OXCE tactical AI for JaxCom-Core.

Designed from the ground up for GPU `vmap` throughput and arbitrary map sizes (20x20 .. 60x60+):
  - ZERO per-step ray marching (uses precomputed `core_los_bits`, `core_tile_info`,
    `core_walk_adj`, `core_static_score`, `core_vis_bits`, `core_explored_bits`, `core_lit_bits`).
  - ZERO full-map `H*W` Bellman-Ford or full-map `discover_threat_grid` ray sweeps:
    each unit evaluates a TU-limited local 7x7 reachable window via a 3-step exact
    `core_walk_adj` Bellman-Ford + vectorized candidate scoring.
  - O(W_words) unexplored frontier scouting via `core_explored_bits` (50 words at 40x40,
    113 words at 60x60) so AI cost is essentially O(1) in map area.
  - ZERO reads of dropped Full-mode state fields (smoke, fire, flares, psi, 2x2, doors,
    civilians, inventory, blaster, C4, edge_walls, elevation, sound cues) — statically
    excluded from the compiled XLA graph.
  - 100% Fog-of-War legal when `omniscient=False` (all unseen enemy fields strictly masked).

Tactical capabilities:
  - Unit classes: Sniper (long sightlines 10..20, kneel +35% acc, Aimed preference, stay back),
    Shotgun (close in <=4, falloff awareness, flank cover), Rifle (balanced mid-range Snap/Aimed/Auto).
  - Ammo & Reload: proactive & empty-mag reload (step to cover first if exposed & TU permits).
  - Simple Morale: shaken units prioritize cover & safety; prioritize finishing weakened targets.
  - Static Night (`core_night`): exact 9-tile dark / 20-tile lit visibility & stealth-from-dark bonus.
  - Directional Armor & Facing: accounts for front/side/rear armor on target, flanks armored foes,
    turns with spare TU to face threats/frontiers without spinning.
  - Reaction Fire Danger: estimates enemy overwatch trigger probability & weapon lethality per tile.
  - HE Grenades: evaluates multi-enemy blast clusters & cover-ignoring kills minus friendly-fire.
  - Difficulty Levels: Normal / Veteran / Superhuman via `params.core_ai_difficulty` or `difficulty=`.
  - Depth/Yellow ready hooks (statically gated on `params.enable_melee` / `enable_medikit` /
    `enable_stamina` / `enable_proximity_mines`, compiling 0 ops when False).
"""

from __future__ import annotations

import functools
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.core_config import (
    CORE_CLASS_RIFLE,
    CORE_CLASS_SNIPER,
    CORE_CLASS_SHOTGUN,
    CORE_DIFFICULTIES,
    CORE_MORALE_FREEZE_THRESH,
    CORE_RELOAD_TU,
    CORE_WPN_FALLOFF_PER_TILE,
    CORE_WPN_FALLOFF_START,
    CORE_WPN_KNEEL_PCT,
    CORE_WPN_MIN_POWER,
    resolve_difficulty_name,
)
from jaxcom.mechanics.combat import (
    MODE_AIMED,
    MODE_AUTO,
    MODE_SNAP,
    SIDE_FRONT,
    SIDE_LEFT,
    SIDE_REAR,
    SIDE_RIGHT,
    compute_hit_probability,
    get_action_tu_cost,
)
from jaxcom.mechanics.explosives import (
    GRENADE_THROW_TU_PCT,
    HE_GRENADE_POWER,
)
from jaxcom.mechanics.core_tables import (
    has_los_bitset,
    n_words,
    test_bit,
    valid_tail_mask_np,
)
from jaxcom.mechanics.los import (
    HUMAN_NIGHT_VISION_DIST,
    MAX_VIEW_DISTANCE_SQR,
    direction_from_delta,
    has_cover_between,
    has_los,
    in_view_sector,
    is_adjacent_to_cover,
)
from jaxcom.mechanics.reaction import reaction_score
from jaxcom.state import (
    EnvParams,
    EnvState,
    TILE_FULL_WALL,
    TILE_OPEN,
)
from jaxcom.mechanics.los import turn_steps

# ---------------------------------------------------------------------------
# Pure-NumPy static lookup tables (zero module-level JAX arrays!)
# ---------------------------------------------------------------------------
_DIR_DY_NP = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)
_DIR_DX_NP = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32)
_STEP_TO_DIR_NP = np.array([7, 0, 1, 6, 0, 2, 5, 4, 3], dtype=np.int32)
_MOVE_TU_8_NP = np.array([4, 6, 4, 6, 4, 6, 4, 6], dtype=np.int32)

# 7x7 local window offsets (-3..+3)
_WIN_R = 3
_WIN_SZ = 2 * _WIN_R + 1  # 7
_WIN_TILES = _WIN_SZ * _WIN_SZ  # 49
_WIN_CENTER = _WIN_R * _WIN_SZ + _WIN_R  # 24
_WIN_DY_NP = np.repeat(np.arange(-_WIN_R, _WIN_R + 1, dtype=np.int32), _WIN_SZ)  # (49,)
_WIN_DX_NP = np.tile(np.arange(-_WIN_R, _WIN_R + 1, dtype=np.int32), _WIN_SZ)    # (49,)
# Indices inside the 49-tile window corresponding to the 8 immediate move directions 0..7
_DIR_TO_WIN_IDX_NP = (_WIN_R + _DIR_DY_NP) * _WIN_SZ + (_WIN_R + _DIR_DX_NP)     # (8,)


@functools.lru_cache(maxsize=16)
def _sector_grid_np(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror-symmetric 8x8 = 64-sector checkpoints covering any HxW map densely.

    Returns:
      sec_y      : float32 (64,)
      sec_x_t0   : float32 (64,) enemy-side-first column order (cols 7..0)
      sec_x_t1   : float32 (64,) exact horizontal mirror of sec_x_t0
      sec_depth  : float32 (64,) forward depth rank (higher = deeper toward enemy half)
    """
    rows = np.array([int(round((r + 0.5) * (h - 1) / 8.0)) for r in range(8)], dtype=np.int32)
    cols = np.array([int(round((c + 0.5) * (w - 1) / 8.0)) for c in range(8)], dtype=np.int32)
    c_ord = cols[::-1]
    sy = np.repeat(rows, 8)
    sx0 = np.tile(c_ord, 8)
    sx1 = (w - 1) - sx0
    depth = np.tile(np.linspace(3.0, 0.0, 8, dtype=np.float32), 8)
    return sy.astype(np.float32), sx0.astype(np.float32), sx1.astype(np.float32), depth


def _expected_hit_side_det(shooter_pos: jnp.ndarray, target_pos: jnp.ndarray, target_facing: jnp.ndarray) -> jnp.ndarray:
    """Deterministic expected hit side (0=front, 1=right, 2=rear, 3=left) matching combat.compute_hit_side."""
    # Incoming direction from target to shooter
    inc_dir = direction_from_delta(shooter_pos[0] - target_pos[0], shooter_pos[1] - target_pos[1])
    rel = (inc_dir - target_facing) % jnp.int32(8)
    # rel in {7,0,1} -> front (0); {2} -> right (1); {3,4,5} -> rear (2); {6} -> left (3)
    return jnp.where(
        (rel == 0) | (rel == 1) | (rel == 7),
        jnp.int32(SIDE_FRONT),
        jnp.where(
            rel == 2,
            jnp.int32(SIDE_RIGHT),
            jnp.where(rel == 6, jnp.int32(SIDE_LEFT), jnp.int32(SIDE_REAR)),
        ),
    )


def _octant_dir(dy: jnp.ndarray, dx: jnp.ndarray) -> jnp.ndarray:
    """Fast O(1) sign-octant direction 0..7 matching core_tables.has_cover_from_table."""
    step_idx = (jnp.sign(dy) + jnp.int32(1)) * jnp.int32(3) + (jnp.sign(dx) + jnp.int32(1))
    return jnp.asarray(_STEP_TO_DIR_NP, dtype=jnp.int32)[step_idx]


def _core_multisource_bfs_i16(
    seed_mask: jnp.ndarray,
    terrain: jnp.ndarray,
    core_walk_adj: jnp.ndarray | None,
    iters: int,
) -> jnp.ndarray:
    """Ultra-fast single-pass int16 multi-source shortest-path field using `core_walk_adj` (1x per side).

    Computes exact Chebyshev/octile shortest-path distance (orth=10, diag=14 in int16) around ALL
    walls, buildings, and doorways simultaneously from every tile in `seed_mask`.
    Runs inside a rolled `lax.fori_loop` (~25 jaxpr eqns total, ~0.2 ms at 40x40 B=4096).
    """
    h, w = terrain.shape
    is_open = terrain == jnp.uint8(TILE_OPEN)
    inf = jnp.int16(20000)
    dist0 = jnp.where(seed_mask & is_open, jnp.int16(0), inf)

    if core_walk_adj is not None:
        # Incoming step bit: entering (y, x) from neighbor (y - dy, x - dx) moving in direction d
        # Because Core terrain is symmetric (undirected open tiles + symmetric diag_clip),
        # stepping from (y, x) to neighbor in direction opp_d is equivalent to neighbor stepping into (y, x)!
        wadj = core_walk_adj.astype(jnp.int32)
        ok_n = ((wadj >> jnp.int32(0)) & jnp.int32(1)) != 0
        ok_ne = ((wadj >> jnp.int32(1)) & jnp.int32(1)) != 0
        ok_e = ((wadj >> jnp.int32(2)) & jnp.int32(1)) != 0
        ok_se = ((wadj >> jnp.int32(3)) & jnp.int32(1)) != 0
        ok_s = ((wadj >> jnp.int32(4)) & jnp.int32(1)) != 0
        ok_sw = ((wadj >> jnp.int32(5)) & jnp.int32(1)) != 0
        ok_w = ((wadj >> jnp.int32(6)) & jnp.int32(1)) != 0
        ok_nw = ((wadj >> jnp.int32(7)) & jnp.int32(1)) != 0
    else:
        ok_n = ok_ne = ok_e = ok_se = ok_s = ok_sw = ok_w = ok_nw = is_open

    c10 = jnp.int16(10)
    c14 = jnp.int16(14)

    def _relax(_, d):
        p = jnp.pad(d, 1, constant_values=inf)
        dn = jnp.where(ok_n, p[:-2, 1:-1] + c10, inf)
        ds = jnp.where(ok_s, p[2:, 1:-1] + c10, inf)
        dw = jnp.where(ok_w, p[1:-1, :-2] + c10, inf)
        de = jnp.where(ok_e, p[1:-1, 2:] + c10, inf)
        dnw = jnp.where(ok_nw, p[:-2, :-2] + c14, inf)
        dne = jnp.where(ok_ne, p[:-2, 2:] + c14, inf)
        dsw = jnp.where(ok_sw, p[2:, :-2] + c14, inf)
        dse = jnp.where(ok_se, p[2:, 2:] + c14, inf)
        orth = jnp.minimum(jnp.minimum(dn, ds), jnp.minimum(dw, de))
        diag = jnp.minimum(jnp.minimum(dnw, dne), jnp.minimum(dsw, dse))
        cand = jnp.minimum(d, jnp.minimum(orth, diag))
        return jnp.where(is_open, cand, inf)

    return jax.lax.fori_loop(0, iters, _relax, dist0)


def _local_7x7_bf(
    u_pos: jnp.ndarray,
    u_facing: jnp.ndarray,
    u_kneeling: jnp.ndarray,
    core_walk_adj: jnp.ndarray | None,
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    h: int,
    w: int,
    free_walk_turn: bool,
    kneel_standup: bool,
    diag_clip: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact 3-step Bellman-Ford on the unit's 7x7 window using O(1) `core_walk_adj`.

    Returns:
      wy       : int32 (49,) clipped y coords
      wx       : int32 (49,) clipped x coords
      in_b     : bool  (49,) in-bounds mask
      cost7    : int32 (49,) minimum TU to reach tile (999 if unreachable)
      fdir7    : int32 (49,) first move direction 0..7 to reach tile (-1 for center/unreachable)
    """
    dy_w = jnp.asarray(_WIN_DY_NP, dtype=jnp.int32)
    dx_w = jnp.asarray(_WIN_DX_NP, dtype=jnp.int32)
    raw_y = u_pos[0] + dy_w
    raw_x = u_pos[1] + dx_w
    in_b = (raw_y >= 0) & (raw_y < h) & (raw_x >= 0) & (raw_x < w)
    wy = jnp.clip(raw_y, 0, h - 1)
    wx = jnp.clip(raw_x, 0, w - 1)

    occ = unit_grid[wy, wx] >= jnp.int8(0)
    # Center tile is occupied by self; all other occupied tiles block traversal
    is_center = jnp.arange(_WIN_TILES, dtype=jnp.int32) == jnp.int32(_WIN_CENTER)
    free_tile = in_b & (is_center | (~occ))

    if core_walk_adj is not None:
        wadj_7 = core_walk_adj[wy, wx].astype(jnp.int32).reshape(_WIN_SZ, _WIN_SZ)
    else:
        # Lightweight fallback when synthetic state lacks core_walk_adj
        terr_7 = terrain[wy, wx].reshape(_WIN_SZ, _WIN_SZ)
        inb_7 = in_b.reshape(_WIN_SZ, _WIN_SZ)
        open_7 = inb_7 & (terr_7 == jnp.uint8(TILE_OPEN))
        wall_7 = (~inb_7) | (terr_7 == jnp.uint8(TILE_FULL_WALL))
        wadj_7 = jnp.zeros((_WIN_SZ, _WIN_SZ), dtype=jnp.int32)
        op_p = jnp.pad(open_7, 1, constant_values=False)
        wl_p = jnp.pad(wall_7, 1, constant_values=True)
        for d in range(8):
            sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
            ok_d = op_p[1 + sdy : 1 + sdy + _WIN_SZ, 1 + sdx : 1 + sdx + _WIN_SZ]
            if diag_clip and sdy != 0 and sdx != 0:
                c1 = ~wl_p[1 + sdy : 1 + sdy + _WIN_SZ, 1 : 1 + _WIN_SZ]
                c2 = ~wl_p[1 : 1 + _WIN_SZ, 1 + sdx : 1 + sdx + _WIN_SZ]
                ok_d = ok_d & c1 & c2
            wadj_7 = wadj_7 | (ok_d.astype(jnp.int32) << jnp.int32(d))

    free_7 = free_tile.reshape(_WIN_SZ, _WIN_SZ)
    inf = jnp.int32(999)
    cost = jnp.full((_WIN_SZ, _WIN_SZ), inf, dtype=jnp.int32)
    fdir = jnp.full((_WIN_SZ, _WIN_SZ), jnp.int32(-1), dtype=jnp.int32)
    cost = cost.at[_WIN_R, _WIN_R].set(jnp.int32(0))

    stand_pen = jnp.where(u_kneeling, jnp.int32(8), jnp.int32(0)) if kneel_standup else jnp.int32(0)

    # Step 1: exact 8 immediate neighbors from center (respects kneel standup + optional turn cost)
    for d in range(8):
        sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
        ny, nx = _WIN_R + sdy, _WIN_R + sdx
        can_d = (((wadj_7[_WIN_R, _WIN_R] >> jnp.int32(d)) & jnp.int32(1)) != 0) & free_7[ny, nx]
        step_tu = jnp.int32(int(_MOVE_TU_8_NP[d])) + stand_pen
        if not free_walk_turn:
            step_tu = step_tu + turn_steps(u_facing, jnp.int32(d))
        cost = cost.at[ny, nx].set(jnp.where(can_d, step_tu, inf))
        fdir = fdir.at[ny, nx].set(jnp.where(can_d, jnp.int32(d), jnp.int32(-1)))

    # Steps 2..3: vectorized 2-hop relaxation over the 7x7 grid (reaches radius 3 around walls & doorways)
    for _ in range(2):
        cp = jnp.pad(cost, 1, constant_values=inf)
        fp = jnp.pad(fdir, 1, constant_values=jnp.int32(-1))
        wp = jnp.pad(wadj_7, 1, constant_values=jnp.int32(0))
        new_c = cost
        new_f = fdir
        for d in range(8):
            # Entering cell (y, x) from neighbor (y - sdy, x - sdx) moving in direction d
            sdy, sdx = int(_DIR_DY_NP[d]), int(_DIR_DX_NP[d])
            src_c = cp[1 - sdy : 1 - sdy + _WIN_SZ, 1 - sdx : 1 - sdx + _WIN_SZ]
            src_f = fp[1 - sdy : 1 - sdy + _WIN_SZ, 1 - sdx : 1 - sdx + _WIN_SZ]
            src_w = wp[1 - sdy : 1 - sdy + _WIN_SZ, 1 - sdx : 1 - sdx + _WIN_SZ]
            can_step = (((src_w >> jnp.int32(d)) & jnp.int32(1)) != 0) & free_7 & (src_c < inf)
            cand_c = jnp.where(can_step, src_c + jnp.int32(int(_MOVE_TU_8_NP[d])), inf)
            better = cand_c < new_c
            new_c = jnp.where(better, cand_c, new_c)
            new_f = jnp.where(better, src_f, new_f)
        cost, fdir = new_c, new_f

    return wy, wx, in_b, cost.reshape(-1), fdir.reshape(-1)


def _core_expected_hit_prob(
    firing_acc: jnp.ndarray,
    wpn_acc: jnp.ndarray,
    kneeling_shooter: jnp.ndarray,
    kneel_pct: jnp.ndarray,
    shooter_adj_cov: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    target_kneeling: jnp.ndarray,
    target_in_cov: jnp.ndarray,
    acc_scale: float,
) -> jnp.ndarray:
    """Fast vectorized Core hit probability matching combat.compute_hit_probability."""
    eff_acc = (firing_acc.astype(jnp.float32) * wpn_acc.astype(jnp.float32)) / jnp.float32(100.0)
    eff_acc = jnp.where(kneeling_shooter, eff_acc * kneel_pct.astype(jnp.float32) / jnp.float32(100.0), eff_acc)
    eff_acc = jnp.where(shooter_adj_cov, eff_acc * jnp.float32(1.10), eff_acc)
    if acc_scale != 1.0:
        eff_acc = eff_acc * jnp.float32(acc_scale)
    return compute_hit_probability(eff_acc, shooter_pos, target_pos, target_kneeling, target_in_cov)


def core_brutal_ai_action(
    env,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    omniscient: bool = False,
    action_mask: jnp.ndarray | None = None,
    difficulty: str | None = None,
) -> jnp.ndarray:
    """Select one atomic legal action for `state.active_team` in JaxCom-Core.

    Uses precomputed static episode tables (`core_los_bits`, `core_tile_info`, `core_walk_adj`,
    `core_static_score`, `core_vis_bits`, `core_explored_bits`, `core_lit_bits`) and a
    TU-limited 7x7 local window per unit for O(1)-in-map-area GPU throughput.
    """
    n = env.units_per_team
    k_per_u = env.actions_per_unit
    end_act = env.end_turn_action
    h, w = env.height, env.width
    rules = params.rules
    team = state.active_team

    # Resolve static difficulty hyperparameters
    diff_name = resolve_difficulty_name(
        difficulty if difficulty is not None else getattr(params, "core_ai_difficulty", "veteran")
    )
    diff_cfg = CORE_DIFFICULTIES[diff_name]
    acc_scale = float(diff_cfg["acc_scale"])
    rf_weight = float(diff_cfg["rf_weight"])
    cover_weight = float(diff_cfg["cover_weight"])
    focus_weight = float(diff_cfg["focus_weight"])
    noise_std = float(diff_cfg["noise_std"])

    is_night = bool(getattr(params, "core_night", False))
    has_morale = bool(params.enable_morale)
    has_reload = bool(params.enable_reload)
    has_grenades = bool(params.enable_grenades)
    has_dir_armor = bool(params.enable_directional_armor)
    has_rf = bool(params.enable_reaction_fire)
    has_free_walk = bool(params.enable_free_walk_turn)
    has_kneel_standup = bool(params.enable_kneel_standup)
    has_diag_clip = bool(params.enable_diag_clip)
    # Depth / Yellow ready static gates (0 XLA ops when False!)
    has_melee = bool(params.enable_melee) or bool(getattr(params, "core_melee", False))
    has_medikit = bool(params.enable_medikit) or bool(getattr(params, "core_medikit", False))
    has_stamina = bool(params.enable_stamina) or bool(getattr(params, "core_stamina", False))
    has_prox = bool(params.enable_proximity_mines) or bool(getattr(params, "core_prox", False))

    mask = env.get_action_mask(state, params) if action_mask is None else action_mask
    ally_ids, enemy_ids = env._get_slot_maps(state, params, team)

    # Precomputed Core static tables (all present on normal Core reset; graceful fallback if None)
    use_los_bits = state.core_los_bits is not None
    use_tile_info = state.core_tile_info is not None
    use_walk_adj = state.core_walk_adj is not None
    use_static_sc = state.core_static_score is not None
    use_vis_bits = state.core_vis_bits is not None
    use_exp_bits = state.core_explored_bits is not None

    # ---- Team & Enemy state slices (O(N), zero dropped Full-mode reads) ----
    a_alive = state.unit_alive[ally_ids] & (~state.done)
    if has_morale:
        a_frozen = state.unit_panicked[ally_ids]
        a_morale = state.unit_morale[ally_ids].astype(jnp.float32)
    else:
        a_frozen = jnp.zeros((n,), dtype=jnp.bool_)
        a_morale = jnp.full((n,), 100.0, dtype=jnp.float32)
    a_active = a_alive & (~a_frozen)
    a_pos = state.unit_pos[ally_ids]            # (N, 2)
    a_facing = state.unit_facing[ally_ids]      # (N,)
    a_kneel = state.unit_kneeling[ally_ids]     # (N,)
    a_hp = state.unit_hp[ally_ids]              # (N,)
    a_max_hp = state.unit_max_hp[ally_ids]      # (N,)
    a_tu = state.unit_tu[ally_ids]              # (N,)
    a_max_tu = state.unit_max_tu[ally_ids]      # (N,)
    a_react = state.unit_reactions[ally_ids]    # (N,)
    a_fire = state.unit_firing[ally_ids]        # (N,)
    # --- V4 HOOK weapons begin ---
    if params.core_weapon_set != "classic":
        from jaxcom.mechanics.core_weapons import XCOM1_NUM_WEAPONS
        a_wid = jnp.clip(state.unit_weapon_id[ally_ids], 0, XCOM1_NUM_WEAPONS - 1)  # (N,)
        a_ammo = jnp.where(rules.weapon_clip_size[a_wid] < 0, jnp.int32(99), state.unit_ammo[ally_ids]) if has_reload else jnp.full((n,), 12, dtype=jnp.int32)
    else:
        a_wid = jnp.clip(state.unit_weapon_id[ally_ids], 0, 2)  # (N,)
        a_ammo = state.unit_ammo[ally_ids] if has_reload else jnp.full((n,), 12, dtype=jnp.int32)
    # --- V4 HOOK weapons end ---
    a_clip = jnp.maximum(jnp.int32(1), rules.weapon_clip_size[a_wid])
    a_he = state.unit_he_grenades[ally_ids] if has_grenades else jnp.zeros((n,), dtype=jnp.int32)
    a_flats = a_pos[:, 0] * jnp.int32(w) + a_pos[:, 1]

    # Strict Fog-of-War gating for enemies!
    e_alive_raw = state.unit_alive[enemy_ids]
    e_pos_raw = state.unit_pos[enemy_ids]
    e_flats_raw = e_pos_raw[:, 0] * jnp.int32(w) + e_pos_raw[:, 1]
    if omniscient or (not params.enable_fow and env.static_fow is not True):
        e_vis = jnp.ones((n,), dtype=jnp.bool_)
    elif use_vis_bits:
        t_vbits = state.core_vis_bits[team]
        e_vis = jax.vmap(lambda ef: test_bit(t_vbits, ef))(e_flats_raw)
    else:
        e_vis = state.visible[team][e_pos_raw[:, 0], e_pos_raw[:, 1]]

    # --- V4 HOOK brutal begin ---
    if params.core_brutal_v4:
        from jaxcom.bots.core_brutal_v4 import advance_without_lof, pose_for_shot, xilmi_mode_scores
    # --- V4 HOOK brutal end ---
    e_known = e_alive_raw & e_vis  # ONLY visible alive enemies may ever influence decisions!
    any_e_known = jnp.any(e_known)

    # Mask ALL enemy properties on ~e_known so unseen enemies can NEVER leak information!
    e_pos = jnp.where(e_known[:, None], e_pos_raw, jnp.int32(0))
    e_flats = jnp.where(e_known, e_flats_raw, jnp.int32(0))
    e_facing = jnp.where(e_known, state.unit_facing[enemy_ids], jnp.int32(0))
    e_kneel = jnp.where(e_known, state.unit_kneeling[enemy_ids], jnp.bool_(False))
    e_hp = jnp.where(e_known, state.unit_hp[enemy_ids], jnp.int32(1))
    e_max_hp = jnp.where(e_known, state.unit_max_hp[enemy_ids], jnp.int32(1))
    e_tu = jnp.where(e_known, state.unit_tu[enemy_ids], jnp.int32(0))
    e_max_tu = jnp.where(e_known, state.unit_max_tu[enemy_ids], jnp.int32(1))
    e_react = jnp.where(e_known, state.unit_reactions[enemy_ids], jnp.int32(0))
    # --- V4 HOOK weapons begin ---
    if params.core_weapon_set != "classic":
        from jaxcom.mechanics.core_weapons import XCOM1_NUM_WEAPONS
        e_wid = jnp.where(e_known, jnp.clip(state.unit_weapon_id[enemy_ids], 0, XCOM1_NUM_WEAPONS - 1), jnp.int32(0))
        e_ammo = jnp.where(e_known, jnp.where(rules.weapon_clip_size[e_wid] < 0, jnp.int32(99), state.unit_ammo[enemy_ids]), jnp.int32(0)) if has_reload else jnp.where(e_known, jnp.int32(12), jnp.int32(0))
    else:
        e_wid = jnp.where(e_known, jnp.clip(state.unit_weapon_id[enemy_ids], 0, 2), jnp.int32(0))
        e_ammo = jnp.where(e_known, state.unit_ammo[enemy_ids], jnp.int32(0)) if has_reload else jnp.where(e_known, jnp.int32(12), jnp.int32(0))
    # --- V4 HOOK weapons end ---
    e_armor = jnp.where(e_known[:, None], state.unit_armor[enemy_ids], jnp.int32(0))  # (N, 4)
    if has_morale:
        e_morale = jnp.where(e_known, state.unit_morale[enemy_ids].astype(jnp.float32), jnp.float32(100.0))
    else:
        e_morale = jnp.full((n,), 100.0, dtype=jnp.float32)

    # Precompute enemy combat/RF stats once per side
    e_power = rules.weapon_power[e_wid].astype(jnp.float32)
    e_max_r = rules.weapon_max_range[e_wid]
    e_max_r2 = e_max_r * e_max_r
    e_snap_tu = jax.vmap(get_action_tu_cost)(e_max_tu, rules.weapon_tu_snap[e_wid])
    e_can_rf = e_known & (e_tu > e_snap_tu) & (e_snap_tu > 0) & (e_ammo > 0)
    e_rf_score = jax.vmap(reaction_score)(e_react, e_tu, e_max_tu)
    e_is_shotgun = e_known & (e_wid == jnp.int32(CORE_CLASS_SHOTGUN))
    e_is_sniper = e_known & (e_wid == jnp.int32(CORE_CLASS_SNIPER))
    if is_night and use_tile_info:
        e_is_lit = ((state.core_tile_info[e_pos[:, 0], e_pos[:, 1]].astype(jnp.int32) >> jnp.int32(14)) & jnp.int32(1)) != 0
    elif is_night:
        e_is_lit = state.light_map[e_pos[:, 0], e_pos[:, 1]] > 0
    else:
        e_is_lit = jnp.ones((n,), dtype=jnp.bool_)
    # --- V4 HOOK lighting begin ---
    eff_shade_v4 = None
    if params.core_lighting_v4:
        from jaxcom.mechanics.core_lighting import compute_core_effective_shade, CORE_BRIGHT_SHADE_MAX
        eff_shade_v4 = compute_core_effective_shade(
            state.light_map, state.unit_pos, state.unit_team, state.unit_alive, params,
            unit_unconscious=state.unit_unconscious,
        )
        e_is_lit = eff_shade_v4[e_pos[:, 0], e_pos[:, 1]] <= jnp.int32(CORE_BRIGHT_SHADE_MAX)
    # --- V4 HOOK lighting end ---

    # Enemy-to-enemy blast adjacency (for HE grenade cluster valuation, O(N^2))
    e_pair_d2 = jnp.sum((e_pos[:, None, :] - e_pos[None, :, :]) ** 2, axis=-1)  # (N, N)
    e_pair_dist = jnp.sqrt(e_pair_d2.astype(jnp.float32) + jnp.float32(1e-6))
    if use_los_bits:
        e_pair_los = jax.vmap(lambda f0: jax.vmap(lambda f1: has_los_bitset(state.core_los_bits, f0, f1))(e_flats))(e_flats)
    else:
        e_pair_los = jnp.ones((n, n), dtype=jnp.bool_)

    # Ally-to-enemy blast adjacency (for HE friendly-fire avoidance, O(N^2))
    ae_d2 = jnp.sum((a_pos[:, None, :] - e_pos[None, :, :]) ** 2, axis=-1)  # (N_a, N_e)
    ae_dist = jnp.sqrt(ae_d2.astype(jnp.float32) + jnp.float32(1e-6))

    # ---- Macro Shortest-Path Field (1x per side, exact multi-source int16 BFS around walls & buildings!) ----
    # Priority 1: Visible alive enemies (all seeded simultaneously -> units converge around buildings/walls!)
    # Priority 2: Unseen Last-Seen-Enemy tile (if enemy slipped out of sight)
    # Priority 3: Forward-half unexplored walkable tiles (both teams march briskly into mid-map & enemy half!)
    # Priority 4: Any unexplored walkable tile, then any currently-unseen walkable tile (100% sweep-and-clear!)
    lse_raw = state.last_seen_enemy[team].reshape(-1)  # (H*W,)
    lse_best_raw = jnp.argmax(lse_raw)
    if use_vis_bits:
        lse_vis_now = test_bit(state.core_vis_bits[team], lse_best_raw)
    else:
        lse_vis_now = state.visible[team].reshape(-1)[lse_best_raw]
    lse_max = lse_raw[lse_best_raw]
    has_lse = (lse_max > jnp.float32(0.05)) & (~lse_vis_now)
    lse_iy = lse_best_raw // w
    lse_ix = lse_best_raw % w
    lse_y = lse_iy.astype(jnp.float32)
    lse_x = lse_ix.astype(jnp.float32)

    is_open_hw = state.terrain == jnp.uint8(TILE_OPEN)
    ys_hw = jnp.arange(h, dtype=jnp.int32)[:, None]
    xs_hw = jnp.arange(w, dtype=jnp.int32)[None, :]

    # Seed masks (exact mirror symmetry between Team 0 and Team 1!)
    e_seed_hw = jnp.any(
        e_known[:, None, None] & (ys_hw[None, :, :] == e_pos[:, 0, None, None]) & (xs_hw[None, :, :] == e_pos[:, 1, None, None]),
        axis=0,
    )
    lse_seed_hw = (ys_hw == lse_iy) & (xs_hw == lse_ix)

    # Unexplored / unseen walkable masks (from synced bool state.explored / state.visible)
    unexp_hw = (~state.explored[team]) & is_open_hw
    unseen_hw = (~state.visible[team]) & is_open_hw
    # Forward combat half: Team 0 marches East (x >= W//3), Team 1 marches West (x <= W - 1 - W//3)
    fwd_half = jnp.where(team == 0, xs_hw >= jnp.int32(w // 3), xs_hw <= jnp.int32(w - 1 - w // 3))
    fwd_unexp_hw = unexp_hw & fwd_half
    has_fwd_unexp = jnp.any(fwd_unexp_hw)
    has_any_unexp = jnp.any(unexp_hw)
    has_any_unseen = jnp.any(unseen_hw)
    # Final fallback: opponent side open tiles
    opp_col = jnp.where(team == 0, xs_hw >= jnp.int32(w - 3), xs_hw <= jnp.int32(2)) & is_open_hw

    scout_seed_hw = jnp.where(
        has_fwd_unexp,
        fwd_unexp_hw,
        jnp.where(has_any_unexp, unexp_hw, jnp.where(has_any_unseen, unseen_hw, opp_col)),
    )
    # --- V4 HOOK objectives begin ---
    if params.core_objective:
        from jaxcom.core_objectives import ai_scout_seed as _v4_obj_seed
        scout_seed_hw = _v4_obj_seed(scout_seed_hw, state)
    # --- V4 HOOK objectives end ---
    bfs_seed_hw = jnp.where(any_e_known, e_seed_hw, jnp.where(has_lse, lse_seed_hw, scout_seed_hw))
    # Rolled int16 multi-source BFS: 16 iters @ 20x20, 20 @ 30x30, 24 @ 40x40/60x60 (~25 eqns, 0 dead-end traps!)
    bfs_iters = 16 if max(h, w) <= 20 else (20 if max(h, w) <= 30 else 24)
    bfs_dist_hw = _core_multisource_bfs_i16(
        bfs_seed_hw, state.terrain, state.core_walk_adj if use_walk_adj else None, iters=bfs_iters,
    )
    # --- V4 HOOK brutal_feat begin ---
    if params.core_brutal_feat and params.enable_core_doors:  # Brutal paths through closed doors
        from jaxcom.bots.core_brutal_feat import door_bfs as _bf_door_bfs
        bfs_dist_hw = _bf_door_bfs(bfs_seed_hw, state.terrain, state.core_walk_adj if use_walk_adj else None, bfs_iters)
    # --- V4 HOOK brutal_feat end ---
    # Fallback Euclidean target for Turn L/R facing direction when beyond BFS horizon
    opp_face_x = jnp.where(team == 0, jnp.float32(w - 2), jnp.float32(1.0))
    mid_face_y = jnp.float32(0.5 * (h - 1))

    # Class static lookup arrays
    # --- V4 HOOK weapons begin ---
    if params.core_weapon_set != "classic":
        from jaxcom.mechanics.core_weapons import XCOM1_NUM_WEAPONS
        kneel_pct_tbl = jnp.full((XCOM1_NUM_WEAPONS,), 115, dtype=jnp.int32)
        f_start_tbl = jnp.full((XCOM1_NUM_WEAPONS,), 100.0, dtype=jnp.float32)
        f_rate_tbl = jnp.zeros((XCOM1_NUM_WEAPONS,), dtype=jnp.float32)
        f_min_tbl = jnp.zeros((XCOM1_NUM_WEAPONS,), dtype=jnp.float32)
    else:
        kneel_pct_tbl = jnp.asarray(CORE_WPN_KNEEL_PCT, dtype=jnp.int32)
        f_start_tbl = jnp.asarray(CORE_WPN_FALLOFF_START, dtype=jnp.float32)
        f_rate_tbl = jnp.asarray(CORE_WPN_FALLOFF_PER_TILE, dtype=jnp.float32)
        f_min_tbl = jnp.asarray(CORE_WPN_MIN_POWER, dtype=jnp.float32)
    # --- V4 HOOK weapons end ---

    mask_per_u = mask[:-1].reshape(n, k_per_u)
    dir_to_win = jnp.asarray(_DIR_TO_WIN_IDX_NP, dtype=jnp.int32)

    # Helper for O(1) directional cover from core_tile_info (or fallback)
    def _cov_between(shooter_y, shooter_x, tgt_y, tgt_x, tgt_tinfo):
        dy = shooter_y - tgt_y
        dx = shooter_x - tgt_x
        not_adj = (jnp.abs(dy) > 1) | (jnp.abs(dx) > 1)
        d = _octant_dir(dy, dx)
        return not_adj & (((tgt_tinfo.astype(jnp.int32) >> d) & jnp.int32(1)) != 0)

    def _eval_unit(local_u: jnp.ndarray):
        u_mask = mask_per_u[local_u]
        active = a_active[local_u]
        pos = a_pos[local_u]
        facing = a_facing[local_u]
        kneel = a_kneel[local_u]
        tu = a_tu[local_u]
        max_tu = a_max_tu[local_u]
        react = a_react[local_u]
        fire = a_fire[local_u]
        wid = a_wid[local_u]
        ammo = a_ammo[local_u]
        clip = a_clip[local_u]
        morale = a_morale[local_u]
        u_flat = a_flats[local_u]

        is_sniper = wid == jnp.int32(CORE_CLASS_SNIPER)
        is_shotgun = wid == jnp.int32(CORE_CLASS_SHOTGUN)
        is_rifle = wid == jnp.int32(CORE_CLASS_RIFLE)

        wpn_pow = rules.weapon_power[wid].astype(jnp.float32)
        wpn_max_r = rules.weapon_max_range[wid].astype(jnp.float32)
        wpn_max_r2 = rules.weapon_max_range[wid] ** 2
        snap_acc = rules.weapon_acc_snap[wid]
        aimed_acc = rules.weapon_acc_aimed[wid]
        auto_acc = rules.weapon_acc_auto[wid]
        snap_tu = get_action_tu_cost(max_tu, rules.weapon_tu_snap[wid])
        aimed_tu = get_action_tu_cost(max_tu, rules.weapon_tu_aimed[wid])
        auto_tu = get_action_tu_cost(max_tu, rules.weapon_tu_auto[wid])
        auto_shots = jnp.maximum(jnp.int32(1), rules.weapon_auto_shots[wid]).astype(jnp.float32)
        kneel_pct = kneel_pct_tbl[wid]
        f_start = f_start_tbl[wid]
        f_rate = f_rate_tbl[wid]
        f_min = f_min_tbl[wid]

        u_rf_sc = reaction_score(react, tu, max_tu)
        # Morale safety multiplier: shaken units (morale < 60) strongly value cover & avoid RF
        shaken_frac = jnp.clip((jnp.float32(65.0) - morale) / jnp.float32(35.0), 0.0, 1.0) if has_morale else jnp.float32(0.0)
        cov_mult = jnp.float32(cover_weight) * (jnp.float32(1.0) + jnp.float32(0.75) * shaken_frac)
        rf_mult = jnp.float32(rf_weight) * (jnp.float32(1.0) + jnp.float32(0.70) * shaken_frac)

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat:  # Brutal ignores its own morale
            cov_mult = jnp.float32(cover_weight)
            rf_mult = jnp.float32(rf_weight)
        # --- V4 HOOK brutal_feat end ---
        # ---- 1. Local 7x7 TU-limited reachable window ----
        wy, wx, in_b, cost7, fdir7 = _local_7x7_bf(
            pos, facing, kneel,
            state.core_walk_adj if use_walk_adj else None,
            state.terrain, state.unit_grid, h, w,
            has_free_walk, has_kneel_standup, has_diag_clip,
        )
        w_flats = wy * jnp.int32(w) + wx  # (49,)
        reach7 = in_b & (cost7 <= tu)

        # Precomputed tile attributes for all 49 window tiles (O(1) gathers!)
        if use_tile_info:
            tinfo7 = state.core_tile_info[wy, wx].astype(jnp.int32)  # (49,)
            adj_cov7 = ((tinfo7 >> jnp.int32(8)) & jnp.int32(1)) != 0
            cov_cnt7 = ((tinfo7 >> jnp.int32(10)) & jnp.int32(15)).astype(jnp.float32)
            is_lit7 = ((tinfo7 >> jnp.int32(14)) & jnp.int32(1)) != 0
            e_tinfo = state.core_tile_info[e_pos[:, 0], e_pos[:, 1]].astype(jnp.int32)
        else:
            tinfo7 = jnp.zeros((_WIN_TILES,), dtype=jnp.int32)
            adj_cov7 = jax.vmap(lambda y, x: is_adjacent_to_cover(state.terrain, jnp.array([y, x])))(wy, wx)
            cov_cnt7 = adj_cov7.astype(jnp.float32) * jnp.float32(2.0)
            is_lit7 = (state.light_map[wy, wx] > 0) if is_night else jnp.ones((_WIN_TILES,), dtype=jnp.bool_)
            e_tinfo = jnp.zeros((n,), dtype=jnp.int32)
        # --- V4 HOOK lighting begin ---
        if eff_shade_v4 is not None:
            is_lit7 = eff_shade_v4[wy, wx] <= jnp.int32(CORE_BRIGHT_SHADE_MAX)
        # --- V4 HOOK lighting end ---

        if use_static_sc:
            ssc7 = state.core_static_score[wy, wx].astype(jnp.float32)
        else:
            ssc7 = cov_cnt7 * jnp.float32(1.2) + adj_cov7.astype(jnp.float32) * jnp.float32(2.0)

        u_adj_cov = adj_cov7[_WIN_CENTER]
        u_tinfo = tinfo7[_WIN_CENTER]

        # ---- 2. O(1) Bitset LOS & Directional Cover for (49 window tiles x N enemies) ----
        # d2_we: (49, N)
        dy_we = e_pos[None, :, 0] - wy[:, None]
        dx_we = e_pos[None, :, 1] - wx[:, None]
        d2_we = dy_we * dy_we + dx_we * dx_we
        dist_we = jnp.sqrt(d2_we.astype(jnp.float32) + jnp.float32(1e-6))

        if use_los_bits:
            # Pure O(1) bitset gather: (49, N)
            e_word = e_flats >> jnp.int32(5)
            e_bit = (e_flats & jnp.int32(31)).astype(jnp.uint32)
            los_we = (((state.core_los_bits[w_flats[:, None], e_word[None, :]] >> e_bit[None, :]) & jnp.uint32(1)) != jnp.uint32(0)) & e_known[None, :]
        else:
            los_we = jax.vmap(
                lambda y, x: jax.vmap(
                    lambda ep, ek: ek & has_los(state.terrain, state.smoke, jnp.array([y, x]), ep)
                )(e_pos, e_known)
            )(wy, wx)

        # Night visibility limits on enemy seeing tile c AND unit seeing enemy from tile c
        if is_night:
            dark_r2 = jnp.int32(HUMAN_NIGHT_VISION_DIST * HUMAN_NIGHT_VISION_DIST)  # 81
            e_can_see_tile = los_we & (is_lit7[:, None] | (d2_we <= dark_r2))
            u_can_see_e_from_c = los_we & (e_is_lit[None, :] | (d2_we <= dark_r2))
        else:
            e_can_see_tile = los_we
            u_can_see_e_from_c = los_we

        # Directional cover AT candidate tile c against enemy e
        if use_tile_info:
            cov_at_c_vs_e = _cov_between(e_pos[None, :, 0], e_pos[None, :, 1], wy[:, None], wx[:, None], tinfo7[:, None])
        else:
            cov_at_c_vs_e = jnp.broadcast_to(adj_cov7[:, None], (_WIN_TILES, n))

        # Directional cover AT enemy e against shooter at tile c
        if use_tile_info:
            e_cov_from_c = _cov_between(wy[:, None], wx[:, None], e_pos[None, :, 0], e_pos[None, :, 1], e_tinfo[None, :])
        else:
            e_cov_from_c = jax.vmap(
                lambda y, x: jax.vmap(lambda ep: has_cover_between(state.terrain, jnp.array([y, x]), ep))(e_pos)
            )(wy, wx)

        # ---- 3. Exposure, Directional Cover & Reaction Fire Danger across all 49 tiles ----
        in_e_range = d2_we <= e_max_r2[None, :]
        e_threat_c = e_can_see_tile & in_e_range  # (49, N)
        # Enemies that can trigger Reaction Fire on tile c
        e_in_cone_c = jax.vmap(
            lambda ep, ef: jax.vmap(lambda y, x: in_view_sector(ep, ef, jnp.array([y, x])))(wy, wx)
        )(e_pos, e_facing).T  # (49, N)
        # Reaction score of unit after moving to tile c
        rem_tu_c = jnp.maximum(jnp.int32(0), tu - cost7)  # (49,)
        u_rf_after_c = jax.vmap(lambda rtu: reaction_score(react, rtu, max_tu))(rem_tu_c)  # (49,)
        rf_elig_ce = e_can_rf[None, :] & e_threat_c & e_in_cone_c & (e_rf_score[None, :] >= u_rf_after_c[:, None])
        # Cover cuts RF hit probability roughly in half
        rf_pen_ce = jnp.where(rf_elig_ce, e_power[None, :] * jnp.where(cov_at_c_vs_e, jnp.float32(0.55), jnp.float32(1.0)), jnp.float32(0.0))
        rf_danger7 = jnp.sum(rf_pen_ce, axis=1)  # (49,)

        # Exposure penalty: weighted by enemy weapon power & reduced by directional cover
        exp_pen_ce = jnp.where(
            e_threat_c,
            e_power[None, :] * jnp.where(cov_at_c_vs_e, jnp.float32(0.28), jnp.float32(0.95)),
            jnp.float32(0.0),
        )
        exposure7 = jnp.sum(exp_pen_ce, axis=1)  # (49,)
        cov_vs_threats7 = jnp.sum((e_threat_c & cov_at_c_vs_e).astype(jnp.float32), axis=1)  # (49,)

        # Anti-Shotgun / Anti-Melee danger zone for non-shotgun units!
        shotgun_close_ce = e_is_shotgun[None, :] & (d2_we <= jnp.int32(20)) & los_we  # <= 4.47 tiles
        shotgun_danger7 = jnp.where(
            ~is_shotgun,
            jnp.sum(shotgun_close_ce.astype(jnp.float32), axis=1) * jnp.float32(28.0),
            jnp.float32(0.0),
        )
        if has_melee:
            melee_adj_ce = e_known[None, :] & (d2_we <= jnp.int32(2))
            shotgun_danger7 = shotgun_danger7 + jnp.where(
                ~is_shotgun,
                jnp.sum(melee_adj_ce.astype(jnp.float32), axis=1) * jnp.float32(32.0),
                jnp.float32(0.0),
            )
        if has_prox:
            is_known_mine7 = state.prox_mine[wy, wx] >= jnp.int8(0)
            shotgun_danger7 = shotgun_danger7 + jnp.where(is_known_mine7, jnp.float32(90.0), jnp.float32(0.0))

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat:
            from jaxcom.bots import core_brutal_feat as _bf
            if has_melee:  # shouldAvoidMeleeRange is false without closeQuartersCombat
                shotgun_danger7 = shotgun_danger7 - jnp.where(~is_shotgun, jnp.sum(melee_adj_ce.astype(jnp.float32), axis=1) * jnp.float32(32.0), jnp.float32(0.0))
            if params.core_prox and not has_prox:
                shotgun_danger7 = shotgun_danger7 + _bf.known_mine_danger(state, team, wy, wx)
        # --- V4 HOOK brutal_feat end ---
        # ---- 4. Shooting Action Scoring (Current Tile: Snap / Aimed / Auto) ----
        # Expected weapon power at current tile vs each enemy (includes Shotgun falloff!)
        dist_cur = dist_we[_WIN_CENTER]  # (N,)
        eff_pow_cur = jnp.maximum(f_min, wpn_pow - jnp.floor(jnp.maximum(jnp.float32(0.0), dist_cur - f_start) * f_rate))

        # Directional armor on target enemy from current position!
        if has_dir_armor:
            hside_cur = jax.vmap(lambda ep, ef: _expected_hit_side_det(pos, ep, ef))(e_pos, e_facing)  # (N,)
            e_arm_cur = e_armor[jnp.arange(n), hside_cur].astype(jnp.float32)
            flank_bonus_cur = jnp.where(hside_cur == jnp.int32(SIDE_REAR), jnp.float32(14.0), jnp.where(hside_cur != jnp.int32(SIDE_FRONT), jnp.float32(6.0), jnp.float32(0.0)))
        else:
            e_arm_cur = e_armor[:, 0].astype(jnp.float32)
            flank_bonus_cur = jnp.zeros((n,), dtype=jnp.float32)

        exp_dmg_per_hit = jnp.maximum(jnp.float32(1.0), eff_pow_cur - e_arm_cur)
        e_cov_cur = e_cov_from_c[_WIN_CENTER]

        def _mode_probs(wpn_acc_m):
            return jax.vmap(
                lambda ep, ek, ec: _core_expected_hit_prob(
                    fire, wpn_acc_m, kneel, kneel_pct, u_adj_cov, pos, ep, ek, ec, acc_scale
                )
            )(e_pos, e_kneel, e_cov_cur)

        p_snap = _mode_probs(snap_acc)
        p_aimed = _mode_probs(aimed_acc)
        p_auto = _mode_probs(auto_acc)

        # Target priority: wounded focus-fire + dangerous class (shotgun close / sniper) + low morale cascade
        e_hp_f = e_hp.astype(jnp.float32)
        e_mhp_f = jnp.maximum(jnp.float32(1.0), e_max_hp.astype(jnp.float32))
        wounded_frac = jnp.clip(jnp.float32(1.0) - e_hp_f / e_mhp_f, 0.0, 1.0)
        threat_prio = (
            jnp.float32(1.0)
            + jnp.float32(0.55 * focus_weight) * wounded_frac
            + jnp.where(e_is_shotgun & (dist_cur <= jnp.float32(8.0)), jnp.float32(0.35), jnp.float32(0.0))
            + jnp.where(e_is_sniper, jnp.float32(0.20), jnp.float32(0.0))
        )
        if has_morale:
            # Enemies near freeze threshold or healthy targets whose death breaks squad morale
            threat_prio = threat_prio + jnp.where(e_morale < jnp.float32(55.0), jnp.float32(0.10), jnp.float32(0.0))

        def _score_fire_mode(p_hit, n_shots, tu_cost_m, mode_bonus):
            exp_dmg = p_hit * n_shots * exp_dmg_per_hit
            # Approximate kill probability for 1 or multiple shots
            one_shot_kill = jnp.clip(exp_dmg_per_hit / jnp.maximum(e_hp_f, jnp.float32(1.0)), 0.0, 1.0)
            p_kill = jnp.float32(1.0) - jnp.power(jnp.clip(jnp.float32(1.0) - p_hit * one_shot_kill, 0.0, 1.0), n_shots)
            tu_eff = jnp.float32(25.0) / jnp.maximum(tu_cost_m.astype(jnp.float32), jnp.float32(10.0))
            # Core offensive score: high enough to beat moving when a strong shot exists!
            sc = (
                exp_dmg * jnp.float32(2.6)
                + p_kill * jnp.float32(95.0)
                + flank_bonus_cur * p_hit
            ) * threat_prio * (jnp.float32(0.65) + jnp.float32(0.35) * tu_eff) + mode_bonus
            # Penalize very low-probability ammo-wasting shots (< 14% hit chance)
            sc = jnp.where(p_hit < jnp.float32(0.14), sc - jnp.float32(35.0), sc)
            return sc

        # Sniper prefers Aimed (+12), Shotgun prefers Snap when close (+6), Rifle balances all 3
        snap_sc = _score_fire_mode(p_snap, jnp.float32(1.0), snap_tu, jnp.where(is_shotgun, jnp.float32(6.0), jnp.float32(0.0)))
        aimed_sc = _score_fire_mode(p_aimed, jnp.float32(1.0), aimed_tu, jnp.where(is_sniper, jnp.float32(14.0), jnp.float32(2.0)))
        auto_sc = _score_fire_mode(p_auto, auto_shots, auto_tu, jnp.float32(0.0))

        # --- V4 HOOK brutal begin ---
        if params.core_brutal_v4:
            snap_sc, aimed_sc, auto_sc = xilmi_mode_scores(
                p_snap, p_aimed, p_auto, eff_pow_cur, e_arm_cur, dist_cur, tu,
                (snap_tu, aimed_tu, auto_tu), auto_shots,
            )
        # --- V4 HOOK brutal end ---
        # --- V4 HOOK acc begin ---
        if params.core_acc_v4:
            from jaxcom.bots.core_brutal_v4 import SHOT_BASE as _v4_sb
            from jaxcom.mechanics.core_acc_v4 import ai_mode_scores_exact, unit_firing_accuracy as _v4_ua
            _v4_pc = tuple(_v4_ua(state, params, ally_ids[local_u], m, wid) for m in (snap_acc, aimed_acc, auto_acc))
            snap_sc, aimed_sc, auto_sc = ai_mode_scores_exact(
                _v4_pc, eff_pow_cur, e_arm_cur, dist_cur, tu, (snap_tu, aimed_tu, auto_tu), auto_shots, _v4_sb)
        # --- V4 HOOK acc end ---

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat:  # armor on the side facing the shooter, always (AIModule.cpp:5280-5296)
            _bf_side = jax.vmap(lambda ep, ef: _expected_hit_side_det(pos, ep, ef))(e_pos, e_facing)
            _bf_arm = e_armor[jnp.arange(n), _bf_side].astype(jnp.float32)
            if params.core_brutal_v4:
                snap_sc, aimed_sc, auto_sc = xilmi_mode_scores(
                    p_snap, p_aimed, p_auto, eff_pow_cur, _bf_arm, dist_cur, tu, (snap_tu, aimed_tu, auto_tu), auto_shots,
                )
        # --- V4 HOOK brutal_feat end ---
        snap_legal = u_mask[11 : 11 + n]
        aimed_legal = u_mask[11 + n : 11 + 2 * n]
        auto_legal = u_mask[11 + 2 * n : 11 + 3 * n]
        neg_inf = jnp.float32(-1e5)

        snap_sc = jnp.where(snap_legal, snap_sc, neg_inf)
        aimed_sc = jnp.where(aimed_legal, aimed_sc, neg_inf)
        auto_sc = jnp.where(auto_legal, auto_sc, neg_inf)

        best_snap_e = jnp.argmax(snap_sc)
        best_aimed_e = jnp.argmax(aimed_sc)
        best_auto_e = jnp.argmax(auto_sc)
        best_shoot_sc = jnp.maximum(snap_sc[best_snap_e], jnp.maximum(aimed_sc[best_aimed_e], auto_sc[best_auto_e]))
        has_good_shot_now = best_shoot_sc > jnp.float32(42.0)

        # ---- 5. HE Grenade Action Scoring (11+3N .. 11+4N-1) ----
        he_legal = u_mask[11 + 3 * n : 11 + 4 * n]
        if has_grenades:
            # Blast damage at each enemy k when throwing at enemy target t
            blast_r = jnp.float32(4.0)
            he_pow = jnp.float32(HE_GRENADE_POWER)
            # Falloff: he_pow * (1 - dist / (radius + 1)) for dist <= radius & clear LOS
            falloff_ek = jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - e_pair_dist / (blast_r + jnp.float32(1.0)))
            hit_ek = e_known[None, :] & (e_pair_dist <= blast_r) & e_pair_los
            dmg_ek = jnp.where(hit_ek, jnp.maximum(jnp.float32(4.0), he_pow * falloff_ek - e_armor[None, :, 0].astype(jnp.float32) * jnp.float32(0.5)), jnp.float32(0.0))
            e_tot_dmg = jnp.sum(dmg_ek, axis=1)  # (N,)
            e_hit_cnt = jnp.sum(hit_ek.astype(jnp.float32), axis=1)
            e_kill_est = jnp.sum(jnp.where(hit_ek & (dmg_ek >= e_hp_f[None, :] * jnp.float32(0.85)), jnp.float32(1.0), jnp.float32(0.0)), axis=1)

            # Friendly-fire penalty on all living allies within blast radius of target t
            ff_fall = jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - ae_dist / (blast_r + jnp.float32(1.0)))  # (N_a, N_e)
            ff_hit = a_alive[:, None] & (ae_dist <= blast_r)
            ff_pen = jnp.sum(jnp.where(ff_hit, he_pow * ff_fall * jnp.float32(4.0) + jnp.float32(60.0), jnp.float32(0.0)), axis=0)  # (N_e,)

            # Extra bonus for hitting entrenched enemies in cover or clusters of >= 2
            cov_bonus_he = jnp.where(e_cov_cur, jnp.float32(28.0), jnp.float32(0.0))
            cluster_bonus_he = jnp.maximum(jnp.float32(0.0), e_hit_cnt - jnp.float32(1.0)) * jnp.float32(55.0)
            he_sc = e_tot_dmg * jnp.float32(2.4) + e_kill_est * jnp.float32(85.0) + cov_bonus_he + cluster_bonus_he - ff_pen
            # Don't waste rare grenade if 0 expected value or friendly fire hits an ally
            he_sc = jnp.where(he_legal & (ff_pen <= jnp.float32(1.0)), he_sc, neg_inf)
        else:
            he_sc = jnp.full((n,), neg_inf, dtype=jnp.float32)

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat and (has_grenades or params.core_exact_he):
            from jaxcom.mechanics.core_he import CORE_HE_BLAST_RADIUS as _bf_r
            he_sc = _bf.he_scores(
                pos, e_pos, e_known, e_pair_dist, e_pair_los, a_pos, a_alive, local_u, state.unit_throwing[ally_ids[local_u]],
                tu, jnp.int32(0), he_legal, rules, neg_inf, _bf_r,
            )
        # --- V4 HOOK brutal_feat end ---
        # ---- 6. Reload Action Scoring (11+4N) ----
        reload_legal = u_mask[11 + 4 * n]
        if has_reload:
            empty_mag = ammo <= jnp.int32(0)
            low_mag = (ammo <= jnp.int32(1)) & (clip >= jnp.int32(4))
            # If empty & exposed AND can afford a 1-step move into cover + reload, defer reload by 1 step
            can_step_then_reload = tu >= jnp.int32(CORE_RELOAD_TU + 6)
            cur_exposed = exposure7[_WIN_CENTER] > jnp.float32(5.0)
            # Check if any adjacent tile has strictly lower exposure/cover
            adj_exp = exposure7[dir_to_win]
            adj_ok = u_mask[:8]
            better_cov_adj = jnp.any(adj_ok & (adj_exp < exposure7[_WIN_CENTER] - jnp.float32(8.0)))
            defer_to_cover = empty_mag & cur_exposed & can_step_then_reload & better_cov_adj
            reload_sc = jnp.where(
                empty_mag,
                jnp.where(defer_to_cover, jnp.float32(75.0), jnp.float32(145.0)),
                jnp.where(
                    low_mag & (~has_good_shot_now) & (~cur_exposed),
                    jnp.float32(58.0),
                    jnp.where(
                        (ammo < clip) & (~any_e_known) & (tu >= jnp.int32(CORE_RELOAD_TU)) & (tu <= jnp.int32(CORE_RELOAD_TU + 12)),
                        jnp.float32(34.0),
                        jnp.float32(-40.0),
                    ),
                ),
            )
            reload_sc = jnp.where(reload_legal, reload_sc, neg_inf)
        else:
            reload_sc = neg_inf

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat and has_reload:  # reloadAmmo() before every think, empty weapon only
            reload_sc = _bf.reload_score(ammo, reload_legal, neg_inf)
        # --- V4 HOOK brutal_feat end ---
        # ---- 7. Kneel / Stand Action Scoring (10) ----
        kneel_legal = u_mask[10]
        # Sniper loves kneeling (+35% acc!) when enemy is visible & can shoot right after kneeling!
        tu_after_kneel = tu - jnp.int32(4)
        can_shoot_after_kneel = (tu_after_kneel >= snap_tu) & (ammo > jnp.int32(0))
        any_e_in_wpn_los = jnp.any(u_can_see_e_from_c[_WIN_CENTER] & (d2_we[_WIN_CENTER] <= wpn_max_r2))
        sniper_wants_kneel = is_sniper & (~kneel) & any_e_in_wpn_los & (tu_after_kneel >= snap_tu) & (ammo > 0)
        rifle_wants_kneel = is_rifle & (~kneel) & u_adj_cov & any_e_in_wpn_los & (tu_after_kneel >= aimed_tu) & (ammo > 0)
        # Overwatch kneel: in cover with low remaining TU and an enemy known (not enough for good shot, hold cover!)
        overwatch_kneel = (~kneel) & u_adj_cov & any_e_known & (tu >= jnp.int32(4)) & (~has_good_shot_now) & (
            (is_sniper & (tu <= snap_tu + jnp.int32(8))) | (is_rifle & (tu <= snap_tu + jnp.int32(4)))
        )
        kneel_sc = jnp.where(
            sniper_wants_kneel,
            best_shoot_sc + jnp.float32(18.0),  # Kneel first, THEN take +35% sniper shot!
            jnp.where(
                rifle_wants_kneel,
                best_shoot_sc + jnp.float32(5.0),
                jnp.where(overwatch_kneel, jnp.float32(18.0), jnp.float32(-25.0)),
            ),
        )
        kneel_sc = jnp.where(kneel_legal & (~kneel), kneel_sc, neg_inf)
        # --- V4 HOOK brutal begin ---
        if params.core_brutal_v4:
            # In range and in sight with TU and ammo, yet the mask refuses the shot: no line of fire in this pose.
            shot_blocked = (
                u_can_see_e_from_c[_WIN_CENTER] & (d2_we[_WIN_CENTER] <= wpn_max_r2)
                & (tu >= snap_tu) & (ammo > 0) & (~snap_legal)
            )
            kneel_sc = pose_for_shot(
                state, ally_ids[local_u], enemy_ids, kneel, kneel_legal, kneel_sc, best_shoot_sc,
                jnp.maximum(snap_sc, jnp.maximum(aimed_sc, auto_sc)), shot_blocked, dist_cur, neg_inf,
            )
        # --- V4 HOOK brutal end ---

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat:  # kneel only before an aimed/auto shot (AIModule.cpp:3560-3564)
            _bf_melee = _bf.melee_score(e_known, d2_we[_WIN_CENTER], _bf_arm, tu, max_tu, rules, u_mask[13 + 4 * n], neg_inf) if params.core_melee else neg_inf
            kneel_sc = _bf.kneel_score(kneel, kneel_legal, kneel_sc, jnp.maximum(jnp.max(snap_sc), _bf_melee), jnp.max(aimed_sc), jnp.max(auto_sc), tu, aimed_tu, auto_tu, neg_inf)
        # --- V4 HOOK brutal_feat end ---
        # ---- 8. Tactical Tile Scoring Over All 49 Reachable Window Tiles -> 8 Move Directions ----
        # Exact shortest-path progress around walls & buildings from shared multi-source int16 BFS!
        e_d2_cur = jnp.where(e_known, d2_we[_WIN_CENTER], jnp.int32(999999))
        nearest_e_idx = jnp.argmin(e_d2_cur)
        nearest_e_y = e_pos[nearest_e_idx, 0].astype(jnp.float32)
        nearest_e_x = e_pos[nearest_e_idx, 1].astype(jnp.float32)

        bfs_d7 = bfs_dist_hw[wy, wx].astype(jnp.float32) * jnp.float32(0.1)  # tiles (10 = 1.0 tile)
        bfs_cur = bfs_d7[_WIN_CENTER]
        bfs_valid = bfs_cur < jnp.float32(1500.0)
        # Fallback Euclidean progress only if beyond BFS horizon (e.g. far corners of 60x60)
        goal_y = jnp.where(any_e_known, nearest_e_y, jnp.where(has_lse, lse_y, mid_face_y))
        goal_x = jnp.where(any_e_known, nearest_e_x, jnp.where(has_lse, lse_x, opp_face_x))
        euc_d7 = jnp.sqrt((wy.astype(jnp.float32) - goal_y) ** 2 + (wx.astype(jnp.float32) - goal_x) ** 2 + jnp.float32(1e-4))
        euc_prog7 = euc_d7[_WIN_CENTER] - euc_d7
        bfs_prog7 = jnp.where(bfs_d7 < jnp.float32(1500.0), bfs_cur - bfs_d7, jnp.float32(-20.0))
        progress7 = jnp.where(bfs_valid, bfs_prog7, euc_prog7)

        # Class-specific desired engagement distance when an enemy is visible!
        min_e_dist7 = jnp.min(jnp.where(e_known[None, :], dist_we, jnp.float32(99.0)), axis=1)  # (49,)
        # Sniper sweet spot: 10..20 tiles (penalize < 7)
        sniper_range_sc7 = jnp.where(
            (min_e_dist7 >= jnp.float32(10.0)) & (min_e_dist7 <= jnp.float32(20.0)),
            jnp.float32(20.0),
            jnp.where(min_e_dist7 < jnp.float32(7.0), -(jnp.float32(7.0) - min_e_dist7) * jnp.float32(6.5), jnp.float32(0.0)),
        )
        # Shotgun sweet spot: <= 4 tiles (strong approach gradient!)
        shotgun_range_sc7 = jnp.where(
            min_e_dist7 <= jnp.float32(4.5),
            jnp.float32(34.0),
            progress7 * jnp.float32(9.5),
        )
        # Rifle sweet spot: 5..15 tiles
        rifle_range_sc7 = jnp.where(
            (min_e_dist7 >= jnp.float32(5.0)) & (min_e_dist7 <= jnp.float32(15.0)),
            jnp.float32(10.0),
            progress7 * jnp.float32(5.0),
        )
        class_pos_sc7 = jnp.where(
            any_e_known,
            jnp.where(is_sniper, sniper_range_sc7, jnp.where(is_shotgun, shotgun_range_sc7, rifle_range_sc7)),
            progress7 * jnp.float32(11.0),
        )

        # --- V4 HOOK brutal begin ---
        if params.core_brutal_v4:
            class_pos_sc7 = advance_without_lof(
                class_pos_sc7, progress7, u_can_see_e_from_c & (d2_we <= wpn_max_r2), reach7, any_e_known,
                shot_blocked, _WIN_CENTER,
            )
        # --- V4 HOOK brutal end ---

        # Peek-and-shoot value from candidate tile c (if remaining TU after moving >= snap_tu and ammo > 0)
        can_shoot_from_c = (rem_tu_c >= snap_tu) & (ammo > jnp.int32(0))
        los_and_rng_ce = u_can_see_e_from_c & (d2_we <= wpn_max_r2)  # (49, N)
        # Approximate best expected shot score from tile c (accounts for Shotgun falloff + enemy cover + directional flank!)
        eff_pow_ce = jnp.maximum(f_min, wpn_pow - jnp.floor(jnp.maximum(jnp.float32(0.0), dist_we - f_start) * f_rate))
        # Fast hit estimate from tile c: base acc * dist_falloff * cover_mult
        base_hit_ce = jnp.clip(
            (fire.astype(jnp.float32) * snap_acc.astype(jnp.float32) / jnp.float32(10000.0))
            * jnp.where(adj_cov7[:, None], jnp.float32(1.10), jnp.float32(1.0))
            * jnp.where(e_cov_from_c, jnp.float32(0.75), jnp.float32(1.0))
            * jnp.clip(jnp.float32(1.12) - dist_we * jnp.float32(0.025), 0.20, 1.0),
            0.05, 0.95,
        )
        # Account for flanking behind/side of armored enemies from tile c
        e_arm_est = jnp.where(has_dir_armor, jnp.mean(e_armor.astype(jnp.float32), axis=-1), e_armor[:, 0].astype(jnp.float32))
        peek_dmg_ce = jnp.where(
            los_and_rng_ce,
            base_hit_ce * jnp.maximum(jnp.float32(1.0), eff_pow_ce - e_arm_est[None, :]) * threat_prio[None, :],
            jnp.float32(0.0),
        )
        best_peek_c = jnp.where(can_shoot_from_c, jnp.max(peek_dmg_ce, axis=1) * jnp.float32(2.3), jnp.float32(0.0))

        # Static Night tactical bonus: dark cover shooting into lit enemy (>9 tiles) is stealthy; open lit is risky!
        if is_night:
            has_lit_tgt_c = jnp.any(los_and_rng_ce & e_is_lit[None, :] & (d2_we > jnp.int32(81)), axis=1)
            night_sc7 = jnp.where(
                any_e_known,
                jnp.where((~is_lit7) & adj_cov7 & has_lit_tgt_c, jnp.float32(18.0), jnp.float32(0.0))
                - jnp.where(is_lit7 & (~adj_cov7) & (exposure7 > 0.0), jnp.float32(12.0), jnp.float32(0.0)),
                jnp.float32(0.0),
            )
        else:
            night_sc7 = jnp.float32(0.0)

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat:  # no light logic in brutalThink
            night_sc7 = jnp.float32(0.0)
        # --- V4 HOOK brutal_feat end ---
        # Cover & map quality score (reusing precomputed `core_static_score` + directional cover!)
        # Scale down passive cover hugging while scouting (no enemy visible) so squads advance briskly
        scout_cov_scale = jnp.where(any_e_known, jnp.float32(1.0), jnp.float32(0.45))
        cover_sc7 = (
            cov_vs_threats7 * jnp.float32(14.0) * cov_mult
            + jnp.where(adj_cov7, jnp.float32(7.0), jnp.float32(0.0)) * cov_mult * scout_cov_scale
            + ssc7 * jnp.where(is_sniper, jnp.float32(2.6), jnp.float32(1.2)) * scout_cov_scale
        )
        # Safety penalties (exposure + RF danger + shotgun/melee danger + TU spend cost)
        safety_pen7 = (
            exposure7 * jnp.float32(0.55) * cov_mult
            + rf_danger7 * jnp.float32(0.95) * rf_mult
            + shotgun_danger7
        )
        # Small TU cost preference so equidistant tiles prefer fewer steps; stamina awareness when enabled
        tu_pen7 = cost7.astype(jnp.float32) * jnp.float32(0.45)
        if has_stamina:
            low_en = state.unit_energy[ally_ids[local_u]].astype(jnp.float32) < jnp.float32(18.0)
            tu_pen7 = tu_pen7 + jnp.where(low_en, cost7.astype(jnp.float32) * jnp.float32(0.8), jnp.float32(0.0))

        # Empty-magazine units strongly prefer ducking into cover over peeking!
        peek_w = jnp.where(ammo > jnp.int32(0), jnp.float32(1.0), jnp.float32(0.0))
        tile_sc7 = class_pos_sc7 + best_peek_c * peek_w + cover_sc7 + night_sc7 - safety_pen7 - tu_pen7

        # Wall-sliding anti-stuck tie-break when exploring around a long central bulkhead:
        # If no reachable 7x7 tile gets meaningfully closer to goal than current tile, bias along North/South flank!
        max_prog = jnp.max(jnp.where(reach7, progress7, jnp.float32(-99.0)))
        stuck_wall = (~any_e_known) & (max_prog < jnp.float32(0.6))
        flank_sign = jnp.where(((local_u + state.turn_count // jnp.int32(6)) % jnp.int32(2)) == 0, jnp.float32(-1.0), jnp.float32(1.0))
        wall_slide7 = jnp.where(stuck_wall, (wy.astype(jnp.float32) - pos[0].astype(jnp.float32)) * flank_sign * jnp.float32(5.5), jnp.float32(0.0))
        tile_sc7 = tile_sc7 + wall_slide7

        # Compare each reachable non-center tile against staying put at center
        center_sc = tile_sc7[_WIN_CENTER]
        # Aggregate best reachable tile score per first move direction d in 0..7!
        valid_dest = reach7 & (fdir7 >= jnp.int32(0))
        dir_ids = jnp.arange(8, dtype=jnp.int32)[:, None]  # (8, 1)
        dir_match = valid_dest[None, :] & (fdir7[None, :] == dir_ids)  # (8, 49)
        best_dest_per_dir = jnp.max(jnp.where(dir_match, tile_sc7[None, :], neg_inf), axis=1)  # (8,)

        # Immediate step RF penalty on the 1-step tile itself (don't walk through lethal RF to reach cover!)
        imm_rf8 = rf_danger7[dir_to_win] * jnp.float32(0.55) * rf_mult
        # Anti-oscillation forward momentum when scouting (avoid 180-degree backtrack!)
        opp_dir = (facing + jnp.int32(4)) % jnp.int32(8)
        d_iota = jnp.arange(8, dtype=jnp.int32)
        rev_pen = jnp.where((~any_e_known) & (d_iota == opp_dir), jnp.float32(7.5), jnp.float32(0.0))
        fwd_bon = jnp.where((~any_e_known) & (d_iota == facing), jnp.float32(2.5), jnp.float32(0.0))

        # X-COM Overwatch TU Reserve: on early contact turns (turns <= 3) when already in cover,
        # hold snap_tu + 2 for reaction fire so opening contact is balanced and tactical; on later
        # sweep turns advance at full speed to prevent stalemates/draws!
        rem_tu_imm8 = tu - cost7[dir_to_win]
        ow_thresh = snap_tu + jnp.int32(2)
        early_ow = (state.turn_count <= jnp.int32(3)) & u_adj_cov & (~any_e_known) & (ammo > jnp.int32(0))
        breaks_ow8 = early_ow & (tu >= ow_thresh) & (rem_tu_imm8 < ow_thresh)
        ow_pen8 = jnp.where(breaks_ow8, jnp.float32(24.0), jnp.float32(0.0))

        # Relative move gain over staying put + base mobility incentive when exploring/repositioning
        move_gain8 = (best_dest_per_dir - center_sc) - imm_rf8 - rev_pen + fwd_bon - ow_pen8
        # Keep units advancing briskly when no enemy is visible and they still have TU!
        explore_drive = jnp.where(~any_e_known, jnp.float32(22.0), jnp.where(~has_good_shot_now, jnp.float32(10.0), jnp.float32(0.0)))
        move_sc8 = jnp.where(
            u_mask[:8] & (best_dest_per_dir > jnp.float32(-1e4)),
            move_gain8 + explore_drive,
            neg_inf,
        )

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat and params.core_stamina:  # energy 0 -> immobile (AIModule.cpp:3355)
            move_sc8 = jnp.where(state.unit_energy[ally_ids[local_u]] <= 0, neg_inf, move_sc8)
        # --- V4 HOOK brutal_feat end ---
        # ---- 9. Turn L/R Action Scoring (8..9) — face nearest threat/goal for overwatch & front armor ----
        want_dir = direction_from_delta(
            jnp.round(goal_y).astype(jnp.int32) - pos[0],
            jnp.round(goal_x).astype(jnp.int32) - pos[1],
        )
        diff_ccw = (facing - want_dir) % jnp.int32(8)
        diff_cw = (want_dir - facing) % jnp.int32(8)
        need_turn = (diff_ccw != jnp.int32(0)) & (state.team_step_count < jnp.int32(36))
        turn_left_better = need_turn & (diff_ccw <= diff_cw)
        turn_right_better = need_turn & (diff_cw < diff_ccw)
        # Only turn when low on TU (preparing overwatch) or no better move/shot available
        turn_base = jnp.where(any_e_known & (tu <= snap_tu), jnp.float32(12.0), jnp.float32(4.0))
        turn_sc2 = jnp.array([
            jnp.where(u_mask[8] & turn_left_better, turn_base, neg_inf),
            jnp.where(u_mask[9] & turn_right_better, turn_base, neg_inf),
        ], dtype=jnp.float32)

        # ---- 10. Optional Depth-Add Hooks (Melee slot 13+4N, Medikit slot 14+4N; 0 eqns when False!) ----
        extra_scores = jnp.full((6,), neg_inf, dtype=jnp.float32)
        # --- V4 HOOK lighting begin ---
        if eff_shade_v4 is not None and params.core_enable_flares:
            from jaxcom.mechanics.core_lighting import score_core_flare_action
            extra_scores = extra_scores.at[0].set(
                score_core_flare_action(
                    eff_shade_v4, pos, facing, tu, snap_tu, any_e_known, u_mask[12 + 4 * n], h, w, neg_inf,
                )
            )
        # --- V4 HOOK lighting end ---
        if has_melee:
            melee_legal = u_mask[13 + 4 * n]
            extra_scores = extra_scores.at[1].set(jnp.where(melee_legal, jnp.float32(115.0), neg_inf))
        if has_medikit:
            med_legal = u_mask[14 + 4 * n]
            extra_scores = extra_scores.at[2].set(jnp.where(med_legal, jnp.float32(110.0), neg_inf))

        # --- V4 HOOK brutal_feat begin ---
        if params.core_brutal_feat:  # no flares, no medikit (self-only in C++); stun rod scored like a firing mode
            extra_scores = extra_scores.at[0].set(neg_inf).at[2].set(neg_inf)
            if params.core_melee:
                extra_scores = extra_scores.at[1].set(_bf_melee)
        # --- V4 HOOK brutal_feat end ---
        # ---- Assemble Full Per-Unit Action Score Vector (18 + 4*N,) ----
        all_sc = jnp.concatenate([
            move_sc8,                                   # 0..7
            turn_sc2,                                   # 8..9
            jnp.array([kneel_sc], dtype=jnp.float32),   # 10
            snap_sc,                                    # 11..11+N-1
            aimed_sc,                                   # 11+N..11+2N-1
            auto_sc,                                    # 11+2N..11+3N-1
            he_sc,                                      # 11+3N..11+4N-1
            jnp.array([reload_sc], dtype=jnp.float32),  # 11+4N
            extra_scores,                               # 12+4N..17+4N
        ], axis=0)
        if k_per_u > all_sc.shape[0]:  # STAY (core_cpp_rules) etc.: never chosen by this AI
            all_sc = jnp.concatenate([all_sc, jnp.full((k_per_u - all_sc.shape[0],), neg_inf, dtype=jnp.float32)], axis=0)

        # Mask strictly by legal mask and unit active status
        all_sc = jnp.where(active & u_mask, all_sc, neg_inf)

        # Difficulty tactical noise (only Normal difficulty adds decision jitter; Veteran/Superhuman = 0!)
        if noise_std > 0.0:
            ku = jax.random.fold_in(key, local_u)
            jitter = jax.random.normal(ku, (k_per_u,), dtype=jnp.float32) * jnp.float32(noise_std)
            all_sc = jnp.where(active & u_mask, all_sc + jitter, neg_inf)

        best_la = jnp.argmax(all_sc)
        best_sc = all_sc[best_la]
        return best_la, best_sc

    best_las, best_scs = jax.vmap(_eval_unit)(jnp.arange(n, dtype=jnp.int32))  # (N,), (N,)

    # Pick highest-scoring unit across the squad (with tiny deterministic tie-break via rng)
    tie_eps = jax.random.uniform(key, (n,), dtype=jnp.float32) * jnp.float32(1e-3)
    unit_idx = jnp.argmax(best_scs + tie_eps)
    top_sc = best_scs[unit_idx]
    top_la = best_las[unit_idx]
    chosen_unit_act = unit_idx * jnp.int32(k_per_u) + top_la

    # End turn if no unit has a positive-value action (preserves remaining TU for overwatch / reaction fire!)
    end_thresh = jnp.float32(1.0)
    use_end = (top_sc <= end_thresh) | state.done | (~mask[chosen_unit_act])
    return jnp.where(use_end, jnp.int32(end_act), chosen_unit_act).astype(jnp.int32)
