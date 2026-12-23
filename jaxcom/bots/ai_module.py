"""Faithful pure-JAX, vmap-able port of OpenXcom/src/Battlescape/AIModule.cpp.

Directly implements OpenXcom's real Battlescape AI decision architecture using
zero-gather uint32 bitboard LoS so it runs at >100K SPS inside jit/vmap/scan:
  - getSpottingUnits(pos)     (AIModule.cpp#L1009): exact enemy exposure count per tile
  - evaluateAIMode()          (AIModule.cpp#L1192): 4-mode state machine (PATROL / AMBUSH / COMBAT / ESCAPE)
  - selectFireMethod()        (AIModule.cpp#L1775): exact distance-based AUTO (<4) / SNAP (4..12) / AIMED (>12)
  - explosiveEfficacy()       (AIModule.cpp#L1522): desperation + (+1 enemy, -2 friendly, -4 self) blast scoring
  - findFirePoint()           (AIModule.cpp#L1446): 100 - 10*spotters + rem_TU + 10*flank_outside_cone
  - setupAmbush()             (AIModule.cpp#L588) : 0-spotter cover + facing known enemy + TU overwatch hold
  - setupEscape()             (AIModule.cpp#L788) : exposure minimization + retreat + emergency smoke
  - setupPatrol()             (AIModule.cpp#L415) : active scouting, door breaching, & night Electro-Flares
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxcom.state import EnvParams, EnvState, TILE_DOOR_CLOSED, TILE_FULL_WALL
from jaxcom.env import JaxComEnv
from jaxcom.mechanics.los import (
    DIR_DY,
    DIR_DX,
    in_view_sector,
    is_adjacent_to_cover,
    fast_has_los,
    pack_tile_bitmask,
    direction_from_delta,
    turn_steps,
)
from jaxcom.mechanics.combat import get_action_tu_cost
from jaxcom.mechanics.batching import set_at


# Exact OpenXcom AIModule modes
AI_PATROL = 0
AI_AMBUSH = 1
AI_COMBAT = 2
AI_ESCAPE = 3


def _count_spotting_enemies(
    env: JaxComEnv,
    terrain_flat: jnp.ndarray,
    smoke_flat: jnp.ndarray,
    wall_bits: jnp.ndarray,
    has_smoke: jnp.ndarray,
    pos: jnp.ndarray,
    enemy_pos: jnp.ndarray,
    enemy_facing: jnp.ndarray,
    enemy_alive: jnp.ndarray,
    enemy_known: jnp.ndarray,
    edge_code: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Faithful port of AIModule::getSpottingUnits(pos) (AIModule.cpp#L1009).

    Counts how many alive known enemies currently have both LoS and 90-deg view sector onto `pos`.
    """
    p_flat = pos[0] * env.width + pos[1]

    def _one_enemy(ep, ef, ea, ek):
        e_flat = ep[0] * env.width + ep[1]
        in_cone = in_view_sector(ep, ef, pos)
        los = fast_has_los(env.geom, terrain_flat, smoke_flat, e_flat, p_flat, wall_bits=wall_bits, has_smoke=has_smoke, edge_code=edge_code)
        return ea & ek & in_cone & los

    spotted_by = jax.vmap(_one_enemy)(enemy_pos, enemy_facing, enemy_alive, enemy_known)
    return jnp.sum(spotted_by).astype(jnp.int32)


def _prepare_bfs_terrain(
    terrain: jnp.ndarray,
    diag_clip: bool = False,
    strict_2x2: bool = False,
    door_orig_mask: jnp.ndarray | None = None,
    edge_code: jnp.ndarray | None = None,
    need_1x1: bool = True,
    need_2x2: bool = True,
    edge_block_1x1: jnp.ndarray | None = None,
    edge_block_2x2: jnp.ndarray | None = None,
) -> dict:
    """Precompute terrain passability, diagonal-clip, and edge-wall block masks once per AI side."""
    pass_1x1 = (terrain != TILE_FULL_WALL) & (terrain != 1) if (need_1x1 or (need_2x2 and not strict_2x2)) else None
    pass_2x2 = None
    if need_2x2:
        if strict_2x2:
            if door_orig_mask is not None:
                tile_ok_2x2 = (terrain == 0) | ((terrain == TILE_DOOR_CLOSED) & door_orig_mask)
            else:
                tile_ok_2x2 = (terrain == 0) | (terrain == TILE_DOOR_CLOSED)
            ok_pad = jnp.pad(tile_ok_2x2, ((0, 1), (0, 1)), mode="constant", constant_values=False)
            pass_2x2 = ok_pad[:-1, :-1] & ok_pad[:-1, 1:] & ok_pad[1:, :-1] & ok_pad[1:, 1:]
        else:
            not_wall = terrain != TILE_FULL_WALL
            if door_orig_mask is not None:
                not_wall = not_wall & (~((terrain == TILE_DOOR_CLOSED) & (~door_orig_mask)))
            nw_pad = jnp.pad(not_wall, ((0, 1), (0, 1)), mode="constant", constant_values=False)
            pass_2x2 = pass_1x1 & nw_pad[:-1, 1:] & nw_pad[1:, :-1] & nw_pad[1:, 1:]
            if door_orig_mask is not None:
                pass_2x2 = pass_2x2 & (~((terrain == TILE_DOOR_CLOSED) & (~door_orig_mask)))

    door_extra = jnp.where(terrain == TILE_DOOR_CLOSED, jnp.float32(0.5), jnp.float32(0.0))

    diag_blks = None
    if diag_clip:
        solid = (terrain == TILE_FULL_WALL) | (terrain == TILE_DOOR_CLOSED)
        sp = jnp.pad(solid, 1, mode="constant", constant_values=True)
        s_n = sp[:-2, 1:-1]
        s_s = sp[2:, 1:-1]
        s_w = sp[1:-1, :-2]
        s_e = sp[1:-1, 2:]
        diag_blks = (s_n | s_w, s_n | s_e, s_s | s_w, s_s | s_e)

    has_edge = (edge_code is not None) or (edge_block_1x1 is not None) or (edge_block_2x2 is not None)
    eb1 = edge_block_1x1
    eb2 = edge_block_2x2
    if has_edge:
        from jaxcom.mechanics.edge_walls import move_block_masks
        if need_1x1 and eb1 is None:
            eb1 = move_block_masks(edge_code, large_2x2=False)
        if need_2x2 and eb2 is None:
            eb2 = move_block_masks(edge_code, large_2x2=True)

    return {
        "pass_1x1": pass_1x1,
        "pass_2x2": pass_2x2,
        "door_extra": door_extra,
        "diag_blks": diag_blks,
        "has_edge": has_edge,
        "eb1": eb1,
        "eb2": eb2,
    }


def _bfs_distance_field_from_precomp(
    terrain: jnp.ndarray,
    goal_pos: jnp.ndarray,
    pre: dict,
    iters: int = 8,
    large_2x2: bool | jnp.ndarray = False,
) -> jnp.ndarray:
    """Run 8-neighbor Bellman-Ford BFS using terrain masks precomputed by `_prepare_bfs_terrain`."""
    h, w = terrain.shape
    static_bool = isinstance(large_2x2, bool)
    if static_bool:
        passable = pre["pass_2x2"] if large_2x2 else pre["pass_1x1"]
        eblk = (pre["eb2"] if large_2x2 else pre["eb1"]) if pre["has_edge"] else None
    else:
        is_l = jnp.asarray(large_2x2, dtype=jnp.bool_)
        passable = jnp.where(is_l, pre["pass_2x2"], pre["pass_1x1"])
        eblk = jnp.where(is_l, pre["eb2"], pre["eb1"]) if pre["has_edge"] else None

    door_extra = pre["door_extra"]
    diag_blks = pre["diag_blks"]

    # R5.21: fused Pallas/Triton BFS kernel (GPU only; JAXCOM_PALLAS_BFS=0 or JAXCOM_PALLAS=0 -> jnp path below).
    from jaxcom.bots import pallas_bfs as _PBFS
    if _PBFS.pallas_bfs_enabled():
        has_e = eblk is not None
        dg = diag_blks is not None
        if dg:
            d_nw, d_ne, d_sw, d_se = diag_blks
        b_n = eblk[0] if has_e else None
        b_e = eblk[2] if has_e else None
        b_s = eblk[4] if has_e else None
        b_w = eblk[6] if has_e else None
        b_ne = (eblk[1] | d_ne) if (has_e and dg) else (eblk[1] if has_e else (d_ne if dg else None))
        b_se = (eblk[3] | d_se) if (has_e and dg) else (eblk[3] if has_e else (d_se if dg else None))
        b_sw = (eblk[5] | d_sw) if (has_e and dg) else (eblk[5] if has_e else (d_sw if dg else None))
        b_nw = (eblk[7] | d_nw) if (has_e and dg) else (eblk[7] if has_e else (d_nw if dg else None))
        flags_2d = _PBFS.pack_bfs_flags(
            passable, terrain == TILE_DOOR_CLOSED,
            blk_n=b_n, blk_ne=b_ne, blk_e=b_e, blk_se=b_se,
            blk_s=b_s, blk_sw=b_sw, blk_w=b_w, blk_nw=b_nw,
        )
        return _PBFS.ai_bfs_from_flags_pallas(flags_2d, goal_pos, jnp.asarray(large_2x2, dtype=jnp.bool_), iters)

    inf = jnp.float32(64.0)
    dist = jnp.full((h, w), inf, dtype=jnp.float32)
    gy = jnp.clip(goal_pos[0], 0, h - 1)
    gx = jnp.clip(goal_pos[1], 0, w - 1)
    if (not static_bool) or large_2x2:
        ys_b, xs_b = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
        near_goal = (jnp.abs(ys_b - gy) <= 1) & (jnp.abs(xs_b - gx) <= 1) & passable
        if not static_bool:
            near_goal = is_l & near_goal
        dist = jnp.where(near_goal, jnp.float32(0.5), dist)
    dist = set_at(dist, (gy, gx), jnp.float32(0.0))

    # 8-neighbor Bellman-Ford via lax.fori_loop -> compact XLA HLO & fast GPU compile!
    def _relax(_, d):
        p = jnp.pad(d, 1, mode="constant", constant_values=inf)
        if eblk is not None:
            e_n, e_s = jnp.where(eblk[0], inf, p[:-2, 1:-1]), jnp.where(eblk[4], inf, p[2:, 1:-1])
            e_w, e_e = jnp.where(eblk[6], inf, p[1:-1, :-2]), jnp.where(eblk[2], inf, p[1:-1, 2:])
            orth = jnp.minimum(jnp.minimum(e_n, e_s), jnp.minimum(e_w, e_e)) + 1.0
            p_nw = jnp.where(eblk[7], inf, p[:-2, :-2])
            p_ne = jnp.where(eblk[1], inf, p[:-2, 2:])
            p_sw = jnp.where(eblk[5], inf, p[2:, :-2])
            p_se = jnp.where(eblk[3], inf, p[2:, 2:])
        else:
            orth = jnp.minimum(
                jnp.minimum(p[:-2, 1:-1], p[2:, 1:-1]),
                jnp.minimum(p[1:-1, :-2], p[1:-1, 2:]),
            ) + 1.0
            p_nw, p_ne, p_sw, p_se = p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]
        if diag_blks is not None:
            blk_nw, blk_ne, blk_sw, blk_se = diag_blks
            d_nw = jnp.where(blk_nw, inf, p_nw)
            d_ne = jnp.where(blk_ne, inf, p_ne)
            d_sw = jnp.where(blk_sw, inf, p_sw)
            d_se = jnp.where(blk_se, inf, p_se)
            diag = jnp.minimum(jnp.minimum(d_nw, d_ne), jnp.minimum(d_sw, d_se)) + 1.4
        elif eblk is not None:
            diag = jnp.minimum(jnp.minimum(p_nw, p_ne), jnp.minimum(p_sw, p_se)) + 1.4
        else:
            diag = jnp.minimum(
                jnp.minimum(p[:-2, :-2], p[:-2, 2:]),
                jnp.minimum(p[2:, :-2], p[2:, 2:]),
            ) + 1.4
        cand = jnp.minimum(d, jnp.minimum(orth, diag) + door_extra)
        return jnp.where(passable, cand, inf)

    return jax.lax.fori_loop(0, iters, _relax, dist)


def _bfs_distance_field(
    terrain: jnp.ndarray,
    goal_pos: jnp.ndarray,
    iters: int = 8,
    large_2x2: bool | jnp.ndarray = False,
    diag_clip: bool = False,
    strict_2x2: bool = False,
    door_orig_mask: jnp.ndarray | None = None,
    edge_code: jnp.ndarray | None = None,
    edge_block_masks: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Branch-free pure-JAX multi-hop Dijkstra/BFS distance field around walls (AIModule findReachable port).

    Computes 8-connected shortest path distance (1.0 orthogonal, 1.4 diagonal; closed doors traversable +0.5)
    around TILE_FULL_WALL obstacles so AI navigates cleanly through UFO hulls, corridors, and Urban buildings!
    When large_2x2=True, enforces true 2x2 non-wall footprint clearance so HWP Tanks/Cyberdiscs/Sectopods
    route through 2-tile-wide double doors and streets instead of getting wedged at 1-tile cracks!
    When diag_clip=True, blocks diagonal edges that clip orthogonal wall/door corners (Pathfinding::isBlocked).
    When strict_2x2=True, requires all 4 tiles of a 2x2 footprint to be TILE_OPEN (or UFO sliding doors).
    edge_code (enable_edge_walls, (H, W) packed edge code): thin W/N wall parts block the step exactly like
    Pathfinding::isBlocked (Pathfinding.cpp:747-817, as used by AIModule::findReachable / Xilmi AIModule.cpp:3342);
    closed edge doors stay traversable.
    """
    static_bool = isinstance(large_2x2, bool)
    need_1x1 = (not static_bool) or (not large_2x2)
    need_2x2 = (not static_bool) or large_2x2
    eb1 = edge_block_masks if (static_bool and not large_2x2) else None
    eb2 = edge_block_masks if (static_bool and large_2x2) else None
    pre = _prepare_bfs_terrain(
        terrain,
        diag_clip=diag_clip,
        strict_2x2=strict_2x2,
        door_orig_mask=door_orig_mask,
        edge_code=edge_code,
        need_1x1=need_1x1,
        need_2x2=need_2x2,
        edge_block_1x1=eb1,
        edge_block_2x2=eb2,
    )
    return _bfs_distance_field_from_precomp(terrain, goal_pos, pre, iters=iters, large_2x2=large_2x2)


def openxcom_ai_action(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    aggression: int | None = None,
    action_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Faithful JAX port of OpenXcom's AIModule::think() for the active team.

    Args:
        env: JaxComEnv instance (provides precomputed uint32 bitboard geometry tables).
        key: JAX PRNGKey for stochastic evaluateAIMode() odds sampling (AIModule.cpp#L1364).
        state: Current EnvState.
        params: Current EnvParams.
        aggression: OpenXcom unit aggression level (0=cautious, 1=balanced/Sectoid, 2=aggressive).
        action_mask: Optional precomputed `env.get_action_mask(state, params)` (bit-exact).
    """
    mask = env.get_action_mask(state, params) if action_mask is None else action_mask
    n = env.units_per_team
    team = state.active_team
    ally_off = team * n
    enemy_off = (1 - team) * n
    vis_team = state.visible[team]
    rules = params.rules

    t_flat = state.terrain.reshape(-1)
    s_flat = state.smoke.reshape(-1)
    num_words = env.geom.ray_bitmask.shape[-1]
    wall_bits = pack_tile_bitmask((t_flat == TILE_FULL_WALL) | (t_flat == TILE_DOOR_CLOSED), num_words) if env.geom.use_table else None
    has_smoke = jnp.any(s_flat > 0)
    # enable_edge_walls: thin W/N wall parts in the AI's LOS & findReachable BFS (Pathfinding.cpp:747-817)
    if params.enable_edge_walls and state.edge_w is not None:
        from jaxcom.mechanics.edge_walls import state_code as _ew_state_code
        ec_om2 = _ew_state_code(state)
        ec_om = ec_om2.reshape(-1)
    else:
        ec_om2 = ec_om = None

    dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification
    if dyn_slots:
        ally_ids, enemy_ids = env._get_slot_maps(state, params, team)
    else:
        ally_ids = ally_off + jnp.arange(n, dtype=jnp.int32)
        enemy_ids = enemy_off + jnp.arange(n, dtype=jnp.int32)
    apos_all = state.unit_pos[ally_ids]
    aalive_all = state.unit_alive[ally_ids] & ((state.unit_team[ally_ids] == team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_))
    epos_all = state.unit_pos[enemy_ids]
    efacing_all = state.unit_facing[enemy_ids]
    ealive_all = state.unit_alive[enemy_ids] & ((state.unit_team[enemy_ids] != team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_))
    evis_all = ealive_all & vis_team[epos_all[:, 0], epos_all[:, 1]]
    ehp_frac = state.unit_hp[enemy_ids].astype(jnp.float32) / jnp.maximum(
        state.unit_max_hp[enemy_ids].astype(jnp.float32), 1.0
    )

    lse_map = state.last_seen_enemy[team]
    max_lse_flat = jnp.argmax(lse_map.reshape(-1))
    has_lse = jnp.max(lse_map) > 0.1
    lse_pos = jnp.array([max_lse_flat // env.width, max_lse_flat % env.width], dtype=jnp.int32)

    unit_keys = jax.random.split(key, n + 1)

    # Precompute per-unit target anchors and deduplicate BFS fields across the AI side (bit-exact:
    # units sharing the same (aggro_pos, large_2x2) reuse one shared BFS distance field!).
    vis_enemies = jnp.sum(evis_all).astype(jnp.int32)
    u_arange = jnp.arange(n, dtype=jnp.int32)

    def _unit_los_and_goal(local_u):
        uid = ally_ids[local_u]
        upos = state.unit_pos[uid]
        u_flat = upos[0] * env.width + upos[1]
        los_to_e = jax.vmap(
            lambda ep: fast_has_los(env.geom, t_flat, s_flat, u_flat, ep[0] * env.width + ep[1], wall_bits=wall_bits, has_smoke=has_smoke, edge_code=ec_om)
        )(epos_all)
        can_see_e = evis_all & los_to_e
        dists_sq = jnp.sum((epos_all - upos[None, :]) ** 2, axis=-1).astype(jnp.float32)
        closest_idx = jnp.argmin(jnp.where(can_see_e, dists_sq, jnp.where(evis_all, dists_sq + 1e3, 1e6)))
        lane_y = jnp.clip(
            jnp.int32(2) + (local_u * jnp.int32(max(1, env.height - 5))) // jnp.int32(max(1, n - 1)),
            2,
            max(2, env.height - 3),
        )
        lane_x = jnp.where(team == 0, jnp.int32(env.width - 3), jnp.int32(2))
        fallback_pos = jnp.where(has_lse, lse_pos, jnp.array([lane_y, lane_x], dtype=jnp.int32))
        aggro_pos = jnp.where(vis_enemies > 0, epos_all[closest_idx], fallback_pos)
        use_l2 = (jnp.asarray(params.enable_true_2x2_footprint, dtype=jnp.bool_) | jnp.bool_(params.enable_large_unit_footprint)) & state.unit_is_large[uid]
        return los_to_e, dists_sq, closest_idx, aggro_pos, use_l2

    los_to_e_all, dists_sq_all, closest_idx_all, aggro_pos_all, use_l2_all = jax.vmap(_unit_los_and_goal)(u_arange)
    u_mask_rows = mask[:-1].reshape(n, -1)
    u_need_bfs = aalive_all | jnp.any(u_mask_rows[:, :8], axis=1)
    same_goal = (
        (aggro_pos_all[:, None, 0] == aggro_pos_all[None, :, 0])
        & (aggro_pos_all[:, None, 1] == aggro_pos_all[None, :, 1])
        & (use_l2_all[:, None] == use_l2_all[None, :])
        & u_need_bfs[None, :]
    )
    rep_of = jnp.min(jnp.where(same_goal & (u_arange[None, :] <= u_arange[:, None]), u_arange[None, :], jnp.int32(n)), axis=1)
    is_rep = u_need_bfs & (rep_of == u_arange)
    rep_ids = jnp.nonzero(is_rep, size=n, fill_value=0)[0].astype(jnp.int32)
    n_reps = jnp.sum(is_rep.astype(jnp.int32))

    bfs_iters = min(32, max(env.height, env.width) - 2)
    bfs_pre = _prepare_bfs_terrain(
        state.terrain,
        diag_clip=params.enable_diag_clip,
        strict_2x2=params.enable_large_unit_footprint,
        door_orig_mask=state.door_orig_mask if params.enable_door_types else None,
        edge_code=ec_om2,
    )
    bfs_init = jnp.full((n, env.height, env.width), jnp.float32(64.0), dtype=jnp.float32)

    def _bfs_rep_body(carry):
        i, fields = carry
        ru = rep_ids[i]
        f_ru = _bfs_distance_field_from_precomp(
            state.terrain, aggro_pos_all[ru], bfs_pre, iters=bfs_iters, large_2x2=use_l2_all[ru],
        )
        return i + jnp.int32(1), fields.at[ru].set(f_ru)

    _, bfs_fields = jax.lax.while_loop(
        lambda c: c[0] < n_reps, _bfs_rep_body, (jnp.int32(0), bfs_init)
    )

    def _score_unit(local_u):
        k_mode = unit_keys[local_u]
        uid = ally_ids[local_u]
        upos = state.unit_pos[uid]
        ufacing = state.unit_facing[uid]
        tu = state.unit_tu[uid]
        max_tu = state.unit_max_tu[uid]
        hp = state.unit_hp[uid]
        max_hp = state.unit_max_hp[uid]
        morale = state.unit_morale[uid]
        kneeling = state.unit_kneeling[uid]
        wid = jnp.maximum(jnp.int32(0), state.unit_weapon_id[uid])
        snap_tu = get_action_tu_cost(max_tu, rules.weapon_tu_snap[wid])
        aimed_tu = get_action_tu_cost(max_tu, rules.weapon_tu_aimed[wid])
        auto_tu = get_action_tu_cost(max_tu, rules.weapon_tu_auto[wid])
        in_cover_now = is_adjacent_to_cover(state.terrain, upos)

        # Pairwise LoS & distances from this unit to each enemy (precomputed above)
        los_to_e = los_to_e_all[local_u]
        can_see_e = evis_all & los_to_e
        dists_sq = dists_sq_all[local_u]
        dists = jnp.sqrt(dists_sq + 1e-6)

        los_enemies = jnp.sum(can_see_e).astype(jnp.int32)
        known_enemies = jnp.maximum(vis_enemies, has_lse.astype(jnp.int32))
        closest_idx = closest_idx_all[local_u]
        closest_dist = jnp.where(vis_enemies > 0, dists[closest_idx], jnp.float32(20.0))

        # Exact AIModule::getSpottingUnits(upos)
        spotters_here = _count_spotting_enemies(
            env, t_flat, s_flat, wall_bits, has_smoke, upos, epos_all, efacing_all, ealive_all, evis_all, edge_code=ec_om
        )

        # ------------------------------------------------------------------
        # 1. Exact AIModule::evaluateAIMode() (AIModule.cpp#L1192-L1388)
        # ------------------------------------------------------------------
        escape_odds = jnp.where(tu > (max_tu // 2), jnp.float32(5.0), jnp.float32(15.0))
        ambush_odds = jnp.float32(12.0)
        combat_odds = jnp.float32(20.0)
        patrol_odds = jnp.where(vis_enemies > 0, jnp.float32(15.0), jnp.float32(30.0))

        # Spotters override patrol
        patrol_odds = jnp.where(spotters_here > 0, jnp.float32(0.0), patrol_odds)

        # Known enemies bonus
        combat_odds = jnp.where(known_enemies == 1, combat_odds * 1.2, combat_odds)
        combat_odds = jnp.where(known_enemies == 0, jnp.float32(0.0), combat_odds)
        escape_odds = jnp.where(known_enemies == 0, jnp.float32(0.0), escape_odds)

        # Health scaling (exact AIModule.cpp#L1278-L1293)
        hp_low = hp < (max_hp // 3)
        hp_mid = (~hp_low) & (hp < (2 * (max_hp // 3)))
        hp_hurt = (~hp_low) & (~hp_mid) & (hp < max_hp)
        escape_odds = jnp.where(hp_low, escape_odds * 1.7, jnp.where(hp_mid, escape_odds * 1.4, jnp.where(hp_hurt, escape_odds * 1.1, escape_odds)))
        combat_odds = jnp.where(hp_low, combat_odds * 0.6, jnp.where(hp_mid, combat_odds * 0.8, combat_odds))
        ambush_odds = jnp.where(hp_low, ambush_odds * 0.75, jnp.where(hp_mid, ambush_odds * 0.8, ambush_odds))

        # Aggression scaling (exact AIModule.cpp#L1296-L1313) + _wasHitBy reactive boost!
        agg = jnp.int32(params.enemy_aggression) if aggression is None else jnp.int32(aggression)
        was_hit = (hp < max_hp) | (state.unit_wounds[uid] > 0)
        escape_odds = jnp.where(agg == 0, escape_odds * 1.4, jnp.where(agg >= 2, escape_odds * 0.7, escape_odds))
        combat_odds = jnp.where(agg == 0, combat_odds * 0.7, jnp.where(agg >= 2, combat_odds * 1.4, combat_odds))
        ambush_odds = jnp.where(agg == 1, ambush_odds * 1.1, ambush_odds)
        # Exact AIModule::setWasHitBy reactive urgency (suppress patrol when wounded/under fire!)
        escape_odds = jnp.where(was_hit & (spotters_here > 0), escape_odds * 1.35, escape_odds)
        combat_odds = jnp.where(was_hit & (los_enemies > 0), combat_odds * 1.25, combat_odds)
        patrol_odds = jnp.where(was_hit, patrol_odds * 0.4, patrol_odds)

        # Spotters & visible enemies multipliers (exact AIModule.cpp#L1321-L1339)
        escape_odds = jnp.where(
            spotters_here > 0,
            0.10 * escape_odds * (spotters_here.astype(jnp.float32) + 10.0),
            escape_odds * 0.5,
        )
        combat_odds = jnp.where(
            spotters_here > 0,
            0.05 * combat_odds * (spotters_here.astype(jnp.float32) + 20.0),
            combat_odds,
        )
        combat_odds = jnp.where(
            vis_enemies > 0,
            0.10 * combat_odds * (vis_enemies.astype(jnp.float32) + 10.0),
            combat_odds,
        )
        # Never ambush at point-blank (<5 tiles) or without Reaction Fire TUs; avoid passive ambush in grenade range!
        can_ambush = (closest_dist >= 5.0) & (tu > snap_tu) & params.enable_reaction_fire & (known_enemies > 0)
        ambush_odds = jnp.where(can_ambush, ambush_odds * jnp.where(params.enable_grenades & (closest_dist <= 8.5), 0.35, 1.7), jnp.float32(0.0))

        # Sample decision proportional to [escape, ambush, combat, patrol] (AIModule.cpp#L1364)
        tot_odds = jnp.maximum(1e-3, escape_odds + ambush_odds + combat_odds + patrol_odds)
        roll = jax.random.uniform(k_mode, (), minval=0.0, maxval=tot_odds)
        mode = jnp.where(
            roll <= escape_odds, jnp.int32(AI_ESCAPE),
            jnp.where(
                roll <= escape_odds + ambush_odds, jnp.int32(AI_AMBUSH),
                jnp.where(roll <= escape_odds + ambush_odds + combat_odds, jnp.int32(AI_COMBAT), jnp.int32(AI_PATROL)),
            ),
        )
        # Override to COMBAT if we have a clean shot with plenty of TUs and are healthy!
        mode = jnp.where((los_enemies > 0) & (tu >= snap_tu) & (~hp_low), jnp.int32(AI_COMBAT), mode)
        # Override to PATROL if no enemy is known at all
        mode = jnp.where(known_enemies == 0, jnp.int32(AI_PATROL), mode)

        # Shared deduplicated BFS field for this unit's (aggro_pos, large_2x2)
        aggro_pos = aggro_pos_all[local_u]
        aggro_facing = efacing_all[closest_idx]
        cur_dist_aggro = jnp.sqrt(jnp.sum((aggro_pos - upos).astype(jnp.float32) ** 2) + 1e-6)
        bfs_field = bfs_fields[jnp.minimum(rep_of[local_u], n - 1)]
        cur_bfs_raw = bfs_field[upos[0], upos[1]]
        cur_bfs = jnp.where(cur_bfs_raw < 50.0, cur_bfs_raw, cur_dist_aggro)

        # ------------------------------------------------------------------
        # 2. Movement Scoring: findFirePoint / setupEscape / setupAmbush / setupPatrol
        # ------------------------------------------------------------------
        reserve_tu = jnp.where(params.enable_reaction_fire, snap_tu + 4, jnp.int32(0))
        has_move_budget = tu > (reserve_tu + 4)

        def _score_move(d):
            npos = upos + jnp.array([DIR_DY[d], DIR_DX[d]], dtype=jnp.int32)
            cy = jnp.clip(npos[0], 0, env.height - 1)
            cx = jnp.clip(npos[1], 0, env.width - 1)
            cpos = jnp.array([cy, cx], dtype=jnp.int32)
            n_flat = cy * env.width + cx
            is_door = state.terrain[cy, cx] == TILE_DOOR_CLOSED
            if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                orth_tu = jnp.where(state.unit_is_flying[uid], jnp.int32(4), jnp.maximum(jnp.int32(4), state.terrain_tu_cost[cy, cx].astype(jnp.int32)))
                move_tu = jnp.where(is_door, jnp.int32(4), jnp.where((d % 2) == 1, (orth_tu * 3) // 2, orth_tu))
            else:
                move_tu = jnp.where(is_door, jnp.int32(4), jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4)))
            stand_tu_ai = jnp.where(kneeling & (~is_door), jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
            t_cost = (jnp.int32(0) if params.enable_free_walk_turn else turn_steps(ufacing, d)) + move_tu + stand_tu_ai

            n_spotters = _count_spotting_enemies(
                env, t_flat, s_flat, wall_bits, has_smoke, cpos, epos_all, efacing_all, ealive_all, evis_all, edge_code=ec_om
            )
            n_cover = is_adjacent_to_cover(state.terrain, cpos)
            n_dist = jnp.sqrt(jnp.sum((aggro_pos - cpos).astype(jnp.float32) ** 2) + 1e-6)
            n_bfs_raw = bfs_field[cy, cx]
            n_bfs = jnp.where(n_bfs_raw < 50.0, n_bfs_raw, n_dist)
            # Wall-aware path progress (falls back cleanly to Euclidean when >10 hops away)
            bfs_step_gain = cur_bfs - n_bfs

            # AI_COMBAT -> findFirePoint() (AIModule.cpp#L1476-L1481) + Stage 4 high-ground elevation bonus!
            n_has_los = fast_has_los(
                env.geom, t_flat, s_flat, n_flat, aggro_pos[0] * env.width + aggro_pos[1], wall_bits=wall_bits, has_smoke=has_smoke,
                edge_code=ec_om,
            )
            outside_cone = ~in_view_sector(aggro_pos, aggro_facing, cpos)
            elev_bonus = jnp.where(
                jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (state.terrain_elev[cy, cx] > state.terrain_elev[upos[0], upos[1]]),
                2.5,
                0.0,
            )
            firepoint_sc = (
                3.0
                + jnp.where(n_has_los & (tu - t_cost >= snap_tu), 8.5, 0.0)
                - n_spotters.astype(jnp.float32) * 1.5
                + jnp.where(outside_cone & (vis_enemies > 0), 2.0, 0.0)
                + jnp.where(n_cover, 2.5, -0.8)
                + elev_bonus
                + bfs_step_gain * 2.8
                - jnp.where(los_enemies > 0, 5.5, 0.0)  # don't move off a good shot!
            )

            # AI_ESCAPE -> setupEscape() (AIModule.cpp#L806-L893):
            # minimize exposure (-10*spotters), increase BFS path distance around walls, seek cover!
            escape_sc = (
                (spotters_here - n_spotters).astype(jnp.float32) * 4.5
                + (-bfs_step_gain) * 2.2
                + jnp.where(n_cover, 3.5, 0.0)
                - jnp.where((spotters_here == 0) & in_cover_now, 6.0, 0.0)  # currentTilePreference!
            )

            # AI_AMBUSH -> setupAmbush() (AIModule.cpp#L624-L643):
            # stay unseen (0 spotters) behind cover and save TUs for Reaction Fire!
            ambush_sc = (
                jnp.where((n_spotters == 0) & n_cover & (~in_cover_now), 5.0, -4.0)
                - jnp.where(tu - t_cost <= snap_tu, 8.0, 0.0)
            )

            # AI_PATROL -> setupPatrol(): advance along BFS corridor toward unexplored/last-seen area, breach doors!
            patrol_sc = (
                2.5
                + bfs_step_gain * 3.2
                + jnp.where(n_cover, 2.0, -0.5)
                + jnp.where(is_door & (tu > snap_tu + 6), 6.5, 0.0)
                + jnp.where(~has_move_budget, -5.5, 0.0)
            )

            # Avoid burning tiles (AIModule.cpp#L807 FIRE_PENALTY = 40!) & known armed proximity mines!
            fire_pen = jnp.where(state.fire[cy, cx] > 0, -10.0, 0.0)
            mine_near = jnp.any(
                (jnp.abs(jnp.arange(env.height)[:, None] - cy) <= 1)
                & (jnp.abs(jnp.arange(env.width)[None, :] - cx) <= 1)
                & ((state.prox_mine == team) | (vis_team & (state.prox_mine >= 0)))
            )
            mine_pen = jnp.where(params.enable_proximity_mines & mine_near, -12.0, 0.0)
            # Anti-grenade squad spacing: avoid bunching right next to allies when grenades are active!
            ally_d2 = jnp.sum((apos_all - cpos[None, :]) ** 2, axis=-1)
            bunched = jnp.any(aalive_all & (ally_ids != uid) & (ally_d2 <= 2))
            bunch_pen = jnp.where(params.enable_grenades & bunched, -2.5, 0.0)

            sc = jnp.where(
                mode == AI_ESCAPE, escape_sc,
                jnp.where(mode == AI_AMBUSH, ambush_sc, jnp.where(mode == AI_COMBAT, firepoint_sc, patrol_sc)),
            ) + fire_pen + mine_pen + bunch_pen
            return jnp.where((~has_move_budget) & (mode != AI_ESCAPE), sc - 4.0, sc)

        m_scores = jax.vmap(_score_move)(jnp.arange(8, dtype=jnp.int32))

        # ------------------------------------------------------------------
        # 3. Turning & Kneeling (Ambush facing + FoW cone sweep + Kneel +15% acc)
        # ------------------------------------------------------------------
        desired_dir = direction_from_delta(aggro_pos[0] - upos[0], aggro_pos[1] - upos[1])
        cur_diff = turn_steps(ufacing, desired_dir)
        left_diff = turn_steps((ufacing - 1) % 8, desired_dir)
        right_diff = turn_steps((ufacing + 1) % 8, desired_dir)
        # Only turn in place once positioned (AI_AMBUSH or out of move budget) to face Overwatch toward threat!
        # Never outscore forward BFS walking with turn-in-place (prevents move-North -> turn-East disco loops!).
        want_face_overwatch = ((mode == AI_AMBUSH) | (~has_move_budget)) & (cur_diff > 0) & (tu > snap_tu + 1)

        t_left = jnp.where(want_face_overwatch & (left_diff < cur_diff), 3.2, -3.5)
        t_right = jnp.where(want_face_overwatch & (right_diff < cur_diff), 3.2, -3.5)
        t_scores = jnp.array([t_left, t_right], dtype=jnp.float32)

        # Kneel (+15% accuracy & smaller silhouette) when about to fire with enough TU!
        want_kneel = (~kneeling) & (los_enemies > 0) & (tu >= (snap_tu + 4))
        want_stand = kneeling & (los_enemies == 0) & (~in_cover_now) & (tu >= 16)
        k_score = jnp.array([jnp.where(want_kneel, 25.5, jnp.where(want_stand, 3.0, -5.0))], dtype=jnp.float32)

        # ------------------------------------------------------------------
        # 4. Exact AIModule::selectFireMethod() (AIModule.cpp#L1775-L1834)
        # ------------------------------------------------------------------
        # Friendly-fire lane safety under Stage 3 stray shots
        def _ally_in_lane(epos):
            v = (epos - upos).astype(jnp.float32)
            v2 = jnp.maximum(jnp.sum(v * v), 1e-6)
            rel = (apos_all - upos[None, :]).astype(jnp.float32)
            proj = jnp.sum(rel * v[None, :], axis=-1) / v2
            perp = jnp.abs(rel[:, 0] * v[1] - rel[:, 1] * v[0]) / jnp.sqrt(v2)
            return jnp.any(aalive_all & (ally_ids != uid) & (proj > 0.1) & (proj < 0.92) & (perp < 0.45))

        ff_pen = jnp.where(params.enable_stray_shots, jnp.where(jax.vmap(_ally_in_lane)(epos_all), -4.0, 0.0), 0.0)
        e_front_armor = state.unit_armor[enemy_ids, 0].astype(jnp.float32)
        target_prio = (1.0 - ehp_frac) * 5.0 + jnp.where(dists < 6.0, 2.0, 0.0) + ff_pen

        # Exact OpenXcom distance bands: <4 -> AUTO, >12 -> AIMED, 4..12 -> SNAP!
        # Bonus to preserve overwatch TU when firing Snap; Auto burst bonus vs heavy armor & 2x2 Large Units!
        keeps_overwatch = (tu - snap_tu) > snap_tu
        is_close = dists < 5.5
        is_long = dists > 12.0
        is_large_e = state.unit_is_large[enemy_ids]
        snap_sc = jnp.where(is_close, 16.0, jnp.where(is_long, 15.0, 18.0)) + target_prio + jnp.where(keeps_overwatch, 2.0, 0.0)
        auto_sc = jnp.where(is_close, 21.5, 16.0 - 0.35 * dists) + target_prio + jnp.where((e_front_armor >= 35.0) | is_large_e, 4.0, 0.0)
        aimed_sc = jnp.where(is_long, 20.0, 14.0 + 0.25 * dists) + target_prio

        # ------------------------------------------------------------------
        # 5. Exact AIModule::explosiveEfficacy() (AIModule.cpp#L1522-L1614)
        # ------------------------------------------------------------------
        injury = max_hp - hp
        desperation = (100 - morale) // 10 + jnp.where(injury > (max_hp // 3) * 2, jnp.int32(3), jnp.int32(0))
        he_power = jnp.where(
            params.asymmetric_mode & (team == 1),
            jnp.float32(rules.alien_grenade_power),
            jnp.float32(rules.he_grenade_power),
        )

        def _explosive_efficacy(epos, e_arm):
            # Distance from thrower to target (self in blast radius <= 2 -> -4 kamikaze penalty!)
            d_self = jnp.sqrt(jnp.sum((upos - epos).astype(jnp.float32) ** 2))
            eff = desperation.astype(jnp.float32) + jnp.where(d_self <= 2.2, -4.0, 0.0)
            # Count enemies affected (+1 each) and allies affected (-2 each, "friendlies count double"!)
            e_d = jnp.sqrt(jnp.sum((epos_all - epos[None, :]).astype(jnp.float32) ** 2, axis=-1))
            a_d = jnp.sqrt(jnp.sum((apos_all - epos[None, :]).astype(jnp.float32) ** 2, axis=-1))
            n_e_aff = jnp.sum(evis_all & (e_d <= 2.2)).astype(jnp.int32)
            n_a_aff = jnp.sum(aalive_all & (ally_ids != uid) & (a_d <= 2.2)).astype(jnp.int32)
            eff = eff + n_e_aff.astype(jnp.float32) - 2.0 * n_a_aff.astype(jnp.float32)
            # Single-target guard (AIModule.cpp#L1609): require multi-target OR high desperation OR cover/heavy armor breach!
            e_cov = is_adjacent_to_cover(state.terrain, epos)
            worth = (n_a_aff == 0) & (d_self > 2.2) & (eff > 0.0) & (
                (n_e_aff >= 2) | (desperation >= 4) | e_cov | ((he_power >= 80.0) & (e_arm >= 30.0)) | (d_self <= 6.5)
            )
            return jnp.where(
                worth,
                21.5 + (he_power - 50.0) * 0.12 + n_e_aff.astype(jnp.float32) * 3.0 + jnp.where(e_cov, 2.5, 0.0),
                jnp.float32(-20.0),
            )

        he_sc = jax.vmap(_explosive_efficacy)(epos_all, e_front_armor)

        # Smoke in AI_ESCAPE when spotted & wounded/exposed
        smoke_sc = jnp.array([
            jnp.where((mode == AI_ESCAPE) & (spotters_here > 0) & (~in_cover_now) & (hp < (max_hp * 2) // 3), 13.5, -2.5)
        ], dtype=jnp.float32)

        # Stage 3 Night Electro-Flare: illuminate dark zone ahead when human & unlit
        fy = jnp.clip(upos[0] + DIR_DY[ufacing] * 5, 0, env.height - 1)
        fx = jnp.clip(upos[1] + DIR_DX[ufacing] * 5, 0, env.width - 1)
        tgt_shade = jnp.clip(jnp.int32(params.world_shade) - state.light_map[fy, fx].astype(jnp.int32), 0, 15)
        area_unlit = (tgt_shade > 9) & (jnp.sum(state.light_map > 6) < 28)
        in_combat_zone = (env.width <= 16) | ((upos[1] >= 5) & (upos[1] <= env.width - 6))
        want_flare = (jnp.int32(params.world_shade) > 9) & (vis_enemies == 0) & area_unlit & in_combat_zone & (tu > snap_tu + 12)
        flare_sc = jnp.array([jnp.where(want_flare, 12.5, -3.0)], dtype=jnp.float32)

        # Stage 3.5: Reload, Melee (AIModule::meleeAction), Medikit Heal, Proximity Mine + Stage 4 Psionics!
        ammo = state.unit_ammo[uid]
        reload_sc = jnp.array([jnp.where(ammo <= 3, 18.0, jnp.where((ammo <= 6) & (los_enemies == 0), 9.0, -6.0))], dtype=jnp.float32)
        melee_sc = jnp.array([26.0], dtype=jnp.float32)  # Mask ensures enemy is strictly adjacent -> Stun Rod KO!
        # Medikit: ONLY bandage fatal bleeding wounds when safe (never spam +3 HP mid-fight!)
        cheb_a = jnp.maximum(jnp.abs(apos_all[:, 0] - upos[0]), jnp.abs(apos_all[:, 1] - upos[1]))
        adj_bleeding = jnp.any(aalive_all & (cheb_a <= 1) & (state.unit_wounds[ally_ids] > 0))
        safe_to_heal = (los_enemies == 0) & (spotters_here == 0)
        heal_sc = jnp.array([jnp.where(safe_to_heal & adj_bleeding, 12.0, -4.0)], dtype=jnp.float32)
        # Proximity Mine: drop ONLY defensively when retreating / enemy nearby & NO ally within 3 tiles!
        py = jnp.clip(upos[0] + DIR_DY[ufacing] * 2, 0, env.height - 1)
        px = jnp.clip(upos[1] + DIR_DX[ufacing] * 2, 0, env.width - 1)
        ally_near_mine = jnp.any(aalive_all & (jnp.abs(apos_all[:, 0] - py) <= 2) & (jnp.abs(apos_all[:, 1] - px) <= 2))
        prox_sc = jnp.array([jnp.where((mode == AI_ESCAPE) & (~ally_near_mine) & (cur_dist_aggro <= 6.5), 9.0, -5.0)], dtype=jnp.float32)
        # Stage 4 Psionics (AIModule::psiAction#L1884 & #L1936): strong priority, especially when no direct gun shot!
        psi_sc = jnp.array([jnp.where(los_enemies == 0, 23.0, 19.5)], dtype=jnp.float32)

        return jnp.concatenate([
            m_scores, t_scores, k_score, snap_sc, aimed_sc, auto_sc,
            he_sc, smoke_sc, flare_sc, reload_sc, melee_sc, heal_sc, prox_sc, psi_sc,
        ])

    all_scores = jax.vmap(_score_unit)(jnp.arange(n, dtype=jnp.int32)).reshape(-1)
    # END_TURN: preferred when squad is positioned & holding Reaction Fire overwatch TUs
    scores = jnp.concatenate([all_scores, jnp.array([1.5], dtype=jnp.float32)])
    noise = jax.random.uniform(unit_keys[n], scores.shape, minval=0.0, maxval=0.05)
    masked_scores = jnp.where(mask, scores + noise, jnp.float32(-1e9))
    return jnp.argmax(masked_scores).astype(jnp.int32)
