"""Pure-JAX, JIT/vmap-native port of Xilmi's Brutal-OXCE ("Brutal AI", Xilmi/OpenXcom oxce-plus AIModule.cpp).

100% Fog-of-War legal (reads ONLY state.visible[team], state.last_seen_enemy[team], and terrain — zero cheating!)
and designed to be dramatically stronger than vanilla OpenXcomAI_BFS without any stat-cheating:

Key Brutal-OXCE mechanisms ported directly from Xilmi's AIModule.cpp (lines 3189-6525):
  1. brutalScoreFiringMode (L5121-5408): Exact expected damage per TU across SNAP / AIMED / AUTO / HE / MELEE,
     accounting for exact target hit-side armor (Front/Side/Rear flanking!), kneel bonus, half-cover shielding,
     distance falloff, remaining-turn shots, and squad focus-fire bonus (+45% on wounded/damaged targets!).
  2. Two-Phase Peek-Shoot-Retreat (_tuCostToReachClosestPositionToBreakLos, L3326-3960):
     - If hidden (0 spotters) and an adjacent peek tile gives a lethal/high-value shot WITH TU left to shoot + retreat,
       steps out, fires, and steps BACK out of enemy LoS behind full walls!
     - If exposed after shooting (or low HP), immediately prioritizes 0-spotter break-LoS tiles!
  3. Exact Reaction-Fire Danger Map (crossEnemyVision, L3949-3960):
     - Penalizes stepping into any tile inside an enemy's 90-deg view cone (or gotHit enemy) when that enemy's
       reaction score >= our remaining reaction score and they have TU > snap_tu!
  4. Exact Directional Cover Value (getCoverValue, L6433-6525) + Anti-Cuddle Spread (cuddleAvoidModifier, L3810):
     - Scores tiles by wall/cover specifically blocking directions toward known enemies + elevation high-ground,
       and spreads allies >= 3 tiles apart so enemy HE grenades cannot multi-kill!
  5. Brutal Psionics (brutalPsiAction, L4949-5065): Targets highest success-chance / weakest psiStrength enemy,
     reserving TU to break LoS when exposed!
  6. Coordinated Squad Turn Ordering (brutalThink Step 1, L3189-3318):
     - Night flare throwers & doorway clearers & lethal shooters act FIRST so spotters light up targets and
       wounded enemies get focus-fired down cleanly!
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from jaxcom.state import (
    EnvParams,
    EnvState,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
    MODE_SNAP,
    MODE_AIMED,
    MODE_AUTO,
    SIDE_FRONT,
    SIDE_RIGHT,
    SIDE_REAR,
    SIDE_LEFT,
)
from jaxcom.env import JaxComEnv
from jaxcom.mechanics.los import (
    DIR_DY,
    DIR_DX,
    MAX_VIEW_DISTANCE,
    MAX_VIEW_DISTANCE_SQR,
    in_view_sector,
    has_cover_between,
    fast_has_los,
    pack_tile_bitmask,
    direction_from_delta,
    turn_steps,
)
from jaxcom.mechanics.combat import (
    get_action_tu_cost,
    get_weapon_mode_stats,
    get_firing_accuracy,
    get_firing_accuracy_exact,
    apply_oxce_range_dropoff,
    get_melee_accuracy,
    get_effective_alien_strength,
    get_effective_alien_melee,
    is_valid_melee_pair,
    compute_hit_probability,
    get_damage_modifier,
    trace_direct_lof_blocker,
    trace_direct_lof_with_shoulder,
    get_carried_body_mask,
    validate_arcing_shot,
    firing_wounds,
)
from jaxcom.mechanics.reaction import reaction_score
from jaxcom.mechanics.explosives import (
    GRENADE_THROW_TU_PCT,
    HE_BLAST_RADIUS,
    THROW_ITEM_HE,
    THROW_ITEM_SMOKE,
    THROW_ITEM_FLARE,
    THROW_ITEM_PROX,
    get_grenade_tu_cost,
    ray_blast_attenuation,
    validate_throw_arc,
    clamp_throw_to_wall,
)
from jaxcom.mechanics.medikit import get_medikit_charges, get_morale_restored
from jaxcom.mechanics.inventory import draw_extra_tu, swap_extra_tu, pickup_extra_tu, reload_extra_tu, K_HE
from jaxcom.mechanics.lighting import compute_effective_shade_from_state
from jaxcom.mechanics.turn_cache import TurnCache, refresh_turn_light_cache
from jaxcom.mechanics.multistorey import bfs_distance_field_3d, has_los_3d, can_move_vertical_3d
from jaxcom.mechanics.batching import any_footprint_tile, compact_map, fast_nonzero_1d, gcond, gwhen
from jaxcom.mechanics.psionics import PSI_TU_COST, PSI_MODE_PANIC, PSI_MODE_MC
from jaxcom.rules import SPECIES_SOLDIER, SPECIES_HWP, SPECIES_HOVERTANK, SPECIES_CHRYSSALID, SPECIES_CYBERDISC, SPECIES_ZOMBIE, SPECIES_SILACOID, SPECIES_REAPER, SPECIES_CELATID, WEAPON_BLASTER_LAUNCHER, WEAPON_HWP_FUSION, DT_AP, DT_IN, DT_HE, DT_LASER, DT_PLASMA, DT_ACID, DT_MELEE, DT_STUN, DT_SMOKE
from jaxcom.mechanics.equipment import BLASTER_WAYPOINT_MAX_STEPS, BLASTER_BLAST_RADIUS, SWAP_WEAPON_TU_COST, C4_BLAST_RADIUS, C4_WEIGHT, MIND_PROBE_TU_PCT, MOTION_SCANNER_TU_PCT, CARRY_BODY_TU_COST, UNLOAD_TU_COST, PICKUP_TU_COST, item_pickup_score, compute_carried_weight, compute_strafe_run_costs, blaster_missile_distance_field, blaster_waypoint_count
from jaxcom.bots.ai_module import _bfs_distance_field
from jaxcom.bots import pallas_brutal as _PB
from jaxcom.bots.unit_field_cache import (
    UnitFieldCache,
    init_unit_field_cache,
    compact_eval_unit_tree,
    compute_unit_cache_dirty,
)
from jaxcom.mechanics import edge_walls as EW
import numpy as _np

_COST7_INIT_NP = _np.full((7, 7), 999, dtype=_np.int32)
_COST7_INIT_NP[3, 3] = 0


def blaster_missile_distance_field_step(terrain: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
    """One more relaxation of jaxcom.mechanics.equipment.blaster_missile_distance_field (same arithmetic)."""
    passable = (terrain != TILE_FULL_WALL) & (terrain != TILE_DOOR_CLOSED)
    inf = jnp.float32(64.0)
    p = jnp.pad(d, 1, mode="constant", constant_values=inf)
    orth = jnp.minimum(jnp.minimum(p[:-2, 1:-1], p[2:, 1:-1]), jnp.minimum(p[1:-1, :-2], p[1:-1, 2:])) + 1.0
    diag = jnp.minimum(jnp.minimum(p[:-2, :-2], p[:-2, 2:]), jnp.minimum(p[2:, :-2], p[2:, 2:])) + 1.4
    return jnp.where(passable, jnp.minimum(d, jnp.minimum(orth, diag)), inf)


def brutal_ai_want_to_run(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    exposed_or_retreating: jnp.ndarray,
    dist_to_goal: jnp.ndarray,
) -> jnp.ndarray:
    """Port of Xilmi AIModule.cpp:6767 (wantToRun):
    Sprint (0.75x TU, 1.5x EU) when `enable_strafe_and_run=True`, stamina is healthy (>=45% max EU or
    stamina disabled), not kneeling, and unit is either retreating under fire or sprinting across open
    ground (>6 tiles from goal) to close distance.
    """
    if not params.enable_strafe_and_run:
        return jnp.bool_(False)
    if params.enable_brutal_ai_v3:
        # Exact Xilmi AIModule.cpp:6771: energy / tu > run_eu_pct / run_tu_pct (= (0.75) / 0.75 = 1.0)
        tu_u = jnp.maximum(jnp.int32(1), state.unit_tu[uid])
        en_ok = (~jnp.asarray(params.enable_stamina, dtype=jnp.bool_)) | (
            state.unit_energy[uid].astype(jnp.float32) / tu_u.astype(jnp.float32) > jnp.float32(1.0)
        )
        return en_ok & (~state.unit_kneeling[uid]) & (state.unit_tu[uid] > 0)
    en_ok = (~jnp.asarray(params.enable_stamina, dtype=jnp.bool_)) | (
        state.unit_energy[uid] >= jnp.maximum(jnp.int32(12), (state.unit_max_energy[uid] * 45) // 100)
    )
    need_speed = jnp.asarray(exposed_or_retreating, dtype=jnp.bool_) | (dist_to_goal > 6.0)
    return en_ok & (~state.unit_kneeling[uid]) & need_speed


def brutal_ai_should_strafe(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    move_dir: jnp.ndarray,
    threat_dir: jnp.ndarray,
    has_threat: jnp.ndarray,
) -> jnp.ndarray:
    """Port of OpenXcom Options::strafe (Pathfinding.cpp:507-526) for Brutal AI:
    Non-large units moving sideways (+-90 deg from current facing) while already facing a live threat
    strafe (+1 TU) to keep front armor & 90-deg overwatch vision cone locked onto the enemy!
    """
    if not params.enable_strafe_and_run:
        return jnp.bool_(False)
    facing = state.unit_facing[uid]
    diff_mv = jnp.minimum((move_dir - facing) % 8, (facing - move_dir) % 8)
    facing_threat = jnp.minimum((threat_dir - facing) % 8, (facing - threat_dir) % 8) <= 1
    return (~state.unit_is_large[uid]) & jnp.asarray(has_threat, dtype=jnp.bool_) & facing_threat & (diff_mv >= 1) & (diff_mv <= 2)


def _compute_enemy_reach_tu(
    terrain: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_vis: jnp.ndarray,
    e_max_tu: jnp.ndarray,
    iters: int = 10,
    edge_code: jnp.ndarray | None = None,
    edge_block_masks: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Xilmi AIModule.cpp:3465-3476 (enemyReachable):
    10-iter pure-JAX Bellman-Ford computing the maximum TU any known enemy could arrive at (y, x)
    with on its next turn (4 TU orth / 6 TU diag across open/door tiles; 0 on solid walls).
    """
    if _PB.pallas_brutal_enabled() and (edge_block_masks is None or edge_code is not None):  # premerge: kernel derives edge blocks from edge_code
        return _PB.reach_tu_pallas(terrain, e_pos, e_vis, e_max_tu, iters=iters, edge_code=edge_code)
    h, w = terrain.shape
    walkable = (terrain != TILE_FULL_WALL) & (terrain != TILE_HALF_COVER)
    reach = jnp.zeros((h, w), dtype=jnp.float32)
    seed_tu = jnp.where(e_vis, e_max_tu.astype(jnp.float32), jnp.float32(0.0))
    if e_pos.shape[0] <= 16:
        py_r = jnp.where(e_pos[:, 0] < 0, e_pos[:, 0] + h, e_pos[:, 0])
        px_r = jnp.where(e_pos[:, 1] < 0, e_pos[:, 1] + w, e_pos[:, 1])
        at_e = (py_r[:, None, None] == jnp.arange(h, dtype=jnp.int32)[None, :, None]) & (
            px_r[:, None, None] == jnp.arange(w, dtype=jnp.int32)[None, None, :]
        )
        reach = jnp.max(jnp.where(at_e, seed_tu[:, None, None], jnp.float32(0.0)), axis=0)
    else:
        reach = reach.at[e_pos[:, 0], e_pos[:, 1]].max(seed_tu)
    if edge_block_masks is not None:
        ebm = edge_block_masks
    elif edge_code is not None:
        # enable_edge_walls: Pathfinding::isBlocked edge parts (Pathfinding.cpp:747-817)
        from jaxcom.mechanics.edge_walls import move_block_masks
        ebm = move_block_masks(edge_code)
    else:
        ebm = None

    def _relax(_, r):
        p = jnp.pad(r, 1, mode="constant", constant_values=0.0)
        if ebm is not None:
            z = jnp.float32(0.0)
            cand_o = jnp.maximum(
                jnp.maximum(jnp.where(ebm[0], z, p[:-2, 1:-1]), jnp.where(ebm[4], z, p[2:, 1:-1])),
                jnp.maximum(jnp.where(ebm[6], z, p[1:-1, :-2]), jnp.where(ebm[2], z, p[1:-1, 2:])),
            ) - jnp.float32(4.0)
            cand_d = jnp.maximum(
                jnp.maximum(jnp.where(ebm[7], z, p[:-2, :-2]), jnp.where(ebm[1], z, p[:-2, 2:])),
                jnp.maximum(jnp.where(ebm[5], z, p[2:, :-2]), jnp.where(ebm[3], z, p[2:, 2:])),
            ) - jnp.float32(6.0)
            nr = jnp.maximum(r, jnp.maximum(cand_o, cand_d))
            return jnp.where(walkable, jnp.maximum(nr, jnp.float32(0.0)), jnp.float32(0.0))
        cand_o = jnp.maximum(
            jnp.maximum(p[:-2, 1:-1], p[2:, 1:-1]),
            jnp.maximum(p[1:-1, :-2], p[1:-1, 2:]),
        ) - jnp.float32(4.0)
        cand_d = jnp.maximum(
            jnp.maximum(p[:-2, :-2], p[:-2, 2:]),
            jnp.maximum(p[2:, :-2], p[2:, 2:]),
        ) - jnp.float32(6.0)
        nr = jnp.maximum(r, jnp.maximum(cand_o, cand_d))
        return jnp.where(walkable, jnp.maximum(nr, jnp.float32(0.0)), jnp.float32(0.0))

    return jax.lax.fori_loop(0, iters, _relax, reach)


def brutal_ai_discover_threat(
    terrain: jnp.ndarray,
    smoke: jnp.ndarray,
    enemy_reach_tu: jnp.ndarray,
    pos: jnp.ndarray,
    edge_code: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Xilmi AIModule.cpp:4089-4158 (discoverThreat):
    Casts 8 rays (length 10) from `pos` stopping at walls/doors/dense smoke, returning
    max(enemy_reach_tu[ray_tile] / (step + 1)) — flags "0-spotter" tiles that an enemy can
    walk around a corner and point-blank shoot next turn! Pure O(80) array lookups.
    """
    h, w = terrain.shape
    steps = jnp.arange(1, 11, dtype=jnp.int32)  # (10,)
    ry = pos[0] + DIR_DY[:, None] * steps[None, :]  # (8, 10)
    rx = pos[1] + DIR_DX[:, None] * steps[None, :]  # (8, 10)
    in_b = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
    cy = jnp.clip(ry, 0, h - 1)
    cx = jnp.clip(rx, 0, w - 1)
    t_r = terrain[cy, cx]
    s_r = smoke[cy, cx]
    blk = (~in_b) | (t_r == TILE_FULL_WALL) | (t_r == TILE_DOOR_CLOSED) | (s_r >= 6)
    if edge_code is not None:
        # enable_edge_walls: the ray also stops at Stop_LOS wall parts (TileEngine::horizontalBlockage two-way rule)
        py_r = jnp.concatenate([jnp.broadcast_to(pos[0], (8, 1)), cy[:, :-1]], axis=1)
        px_r = jnp.concatenate([jnp.broadcast_to(pos[1], (8, 1)), cx[:, :-1]], axis=1)
        blk = blk | EW.transition_block(edge_code[py_r, px_r], edge_code[cy, cx], DIR_DY[:, None], DIR_DX[:, None], use_nb=False)
    # Ray is clear up to (not including) the first blocking tile
    seen_blk = jnp.cumsum(blk.astype(jnp.int32), axis=-1) > 0
    clear = in_b & (~seen_blk)
    rtu = enemy_reach_tu[cy, cx]
    threat = jnp.where(clear & (rtu >= jnp.float32(15.0)), rtu / (steps[None, :].astype(jnp.float32) + jnp.float32(1.0)), jnp.float32(0.0))
    return jnp.max(threat)


def brutal_ai_max_extender_range(
    wid: jnp.ndarray,
    rem_tu: jnp.ndarray,
    max_tu: jnp.ndarray,
    rules,
    enable_dropoff: bool = False,
) -> jnp.ndarray:
    """Xilmi AIModule.cpp:3891, 6106 (maxExtenderRangeWith):
    Effective range conditioned on remaining TU & OXCE per-mode dropoff (Aimed=200, Snap=15, Auto=7).
    """
    wid_c = jnp.maximum(jnp.int32(0), wid)
    max_r = rules.weapon_max_range[wid_c].astype(jnp.float32)
    if not enable_dropoff:
        return jnp.where(wid >= 0, max_r, jnp.float32(0.0))
    snap_t = get_action_tu_cost(max_tu, rules.weapon_tu_snap[wid_c])
    aim_t = get_action_tu_cost(max_tu, rules.weapon_tu_aimed[wid_c])
    auto_t = get_action_tu_cost(max_tu, rules.weapon_tu_auto[wid_c])
    can_aim = (aim_t > 0) & (rem_tu >= aim_t)
    can_snap = (snap_t > 0) & (rem_tu >= snap_t)
    can_auto = (auto_t > 0) & (rem_tu >= auto_t)
    eff_r = jnp.where(
        can_aim, max_r,
        jnp.where(can_snap, jnp.minimum(max_r, jnp.float32(15.0)),
        jnp.where(can_auto, jnp.minimum(max_r, jnp.float32(7.0)), jnp.float32(0.0))),
    )
    return jnp.where(wid >= 0, eff_r, jnp.float32(0.0))


def brutal_ai_should_sneak(
    state: EnvState,
    uid: jnp.ndarray,
    next_pos: jnp.ndarray,
    params: EnvParams,
) -> jnp.ndarray:
    """OXCE Pathfinding.cpp:741,807 (BAM_SNEAK): flying unit sneaks on ground (MT_WALK) when moving into
    solid cover without nearby proximity mines or rubble penalty, conserving hover exposure.
    """
    if not params.enable_oxce_sneak_and_rf_threshold:
        return jnp.bool_(False)
    is_fly = state.unit_is_flying[uid]
    h, w = state.terrain.shape
    ny = jnp.clip(next_pos[0], 0, h - 1)
    nx = jnp.clip(next_pos[1], 0, w - 1)
    ys_s, xs_s = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    if params.enable_brutal_ai_v9:
        team_sn = state.unit_team[uid]
        known_pm_sn = (state.prox_mine == team_sn) | (state.visible[team_sn] & (state.prox_mine >= 0))
        pm_1x1 = jnp.any((jnp.abs(ys_s - ny) <= 1) & (jnp.abs(xs_s - nx) <= 1) & known_pm_sn)
        pm_2x2 = jnp.any((ys_s >= ny - 1) & (ys_s <= ny + 2) & (xs_s >= nx - 1) & (xs_s <= nx + 2) & known_pm_sn)
        pm_near = jnp.asarray(params.enable_proximity_mines, dtype=jnp.bool_) & jnp.where(state.unit_is_large[uid], pm_2x2, pm_1x1)
    else:
        pm_near = jnp.asarray(params.enable_proximity_mines, dtype=jnp.bool_) & jnp.any(
            (jnp.abs(ys_s - ny) <= 1) & (jnp.abs(xs_s - nx) <= 1) & (state.prox_mine >= 0)
        )
    rubble_tile = (
        (state.terrain_tu_cost[ny, nx] > 4)
        if (params.enable_terrain_tu_costs and state.terrain_tu_cost is not None)
        else jnp.bool_(False)
    )
    return state.unit_alive[uid] & is_fly & (~pm_near) & (~rubble_tile)


def _approx_hit_side_armor(
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    target_facing: jnp.ndarray,
    target_armor: jnp.ndarray,
) -> jnp.ndarray:
    """Exact deterministic side armor facing shooter_pos (Xilmi getSideFacingToPosition L5288-5299)."""
    dy = shooter_pos[0] - target_pos[0]
    dx = shooter_pos[1] - target_pos[1]
    rel_dir = direction_from_delta(dy, dx)
    rel_idx = (rel_dir - target_facing) % 8
    a_f = target_armor[SIDE_FRONT].astype(jnp.float32)
    a_r = target_armor[SIDE_RIGHT].astype(jnp.float32)
    a_b = target_armor[SIDE_REAR].astype(jnp.float32)
    a_l = target_armor[SIDE_LEFT].astype(jnp.float32)
    sides = jnp.array([
        a_f,
        0.5 * (a_f + a_r),
        a_r,
        0.5 * (a_b + a_r),
        a_b,
        0.5 * (a_b + a_l),
        a_l,
        0.5 * (a_f + a_l),
    ], dtype=jnp.float32)
    return sides[rel_idx]


def brutal_ai_damage_potential(
    dmg_per_exec: jnp.ndarray,
    tu_avail: jnp.ndarray,
    tu_cost: jnp.ndarray,
    target_hp: jnp.ndarray,
) -> jnp.ndarray:
    """Port of Xilmi AIModule.cpp:7149-7195 (AIModule::damagePotential):
    Computes multi-action kill efficiency with soft overkill cap (hp + 0.1 * overkill)
    plus leftover-TU remaining potential ((possible - used) * dmg_per_exec).
    """
    tc = jnp.maximum(tu_cost.astype(jnp.float32), jnp.float32(1.0))
    possible = jnp.floor(tu_avail.astype(jnp.float32) / tc)
    hp = jnp.maximum(target_hp.astype(jnp.float32), jnp.float32(1.0))
    dpe = jnp.maximum(dmg_per_exec.astype(jnp.float32), jnp.float32(0.0))
    actions_to_kill = jnp.where(dpe > jnp.float32(1e-3), jnp.ceil(hp / jnp.maximum(dpe, jnp.float32(1e-3))), jnp.float32(999.0))
    actions_used = jnp.minimum(possible, actions_to_kill)
    dmg_to_tgt = dpe * actions_used
    overkill = jnp.maximum(jnp.float32(0.0), dmg_to_tgt - hp)
    capped_tgt = jnp.where(dmg_to_tgt > hp, hp + jnp.float32(0.1) * overkill, dmg_to_tgt)
    rem_actions = jnp.maximum(jnp.float32(0.0), possible - actions_used)
    rem_pot = rem_actions * dpe
    return jnp.where(possible >= jnp.float32(1.0), capped_tgt + rem_pot, jnp.float32(0.0))


def brutal_ai_peek_preserve_score(
    state: EnvState,
    pos: jnp.ndarray,
    facing: jnp.ndarray,
    rem_tu: jnp.ndarray,
    max_tu: jnp.ndarray,
    team: jnp.ndarray,
) -> jnp.ndarray:
    """Xilmi AIModule.cpp:4360-4407, 6894-6902 (scoreVisibleTiles & peekPreserveScore = scoutNorm * tuNorm):
    Pure-JAX O(12) forward-sector raycast estimating newly revealed unexplored FoW tiles from `(pos, facing)`
    weighted by remaining TU fraction `(rem_tu / max_tu)` so scouts uncover FoW while preserving RF TUs!
    """
    h, w = state.terrain.shape
    explored_t = state.explored[team]

    def _ray_unexp(d_off):
        d = (facing + d_off) % 8
        dy = DIR_DY[d]
        dx = DIR_DX[d]

        def _step_k(k, carry):
            cnt, blocked = carry
            ky = pos[0] + dy * k
            kx = pos[1] + dx * k
            in_b = (ky >= 0) & (ky < h) & (kx >= 0) & (kx < w)
            cy = jnp.clip(ky, 0, h - 1)
            cx = jnp.clip(kx, 0, w - 1)
            tval = state.terrain[cy, cx]
            is_blk = (~in_b) | (tval == TILE_FULL_WALL) | (tval == TILE_DOOR_CLOSED)
            unexp = (~blocked) & in_b & (~explored_t[cy, cx]) & (tval != TILE_FULL_WALL)
            return cnt + unexp.astype(jnp.float32), blocked | is_blk

        cnt_f, _ = jax.lax.fori_loop(1, 5, _step_k, (jnp.float32(0.0), jnp.bool_(False)))
        return cnt_f

    new_tiles = _ray_unexp(jnp.int32(-1)) + _ray_unexp(jnp.int32(0)) + _ray_unexp(jnp.int32(1))
    tu_frac = jnp.clip(rem_tu.astype(jnp.float32) / jnp.maximum(max_tu.astype(jnp.float32), 1.0), 0.0, 1.0)
    return new_tiles * tu_frac


def brutal_ai_action_cached(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    turn_cache: TurnCache,
    omniscient: bool = False,
    action_mask: jnp.ndarray | None = None,
    core_mode: bool | None = None,
    difficulty: str | None = None,
) -> tuple[jnp.ndarray, TurnCache]:
    """Bit-exact `brutal_ai_action` reusing per-turn cached lighting & BFS distance fields in `turn_cache`."""
    act, tc, _ = _brutal_ai_action_impl(
        env, key, state, params, omniscient=omniscient, action_mask=action_mask,
        turn_cache=turn_cache, unit_cache=None, core_mode=core_mode, difficulty=difficulty,
    )
    return act, tc


def brutal_ai_action_unit_cached(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    unit_cache: UnitFieldCache,
    omniscient: bool = False,
    action_mask: jnp.ndarray | None = None,
    core_mode: bool | None = None,
    difficulty: str | None = None,
) -> tuple[jnp.ndarray, UnitFieldCache]:
    """Bit-exact `brutal_ai_action` reusing per-unit enemy-field tables for the 7 non-acting allies (R6.10)."""
    act, _, uc = _brutal_ai_action_impl(
        env, key, state, params, omniscient=omniscient, action_mask=action_mask,
        turn_cache=None, unit_cache=unit_cache, core_mode=core_mode, difficulty=difficulty,
    )
    return act, uc


def brutal_ai_action_all_cached(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    turn_cache: TurnCache,
    unit_cache: UnitFieldCache,
    omniscient: bool = False,
    action_mask: jnp.ndarray | None = None,
    core_mode: bool | None = None,
    difficulty: str | None = None,
) -> tuple[jnp.ndarray, TurnCache, UnitFieldCache]:
    """Bit-exact `brutal_ai_action` combining both `TurnCache` (R3.3) and `UnitFieldCache` (R6.10)."""
    return _brutal_ai_action_impl(
        env, key, state, params, omniscient=omniscient, action_mask=action_mask,
        turn_cache=turn_cache, unit_cache=unit_cache, core_mode=core_mode, difficulty=difficulty,
    )


_DDA_TS22 = jnp.linspace(0.0, 1.0, 22, dtype=jnp.float32)


def _union_window_mask(
    pos_n: jnp.ndarray,
    active_n: jnp.ndarray,
    h: int,
    w: int,
    rad: int,
) -> jnp.ndarray:
    """Exact (h, w) bool union of Chebyshev radius-`rad` windows around active unit positions.
    Uses separable uint32 row/col bitmasks (zero scatters, zero (N, H, W) temporaries) for N <= 32."""
    n = pos_n.shape[0]
    py = jnp.clip(pos_n[:, 0], 0, h - 1)
    px = jnp.clip(pos_n[:, 1], 0, w - 1)
    dy_ok = jnp.abs(jnp.arange(h, dtype=jnp.int32)[:, None] - py[None, :]) <= rad  # (H, n)
    dx_ok = jnp.abs(jnp.arange(w, dtype=jnp.int32)[:, None] - px[None, :]) <= rad  # (W, n)
    if n <= 32:
        bit_u = jnp.where(active_n, jnp.uint32(1) << jnp.arange(n, dtype=jnp.uint32), jnp.uint32(0))
        row_m = jnp.sum(jnp.where(dy_ok, bit_u[None, :], jnp.uint32(0)), axis=-1)
        col_m = jnp.sum(jnp.where(dx_ok, bit_u[None, :], jnp.uint32(0)), axis=-1)
        return (row_m[:, None] & col_m[None, :]) != jnp.uint32(0)
    return jnp.any(active_n[None, None, :] & dy_ok[:, None, :] & dx_ok[None, :, :], axis=-1)


def _eval_rays_compact(
    geom,
    t_flat: jnp.ndarray,
    s_flat: jnp.ndarray,
    wall_bits: jnp.ndarray | None,
    has_smoke: jnp.ndarray,
    ec_ai: jnp.ndarray | None,
    active_arr: jnp.ndarray,
    src_arr: jnp.ndarray,
    dst_arr: jnp.ndarray,
    nsh_arr: jnp.ndarray,
    smoke_en_arr: jnp.ndarray,
    max_chunk: int = 262144,
) -> jnp.ndarray:
    """Bit-exact compacted `fast_has_los` over a 1D list of `R` candidate rays per game.

    Evaluates ONLY rays with `active_arr[i] == True` (inactive rays return False).
    Under `jax.vmap` over batch `B`, compacts active `(b, r)` rays across the whole batch into
    chunks indexing directly into `t_flat[b, ...]` / `s_flat[b, ...]` / `ec_ai[b, ...]` (zero
    per-ray terrain copies, zero iterations when no rays are active).
    """
    h, w = geom.height, geom.width
    use_table = geom.use_table
    has_ec = ec_ai is not None
    has_wb = wall_bits is not None
    lim_d = float(MAX_VIEW_DISTANCE)
    ec_arg = ec_ai if has_ec else jnp.zeros((1,), dtype=jnp.int32)
    wb_arg = wall_bits if has_wb else jnp.zeros((1,), dtype=jnp.uint32)

    def _eval_one(t_g, s_g, wb_g, ec_g, a_flat, b_flat, ray_nsh, ray_smoke):
        if not use_table:
            ay_i = a_flat // w
            ax_i = a_flat % w
            by_i = b_flat // w
            bx_i = b_flat % w
            ay = ay_i.astype(jnp.float32)
            ax = ax_i.astype(jnp.float32)
            by = by_i.astype(jnp.float32)
            bx = bx_i.astype(jnp.float32)
            dy = by - ay
            dx = bx - ax
            d2 = dy * dy + dx * dx
            dist = jnp.sqrt(d2 + 1e-6)

            # Share the exact 22-point linspace between interior DDA (1..20) and edge-wall chain_block (0..21)
            sy22 = jnp.clip(jnp.floor(ay + 0.5 + _DDA_TS22 * dy).astype(jnp.int32), 0, h - 1)
            sx22 = jnp.clip(jnp.floor(ax + 0.5 + _DDA_TS22 * dx).astype(jnp.int32), 0, w - 1)
            sy = sy22[1:-1]
            sx = sx22[1:-1]
            s_fl = sy * w + sx
            interior = (s_fl != a_flat) & (s_fl != b_flat)
            t_vals = t_g[s_fl]
            wall_blocked = jnp.any(interior & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED)))
            if has_ec:
                c22 = ec_g[sy22 * w + sx22]
                wall_blocked = wall_blocked | jnp.any(EW.chain_block(c22, sy22, sx22))

            prev_f = jnp.concatenate([jnp.array([-1], dtype=jnp.int32), s_fl[:-1]])
            uniq = interior & (s_fl != prev_f)
            base_s = (s_g[s_fl] // 3).astype(jnp.float32)
            step_d2 = (sy - ay_i) ** 2 + (sx - ax_i) ** 2
            base_s = jnp.where(ray_nsh & (step_d2 <= 4), base_s * 0.5, base_s)
            smoke_pen = jnp.where(ray_smoke, jnp.sum(jnp.where(uniq, base_s, jnp.float32(0.0))), jnp.float32(0.0))
            ok = (d2 <= float(MAX_VIEW_DISTANCE_SQR)) & (~wall_blocked) & ((dist + smoke_pen) <= lim_d)
            return (a_flat == b_flat) | ok

        wall_blocked = jnp.any((geom.ray_bitmask[a_flat, b_flat] & wb_g) != 0)
        if has_ec:
            ay_i = a_flat // w
            ax_i = a_flat % w
            by_i = b_flat // w
            bx_i = b_flat % w
            sy22 = jnp.clip(jnp.floor(ay_i.astype(jnp.float32) + 0.5 + _DDA_TS22 * (by_i - ay_i).astype(jnp.float32)).astype(jnp.int32), 0, h - 1)
            sx22 = jnp.clip(jnp.floor(ax_i.astype(jnp.float32) + 0.5 + _DDA_TS22 * (bx_i - ax_i).astype(jnp.float32)).astype(jnp.int32), 0, w - 1)
            c22 = ec_g[sy22 * w + sx22]
            wall_blocked = wall_blocked | jnp.any(EW.chain_block(c22, sy22, sx22))
        ridx = geom.ray_idx[a_flat, b_flat]
        rval = geom.ray_valid[a_flat, b_flat]
        base_s = (s_g[ridx] // 3).astype(jnp.float32)
        step_d = geom.dist_mat[a_flat, ridx]
        base_s = jnp.where(ray_nsh & (step_d <= 2.05), base_s * 0.5, base_s)
        smoke_pen = jnp.where(ray_smoke, jnp.sum(jnp.where(rval, base_s, jnp.float32(0.0))), jnp.float32(0.0))
        eff_dist = geom.dist_mat[a_flat, b_flat] + smoke_pen
        ok = geom.in_range[a_flat, b_flat] & (~wall_blocked) & (eff_dist <= lim_d)
        return (a_flat == b_flat) | ok

    # Closure-convert _eval_one: its captured constants (e.g. _DDA_TS22, geom tables) are passed to the
    # custom_vmap as explicit args. Captured consts are not allowed to be batched by custom_vmap, and
    # vmap(while_loop/cond) batches them (AssertionError: [True, True]); batched copies are identical.
    _eo_closed = jax.make_jaxpr(_eval_one)(
        t_flat, s_flat, wb_arg, ec_arg, jnp.int32(0), jnp.int32(0), jnp.bool_(False), jnp.bool_(False))
    _eo_consts = list(_eo_closed.consts)

    def _eval_one_c(cs, *a):
        return jax.core.eval_jaxpr(_eo_closed.jaxpr, list(cs), *a)[0]

    @custom_vmap
    def _cr(tf, sf, wb, hs, ec, act, src, dst, nsh, smk_en, *cs):
        r_len = act.shape[0]
        if r_len == 0:
            return jnp.zeros((0,), dtype=jnp.bool_)
        cnt = jnp.sum(act.astype(jnp.int32))
        k = min(r_len, 64)
        n_chunks = (r_len + k - 1) // k
        idx_all = jnp.nonzero(act, size=n_chunks * k, fill_value=0)[0].astype(jnp.int32)
        first = jnp.argmax(act).astype(jnp.int32)
        out0 = jnp.zeros((r_len,), dtype=jnp.bool_)
        eval_k = jax.vmap(lambda a, b, nh, se: _eval_one_c(cs, tf, sf, wb, ec, a, b, nh, se & hs))

        def _body(c):
            j, out = c
            base = j * k
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            sel = jnp.where(base + jnp.arange(k, dtype=jnp.int32) < cnt, sl, first)
            res = eval_k(src[sel], dst[sel], nsh[sel], smk_en[sel])
            return j + jnp.int32(1), out.at[sel].set(res)

        _, out = jax.lax.while_loop(lambda c: c[0] * k < cnt, _body, (jnp.int32(0), out0))
        return out

    @_cr.def_vmap
    def _cr_vmap(axis_size, in_batched, tf, sf, wb, hs, ec, act, src, dst, nsh, smk_en, *cs):
        tf_b, sf_b, wb_b, hs_b, ec_b, act_b, src_b, dst_b, nsh_b, se_b = in_batched[:10]
        cs = [c[0] if cb else c for c, cb in zip(cs, in_batched[10:])]
        bsz = axis_size
        r_len = act.shape[-1]
        if r_len == 0:
            return jnp.zeros((bsz, 0), dtype=jnp.bool_), True
        if not act_b:
            act = jnp.broadcast_to(act, (bsz, r_len))
        if not src_b:
            src = jnp.broadcast_to(src, (bsz, r_len))
        if not dst_b:
            dst = jnp.broadcast_to(dst, (bsz, r_len))
        if not nsh_b:
            nsh = jnp.broadcast_to(nsh, (bsz, r_len))
        if not se_b:
            smk_en = jnp.broadcast_to(smk_en, (bsz, r_len))

        m = bsz * r_len
        act_f = act.reshape(m)
        src_f = src.reshape(m)
        dst_f = dst.reshape(m)
        nsh_f = nsh.reshape(m)
        se_f = smk_en.reshape(m)

        k = min(m, max(256, min(bsz * 256, max_chunk)))
        n_chunks = (m + k - 1) // k
        idx_all, cnt = fast_nonzero_1d(act_f, n_chunks * k)
        out0 = jnp.zeros((m,), dtype=jnp.bool_)
        iota_k = jnp.arange(k, dtype=jnp.int32)

        def _eval_indexed(bi, a_f, b_f, nh, se):
            t_g = tf[bi] if tf_b else tf
            s_g = sf[bi] if sf_b else sf
            wb_g = (wb[bi] if wb_b else wb) if has_wb else wb
            ec_g = (ec[bi] if ec_b else ec) if has_ec else ec
            hs_g = hs[bi] if hs_b else hs
            return _eval_one_c(cs, t_g, s_g, wb_g, ec_g, a_f, b_f, nh, se & hs_g)

        eval_k = jax.vmap(_eval_indexed)

        def _body(c):
            j, out = c
            base = j * k
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            sel = jnp.where(base + iota_k < cnt, sl, sl[0])
            bi = sel // r_len
            res = eval_k(
                bi,
                src_f.at[sel].get(mode="promise_in_bounds"),
                dst_f.at[sel].get(mode="promise_in_bounds"),
                nsh_f.at[sel].get(mode="promise_in_bounds"),
                se_f.at[sel].get(mode="promise_in_bounds"),
            )
            return j + jnp.int32(1), out.at[sel].set(res, mode="promise_in_bounds")

        _, out = jax.lax.while_loop(lambda c: c[0] * k < cnt, _body, (jnp.int32(0), out0))
        return out.reshape(bsz, r_len), True

    return _cr(t_flat, s_flat, wb_arg, has_smoke, ec_arg, active_arr, src_arr, dst_arr, nsh_arr, smoke_en_arr, *_eo_consts)


def _compact_eval_units(
    u_active: jnp.ndarray,
    eval_unit_fn,
    end_turn_action: int,
    chunk_frac: int = 4,
    min_k: int = 32,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Evaluate `eval_unit_fn(local_u)` ONLY for active `(game, unit)` slots (`u_active == True`).
    Inactive slots directly receive `(end_turn_action, -1e5)`. Under `jax.vmap` over batch `B`,
    compacts active `(b, local_u)` pairs across the batch with ONE traced copy of `eval_unit_fn`."""
    n = u_active.shape[0]
    u_active = jnp.asarray(u_active, dtype=jnp.bool_)
    closed = jax.make_jaxpr(lambda u: list(eval_unit_fn(u)))(jnp.int32(0))
    consts = list(closed.consts)

    def _f(u, *cs):
        a_out, s_out = jax.core.eval_jaxpr(closed.jaxpr, list(cs), u)
        return jnp.asarray(a_out, dtype=jnp.int32), jnp.asarray(s_out, dtype=jnp.float32)

    @custom_vmap
    def _cu(p, *cs):
        acts0 = jnp.full((n,), jnp.int32(end_turn_action), dtype=jnp.int32)
        scs0 = jnp.full((n,), jnp.float32(-1e5), dtype=jnp.float32)
        cnt = jnp.sum(p.astype(jnp.int32))
        idx_all = jnp.nonzero(p, size=n, fill_value=0)[0].astype(jnp.int32)

        def _body_single(c):
            j, acts, scs = c
            u = idx_all[j]
            a_u, s_u = _f(u, *cs)
            return j + jnp.int32(1), acts.at[u].set(a_u), scs.at[u].set(s_u)

        _, acts, scs = jax.lax.while_loop(lambda c: c[0] < cnt, _body_single, (jnp.int32(0), acts0, scs0))
        return acts, scs

    @_cu.def_vmap
    def _cu_vmap(axis_size, in_batched, p, *cs):
        p_b, cs_b = in_batched[0], in_batched[1:]
        bsz = axis_size
        if not p_b:
            p = jnp.broadcast_to(p, (bsz, n))
        in_axes = (0,) + tuple(0 if b else None for b in cs_b)
        f_v = jax.vmap(_f, in_axes=in_axes)
        m = bsz * n
        p_flat = p.reshape(m)
        k = min(m, max(min_k, (m + chunk_frac - 1) // chunk_frac))
        n_chunks = (m + k - 1) // k
        idx_all, cnt = fast_nonzero_1d(p_flat, n_chunks * k)
        iota_k = jnp.arange(k, dtype=jnp.int32)
        acts0 = jnp.full((m,), jnp.int32(end_turn_action), dtype=jnp.int32)
        scs0 = jnp.full((m,), jnp.float32(-1e5), dtype=jnp.float32)

        def _body(c):
            j, acts, scs = c
            base = j * k
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            sel = jnp.where(base + iota_k < cnt, sl, sl[0])
            b_idx = sel // n
            u_idx = sel % n
            sub_cs = tuple(l.at[b_idx].get(mode="promise_in_bounds") if b else l for l, b in zip(cs, cs_b))
            a_r, s_r = f_v(u_idx, *sub_cs)
            return j + jnp.int32(1), acts.at[sel].set(a_r, mode="promise_in_bounds"), scs.at[sel].set(s_r, mode="promise_in_bounds")

        _, acts, scs = jax.lax.while_loop(lambda c: c[0] * k < cnt, _body, (jnp.int32(0), acts0, scs0))
        return (acts.reshape(bsz, n), scs.reshape(bsz, n)), (True, True)

    return _cu(u_active, *consts)


def brutal_ai_action(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    omniscient: bool = False,
    action_mask: jnp.ndarray | None = None,
    core_mode: bool | None = None,
    difficulty: str | None = None,
    return_throw_tile: bool = False,
) -> jnp.ndarray:
    """Select one atomic action for state.active_team using Xilmi's Brutal-OXCE v2 tactical AI.

    return_throw_tile: return (action, throw_tile): the Brutal-full grenade target tile (flat, -1 = none) to pass
    to env.step(..., throw_tile=...) (core_brutal_full only; always -1 for the other AIs).

    action_mask (R3): env.get_action_mask(state, params) if the caller already has it, e.g. obs["action_mask"]
    returned by env.step / env.reset for this very state (identical values, saves one full mask evaluation).

    When omniscient=True (or real OpenXcom Turn-20 Alien Omniscience if desired), enemy positions are known
    globally for movement/flanking just like Xilmi's aiCheatMode; default omniscient=False is 100% FoW legal!
    If `action_mask` is supplied (e.g. `obs["action_mask"]` for the same `state`), skips recomputing
    `env.get_action_mask(state, params)` (bit-exact).
    """
    act, _, _ = _brutal_ai_action_impl(
        env, key, state, params, omniscient=omniscient, action_mask=action_mask,
        turn_cache=None, unit_cache=None, core_mode=core_mode, difficulty=difficulty,
        return_throw_tile=return_throw_tile,
    )
    if return_throw_tile and not isinstance(act, tuple):
        act = (act, jnp.int32(-1))
    return act


def _brutal_ai_action_impl(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    omniscient: bool = False,
    action_mask: jnp.ndarray | None = None,
    turn_cache: TurnCache | None = None,
    unit_cache: UnitFieldCache | None = None,
    core_mode: bool | None = None,
    difficulty: str | None = None,
    return_throw_tile: bool = False,
):
    if core_mode if core_mode is not None else bool(getattr(params, "core_mode", False)):
        # --- V4 HOOK brutal_full begin ---
        if state.core_ai_mem is not None:
            from jaxcom.core_brutal_full import full_brutal_action
            if int(params.core_brutal_full_teams) == 3:
                return full_brutal_action(env, state, params, action_mask, return_throw_tile=return_throw_tile), turn_cache, unit_cache
            from jaxcom.bots.core_brutal_ai import core_brutal_ai_action
            use_full = ((jnp.int32(params.core_brutal_full_teams) >> state.active_team) & jnp.int32(1)) != jnp.int32(0)
            act = jax.lax.cond(
                use_full,
                lambda _: full_brutal_action(env, state, params, action_mask, return_throw_tile=True),
                lambda _: (core_brutal_ai_action(env, key, state, params, omniscient=omniscient, action_mask=action_mask, difficulty=difficulty), jnp.int32(-1)),
                operand=None,
            )
            return (act if return_throw_tile else act[0]), turn_cache, unit_cache
        # --- V4 HOOK brutal_full end ---
        from jaxcom.bots.core_brutal_ai import core_brutal_ai_action
        act = core_brutal_ai_action(
            env, key, state, params,
            omniscient=omniscient, action_mask=action_mask, difficulty=difficulty,
        )
        return act, turn_cache, unit_cache

    n = env.units_per_team
    k_per_u = env.actions_per_unit
    team = state.active_team
    opp = 1 - team
    ally_off = team * n
    enemy_off = opp * n
    h, w = env.height, env.width
    rules = params.rules
    mask = env.get_action_mask(state, params) if action_mask is None else action_mask

    ally_ids, enemy_ids = env._get_slot_maps(state, params, team)
    dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification
    ally_is_own = (state.unit_team[ally_ids] == team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
    _a_alive_ok = state.unit_alive[ally_ids] & ally_is_own & (~state.unit_panicked[ally_ids]) & (~state.done)

    vis_team = state.visible[team]
    lse_team = state.last_seen_enemy[team]
    e_pos = state.unit_pos[enemy_ids]
    e_alive = state.unit_alive[enemy_ids] & ((state.unit_team[enemy_ids] != team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_))
    if params.enable_multi_storey and state.visible_3d is not None and state.unit_z is not None:
        e_z_all = state.unit_z[enemy_ids]
        e_vis_strict = e_alive & state.visible_3d[team, e_z_all, e_pos[:, 0], e_pos[:, 1]]
    elif params.enable_large_unit_footprint:
        # AIModule.cpp:5520-5555 & TileEngine.cpp:312-337: 2x2 unit is visible if ANY of its 4 footprint tiles is visible
        e_vis_tiles = jax.vmap(lambda p, lg: any_footprint_tile(vis_team, p, lg))(e_pos, state.unit_is_large[enemy_ids])
        e_vis_strict = e_alive & e_vis_tiles
    else:
        e_vis_strict = e_alive & vis_team[e_pos[:, 0], e_pos[:, 1]]
    # Xilmi brutalValidTarget: strict FoW unless omniscient=True (or OpenXcom Turn-20 / <=2 alien omniscience)!
    if params.enable_exact_alien_ai_rules:
        # OpenXcom SavedBattleGame.cpp:879-882 & AIModule.cpp:2019:
        # Aliens become omniscient if round > 20 OR (round > 10 and liveAliens <= 2).
        round_num_ai = (state.turn_count // 2) + 1
        live_aliens_ai = jnp.sum(state.unit_alive & (state.unit_team == 1))
        live_own_ai = jnp.sum(state.unit_alive & (state.unit_team == team))
        alien_cheat_ai = (round_num_ai > 20) | ((round_num_ai > 10) & (live_own_ai <= 2))  # FIDELITY1: Brutal side, any mode
        # xcom1/difficulty.rul:20-21: turnAIUseGrenade=3, turnAIUseBlaster=3 (no alien grenades/blasters on rounds 1..2!)
        alien_early_delay = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & (round_num_ai < 3)
        e_vis = jnp.where(jnp.asarray(omniscient, dtype=jnp.bool_) | alien_cheat_ai, e_alive, e_vis_strict)
    else:
        alien_early_delay = jnp.bool_(False)
        round_num_ai = (state.turn_count // 2) + 1
        live_own_ai = jnp.sum(state.unit_alive & (state.unit_team == team))
        alien_cheat_ai = (round_num_ai > 20) | ((round_num_ai > 10) & (live_own_ai <= 2))  # FIDELITY1 _cheating
        e_vis = jnp.where(jnp.asarray(omniscient, dtype=jnp.bool_) | alien_cheat_ai, e_alive, e_vis_strict)

    # Shared side-level Blaster Launcher pathfinding (R3.6, bit-exact):
    # Only computed when an active ally actually carries a Blaster Launcher / HWP Fusion (gated via gcond),
    # and waypoint-limit BFS is computed ONCE per blaster unit's position (not 1,224x inside _score_shot_at!).
    _bm_wp_ok_pos = None
    _bm_wp_ok_move = None
    if params.enable_blaster_waypoints and (params.enable_brutal_ai_v5 or params.enable_ai_blaster_waypoint_limit):
        _a_wid_bl = state.unit_weapon_id[ally_ids]
        _a_is_blaster = _a_alive_ok & ((_a_wid_bl == WEAPON_BLASTER_LAUNCHER) | (_a_wid_bl == WEAPON_HWP_FUSION))
        _need_blaster = jnp.any(_a_is_blaster) & (~alien_early_delay)

        if params.enable_brutal_ai_v5:
            _bm_pass = (state.terrain != TILE_FULL_WALL) & (state.terrain != TILE_DOOR_CLOSED)

            def _calc_bm_reach(_):
                _bm_r17 = jax.vmap(lambda p_: blaster_missile_distance_field(state.terrain, p_, iters=17))(e_pos)
                _bm_r18 = jax.vmap(lambda d_: blaster_missile_distance_field_step(state.terrain, d_))(_bm_r17)
                return (_bm_r17 < jnp.float32(60.0)), (_bm_r18 < jnp.float32(60.0))

            def _zero_bm_reach(_):
                z_bm = jnp.zeros((n, h, w), dtype=jnp.bool_)
                return z_bm, z_bm

            _bm_reach17, _bm_reach18 = gcond(_need_blaster, _calc_bm_reach, _zero_bm_reach, None)

            def _bm_path_ok(spos, le_, tpos):
                hh, ww = state.terrain.shape
                ny_ = spos[0] + DIR_DY
                nx_ = spos[1] + DIR_DX
                inb_ = (ny_ >= 0) & (ny_ < hh) & (nx_ >= 0) & (nx_ < ww)
                nyc, nxc = jnp.clip(ny_, 0, hh - 1), jnp.clip(nx_, 0, ww - 1)
                nb_ok = jnp.any(inb_ & _bm_pass[nyc, nxc] & _bm_reach17[le_, nyc, nxc])
                return _bm_pass[tpos[0], tpos[1]] & jnp.where(_bm_pass[spos[0], spos[1]], _bm_reach18[le_, spos[0], spos[1]], nb_ok)

        if params.enable_ai_blaster_waypoint_limit:
            _max_wp_ai = jnp.int32(6 + 2 * int(params.difficulty_level))
            _need_peek_aim_bl = bool(params.enable_exact_xcom1_rules_and_cqc or params.enable_brutal_ai_v10)

            def _calc_bm_wp(_):
                bl_ids = jnp.nonzero(_a_is_blaster, size=n, fill_value=0)[0].astype(jnp.int32)
                n_bl = jnp.sum(_a_is_blaster.astype(jnp.int32))
                wp_pos_0 = jnp.zeros((n, n), dtype=jnp.bool_)
                wp_mv_0 = jnp.zeros((n, 8, n), dtype=jnp.bool_) if _need_peek_aim_bl else jnp.zeros((1,), dtype=jnp.bool_)

                def _bl_unit_body(carry):
                    i, wp_pos_arr, wp_mv_arr = carry
                    lu = bl_ids[i]
                    pu = state.unit_pos[ally_ids[lu]]
                    d_p = blaster_missile_distance_field(state.terrain, pu, iters=BLASTER_WAYPOINT_MAX_STEPS)
                    ok_p = jax.vmap(lambda ep_: blaster_waypoint_count(state.terrain, d_p, pu, ep_) <= _max_wp_ai)(e_pos)
                    wp_pos_arr = wp_pos_arr.at[lu].set(ok_p)
                    if _need_peek_aim_bl:
                        def _one_dir_wp(d_):
                            np_ = jnp.array([jnp.clip(pu[0] + DIR_DY[d_], 0, h - 1), jnp.clip(pu[1] + DIR_DX[d_], 0, w - 1)], dtype=jnp.int32)
                            d_m = blaster_missile_distance_field(state.terrain, np_, iters=BLASTER_WAYPOINT_MAX_STEPS)
                            return jax.vmap(lambda ep_: blaster_waypoint_count(state.terrain, d_m, np_, ep_) <= _max_wp_ai)(e_pos)
                        ok_m = jax.vmap(_one_dir_wp)(jnp.arange(8, dtype=jnp.int32))
                        wp_mv_arr = wp_mv_arr.at[lu].set(ok_m)
                    return i + jnp.int32(1), wp_pos_arr, wp_mv_arr

                _, wp_pos_out, wp_mv_out = jax.lax.while_loop(
                    lambda c: c[0] < n_bl, _bl_unit_body, (jnp.int32(0), wp_pos_0, wp_mv_0)
                )
                return wp_pos_out, wp_mv_out

            def _zero_bm_wp(_):
                return (
                    jnp.zeros((n, n), dtype=jnp.bool_),
                    jnp.zeros((n, 8, n), dtype=jnp.bool_) if _need_peek_aim_bl else jnp.zeros((1,), dtype=jnp.bool_),
                )

            _bm_wp_ok_pos, _bm_wp_ok_move = gcond(_need_blaster, _calc_bm_wp, _zero_bm_wp, None)
    e_blind_known = (
        (e_alive & (~e_vis_strict) & (lse_team[e_pos[:, 0], e_pos[:, 1]] > 0.25))
        if params.enable_free_fire
        else jnp.zeros((n,), dtype=jnp.bool_)
    )
    any_e_vis = jnp.any(e_vis)

    # Hoist flat maps & uint32 wall bitboard ONCE (zero-gather fast_has_los!)
    t_flat = state.terrain.reshape(-1)
    s_flat = state.smoke.reshape(-1)
    wall_bits = (
        pack_tile_bitmask((t_flat == TILE_FULL_WALL) | (t_flat == TILE_DOOR_CLOSED), env.geom.ray_bitmask.shape[-1])
        if env.geom.use_table
        else None
    )
    has_smoke = jnp.any(s_flat > 0)
    # enable_edge_walls: thin wall parts in every AI LOS / cover check (Xilmi AIModule.cpp:3342 findReachable &
    # TileEngine::visible via the shared LOS; directional window/fence cover feeds the hit-chance estimates)
    ec_ai2 = EW.state_code(state) if (params.enable_edge_walls and state.edge_w is not None) else None
    ec_ai = ec_ai2.reshape(-1) if ec_ai2 is not None else None
    eb_1x1_ai = EW.move_block_masks(ec_ai2, large_2x2=False) if ec_ai2 is not None else None

    # Shared doorway adjacency grids computed ONCE per AI side (reused by cover, v11 tiers, & turn ordering)
    _door_terr_m = (state.terrain == TILE_DOOR_CLOSED) | state.door_orig_mask
    _door_terr_pad = jnp.pad(_door_terr_m, 1, mode="constant", constant_values=False)
    adj_door_terrain_grid = (
        _door_terr_pad[:-2, 1:-1] | _door_terr_pad[2:, 1:-1] | _door_terr_pad[1:-1, :-2] | _door_terr_pad[1:-1, 2:]
    )
    adj_door_grid = jnp.asarray(params.enable_doors, dtype=jnp.bool_) & adj_door_terrain_grid
    if ec_ai2 is not None:
        adj_door_grid = adj_door_grid | (
            jnp.asarray(params.enable_doors, dtype=jnp.bool_)
            & jnp.any(EW.IS_ANY_DOOR[EW.side_parts(state.edge_w, state.edge_n)], axis=0)
        )

    def _hcb_e(terr_c, a_c, b_c):
        c0 = has_cover_between(terr_c, a_c, b_c)
        return c0 if ec_ai2 is None else (c0 | EW.edge_cover(ec_ai2, a_c, b_c))

    # Last-seen enemy fallback target (100% FoW legal)
    if params.enable_brutal_ai_v9:
        # Xilmi AIModule.cpp:3379-3383 (tileChecked): mask out visibly empty smoke-free tiles so squads stop chasing dead ghosts!
        vis_e_grid_v9 = jnp.zeros((h, w), dtype=jnp.bool_)
        vis_e_grid_v9 = vis_e_grid_v9.at[e_pos[:, 0], e_pos[:, 1]].max(e_vis)
        lse_eff = jnp.where(vis_team & (state.smoke == 0) & (~vis_e_grid_v9), jnp.float32(0.0), lse_team)
    else:
        lse_eff = lse_team
    lse_max = jnp.max(lse_eff)
    has_lse = lse_max > 0.05
    lse_flat = jnp.argmax(lse_eff.reshape(-1))
    lse_pos = jnp.array([lse_flat // w, lse_flat % w], dtype=jnp.int32)
    if params.enable_exact_spotting_memory and state.unit_known_enemy_turns is not None and state.unit_known_enemy_pos is not None:
        # OpenXcom AIModule.cpp:273-579, 1499 (selectClosestKnownEnemy):
        # Use per-unit species intelligence memory, while preserving Motion Scanner pings (scanner_ping_map / lse_eff)!
        a_mem_turns = jnp.where(state.unit_alive[ally_ids] & ally_is_own, state.unit_known_enemy_turns[ally_ids].astype(jnp.int32), jnp.int32(0))
        best_mem_u = jnp.argmax(a_mem_turns)
        has_mem_u = jnp.max(a_mem_turns) > 0
        mem_pos_u = state.unit_known_enemy_pos[ally_ids[best_mem_u]].astype(jnp.int32)
        if params.enable_motion_scanner and state.scanner_ping_map is not None:
            has_scan_p = jnp.any(state.scanner_ping_map[team] > 0)
            scan_fl = jnp.argmax(state.scanner_ping_map[team].reshape(-1))
            scan_pos = jnp.array([scan_fl // w, scan_fl % w], dtype=jnp.int32)
            has_lse = has_mem_u | has_scan_p
            lse_pos = jnp.where(has_mem_u, mem_pos_u, scan_pos)
        else:
            has_lse = has_mem_u
            lse_pos = mem_pos_u

    # Known enemies (currently visible) -> squad-level focus-fire centroid + BFS distance field
    has_known = any_e_vis | has_lse
    # If enemies are visible, anchor BFS on the highest-priority visible enemy (lowest HP / wounded!)
    e_prio_vis = jnp.where(
        e_vis,
        100.0 - state.unit_hp[enemy_ids].astype(jnp.float32) + jnp.where(state.unit_damaged_this_turn[enemy_ids], 40.0, 0.0),
        jnp.float32(-1e5),
    )
    focus_e_local = jnp.argmax(e_prio_vis)
    focus_e_pos = e_pos[focus_e_local]

    # Squad patrol goal when no enemy is known (flanking center/opposite side, never camping spawn)
    opp_spawn_x = jnp.where(team == 0, jnp.int32(max(2, w - 3)), jnp.int32(min(w - 3, 2)))
    unexp_mask = (~state.explored[team]) & (state.terrain != TILE_FULL_WALL)
    ys_g, xs_g = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    unexp_sc = jnp.where(
        unexp_mask,
        50.0 - jnp.abs(xs_g - opp_spawn_x).astype(jnp.float32) - 0.3 * jnp.abs(ys_g - h // 2).astype(jnp.float32),
        jnp.float32(-1e6),
    )
    unexp_flat = jnp.argmax(unexp_sc.reshape(-1))
    unexp_pos = jnp.array([unexp_flat // w, unexp_flat % w], dtype=jnp.int32)
    patrol_goal = jnp.where(jnp.any(unexp_mask), unexp_pos, jnp.array([h // 2, opp_spawn_x], dtype=jnp.int32))
    if params.enable_mission_objectives and state.objective_mask is not None:
        # BattlescapeGame.cpp:2056-2085: Team 0 hunts MUST_DESTROY objectives; Team 1 guards them!
        rem_obj = state.objective_mask & (state.terrain != TILE_OPEN)
        has_obj = jnp.any(rem_obj)
        obj_flat = jnp.argmax(rem_obj.reshape(-1))
        obj_pos = jnp.array([obj_flat // w, obj_flat % w], dtype=jnp.int32)
        patrol_goal = jnp.where(has_obj, obj_pos, patrol_goal)
    main_goal = jnp.where(any_e_vis, focus_e_pos, jnp.where(has_lse, lse_pos, patrol_goal))

    # Shared multi-hop BFS maps per AI side (1x1 infantry AND 2x2 vehicle/Cyberdisc/Sectopod; gated so an unused
    # footprint size costs 0 BFS sweeps across the batch!)
    bfs_iters = 32 if max(h, w) >= 24 else 14
    bfs_door_mask = state.door_orig_mask if params.enable_door_types else None
    _has_2x2_flag = jnp.asarray(params.enable_true_2x2_footprint, dtype=jnp.bool_) | jnp.asarray(params.enable_large_unit_footprint, dtype=jnp.bool_)
    _u_use_2x2 = _has_2x2_flag & state.unit_is_large[ally_ids]
    _need_1x1_bfs = jnp.any(_a_alive_ok & (~_u_use_2x2))
    _need_2x2_bfs = jnp.any(_a_alive_ok & _u_use_2x2)

    def _bfs_1x1_full(_):
        return _bfs_distance_field(
            state.terrain, main_goal, iters=bfs_iters, large_2x2=False,
            diag_clip=params.enable_diag_clip, edge_code=ec_ai2, edge_block_masks=eb_1x1_ai,
        )

    def _bfs_2x2_full(_):
        return _bfs_distance_field(
            state.terrain, main_goal, iters=bfs_iters, large_2x2=True,
            diag_clip=params.enable_diag_clip,
            strict_2x2=params.enable_large_unit_footprint,
            door_orig_mask=bfs_door_mask, edge_code=ec_ai2,
        )

    if turn_cache is not None:
        # R3.3 (w_R3.3): per-turn BFS cache. A miss computes BOTH full fields (never the R3.6 64.0 placeholder),
        # so a cached field is valid for any later need pattern of the same team / goal / map.
        ew_cur_c = state.edge_w if state.edge_w is not None else turn_cache.ai_prev_edge_w
        en_cur_c = state.edge_n if state.edge_n is not None else turn_cache.ai_prev_edge_n
        bfs_cache_hit = (
            turn_cache.ai_bfs_valid
            & (turn_cache.ai_team == team)
            & (turn_cache.ai_goal[0] == main_goal[0])
            & (turn_cache.ai_goal[1] == main_goal[1])
            & (~jnp.any(state.terrain != turn_cache.ai_prev_terrain))
            & (~jnp.any(ew_cur_c != turn_cache.ai_prev_edge_w))
            & (~jnp.any(en_cur_c != turn_cache.ai_prev_edge_n))
        )
        dist_map_1x1, dist_map_2x2 = gcond(
            ~bfs_cache_hit,
            lambda _: (_bfs_1x1_full(None), _bfs_2x2_full(None)),
            lambda _: (turn_cache.ai_dist_1x1, turn_cache.ai_dist_2x2),
            None,
        )
        turn_cache = turn_cache.replace(
            ai_team=team,
            ai_goal=main_goal,
            ai_dist_1x1=dist_map_1x1,
            ai_dist_2x2=dist_map_2x2,
            ai_bfs_valid=jnp.bool_(True),
            ai_prev_terrain=state.terrain,
            ai_prev_edge_w=ew_cur_c,
            ai_prev_edge_n=en_cur_c,
        )
    else:
        # R3.6: shared per-side BFS, gated so an unused footprint size costs 0 sweeps across the batch
        dist_map_1x1 = gcond(
            _need_1x1_bfs, _bfs_1x1_full,
            lambda _: jnp.full((h, w), jnp.float32(64.0), dtype=jnp.float32),
            None,
        )
        dist_map_2x2 = gcond(
            _need_2x2_bfs, _bfs_2x2_full,
            lambda _: jnp.full((h, w), jnp.float32(64.0), dtype=jnp.float32),
            None,
        )
    if params.enable_multi_storey and state.terrain_3d is not None and state.unit_z is not None:
        # Xilmi AIModule.cpp:3342: 3D multi-floor BFS across (Z, H, W) via stairs, grav-lifts, and 3D flight!
        goal_z_3d = jnp.where(any_e_vis, state.unit_z[enemy_ids[focus_e_local]], jnp.int32(0))
        dist_3d_walk = bfs_distance_field_3d(
            state.terrain_3d, state.floor_mask_3d, state.edge_walls_3d,
            goal_z_3d, main_goal, jnp.bool_(False), iters=bfs_iters,
        )
        dist_3d_fly = bfs_distance_field_3d(
            state.terrain_3d, state.floor_mask_3d, state.edge_walls_3d,
            goal_z_3d, main_goal, jnp.bool_(True), iters=bfs_iters,
        )
    else:
        dist_3d_walk = None
        dist_3d_fly = None

    # Precompute enemy reaction-fire threat attributes for exact crossEnemyVision danger map!
    e_wid_raw = state.unit_weapon_id[enemy_ids]
    e_has_wpn = (e_wid_raw >= 0) if params.enable_exact_throw_facing_and_blast_cleanup else jnp.ones((n,), dtype=jnp.bool_)
    e_wid = jnp.maximum(jnp.int32(0), e_wid_raw) if params.enable_exact_throw_facing_and_blast_cleanup else e_wid_raw
    tu_snap_tbl = rules.weapon_tu_snap_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_snap
    tu_aimed_tbl = rules.weapon_tu_aimed_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_aimed
    acc_snap_tbl = rules.weapon_acc_snap_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_acc_snap
    e_snap_tu = jax.vmap(get_action_tu_cost)(state.unit_max_tu[enemy_ids], tu_snap_tbl[e_wid])
    e_can_rf = (
        e_vis
        & e_has_wpn
        & (jnp.ones((n,), dtype=jnp.bool_) if (params.enable_exact_rf_triggers or params.enable_oxce_rf_overhaul) else (~state.unit_panicked[enemy_ids]))
        & (e_snap_tu > 0)
        & ((state.unit_tu[enemy_ids] >= e_snap_tu) if params.enable_oxce_rf_overhaul else (state.unit_tu[enemy_ids] > e_snap_tu))
        & ((rules.weapon_clip_size[e_wid] < 0) | (state.unit_ammo[enemy_ids] > 0))
    )
    e_rf_score = jax.vmap(reaction_score)(
        state.unit_reactions[enemy_ids], state.unit_tu[enemy_ids], state.unit_max_tu[enemy_ids]
    )
    e_wpn_pow = (
        rules.weapon_power_exact[e_wid]
        if (params.enable_brutal_ai_v9 and params.enable_exact_species_abilities)
        else rules.weapon_power[e_wid]
    ).astype(jnp.float32)
    e_max_r_sq = (
        jnp.minimum(rules.weapon_max_range[e_wid], jnp.int32(15)) ** 2
        if (params.enable_brutal_ai_v9 and params.enable_oxce_accuracy_dropoff)
        else (rules.weapon_max_range[e_wid] ** 2)
    )
    # Precompute effective shade map ONCE (includes personal light, fire light, burning units & roof shade when enabled!)
    _ai_has_dyn_light = (
        params.enable_personal_light
        or params.enable_fire_light
        or params.enable_roof_shade
        or params.enable_oxce_vision_and_flammability
        or params.enable_static_lamps_and_oxce_hand_detonation
    )
    if _ai_has_dyn_light:
        if turn_cache is not None:
            _ai_ll, _ai_fl, turn_cache = refresh_turn_light_cache(state, params, turn_cache)
            eff_shade_map = compute_effective_shade_from_state(
                state, params, lamp_light_override=_ai_ll, fire_light_override=_ai_fl
            )
        else:
            eff_shade_map = compute_effective_shade_from_state(state, params)
    else:
        eff_shade_map = None

    # R6.10: Per-unit enemy-field cache invalidation (side-wide enemy env + per-ally dirty masks)
    _ufc_use_rf9 = not (params.enable_strafe_and_run and (not params.enable_brutal_ai_v9))
    if unit_cache is not None:
        _ufc_eff_sh = (
            eff_shade_map
            if eff_shade_map is not None
            else jnp.clip(jnp.int32(params.world_shade) - state.light_map.astype(jnp.int32), 0, 15)
        )
        _ufc_side_ok, _ufc_u_dirty, _ufc_atk7_dirty, _ufc_snap = compute_unit_cache_dirty(
            unit_cache, state, params, team, main_goal, _ufc_eff_sh, vis_team,
            ally_ids, enemy_ids, e_pos, e_vis, e_vis_strict,
            e_can_rf, e_rf_score, e_wpn_pow, e_max_r_sq, h, w,
        )
    else:
        _ufc_side_ok = jnp.bool_(False)
        _ufc_u_dirty = None
        _ufc_atk7_dirty = None
        _ufc_snap = None

    if params.enable_brutal_ai_v9 or params.enable_brutal_ai_v11:
        # Xilmi AIModule.cpp:3465-3476 (enemyReachable): shared enemy next-turn TU reachability map + FoW-legal known_mine!
        if unit_cache is not None:
            _ec2_arg = ec_ai2 if ec_ai2 is not None else jnp.int32(0)
            _eb1_arg = eb_1x1_ai if eb_1x1_ai is not None else jnp.int32(0)

            def _calc_ert_dtg(tr, sm, ep, ev, emtu, ec2_c, eb1_c):
                ec2_u = ec2_c if ec_ai2 is not None else None
                eb1_u = eb1_c if eb_1x1_ai is not None else None
                ert = _compute_enemy_reach_tu(tr, ep, ev, emtu, iters=10, edge_code=ec2_u, edge_block_masks=eb1_u)
                dtg = (
                    _PB.discover_threat_grid_pallas(tr, sm, ert, edge_code=ec2_u)
                    if _PB.pallas_brutal_enabled()
                    else jnp.zeros((h, w), dtype=jnp.float32)
                )
                return ert, dtg

            _ert_rec, _dtg_rec = compact_map(
                ~_ufc_side_ok,
                _calc_ert_dtg,
                state.terrain, state.smoke, e_pos, e_vis, state.unit_max_tu[enemy_ids],
                _ec2_arg, _eb1_arg,
            )
            enemy_reach_tu_v9 = jnp.where(_ufc_side_ok, unit_cache.enemy_reach_tu_v9, _ert_rec)
            disc_threat_grid_v9 = (
                jnp.where(_ufc_side_ok, unit_cache.disc_threat_grid_v9, _dtg_rec)
                if _PB.pallas_brutal_enabled()
                else None
            )
        else:
            enemy_reach_tu_v9 = _compute_enemy_reach_tu(state.terrain, e_pos, e_vis, state.unit_max_tu[enemy_ids], iters=10, edge_code=ec_ai2, edge_block_masks=eb_1x1_ai)
            disc_threat_grid_v9 = (
                _PB.discover_threat_grid_pallas(state.terrain, state.smoke, enemy_reach_tu_v9, edge_code=ec_ai2)
                if _PB.pallas_brutal_enabled()
                else None
            )
        known_mine_v9 = (state.prox_mine == team) | (vis_team & (state.prox_mine >= 0))
    else:
        enemy_reach_tu_v9 = None
        disc_threat_grid_v9 = None
        known_mine_v9 = None
    if params.enable_brutal_ai_v11:
        # Xilmi AIModule.cpp:3374-3386 (bestFriendReachable): squad-wide 6-iter TU reachability for coordinated FoW scouting!
        friend_reach_tu_v11 = _compute_enemy_reach_tu(
            state.terrain,
            state.unit_pos[ally_ids],
            state.unit_alive[ally_ids] & ally_is_own,
            state.unit_tu[ally_ids],
            iters=6,
            edge_code=ec_ai2,
            edge_block_masks=eb_1x1_ai,
        )
    else:
        friend_reach_tu_v11 = None

    # Helper: count visible enemies that have LoS to tile pos (unit-independent; skips RF/civ danger)
    def _tile_spotters_only(pos: jnp.ndarray) -> jnp.ndarray:
        p_flat = pos[0] * w + pos[1]
        eff_sh = (
            eff_shade_map[pos[0], pos[1]]
            if eff_shade_map is not None
            else jnp.clip(jnp.int32(params.world_shade) - state.light_map[pos[0], pos[1]].astype(jnp.int32), 0, 15)
        )
        opp_has_darkvis = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (opp == 1)

        def _chk_e_sp(j):
            ep = e_pos[j]
            if params.enable_large_unit_footprint:
                offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                etiles = jnp.clip(ep[None, :] + offs, 0, jnp.array([h - 1, w - 1], dtype=jnp.int32))
                act4 = jnp.array([True, False, False, False], dtype=jnp.bool_) | state.unit_is_large[enemy_ids[j]]
                d2_4 = jnp.sum((etiles - pos[None, :]) ** 2, axis=-1)
                best_k = jnp.argmin(jnp.where(act4, d2_4, jnp.int32(999999)))
                ep_use = etiles[best_k]
                d2 = d2_4[best_k]
            else:
                ep_use = ep
                d2 = jnp.sum((ep - pos) ** 2)
            in_nv = (~((~opp_has_darkvis) & (eff_sh > 9))) | (d2 <= 81)
            los = e_vis[j] & (d2 <= 400) & in_nv & fast_has_los(
                env.geom, t_flat, s_flat, ep_use[0] * w + ep_use[1], p_flat, wall_bits=wall_bits, has_smoke=has_smoke,
                near_smoke_halving=(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v9 else False),
                edge_code=ec_ai,
            )
            return los.astype(jnp.int32)

        return jnp.sum(jax.vmap(_chk_e_sp)(jnp.arange(n, dtype=jnp.int32)))

    # ---- R5.2: Active-unit mask, hoisted per-side tables (shrinks _eval_unit closure by ~65 KB/game),
    # and shared deduplicated per-(tile, enemy/corpse/ally) LOS tables across all units' 7x7 / 3x3 windows ----
    _use_los_dedup = os.environ.get("JAXCOM_BOT_LOS_DEDUP", "1") != "0"
    _use_unit_compact = os.environ.get("JAXCOM_BOT_COMPACT", "1") != "0"
    _unit_chunks = max(1, int(os.environ.get("JAXCOM_BOT_UNIT_CHUNKS", "4")))
    _ray_chunk = max(256, int(os.environ.get("JAXCOM_BOT_RAY_CHUNK", "262144")))

    _a_pos = state.unit_pos[ally_ids]
    _a_pos_c = jnp.stack([jnp.clip(_a_pos[:, 0], 0, h - 1), jnp.clip(_a_pos[:, 1], 0, w - 1)], axis=-1)
    _u_wake_pause = (
        (jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & state.unit_just_woke[ally_ids])
        if (params.enable_exact_zombify_psi_and_blast and state.unit_just_woke is not None)
        else jnp.zeros((n,), dtype=jnp.bool_)
    )
    _u_has_legal = jnp.any(mask[: n * k_per_u].reshape(n, k_per_u), axis=-1)
    _u_active = (
        state.unit_alive[ally_ids]
        & ally_is_own
        & (~state.unit_panicked[ally_ids])
        & (~state.done)
        & (~_u_wake_pause)
        & _u_has_legal
    )

    # Hoist large state-grid queries out of _eval_unit so compact_eval_units never gathers unit_visible / lse / scanner / ai_danger / grenade_timer
    _gn_live = state.ground_grenade_timer >= 0
    _gn_pad = jnp.pad(_gn_live, 2, mode="constant", constant_values=False)
    _in_live_nade_grid = (
        _gn_pad[2:-2, 2:-2]
        | _gn_pad[1:-3, 2:-2] | _gn_pad[3:-1, 2:-2] | _gn_pad[2:-2, 1:-3] | _gn_pad[2:-2, 3:-1]
        | _gn_pad[1:-3, 1:-3] | _gn_pad[1:-3, 3:-1] | _gn_pad[3:-1, 1:-3] | _gn_pad[3:-1, 3:-1]
        | _gn_pad[:-4, 2:-2] | _gn_pad[4:, 2:-2] | _gn_pad[2:-2, :-4] | _gn_pad[2:-2, 4:]
    )
    _e_in_live_nade = _in_live_nade_grid[jnp.clip(e_pos[:, 0], 0, h - 1), jnp.clip(e_pos[:, 1], 0, w - 1)]
    _a_sees_any = jnp.any(
        e_vis_strict[None, :] & state.unit_visible[ally_ids[:, None], e_pos[None, :, 0], e_pos[None, :, 1]],
        axis=-1,
    )
    _e_lse_known = lse_team[e_pos[:, 0], e_pos[:, 1]] > 0.05
    _lse_max_lt_half = jnp.max(lse_team) < 0.5
    _lse1_rev_map = (
        (state.last_seen_enemy[1] >= jnp.float32(0.95))
        if (params.enable_oxce_rf_threshold_and_killer_reveal and (not params.enable_brutal_ai_v9))
        else None
    )
    _no_ping_yet = (jnp.max(state.scanner_ping_map[team]) == 0) if state.scanner_ping_map is not None else jnp.bool_(True)
    _no_ping_yet_v9 = (jnp.max(state.scanner_ping_map[team]) == 0) if state.scanner_ping_map is not None else jnp.bool_(False)
    if params.enable_mind_probe_and_c4 and state.ai_danger_map is not None:
        _a_ny8 = jnp.clip(_a_pos[:, 0:1] + DIR_DY[None, :], 0, h - 1)
        _a_nx8 = jnp.clip(_a_pos[:, 1:2] + DIR_DX[None, :], 0, w - 1)
        _a_nbr_danger = state.ai_danger_map[team, _a_ny8, _a_nx8]
    else:
        _a_nbr_danger = None
    _gw_sc_grid = (
        item_pickup_score(state.ground_weapon_id, state.ground_weapon_ammo, rules, use_exact_power=params.enable_exact_species_abilities)
        if (params.enable_ground_loot and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None)
        else None
    )
    _carried_m_allies = (
        get_carried_body_mask(state, params)[ally_ids]
        if (params.enable_deep_brutal_ai or params.enable_exact_medikit)
        else None
    )
    _mr_allies = get_morale_restored(state)[ally_ids] if params.enable_exact_medikit else None
    _carried_wt_allies = (
        compute_carried_weight(state, params)[ally_ids]
        if (params.enable_ground_loot and params.enable_encumbrance and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None)
        else None
    )

    if params.enable_brutal_ai_v5 or params.enable_brutal_ai_v10:
        if params.enable_brutal_ai_v10:
            _c_exp = state.explored[team, state.unit_pos[:, 0], state.unit_pos[:, 1]] | (state.unit_orig_team == team)
            _corpse_m_v5 = (~state.unit_alive) & (~state.unit_unconscious) & (state.unit_hp <= 0) & _c_exp
        else:
            _corpse_m_v5 = (~state.unit_alive) & (~state.unit_unconscious) & (state.unit_hp <= 0) & (state.unit_orig_team == team)
    else:
        _corpse_m_v5 = None

    _a_wid_raw = state.unit_weapon_id[ally_ids]
    _a_has_wpn = (_a_wid_raw >= 0) if (params.enable_exact_throw_facing_and_blast_cleanup or params.enable_brutal_ai_v9) else jnp.ones((n,), dtype=jnp.bool_)
    _a_wid = jnp.maximum(jnp.int32(0), _a_wid_raw) if (params.enable_exact_throw_facing_and_blast_cleanup or params.enable_brutal_ai_v9) else _a_wid_raw
    _a_max_tu = state.unit_max_tu[ally_ids]
    _a_snap_tu = jnp.where(_a_has_wpn, jax.vmap(get_action_tu_cost)(_a_max_tu, tu_snap_tbl[_a_wid]), jnp.int32(0))
    if params.enable_brutal_ai_v9 or params.enable_brutal_ai_v11:
        _a_aimed_tu = jnp.where(_a_has_wpn, jax.vmap(get_action_tu_cost)(_a_max_tu, tu_aimed_tbl[_a_wid]), jnp.int32(0))
        _a_auto_tu = jnp.where(_a_has_wpn, jax.vmap(get_action_tu_cost)(_a_max_tu, rules.weapon_tu_auto[_a_wid]), jnp.int32(0))
        _a_min_attack_tu = jnp.where(_a_snap_tu > 0, _a_snap_tu, jnp.where(_a_aimed_tu > 0, _a_aimed_tu, _a_auto_tu))
    else:
        _a_min_attack_tu = _a_snap_tu
    _a_sp = state.unit_species[ally_ids]
    _a_is_melee = (_a_sp == SPECIES_CHRYSSALID) | (_a_sp == SPECIES_ZOMBIE)
    if params.enable_full_xcom1_roster:
        _a_is_melee = _a_is_melee | (_a_sp == SPECIES_REAPER) | (_a_sp == SPECIES_SILACOID)
    _a_is_mc = state.unit_team[ally_ids] != state.unit_orig_team[ally_ids]
    _a_wmax_r2 = rules.weapon_max_range[_a_wid] ** 2

    if _use_los_dedup:
        _opp_has_darkvis = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (opp == 1)
        _eff_sh_grid = (
            eff_shade_map
            if eff_shade_map is not None
            else jnp.clip(jnp.int32(params.world_shade) - state.light_map.astype(jnp.int32), 0, 15)
        )
        _nsh_v9 = bool(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v9 else False)
        _nsh_v6 = bool(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v6 else False)
        _rad_exp = 3 if (params.enable_brutal_ai_v10 or params.enable_brutal_ai_v11) else 1
        _max_t_exp = min(h * w, n * ((2 * _rad_exp + 1) ** 2))
        _u_exp_mask = (_u_active & _ufc_u_dirty) if (unit_cache is not None and _ufc_use_rf9) else _u_active
        _tile_need_exp = _union_window_mask(_a_pos, _u_exp_mask, h, w, _rad_exp) & any_e_vis
        _ut_exp_flat, _ut_exp_cnt = fast_nonzero_1d(_tile_need_exp.reshape(-1), _max_t_exp)
        _ut_exp_val = jnp.arange(_max_t_exp, dtype=jnp.int32) < _ut_exp_cnt
        _ut_exp_y = _ut_exp_flat // w
        _ut_exp_x = _ut_exp_flat % w
        _ut_exp_sh = _eff_sh_grid[_ut_exp_y, _ut_exp_x]  # (MAX_T,)
        if params.enable_large_unit_footprint:
            _offs4 = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
            _et4 = jnp.clip(e_pos[:, None, :] + _offs4[None, :, :], 0, jnp.array([h - 1, w - 1], dtype=jnp.int32))  # (n, 4, 2)
            _eact4 = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[enemy_ids, None]  # (n, 4)
            _d2_4 = (_et4[None, :, :, 0] - _ut_exp_y[:, None, None]) ** 2 + (_et4[None, :, :, 1] - _ut_exp_x[:, None, None]) ** 2  # (MAX_T, n, 4)
            _bk_exp = jnp.argmin(jnp.where(_eact4[None, :, :], _d2_4, jnp.int32(999999)), axis=-1)  # (MAX_T, n)
            _d2_exp = jnp.take_along_axis(_d2_4, _bk_exp[:, :, None], axis=-1)[..., 0]
            _et4_flat = _et4[:, :, 0] * w + _et4[:, :, 1]  # (n, 4)
            _src_exp = jnp.take_along_axis(jnp.broadcast_to(_et4_flat[None, :, :], (_max_t_exp, n, 4)), _bk_exp[:, :, None], axis=-1)[..., 0]
        else:
            _d2_exp = (e_pos[None, :, 0] - _ut_exp_y[:, None]) ** 2 + (e_pos[None, :, 1] - _ut_exp_x[:, None]) ** 2
            _src_exp = jnp.broadcast_to((e_pos[:, 0] * w + e_pos[:, 1])[None, :], (_max_t_exp, n))
        _in_nv_exp = (~((~_opp_has_darkvis) & (_ut_exp_sh[:, None] > 9))) | (_d2_exp <= 81)
        _act_exp = _ut_exp_val[:, None] & e_vis[None, :] & (_d2_exp <= 400) & _in_nv_exp
        _dst_exp = jnp.broadcast_to(_ut_exp_flat[:, None], (_max_t_exp, n))
        _r1_act_parts = [_act_exp.reshape(-1)]
        _r1_src_parts = [_src_exp.reshape(-1)]
        _r1_dst_parts = [_dst_exp.reshape(-1)]
        _r1_nsh_parts = [jnp.full((_max_t_exp * n,), _nsh_v9, dtype=jnp.bool_)]
        _r1_smk_parts = [jnp.ones((_max_t_exp * n,), dtype=jnp.bool_)]
        _r1_off = _max_t_exp * n

        _max_t3 = min(h * w, n * 9)
        if params.enable_brutal_ai_v5 or params.enable_brutal_ai_v10:
            _n_tot_c = state.unit_alive.shape[0]
            _u_need_corp = _u_active & (~_a_is_mc) & (~_a_is_melee)
            _tile_need_corp = _union_window_mask(_a_pos, _u_need_corp, h, w, 1) & jnp.any(_corpse_m_v5)
            _ut_c_flat, _ut_c_cnt = fast_nonzero_1d(_tile_need_corp.reshape(-1), _max_t3)
            _ut_c_val = jnp.arange(_max_t3, dtype=jnp.int32) < _ut_c_cnt
            _ut_c_y = _ut_c_flat // w
            _ut_c_x = _ut_c_flat % w
            _d2_c = (state.unit_pos[None, :, 0] - _ut_c_y[:, None]) ** 2 + (state.unit_pos[None, :, 1] - _ut_c_x[:, None]) ** 2
            _act_c = _ut_c_val[:, None] & _corpse_m_v5[None, :] & (_d2_c <= 196)
            _src_c = jnp.broadcast_to(_ut_c_flat[:, None], (_max_t3, _n_tot_c))
            _dst_c = jnp.broadcast_to((state.unit_pos[:, 0] * w + state.unit_pos[:, 1])[None, :], (_max_t3, _n_tot_c))
            _r1_act_parts.append(_act_c.reshape(-1))
            _r1_src_parts.append(_src_c.reshape(-1))
            _r1_dst_parts.append(_dst_c.reshape(-1))
            _r1_nsh_parts.append(jnp.zeros((_max_t3 * _n_tot_c,), dtype=jnp.bool_))
            _r1_smk_parts.append(jnp.ones((_max_t3 * _n_tot_c,), dtype=jnp.bool_))
            _r1_corp_sl = (_r1_off, _r1_off + _max_t3 * _n_tot_c)
            _r1_off += _max_t3 * _n_tot_c
        else:
            _r1_corp_sl = None

        if params.enable_brutal_ai_v11:
            _tile_need_cud = _union_window_mask(_a_pos, _u_active, h, w, 1)
            _ut_cud_flat, _ut_cud_cnt = fast_nonzero_1d(_tile_need_cud.reshape(-1), _max_t3)
            _ut_cud_val = jnp.arange(_max_t3, dtype=jnp.int32) < _ut_cud_cnt
            _ut_cud_y = _ut_cud_flat // w
            _ut_cud_x = _ut_cud_flat % w
            _d2_cud = (_a_pos[None, :, 0] - _ut_cud_y[:, None]) ** 2 + (_a_pos[None, :, 1] - _ut_cud_x[:, None]) ** 2
            _a_own_alive = state.unit_alive[ally_ids] & ally_is_own
            _act_cud = _ut_cud_val[:, None] & _a_own_alive[None, :] & (_d2_cud < 25)
            _src_cud = jnp.broadcast_to(_ut_cud_flat[:, None], (_max_t3, n))
            _dst_cud = jnp.broadcast_to((_a_pos[:, 0] * w + _a_pos[:, 1])[None, :], (_max_t3, n))
            _r1_act_parts.append(_act_cud.reshape(-1))
            _r1_src_parts.append(_src_cud.reshape(-1))
            _r1_dst_parts.append(_dst_cud.reshape(-1))
            _r1_nsh_parts.append(jnp.zeros((_max_t3 * n,), dtype=jnp.bool_))
            _r1_smk_parts.append(jnp.zeros((_max_t3 * n,), dtype=jnp.bool_))
            _r1_cud_sl = (_r1_off, _r1_off + _max_t3 * n)
            _r1_off += _max_t3 * n
        else:
            _r1_cud_sl = None

        _r1_res = _eval_rays_compact(
            env.geom, t_flat, s_flat, wall_bits, has_smoke, ec_ai,
            jnp.concatenate(_r1_act_parts, axis=0),
            jnp.concatenate(_r1_src_parts, axis=0),
            jnp.concatenate(_r1_dst_parts, axis=0),
            jnp.concatenate(_r1_nsh_parts, axis=0),
            jnp.concatenate(_r1_smk_parts, axis=0),
            max_chunk=_ray_chunk,
        )
        _exp_los_ut = _r1_res[: _max_t_exp * n].reshape(_max_t_exp, n)
        _ut_exp_safe = jnp.where(_ut_exp_val, _ut_exp_flat, jnp.int32(h * w))
        _exp_los_map = jnp.zeros((h * w, n), dtype=jnp.bool_).at[_ut_exp_safe].set(_exp_los_ut, mode="drop").reshape(h, w, n)
        _exp_sp_map = jnp.sum(_exp_los_map.astype(jnp.int32), axis=-1)

        if _r1_corp_sl is not None:
            _corp_res_ut = _r1_res[_r1_corp_sl[0] : _r1_corp_sl[1]].reshape(_max_t3, _n_tot_c)
            _corp_cnt_ut = jnp.sum(_corp_res_ut.astype(jnp.float32), axis=-1)
            _ut_c_safe = jnp.where(_ut_c_val, _ut_c_flat, jnp.int32(h * w))
            _corpse_los_map = jnp.zeros((h * w,), dtype=jnp.float32).at[_ut_c_safe].set(_corp_cnt_ut, mode="drop").reshape(h, w)
        else:
            _corpse_los_map = None

        if _r1_cud_sl is not None:
            _cud_res_ut = _r1_res[_r1_cud_sl[0] : _r1_cud_sl[1]].reshape(_max_t3, n)
            _ut_cud_safe = jnp.where(_ut_cud_val, _ut_cud_flat, jnp.int32(h * w))
            _cuddle_los_map = jnp.zeros((h * w, n), dtype=jnp.bool_).at[_ut_cud_safe].set(_cud_res_ut, mode="drop").reshape(h, w, n)
        else:
            _cuddle_los_map = None
    else:
        _exp_los_map = None
        _exp_sp_map = None
        _corpse_los_map = None
        _cuddle_los_map = None

    # Helper: count visible enemies that have LoS to tile pos AND compute exact Reaction-Fire danger at pos!
    def _tile_exposure_and_rf_danger(pos: jnp.ndarray, my_rem_rf_score: jnp.ndarray, actor_uid: jnp.ndarray | None = None):
        p_flat = pos[0] * w + pos[1]
        if _exp_los_map is None:
            eff_sh = (
                eff_shade_map[pos[0], pos[1]]
                if eff_shade_map is not None
                else jnp.clip(jnp.int32(params.world_shade) - state.light_map[pos[0], pos[1]].astype(jnp.int32), 0, 15)
            )
            opp_has_darkvis = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (opp == 1)
        else:
            _los_tile_pre = _exp_los_map[pos[0], pos[1]]

        def _chk_e(j):
            ep = e_pos[j]
            if params.enable_large_unit_footprint:
                # Check closest of 4 tiles for 2x2 enemy (TileEngine.cpp:312-337, AIModule.cpp:5520-5555)
                offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                etiles = jnp.clip(ep[None, :] + offs, 0, jnp.array([h - 1, w - 1], dtype=jnp.int32))
                act4 = jnp.array([True, False, False, False], dtype=jnp.bool_) | state.unit_is_large[enemy_ids[j]]
                d2_4 = jnp.sum((etiles - pos[None, :]) ** 2, axis=-1)
                best_k = jnp.argmin(jnp.where(act4, d2_4, jnp.int32(999999)))
                ep_use = etiles[best_k]
                d2 = d2_4[best_k]
            else:
                ep_use = ep
                d2 = jnp.sum((ep - pos) ** 2)
            if _exp_los_map is not None:
                los = _los_tile_pre[j]
            else:
                in_nv = (~((~opp_has_darkvis) & (eff_sh > 9))) | (d2 <= 81)
                los = e_vis[j] & (d2 <= 400) & in_nv & fast_has_los(
                    env.geom, t_flat, s_flat, ep_use[0] * w + ep_use[1], p_flat, wall_bits=wall_bits, has_smoke=has_smoke,
                    near_smoke_halving=(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v9 else False),
                    edge_code=ec_ai,
                )
            # Enemy can react if in 90-deg view sector OR gotHit, in range, has TU, and reaction score >= ours
            e_look_dir = (
                jnp.where((state.unit_species[enemy_ids[j]] == SPECIES_HWP) | (state.unit_species[enemy_ids[j]] == SPECIES_HOVERTANK), state.unit_turret_facing[enemy_ids[j]].astype(jnp.int32), state.unit_facing[enemy_ids[j]])
                if (params.enable_hwp_turret and state.unit_turret_facing is not None)
                else state.unit_facing[enemy_ids[j]]
            )
            e_got_hit = (
                state.unit_was_hit_by[enemy_ids[j], actor_uid]
                if (params.enable_exact_hit_memory_and_berserk and state.unit_was_hit_by is not None and actor_uid is not None)
                else state.unit_got_hit[enemy_ids[j]]
            )
            in_cone = in_view_sector(ep_use, e_look_dir, pos) | e_got_hit
            rf_threat = (
                los
                & e_can_rf[j]
                & (d2 <= e_max_r_sq[j])
                & in_cone
                & (e_rf_score[j] >= my_rem_rf_score - 1.5)
            )
            if params.enable_oxce_rf_threshold_and_killer_reveal:
                # OXCE TileEngine.cpp:2617-2645 (oxceReactionFireThreshold = 25%):
                # Enemy ranged reactor below 25% snap accuracy at pos (after wounds & OXCE range dropoff) won't RF!
                e_id_j = enemy_ids[j]
                e_w_j = e_wid[j]
                if params.enable_exact_accuracy and state.unit_body_wounds is not None:
                    e_off_j = state.unit_offhand_occupied[e_id_j] if state.unit_offhand_occupied is not None else jnp.bool_(False)
                    e_rf_acc = get_firing_accuracy_exact(
                        state.unit_firing[e_id_j], acc_snap_tbl[e_w_j], state.unit_kneeling[e_id_j],
                        state.unit_hp[e_id_j], state.unit_max_hp[e_id_j],
                        state.unit_body_wounds[e_id_j], rules.weapon_two_handed[e_w_j], e_off_j,
                    )
                else:
                    e_rf_acc = get_firing_accuracy(
                        state.unit_firing[e_id_j], acc_snap_tbl[e_w_j], state.unit_kneeling[e_id_j],
                        state.unit_hp[e_id_j], state.unit_max_hp[e_id_j],
                        firing_wounds(params, state.unit_body_wounds[e_id_j] if state.unit_body_wounds is not None else None,
                                      state.unit_wounds[e_id_j], rules.weapon_two_handed[e_w_j]),
                    )
                if params.enable_oxce_accuracy_dropoff or (not params.enable_brutal_ai_v9):
                    e_rf_acc = apply_oxce_range_dropoff(e_rf_acc, ep_use, pos, jnp.int32(MODE_SNAP))
                rf_threat = rf_threat & (e_rf_acc >= jnp.int32(25))
            if params.enable_deep_brutal_ai and params.enable_oxce_rf_overhaul:
                # OXCE TileEngine.cpp:2596, 2810: adjacent non-large (or 2x2 Reaper) enemy with melee TU threatens CQC RF!
                e_id_m = enemy_ids[j]
                e_sp_m = state.unit_species[e_id_m]
                e_is_claw_m = (e_sp_m == SPECIES_CHRYSSALID) | (e_sp_m == SPECIES_ZOMBIE) | (e_sp_m == SPECIES_REAPER) | (e_sp_m == SPECIES_SILACOID)
                e_can_cqc_sz = (~state.unit_is_large[e_id_m]) | (e_sp_m == SPECIES_REAPER)
                e_cheb = jnp.maximum(jnp.abs(ep_use[0] - pos[0]), jnp.abs(ep_use[1] - pos[1]))
                e_m_tu = jnp.where(
                    e_is_claw_m & (jnp.bool_(params.enable_exact_melee) | jnp.bool_(params.enable_exact_zombification)),
                    jnp.int32(15),
                    get_action_tu_cost(state.unit_max_tu[e_id_m], jnp.int32(rules.stun_rod_tu_pct)),
                )
                cqc_pair_ok = is_valid_melee_pair(state.terrain, ep_use, pos) if params.enable_exact_melee else (e_cheb == 1)
                gb_threat = (
                    jnp.asarray(params.enable_melee, dtype=jnp.bool_)
                    & e_vis[j]
                    & e_can_cqc_sz
                    & cqc_pair_ok
                    & in_cone
                    & (state.unit_tu[e_id_m] >= e_m_tu)
                    & (e_rf_score[j] >= my_rem_rf_score - 1.5)
                )
                rf_threat = rf_threat | gb_threat
            # Threat weighted by weapon power & closeness
            danger = jnp.where(rf_threat, e_wpn_pow[j] * (1.25 - 0.025 * jnp.sqrt(jnp.maximum(d2.astype(jnp.float32), 1.0))), 0.0)
            return los.astype(jnp.int32), danger

        sp, dn = jax.vmap(_chk_e)(jnp.arange(n, dtype=jnp.int32))
        tot_dn = jnp.sum(dn)
        if params.enable_oxce_sneak_and_rf_threshold:
            # OXCE TileEngine.cpp:2567: Team 1 aliens respect armed civilian close-range RF threat (d <= 6)!
            civ_d2 = jnp.sum((state.civ_pos - pos[None, :]) ** 2, axis=-1)
            civ_los = jax.vmap(
                lambda cp: fast_has_los(
                    env.geom, t_flat, s_flat, cp[0] * w + cp[1], p_flat, wall_bits=wall_bits, has_smoke=has_smoke,
                    near_smoke_halving=(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v9 else False),
                    edge_code=ec_ai,
                )
            )(state.civ_pos)
            civ_rf_ok = (
                jnp.asarray(params.enable_civilians, dtype=jnp.bool_)
                & jnp.asarray(params.enable_exact_civilians, dtype=jnp.bool_)
                & (team == 1)
                & state.civ_alive
                & (civ_d2 <= 36)
                & civ_los
                & (jnp.float32(30.0) >= my_rem_rf_score - 1.5)
            )
            tot_dn = tot_dn + jnp.sum(jnp.where(civ_rf_ok, jnp.float32(22.0), jnp.float32(0.0)))
        return jnp.sum(sp), tot_dn

    # Helper: Xilmi getCoverValue (L6433-6525) — directional cover specifically blocking known enemies!
    def _directional_cover_value(pos: jnp.ndarray) -> jnp.ndarray:
        def _dir_cov(d):
            ny = pos[0] + DIR_DY[d]
            nx = pos[1] + DIR_DX[d]
            in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            cy = jnp.clip(ny, 0, h - 1)
            cx = jnp.clip(nx, 0, w - 1)
            tval = state.terrain[cy, cx]
            block = jnp.where(
                in_b,
                jnp.where(tval == TILE_FULL_WALL, 1.5, jnp.where(tval == TILE_HALF_COVER, 1.0, 0.0)),
                0.0,
            )
            if ec_ai2 is not None:
                # getCoverValue on the W/N wall parts between pos and the neighbour (Xilmi AIModule.cpp:6433-6525):
                # a Stop_LOS wall counts like a bigwall, a window / fence like low cover (two-way diagonal rule)
                cp_e = ec_ai2[pos[0], pos[1]]
                cq_e = ec_ai2[cy, cx]
                e_full = EW.transition_block(cp_e, cq_e, DIR_DY[d], DIR_DX[d], base=EW.B_LOS, use_nb=False)
                e_half = EW.transition_block(cp_e, cq_e, DIR_DY[d], DIR_DX[d], base=EW.B_COV, use_nb=False)
                block = jnp.maximum(block, jnp.where(in_b & e_full, 1.5, jnp.where(in_b & e_half, 1.0, 0.0)))
            # Weight by enemies in direction d (1.0/dist) and d+-1 (0.5/dist)
            def _e_w(j):
                ep = e_pos[j]
                ed = direction_from_delta(ep[0] - pos[0], ep[1] - pos[1])
                dist = jnp.sqrt(jnp.maximum(jnp.sum((ep - pos) ** 2).astype(jnp.float32), 1.0))
                diff_d = jnp.minimum((d - ed) % 8, (ed - d) % 8)
                w_dir = jnp.where(diff_d == 0, 1.0 / dist, jnp.where(diff_d == 1, 0.5 / dist, 0.0))
                return jnp.where(e_vis[j], w_dir, 0.0), jnp.where(e_vis[j], 2.0 / dist, 0.0)

            ew, etot = jax.vmap(_e_w)(jnp.arange(n, dtype=jnp.int32))
            # If no visible enemies, evaluate cover toward main_goal
            gd = direction_from_delta(main_goal[0] - pos[0], main_goal[1] - pos[1])
            gdiff = jnp.minimum((d - gd) % 8, (gd - d) % 8)
            g_mod = jnp.where(gdiff == 0, 0.5, jnp.where(gdiff == 1, 0.25, 0.0))
            dir_mod = jnp.where(any_e_vis, jnp.sum(ew) / jnp.maximum(jnp.sum(etot), 1e-4), g_mod)
            return block * dir_mod

        cov = jnp.sum(jax.vmap(_dir_cov)(jnp.arange(8, dtype=jnp.int32)))
        if params.enable_brutal_ai_v6:
            # Xilmi AIModule.cpp:6442 (getCoverValue): tiles next to openable doorways have 0 cover value!
            cov = jnp.where(adj_door_grid[pos[0], pos[1]], jnp.float32(0.0), cov)
            # Xilmi AIModule.cpp:4225-4236: halve cover score on tiles holding dead/unconscious friendly bodies!
            has_ally_body = jnp.any(
                (~state.unit_alive)
                & (state.unit_orig_team == team)
                & (state.unit_pos[:, 0] == pos[0])
                & (state.unit_pos[:, 1] == pos[1])
            )
            cov = jnp.where(has_ally_body, cov * jnp.float32(0.5), cov)
        if params.enable_brutal_ai_v8 and params.enable_roof_shade and state.roof_mask is not None:
            # Xilmi AIModule.cpp:4206-4216 (inDoors): tiles under an overhead roof receive an indoor cover bonus!
            cov = cov + jnp.where(state.roof_mask[pos[0], pos[1]], jnp.float32(0.30), jnp.float32(0.0))
        elev_bonus = jnp.where(
            jnp.asarray(params.enable_elevation, dtype=jnp.bool_),
            0.35 * state.terrain_elev[pos[0], pos[1]].astype(jnp.float32),
            0.0,
        )
        return cov + elev_bonus

    # R6.10: Precompute per-unit enemy-field tables (sp7, sp9, rf9, cov9, disc7) ONLY on active dirty units (~1/8)!
    if unit_cache is not None:
        def _eval_ufc_unit(local_u):
            uid = ally_ids[local_u]
            pos = state.unit_pos[uid]
            facing = state.unit_facing[uid]
            tu = state.unit_tu[uid]
            max_tu = state.unit_max_tu[uid]
            kneeling = state.unit_kneeling[uid]
            my_rf = reaction_score(state.unit_reactions[uid], tu, max_tu)
            cur_sp, cur_rf = _tile_exposure_and_rf_danger(pos, my_rf, actor_uid=uid)
            cur_cov = _directional_cover_value(pos)

            def _dir_fields(d):
                ny = jnp.clip(pos[0] + DIR_DY[d], 0, h - 1)
                nx = jnp.clip(pos[1] + DIR_DX[d], 0, w - 1)
                npos = jnp.array([ny, nx], dtype=jnp.int32)
                is_door = params.enable_doors & (state.terrain[ny, nx] == TILE_DOOR_CLOSED)
                climb_tu_ai = (
                    jnp.where(
                        jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (~state.unit_is_flying[uid]) & (~is_door)
                        & (state.terrain_elev[ny, nx] > state.terrain_elev[pos[0], pos[1]]),
                        jnp.int32(2),
                        jnp.int32(0),
                    )
                    if params.enable_brutal_ai_v9
                    else jnp.int32(0)
                )
                if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                    ai_orth_tu = jnp.where(
                        state.unit_is_flying[uid],
                        jnp.int32(4),
                        jnp.maximum(jnp.int32(4), state.terrain_tu_cost[ny, nx].astype(jnp.int32)),
                    )
                    ai_step_tu = jnp.where((d % 2) == 1, (ai_orth_tu * 3) // 2, ai_orth_tu)
                    move_tu = jnp.where(is_door, jnp.int32(4), ai_step_tu + climb_tu_ai)
                else:
                    move_tu = jnp.where(is_door, jnp.int32(4), jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4)) + climb_tu_ai)
                if ec_ai2 is not None:
                    e_fd_ai, e_ufo_ai, _, _, _, _ = EW.find_closed_door(state.edge_w, state.edge_n, pos[0], pos[1], d)
                    e_ufo_ai = e_fd_ai & e_ufo_ai & (~is_door)
                    e_wc_ai = EW.wall_tu_cost(state.edge_w, state.edge_n, pos[0], pos[1], d)
                    move_tu = jnp.where(e_ufo_ai, jnp.int32(4), move_tu + jnp.where(is_door, jnp.int32(0), e_wc_ai))
                    is_door = is_door | e_ufo_ai
                walk_turn_tu = jnp.int32(0) if params.enable_free_walk_turn else turn_steps(facing, d)
                standup_tu = jnp.where(kneeling & (~is_door), jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
                cost = walk_turn_tu + move_tu + standup_tu
                rem_tu = jnp.maximum(0, tu - cost)
                rem_rf = reaction_score(state.unit_reactions[uid], rem_tu, max_tu)
                n_sp, n_rf = _tile_exposure_and_rf_danger(npos, rem_rf, actor_uid=uid)
                n_cv = _directional_cover_value(npos)
                return n_sp, n_rf, n_cv

            n_sp8, n_rf8, n_cv8 = jax.vmap(_dir_fields)(jnp.arange(8, dtype=jnp.int32))
            sp9 = jnp.concatenate([cur_sp[None], n_sp8], axis=0)
            rf9 = jnp.concatenate([cur_rf[None], n_rf8], axis=0)
            cov9 = jnp.concatenate([cur_cov[None], n_cv8], axis=0)

            offs7 = jnp.arange(-3, 4, dtype=jnp.int32)
            cy7, cx7 = jnp.broadcast_arrays(jnp.clip(pos[0] + offs7[:, None], 0, h - 1), jnp.clip(pos[1] + offs7[None, :], 0, w - 1))
            if params.enable_brutal_ai_v10 or params.enable_brutal_ai_v11:
                if _exp_sp_map is not None:
                    sp7 = _exp_sp_map[cy7, cx7]
                else:
                    fy7, fx7 = cy7.reshape(-1), cx7.reshape(-1)
                    sp7 = jax.vmap(
                        lambda idx49: _tile_spotters_only(jnp.array([fy7[idx49], fx7[idx49]], dtype=jnp.int32))
                    )(jnp.arange(49, dtype=jnp.int32)).reshape(7, 7)
            else:
                sp7 = jnp.zeros((7, 7), dtype=jnp.int32)

            if params.enable_brutal_ai_v11:
                if disc_threat_grid_v9 is not None:
                    disc7 = disc_threat_grid_v9[cy7, cx7]
                else:
                    fy7, fx7 = cy7.reshape(-1), cx7.reshape(-1)
                    disc7 = jax.vmap(
                        lambda idx49: brutal_ai_discover_threat(
                            state.terrain, state.smoke, enemy_reach_tu_v9,
                            jnp.array([fy7[idx49], fx7[idx49]], dtype=jnp.int32), edge_code=ec_ai2,
                        )
                    )(jnp.arange(49, dtype=jnp.int32)).reshape(7, 7)
            elif params.enable_brutal_ai_v9:
                if disc_threat_grid_v9 is not None:
                    disc7 = disc_threat_grid_v9[cy7, cx7]
                else:
                    offs3 = jnp.arange(-1, 2, dtype=jnp.int32)
                    cy3, cx3 = jnp.broadcast_arrays(jnp.clip(pos[0] + offs3[:, None], 0, h - 1), jnp.clip(pos[1] + offs3[None, :], 0, w - 1))
                    fy3, fx3 = cy3.reshape(-1), cx3.reshape(-1)
                    d3 = jax.vmap(
                        lambda idx9: brutal_ai_discover_threat(
                            state.terrain, state.smoke, enemy_reach_tu_v9,
                            jnp.array([fy3[idx9], fx3[idx9]], dtype=jnp.int32), edge_code=ec_ai2,
                        )
                    )(jnp.arange(9, dtype=jnp.int32)).reshape(3, 3)
                    disc7 = jnp.zeros((7, 7), dtype=jnp.float32).at[2:5, 2:5].set(d3)
            else:
                disc7 = jnp.zeros((7, 7), dtype=jnp.float32)

            return sp7, sp9, rf9, cov9, disc7

        ufc_sp7, ufc_sp9, ufc_rf9, ufc_cov9, ufc_disc7 = compact_eval_unit_tree(
            _u_active & _ufc_u_dirty,
            _eval_ufc_unit,
            (unit_cache.u_sp7, unit_cache.u_sp9, unit_cache.u_rf9, unit_cache.u_cov9, unit_cache.u_disc7),
            frac=_unit_chunks,
        )
    else:
        ufc_sp7 = ufc_sp9 = ufc_rf9 = ufc_cov9 = ufc_disc7 = None

    if _use_los_dedup:
        # Call 2: peek-shot LOS (n, 8, n) + v11 7x7 offensive attack LOS (h, w, n), filtered by cur_spotters == 0
        _u_cur_sp = ufc_sp9[:, 0] if ufc_sp9 is not None else _exp_sp_map[_a_pos_c[:, 0], _a_pos_c[:, 1]]
        _a_stand_tu = jnp.where(state.unit_kneeling[ally_ids], jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.zeros((n,), dtype=jnp.int32)
        _a_tu = state.unit_tu[ally_ids]
        _u_can_peek = _u_active & (_u_cur_sp == 0) & any_e_vis & (_a_min_attack_tu > 0) & (_a_tu >= _a_min_attack_tu + 10 + _a_stand_tu)
        _pk_ny = jnp.clip(_a_pos[:, 0:1] + DIR_DY[None, :], 0, h - 1)  # (n, 8)
        _pk_nx = jnp.clip(_a_pos[:, 1:2] + DIR_DX[None, :], 0, w - 1)  # (n, 8)
        _pk_src = jnp.broadcast_to((_pk_ny * w + _pk_nx)[:, :, None], (n, 8, n))
        if params.enable_large_unit_footprint:
            _d2_pk4 = (_et4[None, None, :, :, 0] - _pk_ny[:, :, None, None]) ** 2 + (_et4[None, None, :, :, 1] - _pk_nx[:, :, None, None]) ** 2  # (n, 8, n, 4)
            _bk_pk = jnp.argmin(jnp.where(_eact4[None, None, :, :], _d2_pk4, jnp.int32(999999)), axis=-1)  # (n, 8, n)
            _d2_pk = jnp.take_along_axis(_d2_pk4, _bk_pk[:, :, :, None], axis=-1)[..., 0]
            _pk_dst = jnp.take_along_axis(jnp.broadcast_to(_et4_flat[None, None, :, :], (n, 8, n, 4)), _bk_pk[:, :, :, None], axis=-1)[..., 0]
        else:
            _d2_pk = (e_pos[None, None, :, 0] - _pk_ny[:, :, None]) ** 2 + (e_pos[None, None, :, 1] - _pk_nx[:, :, None]) ** 2
            _pk_dst = jnp.broadcast_to((e_pos[:, 0] * w + e_pos[:, 1])[None, None, :], (n, 8, n))
        _pk_move_mask = mask[: n * k_per_u].reshape(n, k_per_u)[:, :8]  # (n, 8)
        _act_pk = _u_can_peek[:, None, None] & _pk_move_mask[:, :, None] & e_vis[None, None, :] & (_d2_pk <= _a_wmax_r2[:, None, None]) & (_d2_pk <= 400)
        _r2_act_parts = [_act_pk.reshape(-1)]
        _r2_src_parts = [_pk_src.reshape(-1)]
        _r2_dst_parts = [_pk_dst.reshape(-1)]
        _r2_pk_len = n * 8 * n

        if params.enable_brutal_ai_v11:
            _a_avail_v10 = jnp.maximum(jnp.int32(0), _a_tu - _a_stand_tu)
            _u_can_atk7 = (
                _u_active
                & any_e_vis
                & (_u_cur_sp == 0)
                & (~_a_is_melee)
                & (~state.unit_is_large[ally_ids])
                & _a_has_wpn
                & (_a_min_attack_tu > 0)
                & (_a_wid != WEAPON_BLASTER_LAUNCHER)
                & (_a_wid != WEAPON_HWP_FUSION)
                & (_a_avail_v10 >= _a_min_attack_tu + jnp.int32(4))
            )
            _u_atk_need = (_u_can_atk7 & _ufc_atk7_dirty) if unit_cache is not None else _u_can_atk7
            _max_t_atk = min(h * w, n * 49)
            _tile_need_atk = _union_window_mask(_a_pos, _u_atk_need, h, w, 3) & (state.terrain == TILE_OPEN) & (state.fire == 0)
            _ut_a_flat, _ut_a_cnt = fast_nonzero_1d(_tile_need_atk.reshape(-1), _max_t_atk)
            _ut_a_val = jnp.arange(_max_t_atk, dtype=jnp.int32) < _ut_a_cnt
            _ut_a_y = _ut_a_flat // w
            _ut_a_x = _ut_a_flat % w
            _d2_atk = (e_pos[None, :, 0] - _ut_a_y[:, None]) ** 2 + (e_pos[None, :, 1] - _ut_a_x[:, None]) ** 2
            _max_atk_r2 = jnp.max(jnp.where(_u_atk_need, _a_wmax_r2, jnp.int32(0)))
            _act_atk = _ut_a_val[:, None] & e_vis_strict[None, :] & (_d2_atk <= _max_atk_r2) & (_d2_atk <= 400)
            _src_atk = jnp.broadcast_to(_ut_a_flat[:, None], (_max_t_atk, n))
            _dst_atk = jnp.broadcast_to((e_pos[:, 0] * w + e_pos[:, 1])[None, :], (_max_t_atk, n))
            _r2_act_parts.append(_act_atk.reshape(-1))
            _r2_src_parts.append(_src_atk.reshape(-1))
            _r2_dst_parts.append(_dst_atk.reshape(-1))
            _r2_tot_len = _r2_pk_len + _max_t_atk * n
        else:
            _r2_tot_len = _r2_pk_len

        _r2_res = _eval_rays_compact(
            env.geom, t_flat, s_flat, wall_bits, has_smoke, ec_ai,
            jnp.concatenate(_r2_act_parts, axis=0),
            jnp.concatenate(_r2_src_parts, axis=0),
            jnp.concatenate(_r2_dst_parts, axis=0),
            jnp.full((_r2_tot_len,), _nsh_v6, dtype=jnp.bool_),
            jnp.ones((_r2_tot_len,), dtype=jnp.bool_),
            max_chunk=_ray_chunk,
        )
        _peek_los_arr = _r2_res[:_r2_pk_len].reshape(n, 8, n)
        if params.enable_brutal_ai_v11:
            _atk_res_ut = _r2_res[_r2_pk_len:].reshape(_max_t_atk, n)
            _ut_a_safe = jnp.where(_ut_a_val, _ut_a_flat, jnp.int32(h * w))
            _atk_los_map = jnp.zeros((h * w, n), dtype=jnp.bool_).at[_ut_a_safe].set(_atk_res_ut, mode="drop").reshape(h, w, n)
        else:
            _atk_los_map = None
    else:
        _peek_los_arr = None
        _atk_los_map = None

    # R6.10: Precompute v10/v11 7x7 Bellman-Ford + 49x8x3 offensive firing-point search ONLY on active dirty units!
    if unit_cache is not None and (params.enable_brutal_ai_v10 or params.enable_brutal_ai_v11):
        def _eval_ufc_atk7(local_u):
            uid = ally_ids[local_u]
            pos = state.unit_pos[uid]
            tu = state.unit_tu[uid]
            max_tu = state.unit_max_tu[uid]
            hp = state.unit_hp[uid]
            max_hp = state.unit_max_hp[uid]
            kneeling = state.unit_kneeling[uid]
            wid_u_raw = state.unit_weapon_id[uid]
            has_wpn_u = (wid_u_raw >= 0) if (params.enable_exact_throw_facing_and_blast_cleanup or params.enable_brutal_ai_v9) else jnp.bool_(True)
            wid = jnp.maximum(jnp.int32(0), wid_u_raw) if (params.enable_exact_throw_facing_and_blast_cleanup or params.enable_brutal_ai_v9) else wid_u_raw
            snap_tu = jnp.where(has_wpn_u, get_action_tu_cost(max_tu, tu_snap_tbl[wid]), jnp.int32(0))
            if params.enable_brutal_ai_v9 or params.enable_brutal_ai_v11:
                aimed_tu_u = jnp.where(has_wpn_u, get_action_tu_cost(max_tu, tu_aimed_tbl[wid]), jnp.int32(0))
                auto_tu_u = jnp.where(has_wpn_u, get_action_tu_cost(max_tu, rules.weapon_tu_auto[wid]), jnp.int32(0))
                min_attack_tu = jnp.where(snap_tu > 0, snap_tu, jnp.where(aimed_tu_u > 0, aimed_tu_u, auto_tu_u))
            else:
                min_attack_tu = snap_tu
            fire_fear_scale = (
                rules.armor_dmg_mod_exact[state.unit_armor_id[uid], 2]
                if params.enable_exact_fire_smoke
                else jnp.float32(1.0)
            )
            offs7 = jnp.arange(-3, 4, dtype=jnp.int32)
            py7 = pos[0] + offs7[:, None]
            px7 = pos[1] + offs7[None, :]
            inb7 = (py7 >= 0) & (py7 < h) & (px7 >= 0) & (px7 < w)
            cy7, cx7 = jnp.broadcast_arrays(jnp.clip(py7, 0, h - 1), jnp.clip(px7, 0, w - 1))
            flat_y7 = cy7.reshape(-1)
            flat_x7 = cx7.reshape(-1)
            sp7 = ufc_sp7[local_u]

            g7 = state.unit_grid[cy7, cx7]
            g7_c = jnp.maximum(jnp.int32(0), g7.astype(jnp.int32))
            g7_known_blk = (g7 >= 0) & (g7 != uid.astype(jnp.int8)) & (vis_team[cy7, cx7] | (state.unit_team[g7_c] == team))
            fire7_blk = (state.fire[cy7, cx7] > 0) & (fire_fear_scale > 0.0)
            walk7 = inb7 & (state.terrain[cy7, cx7] == TILE_OPEN) & (~g7_known_blk) & (~fire7_blk)
            stand_v10 = jnp.where(kneeling, jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
            avail_tu_v10 = jnp.maximum(jnp.int32(0), tu - stand_v10)
            cost7 = jnp.full((7, 7), jnp.int32(999), dtype=jnp.int32).at[3, 3].set(jnp.int32(0))
            fdir7 = jnp.full((7, 7), jnp.int32(-1), dtype=jnp.int32)

            def _bf7_iter(it_bf, carry_bf):
                c_cur, fd_cur = carry_bf
                def _relax_cell(r, c):
                    best_c = c_cur[r, c]
                    best_fd = fd_cur[r, c]
                    def _try_d(d_i, acc_d):
                        bc, bfd = acc_d
                        pr = r - DIR_DY[d_i]
                        pc = c - DIR_DX[d_i]
                        valid_p = (pr >= 0) & (pr < 7) & (pc >= 0) & (pc < 7)
                        pr_c = jnp.clip(pr, 0, 6)
                        pc_c = jnp.clip(pc, 0, 6)
                        if params.enable_diag_clip:
                            gy_p, gx_p = cy7[pr_c, pc_c], cx7[pr_c, pc_c]
                            gy_n, gx_n = cy7[r, c], cx7[r, c]
                            cc1 = (state.terrain[gy_p, gx_n] == TILE_FULL_WALL) | (state.terrain[gy_p, gx_n] == TILE_DOOR_CLOSED)
                            cc2 = (state.terrain[gy_n, gx_p] == TILE_FULL_WALL) | (state.terrain[gy_n, gx_p] == TILE_DOOR_CLOSED)
                            d_ok = ((d_i % 2) == 0) | (~(cc1 | cc2))
                        else:
                            d_ok = jnp.bool_(True)
                        if ec_ai2 is not None:
                            e_py7, e_px7 = cy7[pr_c, pc_c], cx7[pr_c, pc_c]
                            d_ok = d_ok & (~EW.move_blocked(ec_ai2, e_py7, e_px7, d_i))
                            e_wc7 = EW.wall_tu_cost(state.edge_w, state.edge_n, e_py7, e_px7, d_i)
                        else:
                            e_wc7 = jnp.int32(0)
                        if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                            t_o7 = jnp.where(state.unit_is_flying[uid], jnp.int32(4), jnp.maximum(jnp.int32(4), state.terrain_tu_cost[cy7[r, c], cx7[r, c]].astype(jnp.int32)))
                            st_tu = jnp.where((d_i % 2) == 1, (t_o7 * 3) // 2, t_o7)
                        else:
                            st_tu = jnp.where((d_i % 2) == 1, jnp.int32(6), jnp.int32(4))
                        cand_c = jnp.where(valid_p & walk7[r, c] & d_ok, c_cur[pr_c, pc_c] + st_tu + e_wc7, jnp.int32(999))
                        cand_fd = jnp.where((pr_c == 3) & (pc_c == 3), d_i, fd_cur[pr_c, pc_c])
                        imp = cand_c < bc
                        return jnp.where(imp, cand_c, bc), jnp.where(imp, cand_fd, bfd)
                    return jax.lax.fori_loop(0, 8, _try_d, (best_c, best_fd))
                rr7 = jnp.arange(7, dtype=jnp.int32)
                c_next, fd_next = jax.vmap(lambda r: jax.vmap(lambda c: _relax_cell(r, c))(rr7))(rr7)
                return c_next, fd_next

            cost7, fdir7 = jax.lax.fori_loop(0, 3, _bf7_iter, (cost7, fdir7))
            if not params.enable_brutal_ai_v11:
                return cost7, fdir7, jnp.float32(-1e5), jnp.int32(-1)

            cov_cell7 = walk7 & (sp7 == 0) & (state.fire[cy7, cx7] == 0)
            cov_pad7 = jnp.pad(cov_cell7, 1, mode="constant", constant_values=False)
            has_adj_cov7 = (
                cov_pad7[:-2, :-2] | cov_pad7[:-2, 1:-1] | cov_pad7[:-2, 2:]
                | cov_pad7[1:-1, :-2] | cov_pad7[1:-1, 2:]
                | cov_pad7[2:, :-2] | cov_pad7[2:, 1:-1] | cov_pad7[2:, 2:]
            )
            rem_tu7 = jnp.maximum(jnp.int32(0), avail_tu_v10 - cost7)
            hide_ok7 = has_adj_cov7 & (rem_tu7 >= (min_attack_tu + jnp.int32(6)))
            fire_tu7 = jnp.where(hide_ok7, rem_tu7 - jnp.int32(6), rem_tu7)
            atk_cand7 = walk7 & (cost7 > 0) & (cost7 + min_attack_tu <= avail_tu_v10) & (fdir7 >= 0) & (state.fire[cy7, cx7] == 0)
            m_sn_acc, m_sn_tu_p, m_sn_pel = get_weapon_mode_stats(params, wid, jnp.int32(MODE_SNAP))
            m_ai_acc, m_ai_tu_p, m_ai_pel = get_weapon_mode_stats(params, wid, jnp.int32(MODE_AIMED))
            m_au_acc, m_au_tu_p, m_au_pel = get_weapon_mode_stats(params, wid, jnp.int32(MODE_AUTO))
            tc_sn7 = get_action_tu_cost(max_tu, m_sn_tu_p)
            tc_ai7 = get_action_tu_cost(max_tu, m_ai_tu_p)
            tc_au7 = get_action_tu_cost(max_tu, m_au_tu_p)
            wp_v11 = (rules.weapon_power_exact[wid] if params.enable_exact_species_abilities else rules.weapon_power[wid]).astype(jnp.float32)
            wdt_v11 = rules.weapon_damage_type[wid]
            wmax_r2_v11 = rules.weapon_max_range[wid] ** 2
            clip_u_v11 = rules.weapon_clip_size[wid]
            ammo_u_v11 = state.unit_ammo[uid]
            has_ammo_1 = (clip_u_v11 < 0) | (ammo_u_v11 >= 1)
            has_ammo_3 = (clip_u_v11 < 0) | (ammo_u_v11 >= 3)
            e_dmod_v11 = jax.vmap(lambda aid: get_damage_modifier(params, aid, wdt_v11))(state.unit_armor_id[enemy_ids])
            e_hp_v11 = state.unit_hp[enemy_ids].astype(jnp.float32)
            e_f_v11 = state.unit_facing[enemy_ids]
            e_arm_v11 = state.unit_armor[enemy_ids]
            e_kn_v11 = state.unit_kneeling[enemy_ids]
            flat_cand7 = atk_cand7.reshape(-1)
            flat_ftu7 = fire_tu7.reshape(-1)
            flat_hok7 = hide_ok7.reshape(-1)
            flat_c7 = cost7.reshape(-1)
            _fw_v11 = firing_wounds(
                params,
                state.unit_body_wounds[uid] if state.unit_body_wounds is not None else None,
                state.unit_wounds[uid],
                rules.weapon_two_handed[jnp.maximum(jnp.int32(0), state.unit_weapon_id[uid])],
            )
            _ea_sn7 = get_firing_accuracy(state.unit_firing[uid], m_sn_acc, jnp.bool_(False), hp, max_hp, _fw_v11)
            _ea_ai7 = get_firing_accuracy(state.unit_firing[uid], m_ai_acc, jnp.bool_(False), hp, max_hp, _fw_v11)
            _ea_au7 = get_firing_accuracy(state.unit_firing[uid], m_au_acc, jnp.bool_(False), hp, max_hp, _fw_v11)

            def _score_atk_cell7(idx49):
                cpos = jnp.array([flat_y7[idx49], flat_x7[idx49]], dtype=jnp.int32)
                cflat = cpos[0] * w + cpos[1]
                ftu = flat_ftu7[idx49]

                def _cell_vs_e(le):
                    ep = e_pos[le]
                    d2 = jnp.sum((ep - cpos) ** 2)
                    if _atk_los_map is not None:
                        los_c = e_vis_strict[le] & (d2 <= wmax_r2_v11) & _atk_los_map[cpos[0], cpos[1], le]
                    else:
                        los_c = e_vis_strict[le] & (d2 <= wmax_r2_v11) & fast_has_los(
                            env.geom, t_flat, s_flat, cflat, ep[0] * w + ep[1],
                            wall_bits=wall_bits, has_smoke=has_smoke,
                            near_smoke_halving=(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v6 else False),
                            edge_code=ec_ai,
                        )
                    in_cov_c = _hcb_e(state.terrain, cpos, ep)
                    s_arm_c = _approx_hit_side_armor(cpos, ep, e_f_v11[le], e_arm_v11[le])
                    epow_c = wp_v11 * e_dmod_v11[le]
                    td_c = jnp.maximum(jnp.float32(0.0), 2.0 * epow_c - s_arm_c)
                    ex_hit_c = (td_c * td_c) / jnp.maximum(4.0 * epow_c, jnp.float32(1.0))

                    def _m_sc(m_id, ea_base, m_tc, m_pel, ammo_ok):
                        ea_c = apply_oxce_range_dropoff(ea_base, cpos, ep, m_id) if params.enable_oxce_accuracy_dropoff else ea_base
                        ph_c = compute_hit_probability(ea_c, cpos, ep, e_kn_v11[le], in_cov_c)
                        dpe_c = ph_c * ex_hit_c * m_pel.astype(jnp.float32)
                        dp_c = brutal_ai_damage_potential(dpe_c, ftu, m_tc, e_hp_v11[le])
                        ok_m = ammo_ok & (m_tc > 0) & (ftu >= m_tc)
                        return jnp.where(ok_m, dp_c, jnp.float32(0.0))

                    sc3 = jnp.maximum(
                        _m_sc(jnp.int32(MODE_SNAP), _ea_sn7, tc_sn7, m_sn_pel, has_ammo_1),
                        jnp.maximum(
                            _m_sc(jnp.int32(MODE_AIMED), _ea_ai7, tc_ai7, m_ai_pel, has_ammo_1),
                            _m_sc(jnp.int32(MODE_AUTO), _ea_au7, tc_au7, m_au_pel, has_ammo_3),
                        ),
                    )
                    return jnp.where(los_c, sc3, jnp.float32(0.0))

                best_e_dp = jnp.max(jax.vmap(_cell_vs_e)(jnp.arange(n, dtype=jnp.int32)))
                hide_mult = jnp.where(flat_hok7[idx49], jnp.float32(1.0), jnp.float32(0.35))
                val = best_e_dp * hide_mult - jnp.float32(0.5) * flat_c7[idx49].astype(jnp.float32)
                return jnp.where(flat_cand7[idx49] & (best_e_dp > jnp.float32(14.0)), val, jnp.float32(-1e5))

            atk_scs7 = jax.vmap(_score_atk_cell7)(jnp.arange(49, dtype=jnp.int32))
            best_atk7_i = jnp.argmax(atk_scs7)
            return cost7, fdir7, atk_scs7[best_atk7_i], fdir7.reshape(-1)[best_atk7_i]

        ufc_cost7, ufc_fdir7, ufc_best_atk7_sc, ufc_best_atk_fdir = compact_eval_unit_tree(
            _u_active & _ufc_atk7_dirty,
            _eval_ufc_atk7,
            (unit_cache.u_cost7, unit_cache.u_fdir7, unit_cache.u_best_atk7_sc, unit_cache.u_best_atk_fdir),
            frac=_unit_chunks,
        )
    else:
        ufc_cost7 = ufc_fdir7 = ufc_best_atk7_sc = ufc_best_atk_fdir = None

    # Helper: Xilmi brutalScoreFiringMode (L5121-5408) for a unit at pos shooting enemy local_e with mode!
    def _score_shot_at(
        uid: jnp.ndarray,
        pos: jnp.ndarray,
        tu_avail: jnp.ndarray,
        kneeling: jnp.ndarray,
        local_e: jnp.ndarray,
        mode: jnp.ndarray,
        bm_wp_ok: jnp.ndarray | None = None,
        allow_blaster: bool = True,
    ) -> jnp.ndarray:
        eid = enemy_ids[local_e]
        epos = state.unit_pos[eid]
        wid_raw = state.unit_weapon_id[uid]
        has_wpn_sh = (wid_raw >= 0) if params.enable_exact_throw_facing_and_blast_cleanup else jnp.bool_(True)
        wid = jnp.maximum(jnp.int32(0), wid_raw) if params.enable_exact_throw_facing_and_blast_cleanup else wid_raw
        m_acc, m_tu_pct, n_pellets = get_weapon_mode_stats(params, wid, mode)
        tu_cost = get_action_tu_cost(state.unit_max_tu[uid], m_tu_pct)
        can_pay = has_wpn_sh & (m_tu_pct > 0) & (tu_cost > 0) & (tu_avail >= tu_cost)
        if params.enable_exact_accuracy and state.unit_body_wounds is not None:
            # Xilmi AIModule.cpp:5130 -> BattleUnit::getFiringAccuracy (HEAD+RARM[+LARM if 2H], 2H off-hand -20%, no fake +10% elev)
            offhand = state.unit_offhand_occupied[uid] if state.unit_offhand_occupied is not None else jnp.bool_(False)
            eff_acc = get_firing_accuracy_exact(
                state.unit_firing[uid],
                m_acc,
                kneeling,
                state.unit_hp[uid],
                state.unit_max_hp[uid],
                state.unit_body_wounds[uid],
                rules.weapon_two_handed[wid],
                offhand,
            )
            high_g = jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (
                state.terrain_elev[pos[0], pos[1]] > state.terrain_elev[epos[0], epos[1]]
            )
        else:
            eff_acc = get_firing_accuracy(
                state.unit_firing[uid], m_acc, kneeling, state.unit_hp[uid], state.unit_max_hp[uid],
                # Xilmi AIModule.cpp:5130 -> BattleUnit::getFiringAccuracy/getAccuracyModifier (HEAD+ARM wounds)
                firing_wounds(params, state.unit_body_wounds[uid] if state.unit_body_wounds is not None else None,
                              state.unit_wounds[uid], rules.weapon_two_handed[wid]),
            )
            # High-ground accuracy bonus (+10%) & cover bypass
            high_g = jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (
                state.terrain_elev[pos[0], pos[1]] > state.terrain_elev[epos[0], epos[1]]
            )
            if not params.enable_exact_accuracy:
                eff_acc = jnp.where(high_g, (eff_acc * 110) // 100, eff_acc)
        if params.enable_oxce_accuracy_dropoff:
            # OXCE Projectile.cpp:342-358 & RuleItem.cpp:2386: apply range dropoff (auto=7, snap=15, aim=200)
            eff_acc = apply_oxce_range_dropoff(eff_acc, pos, epos, mode)
        is_arcing_ai = rules.weapon_arcing[wid] if (params.enable_exact_aoe_weapons or params.enable_arcing_shots) else jnp.bool_(False)
        in_cov = _hcb_e(state.terrain, pos, epos) & (~high_g) & (~is_arcing_ai)
        if params.enable_arcing_shots:
            # Xilmi AIModule.cpp:5358-5362 & 5972-6030 (validateArcingShot): arcing weapons need a valid parabola
            # instead of a straight line of fire; no arc -> the shot is not considered.
            can_pay = can_pay & ((~is_arcing_ai) | validate_arcing_shot(state.terrain, pos, epos))
        p_hit = compute_hit_probability(eff_acc, pos, epos, state.unit_kneeling[eid], in_cov)

        wpn_pow = (rules.weapon_power_exact[wid] if params.enable_exact_species_abilities else rules.weapon_power[wid]).astype(jnp.float32)
        w_dtype = rules.weapon_damage_type[wid]
        dmod = get_damage_modifier(params, state.unit_armor_id[eid], w_dtype)
        eff_pow = wpn_pow * dmod
        side_arm = _approx_hit_side_armor(pos, epos, state.unit_facing[eid], state.unit_armor[eid])
        # Exact expected positive damage of Uniform(0, 2*P_eff) - Armor:
        top_dmg = jnp.maximum(0.0, 2.0 * eff_pow - side_arm)
        exp_dmg_hit = (top_dmg * top_dmg) / jnp.maximum(4.0 * eff_pow, 1.0)
        if params.enable_brutal_ai_v9 and params.enable_directional_armor:
            # Xilmi AIModule.cpp:5302, 5331 (armorPreDamage / 3): value chipping heavy armor even when net dmg is small!
            exp_dmg_hit = exp_dmg_hit + jnp.where(eff_pow > 0.0, jnp.float32(0.033) * eff_pow, jnp.float32(0.0))

        # Total expected damage across all shots we could fire this turn (Xilmi L5334-5339!)
        attacks_this_turn = jnp.floor(tu_avail.astype(jnp.float32) / jnp.maximum(tu_cost.astype(jnp.float32), 1.0))
        exp_dmg_single = p_hit * exp_dmg_hit * n_pellets.astype(jnp.float32)
        exp_dmg_turn = exp_dmg_single * jnp.maximum(1.0, attacks_this_turn)

        # Focus-fire & kill-finisher multiplier: strongly prefer finishing wounded/low-HP enemies!
        e_hp = state.unit_hp[eid].astype(jnp.float32)
        e_max_hp = jnp.maximum(state.unit_max_hp[eid].astype(jnp.float32), 1.0)
        wounded_bonus = 1.0 + 0.45 * (1.0 - e_hp / e_max_hp) + jnp.where(state.unit_damaged_this_turn[eid], 0.35, 0.0)
        kill_bonus = jnp.where(exp_dmg_single >= 0.85 * e_hp, 1.65, jnp.where(exp_dmg_turn >= e_hp, 1.25, 1.0))
        # High-value target priority: Chryssalid (1.8x MUST KILL!), Reaper (1.55x), Celatid (1.45x), Zombie (1.4x), Psi Commanders (1.25x)!
        is_e_chry = state.unit_species[eid] == SPECIES_CHRYSSALID
        is_e_zom = (state.unit_species[eid] == SPECIES_ZOMBIE) if params.enable_exact_zombification else jnp.bool_(False)
        is_e_reap = (state.unit_species[eid] == SPECIES_REAPER) if params.enable_full_xcom1_roster else jnp.bool_(False)
        is_e_cel = (state.unit_species[eid] == SPECIES_CELATID) if params.enable_full_xcom1_roster else jnp.bool_(False)
        hvt_bonus = jnp.where(
            is_e_chry, 1.80,
            jnp.where(is_e_reap, 1.55,
            jnp.where(is_e_cel, 1.45,
            jnp.where(is_e_zom, 1.40, jnp.where(state.unit_psi_skill[eid] > 0, 1.25, 1.0)))),
        )
        if params.enable_officer_morale_and_full_panic and state.unit_rank is not None:
            # SavedBattleGame.cpp:1766-1781: killing high-rank enemy officers inflicts up to 1.75x morale shock!
            e_rk = state.unit_rank[eid].astype(jnp.int32)
            hvt_bonus = hvt_bonus * jnp.where(e_rk >= 4, 1.25, jnp.where(e_rk >= 2, 1.12, 1.0))
        if params.enable_brutal_ai_v4:
            # Xilmi AIModule.cpp:6795 (getUnitPower): prioritize enemies wielding high-power loaded weapons
            # (Blaster Launcher, Heavy Plasma, Rocket, Cyberdisc/Sectopod) over dry/unarmed targets!
            e_wid_t_raw = state.unit_weapon_id[eid]
            e_wid_t = jnp.maximum(jnp.int32(0), e_wid_t_raw)
            e_has_ammo_t = (e_wid_t_raw >= 0) & ((rules.weapon_clip_size[e_wid_t] < 0) | (state.unit_ammo[eid] > 0))
            e_melee_sp_t = (
                (state.unit_species[eid] == SPECIES_CHRYSSALID)
                | (state.unit_species[eid] == SPECIES_ZOMBIE)
                | (state.unit_species[eid] == SPECIES_REAPER)
                | (state.unit_species[eid] == SPECIES_SILACOID)
            )
            e_wp_t = jnp.where(
                e_wid_t_raw >= 0,
                (rules.weapon_power_exact[e_wid_t] if params.enable_exact_species_abilities else rules.weapon_power[e_wid_t]).astype(jnp.float32),
                jnp.float32(0.0),
            )
            e_armed_t = e_has_ammo_t | e_melee_sp_t | (state.unit_he_grenades[eid] > 0)
            threat_mult = jnp.where(
                e_has_ammo_t,
                1.0 + jnp.clip(e_wp_t / 180.0, 0.0, 0.75),
                jnp.where(e_armed_t, jnp.float32(1.0), jnp.float32(0.65)),
            )
            hvt_bonus = hvt_bonus * threat_mult
        # Cyberdisc death-blast safety: don't point-blank kill a Cyberdisc inside its blast radius!
        e_d2 = jnp.sum((epos - pos) ** 2)
        if params.enable_exact_species_abilities:
            # TileEngine.cpp:1173-1180 & AIModule.cpp:5440: Cyberdisc death blast (power=120, r=6)
            # ONLY triggers on AP/Laser/Plasma/Acid kills (NOT HE/Stun/IN/Melee)!
            cyb_dt_trig = (w_dtype == DT_AP) | (w_dtype == DT_LASER) | (w_dtype == DT_PLASMA) | (w_dtype == DT_ACID)
            cyb_self_blast = (
                (state.unit_species[eid] == SPECIES_CYBERDISC)
                & cyb_dt_trig
                & (e_d2 <= 20)
                & (e_hp <= 60.0)
            )
        else:
            cyb_self_blast = (
                params.enable_true_2x2_footprint
                & (state.unit_species[eid] == SPECIES_CYBERDISC)
                & (e_d2 <= 4)
                & (e_hp <= 45.0)
            )
        safe_mult = jnp.where(cyb_self_blast, 0.15, 1.0)
        if (params.enable_carry_and_unload or params.enable_grenade_throwback) and state.unit_primed_grenade is not None:
            # OpenXcom UnitDieBState.cpp:278-295: avoid point-blank killing an enemy holding a live primed grenade (dead-man's switch)!
            e_primed_close = (state.unit_primed_grenade[eid] >= 0) & (e_d2 <= 4) & (e_hp <= 45.0)
            safe_mult = jnp.where(e_primed_close, jnp.minimum(safe_mult, jnp.float32(0.25)), safe_mult)
        if params.enable_brutal_ai_v9:
            # Xilmi AIModule.cpp:5326-5327: halve shot priority on enemies already inside a live ticking grenade blast!
            e_in_live_nade = _e_in_live_nade[local_e]
            safe_mult = jnp.where(e_in_live_nade, safe_mult * jnp.float32(0.5), safe_mult)
        if params.enable_brutal_ai_v7:
            # Xilmi AIModule.cpp:7149-7195 (damagePotential): kill-efficiency + soft overkill cap + leftover-TU potential!
            dp_v7 = brutal_ai_damage_potential(exp_dmg_single, tu_avail, tu_cost, e_hp)
            dpt_score = (exp_dmg_single / jnp.maximum(tu_cost.astype(jnp.float32), 1.0)) * 18.0 + jnp.float32(0.65) * dp_v7
        else:
            dpt_score = (exp_dmg_single / jnp.maximum(tu_cost.astype(jnp.float32), 1.0)) * 25.0 + 0.45 * exp_dmg_turn
        if params.enable_oxce_vision_and_flammability and state.tile_flammability is not None and state.tile_fuel is not None:
            # Tile.cpp:599-619: prefer incendiary weapons against targets standing on highly flammable cover/grass!
            t_flam = state.tile_flammability[epos[0], epos[1]]
            t_fuel = state.tile_fuel[epos[0], epos[1]]
            flam_bonus = jnp.where((w_dtype == DT_IN) & (t_flam <= 60) & (t_fuel > 0), jnp.float32(1.20), jnp.float32(1.0))
            dpt_score = dpt_score * flam_bonus
        if params.enable_blaster_waypoints and allow_blaster:
            # Xilmi AIModule.cpp:2382-2435 (wayPointAction): Blaster Launcher AIMED bends around walls!
            is_blaster_m = ((wid == WEAPON_BLASTER_LAUNCHER) | (wid == WEAPON_HWP_FUSION)) & (mode == 1)
            a_dists_b = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - epos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            ally_in_b = state.unit_alive[ally_ids] & ally_is_own & (a_dists_b <= float(BLASTER_BLAST_RADIUS) + 0.3)
            e_dists_b = jnp.sqrt(jnp.sum((e_pos - epos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            n_e_in_b = jnp.sum((e_vis & (e_dists_b <= float(BLASTER_BLAST_RADIUS))).astype(jnp.float32))
            b_known = e_vis_strict[local_e] | _e_lse_known[local_e]
            b_civ_ok = jnp.bool_(True)
            if params.enable_exact_civilians:
                cd_b = jnp.sqrt(jnp.sum((state.civ_pos - epos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                b_civ_ok = ~((team == 0) & jnp.any(jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (cd_b <= float(BLASTER_BLAST_RADIUS) + 0.3)))
            b_path_ok = jnp.bool_(True)
            if params.enable_brutal_ai_v5:
                # Xilmi AIModule.cpp:5625-5636 (brutalBlaster): verify BAM_MISSILE waypoint path actually reaches target!
                b_path_ok = _bm_path_ok(pos, local_e, epos)
            if params.enable_ai_blaster_waypoint_limit:
                # Xilmi AIModule.cpp:2419-2462: maxWaypoints = 6 + diff*2 (getCurrentWaypoints() == -1);
                # path needing more waypoints -> BA_RETHINK (no blaster shot).
                if bm_wp_ok is not None:
                    b_path_ok = b_path_ok & bm_wp_ok
                else:
                    bm_dist_w = blaster_missile_distance_field(state.terrain, pos, iters=BLASTER_WAYPOINT_MAX_STEPS)
                    n_wp = blaster_waypoint_count(state.terrain, bm_dist_w, pos, epos)
                    b_path_ok = b_path_ok & (n_wp <= 6 + 2 * int(params.difficulty_level))
            blaster_sc = jnp.where(
                can_pay & b_known & b_path_ok & (~jnp.any(ally_in_b)) & b_civ_ok & (~alien_early_delay),
                jnp.float32(65.0) + jnp.float32(30.0) * n_e_in_b,
                jnp.float32(-1e5),
            )
        if params.enable_ballistic_lof:
            # Xilmi AIModule.cpp:5367, 5503 (quickLineOfFire) & OXCE ProjectileFlyBState.cpp:328 (off-centre shoulder LOF):
            # Do NOT shoot through an ally blocking direct LOF (arcing shots arc over intervening units!).
            _lof_ai_fn = trace_direct_lof_with_shoulder if params.enable_oxce_accuracy_dropoff else trace_direct_lof_blocker
            blk_u, blk_uid, blk_w, _, _ = _lof_ai_fn(
                state.terrain, state.unit_grid, state.unit_alive, uid, eid, pos, epos,
            )
            ally_blocks_lof = blk_u & (~is_arcing_ai) & (state.unit_team[blk_uid] == team)
            lof_clear = (~ally_blocks_lof) & (~blk_w)
            if params.enable_arcing_shots:
                # AIModule.cpp:5358: arcing weapons skip the straight LOF test (validated by the arc above).
                lof_clear = lof_clear | is_arcing_ai
            can_pay = can_pay & lof_clear
        if params.enable_physical_ballistics:
            # Xilmi AIModule.cpp:6268 (projectileMayHarmFriends):
            # Refuse or penalize firing when an alive ally stands inside the physical angular dispersion cone!
            s_vec = (epos - pos).astype(jnp.float32)
            s_len = jnp.sqrt(jnp.maximum(jnp.sum(s_vec * s_vec), 1e-4))
            u_dir = s_vec / s_len
            a_rel = (state.unit_pos[ally_ids] - pos[None, :]).astype(jnp.float32)
            a_proj = a_rel[:, 0] * u_dir[0] + a_rel[:, 1] * u_dir[1]
            a_perp = jnp.abs(a_rel[:, 0] * u_dir[1] - a_rel[:, 1] * u_dir[0])
            spread_slope = jnp.maximum(0.08, 0.18 * (1.2 - eff_acc.astype(jnp.float32) / 100.0)) * jnp.where(mode == MODE_AUTO, 1.35, 1.0)
            cone_r = jnp.maximum(0.75, a_proj * spread_slope)
            ally_in_cone = (
                state.unit_alive[ally_ids]
                & ally_is_own
                & (ally_ids != uid)
                & (~is_arcing_ai)
                & (a_proj > 0.3)
                & (a_proj < s_len + 1.5)
                & (a_perp <= cone_r)
            )
            safe_mult = jnp.where(jnp.any(ally_in_cone), jnp.float32(0.0), safe_mult)
            can_pay = can_pay & (~jnp.any(ally_in_cone))
        if params.enable_exact_morale_panic:
            # BattlescapeGame.cpp:672-729: finishing kills gives +20 killer / +10 squad morale -> boost kill priority when morale < 65!
            low_m = state.unit_morale[uid] < 65
            kill_bonus = jnp.where(low_m & (kill_bonus > 1.0), kill_bonus * 1.25, kill_bonus)
        if params.enable_free_fire:
            # Xilmi AIModule.cpp:5169-5187: blind-fire into smoke/darkness at recent last_seen_enemy with 0.55x confidence!
            tgt_vis_or_blind = e_vis_strict[local_e] | e_blind_known[local_e]
            blind_mult = jnp.where(e_vis_strict[local_e], jnp.float32(1.0), jnp.float32(0.55))
            std_sc = jnp.where(can_pay & tgt_vis_or_blind, dpt_score * wounded_bonus * kill_bonus * hvt_bonus * safe_mult * blind_mult, jnp.float32(-1e5))
        else:
            std_sc = jnp.where(can_pay & e_vis_strict[local_e], dpt_score * wounded_bonus * kill_bonus * hvt_bonus * safe_mult, jnp.float32(-1e5))
        if params.enable_exact_aoe_weapons:
            # Xilmi AIModule.cpp:5301-5490 (brutalExplosiveEfficacy): score direct-fire AOE weapons
            # (Stun Launcher DT_STUN, Incendiary Rocket DT_IN, Rocket/AC-HE DT_HE) across all enemies in blast radius
            # with strictly zero friendly fire & wall blast attenuation!
            aoe_rad = rules.weapon_blast_radius[wid]
            is_dir_aoe = (aoe_rad > jnp.float32(0.0)) & (wid != WEAPON_BLASTER_LAUNCHER) & (wid != WEAPON_HWP_FUSION)
            aoe_fall = jnp.float32(0.75) / jnp.maximum(aoe_rad, jnp.float32(1.0))
            ed_a = jnp.sqrt(jnp.sum((e_pos - epos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            ep_a = wpn_pow * jnp.maximum(0.0, 1.0 - aoe_fall * ed_a)
            if params.enable_wall_blast_block:
                ep_a = jax.vmap(lambda tp, bp: ray_blast_attenuation(state.terrain, epos, tp, bp))(e_pos, ep_a)
            ein_a = e_vis & (ed_a <= aoe_rad + 0.1) & (ep_a > 0.0)
            edm_a = get_damage_modifier(params, state.unit_armor_id[enemy_ids], w_dtype)
            is_in_a = w_dtype == DT_IN
            if params.enable_under_armor:
                ua_a = (
                    state.unit_under_armor[enemy_ids].astype(jnp.float32)
                    if state.unit_under_armor is not None
                    else rules.armor_under[state.unit_armor_id[enemy_ids]].astype(jnp.float32)
                )
                arm_a = jnp.where(is_in_a, jnp.float32(0.0), ua_a)
            else:
                arm_a = jnp.where(is_in_a, jnp.float32(0.0), state.unit_armor[enemy_ids, 1].astype(jnp.float32))
            # 2x2 large units take extra blast hits when enable_large_unit_footprint=True
            lg_mult_a = jnp.where(state.unit_is_large[enemy_ids], jnp.float32(2.5), jnp.float32(1.0)) if params.enable_large_unit_footprint else jnp.float32(1.0)
            enet_a = jnp.where(ein_a, jnp.maximum(0.0, ep_a * edm_a - arm_a) * lg_mult_a, jnp.float32(0.0))
            tot_aoe_dmg = jnp.sum(enet_a)
            n_aoe_hit = jnp.sum(ein_a.astype(jnp.float32))
            ad_a = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - epos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            ap_a = wpn_pow * jnp.maximum(0.0, 1.0 - aoe_fall * ad_a)
            if params.enable_wall_blast_block:
                ap_a = jax.vmap(lambda tp, bp: ray_blast_attenuation(state.terrain, epos, tp, bp))(state.unit_pos[ally_ids], ap_a)
            adm_a = get_damage_modifier(params, state.unit_armor_id[ally_ids], w_dtype)
            ally_hurt_a = state.unit_alive[ally_ids] & ally_is_own & (ad_a <= aoe_rad + 0.3) & (ap_a > 0.0) & (adm_a > 0.0)
            aoe_safe = ~jnp.any(ally_hurt_a)
            if params.enable_exact_civilians:
                cd_a = jnp.sqrt(jnp.sum((state.civ_pos - epos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                aoe_safe = aoe_safe & (~((team == 0) & jnp.any(jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (cd_a <= aoe_rad + 0.3))))
            aoe_sc = jnp.where(
                can_pay & e_vis_strict[local_e] & aoe_safe & (tot_aoe_dmg > 12.0),
                (tot_aoe_dmg / jnp.maximum(tu_cost.astype(jnp.float32), 1.0)) * 28.0 * (1.0 + 0.3 * jnp.maximum(0.0, n_aoe_hit - 1.0)),
                jnp.float32(-1e5),
            )
            std_sc = jnp.where(is_dir_aoe, aoe_sc, std_sc)
        if params.enable_blaster_waypoints and allow_blaster:
            return jnp.where(is_blaster_m, blaster_sc, std_sc)
        return std_sc

    # Evaluate best action & squad priority score for each alive ally unit u in parallel!
    def _eval_unit(local_u):
        uid = ally_ids[local_u]
        base = local_u * k_per_u
        u_team_ok = (state.unit_team[uid] == team) if dyn_slots else jnp.bool_(True)
        alive = state.unit_alive[uid] & u_team_ok & (~state.unit_panicked[uid]) & (~state.done)
        pos = state.unit_pos[uid]
        facing = state.unit_facing[uid]
        tu = state.unit_tu[uid]
        max_tu = state.unit_max_tu[uid]
        hp = state.unit_hp[uid]
        max_hp = state.unit_max_hp[uid]
        hp_frac = hp.astype(jnp.float32) / jnp.maximum(max_hp.astype(jnp.float32), 1.0)
        kneeling = state.unit_kneeling[uid]
        wid_u_raw = state.unit_weapon_id[uid]
        has_wpn_u = (wid_u_raw >= 0) if (params.enable_exact_throw_facing_and_blast_cleanup or params.enable_brutal_ai_v9) else jnp.bool_(True)
        wid = jnp.maximum(jnp.int32(0), wid_u_raw) if (params.enable_exact_throw_facing_and_blast_cleanup or params.enable_brutal_ai_v9) else wid_u_raw
        snap_tu = jnp.where(has_wpn_u, get_action_tu_cost(max_tu, tu_snap_tbl[wid]), jnp.int32(0))
        if params.enable_brutal_ai_v9 or params.enable_brutal_ai_v11:
            aimed_tu_u = jnp.where(has_wpn_u, get_action_tu_cost(max_tu, tu_aimed_tbl[wid]), jnp.int32(0))
            auto_tu_u = jnp.where(has_wpn_u, get_action_tu_cost(max_tu, rules.weapon_tu_auto[wid]), jnp.int32(0))
            min_attack_tu = jnp.where(snap_tu > 0, snap_tu, jnp.where(aimed_tu_u > 0, aimed_tu_u, auto_tu_u))
            if ufc_disc7 is not None:
                cur_disc_threat_v9 = ufc_disc7[local_u, 3, 3]
            else:
                cur_disc_threat_v9 = (
                    disc_threat_grid_v9[pos[0], pos[1]]
                    if disc_threat_grid_v9 is not None
                    else brutal_ai_discover_threat(state.terrain, state.smoke, enemy_reach_tu_v9, pos, edge_code=ec_ai2)
                )
        else:
            min_attack_tu = snap_tu
            cur_disc_threat_v9 = jnp.float32(0.0)
        my_rf = reaction_score(state.unit_reactions[uid], tu, max_tu)

        if ufc_sp9 is not None:
            cur_spotters = ufc_sp9[local_u, 0]
            cur_rf_danger = ufc_rf9[local_u, 0]
            cur_cov = ufc_cov9[local_u, 0]
        else:
            cur_spotters, cur_rf_danger = _tile_exposure_and_rf_danger(pos, my_rf, actor_uid=uid)
            cur_cov = _directional_cover_value(pos)
        dist_map_main = jnp.where(
            (jnp.asarray(params.enable_true_2x2_footprint, dtype=jnp.bool_) | jnp.asarray(params.enable_large_unit_footprint, dtype=jnp.bool_))
            & state.unit_is_large[uid],
            dist_map_2x2,
            dist_map_1x1,
        )
        # Current-tile cuddle & hazard potentials (so movement scores strictly measure NET IMPROVEMENT -> zero oscillation!)
        cur_a_dists = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
        is_other_ally_cur = state.unit_alive[ally_ids] & ally_is_own & (ally_ids != uid)
        if params.enable_brutal_ai_v11:
            # Xilmi AIModule.cpp:3810-3817 (cuddleAvoidModifier): LoS-gated r<5 spread (weight 1.0 - 0.2*d);
            # allies separated by solid walls/doors do NOT repel each other, allowing breach stacking!
            def _cuddle_v11(p_chk):
                ad_c11 = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - p_chk[None, :]) ** 2, axis=-1).astype(jnp.float32))
                if _cuddle_los_map is not None:
                    los11 = _cuddle_los_map[p_chk[0], p_chk[1]]
                else:
                    pf11 = p_chk[0] * w + p_chk[1]
                    af11 = state.unit_pos[ally_ids, 0] * w + state.unit_pos[ally_ids, 1]
                    los11 = jax.vmap(
                        lambda af: fast_has_los(env.geom, t_flat, s_flat, pf11, af, wall_bits=wall_bits, has_smoke=False, edge_code=ec_ai)
                    )(af11)
                return jnp.sum(
                    jnp.where(
                        is_other_ally_cur & (ad_c11 < jnp.float32(5.0)) & los11,
                        (jnp.float32(1.0) - jnp.float32(0.2) * ad_c11) * jnp.float32(14.0),
                        jnp.float32(0.0),
                    )
                )
            cur_cuddle = _cuddle_v11(pos)
        else:
            cur_cuddle = jnp.sum(jnp.where(is_other_ally_cur & (cur_a_dists < 2.6), (2.6 - cur_a_dists) * 6.0, 0.0))
        if params.enable_brutal_ai_v7:
            # Xilmi AIModule.cpp:6292-6305 (inRangeOfAnyFriend): pure potential mutual-support cohesion (zero oscillation!)
            has_other_ally_v7 = jnp.any(is_other_ally_cur)
            def _cohesion_val(p_c):
                ad_c = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - p_c[None, :]) ** 2, axis=-1).astype(jnp.float32))
                min_ad = jnp.min(jnp.where(is_other_ally_cur, ad_c, jnp.float32(1e4)))
                in_sup = (min_ad >= jnp.float32(3.0)) & (min_ad <= jnp.float32(10.5))
                iso_pen = -jnp.float32(1.2) * jnp.maximum(jnp.float32(0.0), min_ad - jnp.float32(10.5))
                return jnp.where(has_other_ally_v7, jnp.where(in_sup, jnp.float32(6.0), iso_pen), jnp.float32(0.0))
            cur_cohesion_v7 = _cohesion_val(pos)
        cur_primed_near = _in_live_nade_grid[pos[0], pos[1]]
        e_chry_mask_cur = e_vis & ((state.unit_species[enemy_ids] == SPECIES_CHRYSSALID) | (state.unit_species[enemy_ids] == SPECIES_ZOMBIE))
        if params.enable_full_xcom1_roster:
            # Xilmi AIModule.cpp:6306 (shouldAvoidMeleeRange): also fear 2x2 Reapers & Silacoids in CQC!
            e_chry_mask_cur = e_chry_mask_cur | (e_vis & ((state.unit_species[enemy_ids] == SPECIES_REAPER) | (state.unit_species[enemy_ids] == SPECIES_SILACOID)))
        cur_chry_d = jnp.sqrt(jnp.maximum(jnp.sum((e_pos - pos[None, :]) ** 2, axis=-1).astype(jnp.float32), 0.1))
        if params.enable_deep_brutal_ai:
            # Xilmi AIModule.cpp:6075 (closestPositionEnemyCouldReach) & L6306 (shouldAvoidMeleeRange):
            # Scale melee kite radius by each enemy's actual TU reach ((max_tu - 15) / 5.5, Chryssalid ~11, Reaper ~8.5, Zombie ~4.5)!
            e_m_reach = jnp.clip((state.unit_max_tu[enemy_ids].astype(jnp.float32) - 15.0) / 5.5, 3.5, 11.0)
            cur_chry_danger = jnp.sum(jnp.where(e_chry_mask_cur & (cur_chry_d < e_m_reach), (e_m_reach - cur_chry_d) * 20.0, 0.0))
        else:
            cur_chry_danger = jnp.sum(jnp.where(e_chry_mask_cur & (cur_chry_d < 4.5), (4.5 - cur_chry_d) * 30.0, 0.0))
        am_melee_cur = (state.unit_species[uid] == SPECIES_CHRYSSALID) | (state.unit_species[uid] == SPECIES_ZOMBIE)
        if params.enable_full_xcom1_roster:
            am_melee_cur = am_melee_cur | (state.unit_species[uid] == SPECIES_REAPER) | (state.unit_species[uid] == SPECIES_SILACOID)
        if params.enable_brutal_ai_v11 and params.enable_wall_blast_block:
            # Xilmi AIModule.cpp:4916-4924: ignore proximity mines shielded by a solid wall (0 blast attenuation)!
            def _pm_unshielded_v11(p_chk, is_lg):
                offs_pm = jnp.array(
                    [[dy, dx] for dy in range(-1, 3) for dx in range(-1, 3)], dtype=jnp.int32
                )  # (16, 2)
                in_1x1_m = (offs_pm[:, 0] <= 1) & (offs_pm[:, 1] <= 1)
                act_pm = in_1x1_m | is_lg
                my_pm = p_chk[0] + offs_pm[:, 0]
                mx_pm = p_chk[1] + offs_pm[:, 1]
                inb_pm = (my_pm >= 0) & (my_pm < h) & (mx_pm >= 0) & (mx_pm < w)
                cmy_pm = jnp.clip(my_pm, 0, h - 1)
                cmx_pm = jnp.clip(mx_pm, 0, w - 1)
                m_pres = act_pm & inb_pm & known_mine_v9[cmy_pm, cmx_pm]
                m_att = jax.vmap(
                    lambda cy_m, cx_m: ray_blast_attenuation(
                        state.terrain, jnp.array([cy_m, cx_m], dtype=jnp.int32), p_chk, jnp.float32(90.0)
                    )
                )(cmy_pm, cmx_pm)
                return jnp.any(m_pres & (m_att > jnp.float32(0.0)))
            cur_pm_haz = _pm_unshielded_v11(pos, state.unit_is_large[uid])
        elif params.enable_brutal_ai_v9 or params.enable_brutal_ai_v11:
            # P0-1: 1x1 units trigger proximity mines in full 3x3 neighborhood (BOTH teams!), strictly FoW-legal!
            cur_pm_1x1 = jnp.any((jnp.abs(ys_g - pos[0]) <= 1) & (jnp.abs(xs_g - pos[1]) <= 1) & known_mine_v9)
            cur_pm_2x2 = jnp.any(
                (ys_g >= pos[0] - 1) & (ys_g <= pos[0] + 2) & (xs_g >= pos[1] - 1) & (xs_g <= pos[1] + 2)
                & known_mine_v9
            )
            cur_pm_haz = jnp.where(state.unit_is_large[uid], cur_pm_2x2, cur_pm_1x1)
        elif params.enable_large_unit_footprint:
            cur_pm_1x1 = (state.prox_mine[pos[0], pos[1]] >= 0) & (state.prox_mine[pos[0], pos[1]] != team)
            cur_pm_2x2 = jnp.any(
                (ys_g >= pos[0] - 1) & (ys_g <= pos[0] + 2) & (xs_g >= pos[1] - 1) & (xs_g <= pos[1] + 2)
                & (state.prox_mine >= 0) & (state.prox_mine != team)
            )
            cur_pm_haz = jnp.where(state.unit_is_large[uid], cur_pm_2x2, cur_pm_1x1)
        else:
            cur_pm_haz = (state.prox_mine[pos[0], pos[1]] >= 0) & (state.prox_mine[pos[0], pos[1]] != team)
        fire_fear_scale = (
            rules.armor_dmg_mod_exact[state.unit_armor_id[uid], 2]
            if params.enable_exact_fire_smoke
            else jnp.float32(1.0)
        )
        if params.enable_deep_brutal_ai:
            # Xilmi AIModule.cpp:6605 (getSmokeFearMap): vulnerable units (DT_SMOKE > 0) fear dense suffocating smoke,
            # while smoke-immune aliens & Power/Flying Suits (DT_SMOKE == 0) treat smoke as concealment cover!
            smoke_fear_scale = (
                rules.armor_dmg_mod_exact[state.unit_armor_id[uid], DT_SMOKE]
                if (params.enable_exact_fire_smoke or params.enable_exact_damage_types)
                else jnp.float32(1.0)
            )
            cur_smk_v = state.smoke[pos[0], pos[1]].astype(jnp.float32)
            cur_smoke_haz = jnp.where((cur_smk_v >= 4.0) & (smoke_fear_scale > 0.0), 16.0 * smoke_fear_scale * (cur_smk_v / 15.0), 0.0)
            cur_cov = cur_cov + jnp.where((cur_smk_v >= 4.0) & (smoke_fear_scale <= 0.0), jnp.float32(0.55), jnp.float32(0.0))
        else:
            smoke_fear_scale = jnp.float32(0.0)
            cur_smoke_haz = jnp.float32(0.0)
        if params.enable_brutal_ai_v4:
            # Xilmi AIModule.cpp:4881-4948 (isPathToPositionSave): armor-aware proximity mine survival!
            # damage = max(0, (power * DT_HE_mod * 1.5 - under_armor) / 2) * (4 if large else 1)
            u_he_dm = get_damage_modifier(params, state.unit_armor_id[uid], jnp.int32(DT_HE))
            u_uarm = (
                state.unit_under_armor[uid].astype(jnp.float32)
                if (params.enable_under_armor and state.unit_under_armor is not None)
                else state.unit_armor[uid, 1].astype(jnp.float32)
            )
            u_sz_sq = jnp.where(state.unit_is_large[uid], jnp.float32(4.0), jnp.float32(1.0))
            est_mine_d = jnp.maximum(jnp.float32(0.0), (jnp.float32(rules.prox_grenade_power) * u_he_dm * 1.5 - u_uarm) * 0.5) * u_sz_sq
            mine_lethal = (est_mine_d * 2.0) > jnp.maximum(jnp.float32(1.0), (hp - state.unit_stun[uid]).astype(jnp.float32))
            pm_pen_scale = jnp.where(mine_lethal, jnp.float32(85.0), jnp.float32(12.0))
        else:
            pm_pen_scale = jnp.float32(80.0)
        pm_vuln_u = jnp.bool_(True) if params.enable_exact_zombify_psi_and_blast else (~state.unit_is_flying[uid])
        cur_hazard = (
            jnp.where(state.fire[pos[0], pos[1]] > 0, 50.0 * fire_fear_scale, 0.0)
            + jnp.where(pm_vuln_u & cur_pm_haz, pm_pen_scale, 0.0)
            + jnp.where(cur_primed_near, 90.0, 0.0)
            + jnp.where(~am_melee_cur, cur_chry_danger, 0.0)
            + cur_smoke_haz
        )
        # Xilmi AIModule.cpp:6738 (getSideFacingToPosition): coordinated flanking / crossfire potential
        if params.enable_brutal_ai_v4:
            foc_p_f = focus_e_pos
            foc_f_f = state.unit_facing[enemy_ids[focus_e_local]]
            def _flank_val(p_chk):
                # Reward attacking focus enemy from SIDE_LEFT/RIGHT/REAR (outside its front 90-deg cone)
                # AND angular separation >= 90 deg from other alive allies!
                b_me = direction_from_delta(p_chk[0] - foc_p_f[0], p_chk[1] - foc_p_f[1])
                e_diff = jnp.minimum((b_me - foc_f_f) % 8, (foc_f_f - b_me) % 8)
                side_b = jnp.where(e_diff >= 3, jnp.float32(5.0), jnp.where(e_diff == 2, jnp.float32(3.0), jnp.float32(0.0)))
                a_dirs = jax.vmap(lambda ap: direction_from_delta(ap[0] - foc_p_f[0], ap[1] - foc_p_f[1]))(state.unit_pos[ally_ids])
                a_sep = jnp.minimum((b_me - a_dirs) % 8, (a_dirs - b_me) % 8)
                n_other = jnp.sum(is_other_ally_cur.astype(jnp.float32))
                cross_b = jnp.where(
                    n_other > 0.5,
                    jnp.mean(jnp.where(is_other_ally_cur, (a_sep >= 2).astype(jnp.float32), jnp.float32(0.0))) * 4.5,
                    jnp.float32(0.0),
                )
                return jnp.where(any_e_vis, side_b + cross_b, jnp.float32(0.0))
        cur_flank_v = _flank_val(pos) if params.enable_brutal_ai_v4 else jnp.float32(0.0)
        if params.enable_brutal_ai_v5 or params.enable_brutal_ai_v10:
            # Xilmi AIModule.cpp:4166-4220 (IAmMindControlled sabotage) & L4192-4204, 6800-6813 (getCorpseTiles sightline avoidance)
            is_mc_u_v5 = state.unit_team[uid] != state.unit_orig_team[uid]
            corpse_m_v5 = _corpse_m_v5

            def _corpse_los_count(p_chk):
                if _corpse_los_map is not None:
                    return _corpse_los_map[p_chk[0], p_chk[1]]
                pf = p_chk[0] * w + p_chk[1]
                def _one_c(c_idx):
                    cp = state.unit_pos[c_idx]
                    d2_c = jnp.sum((cp - p_chk) ** 2)
                    los_c = corpse_m_v5[c_idx] & (d2_c <= 196) & fast_has_los(
                        env.geom, t_flat, s_flat, pf, cp[0] * w + cp[1], wall_bits=wall_bits, has_smoke=has_smoke, edge_code=ec_ai
                    )
                    return los_c.astype(jnp.float32)
                return jnp.sum(jax.vmap(_one_c)(jnp.arange(state.unit_alive.shape[0], dtype=jnp.int32)))

            cur_corpse_los = _corpse_los_count(pos)
            cur_in_evac_v5 = (
                state.evac_zone_mask[pos[0], pos[1]]
                if (params.enable_mission_objectives and state.evac_zone_mask is not None)
                else jnp.bool_(False)
            )
        else:
            is_mc_u_v5 = jnp.bool_(False)
            cur_corpse_los = jnp.float32(0.0)
            cur_in_evac_v5 = jnp.bool_(False)
        if params.enable_deep_brutal_ai:
            # Xilmi AIModule.cpp:6315 (isArmed): check if unit still has usable weapons/ammo/grenades
            has_sec_loaded = jnp.bool_(False)
            if params.enable_secondary_inventory and state.unit_sec_weapon_id is not None and state.unit_sec_ammo is not None:
                sw_i = state.unit_sec_weapon_id[uid].astype(jnp.int32)
                sw_c = jnp.clip(sw_i, 0, rules.weapon_clip_size.shape[0] - 1)
                has_sec_loaded = (sw_i >= 0) & ((rules.weapon_clip_size[sw_c] < 0) | (state.unit_sec_ammo[uid] > 0))
            has_pri_wpn_u = state.unit_weapon_id[uid] >= 0
            is_armed_u = (
                am_melee_cur
                | (has_pri_wpn_u & (rules.weapon_clip_size[wid] < 0))
                | (has_pri_wpn_u & (state.unit_ammo[uid] > 0))
                | (has_pri_wpn_u & jnp.asarray(params.enable_reload, dtype=jnp.bool_) & (state.unit_spare_clips[uid] > 0))
                | has_sec_loaded
                | (jnp.asarray(params.enable_grenades, dtype=jnp.bool_) & (state.unit_he_grenades[uid] > 0))
            )
            # Xilmi AIModule.cpp:214-423 (medic pursuit): locate nearest bleeding or uncarried unconscious ally within 6 tiles
            carried_m_ai = _carried_m_allies
            if params.enable_brutal_ai_v9 and params.enable_exact_medikit:
                ch_mp = get_medikit_charges(state, uid)
                has_med_u = (jnp.asarray(params.enable_medikit, dtype=jnp.bool_) | jnp.asarray(params.enable_exact_medikit, dtype=jnp.bool_)) & (~state.unit_is_large[uid]) & ((ch_mp[0] > 0) | (ch_mp[1] > 0))
                pat_other = ally_is_own & (ally_ids != uid) & (~state.unit_is_large[ally_ids])
                pat_needs = pat_other & (
                    ((ch_mp[0] > 0) & state.unit_alive[ally_ids] & (state.unit_wounds[ally_ids] > 0))
                    | ((ch_mp[1] > 0) & jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & state.unit_unconscious[ally_ids] & (~carried_m_ai))
                )
            else:
                has_med_u = (jnp.asarray(params.enable_medikit, dtype=jnp.bool_) | jnp.asarray(params.enable_exact_medikit, dtype=jnp.bool_)) & (~state.unit_is_large[uid]) & (state.unit_medikit[uid] > 0)
                pat_other = ally_is_own & (ally_ids != uid) & (~state.unit_is_large[ally_ids])
                pat_needs = pat_other & (
                    (state.unit_alive[ally_ids] & (state.unit_wounds[ally_ids] > 0))
                    | (jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & state.unit_unconscious[ally_ids] & (~carried_m_ai))
                )
            pat_d = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            pat_in6 = pat_needs & (pat_d > 1.5) & (pat_d <= 6.5)
            has_med_target = has_med_u & jnp.any(pat_in6)
            med_tgt_pos = state.unit_pos[ally_ids[jnp.argmin(jnp.where(pat_in6, pat_d, jnp.float32(999.0)))]]
            # Xilmi AIModule.cpp:6815 (improveItemization): multi-tile ground loot search when unarmed!
            if _gw_sc_grid is not None:
                gw_sc_grid = _gw_sc_grid
                gw_d = jnp.sqrt(((ys_g - pos[0]) ** 2 + (xs_g - pos[1]) ** 2).astype(jnp.float32))
                gw_valid = (gw_sc_grid > 0.0) & (gw_d > 0.5) & (gw_d <= 8.5)
                has_loot_goal = (~is_armed_u) & (~state.unit_is_large[uid]) & jnp.any(gw_valid)
                gw_flat = jnp.argmin(jnp.where(gw_valid, gw_d, jnp.float32(999.0)).reshape(-1))
                loot_goal_pos = jnp.array([gw_flat // w, gw_flat % w], dtype=jnp.int32)
            else:
                has_loot_goal = jnp.bool_(False)
                loot_goal_pos = pos
        else:
            is_armed_u = jnp.bool_(True)
            has_med_target = jnp.bool_(False)
            med_tgt_pos = pos
            has_loot_goal = jnp.bool_(False)
            loot_goal_pos = pos

        if params.enable_brutal_ai_v10 or params.enable_brutal_ai_v11:
            offs7 = jnp.arange(-3, 4, dtype=jnp.int32)
            py7 = pos[0] + offs7[:, None]
            px7 = pos[1] + offs7[None, :]
            inb7 = (py7 >= 0) & (py7 < h) & (px7 >= 0) & (px7 < w)
            cy7, cx7 = jnp.broadcast_arrays(jnp.clip(py7, 0, h - 1), jnp.clip(px7, 0, w - 1))
            flat_y7 = cy7.reshape(-1)
            flat_x7 = cx7.reshape(-1)
            if ufc_sp7 is not None:
                sp7 = ufc_sp7[local_u]
            elif _exp_sp_map is not None:
                # R5.2 shared per-tile spotter map (same count as _tile_spotters_only)
                sp7 = _exp_sp_map[cy7, cx7]
            else:
                sp7 = jax.vmap(
                    lambda idx49: _tile_spotters_only(jnp.array([flat_y7[idx49], flat_x7[idx49]], dtype=jnp.int32))
                )(jnp.arange(49, dtype=jnp.int32)).reshape(7, 7)

        # ---- 1. Best Direct Gun Shot (SNAP / AIMED / AUTO across all visible enemies) ----
        if params.enable_brutal_ai_v9:
            # Xilmi AIModule.cpp:4651-4663: compute minimum TU to step into adjacent 0-spotter cover BEFORE mode selection
            # so exposed units naturally downsize Aimed/Auto -> Snap when needed to fire AND hide!
            def _adj_hide_cost(dh):
                hy = jnp.clip(pos[0] + DIR_DY[dh], 0, h - 1)
                hx = jnp.clip(pos[1] + DIR_DX[dh], 0, w - 1)
                if ufc_sp9 is not None:
                    h_sp = ufc_sp9[local_u, 1 + dh]
                elif _exp_sp_map is not None:
                    h_sp = _exp_sp_map[hy, hx]
                else:
                    h_sp = sp7[3 + DIR_DY[dh], 3 + DIR_DX[dh]] if (params.enable_brutal_ai_v10 or params.enable_brutal_ai_v11) else _tile_spotters_only(jnp.array([hy, hx], dtype=jnp.int32))
                h_st = jnp.where((dh % 2) == 1, jnp.int32(6), jnp.int32(4)) + (jnp.where(kneeling, jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0))
                h_ok = mask[base + dh] & (state.terrain[hy, hx] == TILE_OPEN) & (h_sp == 0)
                return jnp.where(h_ok, h_st, jnp.int32(999))
            min_hide_tu_v9 = jnp.min(jax.vmap(_adj_hide_cost)(jnp.arange(8, dtype=jnp.int32)))
            has_adj_hide_v9 = (cur_spotters > 0) & (min_hide_tu_v9 < 900) & (~state.unit_mind_controlled[uid])
        else:
            min_hide_tu_v9 = jnp.int32(999)
            has_adj_hide_v9 = jnp.bool_(False)

        def _eval_mode_enemy(m_idx):
            mode = m_idx // n
            le = m_idx % n
            a_id = base + 11 + m_idx
            sc = _score_shot_at(
                uid, pos, tu, kneeling, le, mode,
                bm_wp_ok=(_bm_wp_ok_pos[local_u, le] if _bm_wp_ok_pos is not None else None),
            )
            if params.enable_brutal_ai_v9:
                _, m_pct_h, _ = get_weapon_mode_stats(params, wid, mode)
                m_tu_h = get_action_tu_cost(max_tu, m_pct_h)
                # Penalize non-lethal exposed fire modes that burn our hide-TU reserve so argmax downsizes Aimed/Auto -> Snap!
                burns_hide = has_adj_hide_v9 & (tu >= min_hide_tu_v9) & (tu - m_tu_h < min_hide_tu_v9) & (sc < jnp.float32(40.0))
                sc = jnp.where(burns_hide, sc - jnp.float32(14.0), sc)
            if params.enable_brutal_ai_v10 and params.enable_oxce_rf_overhaul:
                # Xilmi AIModule.cpp:5209-5212 (shouldAvoidMeleeRange): penalize non-lethal point-blank (d==1) gun fire
                # against adjacent melee/gun-butt RF threats so unit steps back or picks a lethal finisher!
                eid_cqc = enemy_ids[le]
                ep_cqc = e_pos[le]
                cheb_cqc = jnp.maximum(jnp.abs(ep_cqc[0] - pos[0]), jnp.abs(ep_cqc[1] - pos[1]))
                e_m_tu_cqc = get_action_tu_cost(state.unit_max_tu[eid_cqc], jnp.int32(rules.stun_rod_tu_pct))
                cqc_rf_threat = (
                    jnp.asarray(params.enable_melee, dtype=jnp.bool_)
                    & (cheb_cqc == 1)
                    & ((~state.unit_is_large[eid_cqc]) | (state.unit_species[eid_cqc] == SPECIES_REAPER))
                    & (state.unit_tu[eid_cqc] >= e_m_tu_cqc)
                    & (sc < jnp.float32(45.0))
                )
                sc = jnp.where(cqc_rf_threat, sc - jnp.float32(16.0), sc)
            return jnp.where(mask[a_id], sc, jnp.float32(-1e5))

        shot_scores = jax.vmap(_eval_mode_enemy)(jnp.arange(3 * n, dtype=jnp.int32))
        best_shot_m = jnp.argmax(shot_scores)
        best_shot_sc = shot_scores[best_shot_m]
        best_shot_act = base + 11 + best_shot_m

        # Check if kneeling FIRST (4 TU) boosts remaining-turn expected damage (Xilmi kneel optimization!)
        can_knl = mask[base + 10] & (~kneeling) & (best_shot_sc > 8.0)
        knl_mode = best_shot_m // n
        knl_le = best_shot_m % n
        sc_after_knl = _score_shot_at(
            uid, pos, jnp.maximum(0, tu - 4), jnp.bool_(True), knl_le, knl_mode,
            bm_wp_ok=(_bm_wp_ok_pos[local_u, knl_le] if _bm_wp_ok_pos is not None else None),
        )
        if params.enable_kneel_standup:
            # AIModule.cpp:696, 4170-4210 & UnitWalkBState.cpp:85-101:
            # Moving while kneeling costs 8 TU to stand up! Never kneel when about to retreat or low-HP exposed without stand+retreat TU.
            knl_mode_tu = get_action_tu_cost(max_tu, get_weapon_mode_stats(params, wid, knl_mode)[1]) if params.enable_brutal_ai_v9 else min_attack_tu
            will_retreat_now = (cur_spotters > 0) & ((best_shot_sc < 12.0) | (hp_frac < 0.55) | (tu < min_attack_tu + 8))
            safe_to_knl = (~will_retreat_now) & ((cur_spotters == 0) | (hp_frac >= 0.70) | (tu >= 4 + knl_mode_tu + 8 + 4))
            should_kneel_fire = can_knl & safe_to_knl & (sc_after_knl > best_shot_sc * 1.06)
        else:
            should_kneel_fire = can_knl & (sc_after_knl > best_shot_sc * 1.06)
        if params.enable_deep_brutal_ai:
            # Xilmi AIModule.cpp:6724: NEVER kneel on top of a ticking primed grenade!
            should_kneel_fire = should_kneel_fire & (~cur_primed_near)

        # ---- 2. Brutal HE Grenade Evaluation (Xilmi brutalExplosiveEfficacy L5419!) ----
        he_power = jnp.where(
            params.asymmetric_mode & (team == 1),
            jnp.float32(rules.alien_grenade_power),
            jnp.float32(rules.he_grenade_power),
        )
        u_pre_primed = (
            (state.unit_primed_grenade[uid] >= 0)
            if ((params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and state.unit_primed_grenade is not None)
            else jnp.bool_(False)
        )
        u_hot_in_hand = (
            (state.unit_primed_grenade[uid] == 0)
            if (params.enable_static_lamps_and_oxce_hand_detonation and state.unit_primed_grenade is not None)
            else jnp.bool_(False)
        )
        throw_only_tu_ai = get_action_tu_cost(max_tu, jnp.int32(GRENADE_THROW_TU_PCT))
        he_tu_cost = jnp.where(
            u_pre_primed,
            throw_only_tu_ai,
            get_grenade_tu_cost(max_tu, params) if params.enable_grenade_prime_tu else throw_only_tu_ai,
        )
        if params.enable_full_inventory and state.unit_inv_slot is not None:
            # AIModule.cpp:347 / Xilmi AIModule.cpp:358: the grenade must first be brought into a hand -> plan with the
            # real inventories.rul section cost (belt 4, shoulder 3, leg 4-6, backpack 8 + stowing the left hand).
            he_tu_cost = he_tu_cost + jnp.where(u_pre_primed, jnp.int32(0), draw_extra_tu(state, uid, K_HE, bool(params.enable_oxce_rf_threshold_and_killer_reveal), params.inventory_ai_teams))

        def _eval_he(le):
            a_id = base + 11 + 3 * n + le
            tpos = e_pos[le]
            if params.enable_large_unit_footprint or params.enable_under_armor:
                # Xilmi AIModule.cpp:5282-5285 (SIDE_UNDER armor on BA_THROW) & TileEngine.cpp:1279-1345 (4x hits on 2x2!)
                offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                e_tiles = e_pos[:, None, :] + offs[None, :, :]  # (N, 4, 2)
                e_act4 = (
                    (jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[enemy_ids, None])
                    if params.enable_large_unit_footprint
                    else jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :]
                )
                ed4 = jnp.sqrt(jnp.sum((e_tiles - tpos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
                e_in4 = e_vis[:, None] & e_act4 & (ed4 <= float(HE_BLAST_RADIUS) + 0.1)
                if params.enable_brutal_ai_v11:
                    # Xilmi AIModule.cpp:5468: exclude individual enemies already inside a live ticking grenade (r<=2)!
                    e_naded_v11 = _e_in_live_nade
                    e_in4 = e_in4 & (~e_naded_v11[:, None])
                e_fall4 = jnp.maximum(0.0, 1.0 - 0.30 * ed4)
                e_base_p4 = he_power * e_fall4
                if params.enable_wall_blast_block:
                    # Xilmi AIModule.cpp:5471-5480 (brutalExplosiveEfficacy): attenuate/block blasts across solid walls!
                    e_base_p4 = jax.vmap(
                        lambda tp4, bp4: jax.vmap(lambda tp, bp: ray_blast_attenuation(state.terrain, tpos, tp, bp))(tp4, bp4)
                    )(e_tiles, e_base_p4)
                    e_in4 = e_in4 & (e_base_p4 > 0.0)
                e_dmod = get_damage_modifier(params, state.unit_armor_id[enemy_ids], jnp.int32(3))
                if params.enable_under_armor:
                    u_arm_all = (
                        state.unit_under_armor[enemy_ids].astype(jnp.float32)
                        if state.unit_under_armor is not None
                        else rules.armor_under[state.unit_armor_id[enemy_ids]].astype(jnp.float32)
                    )
                    dy4 = jnp.abs(e_tiles[:, :, 0] - tpos[0])
                    dx4 = jnp.abs(e_tiles[:, :, 1] - tpos[1])
                    is_gz4 = (dy4 < 2) & (dx4 < 2)
                    lat_arm4 = jax.vmap(
                        lambda tp4, f, arm: jax.vmap(lambda tp: _approx_hit_side_armor(tpos, tp, f, arm))(tp4)
                    )(e_tiles, state.unit_facing[enemy_ids], state.unit_armor[enemy_ids])
                    arm_eff4 = jnp.where(is_gz4, u_arm_all[:, None], lat_arm4)
                else:
                    arm_eff4 = state.unit_armor[enemy_ids, 1:2].astype(jnp.float32)
                e_net4 = jnp.maximum(0.0, e_base_p4 * e_dmod[:, None] - arm_eff4)
                exp_e_dmg = jnp.sum(jnp.where(e_in4, e_net4, 0.0))
                n_e_hit = jnp.sum(jnp.any(e_in4, axis=-1).astype(jnp.float32))
            else:
                ed = jnp.sqrt(jnp.sum((e_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                e_in = e_vis & (ed <= float(HE_BLAST_RADIUS) + 0.1)
                if params.enable_brutal_ai_v11:
                    e_naded_v11s = _e_in_live_nade
                    e_in = e_in & (~e_naded_v11s)
                e_fall = jnp.maximum(0.0, 1.0 - 0.30 * ed)
                e_base_p = he_power * e_fall
                if params.enable_wall_blast_block:
                    e_base_p = jax.vmap(lambda tp, bp: ray_blast_attenuation(state.terrain, tpos, tp, bp))(e_pos, e_base_p)
                    e_in = e_in & (e_base_p > 0.0)
                he_dm_s = get_damage_modifier(params, state.unit_armor_id[enemy_ids], jnp.int32(3)) if params.enable_exact_damage_types else jnp.float32(1.0)
                e_net = jnp.maximum(0.0, e_base_p * he_dm_s - state.unit_armor[enemy_ids, 1].astype(jnp.float32))
                exp_e_dmg = jnp.sum(jnp.where(e_in, e_net, 0.0))
                n_e_hit = jnp.sum(e_in.astype(jnp.float32))

            # Strictly ZERO friendly fire!
            he_rad_ai = jnp.float32(5.0) if params.enable_exact_zombify_psi_and_blast else jnp.float32(float(HE_BLAST_RADIUS) + 0.3)
            if params.enable_large_unit_footprint:
                offs_a = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                a_tiles = state.unit_pos[ally_ids, None, :] + offs_a[None, :, :]
                a_act4 = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[ally_ids, None]
                ad4 = jnp.sqrt(jnp.sum((a_tiles - tpos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
                a_in = state.unit_alive[ally_ids, None] & ally_is_own[:, None] & a_act4 & (ad4 <= he_rad_ai)
                if params.enable_wall_blast_block:
                    a_p4 = jax.vmap(
                        lambda tp4: jax.vmap(lambda tp: ray_blast_attenuation(state.terrain, tpos, tp, he_power))(tp4)
                    )(a_tiles)
                    a_in = a_in & (a_p4 > 0.0)
            else:
                ad = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                a_in = state.unit_alive[ally_ids] & ally_is_own & (ad <= he_rad_ai)
                if params.enable_wall_blast_block:
                    a_p = jax.vmap(lambda tp: ray_blast_attenuation(state.terrain, tpos, tp, he_power))(state.unit_pos[ally_ids])
                    a_in = a_in & (a_p > 0.0)
            safe = ~jnp.any(a_in)
            if params.enable_exact_civilians:
                # Xilmi AIModule.cpp:5430: Team 0 avoids throwing HE grenades that hit alive civilians!
                c_d = jnp.sqrt(jnp.sum((state.civ_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                civ_hit = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (c_d <= float(HE_BLAST_RADIUS) + 0.3)
                safe = safe & (~((team == 0) & jnp.any(civ_hit)))
            # Bonus for blasting enemies hiding behind cover or clustered (>=2 enemies)
            tgt_cov = _hcb_e(state.terrain, pos, tpos)
            if params.enable_exact_unconscious:
                # TileEngine.cpp:1349-1355: HE blasts (eff_power > 20) finish off unconscious enemies!
                unc_e_dist = jnp.sqrt(jnp.sum((e_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                unc_e_pow = he_power * jnp.maximum(0.0, 1.0 - 0.30 * unc_e_dist)
                if params.enable_wall_blast_block:
                    unc_e_pow = jax.vmap(lambda tp, bp: ray_blast_attenuation(state.terrain, tpos, tp, bp))(e_pos, unc_e_pow)
                unc_e_kill = state.unit_unconscious[enemy_ids] & (~state.unit_alive[enemy_ids]) & (unc_e_dist <= float(HE_BLAST_RADIUS) + 0.1) & (unc_e_pow > 20.0)
                exp_e_dmg = exp_e_dmg + jnp.sum(unc_e_kill.astype(jnp.float32)) * 18.0
            he_sc = exp_e_dmg * (1.25 + 0.35 * jnp.maximum(0.0, n_e_hit - 1.0)) + jnp.where(tgt_cov, 18.0, 0.0)
            if params.enable_difficulty_scaling:
                # Xilmi AIModule.cpp:2200-2201 / SupSuper AIModule.cpp:1560-1561 (explosiveEfficacy):
                # "allow difficulty to have its influence": efficacy += AIW_SCALE * diff / 2 (integer diff/2).
                he_sc = he_sc + jnp.float32(10.0 * (max(0, min(4, int(params.difficulty_level))) // 2))
            if params.enable_grenade_prime_tu:
                # Xilmi AIModule.cpp:5246-5250 & 6605,6724 (grenadeRiddingUrgency):
                # 75% TU (prime 50% + throw 25%) is a full-turn commitment, UNLESS already holding a live primed grenade (25% TU -> urgent throw!)
                can_afford_he = tu >= he_tu_cost
                if params.enable_brutal_ai_v9:
                    n_allies_self = jnp.sum(is_other_ally_cur & (cur_a_dists <= float(HE_BLAST_RADIUS) + 0.3)).astype(jnp.float32)
                    rid_urg = jnp.float32(1.0) + n_allies_self
                    he_sc = jnp.where(can_afford_he, jnp.where(u_pre_primed, he_sc * 1.35 + 30.0 * rid_urg, he_sc * 0.85), jnp.float32(-1e5))
                else:
                    he_sc = jnp.where(can_afford_he, jnp.where(u_pre_primed, he_sc * 1.35 + 30.0, he_sc * 0.85), jnp.float32(-1e5))
            if params.enable_static_lamps_and_oxce_hand_detonation:
                # OXCE BattlescapeGame.cpp:546 & Xilmi AIModule.cpp:6724 (grenadeRiddingUrgency):
                # Holding a fuse==0 live grenade at end-of-turn will blow up in hand -> urgent throw priority!
                he_sc = jnp.where(u_hot_in_hand & (tu >= he_tu_cost), jnp.maximum(he_sc, jnp.float32(0.0)) + jnp.float32(400.0), he_sc)
            if params.enable_throw_arc_block:
                # Xilmi AIModule.cpp:1801, 2729, 6035: check validateThrow arc before throwing HE grenade
                he_str_u = get_effective_alien_strength(state.unit_species[uid], state.unit_orig_team[uid], params) if params.enable_exact_xcom1_rules_and_cqc else rules.species_strength[state.unit_species[uid]]
                he_arc_ok = validate_throw_arc(state.terrain, pos, tpos, he_str_u, weight=3)
                he_sc = jnp.where(he_arc_ok, he_sc, jnp.float32(-1e5))
            if params.enable_exact_alien_ai_rules:
                he_sc = jnp.where(alien_early_delay, jnp.float32(-1e5), he_sc)
            if params.enable_brutal_ai_v6:
                # Xilmi AIModule.cpp:6383-6431 (IsEnemyExposedEnough): prefer HE flush against enemies hiding in smoke!
                tgt_smk_v6 = (state.smoke[tpos[0], tpos[1]] > 0) & (state.smoke[pos[0], pos[1]] == 0)
                he_sc = he_sc + jnp.where(tgt_smk_v6 & (exp_e_dmg > 10.0), jnp.float32(15.0), jnp.float32(0.0))
            if params.enable_brutal_ai_v3:
                # Xilmi AIModule.cpp:5774: don't waste a second HE grenade on an enemy already inside a live grenade blast!
                already_naded = _e_in_live_nade[le]
                he_sc = jnp.where(already_naded, jnp.float32(-1e5), he_sc)
            return jnp.where(mask[a_id] & safe & (exp_e_dmg > 18.0), he_sc, jnp.float32(-1e5))

        he_scores = jax.vmap(_eval_he)(jnp.arange(n, dtype=jnp.int32))
        best_he_le = jnp.argmax(he_scores)
        best_he_sc = he_scores[best_he_le]
        best_he_act = base + 11 + 3 * n + best_he_le

        # ---- 3. Brutal Psionics (Xilmi brutalPsiAction L4949-5065!) ----
        a_psi = base + 17 + 4 * n
        if params.enable_exact_mind_control:
            # AIModule.cpp:1884-1989 & 4949-5065: alien psi requires no LOS; v11 skips neutralized/panicked targets (L5005)!
            alien_nols_b = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1)
            e_psi_vis = jnp.where(alien_nols_b, e_alive, e_vis)
            e_psi_elig = (
                e_psi_vis
                & (~state.unit_is_large[enemy_ids])
                & (~state.unit_mind_controlled[enemy_ids])
            )
            if params.enable_brutal_ai_v11:
                e_psi_elig = e_psi_elig & (~state.unit_panicked[enemy_ids])
        else:
            e_psi_elig = (
                e_vis
                & (~state.unit_is_large[enemy_ids])
                & (~state.unit_mind_controlled[enemy_ids])
                & (~state.unit_panicked[enemy_ids])
            )
        e_dists = jnp.sqrt(jnp.maximum(jnp.sum((e_pos - pos[None, :]) ** 2, axis=-1).astype(jnp.float32), 1.0))
        att_base = (
            state.unit_psi_strength[uid].astype(jnp.float32) * state.unit_psi_skill[uid].astype(jnp.float32) / 50.0
            - e_dists
        )
        def_p = state.unit_psi_strength[enemy_ids].astype(jnp.float32) + 10.0 + state.unit_psi_skill[enemy_ids].astype(jnp.float32) * 0.2
        if params.enable_psi_modes_and_grenade_fuse or params.enable_brutal_ai_v4:
            # Xilmi AIModule.cpp:4949-5065 (brutalPsiAction): score separate BA_MINDCONTROL vs BA_PANIC!
            # Panic weighted by min(morale, 110 - bravery) / 100.0 & skips already panicked enemies;
            # Mind Control weighted by target weapon power; exposed units reserve retreat TU!
            p_mc_ai = jnp.clip((att_base + 55.0 - (def_p + 20.0)) / 56.0, 0.0, 1.0)
            p_pan_ai = jnp.clip((att_base + 55.0 - def_p) / 56.0, 0.0, 1.0)
            e_wid_psi_r = state.unit_weapon_id[enemy_ids]
            e_wpow_psi = jnp.where(e_wid_psi_r >= 0, rules.weapon_power[jnp.maximum(jnp.int32(0), e_wid_psi_r)].astype(jnp.float32), jnp.float32(0.0))
            mc_val = jnp.where(e_psi_elig, p_mc_ai * (56.0 + 0.25 * e_wpow_psi), jnp.float32(0.0))
            m_loss_w = jnp.minimum(state.unit_morale[enemy_ids], jnp.maximum(0, 110 - state.unit_bravery[enemy_ids])).astype(jnp.float32) / 100.0
            pan_val = jnp.where(e_psi_elig & (~state.unit_panicked[enemy_ids]), p_pan_ai * m_loss_w * 42.0, jnp.float32(0.0))
            best_psi_val = jnp.maximum(jnp.max(mc_val), jnp.max(pan_val))
            psi_retreat_ok = (cur_spotters == 0) | (tu >= jnp.int32(PSI_TU_COST) + jnp.int32(8))
            psi_sc = jnp.where(mask[a_psi] & psi_retreat_ok & (best_psi_val >= 14.0), best_psi_val, jnp.float32(-1e5))
        else:
            # Probability that att_base + U(0, 55) > def_p
            psi_prob = jnp.clip((att_base + 55.0 - def_p) / 56.0, 0.0, 1.0)
            best_psi_prob = jnp.max(jnp.where(e_psi_elig, psi_prob, 0.0))
            # Only cast if reasonable hit chance (>28%) and either safe or enough TU left to retreat!
            psi_sc = jnp.where(mask[a_psi] & (best_psi_prob >= 0.28), 48.0 * best_psi_prob, jnp.float32(-1e5))

        # ---- 4. Melee Stun Rod (lethal close-quarters finisher!) ----
        a_melee = base + 14 + 4 * n
        if params.enable_exact_melee:
            # Xilmi AIModule.cpp:2281-2373, 5195-5235 (meleeAction & brutalScoreFiringMode BA_HIT):
            # Evaluate hit chance (BattleUnit::getFiringAccuracy(BA_HIT)), multi-strike count (floor(tu / melee_tu)),
            # target directional armor & DT_MELEE/DT_STUN mod, and validMeleeRange (no diagonal wall corner).
            is_alien_m = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1)
            is_cz_ai = (state.unit_species[uid] == SPECIES_CHRYSSALID) | (state.unit_species[uid] == SPECIES_ZOMBIE)
            if params.enable_full_xcom1_roster:
                is_cz_ai = is_cz_ai | (state.unit_species[uid] == SPECIES_REAPER) | (state.unit_species[uid] == SPECIES_SILACOID)
            m_tu_ai = jnp.where(is_cz_ai, jnp.int32(15), get_action_tu_cost(max_tu, jnp.int32(rules.stun_rod_tu_pct)))
            m_strikes = jnp.maximum(jnp.int32(1), tu // jnp.maximum(m_tu_ai, jnp.int32(1))).astype(jnp.float32)
            bw_ai = state.unit_body_wounds[uid] if state.unit_body_wounds is not None else None
            m_acc_ai = get_melee_accuracy(
                get_effective_alien_melee(state.unit_species[uid], state.unit_orig_team[uid], params),
                is_alien_m,
                state.unit_hp[uid],
                state.unit_max_hp[uid],
                state.unit_wounds[uid],
                body_wounds=bw_ai,
                two_handed=~is_alien_m,
                exact_oxc_mod=params.enable_exact_throw_facing_and_blast_cleanup,
            ).astype(jnp.float32) / 100.0
            m_pow_ai = jnp.where(is_alien_m, get_effective_alien_strength(state.unit_species[uid], state.unit_orig_team[uid], params), jnp.int32(rules.stun_rod_power)).astype(jnp.float32)
            deals_lethal_ai = (is_alien_m & is_cz_ai) if params.enable_exact_xcom1_rules_and_cqc else is_alien_m
            m_dtype_ai = jnp.where(deals_lethal_ai, jnp.int32(DT_MELEE), jnp.int32(DT_STUN))
            e_arm_m = jax.vmap(lambda ep, ef, ea: _approx_hit_side_armor(pos, ep, ef, ea))(
                e_pos, state.unit_facing[enemy_ids], state.unit_armor[enemy_ids]
            ).astype(jnp.float32)
            e_dmod_m = jax.vmap(lambda aid: get_damage_modifier(params, aid, m_dtype_ai))(state.unit_armor_id[enemy_ids])
            if params.enable_brutal_ai_v9:
                # P1-6: exact expected positive damage of Uniform(0, 2*P_eff) - Armor (matches gun formula!)
                m_eff_p = m_pow_ai * e_dmod_m
                m_top = jnp.maximum(jnp.float32(0.0), 2.0 * m_eff_p - e_arm_m)
                m_exp_hit = (m_top * m_top) / jnp.maximum(4.0 * m_eff_p, jnp.float32(1.0))
            else:
                m_exp_hit = jnp.maximum(jnp.float32(0.0), m_pow_ai * e_dmod_m - e_arm_m)
            m_total_exp = m_strikes * m_acc_ai * m_exp_hit
            if params.enable_large_unit_footprint:
                offs_m = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                ep4_m = jnp.minimum(jnp.array([env.height - 1, env.width - 1], dtype=jnp.int32), e_pos[:, None, :] + offs_m[None, :, :])
                t_act_m = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[enemy_ids][:, None]
                if params.enable_brutal_ai_v9:
                    # P1-6: 2x2 Reapers check melee adjacency from ALL 4 attacker footprint tiles (matching env.py:1441)!
                    ap4_m = jnp.minimum(jnp.array([env.height - 1, env.width - 1], dtype=jnp.int32), pos[None, :] + offs_m)
                    a_act_m = jnp.array([True, False, False, False], dtype=jnp.bool_) | state.unit_is_large[uid]
                    pair_4x4 = jax.vmap(lambda ap1: is_valid_melee_pair(state.terrain, ap1, ep4_m))(ap4_m)  # (4, n, 4)
                    e_valid_m = e_vis & jnp.any(pair_4x4 & a_act_m[:, None, None] & t_act_m[None, :, :], axis=(0, 2))
                else:
                    e_valid_m = e_vis & jnp.any(is_valid_melee_pair(state.terrain, pos, ep4_m) & t_act_m, axis=-1)
            else:
                e_valid_m = e_vis & is_valid_melee_pair(state.terrain, pos, e_pos)
            is_chry_ai = state.unit_species[uid] == SPECIES_CHRYSSALID
            zomb_bonus = jnp.where(is_chry_ai & (~state.unit_is_large[enemy_ids]) & (m_exp_hit > 0.0), jnp.float32(45.0), jnp.float32(0.0))
            m_target_sc = jnp.where(
                e_valid_m & (m_total_exp > 1.0),
                jnp.minimum(jnp.float32(85.0), jnp.float32(15.0) + m_total_exp * 0.9 + zomb_bonus),
                jnp.float32(-1e5),
            )
            best_m_sc = jnp.max(m_target_sc)
            melee_sc = jnp.where(mask[a_melee] & (best_m_sc > 0.0), best_m_sc, jnp.float32(-1e5))
        else:
            melee_sc = jnp.where(mask[a_melee], jnp.float32(55.0), jnp.float32(-1e5))

        # ---- 5. Medikit (bleeding wounds or badly hurt ally!), Reload, Night Electro-Flare, Defensive Smoke ----
        a_med = base + 15 + 4 * n
        if params.enable_exact_medikit:
            # Xilmi AIModule.cpp:214-423 & ActionMenuState.cpp:237-274: no self-heal, no large units, separate Heal/Stim/Painkiller!
            ch_med = get_medikit_charges(state, uid)
            mr_all = _mr_allies
            ally_other = ally_is_own & (ally_ids != uid) & (~state.unit_is_large[ally_ids])
            ally_cheb = jnp.maximum(jnp.abs(state.unit_pos[ally_ids, 0] - pos[0]), jnp.abs(state.unit_pos[ally_ids, 1] - pos[1]))
            ally_adj_alive = ally_other & state.unit_alive[ally_ids] & (ally_cheb <= 1)
            unc_med_r = (ally_cheb == 0) if params.enable_exact_zombify_psi_and_blast else (ally_cheb <= 1)
            ally_adj_unc = ally_other & state.unit_unconscious[ally_ids] & (~_carried_m_allies) & unc_med_r
            need_heal = (ch_med[0] > 0) & jnp.any((ally_adj_alive | ally_adj_unc) & (state.unit_wounds[ally_ids] > 0))
            need_wake = (ch_med[1] > 0) & jnp.any(ally_adj_unc)
            need_stim = (ch_med[1] > 0) & jnp.any(ally_adj_alive & (state.unit_stun[ally_ids] >= 8))
            a_lost_hp = jnp.maximum(0, state.unit_max_hp[ally_ids] - state.unit_hp[ally_ids])
            need_pk = (ch_med[2] > 0) & jnp.any(ally_adj_alive & (state.unit_morale[ally_ids] < 60) & (a_lost_hp > mr_all))
            if params.enable_brutal_ai_v9:
                # Xilmi AIModule.cpp:278-282, 322-329: emergency triage when ally faces imminent KO/bleedout (stun+wounds >= hp),
                # plus stimulant for exhausted low-energy allies (<40% max_energy)!
                imminent_die = (ch_med[0] > 0) & jnp.any(ally_adj_alive & (state.unit_wounds[ally_ids] > 0) & ((state.unit_stun[ally_ids] + state.unit_wounds[ally_ids]) >= state.unit_hp[ally_ids]))
                imminent_ko = (ch_med[1] > 0) & jnp.any(ally_adj_alive & (state.unit_stun[ally_ids] > 0) & ((state.unit_stun[ally_ids] + state.unit_wounds[ally_ids]) >= state.unit_hp[ally_ids]))
                need_en_stim = (ch_med[1] > 0) & jnp.asarray(params.enable_stamina, dtype=jnp.bool_) & jnp.any(ally_adj_alive & (state.unit_energy[ally_ids] * 100 < state.unit_max_energy[ally_ids] * 40))
                med_raw = jnp.where(
                    imminent_die | imminent_ko, jnp.float32(82.0),
                    jnp.where(need_heal, jnp.float32(48.0),
                    jnp.where(need_wake, jnp.float32(46.0),
                    jnp.where(need_stim, jnp.float32(38.0),
                    jnp.where(need_pk, jnp.float32(36.0),
                    jnp.where(need_en_stim, jnp.float32(32.0), jnp.float32(-1e5)))))),
                )
            else:
                med_raw = jnp.where(
                    need_heal, jnp.float32(48.0),
                    jnp.where(need_wake, jnp.float32(46.0),
                    jnp.where(need_stim, jnp.float32(38.0),
                    jnp.where(need_pk, jnp.float32(36.0), jnp.float32(-1e5))))
                )
            med_rf_ok = (cur_spotters == 0) | (
                jnp.bool_(params.enable_deep_brutal_ai and params.enable_exact_rf_triggers)
                & (need_heal | (imminent_ko if params.enable_brutal_ai_v9 else jnp.bool_(False)))
            )
            med_sc = jnp.where(mask[a_med] & med_rf_ok, med_raw, jnp.float32(-1e5))
        else:
            ally_adj = state.unit_alive[ally_ids] & (
                jnp.maximum(jnp.abs(state.unit_pos[ally_ids, 0] - pos[0]), jnp.abs(state.unit_pos[ally_ids, 1] - pos[1])) <= 1
            )
            urgent_heal = jnp.any(ally_adj & ((state.unit_wounds[ally_ids] > 0) | (state.unit_hp[ally_ids] < state.unit_max_hp[ally_ids] * 2 // 3)))
            med_sc = jnp.where(mask[a_med] & urgent_heal & (cur_spotters == 0), jnp.float32(46.0), jnp.where(mask[a_med] & (state.unit_wounds[uid] > 0), jnp.float32(42.0), jnp.float32(-1e5)))

        if params.enable_body_part_wounds:
            # Xilmi AIModule.cpp:276-282 (medikit_think): "going to die or pass out unless we do something" when
            # stun + totalFatalWounds >= health -> heal now (bleeding = -1 HP per wound per turn, BattleUnit.cpp:1686).
            adj_bw = (state.unit_alive[ally_ids] | state.unit_unconscious[ally_ids]) & ally_is_own & (ally_ids != uid) & (
                jnp.maximum(jnp.abs(state.unit_pos[ally_ids, 0] - pos[0]), jnp.abs(state.unit_pos[ally_ids, 1] - pos[1])) <= 1
            )
            bleed_out = jnp.any(adj_bw & (state.unit_wounds[ally_ids] > 0) & ((state.unit_stun[ally_ids] + state.unit_wounds[ally_ids]) >= state.unit_hp[ally_ids]))
            med_sc = jnp.where(mask[a_med] & bleed_out, jnp.maximum(med_sc, jnp.float32(82.0)), med_sc)

        a_reload = base + 13 + 4 * n
        low_ammo = (rules.weapon_clip_size[wid] > 0) & (state.unit_ammo[uid] <= 2)
        dry_exposed_ok = jnp.bool_(params.enable_deep_brutal_ai and params.enable_exact_rf_triggers) & (rules.weapon_clip_size[wid] > 0) & (state.unit_ammo[uid] <= 0)
        reload_safe_ok = (cur_spotters == 0) | dry_exposed_ok
        if params.enable_motion_scanner:
            # ScannerView.cpp:57-76: When Team 0 sees no enemies and hasn't scanned yet this turn, use Motion Scanner!
            not_reloading = ~(params.enable_reload & (rules.weapon_clip_size[wid] > 0) & (state.unit_ammo[uid] < rules.weapon_clip_size[wid]) & (state.unit_spare_clips[uid] > 0))
            no_ping_yet = _no_ping_yet
            want_scan = (team == 0) & not_reloading & (~jnp.any(e_vis)) & no_ping_yet & _lse_max_lt_half & (cur_spotters == 0) & (tu >= max_tu // 2)
            reload_sc = jnp.where(
                mask[a_reload] & low_ammo & reload_safe_ok,
                jnp.float32(38.0),
                jnp.where(mask[a_reload] & want_scan, jnp.float32(32.0), jnp.float32(-1e5)),
            )
        else:
            reload_sc = jnp.where(mask[a_reload] & low_ammo & reload_safe_ok, jnp.float32(38.0), jnp.float32(-1e5))

        if params.enable_ground_loot and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None:
            # Xilmi AIModule.cpp:4135, 6828 (getItemPickUpScore): pick up dropped weapon at feet if strictly better than ours!
            my_wpn_sc = item_pickup_score(wid_u_raw, state.unit_ammo[uid], rules, use_exact_power=params.enable_exact_species_abilities)
            ft_wid = state.ground_weapon_id[pos[0], pos[1]]
            ft_ammo = state.ground_weapon_ammo[pos[0], pos[1]]
            ft_sc = item_pickup_score(ft_wid, ft_ammo, rules, use_exact_power=params.enable_exact_species_abilities)
            if params.enable_encumbrance:
                # AIModule.cpp:6828: discount picking up a heavier weapon that pushes carried weight over strength!
                cur_wt = _carried_wt_allies[local_u]
                ft_wid_c = jnp.clip(ft_wid.astype(jnp.int32), 0, rules.weapon_weight.shape[0] - 1)
                cur_wpn_w = jnp.where(has_wpn_u, rules.weapon_weight[wid], jnp.int32(0))
                new_wt = cur_wt - cur_wpn_w + rules.weapon_weight[ft_wid_c]
                u_str_ai = rules.species_strength[state.unit_species[uid]]
                enc_ratio = jnp.minimum(jnp.float32(1.0), u_str_ai.astype(jnp.float32) / jnp.maximum(new_wt.astype(jnp.float32), jnp.float32(1.0)))
                ft_sc = ft_sc * enc_ratio
            want_pickup = (ft_sc > my_wpn_sc) & ((cur_spotters == 0) | (~has_wpn_u)) & (~state.unit_is_large[uid])
            reload_sc = jnp.where(mask[a_reload] & want_pickup, jnp.float32(44.0) + (ft_sc - my_wpn_sc) * 0.1, reload_sc)
        if params.enable_secondary_inventory and state.unit_sec_weapon_id is not None and state.unit_sec_ammo is not None:
            # Xilmi AIModule.cpp:3058, 5068: swap to secondary/sidearm weapon (4 TU) if primary clip is dry without spare clips,
            # OR if secondary weapon deals >= 1.25x higher effective damage against the focus visible enemy (e.g. Laser vs Sectopod)!
            sec_w = state.unit_sec_weapon_id[uid].astype(jnp.int32)
            sec_a = state.unit_sec_ammo[uid].astype(jnp.int32)
            sec_w_c = jnp.clip(sec_w, 0, rules.weapon_power.shape[0] - 1)
            sec_loaded = (sec_w >= 0) & ((rules.weapon_clip_size[sec_w_c] < 0) | (sec_a > 0))
            pri_dry = (~has_wpn_u) | ((rules.weapon_clip_size[wid] > 0) & (state.unit_ammo[uid] <= 0) & (state.unit_spare_clips[uid] <= 0))
            foc_eid = enemy_ids[focus_e_local]
            foc_aid = state.unit_armor_id[foc_eid]
            pri_pow_t = (rules.weapon_power_exact[wid] if params.enable_exact_species_abilities else rules.weapon_power[wid]).astype(jnp.float32) * get_damage_modifier(params, foc_aid, rules.weapon_damage_type[wid])
            sec_pow_t = (rules.weapon_power_exact[sec_w_c] if params.enable_exact_species_abilities else rules.weapon_power[sec_w_c]).astype(jnp.float32) * get_damage_modifier(params, foc_aid, rules.weapon_damage_type[sec_w_c])
            sec_snap_tu = get_action_tu_cost(max_tu, rules.weapon_tu_snap[sec_w_c])
            sw_ex_ai = swap_extra_tu(state, uid, SWAP_WEAPON_TU_COST, params.inventory_ai_teams) if (params.enable_full_inventory and state.unit_inv_slot is not None) else jnp.int32(0)
            # Xilmi AIModule.cpp selectBestWeapon/getActionTUs: switching only pays if the swap AND a snap still fit this turn
            sec_much_better = any_e_vis & (sec_pow_t >= pri_pow_t * 1.25) & (tu >= SWAP_WEAPON_TU_COST + sw_ex_ai + sec_snap_tu)
            want_swap = sec_loaded & (~state.unit_is_large[uid]) & (pri_dry | sec_much_better)
            reload_sc = jnp.where(mask[a_reload] & want_swap, jnp.float32(52.0), reload_sc)

        if params.enable_brutal_ai_v9:
            # P0-2: Mirror env.py:2132-2189 exact priority for slot 13+4N (Pickup > Swap > Reload > Scanner)
            # so AI never picks a_reload expecting reload/swap and accidentally grabs inferior floor junk!
            clip_u_v9 = rules.weapon_clip_size[wid]
            env_will_pick = (
                jnp.bool_(params.enable_ground_loot)
                & (state.ground_weapon_id is not None)
                & (~state.unit_is_large[uid])
                & ((state.ground_weapon_id[pos[0], pos[1]] >= 0) if state.ground_weapon_id is not None else jnp.bool_(False))
                & (tu >= jnp.int32(PICKUP_TU_COST) + (pickup_extra_tu(state, uid) if (params.enable_full_inventory and state.unit_inv_slot is not None) else 0))
            )
            env_do_std_rel = (
                has_wpn_u
                & jnp.asarray(params.enable_reload, dtype=jnp.bool_)
                & (clip_u_v9 > 0)
                & (state.unit_ammo[uid] < clip_u_v9)
                & (state.unit_spare_clips[uid] > 0)
                & (tu >= rules.reload_tu + (reload_extra_tu(state, uid) if (params.enable_full_inventory and state.unit_inv_slot is not None) else 0))
            )
            pri_empty_v9 = (~has_wpn_u) | ((clip_u_v9 > 0) & (state.unit_ammo[uid] <= 0))
            scan_pref_v9 = (
                jnp.bool_(params.enable_motion_scanner)
                & (team == 0)
                & (~pri_empty_v9)
                & (~any_e_vis)
                & _no_ping_yet_v9
            )
            env_will_swap = (
                (~env_will_pick)
                & (~env_do_std_rel)
                & (~scan_pref_v9)
                & jnp.bool_(params.enable_secondary_inventory)
                & (state.unit_sec_weapon_id is not None)
                & (~state.unit_is_large[uid])
                & ((state.unit_sec_weapon_id[uid] >= 0) if state.unit_sec_weapon_id is not None else jnp.bool_(False))
                & (tu >= jnp.int32(SWAP_WEAPON_TU_COST) + (swap_extra_tu(state, uid, SWAP_WEAPON_TU_COST, params.inventory_ai_teams) if (params.enable_full_inventory and state.unit_inv_slot is not None) else 0))
            )
            env_will_rel = (~env_will_pick) & (~env_will_swap) & env_do_std_rel
            env_will_scan = (~env_will_pick) & (~env_will_swap) & (~env_will_rel) & jnp.bool_(params.enable_motion_scanner) & (team == 0) & (~state.unit_is_large[uid]) & (tu >= get_action_tu_cost(max_tu, jnp.int32(MOTION_SCANNER_TU_PCT)))
            pick_sc_v9 = (
                jnp.where(want_pickup, jnp.float32(44.0) + (ft_sc - my_wpn_sc) * 0.1, jnp.float32(-1e5))
                if (params.enable_ground_loot and state.ground_weapon_id is not None and state.ground_weapon_ammo is not None)
                else jnp.float32(-1e5)
            )
            swap_sc_v9 = (
                jnp.where(want_swap, jnp.float32(52.0), jnp.float32(-1e5))
                if (params.enable_secondary_inventory and state.unit_sec_weapon_id is not None and state.unit_sec_ammo is not None)
                else jnp.float32(-1e5)
            )
            rel_sc_v9 = jnp.where(low_ammo & reload_safe_ok, jnp.float32(38.0), jnp.float32(-1e5))
            scan_sc_v9 = (
                jnp.where(want_scan, jnp.float32(32.0), jnp.float32(-1e5))
                if params.enable_motion_scanner
                else jnp.float32(-1e5)
            )
            reload_sc = jnp.where(
                mask[a_reload],
                jnp.where(env_will_pick, pick_sc_v9,
                jnp.where(env_will_swap, swap_sc_v9,
                jnp.where(env_will_rel, rel_sc_v9,
                jnp.where(env_will_scan, scan_sc_v9, jnp.float32(-1e5))))),
                jnp.float32(-1e5),
            )

        # Night Electro-Flare: throw into dark combat zone when enemy is nearby or mid-field is pitch black!
        # AIModule.cpp:5176: skip throwing flare if target zone is already lit (eff_shade <= 9) by personal light or fire!
        a_flare = base + 12 + 4 * n
        fy = jnp.clip(pos[0] + DIR_DY[facing] * 5, 0, h - 1)
        fx = jnp.clip(pos[1] + DIR_DX[facing] * 5, 0, w - 1)
        if params.enable_throw_arc_block:
            f_land = clamp_throw_to_wall(state.terrain, pos, jnp.array([fy, fx], dtype=jnp.int32))
            fy, fx = f_land[0], f_land[1]
            # Don't waste flare bouncing it off a wall right in front of us (< 2 tiles from unit)
            flare_not_wall = jnp.sum((f_land - pos) ** 2) >= 4
        else:
            flare_not_wall = jnp.bool_(True)
        f_eff_shade = (
            eff_shade_map[fy, fx]
            if eff_shade_map is not None
            else (jnp.int32(params.world_shade) - state.light_map[fy, fx].astype(jnp.int32))
        )
        dist_to_goal = dist_map_main[pos[0], pos[1]]
        flare_useful = (jnp.int32(params.world_shade) > 9) & (f_eff_shade > 9) & (dist_to_goal <= 16.0) & flare_not_wall
        flare_sc = jnp.where(mask[a_flare] & flare_useful, jnp.float32(44.0), jnp.float32(-1e5))

        # Defensive Smoke when exposed, low HP, or out of shot TU and stuck in the open!
        a_smoke = base + 11 + 4 * n
        need_smoke = (cur_spotters > 0) & ((hp_frac < 0.65) | (best_shot_sc < 0.0)) & (state.smoke[pos[0], pos[1]] < 6)
        if params.enable_brutal_ai_v9:
            # Xilmi AIModule.cpp:5258 & TileEngine.cpp:1361: use smoke to extinguish fire under own feet,
            # and don't self-smoke if smoke-vulnerable with high stun (would stun-KO self)!
            ext_self_fire = jnp.asarray(params.enable_exact_fire_smoke, dtype=jnp.bool_) & (state.fire[pos[0], pos[1]] > 0) & (fire_fear_scale > 0.0)
            self_stun_risk = (smoke_fear_scale > 0.0) & (state.unit_stun[uid] * 2 >= hp)
            need_smoke = ext_self_fire | (need_smoke & (~self_stun_risk))
        smoke_sc = jnp.where(mask[a_smoke] & need_smoke, jnp.float32(34.0), jnp.float32(-1e5))

        # Tactical Proximity Mine placement (Xilmi AIModule.cpp:5419): place mine 2 tiles ahead toward approaching enemy/doorway!
        a_prox = base + 16 + 4 * n
        if params.enable_mind_probe_and_c4 or params.enable_brutal_ai_v9:
            py_m = jnp.clip(pos[0] + DIR_DY[facing] * 2, 0, h - 1)
            px_m = jnp.clip(pos[1] + DIR_DX[facing] * 2, 0, w - 1)
            p_m_pos = jnp.array([py_m, px_m], dtype=jnp.int32)
            a_near_m = jnp.any(
                state.unit_alive[ally_ids]
                & ally_is_own
                & (ally_ids != uid)
                & (jnp.sum((state.unit_pos[ally_ids] - p_m_pos[None, :]) ** 2, axis=-1) <= 2)
            )
            facing_goal_m = jnp.minimum((direction_from_delta(main_goal[0] - pos[0], main_goal[1] - pos[1]) - facing) % 8, (facing - direction_from_delta(main_goal[0] - pos[0], main_goal[1] - pos[1])) % 8) <= 1
            prox_useful = has_known & (cur_spotters == 0) & (dist_to_goal >= 3.0) & (dist_to_goal <= 9.0) & facing_goal_m & (~a_near_m)
            prox_base = jnp.float32(30.0)
            if params.enable_brutal_ai_v3:
                # OXCE AIModule.cpp:2678-2690: never drop prox mine directly under an enemy's feet; favor doorway/choke offset!
                e_on_tile = jnp.any(e_vis & (e_pos[:, 0] == py_m) & (e_pos[:, 1] == px_m))
                prox_useful = prox_useful & (~e_on_tile)
                adj_door_p = jnp.any((jnp.abs(ys_g - py_m) + jnp.abs(xs_g - px_m) == 1) & (state.door_orig_mask | (state.terrain == TILE_DOOR_CLOSED)))
                prox_base = jnp.where(adj_door_p, jnp.float32(38.0), prox_base)
            prox_sc = jnp.where(mask[a_prox] & prox_useful, prox_base, jnp.float32(-1e5))
        else:
            prox_sc = jnp.float32(-1e5)

        # ---- 6. Movement Evaluation: Two-Phase Peek-Shoot-Retreat + RF Danger Map + Directional Cover + Anti-Cuddle! ----
        # Determine if unit wants to RETREAT to 0-spotter full cover (exposed without a great shot, or low HP, or low TU)
        retreat_hp_thresh = (
            jnp.where(state.unit_rank[uid] >= 3, jnp.float32(0.70), jnp.float32(0.55))
            if (params.enable_officer_morale_and_full_panic and state.unit_rank is not None)
            else jnp.float32(0.55)
        )
        want_retreat = (cur_spotters > 0) & ((best_shot_sc < 12.0) | (hp_frac < retreat_hp_thresh) | (tu < min_attack_tu + 8) | (~is_armed_u))
        if params.enable_brutal_ai_v5:
            # Xilmi AIModule.cpp:4166: Mind-controlled units never retreat for self-preservation!
            want_retreat = want_retreat & (~is_mc_u_v5)
        if params.enable_exact_alien_ai_rules:
            # AIModule.cpp:2019: when aliens are in Turn-20/<=2 omniscient hunter mode & have no direct sight yet,
            # enforce AI_COMBAT advance rather than retreating from unseen enemies!
            want_retreat = want_retreat & (~(alien_cheat_ai & (~jnp.any(e_vis_strict))))
        # Determine if unit is currently hidden (0 spotters) and should look for a PEEK-AND-SHOOT tile!
        peek_standup_tu = jnp.where(kneeling, jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
        can_try_peek = (cur_spotters == 0) & any_e_vis & (min_attack_tu > 0) & (tu >= min_attack_tu + 10 + peek_standup_tu)

        def _eval_move_dir(d):
            a_id = base + d
            ny = jnp.clip(pos[0] + DIR_DY[d], 0, h - 1)
            nx = jnp.clip(pos[1] + DIR_DX[d], 0, w - 1)
            npos = jnp.array([ny, nx], dtype=jnp.int32)
            is_door = params.enable_doors & (state.terrain[ny, nx] == TILE_DOOR_CLOSED)
            climb_tu_ai = (
                jnp.where(
                    jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (~state.unit_is_flying[uid]) & (~is_door)
                    & (state.terrain_elev[ny, nx] > state.terrain_elev[pos[0], pos[1]]),
                    jnp.int32(2),
                    jnp.int32(0),
                )
                if params.enable_brutal_ai_v9
                else jnp.int32(0)
            )
            if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                # Pathfinding.cpp:258-559: ground units pay tile TUWalk (rubble=6 orth / 9 diag); flying units pay flat 4/6!
                ai_orth_tu = jnp.where(
                    state.unit_is_flying[uid],
                    jnp.int32(4),
                    jnp.maximum(jnp.int32(4), state.terrain_tu_cost[ny, nx].astype(jnp.int32)),
                )
                ai_step_tu = jnp.where((d % 2) == 1, (ai_orth_tu * 3) // 2, ai_orth_tu)
                move_tu = jnp.where(is_door, jnp.int32(4), ai_step_tu + climb_tu_ai)
            else:
                move_tu = jnp.where(is_door, jnp.int32(4), jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4)) + climb_tu_ai)
            if ec_ai2 is not None:
                # enable_edge_walls: a closed UFO edge door is opened in place for its 4 TU (UnitWalkBState.cpp:353-366);
                # hinged edge doors / other parts add getTUCost's wall cost (Pathfinding.cpp:405-435)
                e_fd_ai, e_ufo_ai, _, _, _, _ = EW.find_closed_door(state.edge_w, state.edge_n, pos[0], pos[1], d)
                e_ufo_ai = e_fd_ai & e_ufo_ai & (~is_door)
                e_wc_ai = EW.wall_tu_cost(state.edge_w, state.edge_n, pos[0], pos[1], d)
                move_tu = jnp.where(e_ufo_ai, jnp.int32(4), move_tu + jnp.where(is_door, jnp.int32(0), e_wc_ai))
                is_door = is_door | e_ufo_ai
            # UnitWalkBState.cpp:340-348 (0-TU walk turn) & UnitWalkBState.cpp:85-101 (8-TU forced stand-up on move, not door open)
            walk_turn_tu = jnp.int32(0) if params.enable_free_walk_turn else turn_steps(facing, d)
            standup_tu = jnp.where(kneeling & (~is_door), jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
            if params.enable_strafe_and_run and (not params.enable_brutal_ai_v9):
                # Xilmi AIModule.cpp:6767 (wantToRun): account for 0.75x sprint TU when stamina permits
                sprint_ok = (~is_door) & brutal_ai_want_to_run(state, params, uid, want_retreat, dist_to_goal)
                eff_move_tu = jnp.where(sprint_ok, (move_tu * 3) // 4, move_tu)
                cost = walk_turn_tu + eff_move_tu + standup_tu
            else:
                # P0-3: brutal_ai_action emits discrete env.step() moves which ALWAYS charge exact 1.0x walk TU!
                cost = walk_turn_tu + move_tu + standup_tu
            rem_tu = jnp.maximum(0, tu - cost)
            rem_rf = reaction_score(state.unit_reactions[uid], rem_tu, max_tu)

            if ufc_sp9 is not None:
                n_spotters = ufc_sp9[local_u, 1 + d]
                n_rf_danger_raw = (
                    ufc_rf9[local_u, 1 + d]
                    if _ufc_use_rf9
                    else _tile_exposure_and_rf_danger(npos, rem_rf, actor_uid=uid)[1]
                )
            else:
                n_spotters, n_rf_danger_raw = _tile_exposure_and_rf_danger(npos, rem_rf, actor_uid=uid)
            # TileEngine.cpp:2137: opening a door does NOT trigger reaction fire and keeps unit on pos!
            n_rf_danger = jnp.where(is_door, jnp.float32(0.0), n_rf_danger_raw) if params.enable_door_types else n_rf_danger_raw
            if params.enable_exact_mind_control and (params.enable_exact_rf_triggers or params.enable_oxce_rf_overhaul):
                # TileEngine.cpp:840-841: alien-mind-controlled soldier does NOT trigger X-COM reaction fire!
                u_mc_by_aliens = (state.unit_team[uid] != state.unit_orig_team[uid]) & (state.unit_team[uid] == 1)
                n_rf_danger = jnp.where(u_mc_by_aliens, jnp.float32(0.0), n_rf_danger)
            n_cov = ufc_cov9[local_u, 1 + d] if ufc_cov9 is not None else _directional_cover_value(npos)
            cur_d = dist_map_main[pos[0], pos[1]]
            new_d = dist_map_main[ny, nx]
            if params.enable_multi_storey and dist_3d_walk is not None and state.unit_z is not None:
                uz_u = state.unit_z[uid]
                d3_m = jnp.where(state.unit_is_flying[uid], dist_3d_fly, dist_3d_walk)
                cur_d = d3_m[uz_u, pos[0], pos[1]]
                new_d = d3_m[uz_u, ny, nx]
            euc_cur = jnp.sqrt(jnp.maximum(jnp.sum((main_goal - pos) ** 2).astype(jnp.float32), 1e-4))
            euc_new = jnp.sqrt(jnp.maximum(jnp.sum((main_goal - npos) ** 2).astype(jnp.float32), 1e-4))
            # If beyond BFS horizon (>=60), fall back cleanly to Euclidean gradient; otherwise exact BFS progress!
            progress = jnp.where((cur_d < 60.0) & (new_d < 60.0), cur_d - new_d, jnp.where(new_d < 60.0, jnp.float32(2.0), euc_cur - euc_new))
            if params.enable_exact_spotting_memory and state.unit_known_enemy_turns is not None and state.unit_known_enemy_pos is not None:
                # AIModule.cpp:1499: unit with its own active intelligence memory hunts its own remembered enemy tile!
                u_has_mem = (~any_e_vis) & (state.unit_known_enemy_turns[uid] > 0)
                u_mem_p = state.unit_known_enemy_pos[uid].astype(jnp.int32)
                m_cur = jnp.sqrt(jnp.maximum(jnp.sum((u_mem_p - pos) ** 2).astype(jnp.float32), 1e-4))
                m_new = jnp.sqrt(jnp.maximum(jnp.sum((u_mem_p - npos) ** 2).astype(jnp.float32), 1e-4))
                progress = jnp.where(u_has_mem, m_cur - m_new, progress)

            # Anti-cuddle spread (Xilmi cuddleAvoidModifier L3810): avoid standing < 3 (or LoS-gated < 5 in v11) tiles from allies!
            if params.enable_brutal_ai_v11:
                cuddle_pen = _cuddle_v11(npos)
            else:
                a_dists = jnp.sqrt(jnp.sum((state.unit_pos[ally_ids] - npos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                is_other_ally = state.unit_alive[ally_ids] & (ally_ids != uid)
                cuddle_pen = jnp.sum(jnp.where(is_other_ally & (a_dists < 2.6), (2.6 - a_dists) * 6.0, 0.0))

            # Avoid fire, proximity mines, primed live grenades, AND enemy Chryssalid melee range (Xilmi L6306)!
            primed_near = _in_live_nade_grid[ny, nx]
            e_chry_mask = e_vis & ((state.unit_species[enemy_ids] == SPECIES_CHRYSSALID) | (state.unit_species[enemy_ids] == SPECIES_ZOMBIE))
            if params.enable_full_xcom1_roster:
                e_chry_mask = e_chry_mask | (e_vis & ((state.unit_species[enemy_ids] == SPECIES_REAPER) | (state.unit_species[enemy_ids] == SPECIES_SILACOID)))
            e_chry_d = jnp.sqrt(jnp.maximum(jnp.sum((e_pos - npos[None, :]) ** 2, axis=-1).astype(jnp.float32), 0.1))
            if params.enable_deep_brutal_ai:
                e_m_reach_n = jnp.clip((state.unit_max_tu[enemy_ids].astype(jnp.float32) - 15.0) / 5.5, 3.5, 11.0)
                chry_danger = jnp.sum(jnp.where(e_chry_mask & (e_chry_d < e_m_reach_n), (e_m_reach_n - e_chry_d) * 20.0, 0.0))
                n_smk_v = state.smoke[ny, nx].astype(jnp.float32)
                n_smoke_haz = jnp.where((n_smk_v >= 4.0) & (smoke_fear_scale > 0.0), 16.0 * smoke_fear_scale * (n_smk_v / 15.0), 0.0)
                n_cov = n_cov + jnp.where((n_smk_v >= 4.0) & (smoke_fear_scale <= 0.0), jnp.float32(0.55), jnp.float32(0.0))
            else:
                chry_danger = jnp.sum(jnp.where(e_chry_mask & (e_chry_d < 4.5), (4.5 - e_chry_d) * 30.0, 0.0))
                n_smoke_haz = jnp.float32(0.0)
            am_melee_unit = (state.unit_species[uid] == SPECIES_CHRYSSALID) | (state.unit_species[uid] == SPECIES_ZOMBIE)
            if params.enable_full_xcom1_roster:
                am_melee_unit = am_melee_unit | (state.unit_species[uid] == SPECIES_REAPER) | (state.unit_species[uid] == SPECIES_SILACOID)

            if params.enable_brutal_ai_v11 and params.enable_wall_blast_block:
                n_pm_haz = _pm_unshielded_v11(npos, state.unit_is_large[uid])
            elif params.enable_brutal_ai_v9 or params.enable_brutal_ai_v11:
                # P0-1: 1x1 triggers mines in full 3x3 neighborhood (BOTH teams!), strictly FoW-legal!
                n_pm_1x1 = jnp.any((jnp.abs(ys_g - ny) <= 1) & (jnp.abs(xs_g - nx) <= 1) & known_mine_v9)
                n_pm_2x2 = jnp.any(
                    (ys_g >= ny - 1) & (ys_g <= ny + 2) & (xs_g >= nx - 1) & (xs_g <= nx + 2)
                    & known_mine_v9
                )
                n_pm_haz = jnp.where(state.unit_is_large[uid], n_pm_2x2, n_pm_1x1)
            elif params.enable_large_unit_footprint:
                n_pm_1x1 = (state.prox_mine[ny, nx] >= 0) & (state.prox_mine[ny, nx] != team)
                n_pm_2x2 = jnp.any(
                    (ys_g >= ny - 1) & (ys_g <= ny + 2) & (xs_g >= nx - 1) & (xs_g <= nx + 2)
                    & (state.prox_mine >= 0) & (state.prox_mine != team)
                )
                n_pm_haz = jnp.where(state.unit_is_large[uid], n_pm_2x2, n_pm_1x1)
            else:
                n_pm_haz = (state.prox_mine[ny, nx] >= 0) & (state.prox_mine[ny, nx] != team)

            if params.enable_exact_terrain_armor and state.explosive_terrain is not None:
                # TileEngine.cpp:1612: avoid hugging volatile UFO Power Sources / explosive terrain props!
                exp_adj = jnp.any(
                    (jnp.abs(ys_g - ny) <= 1) & (jnp.abs(xs_g - nx) <= 1) & (state.explosive_terrain > 0)
                )
                exp_prop_pen = jnp.where(exp_adj, jnp.float32(14.0), jnp.float32(0.0))
            else:
                exp_prop_pen = jnp.float32(0.0)

            danger_tile_pen = (
                jnp.float32(24.0) * _a_nbr_danger[local_u, d]
                if _a_nbr_danger is not None
                else jnp.float32(0.0)
            )
            hazard_pen = (
                jnp.where(state.fire[ny, nx] > 0, 50.0 * fire_fear_scale, 0.0)
                + jnp.where(pm_vuln_u & n_pm_haz, pm_pen_scale, 0.0)
                + jnp.where(primed_near, 90.0, 0.0)
                + jnp.where(~am_melee_unit, chry_danger, 0.0)
                + exp_prop_pen
                + danger_tile_pen
                + n_smoke_haz
            )

            # Check peek-shot damage potential from npos (only if we can pay move + snap!)
            def _peek_shot_e(le):
                if _peek_los_arr is not None:
                    los_n = _peek_los_arr[local_u, d, le]
                else:
                    # Quick LoS check from npos to enemy le
                    ep = e_pos[le]
                    if params.enable_large_unit_footprint:
                        offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                        etiles = jnp.clip(ep[None, :] + offs, 0, jnp.array([h - 1, w - 1], dtype=jnp.int32))
                        act4 = jnp.array([True, False, False, False], dtype=jnp.bool_) | state.unit_is_large[enemy_ids[le]]
                        d2_4 = jnp.sum((etiles - npos[None, :]) ** 2, axis=-1)
                        bk = jnp.argmin(jnp.where(act4, d2_4, jnp.int32(999999)))
                        ep_u = etiles[bk]
                        d2 = d2_4[bk]
                    else:
                        ep_u = ep
                        d2 = jnp.sum((ep - npos) ** 2)
                    los_n = e_vis[le] & (d2 <= rules.weapon_max_range[wid] ** 2) & fast_has_los(
                        env.geom, t_flat, s_flat, ny * w + nx, ep_u[0] * w + ep_u[1],
                        wall_bits=wall_bits, has_smoke=has_smoke,
                        near_smoke_halving=(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v6 else False),
                        edge_code=ec_ai,
                    )
                sc_snap = _score_shot_at(uid, npos, rem_tu, jnp.bool_(False), le, jnp.int32(MODE_SNAP), allow_blaster=False)
                if params.enable_exact_xcom1_rules_and_cqc or params.enable_brutal_ai_v10:
                    sc_aim = _score_shot_at(
                        uid, npos, rem_tu, jnp.bool_(False), le, jnp.int32(MODE_AIMED),
                        bm_wp_ok=(_bm_wp_ok_move[local_u, d, le] if _bm_wp_ok_move is not None else None),
                    )
                    sc_best_pk = jnp.maximum(sc_snap, sc_aim)
                else:
                    sc_best_pk = sc_snap
                return jnp.where(los_n, sc_best_pk, jnp.float32(0.0))

            peek_dmg = jnp.max(jax.vmap(_peek_shot_e)(jnp.arange(n, dtype=jnp.int32)))
            # Bonus if after peeking & shooting we STILL have enough TU to step back into cover!
            if params.enable_brutal_ai_v6 or params.enable_brutal_ai_v11:
                # Xilmi AIModule.cpp:4328-4349 (_tuCostToReachClosestPositionToBreakLos): exact return-step TU (incl. rubble/climb in v9)!
                if (params.enable_brutal_ai_v9 or params.enable_brutal_ai_v11) and params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                    ret_orth = jnp.where(state.unit_is_flying[uid], jnp.int32(4), jnp.maximum(jnp.int32(4), state.terrain_tu_cost[pos[0], pos[1]].astype(jnp.int32)))
                    ret_step_tu = jnp.where((d % 2) == 1, (ret_orth * 3) // 2, ret_orth)
                else:
                    ret_step_tu = jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4))
                can_peek_and_retreat = (min_attack_tu > 0) & (rem_tu >= min_attack_tu + ret_step_tu) & (peek_dmg > 14.0)
            else:
                ret_step_tu = jnp.int32(5)
                can_peek_and_retreat = (rem_tu >= min_attack_tu + 5) & (peek_dmg > 14.0)

            # Mode 1: RETREAT TO BREAK LOS (strict net reduction in exposure/danger -> zero ping-pong!)
            if params.enable_brutal_ai_v9:
                # Xilmi AIModule.cpp:4089-4158 (discoverThreat): avoid ending turn 1-2 tiles around a corner from a high-TU enemy!
                if ufc_disc7 is not None:
                    n_disc_threat_v9 = ufc_disc7[local_u, 3 + DIR_DY[d], 3 + DIR_DX[d]]
                else:
                    n_disc_threat_v9 = (
                        disc_threat_grid_v9[ny, nx]
                        if disc_threat_grid_v9 is not None
                        else brutal_ai_discover_threat(state.terrain, state.smoke, enemy_reach_tu_v9, npos, edge_code=ec_ai2)
                    )
                disc_delta_v9 = jnp.where(~am_melee_unit, jnp.float32(0.45) * (cur_disc_threat_v9 - n_disc_threat_v9), jnp.float32(0.0))
                # Xilmi AIModule.cpp:4422 (distributed patrol): give patrolling units per-lane vertical spread to fan out!
                lane_y_v9 = ((local_u * h) // jnp.maximum(n, 1)) + (h // jnp.maximum(2 * n, 2))
                patrol_spread_v9 = jnp.where(
                    ~has_known,
                    jnp.float32(0.45) * (jnp.abs(pos[0] - lane_y_v9).astype(jnp.float32) - jnp.abs(ny - lane_y_v9).astype(jnp.float32)),
                    jnp.float32(0.0),
                )
            else:
                disc_delta_v9 = jnp.float32(0.0)
                patrol_spread_v9 = jnp.float32(0.0)
            retreat_sc = (
                jnp.where(n_spotters < cur_spotters, 65.0 * (cur_spotters - n_spotters).astype(jnp.float32), -20.0)
                + 14.0 * (n_cov - cur_cov)
                + 1.8 * (cur_rf_danger - n_rf_danger)
                + disc_delta_v9
                + (cur_cuddle - cuddle_pen)
                + (cur_hazard - hazard_pen)
            )

            # Mode 2: PEEK-SHOOT-RETREAT from hidden cover
            peek_sc = (
                jnp.where(can_peek_and_retreat, 24.0 + 0.65 * peek_dmg, -20.0)
                + 8.0 * (n_cov - cur_cov)
                - 1.6 * n_rf_danger
                - cuddle_pen
                - hazard_pen
            )

            # Mode 3: TACTICAL ADVANCE / FLANK (strict potential-difference net gain -> 2-tile oscillation mathematically impossible!)
            rf_reserve_ok = (rem_tu >= min_attack_tu + 2) | (cur_d > 14.0) | am_melee_unit
            door_bonus = jnp.where(is_door & (progress > 0.2) & (rem_tu >= min_attack_tu + 4), 16.0, jnp.where(is_door, -8.0, 0.0))
            e_behind_door = jnp.bool_(False)
            if params.enable_brutal_ai_v8:
                # Xilmi AIModule.cpp:3906-3931 (specialDoorCase): when a known enemy sits directly behind/next to a
                # closed door (Chebyshev <= 2 to door tile), aggressively breach the door when we have post-open attack TU!
                e_behind_door = has_known & (jnp.maximum(jnp.abs(main_goal[0] - ny), jnp.abs(main_goal[1] - nx)) <= 2)
                breach_tu_ok = (rem_tu >= min_attack_tu + 4) | (am_melee_unit & (rem_tu >= 15))
                door_bonus = jnp.where(is_door & e_behind_door & breach_tu_ok, jnp.float32(28.0), door_bonus)
            standup_pen = jnp.where(kneeling & (~is_door) & (cur_hazard <= 0.0), jnp.float32(-10.0), jnp.float32(0.0)) if params.enable_kneel_standup else jnp.float32(0.0)
            if params.enable_species_energy_rec:
                sp_u = state.unit_species[uid]
                en_rec_u = jnp.where(sp_u == SPECIES_SOLDIER, max_tu // 3, rules.species_energy_rec[sp_u])
                eu_cost = jnp.where(is_door, jnp.int32(0), move_tu // 2)
                low_en_pen = jnp.where(
                    jnp.asarray(params.enable_stamina, dtype=jnp.bool_) & (state.unit_energy[uid] - eu_cost < 8) & (en_rec_u <= 25) & (~am_melee_unit),
                    jnp.float32(-4.0),
                    jnp.float32(0.0),
                )
            else:
                low_en_pen = jnp.float32(0.0)
            loot_bonus = jnp.float32(0.0)
            if _gw_sc_grid is not None:
                # Xilmi AIModule.cpp:4144-4150: move onto safe adjacent tile holding a strictly better dropped weapon!
                my_wsc_m = item_pickup_score(wid, state.unit_ammo[uid], rules, use_exact_power=params.enable_exact_species_abilities)
                nt_wsc_m = _gw_sc_grid[ny, nx]
                loot_bonus = jnp.where((~state.unit_is_large[uid]) & (n_spotters == 0) & (nt_wsc_m > my_wsc_m), jnp.float32(18.0), jnp.float32(0.0))
            deep_pull_bonus = jnp.float32(0.0)
            if params.enable_deep_brutal_ai:
                # Active Medic Pursuit (AIModule.cpp:214-423): walk toward bleeding/unconscious teammate
                d_med_cur = jnp.sqrt(jnp.maximum(jnp.sum((med_tgt_pos - pos) ** 2).astype(jnp.float32), 1e-4))
                d_med_new = jnp.sqrt(jnp.maximum(jnp.sum((med_tgt_pos - npos) ** 2).astype(jnp.float32), 1e-4))
                med_pull = jnp.where(has_med_target & (n_spotters == 0), jnp.float32(16.0) * (d_med_cur - d_med_new), jnp.float32(0.0))
                # Unarmed Multi-Tile Loot Pursuit (AIModule.cpp:6315, 6815): walk toward nearest loaded ground weapon!
                d_lt_cur = jnp.sqrt(jnp.maximum(jnp.sum((loot_goal_pos - pos) ** 2).astype(jnp.float32), 1e-4))
                d_lt_new = jnp.sqrt(jnp.maximum(jnp.sum((loot_goal_pos - npos) ** 2).astype(jnp.float32), 1e-4))
                loot_pull = jnp.where(has_loot_goal & (n_spotters == 0), jnp.float32(22.0) * (d_lt_cur - d_lt_new), jnp.float32(0.0))
                # Live Grenade Escape Override (AIModule.cpp:6724 grenadeRiddingUrgency): top priority to leave ticking blast!
                gren_esc = jnp.where(cur_primed_near & (~primed_near), jnp.float32(350.0), jnp.float32(0.0))
                deep_pull_bonus = med_pull + loot_pull + gren_esc
            if params.enable_spot_stop_before_rf:
                # OpenXcom UnitWalkBState.cpp:209-229: first-contact scouting into unexplored tiles stops before RF!
                scout_bonus = jnp.where(
                    (~any_e_vis) & (cur_spotters == 0) & (~state.explored[team, ny, nx]) & (rem_tu >= snap_tu + 4),
                    jnp.float32(4.0),
                    jnp.float32(0.0),
                )
            else:
                scout_bonus = jnp.float32(0.0)
            if params.enable_brutal_ai_v3:
                # Xilmi AIModule.cpp:4602-4680 (brutalSelectSpottedUnitForSniper):
                # High-accuracy snipers already in solid cover with a live shot hold their sniper nest instead of rushing into open ground!
                sniper_hold_pen = jnp.where(
                    (~am_melee_unit) & (state.unit_firing[uid] >= 55) & (cur_cov >= 0.45) & (best_shot_sc > 10.0) & (n_cov < cur_cov),
                    jnp.float32(-10.0),
                    jnp.float32(0.0),
                )
            else:
                sniper_hold_pen = jnp.float32(0.0)
            flank_delta = (_flank_val(npos) - cur_flank_v) if params.enable_brutal_ai_v4 else jnp.float32(0.0)
            if params.enable_brutal_ai_v5 or params.enable_brutal_ai_v10:
                # Xilmi AIModule.cpp:4192-4204, 6800-6813 (getCorpseTiles): avoid tiles with direct LoS to death sites!
                corpse_los_delta = jnp.where(
                    (~is_mc_u_v5) & (~am_melee_unit),
                    jnp.float32(6.5) * (cur_corpse_los - _corpse_los_count(npos)),
                    jnp.float32(0.0),
                )
                # Xilmi AIModule.cpp:4166-4172, 4218-4220: MC'd enemy soldiers SEEK hazards/fire & LEAVE Skyranger evac zone!
                n_in_evac_v5 = (
                    state.evac_zone_mask[ny, nx]
                    if (params.enable_mission_objectives and state.evac_zone_mask is not None)
                    else jnp.bool_(False)
                )
                mc_evac_sab = jnp.where(
                    is_mc_u_v5 & (state.unit_orig_team[uid] == 0),
                    jnp.where(cur_in_evac_v5 & (~n_in_evac_v5), jnp.float32(28.0), jnp.where(n_in_evac_v5, jnp.float32(-30.0), jnp.float32(0.0))),
                    jnp.float32(0.0),
                )
                haz_delta_v5 = jnp.where(is_mc_u_v5, jnp.float32(0.6) * (hazard_pen - cur_hazard), cur_hazard - hazard_pen)
            else:
                corpse_los_delta = jnp.float32(0.0)
                mc_evac_sab = jnp.float32(0.0)
                haz_delta_v5 = cur_hazard - hazard_pen
            if params.enable_brutal_ai_v6 or params.enable_brutal_ai_v11:
                # Xilmi AIModule.cpp:4360-4407, 6894 (peekPreserveScore = scoutNorm * tuNorm):
                # When no enemies are spotted, reward moves revealing new unexplored FoW tiles while preserving RF TUs!
                pp_sc_v6 = jnp.where(
                    (~any_e_vis) & (cur_spotters == 0) & (~is_door),
                    jnp.float32(6.0) * brutal_ai_peek_preserve_score(state, npos, d, rem_tu, max_tu, team),
                    jnp.float32(0.0),
                )
                if params.enable_brutal_ai_v11:
                    # Xilmi AIModule.cpp:3374-3386, 4360-4428 (bestFriendReachable):
                    # Closest / highest-TU scout claims the lane; further allies yield instead of crowding the same FoW corner!
                    is_best_scout_v11 = rem_tu.astype(jnp.float32) >= (friend_reach_tu_v11[ny, nx] - jnp.float32(2.0))
                    pp_sc_v6 = jnp.where(is_best_scout_v11, pp_sc_v6, pp_sc_v6 * jnp.float32(0.25))
                # Xilmi AIModule.cpp:6383-6431 (IsEnemyExposedEnough): when enemy hides in smoke and we are in clear air,
                # hold patience instead of charging blindly into the smoke cloud!
                e_in_smk_v6 = any_e_vis & (state.smoke[focus_e_pos[0], focus_e_pos[1]] > 0) & (state.smoke[pos[0], pos[1]] == 0)
                prog_w_v6 = jnp.where(am_melee_unit, jnp.float32(26.0), jnp.where(e_in_smk_v6, jnp.float32(6.0), jnp.float32(12.0)))
            else:
                pp_sc_v6 = jnp.float32(0.0)
                prog_w_v6 = jnp.where(am_melee_unit, jnp.float32(26.0), jnp.float32(12.0))
            if params.enable_brutal_ai_v11:
                # Xilmi AIModule.cpp:4770-4800 (stop-before-LoS encirclement staging):
                # When advancing from cover without enough TU to shoot AND return to cover, stage behind the corner
                # instead of stepping into enemy LoS to end turn exposed!
                encircle_pen_v11 = jnp.where(
                    (~want_retreat)
                    & has_known
                    & (~am_melee_unit)
                    & (state.unit_team[uid] == state.unit_orig_team[uid])
                    & (~cur_primed_near)
                    & (~is_door)
                    & (cur_spotters == 0)
                    & (n_spotters > 0)
                    & (rem_tu < (min_attack_tu + ret_step_tu)),
                    jnp.float32(-28.0),
                    jnp.float32(0.0),
                )
            else:
                encircle_pen_v11 = jnp.float32(0.0)
            cohesion_delta_v7 = (
                jnp.where((~am_melee_unit) & (~state.unit_mind_controlled[uid]), _cohesion_val(npos) - cur_cohesion_v7, jnp.float32(0.0))
                if params.enable_brutal_ai_v7
                else jnp.float32(0.0)
            )
            if params.enable_oxce_rf_threshold_and_killer_reveal:
                # BattlescapeGame.cpp:717-720 (FoW-legal): if Team 0 unit took fire or scored a kill this turn,
                # reward stepping off its exposed firing tile into 0-spotter cover without reading Team 1's FoW!
                if params.enable_brutal_ai_v9:
                    cur_revealed_k = (team == 0) & (state.unit_got_hit[uid] | ((tu < max_tu) & (state.stats.kills[0] > 0)))
                    reposition_k_bonus = jnp.where(cur_revealed_k & (n_spotters == 0) & (n_cov >= cur_cov), jnp.float32(5.0), jnp.float32(0.0))
                else:
                    cur_revealed_k = (team == 0) & _lse1_rev_map[pos[0], pos[1]]
                    n_revealed_k = (team == 0) & _lse1_rev_map[ny, nx]
                    reposition_k_bonus = jnp.where(cur_revealed_k & (~n_revealed_k) & (n_spotters == 0), jnp.float32(7.0), jnp.float32(0.0))
            else:
                reposition_k_bonus = jnp.float32(0.0)
            adv_sc = (
                prog_w_v6 * progress
                + jnp.where(am_melee_unit, 3.0, 9.0) * (n_cov - cur_cov)
                + jnp.where(am_melee_unit, 0.5, 1.5) * (cur_rf_danger - n_rf_danger)
                + jnp.where(am_melee_unit, 1.0, 5.0) * (cur_spotters - n_spotters).astype(jnp.float32)
                + door_bonus
                + loot_bonus
                + deep_pull_bonus
                + scout_bonus
                + pp_sc_v6
                + sniper_hold_pen
                + flank_delta
                + corpse_los_delta
                + mc_evac_sab
                + standup_pen
                + low_en_pen
                + (cur_cuddle - cuddle_pen)
                + cohesion_delta_v7
                + reposition_k_bonus
                + haz_delta_v5
                + disc_delta_v9
                + patrol_spread_v9
                + encircle_pen_v11
                + jnp.where(rf_reserve_ok, 0.0, -14.0)
            )
            if params.enable_deep_brutal_ai:
                retreat_sc = retreat_sc + jnp.where(cur_primed_near & (~primed_near), jnp.float32(350.0), jnp.float32(0.0))

            move_sc = jnp.where(
                want_retreat,
                retreat_sc,
                jnp.where(can_try_peek & can_peek_and_retreat, jnp.maximum(peek_sc, adv_sc), adv_sc),
            )
            # Don't move if standing in strong cover already and progress is negative unless retreating!
            door_allowed = (
                (~is_door) | (progress > 0.0) | want_retreat | e_behind_door
                if params.enable_brutal_ai_v9
                else ((~is_door) | (progress > 0.0))
            )
            return jnp.where(mask[a_id] & door_allowed, move_sc, jnp.float32(-1e5))

        move_scores = jax.vmap(_eval_move_dir)(jnp.arange(8, dtype=jnp.int32))
        if params.enable_brutal_ai_v10 or params.enable_brutal_ai_v11:
            # Xilmi AIModule.cpp:3750-3989, 4089-4158, 4328-4349, 4429-4449:
            # 7x7 bounded 3-step Bellman-Ford local lookahead for:
            #   (a) v10/v11 multi-step cover search (with strict lexicographic greatCover > goodCover tiers in v11!), AND
            #   (b) v11 multi-step offensive firing-point & peek-shoot-hide search when hidden & no immediate shot!
            def _adj_spots(d_chk):
                ay = jnp.clip(pos[0] + DIR_DY[d_chk], 0, h - 1)
                ax = jnp.clip(pos[1] + DIR_DX[d_chk], 0, w - 1)
                a_sp = sp7[3 + DIR_DY[d_chk], 3 + DIR_DX[d_chk]]
                return jnp.where(mask[base + d_chk] & (state.terrain[ay, ax] == TILE_OPEN), a_sp, jnp.int32(99))
            min_adj_sp_v10 = jnp.min(jax.vmap(_adj_spots)(jnp.arange(8, dtype=jnp.int32)))
            g7 = state.unit_grid[cy7, cx7]
            # FoW-legal occupancy: only block on visible units or own team units (never leak unseen enemies!)
            g7_c = jnp.maximum(jnp.int32(0), g7.astype(jnp.int32))
            g7_known_blk = (g7 >= 0) & (g7 != uid.astype(jnp.int8)) & (vis_team[cy7, cx7] | (state.unit_team[g7_c] == team))
            fire7_blk = (state.fire[cy7, cx7] > 0) & (fire_fear_scale > 0.0)
            walk7 = inb7 & (state.terrain[cy7, cx7] == TILE_OPEN) & (~g7_known_blk) & (~fire7_blk)
            stand_v10 = jnp.where(kneeling, jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
            avail_tu_v10 = jnp.maximum(jnp.int32(0), tu - stand_v10)
            if ufc_cost7 is not None:
                cost7 = ufc_cost7[local_u]
                fdir7 = ufc_fdir7[local_u]
            else:
                cost7 = jnp.asarray(_COST7_INIT_NP)
                fdir7 = jnp.full((7, 7), jnp.int32(-1), dtype=jnp.int32)
                def _bf7_iter(it_bf, carry_bf):
                    c_cur, fd_cur = carry_bf
                    def _relax_cell(r, c):
                        best_c = c_cur[r, c]
                        best_fd = fd_cur[r, c]
                        def _try_d(d_i, acc_d):
                            bc, bfd = acc_d
                            pr = r - DIR_DY[d_i]
                            pc = c - DIR_DX[d_i]
                            valid_p = (pr >= 0) & (pr < 7) & (pc >= 0) & (pc < 7)
                            pr_c = jnp.clip(pr, 0, 6)
                            pc_c = jnp.clip(pc, 0, 6)
                            if params.enable_diag_clip:
                                gy_p, gx_p = cy7[pr_c, pc_c], cx7[pr_c, pc_c]
                                gy_n, gx_n = cy7[r, c], cx7[r, c]
                                cc1 = (state.terrain[gy_p, gx_n] == TILE_FULL_WALL) | (state.terrain[gy_p, gx_n] == TILE_DOOR_CLOSED)
                                cc2 = (state.terrain[gy_n, gx_p] == TILE_FULL_WALL) | (state.terrain[gy_n, gx_p] == TILE_DOOR_CLOSED)
                                d_ok = ((d_i % 2) == 0) | (~(cc1 | cc2))
                            else:
                                d_ok = jnp.bool_(True)
                            if ec_ai2 is not None:
                                # Pathfinding::isBlocked edge parts + getTUCost wall cost (Pathfinding.cpp:405-435, 747-817)
                                e_py7, e_px7 = cy7[pr_c, pc_c], cx7[pr_c, pc_c]
                                d_ok = d_ok & (~EW.move_blocked(ec_ai2, e_py7, e_px7, d_i))
                                e_wc7 = EW.wall_tu_cost(state.edge_w, state.edge_n, e_py7, e_px7, d_i)
                            else:
                                e_wc7 = jnp.int32(0)
                            if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                                t_o7 = jnp.where(state.unit_is_flying[uid], jnp.int32(4), jnp.maximum(jnp.int32(4), state.terrain_tu_cost[cy7[r, c], cx7[r, c]].astype(jnp.int32)))
                                st_tu = jnp.where((d_i % 2) == 1, (t_o7 * 3) // 2, t_o7)
                            else:
                                st_tu = jnp.where((d_i % 2) == 1, jnp.int32(6), jnp.int32(4))
                            cand_c = jnp.where(valid_p & walk7[r, c] & d_ok, c_cur[pr_c, pc_c] + st_tu + e_wc7, jnp.int32(999))
                            cand_fd = jnp.where((pr_c == 3) & (pc_c == 3), d_i, fd_cur[pr_c, pc_c])
                            imp = cand_c < bc
                            return jnp.where(imp, cand_c, bc), jnp.where(imp, cand_fd, bfd)
                        return jax.lax.fori_loop(0, 8, _try_d, (best_c, best_fd))
                    rr7 = jnp.arange(7, dtype=jnp.int32)
                    c_next, fd_next = jax.vmap(lambda r: jax.vmap(lambda c: _relax_cell(r, c))(rr7))(rr7)
                    return c_next, fd_next
                cost7, fdir7 = jax.lax.fori_loop(0, 3, _bf7_iter, (cost7, fdir7))
            is_cov_goal7 = walk7 & (sp7 == 0) & (cost7 > 0) & (cost7 <= avail_tu_v10) & (fdir7 >= 0) & (state.fire[cy7, cx7] == 0)
            d_arange8 = jnp.arange(8, dtype=jnp.int32)
            if params.enable_brutal_ai_v11:
                # Xilmi AIModule.cpp:4089-4158, 4429-4449 (greatCover > goodCover lexicographic cover tiers):
                # Prefer greatCover (sp==0, discoverThreat==0, not adjacent to door) closest to main_goal
                # strictly over goodCover (sp==0, discoverThreat>0 or doorway-adjacent)!
                adj_door7 = adj_door_grid[cy7, cx7]
                if ufc_disc7 is not None:
                    disc7 = ufc_disc7[local_u]
                else:
                    disc7 = (
                        disc_threat_grid_v9[cy7, cx7]
                        if disc_threat_grid_v9 is not None
                        else jax.vmap(
                            lambda idx49: brutal_ai_discover_threat(
                                state.terrain, state.smoke, enemy_reach_tu_v9,
                                jnp.array([flat_y7[idx49], flat_x7[idx49]], dtype=jnp.int32), edge_code=ec_ai2,
                            )
                        )(jnp.arange(49, dtype=jnp.int32)).reshape(7, 7)
                    )
                is_great_cov7 = is_cov_goal7 & (disc7 <= jnp.float32(0.0)) & (~adj_door7)
                is_good_cov7 = is_cov_goal7 & (~is_great_cov7)
                d_goal7 = jnp.minimum(dist_map_main[cy7, cx7], jnp.float32(60.0))
                cov_rank7 = jnp.where(
                    is_great_cov7,
                    d_goal7 + jnp.float32(0.25) * cost7.astype(jnp.float32),
                    jnp.where(
                        is_good_cov7,
                        jnp.float32(1000.0) + jnp.float32(15.0) * disc7 + d_goal7 + jnp.float32(0.25) * cost7.astype(jnp.float32),
                        jnp.float32(1e6),
                    ),
                )
                # Trigger v11 cover override when retreating and either no 1-step tile breaks LoS OR a reachable greatCover beats a corner-exposed 1-step goodCover!
                adj_r7 = 3 + DIR_DY
                adj_c7 = 3 + DIR_DX
                has_adj_great_v11 = jnp.any(is_great_cov7[adj_r7, adj_c7] & mask[base + d_arange8])
                need_multistep_cov = want_retreat & (~state.unit_is_large[uid]) & ((min_adj_sp_v10 > 0) | ((~has_adj_great_v11) & jnp.any(is_great_cov7)))
                has_ms_cov = need_multistep_cov & jnp.any(is_cov_goal7)
                goal7_flat = jnp.argmin(cov_rank7.reshape(-1))
                best_fdir_v10 = fdir7.reshape(-1)[goal7_flat]
                move_scores = jnp.where(
                    has_ms_cov & (d_arange8 == best_fdir_v10) & mask[base + d_arange8],
                    jnp.maximum(move_scores + jnp.float32(60.0), jnp.float32(55.0)),
                    move_scores,
                )

                # Xilmi AIModule.cpp:3750-3989, 4328-4349 (multi-step 7x7 offensive firing-point & peek-shoot-hide search):
                # When currently hidden (cur_spotters==0) with visible enemies but no immediate shot, find the best
                # 1..3-step reachable firing tile in the 7x7 patch that reserves 6 TU to step back into 0-spotter cover!
                need_ms_atk_v11 = (
                    (~want_retreat)
                    & (cur_spotters == 0)
                    & any_e_vis
                    & (best_shot_sc < jnp.float32(14.0))
                    & (~am_melee_cur)
                    & (~state.unit_is_large[uid])
                    & has_wpn_u
                    & (min_attack_tu > 0)
                    & (~cur_primed_near)
                    & (wid != WEAPON_BLASTER_LAUNCHER)
                    & (wid != WEAPON_HWP_FUSION)
                )
                if ufc_best_atk7_sc is not None:
                    best_atk7_sc = ufc_best_atk7_sc[local_u]
                    best_atk_fdir = ufc_best_atk_fdir[local_u]
                else:
                    cov_cell7 = walk7 & (sp7 == 0) & (state.fire[cy7, cx7] == 0)
                    cov_pad7 = jnp.pad(cov_cell7, 1, mode="constant", constant_values=False)
                    has_adj_cov7 = (
                        cov_pad7[:-2, :-2] | cov_pad7[:-2, 1:-1] | cov_pad7[:-2, 2:]
                        | cov_pad7[1:-1, :-2] | cov_pad7[1:-1, 2:]
                        | cov_pad7[2:, :-2] | cov_pad7[2:, 1:-1] | cov_pad7[2:, 2:]
                    )
                    rem_tu7 = jnp.maximum(jnp.int32(0), avail_tu_v10 - cost7)
                    hide_ok7 = has_adj_cov7 & (rem_tu7 >= (min_attack_tu + jnp.int32(6)))
                    fire_tu7 = jnp.where(hide_ok7, rem_tu7 - jnp.int32(6), rem_tu7)
                    atk_cand7 = walk7 & (cost7 > 0) & (cost7 + min_attack_tu <= avail_tu_v10) & (fdir7 >= 0) & (state.fire[cy7, cx7] == 0)
                    # Fast pure-arithmetic multi-mode firing-point scorer over the 49 cells
                    m_sn_acc, m_sn_tu_p, m_sn_pel = get_weapon_mode_stats(params, wid, jnp.int32(MODE_SNAP))
                    m_ai_acc, m_ai_tu_p, m_ai_pel = get_weapon_mode_stats(params, wid, jnp.int32(MODE_AIMED))
                    m_au_acc, m_au_tu_p, m_au_pel = get_weapon_mode_stats(params, wid, jnp.int32(MODE_AUTO))
                    tc_sn7 = get_action_tu_cost(max_tu, m_sn_tu_p)
                    tc_ai7 = get_action_tu_cost(max_tu, m_ai_tu_p)
                    tc_au7 = get_action_tu_cost(max_tu, m_au_tu_p)
                    wp_v11 = (rules.weapon_power_exact[wid] if params.enable_exact_species_abilities else rules.weapon_power[wid]).astype(jnp.float32)
                    wdt_v11 = rules.weapon_damage_type[wid]
                    wmax_r2_v11 = rules.weapon_max_range[wid] ** 2
                    clip_u_v11 = rules.weapon_clip_size[wid]
                    ammo_u_v11 = state.unit_ammo[uid]
                    has_ammo_1 = (clip_u_v11 < 0) | (ammo_u_v11 >= 1)
                    has_ammo_3 = (clip_u_v11 < 0) | (ammo_u_v11 >= 3)
                    e_dmod_v11 = jax.vmap(lambda aid: get_damage_modifier(params, aid, wdt_v11))(state.unit_armor_id[enemy_ids])
                    e_hp_v11 = state.unit_hp[enemy_ids].astype(jnp.float32)
                    e_f_v11 = state.unit_facing[enemy_ids]
                    e_arm_v11 = state.unit_armor[enemy_ids]
                    e_kn_v11 = state.unit_kneeling[enemy_ids]
                    flat_cand7 = atk_cand7.reshape(-1)
                    flat_ftu7 = fire_tu7.reshape(-1)
                    flat_hok7 = hide_ok7.reshape(-1)
                    flat_c7 = cost7.reshape(-1)

                    _fw_v11 = firing_wounds(
                        params,
                        state.unit_body_wounds[uid] if state.unit_body_wounds is not None else None,
                        state.unit_wounds[uid],
                        rules.weapon_two_handed[jnp.maximum(jnp.int32(0), state.unit_weapon_id[uid])],
                    )
                    _ea_sn7 = get_firing_accuracy(state.unit_firing[uid], m_sn_acc, jnp.bool_(False), hp, max_hp, _fw_v11)
                    _ea_ai7 = get_firing_accuracy(state.unit_firing[uid], m_ai_acc, jnp.bool_(False), hp, max_hp, _fw_v11)
                    _ea_au7 = get_firing_accuracy(state.unit_firing[uid], m_au_acc, jnp.bool_(False), hp, max_hp, _fw_v11)

                    def _score_atk_cell7(idx49):
                        cpos = jnp.array([flat_y7[idx49], flat_x7[idx49]], dtype=jnp.int32)
                        cflat = cpos[0] * w + cpos[1]
                        ftu = flat_ftu7[idx49]

                        def _cell_vs_e(le):
                            ep = e_pos[le]
                            d2 = jnp.sum((ep - cpos) ** 2)
                            if _atk_los_map is not None:
                                los_c = e_vis_strict[le] & (d2 <= wmax_r2_v11) & _atk_los_map[cpos[0], cpos[1], le]
                            else:
                                los_c = e_vis_strict[le] & (d2 <= wmax_r2_v11) & fast_has_los(
                                    env.geom, t_flat, s_flat, cflat, ep[0] * w + ep[1],
                                    wall_bits=wall_bits, has_smoke=has_smoke,
                                    near_smoke_halving=(params.enable_oxce_vision_and_flammability if params.enable_brutal_ai_v6 else False),
                                    edge_code=ec_ai,
                                )
                            in_cov_c = _hcb_e(state.terrain, cpos, ep)
                            s_arm_c = _approx_hit_side_armor(cpos, ep, e_f_v11[le], e_arm_v11[le])
                            epow_c = wp_v11 * e_dmod_v11[le]
                            td_c = jnp.maximum(jnp.float32(0.0), 2.0 * epow_c - s_arm_c)
                            ex_hit_c = (td_c * td_c) / jnp.maximum(4.0 * epow_c, jnp.float32(1.0))

                            def _m_sc(m_id, ea_base, m_tc, m_pel, ammo_ok):
                                ea_c = apply_oxce_range_dropoff(ea_base, cpos, ep, m_id) if params.enable_oxce_accuracy_dropoff else ea_base
                                ph_c = compute_hit_probability(ea_c, cpos, ep, e_kn_v11[le], in_cov_c)
                                dpe_c = ph_c * ex_hit_c * m_pel.astype(jnp.float32)
                                dp_c = brutal_ai_damage_potential(dpe_c, ftu, m_tc, e_hp_v11[le])
                                ok_m = ammo_ok & (m_tc > 0) & (ftu >= m_tc)
                                return jnp.where(ok_m, dp_c, jnp.float32(0.0))

                            sc3 = jnp.maximum(
                                _m_sc(jnp.int32(MODE_SNAP), _ea_sn7, tc_sn7, m_sn_pel, has_ammo_1),
                                jnp.maximum(
                                    _m_sc(jnp.int32(MODE_AIMED), _ea_ai7, tc_ai7, m_ai_pel, has_ammo_1),
                                    _m_sc(jnp.int32(MODE_AUTO), _ea_au7, tc_au7, m_au_pel, has_ammo_3),
                                ),
                            )
                            return jnp.where(los_c, sc3, jnp.float32(0.0))

                        best_e_dp = jnp.max(jax.vmap(_cell_vs_e)(jnp.arange(n, dtype=jnp.int32)))
                        hide_mult = jnp.where(flat_hok7[idx49], jnp.float32(1.0), jnp.float32(0.35))
                        val = best_e_dp * hide_mult - jnp.float32(0.5) * flat_c7[idx49].astype(jnp.float32)
                        return jnp.where(flat_cand7[idx49] & (best_e_dp > jnp.float32(14.0)), val, jnp.float32(-1e5))

                    atk_scs7 = jax.vmap(_score_atk_cell7)(jnp.arange(49, dtype=jnp.int32))
                    best_atk7_i = jnp.argmax(atk_scs7)
                    best_atk7_sc = atk_scs7[best_atk7_i]
                    best_atk_fdir = fdir7.reshape(-1)[best_atk7_i]
                has_ms_atk = need_ms_atk_v11 & (best_atk7_sc > jnp.float32(8.0)) & (best_atk_fdir >= 0)
                move_scores = jnp.where(
                    has_ms_atk & (d_arange8 == best_atk_fdir) & mask[base + d_arange8],
                    jnp.maximum(move_scores + jnp.float32(50.0), jnp.float32(48.0)),
                    move_scores,
                )
            else:
                need_multistep_cov = want_retreat & (min_adj_sp_v10 > 0) & (~state.unit_is_large[uid])
                has_ms_cov = need_multistep_cov & jnp.any(is_cov_goal7)
                goal7_flat = jnp.argmin(jnp.where(is_cov_goal7, cost7, jnp.int32(9999)).reshape(-1))
                best_fdir_v10 = fdir7.reshape(-1)[goal7_flat]
                move_scores = jnp.where(
                    has_ms_cov & (d_arange8 == best_fdir_v10) & mask[base + d_arange8],
                    jnp.maximum(move_scores + jnp.float32(60.0), jnp.float32(55.0)),
                    move_scores,
                )
        best_mv_d = jnp.argmax(move_scores)
        best_mv_sc = move_scores[best_mv_d]
        best_mv_act = base + best_mv_d

        # ---- 7. Turn to Face Known Threat for Overwatch (only if in cover with RF TU & facing away!) ----
        goal_dir = direction_from_delta(main_goal[0] - pos[0], main_goal[1] - pos[1])
        if params.enable_brutal_ai_v9:
            # Xilmi AIModule.cpp:4566-4591 (closestToGoTowards): when a wall blocks LoS to main_goal, face along
            # the open BFS corridor gradient toward the approaching enemy instead of staring at a solid wall!
            has_los_goal = fast_has_los(
                env.geom, t_flat, s_flat, pos[0] * w + pos[1], main_goal[0] * w + main_goal[1],
                wall_bits=wall_bits, has_smoke=has_smoke,
                edge_code=ec_ai,
            )
            ny_g8 = jnp.clip(pos[0] + DIR_DY, 0, h - 1)
            nx_g8 = jnp.clip(pos[1] + DIR_DX, 0, w - 1)
            inb_g8 = (pos[0] + DIR_DY >= 0) & (pos[0] + DIR_DY < h) & (pos[1] + DIR_DX >= 0) & (pos[1] + DIR_DX < w)
            d_g8 = jnp.where(inb_g8 & (state.terrain[ny_g8, nx_g8] != TILE_FULL_WALL), dist_map_main[ny_g8, nx_g8], jnp.float32(999.0))
            bfs_grad_dir = jnp.argmin(d_g8).astype(jnp.int32)
            goal_dir = jnp.where((~has_los_goal) & (jnp.min(d_g8) < dist_to_goal), bfs_grad_dir, goal_dir)
        if params.enable_brutal_ai_v7:
            # Xilmi AIModule.cpp:3201, 5568 (getTurnCostTowards): when no enemy is visible and a doorway sits within 8 tiles,
            # turn to overwatch that doorway rather than staring at a blank wall!
            door_mask_v7 = jnp.asarray(params.enable_doors, dtype=jnp.bool_) & ((state.terrain == TILE_DOOR_CLOSED) | state.door_orig_mask)
            d2_door = (ys_g - pos[0]) ** 2 + (xs_g - pos[1]) ** 2
            near_door = door_mask_v7 & (d2_door >= 1) & (d2_door <= 64)
            has_near_door = (~any_e_vis) & jnp.any(near_door)
            door_flat = jnp.argmin(jnp.where(near_door, d2_door, jnp.int32(999999)).reshape(-1))
            door_dir_v7 = direction_from_delta((door_flat // w) - pos[0], (door_flat % w) - pos[1])
            goal_dir = jnp.where(has_near_door, door_dir_v7, goal_dir)
        cur_look_f = (
            jnp.where((state.unit_species[uid] == SPECIES_HWP) | (state.unit_species[uid] == SPECIES_HOVERTANK), state.unit_turret_facing[uid].astype(jnp.int32), facing)
            if (params.enable_hwp_turret and state.unit_turret_facing is not None)
            else facing
        )
        if params.enable_brutal_ai_v8 and params.enable_brutal_ai_v9:
            # P2-10: when spotted while seeing 0 enemies, face the ACTUAL spotter (closest visible enemy with LoS to pos)!
            p_fl_sp = pos[0] * w + pos[1]
            sp_los_v = jax.vmap(
                lambda ep: fast_has_los(env.geom, t_flat, s_flat, ep[0] * w + ep[1], p_fl_sp, wall_bits=wall_bits, has_smoke=has_smoke, edge_code=ec_ai)
            )(e_pos) & e_vis
            sp_d2_v = jnp.sum((e_pos - pos[None, :]) ** 2, axis=-1)
            has_real_spotter = jnp.any(sp_los_v)
            real_spot_pos = e_pos[jnp.argmin(jnp.where(sp_los_v, sp_d2_v, jnp.int32(999999)))]
            spot_dir_v9 = direction_from_delta(real_spot_pos[0] - pos[0], real_spot_pos[1] - pos[1])
            u_sees_any_pre = _a_sees_any[local_u]
            goal_dir = jnp.where((~u_sees_any_pre) & has_real_spotter & (state.unit_got_hit[uid] | (cur_spotters > 0)), spot_dir_v9, goal_dir)
        diff_cw = (goal_dir - cur_look_f) % 8
        turn_min_tu = min_attack_tu + 1 if params.enable_free_walk_turn else min_attack_tu + 2
        need_turn = (diff_cw != 0) & (tu >= turn_min_tu) & (tu <= max_tu * 3 // 5) & (cur_cov >= 0.35) & (best_shot_sc < 0.0)
        turn_a = jnp.where(diff_cw <= 4, base + 9, base + 8)
        turn_sc = jnp.where(mask[turn_a] & need_turn & (state.team_step_count < params.max_steps_per_turn - 4), jnp.float32(10.0), jnp.float32(-1e5))
        if params.enable_brutal_ai_v8:
            # Xilmi AIModule.cpp:3600-3612: when spotted by an enemy or recently hit from outside own vision cone
            # while seeing 0 enemies ourselves, immediately turn toward the threat/spotter!
            u_sees_any = _a_sees_any[local_u]
            urgent_turn_v8 = (
                (diff_cw != 0)
                & (~u_sees_any)
                & (state.unit_got_hit[uid] | (cur_spotters > 0))
                & (best_shot_sc < 0.0)
                & (state.team_step_count < params.max_steps_per_turn - 4)
            )
            turn_sc = jnp.where(mask[turn_a] & urgent_turn_v8, jnp.float32(28.0), turn_sc)

        # ---- Combine All Candidate Actions for Unit u ----
        # Kneel-before-fire beats raw shot when it strictly boosts turn expected damage
        shot_or_knl_act = jnp.where(should_kneel_fire, base + 10, best_shot_act)
        shot_or_knl_sc = jnp.where(should_kneel_fire, sc_after_knl + 4.0, best_shot_sc)

        # If unit is exposed & low HP/TU, retreat takes precedence over mediocre shots, otherwise lethal shots win!
        mc_aggro = jnp.where(state.unit_mind_controlled[uid], jnp.float32(25.0), jnp.float32(0.0)) if params.enable_exact_mind_control else jnp.float32(0.0)
        eff_shot_sc = jnp.where(shot_or_knl_sc > 0.0, shot_or_knl_sc + 18.0 + mc_aggro, jnp.float32(-1e5))
        if params.enable_brutal_ai_v9:
            # Xilmi AIModule.cpp:707 (ambush/overwatch kneel): kneel in safe half-cover overwatch when holding RF TU!
            ow_knl_ok = (
                mask[base + 10]
                & (~kneeling)
                & (~cur_primed_near)
                & (cur_spotters == 0)
                & (cur_cov >= 0.35)
                & (min_attack_tu > 0)
                & (tu >= min_attack_tu + 4)
                & (tu <= max_tu * 3 // 5)
                & (best_shot_sc < 0.0)
                & (best_mv_sc < 11.0)
            )
            shot_or_knl_act = jnp.where(ow_knl_ok, base + 10, shot_or_knl_act)
            eff_shot_sc = jnp.where(ow_knl_ok, jnp.float32(11.0), eff_shot_sc)
        if params.enable_brutal_ai_v6:
            # Xilmi AIModule.cpp:4338-4343: dismiss non-lethal exposed shot if we lack TU to hide back into adjacent cover afterwards!
            best_shot_mode_v6 = best_shot_m // n
            _, bm_tu_pct_v6, _ = get_weapon_mode_stats(params, wid, best_shot_mode_v6)
            best_shot_tu_v6 = get_action_tu_cost(max_tu, bm_tu_pct_v6) + jnp.where(should_kneel_fire, jnp.int32(4), jnp.int32(0))
            knl_after_v6 = (kneeling | should_kneel_fire) if params.enable_brutal_ai_v9 else kneeling
            hide_need_tu_v6 = jnp.int32(4) + (jnp.where(knl_after_v6, jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0))
            can_hide_now_v6 = (cur_spotters > 0) & (best_mv_sc > 40.0) & (tu >= hide_need_tu_v6)
            cannot_hide_after_shot = can_hide_now_v6 & (tu - best_shot_tu_v6 < hide_need_tu_v6) & (best_shot_sc < 35.0) & (~state.unit_mind_controlled[uid])
            eff_shot_sc = jnp.where(cannot_hide_after_shot, eff_shot_sc - jnp.float32(22.0), eff_shot_sc)
        eff_he_sc = jnp.where(best_he_sc > 0.0, best_he_sc + 20.0 + mc_aggro, jnp.float32(-1e5))

        cand_acts = [
            shot_or_knl_act,
            best_he_act,
            a_psi,
            a_melee,
            a_med,
            a_reload,
            a_flare,
            a_smoke,
            best_mv_act,
            turn_a,
        ]
        cand_scs = [
            eff_shot_sc,
            eff_he_sc,
            psi_sc,
            melee_sc,
            med_sc,
            reload_sc,
            flare_sc,
            smoke_sc,
            best_mv_sc,
            turn_sc,
        ]
        if params.enable_mind_probe_and_c4:
            cand_acts.append(a_prox)
            cand_scs.append(prox_sc)
        if env.enable_multi_storey_actions and params.enable_multi_storey and dist_3d_walk is not None and state.unit_z is not None:
            # Xilmi AIModule.cpp:3342: evaluate Ascend (z+1) & Descend (z-1) via stairs, grav-lifts, or 3D flight!
            a_asc = base + 18 + 4 * n
            a_desc = base + 19 + 4 * n
            uz_u = state.unit_z[uid]
            n_z_b = state.terrain_3d.shape[0]
            d3_u = jnp.where(state.unit_is_flying[uid], dist_3d_fly, dist_3d_walk)
            d3_cur = d3_u[uz_u, pos[0], pos[1]]
            d3_up = d3_u[jnp.minimum(n_z_b - 1, uz_u + 1), pos[0], pos[1]]
            d3_dn = d3_u[jnp.maximum(0, uz_u - 1), pos[0], pos[1]]
            # Ascend if it reduces 3D BFS distance to goal (or flying over a blocking wall / climbing to sniper floor)
            asc_prog = d3_cur - d3_up
            desc_prog = d3_cur - d3_dn
            asc_sc = jnp.where(mask[a_asc] & (asc_prog > 0.1), 16.0 * asc_prog + 6.0, jnp.float32(-1e5))
            desc_sc = jnp.where(mask[a_desc] & (desc_prog > 0.1), 16.0 * desc_prog + 4.0, jnp.float32(-1e5))
            cand_acts.extend([a_asc, a_desc])
            cand_scs.extend([asc_sc, desc_sc])

        cand_acts = jnp.array(cand_acts, dtype=jnp.int32)
        cand_scs = jnp.array(cand_scs, dtype=jnp.float32)

        best_k = jnp.argmax(cand_scs)
        u_act = cand_acts[best_k]
        u_sc = cand_scs[best_k]

        if params.enable_brutal_ai_v3 or params.enable_brutal_ai_v4 or params.enable_brutal_ai_v8 or params.enable_brutal_ai_v9:
            # Xilmi AIModule.cpp:3189-3318 (brutalThink Step 1 — Coordinated Squad Turn Ordering):
            # 1) Live pre-primed grenade holders act FIRST (+50, v4) before squadmates walk into blast!
            # 2) Night flare throwers act FIRST (+45) to illuminate dark targets for distant snipers!
            # 3) Doorway blockers (isNextToDoor, L3201,3241) act BEFORE squadmates (+35/+45) to clear chokepoints!
            # 4) Active medics stabilizing bleeding allies (+20, v4) & lethal 1-shot finishers (+15)!
            # 5) Frontline units closer to known enemies & unblocked corridor leads (L3289-3317, v8/v9)!
            is_next_to_door = adj_door_terrain_grid[pos[0], pos[1]]
            order_boost = (
                jnp.where(u_act == a_flare, jnp.float32(45.0), jnp.float32(0.0))
                + jnp.where(is_next_to_door & (u_act == best_mv_act), jnp.float32(35.0), jnp.float32(0.0))
                + jnp.where((u_act == best_shot_act) & (best_shot_sc > 35.0), jnp.float32(15.0), jnp.float32(0.0))
            ) if (params.enable_brutal_ai_v3 or params.enable_brutal_ai_v4) else jnp.float32(0.0)
            if params.enable_brutal_ai_v4:
                order_boost = (
                    order_boost
                    + jnp.where(u_pre_primed & (u_act == best_he_act), jnp.float32(50.0), jnp.float32(0.0))
                    + jnp.where(u_act == a_med, jnp.float32(20.0), jnp.float32(0.0))
                )
            if params.enable_brutal_ai_v8:
                # Xilmi AIModule.cpp:3289-3317: prioritize frontline units closer to main_goal (`myDist < allyDist`)!
                eff_d_ord = jnp.where(
                    dist_to_goal < jnp.float32(60.0),
                    dist_to_goal,
                    jnp.sqrt(jnp.sum((main_goal - pos).astype(jnp.float32) ** 2)),
                ) if params.enable_brutal_ai_v9 else dist_to_goal
                order_boost = order_boost + jnp.where(has_known, jnp.clip((jnp.float32(18.0) - eff_d_ord) * jnp.float32(0.5), jnp.float32(0.0), jnp.float32(9.0)), jnp.float32(0.0))
            if params.enable_brutal_ai_v9:
                # Xilmi AIModule.cpp:3201, 3292: unconditional doorway priority (+45) & mobility/congestion priority
                # (+2.5 * open_nbrs when tu == max_tu) so unblocked frontline units clear chokepoints first!
                ny_o8 = jnp.clip(pos[0] + DIR_DY, 0, h - 1)
                nx_o8 = jnp.clip(pos[1] + DIR_DX, 0, w - 1)
                inb_o8 = (pos[0] + DIR_DY >= 0) & (pos[0] + DIR_DY < h) & (pos[1] + DIR_DX >= 0) & (pos[1] + DIR_DX < w)
                open_nbrs = jnp.sum(inb_o8 & (state.terrain[ny_o8, nx_o8] == TILE_OPEN) & (state.unit_grid[ny_o8, nx_o8] < 0)).astype(jnp.float32)
                order_boost = (
                    order_boost
                    + jnp.where(is_next_to_door & (u_act != best_mv_act), jnp.float32(45.0), jnp.float32(0.0))
                    + jnp.where(tu == max_tu, open_nbrs * jnp.float32(2.5), jnp.float32(0.0))
                )
            u_sc = jnp.where(u_sc > -1e4, u_sc + order_boost, u_sc)

        # Threshold: only act if worthwhile (otherwise hold TU for Reaction Fire!)
        min_thresh = jnp.where(has_known, jnp.float32(6.0), jnp.float32(4.0))
        ai_wake_pause = (
            (jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & state.unit_just_woke[uid])
            if (params.enable_exact_zombify_psi_and_blast and state.unit_just_woke is not None)
            else jnp.bool_(False)
        )
        valid_u = alive & (~ai_wake_pause) & (u_sc >= min_thresh)
        return jnp.where(valid_u, u_act, jnp.int32(env.end_turn_action)), jnp.where(valid_u, u_sc, jnp.float32(-1e5))

    if _use_unit_compact:
        u_acts, u_scs = _compact_eval_units(_u_active, _eval_unit, env.end_turn_action, chunk_frac=_unit_chunks)
    else:
        u_acts, u_scs = jax.vmap(_eval_unit)(jnp.arange(n, dtype=jnp.int32))
    # Tiny deterministic noise to break exact ties cleanly across squads
    noise = jax.random.uniform(key, (n,), minval=0.0, maxval=0.05)
    best_u = jnp.argmax(u_scs + noise)
    best_sc = u_scs[best_u]
    best_act = u_acts[best_u]
    act_out = jnp.where(best_sc > -1e4, best_act, jnp.int32(env.end_turn_action))
    if unit_cache is not None:
        _ert_out = enemy_reach_tu_v9 if enemy_reach_tu_v9 is not None else unit_cache.enemy_reach_tu_v9
        _dtg_out = disc_threat_grid_v9 if disc_threat_grid_v9 is not None else unit_cache.disc_threat_grid_v9
        next_unit_cache = unit_cache.replace(
            valid=jnp.bool_(True),
            enemy_reach_tu_v9=_ert_out,
            disc_threat_grid_v9=_dtg_out,
            u_valid=(~_ufc_u_dirty) | _u_active,
            u_atk7_valid=(~_ufc_atk7_dirty) | _u_active,
            u_sp7=ufc_sp7,
            u_sp9=ufc_sp9,
            u_rf9=ufc_rf9,
            u_cov9=ufc_cov9,
            u_disc7=ufc_disc7,
            u_cost7=(ufc_cost7 if ufc_cost7 is not None else unit_cache.u_cost7),
            u_fdir7=(ufc_fdir7 if ufc_fdir7 is not None else unit_cache.u_fdir7),
            u_best_atk7_sc=(ufc_best_atk7_sc if ufc_best_atk7_sc is not None else unit_cache.u_best_atk7_sc),
            u_best_atk_fdir=(ufc_best_atk_fdir if ufc_best_atk_fdir is not None else unit_cache.u_best_atk_fdir),
            **_ufc_snap,
        )
    else:
        next_unit_cache = None
    return act_out, turn_cache, next_unit_cache


def brutal_ai_free_fire_target(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:5874 (blindFire) & L5419 (ground-HE / objective breach):
    Pure-JAX helper returning `(should_fire, target_pos, mode)` for `env.step_free_fire`:
      1. Visible `MUST_DESTROY` objective tile (`enable_mission_objectives`) in weapon range -> Snap/Aimed shot!
      2. Direct-fire AOE weapon (`AC-HE/Rocket/HC-HE/Incendiary`) splashing a cover-hidden known enemy
         by targeting an adjacent open tile (`dist <= blast_radius`, zero friendly fire).
      3. Blind-fire into smoke/darkness at recent `last_seen_enemy > 0.35` (`enable_free_fire`).
    """
    if not (params.enable_deep_brutal_ai and params.enable_free_fire):
        return jnp.bool_(False), state.unit_pos[uid], jnp.int32(MODE_SNAP)
    h, w = env.height, env.width
    team = state.unit_team[uid]
    pos = state.unit_pos[uid]
    wid_raw = state.unit_weapon_id[uid]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    rules = params.rules
    _, snap_tu_pct_ff, _ = get_weapon_mode_stats(params, wid, jnp.int32(MODE_SNAP))
    snap_tu = get_action_tu_cost(state.unit_max_tu[uid], snap_tu_pct_ff)
    has_ammo = (wid_raw >= 0) & ((rules.weapon_clip_size[wid] < 0) | (state.unit_ammo[uid] > 0))
    can_shoot = state.unit_alive[uid] & (~state.unit_panicked[uid]) & (snap_tu > 0) & (state.unit_tu[uid] >= snap_tu) & has_ammo
    max_r2 = (rules.weapon_max_range[wid] ** 2).astype(jnp.int32)
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    d2_grid = (ys - pos[0]) ** 2 + (xs - pos[1]) ** 2
    in_r = (d2_grid > 0) & (d2_grid <= max_r2)
    aoe_r_ff = rules.weapon_blast_radius[wid] if (params.enable_brutal_ai_v9 and params.enable_exact_aoe_weapons) else jnp.float32(0.0)
    ally_m = state.unit_alive & (state.unit_team == team)
    a_d2 = (ys[:, :, None] - state.unit_pos[None, None, :, 0]) ** 2 + (xs[:, :, None] - state.unit_pos[None, None, :, 1]) ** 2
    safe_r2 = jnp.where(aoe_r_ff > 0.0, (aoe_r_ff + jnp.float32(0.3)) ** 2, jnp.float32(2.0))
    no_ally_near = ~jnp.any(ally_m[None, None, :] & (a_d2.astype(jnp.float32) <= safe_r2), axis=-1)

    ec_ff = EW.state_code(state).reshape(-1) if (params.enable_edge_walls and state.edge_w is not None) else None

    def _ff_line_clear(tpos):
        vec_l = (tpos - pos).astype(jnp.float32)
        dist_l = jnp.sqrt(jnp.maximum(jnp.sum(vec_l * vec_l), jnp.float32(1e-4)))
        ts_l = jnp.arange(1, 13, dtype=jnp.float32) / jnp.float32(13.0)
        sy_l = jnp.clip(jnp.round(pos[0].astype(jnp.float32) + ts_l * vec_l[0]).astype(jnp.int32), 0, h - 1)
        sx_l = jnp.clip(jnp.round(pos[1].astype(jnp.float32) + ts_l * vec_l[1]).astype(jnp.int32), 0, w - 1)
        not_end = ~(((sy_l == pos[0]) & (sx_l == pos[1])) | ((sy_l == tpos[0]) & (sx_l == tpos[1])))
        w_blk = jnp.any(not_end & ((state.terrain[sy_l, sx_l] == TILE_FULL_WALL) | (state.terrain[sy_l, sx_l] == TILE_DOOR_CLOSED)))
        if ec_ff is not None:
            # enable_edge_walls: Xilmi blindFire / projectileMayHarmFriends line also stops at Stop_LOS wall parts
            w_blk = w_blk | EW.los_edge_blocked(ec_ff, w, h, pos[0] * w + pos[1], tpos[0] * w + tpos[1])
        u_dir_l = vec_l / dist_l
        a_rel_l = (state.unit_pos - pos[None, :]).astype(jnp.float32)
        a_proj_l = a_rel_l[:, 0] * u_dir_l[0] + a_rel_l[:, 1] * u_dir_l[1]
        a_perp_l = jnp.abs(a_rel_l[:, 0] * u_dir_l[1] - a_rel_l[:, 1] * u_dir_l[0])
        other_a = ally_m & (jnp.arange(state.unit_alive.shape[0], dtype=jnp.int32) != uid)
        a_blk = jnp.any(other_a & (a_proj_l > 0.3) & (a_proj_l < dist_l + 1.0) & (a_perp_l <= jnp.maximum(jnp.float32(0.8), a_proj_l * 0.14)))
        return (~w_blk) & (~a_blk)

    # 1) MUST_DESTROY objective tile in range & visible (Team 0)
    if params.enable_mission_objectives and state.objective_mask is not None:
        obj_cand = (team == 0) & state.objective_mask & (state.terrain != TILE_OPEN) & state.visible[team] & in_r & jnp.where(aoe_r_ff > 0.0, no_ally_near, jnp.bool_(True))
        obj_f = jnp.argmin(jnp.where(obj_cand, d2_grid, jnp.int32(999999)).reshape(-1))
        obj_pos = jnp.array([obj_f // w, obj_f % w], dtype=jnp.int32)
        has_obj = can_shoot & jnp.any(obj_cand) & _ff_line_clear(obj_pos)
    else:
        has_obj = jnp.bool_(False)
        obj_pos = pos

    # 2) Blind-fire at recent unseen last_seen_enemy > 0.35 (AIModule.cpp:5874)
    lse_t = state.last_seen_enemy[team]
    blind_cand = in_r & (lse_t > 0.35) & ((state.smoke > 0) | (~state.visible[team])) & no_ally_near
    bf_f = jnp.argmax(jnp.where(blind_cand, lse_t, jnp.float32(-1.0)).reshape(-1))
    bf_pos = jnp.array([bf_f // w, bf_f % w], dtype=jnp.int32)
    has_blind = can_shoot & jnp.any(blind_cand) & _ff_line_clear(bf_pos)

    should_ff = has_obj | has_blind
    tgt_pos = jnp.where(has_obj, obj_pos, bf_pos)
    return should_ff, tgt_pos, jnp.int32(MODE_SNAP)


def brutal_ai_c4_breach_target(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:5419 for High Explosive C4 (`enable_mind_probe_and_c4`):
    Returns `(should_throw_c4, target_pos, fuse_turns)` targeting a `MUST_DESTROY` wall/objective
    in valid throw range outside self/ally `C4_BLAST_RADIUS` (or with fuse=1 if adjacent!).
    """
    if not (params.enable_deep_brutal_ai and params.enable_mind_probe_and_c4) or state.unit_c4_count is None:
        return jnp.bool_(False), state.unit_pos[uid], jnp.int32(0)
    h, w = env.height, env.width
    team = state.unit_team[uid]
    pos = state.unit_pos[uid]
    tu_cost = get_grenade_tu_cost(state.unit_max_tu[uid], params)
    can_c4 = state.unit_alive[uid] & (~state.unit_is_large[uid]) & (~state.unit_panicked[uid]) & (state.unit_c4_count[uid] > 0) & (state.unit_tu[uid] >= tu_cost)
    if not (params.enable_mission_objectives and state.objective_mask is not None):
        return jnp.bool_(False), pos, jnp.int32(0)
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    obj_active = state.objective_mask & (state.terrain != TILE_OPEN) & state.explored[team]
    has_active_obj = jnp.any(obj_active)
    def _search_c4(_):
        d_self = jnp.sqrt(((ys - pos[0]) ** 2 + (xs - pos[1]) ** 2).astype(jnp.float32))
        ally_m = state.unit_alive & (state.unit_team == team)
        a_d = jnp.sqrt(((ys[:, :, None] - state.unit_pos[None, None, :, 0]) ** 2 + (xs[:, :, None] - state.unit_pos[None, None, :, 1]) ** 2).astype(jnp.float32))
        c4_r = jnp.float32(5.0) if params.enable_exact_zombify_psi_and_blast else jnp.float32(C4_BLAST_RADIUS)
        safe_instant = ~jnp.any(ally_m[None, None, :] & (a_d <= c4_r + 0.2), axis=-1)
        obj_fl = jnp.argmax(obj_active.reshape(-1))
        obj_p = jnp.array([obj_fl // w, obj_fl % w], dtype=jnp.int32)
        d_to_obj = jnp.sqrt(((ys - obj_p[0]) ** 2 + (xs - obj_p[1]) ** 2).astype(jnp.float32))
        u_str_c4 = get_effective_alien_strength(state.unit_species[uid], state.unit_orig_team[uid], params) if params.enable_exact_xcom1_rules_and_cqc else params.rules.species_strength[state.unit_species[uid]]
        flat_c4 = jnp.stack([ys.reshape(-1), xs.reshape(-1)], axis=-1)
        arc_c4_grid = (
            jax.vmap(lambda tp: validate_throw_arc(state.terrain, pos, tp, u_str_c4, weight=C4_WEIGHT))(flat_c4).reshape(h, w)
            if params.enable_throw_arc_block
            else (d_self <= 6.5)
        )
        tile_ok_c4 = (state.terrain == TILE_OPEN) | (state.terrain == TILE_HALF_COVER)
        obj_c = (team == 0) & has_active_obj & tile_ok_c4 & (d_to_obj <= jnp.float32(2.0)) & (d_self >= c4_r + 0.2) & arc_c4_grid & safe_instant
        has_c = can_c4 & jnp.any(obj_c)
        cf = jnp.argmin(jnp.where(obj_c, d_to_obj * 10.0 + d_self, jnp.float32(999.0)).reshape(-1))
        return has_c, jnp.array([cf // w, cf % w], dtype=jnp.int32)

    has_c, c_pos = gcond(
        can_c4 & has_active_obj & (team == 0),
        _search_c4,
        lambda _: (jnp.bool_(False), jnp.array([0, 0], dtype=jnp.int32)),
        None,
    )
    return has_c, c_pos, jnp.int32(0)


def brutal_ai_mind_probe_target(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Port of OpenXcom BT_MINDPROBE tactical scouting (`enable_mind_probe_and_c4`):
    Returns `(should_probe, target_uid)` when `uid` is Team 0, non-large, has >= 50% TU,
    and an alive unprobed enemy exists.
    """
    if not (params.enable_deep_brutal_ai and params.enable_mind_probe_and_c4) or state.unit_probed is None:
        return jnp.bool_(False), jnp.int32(0)
    team = state.unit_team[uid]
    tu_cost = get_action_tu_cost(state.unit_max_tu[uid], jnp.int32(MIND_PROBE_TU_PCT))
    can_p = (team == 0) & state.unit_alive[uid] & (~state.unit_is_large[uid]) & (~state.unit_panicked[uid]) & (state.unit_tu[uid] >= tu_cost)
    # P0-3: Strictly FoW-legal — Mind Probe requires target visibility (BattlescapeGame.cpp:1453)!
    if params.enable_large_unit_footprint:
        e_vis_mp = jax.vmap(lambda ep, lrg: any_footprint_tile(state.visible[team], ep, lrg))(state.unit_pos, state.unit_is_large)
    else:
        e_vis_mp = state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
    unprobed_e = state.unit_alive & (state.unit_team != team) & (~state.unit_probed) & e_vis_mp
    has_p = can_p & jnp.any(unprobed_e)
    d2 = jnp.sum((state.unit_pos - state.unit_pos[uid][None, :]) ** 2, axis=-1)
    tgt = jnp.argmin(jnp.where(unprobed_e, d2, jnp.int32(999999)))
    return has_p, tgt.astype(jnp.int32)


def brutal_ai_carry_body_action(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> jnp.ndarray:
    """OpenXcom Inventory.cpp:323-336 + Xilmi survival rescue heuristic (`enable_carry_and_unload`):
    Returns True if `uid` should call `env.step_carry_body`:
      - Pick up an adjacent/same-tile unconscious teammate who is lying on fire or inside a live grenade blast radius!
      - Drop a carried unconscious teammate once `uid` reaches a safe tile (no fire, no live grenade nearby)!
    """
    if not params.enable_carry_and_unload or state.unit_carrying_body is None:
        return jnp.bool_(False)
    h, w = env.height, env.width
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    pos = state.unit_pos[uid]
    can_act = state.unit_alive[uid] & (~state.unit_is_large[uid]) & (~state.unit_panicked[uid]) & (state.unit_tu[uid] >= CARRY_BODY_TU_COST)
    carrying = state.unit_carrying_body[uid] >= 0
    tile_in_fire = state.fire[pos[0], pos[1]] > 0
    tile_near_gren = jnp.any((state.ground_grenade_timer >= 0) & ((ys - pos[0]) ** 2 + (xs - pos[1]) ** 2 <= 4))
    safe_here = (~tile_in_fire) & (~tile_near_gren)
    # Drop carried ally once we reach safety (or inside evac zone!)
    in_evac = (
        state.evac_zone_mask[pos[0], pos[1]]
        if (params.enable_mission_objectives and state.evac_zone_mask is not None)
        else jnp.bool_(False)
    )
    want_drop = can_act & carrying & (safe_here | in_evac)
    # Pick up unconscious teammate lying in fire or near live grenade within Chebyshev <= 1
    n_u = state.unit_alive.shape[0]
    already_c = jnp.any(state.unit_carrying_body[:, None] == jnp.arange(n_u, dtype=jnp.int8)[None, :], axis=0)
    cheb = jnp.maximum(jnp.abs(state.unit_pos[:, 0] - pos[0]), jnp.abs(state.unit_pos[:, 1] - pos[1]))
    u_on_fire = state.fire[state.unit_pos[:, 0], state.unit_pos[:, 1]] > 0
    u_near_g = jnp.any(
        (state.ground_grenade_timer[None, :, :] >= 0)
        & ((ys[None, :, :] - state.unit_pos[:, 0:1, None]) ** 2 + (xs[None, :, :] - state.unit_pos[:, 1:2, None]) ** 2 <= 4),
        axis=(1, 2),
    )
    need_rescue = (
        state.unit_unconscious
        & (~state.unit_alive)
        & (~state.unit_is_large)
        & (~already_c)
        & (state.unit_orig_team == state.unit_team[uid])
        & (cheb <= 1)
        & (u_on_fire | u_near_g)
    )
    has_pg_cb = (state.unit_primed_grenade[uid] >= 0) if state.unit_primed_grenade is not None else jnp.bool_(False)
    want_pick = can_act & (~carrying) & (~has_pg_cb) & jnp.any(need_rescue)
    return want_drop | want_pick




def brutal_ai_best_grenade_tile(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:5747-5849 (brutalGrenadeAction — ground-tile HE centroid search):
    Evaluates candidate ground tiles (not just enemy tiles!) within throw range around visible enemies,
    checking validate_throw_arc, zero friendly fire, zero civilian harm (Team 0), no double-nading
    (ground_grenade_timer < 0, L5774), wall blast attenuation, SIDE_UNDER armor, and 4x large-unit hits!
    Returns `(should_throw, best_tile_pos (2,), best_score)`.
    """
    if not (params.enable_brutal_ai_v3 or params.enable_psi_modes_and_grenade_fuse or params.enable_brutal_ai_v4):
        return jnp.bool_(False), state.unit_pos[uid], jnp.float32(-1e5)
    h, w = env.height, env.width
    rules = params.rules
    team = state.unit_team[uid]
    pos = state.unit_pos[uid]
    pre_primed_g = (
        (state.unit_primed_grenade[uid] >= 0)
        if ((params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and state.unit_primed_grenade is not None)
        else jnp.bool_(False)
    )
    throw_tu_g = get_action_tu_cost(state.unit_max_tu[uid], jnp.int32(GRENADE_THROW_TU_PCT))
    tu_cost = jnp.where(pre_primed_g, throw_tu_g, get_grenade_tu_cost(state.unit_max_tu[uid], params))
    round_g = (state.turn_count // 2) + 1
    early_al_g = (
        jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & (round_g < 3)
        if (params.enable_brutal_ai_v9 and params.enable_exact_alien_ai_rules)
        else jnp.bool_(False)
    )
    can_throw = (
        jnp.asarray(params.enable_grenades, dtype=jnp.bool_)
        & state.unit_alive[uid]
        & (~state.unit_is_large[uid])
        & (~state.unit_panicked[uid])
        & (state.unit_he_grenades[uid] > 0)
        & (state.unit_tu[uid] >= tu_cost)
        & (~early_al_g)
    )
    he_power = jnp.where(
        jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1),
        jnp.float32(rules.alien_grenade_power),
        jnp.float32(rules.he_grenade_power),
    )
    e_mask = state.unit_alive & (state.unit_team != team) & (
        jax.vmap(lambda ep, lrg: any_footprint_tile(state.visible[team], ep, lrg))(state.unit_pos, state.unit_is_large)
        if params.enable_large_unit_footprint
        else state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
    )
    a_mask = state.unit_alive & (state.unit_team == team)
    u_str = get_effective_alien_strength(state.unit_species[uid], state.unit_orig_team[uid], params) if params.enable_exact_xcom1_rules_and_cqc else rules.species_strength[state.unit_species[uid]]
    e_dmod = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_HE))
    e_arm = (
        state.unit_under_armor.astype(jnp.float32)
        if (params.enable_under_armor and state.unit_under_armor is not None)
        else state.unit_armor[:, 1].astype(jnp.float32)
    )
    lg_mult = jnp.where(state.unit_is_large, jnp.float32(2.5), jnp.float32(1.0)) if params.enable_large_unit_footprint else jnp.float32(1.0)

    def _search_gren(_):
        ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
        flat_coords = jnp.stack([ys.reshape(-1), xs.reshape(-1)], axis=-1)  # (HW, 2)
        e_mask_t = e_mask
        if params.enable_brutal_ai_v11:
            # Xilmi AIModule.cpp:5468: exclude individual enemies already inside a live ticking grenade (r<=2)!
            e_naded_bt = jnp.any(
                (state.ground_grenade_timer[None, :, :] >= 0)
                & ((ys[None, :, :] - state.unit_pos[:, 0:1, None]) ** 2 + (xs[None, :, :] - state.unit_pos[:, 1:2, None]) ** 2 <= 4),
                axis=(1, 2),
            )
            e_mask_t = e_mask_t & (~e_naded_bt)

        def _score_tile(tpos):
            # Must be open/half-cover (not solid wall/closed door), not self, and within throw arc
            t_val = state.terrain[tpos[0], tpos[1]]
            tile_ok = (t_val != TILE_FULL_WALL) & (t_val != TILE_DOOR_CLOSED)
            d2_self = jnp.sum((tpos - pos) ** 2)
            arc_ok = (
                validate_throw_arc(state.terrain, pos, tpos, u_str, weight=3)
                if params.enable_throw_arc_block
                else (d2_self <= 64)
            )
            # No double-nading: skip if a ticking grenade already sits within 2 tiles (AIModule.cpp:5774)
            no_dup = ~jnp.any((state.ground_grenade_timer >= 0) & ((ys - tpos[0]) ** 2 + (xs - tpos[1]) ** 2 <= 4))

            # Distance & power to all units
            ud = jnp.sqrt(jnp.sum((state.unit_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            ep = he_power * jnp.maximum(0.0, 1.0 - 0.30 * ud)
            if params.enable_wall_blast_block:
                ep = jax.vmap(lambda up, bp: ray_blast_attenuation(state.terrain, tpos, up, bp))(state.unit_pos, ep)
            in_r = (ud <= float(HE_BLAST_RADIUS) + 0.1) & (ep > 0.0)

            # Strictly zero friendly fire & zero civilian harm for Team 0!
            if params.enable_brutal_ai_v9 and params.enable_large_unit_footprint:
                offs_g = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                a_t4 = jnp.minimum(jnp.array([h - 1, w - 1], dtype=jnp.int32), state.unit_pos[:, None, :] + offs_g[None, :, :])
                a_act4 = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[:, None]
                ad4 = jnp.sqrt(jnp.sum((a_t4 - tpos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
                ally_hit = jnp.any(a_mask[:, None] & a_act4 & (ad4 <= float(HE_BLAST_RADIUS) + 0.3))
            else:
                ally_hit = jnp.any(a_mask & (ud <= float(HE_BLAST_RADIUS) + 0.3) & (ep > 0.0))
            safe = ~ally_hit
            if params.enable_exact_civilians:
                cd = jnp.sqrt(jnp.sum((state.civ_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                civ_hit = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (cd <= float(HE_BLAST_RADIUS) + 0.3)
                safe = safe & (~((team == 0) & jnp.any(civ_hit)))

            e_net = jnp.where(e_mask_t & in_r, jnp.maximum(0.0, ep * e_dmod - e_arm) * lg_mult, jnp.float32(0.0))
            n_hit = jnp.sum((e_mask_t & in_r & (e_net > 0.0)).astype(jnp.float32))
            tot_dmg = jnp.sum(e_net) * (1.0 + 0.35 * jnp.maximum(0.0, n_hit - 1.0))
            valid_t = can_throw & tile_ok & (d2_self >= 4) & arc_ok & no_dup & safe & (tot_dmg > 18.0)
            return jnp.where(valid_t, tot_dmg, jnp.float32(-1e5))

        tile_scores = jax.vmap(_score_tile)(flat_coords)
        best_i = jnp.argmax(tile_scores)
        best_sc = tile_scores[best_i]
        return best_sc > 0.0, flat_coords[best_i], best_sc

    return gcond(
        can_throw & jnp.any(e_mask),
        _search_gren,
        lambda _: (jnp.bool_(False), jnp.array([0, 0], dtype=jnp.int32), jnp.float32(-1e5)),
        None,
    )


def brutal_ai_psi_choice(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:4949-5065 (brutalPsiAction):
    Explicitly scores separate BA_MINDCONTROL (1) vs BA_PANIC (0) over all hostile non-large targets.
    - BA_MINDCONTROL weighted by success prob * target weapon threat (1 + weapon_power / 120).
    - BA_PANIC weighted by success prob * min(morale, 110 - bravery) / 100.0 (skips already panicked / 0-morale enemies).
    - Team 1 aliens require no LOS; Team 0 requires team visibility.
    Returns `(should_cast, target_uid, psi_mode, best_score)`.
    """
    if not (params.enable_psi_modes_and_grenade_fuse or params.enable_brutal_ai_v4):
        return jnp.bool_(False), jnp.int32(0), jnp.int32(PSI_MODE_PANIC), jnp.float32(-1e5)
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    team = state.unit_team[uid_i]
    pos = state.unit_pos[uid_i]
    can_psi = (
        jnp.asarray(params.enable_psionics, dtype=jnp.bool_)
        & state.unit_alive[uid_i]
        & (~state.unit_panicked[uid_i])
        & (state.unit_psi_skill[uid_i] > 0)
        & (state.unit_tu[uid_i] >= jnp.int32(PSI_TU_COST))
    )
    alien_nols = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1)
    vis_ok = alien_nols | state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
    elig = (
        state.unit_alive
        & (state.unit_team != team)
        & (~state.unit_is_large)
        & (~state.unit_mind_controlled)
        & vis_ok
    )
    if params.enable_brutal_ai_v11:
        # Xilmi AIModule.cpp:5005: skip already-panicked/neutralized targets for both BA_PANIC and BA_MINDCONTROL!
        elig = elig & (~state.unit_panicked)
    dists = jnp.sqrt(jnp.maximum(jnp.sum((state.unit_pos - pos[None, :]) ** 2, axis=-1).astype(jnp.float32), 1.0))
    att_b = state.unit_psi_strength[uid_i].astype(jnp.float32) * state.unit_psi_skill[uid_i].astype(jnp.float32) / 50.0 - dists
    t_psk = state.unit_psi_skill.astype(jnp.float32)
    def_p = state.unit_psi_strength.astype(jnp.float32) + 10.0 + jnp.where(t_psk > 0.0, t_psk / 5.0, 0.0)
    p_mc = jnp.clip((att_b + 55.0 - (def_p + 20.0)) / 56.0, 0.0, 1.0)
    p_pan = jnp.clip((att_b + 55.0 - def_p) / 56.0, 0.0, 1.0)
    wid_psi_r = state.unit_weapon_id
    wpow = jnp.where(wid_psi_r >= 0, params.rules.weapon_power[jnp.maximum(jnp.int32(0), wid_psi_r)].astype(jnp.float32), jnp.float32(0.0))
    mc_sc = jnp.where(can_psi & elig & (p_mc > 0.0), p_mc * (1.0 + wpow / 120.0), jnp.float32(-1e5))
    m_loss = jnp.minimum(state.unit_morale, jnp.maximum(0, 110 - state.unit_bravery)).astype(jnp.float32) / 100.0
    pan_sc = jnp.where(can_psi & elig & (~state.unit_panicked) & (p_pan > 0.0) & (m_loss > 0.0), p_pan * m_loss, jnp.float32(-1e5))

    best_mc_u = jnp.argmax(mc_sc).astype(jnp.int32)
    best_pan_u = jnp.argmax(pan_sc).astype(jnp.int32)
    best_mc_s = mc_sc[best_mc_u]
    best_pan_s = pan_sc[best_pan_u]
    choose_mc = best_mc_s >= best_pan_s
    tgt_u = jnp.where(choose_mc, best_mc_u, best_pan_u)
    mode = jnp.where(choose_mc, jnp.int32(PSI_MODE_MC), jnp.int32(PSI_MODE_PANIC))
    best_sc = jnp.maximum(best_mc_s, best_pan_s)
    return (best_sc >= 0.20), tgt_u, mode, best_sc



def brutal_ai_throw_tile_action(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:5419-5849 & OXCE AIModule.cpp:2678 (unrestricted tile throw planner):
    Companion pure-JAX planner for `env.step_throw_tile`, evaluating all 4 throwables across the full grid:
      - THROW_ITEM_HE (0): multi-enemy ground-tile centroid via `brutal_ai_best_grenade_tile`.
      - THROW_ITEM_SMOKE (1): extinguishes burning tiles under/adjacent to allies (enable_exact_fire_smoke)
        or drops smoke on self when hurt & exposed.
      - THROW_ITEM_FLARE (2): at night (world_shade > 9), illuminates the darkest unlit tile near enemies/front
        without bouncing off adjacent walls.
      - THROW_ITEM_PROX (3): arms a proximity mine on an open doorway/chokepoint tile 2..6 tiles away toward
        enemies without allies nearby and not directly under an enemy's feet (OXCE offset).
    Returns `(should_throw, target_pos (2,), item_type_i32, fuse_turns_i32, score_f32)`.
    """
    if not (params.enable_brutal_ai_v4 or params.enable_psi_modes_and_grenade_fuse):
        return jnp.bool_(False), state.unit_pos[uid], jnp.int32(THROW_ITEM_HE), jnp.int32(0), jnp.float32(-1e5)

    h, w = env.height, env.width
    rules = params.rules
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    team = state.unit_team[uid_i]
    pos = state.unit_pos[uid_i]
    tu = state.unit_tu[uid_i]
    max_tu = state.unit_max_tu[uid_i]
    alive_u = state.unit_alive[uid_i] & (~state.unit_is_large[uid_i]) & (~state.unit_panicked[uid_i])
    u_str = get_effective_alien_strength(state.unit_species[uid_i], state.unit_orig_team[uid_i], params) if params.enable_exact_xcom1_rules_and_cqc else rules.species_strength[state.unit_species[uid_i]]
    throw_tu = get_action_tu_cost(max_tu, jnp.int32(GRENADE_THROW_TU_PCT))
    gren_tu = get_grenade_tu_cost(max_tu, params)

    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    flat_coords = jnp.stack([ys.reshape(-1), xs.reshape(-1)], axis=-1)

    # 1. HE ground-tile centroid (brutal_ai_best_grenade_tile)
    he_ok, he_pos, he_sc = brutal_ai_best_grenade_tile(env, state, params, uid_i)
    he_sc_eff = jnp.where(he_ok, he_sc, jnp.float32(-1e5))

    # 2. Night Electro-Flare onto best unlit tile near enemies/center (25% TU only!)
    can_flare = alive_u & (jnp.int32(params.world_shade) > 9) & (state.unit_flares[uid_i] > 0) & (tu >= throw_tu)
    e_alive = state.unit_alive & (state.unit_team != team)
    lse_m = state.last_seen_enemy[team]
    has_lse = jnp.max(lse_m) > 0.05
    lse_fl = jnp.argmax(lse_m.reshape(-1))
    lse_p = jnp.array([lse_fl // w, lse_fl % w], dtype=jnp.int32)
    opp_x = jnp.where(team == 0, jnp.int32(max(2, w - 3)), jnp.int32(min(w - 3, 2)))
    fl_goal = jnp.where(has_lse, lse_p, jnp.array([h // 2, opp_x], dtype=jnp.int32))

    def _search_flare(_):
        eff_sh = (
            compute_effective_shade_from_state(state, params)
            if (
                params.enable_personal_light
                or params.enable_fire_light
                or params.enable_roof_shade
                or params.enable_oxce_vision_and_flammability
                or params.enable_static_lamps_and_oxce_hand_detonation
            )
            else jnp.clip(jnp.int32(params.world_shade) - state.light_map.astype(jnp.int32), 0, 15)
        )

        def _score_flare(tpos):
            d2 = jnp.sum((tpos - pos) ** 2)
            land = clamp_throw_to_wall(state.terrain, pos, tpos) if params.enable_throw_arc_block else tpos
            not_bounced = jnp.sum((land - pos) ** 2) >= 9
            dark_here = eff_sh[land[0], land[1]] > 9
            d_goal = jnp.sqrt(jnp.maximum(jnp.sum((land - fl_goal) ** 2).astype(jnp.float32), 1.0))
            ok = can_flare & (d2 >= 16) & (d2 <= 81) & not_bounced & dark_here & (state.terrain[tpos[0], tpos[1]] != TILE_FULL_WALL)
            return jnp.where(ok, jnp.float32(48.0) - d_goal * 1.2, jnp.float32(-1e5))

        fl_scs = jax.vmap(_score_flare)(flat_coords)
        fl_bi = jnp.argmax(fl_scs)
        return flat_coords[fl_bi], fl_scs[fl_bi]

    fl_pos, fl_sc = gcond(
        can_flare,
        _search_flare,
        lambda _: (jnp.array([0, 0], dtype=jnp.int32), jnp.float32(-1e5)),
        None,
    )

    # 3. Smoke Grenade: extinguish burning tile on/adjacent to a fire-vulnerable ally, OR smoke self if hurt!
    can_smoke = alive_u & jnp.asarray(params.enable_grenades, dtype=jnp.bool_) & (state.unit_smoke_grenades[uid_i] > 0) & (tu >= gren_tu)
    a_alive = state.unit_alive & (state.unit_team == team)

    def _search_smoke(_):
        a_fire_vuln = a_alive & (get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_IN)) > 0.0)
        # Precompute 3x3 fire count once via pad+sum instead of 1600x full-map reductions
        f_pos = (state.fire > 0).astype(jnp.float32)
        f_pad = jnp.pad(f_pos, 1, mode="constant", constant_values=0.0)
        f_cnt_grid = (
            f_pad[:-2, :-2] + f_pad[:-2, 1:-1] + f_pad[:-2, 2:]
            + f_pad[1:-1, :-2] + f_pad[1:-1, 1:-1] + f_pad[1:-1, 2:]
            + f_pad[2:, :-2] + f_pad[2:, 1:-1] + f_pad[2:, 2:]
        )

        def _score_smoke(tpos):
            d2 = jnp.sum((tpos - pos) ** 2)
            arc_ok = validate_throw_arc(state.terrain, pos, tpos, u_str, weight=3) if params.enable_throw_arc_block else (d2 <= 64)
            f_cnt = f_cnt_grid[tpos[0], tpos[1]]
            a_on_f = jnp.any(a_fire_vuln & (jnp.abs(state.unit_pos[:, 0] - tpos[0]) <= 1) & (jnp.abs(state.unit_pos[:, 1] - tpos[1]) <= 1) & (state.fire[state.unit_pos[:, 0], state.unit_pos[:, 1]] > 0))
            ext_sc = jnp.where(jnp.asarray(params.enable_exact_fire_smoke, dtype=jnp.bool_) & a_on_f & (f_cnt > 0.0), jnp.float32(42.0) + f_cnt * 3.0, jnp.float32(-1e5))
            if params.enable_brutal_ai_v9:
                # P2-11: defensive smoke on hurt/exposed self ONLY when an enemy has LoS to pos & low stun risk!
                hp_f_sm = state.unit_hp[uid_i].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[uid_i].astype(jnp.float32), 1.0)
                sm_f_sc = rules.armor_dmg_mod_exact[state.unit_armor_id[uid_i], DT_SMOKE] if (params.enable_exact_fire_smoke or params.enable_exact_damage_types) else jnp.float32(1.0)
                low_stun_sm = ~((sm_f_sc > 0.0) & (state.unit_stun[uid_i] * 2 >= state.unit_hp[uid_i]))
                e_vis_sm = e_alive & state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
                e_near_los = jnp.any(e_vis_sm & (jnp.sum((state.unit_pos - pos[None, :]) ** 2, axis=-1) <= 144))
                def_sm = (tpos[0] == pos[0]) & (tpos[1] == pos[1]) & (hp_f_sm < 0.65) & (state.smoke[pos[0], pos[1]] < 6) & e_near_los & low_stun_sm
                ext_sc = jnp.maximum(ext_sc, jnp.where(def_sm, jnp.float32(34.0), jnp.float32(-1e5)))
            return jnp.where(can_smoke & arc_ok & (state.terrain[tpos[0], tpos[1]] != TILE_FULL_WALL), ext_sc, jnp.float32(-1e5))

        sm_scs = jax.vmap(_score_smoke)(flat_coords)
        sm_bi = jnp.argmax(sm_scs)
        return flat_coords[sm_bi], sm_scs[sm_bi]

    sm_pos, sm_sc = gcond(
        can_smoke,
        _search_smoke,
        lambda _: (jnp.array([0, 0], dtype=jnp.int32), jnp.float32(-1e5)),
        None,
    )

    # 4. Proximity Mine onto best doorway/choke tile toward enemy (OXCE AIModule.cpp:2678 offset)
    can_prox = alive_u & jnp.asarray(params.enable_proximity_mines, dtype=jnp.bool_) & (state.unit_prox_mines[uid_i] > 0) & (tu >= gren_tu)

    def _search_prox(_):
        door_m_px = state.door_orig_mask | (state.terrain == TILE_DOOR_CLOSED)
        dp_px = jnp.pad(door_m_px, 1, mode="constant", constant_values=False)
        adj_door_px = dp_px[:-2, 1:-1] | dp_px[2:, 1:-1] | dp_px[1:-1, :-2] | dp_px[1:-1, 2:]

        def _score_prox(tpos):
            d2 = jnp.sum((tpos - pos) ** 2)
            arc_ok = validate_throw_arc(state.terrain, pos, tpos, u_str, weight=3) if params.enable_throw_arc_block else (d2 <= 36)
            vis_p = state.visible[team, tpos[0], tpos[1]]
            tile_free = vis_p & (state.terrain[tpos[0], tpos[1]] == TILE_OPEN) & (state.prox_mine[tpos[0], tpos[1]] < 0) & (state.unit_grid[tpos[0], tpos[1]] < 0)
            a_near = jnp.any(a_alive & (jnp.sum((state.unit_pos - tpos[None, :]) ** 2, axis=-1) <= 2))
            e_on = jnp.any(e_alive & vis_p & (state.unit_pos[:, 0] == tpos[0]) & (state.unit_pos[:, 1] == tpos[1]))
            adj_door = adj_door_px[tpos[0], tpos[1]]
            d_goal = jnp.sqrt(jnp.maximum(jnp.sum((tpos - fl_goal) ** 2).astype(jnp.float32), 1.0))
            ok = can_prox & (d2 >= 4) & (d2 <= 36) & arc_ok & tile_free & (~a_near) & (~e_on)
            sc = jnp.where(adj_door, jnp.float32(38.0), jnp.float32(26.0)) - d_goal * 1.1
            return jnp.where(ok & (d_goal <= 8.0), sc, jnp.float32(-1e5))

        px_scs = jax.vmap(_score_prox)(flat_coords)
        px_bi = jnp.argmax(px_scs)
        return flat_coords[px_bi], px_scs[px_bi]

    px_pos, px_sc = gcond(
        can_prox,
        _search_prox,
        lambda _: (jnp.array([0, 0], dtype=jnp.int32), jnp.float32(-1e5)),
        None,
    )

    all_scs = jnp.array([he_sc_eff, sm_sc, fl_sc, px_sc], dtype=jnp.float32)
    all_pos = jnp.stack([he_pos, sm_pos, fl_pos, px_pos], axis=0)
    best_k = jnp.argmax(all_scs).astype(jnp.int32)
    best_sc = all_scs[best_k]
    return (best_sc > 0.0), all_pos[best_k], best_k, jnp.int32(0), best_sc


def brutal_ai_grenade_throwback_action(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:6330-6343 (tryToPickUpGrenade — live grenade hot-potato throwback):
    When a live primed ground grenade lies within Chebyshev <= 1 of `uid` and `uid` has enough TU to
    scoop it (`PICKUP_TU_COST = 8`) AND throw it back (`floor(max_tu * 25 / 100)`), returns
    `(should_pickup, throwback_target_pos)`:
      - Prefers throwing back onto the closest visible enemy in valid throw arc (zero friendly fire),
      - Else tosses it onto the safest open tile >= 3 tiles away from all allies!
    """
    if (not params.enable_grenade_throwback) or (state.unit_primed_grenade is None):
        return jnp.bool_(False), state.unit_pos[uid]
    h, w = env.height, env.width
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    team = state.unit_team[uid_i]
    pos = state.unit_pos[uid_i]
    throw_tu = get_action_tu_cost(state.unit_max_tu[uid_i], jnp.int32(GRENADE_THROW_TU_PCT))
    need_tu = jnp.int32(PICKUP_TU_COST) + throw_tu
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    cheb = jnp.maximum(jnp.abs(ys - pos[0]), jnp.abs(xs - pos[1]))
    has_live_near = jnp.any(
        (cheb <= 1)
        & (state.ground_grenade_timer >= 0)
        & (state.ground_grenade_owner < 2)
        & (state.terrain != TILE_FULL_WALL)
        & (state.terrain != TILE_DOOR_CLOSED)
    )
    can_scoop = (
        state.unit_alive[uid_i]
        & (~state.unit_is_large[uid_i])
        & (~state.unit_panicked[uid_i])
        & (state.unit_primed_grenade[uid_i] < 0)
        & (state.unit_tu[uid_i] >= need_tu)
        & has_live_near
    )
    def _search_tb(_):
        u_str = get_effective_alien_strength(state.unit_species[uid_i], state.unit_orig_team[uid_i], params) if params.enable_exact_xcom1_rules_and_cqc else params.rules.species_strength[state.unit_species[uid_i]]
        a_alive = state.unit_alive & (state.unit_team == team)
        e_vis = state.unit_alive & (state.unit_team != team) & state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
        flat_coords = jnp.stack([ys.reshape(-1), xs.reshape(-1)], axis=-1)

        def _score_tb(tpos):
            t_val = state.terrain[tpos[0], tpos[1]]
            tile_ok = (t_val != TILE_FULL_WALL) & (t_val != TILE_DOOR_CLOSED)
            d2_self = jnp.sum((tpos - pos) ** 2)
            arc_ok = (
                validate_throw_arc(state.terrain, pos, tpos, u_str, weight=3)
                if params.enable_throw_arc_block
                else (d2_self <= 64)
            )
            ad2 = jnp.sum((state.unit_pos - tpos[None, :]) ** 2, axis=-1)
            safe_a = ~jnp.any(a_alive & (ad2 <= 6))
            ed2 = jnp.sum((state.unit_pos - tpos[None, :]) ** 2, axis=-1)
            e_hit = jnp.sum((e_vis & (ed2 <= 4)).astype(jnp.float32))
            sc = jnp.where(e_hit > 0.0, jnp.float32(100.0) + e_hit * 40.0, jnp.sqrt(jnp.maximum(d2_self.astype(jnp.float32), 1.0)))
            return jnp.where(can_scoop & tile_ok & (d2_self >= 9) & arc_ok & safe_a, sc, jnp.float32(-1e5))

        tb_scs = jax.vmap(_score_tb)(flat_coords)
        best_i = jnp.argmax(tb_scs)
        best_sc = tb_scs[best_i]
        return (best_sc > 0.0), flat_coords[best_i]

    return gcond(
        can_scoop,
        _search_tb,
        lambda _: (jnp.bool_(False), jnp.array([0, 0], dtype=jnp.int32)),
        None,
    )


def brutal_ai_mc_sabotage_unload(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> jnp.ndarray:
    """Port of Xilmi AIModule.cpp:4166-4220 (Mind-Controlled unit weapon disarm sabotage):
    When an MC'd unit (`unit_team != unit_orig_team`) holds a loaded finite-clip weapon, has off-hand
    free, and has >= 8 TU (`UNLOAD_TU_COST`) — returns True to disarm it via `env.step_unload_weapon`
    before control reverts on the next turn!
    """
    if not (params.enable_brutal_ai_v5 and params.enable_carry_and_unload):
        return jnp.bool_(False)
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    wid_raw = state.unit_weapon_id[uid_i]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    clip_sz = params.rules.weapon_clip_size[wid]
    is_mc = state.unit_team[uid_i] != state.unit_orig_team[uid_i]
    off_free = (~state.unit_offhand_occupied[uid_i]) if state.unit_offhand_occupied is not None else jnp.bool_(True)
    _, snap_tu_pct_mc, _ = get_weapon_mode_stats(params, wid, jnp.int32(MODE_SNAP))
    snap_tu = get_action_tu_cost(state.unit_max_tu[uid_i], snap_tu_pct_mc)
    # Disarm if cannot afford another Snap shot OR no enemy is visible to shoot!
    team = state.unit_team[uid_i]
    any_e_vis = jnp.any(state.unit_alive & (state.unit_team != team) & state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]])
    want_disarm = (~any_e_vis) | (state.unit_tu[uid_i] < snap_tu)
    return (
        is_mc
        & state.unit_alive[uid_i]
        & (~state.unit_is_large[uid_i])
        & (~state.unit_panicked[uid_i])
        & (wid_raw >= 0)
        & (clip_sz > 0)
        & (state.unit_ammo[uid_i] > 0)
        & (state.unit_tu[uid_i] >= jnp.int32(UNLOAD_TU_COST))
        & off_free
        & want_disarm
    )


def brutal_ai_blaster_tile_target(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:5589-5742 (brutalBlaster — indirect waypoint ground-tile centroid search):
    Runs `blaster_missile_distance_field` (`BAM_MISSILE` BFS around walls/through open doors) and evaluates
    every reachable tile for maximum 200-power `BLASTER_BLAST_RADIUS (4.0)` `DT_HE` blast efficacy across
    visible enemies (with wall attenuation, SIDE_UNDER armor, 2x2 4x bonus, zero friendly fire, zero Team-0
    civilian harm, Turn-3 alien delay, and AIModule.cpp:5666 evac-zone pity check for aliens)!
    Returns `(should_launch, best_tile_pos (2,), best_score)`.
    """
    if not (params.enable_brutal_ai_v5 and params.enable_blaster_waypoints):
        return jnp.bool_(False), state.unit_pos[uid], jnp.float32(-1e5)
    h, w = env.height, env.width
    rules = params.rules
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    team = state.unit_team[uid_i]
    pos = state.unit_pos[uid_i]
    wid_raw = state.unit_weapon_id[uid_i]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    is_blaster = (wid_raw == WEAPON_BLASTER_LAUNCHER) | (wid_raw == WEAPON_HWP_FUSION)
    tu_aim_b_tbl = rules.weapon_tu_aimed_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_aimed
    tu_cost = get_action_tu_cost(state.unit_max_tu[uid_i], tu_aim_b_tbl[wid])
    has_ammo = (wid_raw >= 0) & ((rules.weapon_clip_size[wid] < 0) | (state.unit_ammo[uid_i] > 0))
    round_num = (state.turn_count // 2) + 1
    early_delay = (
        jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & (round_num < 3)
        if params.enable_exact_alien_ai_rules
        else jnp.bool_(False)
    )
    can_launch = (
        is_blaster
        & state.unit_alive[uid_i]
        & (~state.unit_panicked[uid_i])
        & (tu_cost > 0)
        & (state.unit_tu[uid_i] >= tu_cost)
        & has_ammo
        & (~early_delay)
    )
    e_mask = state.unit_alive & (state.unit_team != team) & (
        jax.vmap(lambda ep, lrg: any_footprint_tile(state.visible[team], ep, lrg))(state.unit_pos, state.unit_is_large)
        if params.enable_large_unit_footprint
        else state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
    )

    def _search_blaster(_):
        power = (rules.weapon_power_exact[wid] if params.enable_exact_species_abilities else rules.weapon_power[wid]).astype(jnp.float32)  # 200.0
        bl_rad_ai = jnp.float32(10.0) if params.enable_exact_zombify_psi_and_blast else jnp.float32(BLASTER_BLAST_RADIUS)
        reach_map = blaster_missile_distance_field(state.terrain, pos, iters=20)
        a_mask = state.unit_alive & (state.unit_team == team)
        e_dmod = get_damage_modifier(params, state.unit_armor_id, jnp.int32(DT_HE))
        e_arm = (
            state.unit_under_armor.astype(jnp.float32)
            if (params.enable_under_armor and state.unit_under_armor is not None)
            else state.unit_armor[:, 1].astype(jnp.float32)
        )
        lg_mult = jnp.where(state.unit_is_large, jnp.float32(2.5), jnp.float32(1.0)) if params.enable_large_unit_footprint else jnp.float32(1.0)
        ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
        flat_coords = jnp.stack([ys.reshape(-1), xs.reshape(-1)], axis=-1)
        e_mask_t = e_mask
        if params.enable_brutal_ai_v11:
            # Xilmi AIModule.cpp:5468: exclude individual enemies already inside a live ticking grenade (r<=2)!
            e_naded_bt = jnp.any(
                (state.ground_grenade_timer[None, :, :] >= 0)
                & ((ys[None, :, :] - state.unit_pos[:, 0:1, None]) ** 2 + (xs[None, :, :] - state.unit_pos[:, 1:2, None]) ** 2 <= 4),
                axis=(1, 2),
            )
            e_mask_t = e_mask_t & (~e_naded_bt)

        def _score_bl_tile(tpos):
            reachable = reach_map[tpos[0], tpos[1]] < jnp.float32(60.0)
            ud = jnp.sqrt(jnp.sum((state.unit_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
            ep = jnp.maximum(0.0, power - 10.0 * ud) if params.enable_exact_zombify_psi_and_blast else (power * jnp.maximum(0.0, 1.0 - 0.20 * ud))
            if params.enable_wall_blast_block:
                ep = jax.vmap(lambda up, bp: ray_blast_attenuation(state.terrain, tpos, up, bp))(state.unit_pos, ep)
            in_r = (ud <= bl_rad_ai + 0.1) & (ep > 0.0)
            if params.enable_large_unit_footprint:
                offs_bl = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                at4_bl = jnp.minimum(jnp.array([h - 1, w - 1], dtype=jnp.int32), state.unit_pos[:, None, :] + offs_bl[None, :, :])
                aact4_bl = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[:, None]
                ad4_bl = jnp.sqrt(jnp.sum((at4_bl - tpos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
                ally_hit = jnp.any(a_mask[:, None] & aact4_bl & (ad4_bl <= bl_rad_ai + 0.3) & (ep[:, None] > 0.0))
            else:
                ally_hit = jnp.any(a_mask & (ud <= bl_rad_ai + 0.3) & (ep > 0.0))
            safe = ~ally_hit
            if params.enable_exact_civilians:
                cd = jnp.sqrt(jnp.sum((state.civ_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                civ_hit = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (cd <= bl_rad_ai + 0.3)
                safe = safe & (~((team == 0) & jnp.any(civ_hit)))
            if params.enable_mission_objectives and state.evac_zone_mask is not None:
                # Xilmi AIModule.cpp:5666: aliens do not blaster-bomb the Skyranger START_POINT on early turns
                pity_evac = (team == 1) & (round_num <= 3) & state.evac_zone_mask[tpos[0], tpos[1]]
                safe = safe & (~pity_evac)
            e_net = jnp.where(e_mask_t & in_r, jnp.maximum(0.0, ep * e_dmod - e_arm) * lg_mult, jnp.float32(0.0))
            n_hit = jnp.sum((e_mask_t & in_r & (e_net > 0.0)).astype(jnp.float32))
            tot_dmg = jnp.sum(e_net) * (1.0 + 0.35 * jnp.maximum(0.0, n_hit - 1.0))
            ok = can_launch & reachable & safe & (tot_dmg > 25.0)
            return jnp.where(ok, tot_dmg, jnp.float32(-1e5))

        bl_scs = jax.vmap(_score_bl_tile)(flat_coords)
        best_i = jnp.argmax(bl_scs)
        best_sc = bl_scs[best_i]
        return (best_sc > 0.0), flat_coords[best_i], best_sc

    return gcond(
        can_launch & jnp.any(e_mask),
        _search_blaster,
        lambda _: (jnp.bool_(False), jnp.array([0, 0], dtype=jnp.int32), jnp.float32(-1e5)),
        None,
    )


def brutal_ai_blind_fire_tile(
    env: JaxComEnv,
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Port of Xilmi AIModule.cpp:5874-5970 (AIModule::blindFire):
    Finds the closest unseen remembered enemy tile (from last_seen_enemy >= 0.25 or per-unit intelligence memory),
    deprioritizes tiles already inside a live ticking grenade (dist * 5.0, L5944), verifies zero friendly fire
    along the ballistic cone (projectileMayHarmFriends, L6268) and clear terrain path, and picks Auto (d <= 7)
    or Snap fire mode for `env.step_free_fire`.
    Returns `(should_fire, target_pos (2,), fire_mode)`.
    """
    if not (params.enable_brutal_ai_v7 and params.enable_free_fire):
        return jnp.bool_(False), state.unit_pos[uid], jnp.int32(MODE_SNAP)
    h, w = env.height, env.width
    rules = params.rules
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    team = state.unit_team[uid_i]
    pos = state.unit_pos[uid_i]
    wid_raw = state.unit_weapon_id[uid_i]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    max_tu = state.unit_max_tu[uid_i]
    tu = state.unit_tu[uid_i]
    _, snap_tu_pct_bf, _ = get_weapon_mode_stats(params, wid, jnp.int32(MODE_SNAP))
    snap_tu = get_action_tu_cost(max_tu, snap_tu_pct_bf)
    auto_tu = get_action_tu_cost(max_tu, rules.weapon_tu_auto[wid])
    has_ammo = (wid_raw >= 0) & ((rules.weapon_clip_size[wid] < 0) | (state.unit_ammo[uid_i] > 0))
    can_shoot = (
        state.unit_alive[uid_i]
        & (~state.unit_panicked[uid_i])
        & (snap_tu > 0)
        & (tu >= snap_tu)
        & has_ammo
    )
    max_r = rules.weapon_max_range[wid].astype(jnp.float32)
    aoe_r_bf = rules.weapon_blast_radius[wid] if (params.enable_brutal_ai_v9 and params.enable_exact_aoe_weapons) else jnp.float32(0.0)
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    # Candidate remembered tiles: last_seen_enemy >= 0.25 OR unit_known_enemy_pos (when memory > 0)
    cand_map = (state.last_seen_enemy[team] >= jnp.float32(0.25)) & (state.terrain == TILE_OPEN)
    if params.enable_exact_spotting_memory and state.unit_known_enemy_turns is not None and state.unit_known_enemy_pos is not None:
        has_um = state.unit_known_enemy_turns[uid_i] > 0
        ump = state.unit_known_enemy_pos[uid_i].astype(jnp.int32)
        cand_map = cand_map | (has_um & (ys == ump[0]) & (xs == ump[1]))
    # Exclude tiles with a currently visible alive enemy (those use direct fire, not blindFire!)
    vis_e_grid = jnp.zeros((h, w), dtype=jnp.bool_)
    e_vis_u = state.unit_alive & (state.unit_team != team) & state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
    vis_e_grid = vis_e_grid.at[state.unit_pos[:, 0], state.unit_pos[:, 1]].max(e_vis_u)
    cand_map = cand_map & (~vis_e_grid)
    if params.enable_brutal_ai_v9:
        # P1-9: NEVER blind-fire at a visibly EMPTY smoke-free floor tile!
        cand_map = cand_map & ((state.smoke > 0) | (~state.visible[team]))
    def _search_bf(_):
        flat_coords = jnp.stack([ys.reshape(-1), xs.reshape(-1)], axis=-1)
        ally_mask = state.unit_alive & (state.unit_team == team) & (jnp.arange(state.unit_alive.shape[0], dtype=jnp.int32) != uid_i)
        all_ally_m = state.unit_alive & (state.unit_team == team)
        is_arc = rules.weapon_arcing[wid] if (params.enable_exact_aoe_weapons or params.enable_arcing_shots) else jnp.bool_(False)
        ec_bf = EW.state_code(state).reshape(-1) if (params.enable_edge_walls and state.edge_w is not None) else None

        def _eval_bf_tile(tpos):
            ok_c = cand_map[tpos[0], tpos[1]]
            vec = (tpos - pos).astype(jnp.float32)
            dist = jnp.sqrt(jnp.maximum(jnp.sum(vec * vec), jnp.float32(1e-4)))
            in_r = (dist >= jnp.float32(1.0)) & (dist <= max_r)
            # Check solid wall blocking path between pos and tpos
            ts = jnp.arange(1, 13, dtype=jnp.float32) / jnp.float32(13.0)
            sy = jnp.clip(jnp.round(pos[0].astype(jnp.float32) + ts * vec[0]).astype(jnp.int32), 0, h - 1)
            sx = jnp.clip(jnp.round(pos[1].astype(jnp.float32) + ts * vec[1]).astype(jnp.int32), 0, w - 1)
            t_s = state.terrain[sy, sx]
            wall_blk = jnp.any((t_s == TILE_FULL_WALL) | (t_s == TILE_DOOR_CLOSED))
            if ec_bf is not None:
                wall_blk = wall_blk | EW.los_edge_blocked(ec_bf, w, h, pos[0] * w + pos[1], tpos[0] * w + tpos[1])
            # Check no alive ally inside ballistic dispersion cone (Xilmi L6268 projectileMayHarmFriends)
            u_dir = vec / dist
            a_rel = (state.unit_pos - pos[None, :]).astype(jnp.float32)
            a_proj = a_rel[:, 0] * u_dir[0] + a_rel[:, 1] * u_dir[1]
            a_perp = jnp.abs(a_rel[:, 0] * u_dir[1] - a_rel[:, 1] * u_dir[0])
            cone_r = jnp.maximum(jnp.float32(0.85), a_proj * jnp.float32(0.16))
            ally_in_line = jnp.any(ally_mask & (~is_arc) & (a_proj > 0.3) & (a_proj < dist + 1.5) & (a_perp <= cone_r))
            if params.enable_brutal_ai_v9:
                # P1-9: also check AOE blast radius friendly fire (including self!) around tpos
                a_d_t = jnp.sqrt(jnp.sum((state.unit_pos - tpos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                ally_in_aoe = (aoe_r_bf > 0.0) & jnp.any(all_ally_m & (a_d_t <= aoe_r_bf + jnp.float32(0.3)))
                ally_in_line = ally_in_line | ally_in_aoe
            # Xilmi AIModule.cpp:5944: deprioritize tiles already inside a live ticking grenade (dist * 5.0)!
            naded = jnp.any(
                (state.ground_grenade_timer >= 0)
                & ((ys - tpos[0]) ** 2 + (xs - tpos[1]) ** 2 <= 4)
            )
            eff_dist = jnp.where(naded, dist * jnp.float32(5.0), dist)
            valid = can_shoot & ok_c & in_r & (~wall_blk) & (~ally_in_line)
            return jnp.where(valid, eff_dist, jnp.float32(1e5))

        eff_dists = jax.vmap(_eval_bf_tile)(flat_coords)
        best_i = jnp.argmin(eff_dists)
        return eff_dists[best_i], flat_coords[best_i]

    best_d, best_pos = gcond(
        can_shoot & jnp.any(cand_map),
        _search_bf,
        lambda _: (jnp.float32(1e5), jnp.array([0, 0], dtype=jnp.int32)),
        None,
    )
    real_d = jnp.sqrt(jnp.sum((best_pos - pos).astype(jnp.float32) ** 2))
    use_auto = (auto_tu > 0) & (tu >= auto_tu) & (real_d <= jnp.float32(7.0)) & ((rules.weapon_clip_size[wid] < 0) | (state.unit_ammo[uid_i] >= 3))
    mode = jnp.where(use_auto, jnp.int32(MODE_AUTO), jnp.int32(MODE_SNAP))
    return (best_d < jnp.float32(1e4)), best_pos, mode


def brutal_ai_drop_weapon_for_ally(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> jnp.ndarray:
    """OpenXcom xcom1/inventories.rul:22 & Xilmi AIModule.cpp:6815:
    Returns bool whether `uid` should execute `step_drop_weapon` (2 TU):
    - When `enable_secondary_inventory` holds a loaded secondary weapon AND primary clip is dry (with 0 spare clips)
      to immediately shed heavy primary encumbrance & draw the secondary weapon; OR
    - When holding a loaded secondary AND standing adjacent to an unarmed ally (`ammo==0, spare_clips==0`)!
    """
    if not params.enable_oxce_rf_threshold_and_killer_reveal:
        return jnp.bool_(False)
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    rules = params.rules
    wid_raw = state.unit_weapon_id[uid_i]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    team = state.unit_team[uid_i]
    pos = state.unit_pos[uid_i]
    can_drop = (
        state.unit_alive[uid_i]
        & (~state.unit_is_large[uid_i])
        & (~state.unit_panicked[uid_i])
        & (wid_raw >= 0)
        & (state.unit_tu[uid_i] >= jnp.int32(2))
    )
    has_sec_loaded = jnp.bool_(False)
    if params.enable_secondary_inventory and state.unit_sec_weapon_id is not None and state.unit_sec_ammo is not None:
        sw = state.unit_sec_weapon_id[uid_i].astype(jnp.int32)
        sw_c = jnp.clip(sw, 0, rules.weapon_clip_size.shape[0] - 1)
        has_sec_loaded = (sw >= 0) & ((rules.weapon_clip_size[sw_c] < 0) | (state.unit_sec_ammo[uid_i] > 0))
    pri_dry = (wid_raw >= 0) & (rules.weapon_clip_size[wid] > 0) & (state.unit_ammo[uid_i] <= 0) & (state.unit_spare_clips[uid_i] <= 0)
    # Shed dry heavy primary when carrying a loaded secondary weapon!
    shed_dry = has_sec_loaded & pri_dry
    # Or pass spare loaded primary to an adjacent unarmed teammate when we also hold a loaded secondary!
    n_u = state.unit_alive.shape[0]
    a_wids_raw = state.unit_weapon_id
    a_wids_c = jnp.maximum(jnp.int32(0), a_wids_raw)
    a_unarmed = (
        state.unit_alive
        & (state.unit_team == team)
        & (jnp.arange(n_u, dtype=jnp.int32) != uid_i)
        & (~state.unit_is_large)
        & ((a_wids_raw < 0) | ((rules.weapon_clip_size[a_wids_c] > 0) & (state.unit_ammo <= 0) & (state.unit_spare_clips <= 0)))
    )
    a_adj = jnp.maximum(jnp.abs(state.unit_pos[:, 0] - pos[0]), jnp.abs(state.unit_pos[:, 1] - pos[1])) <= 1
    pri_loaded = (wid_raw >= 0) & ((rules.weapon_clip_size[wid] < 0) | (state.unit_ammo[uid_i] > 0))
    pass_to_ally = has_sec_loaded & pri_loaded & jnp.any(a_unarmed & a_adj)
    return can_drop & (shed_dry | pass_to_ally)


def brutal_ai_should_preprime(
    state: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
) -> jnp.ndarray:
    """Xilmi AIModule.cpp:3679-3702 (`Options::allowPreprime` safe-distance grenade pre-priming):
    Returns bool whether `uid` should pre-prime an HE grenade (`step_prime_grenade(fuse=0)`) so that
    on the next turn it can peek and throw for only 25% TU!
    Conditions:
      - `enable_brutal_ai_v8=True` and `enable_carry_and_unload=True` (`unit_primed_grenade is not None`)
      - NOT `enable_static_lamps_and_oxce_hand_detonation` (`!getExplodeInventory()`, L3679 — never blow up in hand!)
      - Alive, 1x1, non-panicked, NOT mind-controlled (`!IAmMindControlled`), holds unprimed HE grenade
      - At safe distance (not visible to any live enemy) and has TU >= 50% prime cost
      - Honors Turn-3 alien grenade delay under `enable_exact_alien_ai_rules`!
    """
    if (not params.enable_brutal_ai_v8) or (state.unit_primed_grenade is None):
        return jnp.bool_(False)
    if params.enable_static_lamps_and_oxce_hand_detonation:
        # AIModule.cpp:3679: !_unit->getGrenadeFromBelt()->getRules()->getExplodeInventory()
        return jnp.bool_(False)
    uid_i = jnp.asarray(uid, dtype=jnp.int32)
    team = state.unit_team[uid_i]
    opp = 1 - team
    pos = state.unit_pos[uid_i]
    prime_tu = get_action_tu_cost(state.unit_max_tu[uid_i], jnp.int32(50))
    if params.enable_brutal_ai_v9:
        # P0-4: Strictly FoW-legal safe distance (no state.visible[opp] cheat!), +4 TU belt draw,
        # and avoid -20% 2H off-hand accuracy self-sabotage on two-handed riflemen/snipers!
        if params.enable_oxce_rf_threshold_and_killer_reveal:
            prime_tu = prime_tu + jnp.int32(4)
        e_vis_pp = state.unit_alive & (state.unit_team != team) & state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
        e_d2_pp = jnp.sum((state.unit_pos - pos[None, :]) ** 2, axis=-1)
        safe_dist = ~jnp.any(e_vis_pp & (e_d2_pp <= 196))
        wid_pp = state.unit_weapon_id[uid_i]
        no_2h_pen = ~(jnp.bool_(params.enable_exact_accuracy) & (wid_pp >= 0) & params.rules.weapon_two_handed[jnp.maximum(jnp.int32(0), wid_pp)])
        safe_dist = safe_dist & no_2h_pen
    else:
        safe_dist = ~state.visible[opp, pos[0], pos[1]]
    not_mc = state.unit_team[uid_i] == state.unit_orig_team[uid_i]
    round_num = (state.turn_count // 2) + 1
    early_al = jnp.asarray(params.enable_exact_alien_ai_rules, dtype=jnp.bool_) & jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & (round_num < 3)
    return (
        state.unit_alive[uid_i]
        & (~state.unit_is_large[uid_i])
        & (~state.unit_panicked[uid_i])
        & not_mc
        & (~early_al)
        & safe_dist
        & (state.unit_he_grenades[uid_i] > 0)
        & (state.unit_primed_grenade[uid_i] < 0)
        & (state.unit_tu[uid_i] >= prime_tu)
    )


# ---------------------------------------------------------------------------
# Unified Pure-JAX Extended Brutal AI Dispatcher (Batch 19.3: enable_brutal_ai_v10)
# ---------------------------------------------------------------------------
EXT_ACTION_BASE = 0
EXT_ACTION_THROWBACK = 1
EXT_ACTION_MC_UNLOAD = 2
EXT_ACTION_BLASTER_TILE = 3
EXT_ACTION_THROW_TILE = 4
EXT_ACTION_C4 = 5
EXT_ACTION_FREE_FIRE = 6
EXT_ACTION_BLIND_FIRE = 7
EXT_ACTION_MIND_PROBE = 8
EXT_ACTION_CARRY_BODY = 9
EXT_ACTION_DROP_WEAPON = 10
EXT_ACTION_PREPRIME = 11
EXT_ACTION_MOVE_EX = 12


def brutal_ai_extended_action(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    omniscient: bool = False,
    action_mask: jnp.ndarray | None = None,
    core_mode: bool | None = None,
    difficulty: str | None = None,
) -> dict[str, jnp.ndarray]:
    """Unified pure-JAX Xilmi Brutal-OXCE action planner coordinating `brutal_ai_action` with all
    extended environment APIs (`step_pickup_grenade`, `step_unload_weapon`, `step_throw_tile`,
    `step_c4_throw`, `step_free_fire`, `step_mind_probe`, `step_carry_body`, `step_drop_weapon`,
    `step_prime_grenade`, and `step_move_ex`).

    100% `jax.jit` and `jax.vmap` compatible! When `enable_brutal_ai_v10=False` or `core_mode=True`,
    returns `EXT_ACTION_BASE` wrapping `brutal_ai_action` directly.
    """
    _is_core = core_mode if core_mode is not None else bool(getattr(params, "core_mode", False))
    base_act = brutal_ai_action(
        env, key, state, params, omniscient=omniscient, action_mask=action_mask,
        core_mode=_is_core, difficulty=difficulty,
    )
    n = env.units_per_team
    stride = env.actions_per_unit
    end_act = env.end_turn_action
    team = state.active_team
    # P0-1: Use env._get_slot_maps so local_u == base_act // stride ALWAYS matches env.step() under MC / Zombification!
    ally_ids, _ = env._get_slot_maps(state, params, team)
    ally_is_own_ext = (state.unit_team[ally_ids] == team) if (params.enable_exact_mind_control or params.enable_exact_zombification) else jnp.ones((n,), dtype=jnp.bool_)
    is_end = base_act >= end_act
    local_u = jnp.where(
        is_end,
        jnp.argmax(jnp.where(state.unit_alive[ally_ids] & ally_is_own_ext & (~state.unit_panicked[ally_ids]), state.unit_tu[ally_ids], jnp.int32(-1))),
        base_act // stride,
    )
    uid = ally_ids[jnp.clip(local_u, 0, n - 1)]
    local_a = jnp.where(is_end, jnp.int32(-1), base_act % stride)
    z_pos = state.unit_pos[uid]
    z_i = jnp.int32(0)
    z_b = jnp.bool_(False)
    if _is_core or not (params.enable_brutal_ai_v10 or params.enable_brutal_ai_v11):
        return {
            "kind": jnp.int32(EXT_ACTION_BASE),
            "base_action": base_act,
            "uid": uid,
            "target_pos": z_pos,
            "target_uid": z_i,
            "mode": z_i,
            "item_type": z_i,
            "fuse": z_i,
            "move_dir": z_i,
            "run": z_b,
            "strafe": z_b,
            "sneak": z_b,
        }

    # Evaluate extended Xilmi planners in strict tactical priority order
    if params.enable_brutal_ai_v11:
        # Xilmi AIModule.cpp:3679, 4166, 6330: Squad-wide scan across ALL ready allies so urgent
        # throwback / hot-grenade dump / MC-unload / end-of-turn pre-prime never get starved by another unit's move!
        ready_sq = state.unit_alive[ally_ids] & ally_is_own_ext & (~state.unit_panicked[ally_ids])
        tb_flags_sq, tb_pos_sq = jax.vmap(lambda au: brutal_ai_grenade_throwback_action(env, state, params, au))(ally_ids)
        tb_flags_sq = ready_sq & tb_flags_sq
        do_tb = jnp.any(tb_flags_sq)
        tb_k = jnp.argmax(tb_flags_sq.astype(jnp.int32))
        tb_uid = ally_ids[tb_k]
        tb_pos = tb_pos_sq[tb_k]

        if state.unit_primed_grenade is not None:
            th_tu_sq = jax.vmap(lambda mt: get_action_tu_cost(mt, jnp.int32(GRENADE_THROW_TU_PCT)))(state.unit_max_tu[ally_ids])
            hot_sq = ready_sq & (~state.unit_is_large[ally_ids]) & (state.unit_primed_grenade[ally_ids] == 0) & (state.unit_tu[ally_ids] >= th_tu_sq)
            holding_hot = jnp.any(hot_sq)
            hd_uid = jnp.where(holding_hot, ally_ids[jnp.argmax(hot_sq.astype(jnp.int32))], uid)
        else:
            holding_hot = jnp.bool_(False)
            hd_uid = uid

        mc_sq = ready_sq & jax.vmap(lambda au: brutal_ai_mc_sabotage_unload(state, params, au))(ally_ids)
        do_mc_un = jnp.any(mc_sq)
        mc_uid = ally_ids[jnp.argmax(mc_sq.astype(jnp.int32))]

        pre_sq = ready_sq & jax.vmap(lambda au: brutal_ai_should_preprime(state, params, au))(ally_ids)
        do_pre_sq = is_end & jnp.any(pre_sq)
        pre_uid = ally_ids[jnp.argmax(pre_sq.astype(jnp.int32))]
    else:
        tb_pickup, tb_pos = brutal_ai_grenade_throwback_action(env, state, params, uid)
        do_tb = jnp.asarray(tb_pickup, dtype=jnp.bool_)
        tb_uid = uid
        throw_tu_hd = get_action_tu_cost(state.unit_max_tu[uid], jnp.int32(GRENADE_THROW_TU_PCT))
        holding_hot = (
            (state.unit_primed_grenade[uid] == 0)
            & state.unit_alive[uid]
            & (~state.unit_is_large[uid])
            & (~state.unit_panicked[uid])
            & (state.unit_tu[uid] >= throw_tu_hd)
            if (state.unit_primed_grenade is not None)
            else jnp.bool_(False)
        )
        hd_uid = uid
        do_mc_un = brutal_ai_mc_sabotage_unload(state, params, uid)
        mc_uid = uid
        do_pre_sq = is_end & brutal_ai_should_preprime(state, params, uid)
        pre_uid = uid

    # P0-6: If holding a live primed grenade (fuse==0), safely toss it at an enemy or >= 3 tiles away from allies!
    if state.unit_primed_grenade is not None:
        def _search_hot_dump(_):
            ys_hd, xs_hd = jnp.meshgrid(jnp.arange(env.height, dtype=jnp.int32), jnp.arange(env.width, dtype=jnp.int32), indexing="ij")
            fc_hd = jnp.stack([ys_hd.reshape(-1), xs_hd.reshape(-1)], axis=-1)
            hd_pos_u = state.unit_pos[hd_uid]
            u_str_hd = get_effective_alien_strength(state.unit_species[hd_uid], state.unit_orig_team[hd_uid], params) if params.enable_exact_xcom1_rules_and_cqc else params.rules.species_strength[state.unit_species[hd_uid]]
            a_al_hd = state.unit_alive & (state.unit_team == team)
            e_v_hd = state.unit_alive & (state.unit_team != team) & state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
            def _score_dump(tp):
                tv = state.terrain[tp[0], tp[1]]
                ok_t = (tv != TILE_FULL_WALL) & (tv != TILE_DOOR_CLOSED)
                d2s = jnp.sum((tp - hd_pos_u) ** 2)
                arc_hd = validate_throw_arc(state.terrain, hd_pos_u, tp, u_str_hd, weight=3) if params.enable_throw_arc_block else (d2s <= 64)
                safe_hd = ~jnp.any(a_al_hd & (jnp.sum((state.unit_pos - tp[None, :]) ** 2, axis=-1) <= 6))
                eh_hd = jnp.sum((e_v_hd & (jnp.sum((state.unit_pos - tp[None, :]) ** 2, axis=-1) <= 4)).astype(jnp.float32))
                sc_hd = jnp.where(eh_hd > 0.0, jnp.float32(100.0) + eh_hd * 40.0, jnp.sqrt(jnp.maximum(d2s.astype(jnp.float32), 1.0)))
                return jnp.where(holding_hot & ok_t & (d2s >= 9) & arc_hd & safe_hd, sc_hd, jnp.float32(-1e5))
            hd_scs = jax.vmap(_score_dump)(fc_hd)
            hd_bi = jnp.argmax(hd_scs)
            return holding_hot & (hd_scs[hd_bi] > 0.0), fc_hd[hd_bi]

        do_hot_dump, hot_dump_pos = gcond(
            holding_hot,
            _search_hot_dump,
            lambda _: (jnp.bool_(False), jnp.array([0, 0], dtype=jnp.int32)),
            None,
        )
    else:
        do_hot_dump = jnp.bool_(False)
        hot_dump_pos = z_pos

    do_blaster, bl_pos, _ = brutal_ai_blaster_tile_target(env, state, params, uid)
    do_throw, th_pos, th_item, th_fuse, th_sc = brutal_ai_throw_tile_action(env, state, params, uid)
    do_c4, c4_pos, c4_fuse = brutal_ai_c4_breach_target(env, state, params, uid)
    do_ff, ff_pos, ff_mode = brutal_ai_free_fire_target(env, state, params, uid)
    do_bf, bf_pos, bf_mode = brutal_ai_blind_fire_tile(env, state, params, uid)
    do_mp, mp_tgt = brutal_ai_mind_probe_target(env, state, params, uid)
    do_cb = brutal_ai_carry_body_action(env, state, params, uid)
    do_drop = brutal_ai_drop_weapon_for_ally(state, params, uid)
    do_pre = do_pre_sq

    # Movement modifiers (Run / Strafe / Sneak) when base_act is a directional move 0..7
    is_base_move = (~is_end) & (local_a >= 0) & (local_a < 8)
    m_dir = jnp.where(is_base_move, local_a, jnp.int32(0))
    m_ny = jnp.clip(z_pos[0] + DIR_DY[m_dir], 0, env.height - 1)
    m_nx = jnp.clip(z_pos[1] + DIR_DX[m_dir], 0, env.width - 1)
    m_npos = jnp.array([m_ny, m_nx], dtype=jnp.int32)
    is_move_open = is_base_move & (state.terrain[m_ny, m_nx] == TILE_OPEN)
    # P0-8: verify exact strafe (+1 TU) affordability before upgrading base move to step_move_ex(strafe=True)!
    if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
        m_orth = jnp.where(state.unit_is_flying[uid], jnp.int32(4), jnp.maximum(jnp.int32(4), state.terrain_tu_cost[m_ny, m_nx].astype(jnp.int32)))
        m_base_tu = jnp.where((m_dir % 2) == 1, (m_orth * 3) // 2, m_orth)
    else:
        m_base_tu = jnp.where((m_dir % 2) == 1, jnp.int32(6), jnp.int32(4))
    m_stand_tu = jnp.where(state.unit_kneeling[uid], jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
    m_climb_tu = jnp.where(
        jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (~state.unit_is_flying[uid]) & (state.terrain_elev[m_ny, m_nx] > state.terrain_elev[z_pos[0], z_pos[1]]),
        jnp.int32(2), jnp.int32(0),
    )
    can_afford_strafe = state.unit_tu[uid] >= (m_base_tu + m_stand_tu + m_climb_tu + jnp.int32(1))
    e_vis_ext = state.unit_alive & (state.unit_team != team) & state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
    e_d_ext = jnp.sqrt(jnp.sum((state.unit_pos - z_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
    min_e_d = jnp.min(jnp.where(e_vis_ext, e_d_ext, jnp.float32(99.0)))
    near_e_pos = state.unit_pos[jnp.argmin(jnp.where(e_vis_ext, e_d_ext, jnp.float32(99.0)))]
    near_e_dir = direction_from_delta(near_e_pos[0] - z_pos[0], near_e_pos[1] - z_pos[1])
    want_run = is_move_open & brutal_ai_want_to_run(state, params, uid, jnp.any(e_vis_ext), min_e_d)
    want_strafe = is_move_open & (~want_run) & can_afford_strafe & brutal_ai_should_strafe(state, params, uid, m_dir, near_e_dir, jnp.any(e_vis_ext))
    want_sneak = is_move_open & brutal_ai_should_sneak(state, uid, m_npos, params)
    do_move_ex = is_move_open & (want_run | want_strafe | want_sneak)

    # Don't override high-value direct shots/grenades/melee (or live-grenade escape!) with lower-priority utility/blind-fire
    is_base_combat = (~is_end) & (local_a >= 11) & (local_a < 11 + 4 * n)
    ys_ext, xs_ext = jnp.meshgrid(jnp.arange(env.height, dtype=jnp.int32), jnp.arange(env.width, dtype=jnp.int32), indexing="ij")
    in_live_nade_ext = jnp.any((state.ground_grenade_timer >= 0) & ((ys_ext - z_pos[0]) ** 2 + (xs_ext - z_pos[1]) ** 2 <= 4))
    escaping_nade = is_base_move & in_live_nade_ext
    do_bf_ok = do_bf & (~is_base_combat) & (~escaping_nade)
    do_ff_ok = do_ff & (~is_base_combat) & (~escaping_nade) & (~do_bf_ok)
    do_mp_ok = do_mp & (~is_base_combat) & (~escaping_nade)
    do_cb_ok = do_cb & (~is_base_combat) & (~escaping_nade)
    do_drop_ok = do_drop & (~is_base_combat) & (~escaping_nade)
    # P1-11: Weak flare/smoke/prox never overrides lethal combat or live-grenade escape!
    do_throw_ok = do_throw & (~escaping_nade) & ((~is_base_combat) | ((th_item == THROW_ITEM_HE) & (th_sc >= jnp.float32(45.0))))

    kind = jnp.int32(EXT_ACTION_BASE)
    act_uid = uid
    t_pos = z_pos
    t_uid = z_i
    mode_o = jnp.int32(MODE_SNAP)
    item_o = z_i
    fuse_o = z_i

    kind = jnp.where(do_move_ex, jnp.int32(EXT_ACTION_MOVE_EX), kind)
    kind = jnp.where(do_pre, jnp.int32(EXT_ACTION_PREPRIME), kind)
    act_uid = jnp.where(do_pre, pre_uid, act_uid)
    kind = jnp.where(do_drop_ok, jnp.int32(EXT_ACTION_DROP_WEAPON), kind)
    act_uid = jnp.where(do_drop_ok, uid, act_uid)
    kind = jnp.where(do_cb_ok, jnp.int32(EXT_ACTION_CARRY_BODY), kind)
    act_uid = jnp.where(do_cb_ok, uid, act_uid)

    kind = jnp.where(do_mp_ok, jnp.int32(EXT_ACTION_MIND_PROBE), kind)
    act_uid = jnp.where(do_mp_ok, uid, act_uid)
    t_uid = jnp.where(do_mp_ok, mp_tgt, t_uid)

    kind = jnp.where(do_ff_ok, jnp.int32(EXT_ACTION_FREE_FIRE), kind)
    act_uid = jnp.where(do_ff_ok, uid, act_uid)
    t_pos = jnp.where(do_ff_ok, ff_pos, t_pos)
    mode_o = jnp.where(do_ff_ok, ff_mode, mode_o)

    kind = jnp.where(do_bf_ok, jnp.int32(EXT_ACTION_BLIND_FIRE), kind)
    act_uid = jnp.where(do_bf_ok, uid, act_uid)
    t_pos = jnp.where(do_bf_ok, bf_pos, t_pos)
    mode_o = jnp.where(do_bf_ok, bf_mode, mode_o)

    kind = jnp.where(do_c4 & (~escaping_nade), jnp.int32(EXT_ACTION_C4), kind)
    act_uid = jnp.where(do_c4 & (~escaping_nade), uid, act_uid)
    t_pos = jnp.where(do_c4 & (~escaping_nade), c4_pos, t_pos)
    fuse_o = jnp.where(do_c4 & (~escaping_nade), c4_fuse, fuse_o)

    kind = jnp.where(do_throw_ok, jnp.int32(EXT_ACTION_THROW_TILE), kind)
    act_uid = jnp.where(do_throw_ok, uid, act_uid)
    t_pos = jnp.where(do_throw_ok, th_pos, t_pos)
    item_o = jnp.where(do_throw_ok, th_item, item_o)
    fuse_o = jnp.where(do_throw_ok, th_fuse, fuse_o)

    kind = jnp.where(do_blaster & (~escaping_nade), jnp.int32(EXT_ACTION_BLASTER_TILE), kind)
    act_uid = jnp.where(do_blaster & (~escaping_nade), uid, act_uid)
    t_pos = jnp.where(do_blaster & (~escaping_nade), bl_pos, t_pos)

    kind = jnp.where(do_mc_un, jnp.int32(EXT_ACTION_MC_UNLOAD), kind)
    act_uid = jnp.where(do_mc_un, mc_uid, act_uid)

    # P0-6: Hot held fuse==0 grenade dump uses EXT_ACTION_THROWBACK with item_o=0 -> step_throw_tile(HE)!
    kind = jnp.where(do_hot_dump, jnp.int32(EXT_ACTION_THROWBACK), kind)
    act_uid = jnp.where(do_hot_dump, hd_uid, act_uid)
    t_pos = jnp.where(do_hot_dump, hot_dump_pos, t_pos)
    item_o = jnp.where(do_hot_dump, jnp.int32(0), item_o)

    kind = jnp.where(do_tb, jnp.int32(EXT_ACTION_THROWBACK), kind)
    act_uid = jnp.where(do_tb, tb_uid, act_uid)
    t_pos = jnp.where(do_tb, tb_pos, t_pos)
    item_o = jnp.where(do_tb, jnp.int32(1), item_o)

    return {
        "kind": kind,
        "base_action": base_act,
        "uid": act_uid,
        "target_pos": t_pos,
        "target_uid": t_uid,
        "mode": mode_o,
        "item_type": item_o,
        "fuse": fuse_o,
        "move_dir": m_dir,
        "run": want_run,
        "strafe": want_strafe,
        "sneak": want_sneak,
    }


def step_brutal_ai_extended(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    omniscient: bool = False,
):
    """Execute one full Brutal AI step (base + extended OpenXcom actions) cleanly under `jax.jit` & `jax.vmap`
    using batch-skipping `gwhen` (so branches unselected by any game in the batch cost zero execution time!).
    Returns `(obs, next_state, reward, done, plan)`.
    """
    k_plan, k_step = jax.random.split(key)
    plan = brutal_ai_extended_action(env, k_plan, state, params, omniscient=omniscient)
    uid = plan["uid"]
    tpos = plan["target_pos"]
    kind = plan["kind"]

    def _strip(res):
        return res[0], res[1], res[2], res[3]

    # Run base step only for games selecting EXT_ACTION_BASE (or fallback placeholder carry)
    init_carry = (env.get_obs(state, params), state, jnp.zeros((2,), dtype=jnp.float32), state.done)

    def _apply(carry, pred, fn):
        return gwhen(pred, lambda _: fn(state), carry)

    carry = _apply(init_carry, kind == EXT_ACTION_BASE, lambda st: _strip(env.step(k_step, st, plan["base_action"], params)))
    carry = _apply(carry, (kind == EXT_ACTION_THROWBACK) & (plan["item_type"] == 1), lambda st: _strip(env.step_pickup_grenade(k_step, st, uid, params)))
    carry = _apply(carry, (kind == EXT_ACTION_THROWBACK) & (plan["item_type"] != 1), lambda st: _strip(env.step_throw_tile(k_step, st, uid, tpos, jnp.int32(THROW_ITEM_HE), jnp.int32(0), params)))
    carry = _apply(carry, kind == EXT_ACTION_MC_UNLOAD, lambda st: _strip(env.step_unload_weapon(k_step, st, uid, params)))
    carry = _apply(carry, kind == EXT_ACTION_BLASTER_TILE, lambda st: _strip(env.step_free_fire(k_step, st, uid, tpos, jnp.int32(MODE_AIMED), params)))
    carry = _apply(carry, kind == EXT_ACTION_THROW_TILE, lambda st: _strip(env.step_throw_tile(k_step, st, uid, tpos, plan["item_type"], plan["fuse"], params)))
    carry = _apply(carry, kind == EXT_ACTION_C4, lambda st: _strip(env.step_c4_throw(k_step, st, uid, tpos, plan["fuse"], params)))
    carry = _apply(carry, (kind == EXT_ACTION_FREE_FIRE) | (kind == EXT_ACTION_BLIND_FIRE), lambda st: _strip(env.step_free_fire(k_step, st, uid, tpos, plan["mode"], params)))
    carry = _apply(carry, kind == EXT_ACTION_MIND_PROBE, lambda st: _strip(env.step_mind_probe(k_step, st, uid, plan["target_uid"], params)))
    carry = _apply(carry, kind == EXT_ACTION_CARRY_BODY, lambda st: _strip(env.step_carry_body(k_step, st, uid, params)))
    carry = _apply(carry, kind == EXT_ACTION_DROP_WEAPON, lambda st: _strip(env.step_drop_weapon(k_step, st, uid, params)))
    carry = _apply(carry, kind == EXT_ACTION_PREPRIME, lambda st: _strip(env.step_prime_grenade(k_step, st, uid, jnp.int32(0), params)))
    carry = _apply(carry, kind == EXT_ACTION_MOVE_EX, lambda st: _strip(env.step_move_ex(k_step, st, uid, plan["move_dir"], plan["run"], plan["strafe"], params, sneak=plan["sneak"])))
    obs, next_state, reward, done = carry
    return obs, next_state, reward, done, plan
