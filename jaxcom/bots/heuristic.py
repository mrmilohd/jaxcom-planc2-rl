"""Pure-JAX, vmap-able scripted heuristic policies for benchmarking and league anchors.

Includes:
1. random_bot: Uniform over legal actions (low probability on premature END_TURN).
2. greedy_bot: Advances toward nearest visible/remembered enemy and takes highest-value shots.
3. tactical_bot: Inspired by OpenXcom AIModule.cpp — seeks cover adjacent tiles, kneels to fire
   (+15% acc), prefers flanking/low-HP kills, and intentionally reserves TUs for Reaction Fire!
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxcom.state import EnvParams, EnvState, TILE_DOOR_CLOSED
from jaxcom.env import JaxComEnv
from jaxcom.mechanics.los import DIR_DY, DIR_DX, is_adjacent_to_cover, fast_has_los, pack_tile_bitmask
from jaxcom.mechanics.combat import get_action_tu_cost


def random_bot_action(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    action_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Uniform random legal action (avoids immediate END_TURN while non-end actions exist)."""
    mask = env.get_action_mask(state, params) if action_mask is None else action_mask
    has_other = jnp.any(mask[:-1])
    logits = jnp.where(mask, 0.0, -1e9)
    logits = logits.at[env.end_turn_action].set(jnp.where(has_other, -3.5, 0.0))
    return jax.random.categorical(key, logits).astype(jnp.int32)


def greedy_bot_action(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    action_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Aggressive heuristic: shoots lowest-HP targetable enemy, else marches toward enemies."""
    mask = env.get_action_mask(state, params) if action_mask is None else action_mask
    n = env.units_per_team
    k_per_u = env.actions_per_unit
    team = state.active_team
    ally_off = team * n
    enemy_off = (1 - team) * n
    vis_team = state.visible[team]

    # Pick anchor target position: nearest visible enemy, else center of enemy flank
    def _score_unit_actions(local_u):
        uid = ally_off + local_u
        upos = state.unit_pos[uid]
        enemy_ids = enemy_off + jnp.arange(n, dtype=jnp.int32)
        epos_all = state.unit_pos[enemy_ids]
        ealive = state.unit_alive[enemy_ids]
        evis = ealive & vis_team[epos_all[:, 0], epos_all[:, 1]]
        dists = jnp.sum((epos_all - upos[None, :]) ** 2, axis=-1).astype(jnp.float32)
        any_vis = jnp.any(evis)
        nearest_idx = jnp.argmin(jnp.where(evis, dists, 1e6))
        fallback_target = jnp.array([env.height // 2, jnp.where(team == 0, env.width - 2, 1)], dtype=jnp.int32)
        goal_pos = jnp.where(any_vis, epos_all[nearest_idx], fallback_target)
        cur_dist = jnp.sqrt(jnp.sum((goal_pos - upos).astype(jnp.float32) ** 2) + 1e-6)

        # Moves (0..7): reward closing distance to goal_pos, but STOP marching if already has LoS shot or low TU!
        t_flat = state.terrain.reshape(-1)
        s_flat = state.smoke.reshape(-1)
        u_flat = upos[0] * env.width + upos[1]
        los_any = jnp.any(
            evis & jax.vmap(lambda ep: fast_has_los(env.geom, t_flat, s_flat, u_flat, ep[0] * env.width + ep[1]))(epos_all)
        )
        tu = state.unit_tu[uid]

        def _move_score(d):
            npos = upos + jnp.array([DIR_DY[d], DIR_DX[d]], dtype=jnp.int32)
            ndist = jnp.sqrt(jnp.sum((goal_pos - npos).astype(jnp.float32) ** 2) + 1e-6)
            # Don't suicide-walk with <16 TUs into enemy Reaction Fire when an enemy is visible!
            safe_advance = jnp.where(los_any & (cur_dist < 8.0), -2.0, jnp.where(tu < 16, -2.5, 2.0 + (cur_dist - ndist) * 3.0))
            return safe_advance

        m_scores = jax.vmap(_move_score)(jnp.arange(8, dtype=jnp.int32))
        # Turns (8, 9): scan under FoW if no enemy visible
        t_scores = jnp.where(any_vis | (tu < 14), jnp.array([-2.0, -2.0]), jnp.array([1.2, 0.8]))
        # Kneel (10): low priority for greedy rusher
        k_score = jnp.array([-1.5])

        # Shoot scores: prioritize low-HP enemy, Auto up close, Aimed at long range, Snap mid-range
        ehp_frac = state.unit_hp[enemy_ids].astype(jnp.float32) / jnp.maximum(
            state.unit_max_hp[enemy_ids].astype(jnp.float32), 1.0
        )
        dist_e = jnp.sqrt(dists + 1e-6)
        snap_sc = 14.0 + (1.0 - ehp_frac) * 5.0 - 0.15 * dist_e
        aimed_sc = 13.0 + (1.0 - ehp_frac) * 5.0 + 0.30 * dist_e
        auto_sc = 17.0 + (1.0 - ehp_frac) * 5.0 - 0.90 * dist_e
        he_sc = 16.5 + (1.0 - ehp_frac) * 3.0 - 0.3 * dist_e
        smoke_sc = jnp.array([-1.0])
        flare_sc = jnp.array([-0.5])
        reload_sc = jnp.array([jnp.where(state.unit_ammo[uid] <= 3, 15.0, -5.0)])
        melee_sc = jnp.array([21.0])
        heal_sc = jnp.array([jnp.where(state.unit_wounds[uid] > 0, 12.0, -2.0)])
        prox_sc = jnp.array([-1.5])
        psi_sc = jnp.array([17.5])

        return jnp.concatenate([
            m_scores, t_scores, k_score, snap_sc, aimed_sc, auto_sc,
            he_sc, smoke_sc, flare_sc, reload_sc, melee_sc, heal_sc, prox_sc, psi_sc,
        ])

    all_scores = jax.vmap(_score_unit_actions)(jnp.arange(n, dtype=jnp.int32)).reshape(-1)
    # END_TURN score: cleanly end turn once no good shot or safe advance remains
    scores = jnp.concatenate([all_scores, jnp.array([0.8], dtype=jnp.float32)])
    noise = jax.random.uniform(key, scores.shape, minval=0.0, maxval=0.05)
    masked_scores = jnp.where(mask, scores + noise, jnp.float32(-1e9))
    return jnp.argmax(masked_scores).astype(jnp.int32)


def tactical_bot_action(
    env: JaxComEnv,
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    action_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """OpenXcom AIModule-inspired tactical bot: cover-seeking, kneeling, flanking, TU overwatch."""
    mask = env.get_action_mask(state, params) if action_mask is None else action_mask
    n = env.units_per_team
    team = state.active_team
    ally_off = team * n
    enemy_off = (1 - team) * n
    vis_team = state.visible[team]
    rules = params.rules

    def _score_unit_actions(local_u):
        uid = ally_off + local_u
        upos = state.unit_pos[uid]
        tu = state.unit_tu[uid]
        max_tu = state.unit_max_tu[uid]
        wid = state.unit_weapon_id[uid]
        snap_tu = get_action_tu_cost(max_tu, rules.weapon_tu_snap[wid])
        kneeling = state.unit_kneeling[uid]
        in_cover_now = is_adjacent_to_cover(state.terrain, upos)

        enemy_ids = enemy_off + jnp.arange(n, dtype=jnp.int32)
        epos_all = state.unit_pos[enemy_ids]
        ealive = state.unit_alive[enemy_ids]
        evis = ealive & vis_team[epos_all[:, 0], epos_all[:, 1]]
        dists = jnp.sum((epos_all - upos[None, :]) ** 2, axis=-1).astype(jnp.float32)
        any_vis = jnp.any(evis)
        nearest_idx = jnp.argmin(jnp.where(evis, dists, 1e6))
        # Under FoW, pursue last_seen_enemy memory if no enemy currently visible!
        lse_map = state.last_seen_enemy[team]
        max_lse_flat = jnp.argmax(lse_map.reshape(-1))
        has_lse = jnp.max(lse_map) > 0.1
        lse_pos = jnp.array([max_lse_flat // env.width, max_lse_flat % env.width], dtype=jnp.int32)
        fallback_target = jnp.where(
            has_lse,
            lse_pos,
            jnp.array([env.height // 2, jnp.where(team == 0, env.width - 2, 1)], dtype=jnp.int32),
        )
        goal_pos = jnp.where(any_vis, epos_all[nearest_idx], fallback_target)
        cur_dist = jnp.sqrt(jnp.sum((goal_pos - upos).astype(jnp.float32) ** 2) + 1e-6)

        # Check if this unit has LoS to any visible enemy right now (zero-gather uint32 bitboard!)
        t_flat = state.terrain.reshape(-1)
        s_flat = state.smoke.reshape(-1)
        u_flat = upos[0] * env.width + upos[1]
        los_any = jnp.any(
            evis & jax.vmap(lambda ep: fast_has_los(env.geom, t_flat, s_flat, u_flat, ep[0] * env.width + ep[1]))(epos_all)
        )

        # Reaction-fire TU reservation discipline: hold at least snap_tu + 4 when in cover or enemy spotted!
        reserve_thresh = jnp.where(params.enable_reaction_fire, snap_tu + 6, jnp.int32(0))
        comfortable_tu = tu > (reserve_thresh + 6)

        # Moves (0..7): seek cover tiles while advancing moderately; actively breach closed doors!
        def _move_score(d):
            npos = upos + jnp.array([DIR_DY[d], DIR_DX[d]], dtype=jnp.int32)
            cy = jnp.clip(npos[0], 0, env.height - 1)
            cx = jnp.clip(npos[1], 0, env.width - 1)
            is_door = state.terrain[cy, cx] == TILE_DOOR_CLOSED
            ndist = jnp.sqrt(jnp.sum((goal_pos - npos).astype(jnp.float32) ** 2) + 1e-6)
            ncover = is_adjacent_to_cover(state.terrain, jnp.array([cy, cx], dtype=jnp.int32))
            cover_bonus = jnp.where(ncover & (~in_cover_now), 5.0, jnp.where(ncover, 0.8, -1.8))
            door_bonus = jnp.where(is_door & (~any_vis) & comfortable_tu, 6.0, 0.0)
            hold_pen = jnp.where(~comfortable_tu, -6.5, jnp.where(in_cover_now & los_any, -3.0, 0.0))
            dist_term = jnp.where(cur_dist > 5.5, (cur_dist - ndist) * 2.8, (cur_dist - ndist) * 0.4)
            return 2.0 + dist_term + cover_bonus + door_bonus + hold_pen

        m_scores = jax.vmap(_move_score)(jnp.arange(8, dtype=jnp.int32))

        # Turn (8, 9): scan when FoW enabled and no enemy spotted
        t_scores = jnp.where(
            params.enable_fow & (~any_vis) & (tu > reserve_thresh + 2),
            jnp.array([2.5, 1.5]),
            jnp.array([-3.0, -3.0]),
        )

        # Kneel (10): strongly prefer kneeling if standing, have LoS to enemy, and enough TU to still shoot!
        want_kneel = (~kneeling) & los_any & (tu >= (snap_tu + 4))
        want_stand = kneeling & (~los_any) & (~in_cover_now) & (tu >= 14)
        k_score = jnp.array([jnp.where(want_kneel, 18.0, jnp.where(want_stand, 3.0, -5.0))])

        # Shooting: Snap preserves overwatch TU, Auto melts close range (<5), Aimed only at long range (>7)
        ehp_frac = state.unit_hp[enemy_ids].astype(jnp.float32) / jnp.maximum(
            state.unit_max_hp[enemy_ids].astype(jnp.float32), 1.0
        )
        dist_e = jnp.sqrt(dists + 1e-6)
        keeps_overwatch = (tu - snap_tu) > snap_tu
        # Stage 3 Stray-shot friendly-fire lane check: avoid shooting directly over a close ally!
        ally_ids = ally_off + jnp.arange(n, dtype=jnp.int32)
        apos_all = state.unit_pos[ally_ids]
        aalive = state.unit_alive[ally_ids]

        def _lane_blocked_by_ally(epos):
            v = (epos - upos).astype(jnp.float32)
            v2 = jnp.maximum(jnp.sum(v * v), 1e-6)
            rel = (apos_all - upos[None, :]).astype(jnp.float32)
            proj = jnp.sum(rel * v[None, :], axis=-1) / v2
            perp = jnp.abs(rel[:, 0] * v[1] - rel[:, 1] * v[0]) / jnp.sqrt(v2)
            in_lane = aalive & (ally_ids != uid) & (proj > 0.1) & (proj < 0.92) & (perp < 0.45)
            return jnp.any(in_lane)

        ff_lane = jnp.where(params.enable_stray_shots, jax.vmap(_lane_blocked_by_ally)(epos_all), jnp.zeros((n,), dtype=jnp.bool_))
        ff_pen = jnp.where(ff_lane, -3.5, 0.0)

        # Adapt fire mode to target armor: against heavy armor (e.g. Personal Armor 50), Auto/Aimed bursts matter!
        e_front_armor = state.unit_armor[enemy_ids, 0].astype(jnp.float32)
        heavy_armor_bonus = jnp.where(e_front_armor >= 35.0, 2.5, 0.0)

        snap_sc = 15.5 + (1.0 - ehp_frac) * 6.0 - 0.15 * dist_e + jnp.where(keeps_overwatch, 2.5, 0.0) + ff_pen
        aimed_sc = 13.0 + (1.0 - ehp_frac) * 6.0 + 0.35 * dist_e + jnp.where(dist_e > 7.5, 2.5, -2.0) + ff_pen
        auto_sc = 18.0 + (1.0 - ehp_frac) * 6.0 - 1.1 * dist_e + heavy_armor_bonus + ff_pen

        # Exact OpenXcom AIModule::explosiveEfficacy friendly-fire safety check!
        # Never throw HE if any alive ally is within blast radius <= 2 of target tile.
        def _he_safe(epos):
            ad2 = jnp.sum((apos_all - epos[None, :]) ** 2, axis=-1)
            ally_in_blast = jnp.any(aalive & (ad2 <= 5))  # radius^2 <= 5 (~2.2 tiles)
            return ~ally_in_blast

        he_safe = jax.vmap(_he_safe)(epos_all)
        e_in_cov = jax.vmap(lambda ep: is_adjacent_to_cover(state.terrain, ep))(epos_all)
        he_power = jnp.where(
            params.asymmetric_mode & (team == 1),
            jnp.float32(rules.alien_grenade_power),
            jnp.float32(rules.he_grenade_power),
        )
        # Exact OpenXcom AIModule::explosiveEfficacy scales grenade value with explosive power (90 Alien vs 50 Frag)!
        he_power_bonus = (he_power - 50.0) * 0.12
        he_sc = jnp.where(
            he_safe,
            15.5 + he_power_bonus + jnp.where(e_in_cov, 4.5, 0.0) + (1.0 - ehp_frac) * 3.0,
            jnp.float32(-20.0),
        )

        # OpenXcom AI_ESCAPE / Smoke discipline: pop smoke if critically wounded (<50% HP) & exposed with no clear kill shot
        hp_frac = state.unit_hp[uid].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[uid].astype(jnp.float32), 1.0)
        n_vis_enemies = jnp.sum(evis)
        in_escape = (hp_frac < 0.50) | (n_vis_enemies >= 2)
        smoke_sc = jnp.array([jnp.where((hp_frac < 0.50) & (~in_cover_now) & any_vis, 12.5, -2.0)])

        # Stage 3 Night Electro-Flare discipline: only 1 soldier throws a flare when area ahead is unlit!
        f = state.unit_facing[uid]
        fy = jnp.clip(upos[0] + DIR_DY[f] * 5, 0, env.height - 1)
        fx = jnp.clip(upos[1] + DIR_DX[f] * 5, 0, env.width - 1)
        target_shade = jnp.clip(jnp.int32(params.world_shade) - state.light_map[fy, fx].astype(jnp.int32), 0, 15)
        area_unlit = (target_shade > 9) & (jnp.sum(state.light_map > 6) < 28)
        want_flare = (jnp.int32(params.world_shade) > 9) & (~any_vis) & area_unlit & (tu > snap_tu + 12)
        flare_sc = jnp.array([jnp.where(want_flare, 11.5, -3.0)])

        # OpenXcom AI_ESCAPE movement bias: if wounded & exposed, strongly prioritize stepping into cover
        m_scores = jnp.where(in_escape & (~in_cover_now), m_scores + 3.0, m_scores)

        # Stage 3.5: Reload, Melee / Stun Rod, Medikit, Proximity Mine
        ammo = state.unit_ammo[uid]
        reload_sc = jnp.array([jnp.where(ammo <= 3, 17.5, -5.0)])
        melee_sc = jnp.array([24.0])
        cheb_a = jnp.maximum(jnp.abs(apos_all[:, 0] - upos[0]), jnp.abs(apos_all[:, 1] - upos[1]))
        adj_bleeding = jnp.any(aalive & (cheb_a <= 1) & (state.unit_wounds[ally_ids] > 0))
        heal_sc = jnp.array([jnp.where(adj_bleeding, 20.0, jnp.where((hp_frac < 0.65) & (~los_any), 14.0, -2.0))])
        py = jnp.clip(upos[0] + DIR_DY[f] * 2, 0, env.height - 1)
        px = jnp.clip(upos[1] + DIR_DX[f] * 2, 0, env.width - 1)
        ally_near_mine = jnp.any(aalive & (jnp.abs(apos_all[:, 0] - py) <= 1) & (jnp.abs(apos_all[:, 1] - px) <= 1))
        prox_sc = jnp.array([jnp.where((~ally_near_mine) & (~any_vis) & (cur_dist <= 8.0), 10.5, -4.0)])
        psi_sc = jnp.array([21.0])

        return jnp.concatenate([
            m_scores, t_scores, k_score, snap_sc, aimed_sc, auto_sc,
            he_sc, smoke_sc, flare_sc, reload_sc, melee_sc, heal_sc, prox_sc, psi_sc,
        ])

    all_scores = jax.vmap(_score_unit_actions)(jnp.arange(n, dtype=jnp.int32)).reshape(-1)
    # END_TURN: preferred once units are in cover & holding overwatch TUs with no good shots left
    scores = jnp.concatenate([all_scores, jnp.array([1.2], dtype=jnp.float32)])
    noise = jax.random.uniform(key, scores.shape, minval=0.0, maxval=0.05)
    masked_scores = jnp.where(mask, scores + noise, jnp.float32(-1e9))
    return jnp.argmax(masked_scores).astype(jnp.int32)
