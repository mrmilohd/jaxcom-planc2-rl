"""Exact OpenXcom deterministic multi-shot Reaction Fire sub-phase.

Directly mirrors TileEngine::checkReactionFire, getSpottingUnits, getReactor,
determineReactionType (TileEngine.cpp#L828-L1094) and BattleUnit::getReactionScore
(BattleUnit.cpp#L1633-L1638).
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp
from jaxcom.mechanics import edge_walls as _EW
from jaxcom.state import EnvParams, EnvState, MODE_SNAP
from jaxcom.rules import (
    SPECIES_SOLDIER, SPECIES_CHRYSSALID, SPECIES_HWP, SPECIES_HOVERTANK, SPECIES_ZOMBIE,
    SPECIES_REAPER, SPECIES_SILACOID, DT_AP, DT_HE, DT_STUN,
    WEAPON_AUTO_CANNON_HE, WEAPON_ROCKET_LAUNCHER, WEAPON_BLASTER_LAUNCHER,
    WEAPON_INCENDIARY_ROCKET, WEAPON_STUN_LAUNCHER, WEAPON_HWP_ROCKET, WEAPON_HWP_FUSION,
    WEAPON_AC_INCENDIARY, WEAPON_HC_HE, WEAPON_HC_INCENDIARY,
)
from jaxcom.mechanics.los import direction_from_delta, in_view_sector, has_los, fast_has_los, pack_tile_bitmask, PrecomputedGeometry
from jaxcom.mechanics.combat import (
    get_action_tu_cost, resolve_fire_action, resolve_melee_attack, is_valid_melee_pair,
    get_damage_modifier, hatch_dead_zombies, apply_casualty_morale, compute_hit_side,
    get_firing_accuracy, get_firing_accuracy_exact,
    firing_wounds, apply_oxce_range_dropoff,
)
from jaxcom.mechanics.lighting import compute_effective_shade_from_state
from jaxcom.mechanics.explosives import ray_blast_attenuation
from jaxcom.mechanics.batching import gwhen, compact_gwhen, set_at, add_at, stamp_grid_unit
from jaxcom.mechanics import r3cache as _R3

MAX_REACTIONS_PER_ACTION = 3


def reaction_score(reactions: jnp.ndarray, tu: jnp.ndarray, max_tu: jnp.ndarray) -> jnp.ndarray:
    """Exact OpenXcom BattleUnit::getReactionScore = (reactions * tu) / max_tu."""
    return (reactions.astype(jnp.float32) * tu.astype(jnp.float32)) / jnp.maximum(
        max_tu.astype(jnp.float32), 1.0
    )


def check_reaction_fire(
    state: EnvState,
    params: EnvParams,
    actor_idx: jnp.ndarray,
    geom: PrecomputedGeometry | None = None,
    act=True,
    eff_shade_override: jnp.ndarray | None = None,
    edge_code_override: jnp.ndarray | None = None,
    lamp_light_override: jnp.ndarray | None = None,
    fire_light_override: jnp.ndarray | None = None,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """Run synchronous OpenXcom Reaction Fire sub-phase after actor_idx takes an action.

    Returns (new_state, reaction_dmg_to_actor, actor_killed_by_reaction).

    Up to MAX_REACTIONS_PER_ACTION sequential sub-steps (unrolled). A sub-step that does not fire leaves the
    state untouched, so every later sub-step would recompute the same "no reactor" answer: later sub-steps
    therefore only run (batch-wide gate) when some game actually fired in the previous one.
    act: per-game mask of games whose result is used (pure skip hint).
    eff_shade_override / edge_code_override: compute_effective_shade_from_state(state, params) /
    edge_walls.state_code(state).reshape(-1) of THIS `state` if the caller already has them (R3 cache).
    R3 (JAXCOM_R3_RFCARRY, default on): the effective shade map and the edge-wall code are carried through the
    reaction loop and recomputed only inside the compacted branch of the games whose reactor fired (the state
    of every other game is unchanged, so its carried maps equal a recompute).
    """
    enabled = jnp.asarray(params.enable_reaction_fire, dtype=jnp.bool_) & jnp.asarray(act, dtype=jnp.bool_)
    if params.core_mode:
        # --- V4 HOOK rf begin ---
        if params.core_exact_rf:
            from jaxcom.mechanics.core_rf import check_core_reaction_fire_exact
            return check_core_reaction_fire_exact(state, params, actor_idx, geom=geom, act=act)
        # --- V4 HOOK rf end ---
        # Static JaxCom-Core Reaction Fire: JAX-friendly bounded fixed-size pass (ZERO while_loop,
        # ZERO ray marching when core tables present, ZERO host D2H syncs!).
        # Statically drops dynamic lighting, edge walls, smoke, melee RF, armed civilian RF,
        # 2x2 footprints, mind control, panic, explosive RF safety, and killer reveal.
        if not params.enable_reaction_fire:
            return state, jnp.int32(0), jnp.int32(0)

        from jaxcom.core_config import CORE_MAX_RF_SHOTS
        from jaxcom.mechanics.core_tables import has_los_bitset, test_bit

        n_units = state.unit_alive.shape[0]
        h_map, w_map = state.terrain.shape

        def _pick_core(cur_st):
            actor_alive = cur_st.unit_alive[actor_idx]
            actor_team = cur_st.unit_team[actor_idx]
            actor_pos = cur_st.unit_pos[actor_idx]
            a_flat = actor_pos[0] * jnp.int32(w_map) + actor_pos[1]
            actor_score = reaction_score(
                cur_st.unit_reactions[actor_idx],
                cur_st.unit_tu[actor_idx],
                cur_st.unit_max_tu[actor_idx],
            )
            is_enemy = cur_st.unit_team != actor_team
            alive = cur_st.unit_alive
            wids = cur_st.unit_weapon_id
            snap_tus = jax.vmap(get_action_tu_cost)(cur_st.unit_max_tu, params.rules.weapon_tu_snap[wids])
            has_tu = (snap_tus > 0) & (cur_st.unit_tu > snap_tus)
            has_ammo = (cur_st.unit_ammo > 0) if params.enable_reload else jnp.ones((n_units,), dtype=jnp.bool_)
            # --- V4 HOOK weapons begin ---
            if params.core_weapon_set != "classic" and params.enable_reload:
                has_ammo = has_ammo | (params.rules.weapon_clip_size[wids] < 0)
            # --- V4 HOOK weapons end ---
            max_rs = params.rules.weapon_max_range[wids]
            d2 = jnp.sum((cur_st.unit_pos - actor_pos[None, :]) ** 2, axis=-1)
            sc_all = jax.vmap(reaction_score)(cur_st.unit_reactions, cur_st.unit_tu, cur_st.unit_max_tu)

            if cur_st.core_unit_vis_bits is not None and cur_st.core_los_bits is not None:
                # O(1) bitset visibility lookup! Zero ray marching!
                sees_actor = jax.vmap(lambda b: test_bit(b, a_flat))(cur_st.core_unit_vis_bits)
                u_flats = cur_st.unit_pos[:, 0] * jnp.int32(w_map) + cur_st.unit_pos[:, 1]
                # A unit that just got hit can spin around and return fire if unobstructed LOS exists
                retal_los = cur_st.unit_got_hit & jax.vmap(lambda uf: has_los_bitset(cur_st.core_los_bits, uf, a_flat))(u_flats)
                # --- V4 HOOK lighting begin ---
                if params.core_lighting_v4:
                    from jaxcom.mechanics.core_lighting import core_retal_light_ok
                    retal_los = retal_los & core_retal_light_ok(cur_st, params, actor_pos, d2)
                # --- V4 HOOK lighting end ---
                # --- V4 HOOK doors begin ---
                if params.enable_core_doors and cur_st.core_los_bits_closed is not None:
                    from jaxcom.mechanics.core_doors import has_los_core_doors
                    _dw_r = getattr(cur_st, "core_door_west", None)
                    _dn_r = getattr(cur_st, "core_door_north", None)
                    retal_los = retal_los & jax.vmap(
                        lambda uf: has_los_core_doors(cur_st.core_los_bits, cur_st.core_los_bits_closed, cur_st.core_door_pos, cur_st.core_door_closed, uf, a_flat, w_map, door_w=_dw_r, door_n=_dn_r, terrain=cur_st.terrain)
                    )(u_flats)
                # --- V4 HOOK doors end ---
                can_see = sees_actor | retal_los
                final_elig = enabled & actor_alive & is_enemy & alive & has_tu & has_ammo & (d2 <= max_rs * max_rs) & can_see & (actor_score <= sc_all)
            else:
                in_cone = jax.vmap(lambda up, f: in_view_sector(up, f, actor_pos))(cur_st.unit_pos, cur_st.unit_facing) | cur_st.unit_got_hit
                pre_elig = enabled & actor_alive & is_enemy & alive & has_tu & has_ammo & (d2 <= max_rs * max_rs) & in_cone & (actor_score <= sc_all)
                if geom is not None:
                    t_flat = cur_st.terrain.reshape(-1)
                    s_flat = cur_st.smoke.reshape(-1)
                    wall_bits = pack_tile_bitmask(t_flat == 2, geom.ray_bitmask.shape[-1]) if geom.use_table else None
                    los_all = jax.vmap(
                        lambda up: fast_has_los(geom, t_flat, s_flat, up[0] * w_map + up[1], a_flat, wall_bits=wall_bits, has_smoke=False)
                    )(cur_st.unit_pos)
                else:
                    los_all = jax.vmap(lambda up: has_los(cur_st.terrain, cur_st.smoke, up, actor_pos))(cur_st.unit_pos)
                final_elig = pre_elig & los_all

            scores = jnp.where(final_elig, sc_all, jnp.float32(-1.0))
            best_idx = jnp.argmax(scores)
            best_score = scores[best_idx]
            should_fire = (best_score >= 0.0) & (actor_score <= best_score)
            return best_idx, should_fire

        cur_st = state
        tot_dmg = jnp.int32(0)
        tot_kill = jnp.int32(0)
        for _ in range(CORE_MAX_RF_SHOTS):
            bi, should_f = _pick_core(cur_st)
            go = enabled & should_f
            cur_st, d_i, k_i = resolve_fire_action(
                cur_st, params, bi, actor_idx, jnp.int32(MODE_SNAP), jnp.bool_(True), act=go, max_pellets=1
            )
            tot_dmg = tot_dmg + jnp.where(go, d_i, jnp.int32(0))
            tot_kill = tot_kill + jnp.where(go, k_i, jnp.int32(0))
        return cur_st, tot_dmg, tot_kill

    use_dyn_light = bool(
        params.enable_personal_light
        or params.enable_fire_light
        or params.enable_roof_shade
        or params.enable_oxce_vision_and_flammability
        or params.enable_static_lamps_and_oxce_hand_detonation
    )
    use_ew = bool(params.enable_edge_walls and state.edge_w is not None)
    r3_carry = os.environ.get("JAXCOM_R3_RFCARRY", "1") != "0"
    # R3 (JAXCOM_R3_RFPICK, default on, needs the carry): the NEXT reactor pick is made inside the compacted branch
    # of the games that just fired. A game whose reactor did not fire keeps its state, so its pick would repeat the
    # same "no reactor" answer and it never fires again: the per-iteration full-batch pick (and the duplicate pick
    # of iteration 0) is redundant. Same picks, same shots, same order.
    r3_pick = r3_carry and os.environ.get("JAXCOM_R3_RFPICK", "1") != "0"

    def _esh(st):
        return compute_effective_shade_from_state(st, params) if use_dyn_light else None

    def _esh0(st):
        # R3.3 (w_R3.3): reuse the caller's cached lamp / fire JFA fields of THIS state for the initial shade map
        if not use_dyn_light:
            return None
        if lamp_light_override is None and fire_light_override is None:
            return _esh(st)
        return compute_effective_shade_from_state(
            st, params, lamp_light_override=lamp_light_override, fire_light_override=fire_light_override
        )

    def _ec(st):
        return _EW.state_code(st).reshape(-1) if use_ew else None

    if r3_carry:
        esh0 = (eff_shade_override if eff_shade_override is not None else _esh0(state)) if use_dyn_light else None
        ec0 = (jnp.asarray(edge_code_override).reshape(-1) if edge_code_override is not None else _ec(state)) if use_ew else None
    else:
        esh0 = ec0 = None

    def _pick_reactor(cur_st, score_penalty=None, eff_shade_in=None, ec_in=None):
        actor_alive = cur_st.unit_alive[actor_idx]
        if params.enable_exact_mind_control and (params.enable_exact_rf_triggers or params.enable_oxce_rf_overhaul):
            # OpenXcom TileEngine.cpp:840-841 & OXCE TileEngine.cpp:2508-2510:
            # A player soldier mind-controlled by aliens (faction != originalFaction && faction == FACTION_HOSTILE)
            # does NOT trigger Reaction Fire from X-COM teammates!
            mc_by_aliens = (cur_st.unit_team[actor_idx] != cur_st.unit_orig_team[actor_idx]) & (cur_st.unit_team[actor_idx] == 1)
            actor_alive = actor_alive & (~mc_by_aliens)
        actor_team = cur_st.unit_team[actor_idx]
        actor_pos = cur_st.unit_pos[actor_idx]
        actor_score = reaction_score(
            cur_st.unit_reactions[actor_idx],
            cur_st.unit_tu[actor_idx],
            cur_st.unit_max_tu[actor_idx],
        )
        n_units = cur_st.unit_alive.shape[0]
        h_map, w_map = cur_st.terrain.shape
        is_lrg_a = cur_st.unit_is_large[actor_idx]
        if params.enable_large_unit_footprint:
            offs_4 = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
            a_t4 = jnp.minimum(jnp.array([h_map - 1, w_map - 1], dtype=jnp.int32), actor_pos[None, :] + offs_4)
            a_a4 = jnp.array([True, False, False, False], dtype=jnp.bool_) | is_lrg_a

        # Stage 1: Cheap O(N) pre-filter (ZERO eff_shade JFA, ZERO edge_walls.state_code, ZERO LOS / blast rays).
        def _unit_pre(idx):
            is_enemy = cur_st.unit_team[idx] != actor_team
            if params.enable_exact_rf_triggers or params.enable_oxce_rf_overhaul:
                # OpenXcom TileEngine.cpp:898-905: panicked units CAN still reaction-fire if alive and holding TUs!
                alive = cur_st.unit_alive[idx]
            else:
                alive = cur_st.unit_alive[idx] & (~cur_st.unit_panicked[idx])
            if params.enable_exact_throw_facing_and_blast_cleanup:
                wid_raw = cur_st.unit_weapon_id[idx]
                has_wpn_rf = wid_raw >= 0
                wid = jnp.maximum(jnp.int32(0), wid_raw)
            else:
                has_wpn_rf = jnp.bool_(True)
                wid = cur_st.unit_weapon_id[idx]
            tu_snap_tbl = params.rules.weapon_tu_snap_exact if params.enable_exact_xcom1_rules_and_cqc else params.rules.weapon_tu_snap
            snap_tu = get_action_tu_cost(cur_st.unit_max_tu[idx], tu_snap_tbl[wid])
            if params.enable_oxce_rf_overhaul:
                # OXCE TileEngine.cpp:2690: >= snap_tu check (can spend last exact snap_tu on RF!)
                has_tu = has_wpn_rf & (snap_tu > 0) & (cur_st.unit_tu[idx] >= snap_tu)
            else:
                # Exact OpenXcom TileEngine.cpp#L1018: tu > snap_tu (strictly greater)
                has_tu = has_wpn_rf & (snap_tu > 0) & (cur_st.unit_tu[idx] > snap_tu)
            has_ammo = has_wpn_rf & ((params.rules.weapon_clip_size[wid] < 0) | (cur_st.unit_ammo[idx] > 0))
            upos = cur_st.unit_pos[idx]
            if params.enable_large_unit_footprint:
                # Check melee adjacency across ALL occupied tiles of both reactor (e.g. 2x2 Reaper) and actor!
                r_t4 = jnp.minimum(jnp.array([h_map - 1, w_map - 1], dtype=jnp.int32), upos[None, :] + offs_4)
                r_a4 = jnp.array([True, False, False, False], dtype=jnp.bool_) | cur_st.unit_is_large[idx]
                if params.enable_exact_melee:
                    pair_ok = jax.vmap(lambda rt: is_valid_melee_pair(cur_st.terrain, rt, a_t4))(r_t4)
                else:
                    pair_ok = jnp.maximum(jnp.abs(r_t4[:, None, 0] - a_t4[None, :, 0]), jnp.abs(r_t4[:, None, 1] - a_t4[None, :, 1])) == 1
                is_adj_m_any = jnp.any(pair_ok & r_a4[:, None] & a_a4[None, :])
            else:
                if params.enable_exact_melee:
                    is_adj_m_any = is_valid_melee_pair(cur_st.terrain, upos, actor_pos)
                else:
                    is_adj_m_any = jnp.maximum(jnp.abs(upos[0] - actor_pos[0]), jnp.abs(upos[1] - actor_pos[1])) == 1
            got_hit_u = (
                cur_st.unit_was_hit_by[idx, actor_idx]
                if (params.enable_exact_hit_memory_and_berserk and cur_st.unit_was_hit_by is not None)
                else cur_st.unit_got_hit[idx]
            )
            can_gunbutt = jnp.bool_(False)
            can_melee_rf = jnp.bool_(False)
            if params.enable_oxce_rf_overhaul:
                # OXCE TileEngine.cpp:2596, 2810: gun-butt / CQC melee reaction for any adjacent non-large reactor
                # (even with empty ammo or ranged weapon, using >= melee_tu) + 2x2 Reaper/Silacoid 15-TU melee RF!
                is_chry_z_m = (cur_st.unit_species[idx] == SPECIES_CHRYSSALID) | (cur_st.unit_species[idx] == SPECIES_ZOMBIE)
                is_reaper_m = jnp.bool_(False)
                if params.enable_full_xcom1_roster:
                    is_reaper_m = cur_st.unit_species[idx] == SPECIES_REAPER
                    is_chry_z_m = is_chry_z_m | is_reaper_m | (cur_st.unit_species[idx] == SPECIES_SILACOID)
                m_tu_req = jnp.where(
                    (params.enable_exact_zombification | params.enable_exact_melee | params.enable_full_xcom1_roster) & is_chry_z_m,
                    jnp.int32(15),
                    get_action_tu_cost(cur_st.unit_max_tu[idx], jnp.int32(params.rules.stun_rod_tu_pct)),
                )
                if params.enable_large_unit_footprint:
                    cone_m_any = jnp.any(
                        jax.vmap(lambda rt: jax.vmap(lambda at: in_view_sector(rt, cur_st.unit_facing[idx], at))(a_t4))(r_t4)
                        & pair_ok & r_a4[:, None] & a_a4[None, :]
                    )
                else:
                    cone_m_any = in_view_sector(upos, cur_st.unit_facing[idx], actor_pos)
                can_gunbutt = (
                    jnp.asarray(params.enable_melee, dtype=jnp.bool_)
                    & ((~cur_st.unit_is_large[idx]) | is_reaper_m)
                    & is_adj_m_any
                    & (cone_m_any | got_hit_u)
                    & (cur_st.unit_tu[idx] >= m_tu_req)
                )
                has_tu = has_tu | can_gunbutt
                has_ammo = has_ammo | can_gunbutt
            elif params.enable_exact_rf_triggers:
                is_chry_z_m = (cur_st.unit_species[idx] == SPECIES_CHRYSSALID) | (cur_st.unit_species[idx] == SPECIES_ZOMBIE)
                is_reaper_m = jnp.bool_(False)
                if params.enable_full_xcom1_roster:
                    is_reaper_m = cur_st.unit_species[idx] == SPECIES_REAPER
                    is_chry_z_m = is_chry_z_m | is_reaper_m | (cur_st.unit_species[idx] == SPECIES_SILACOID)
                m_tu_req = jnp.where(
                    (params.enable_exact_zombification | params.enable_exact_melee | params.enable_full_xcom1_roster) & is_chry_z_m,
                    jnp.int32(15),
                    get_action_tu_cost(cur_st.unit_max_tu[idx], jnp.int32(params.rules.stun_rod_tu_pct)),
                )
                melee_cap = ((~cur_st.unit_is_large[idx]) & ((cur_st.unit_orig_team[idx] == 0) | (cur_st.unit_species[idx] == SPECIES_SOLDIER) | is_chry_z_m)) | is_reaper_m
                _face_m = lambda rt, at: direction_from_delta(at[0] - rt[0], at[1] - rt[1]) == cur_st.unit_facing[idx]
                if params.enable_large_unit_footprint:
                    cone_m_any = jnp.any(
                        jax.vmap(lambda rt: jax.vmap(lambda at: _face_m(rt, at))(a_t4))(r_t4)
                        & pair_ok & r_a4[:, None] & a_a4[None, :]
                    )
                else:
                    cone_m_any = _face_m(upos, actor_pos)
                can_melee_rf = (
                    jnp.asarray(params.enable_melee, dtype=jnp.bool_)
                    & melee_cap
                    & is_adj_m_any
                    & cone_m_any
                    & (cur_st.unit_tu[idx] > m_tu_req)
                )
                has_tu = has_tu | can_melee_rf
                has_ammo = has_ammo | can_melee_rf
            max_r = params.rules.weapon_max_range[wid]
            r_look_dir = (
                jnp.where((cur_st.unit_species[idx] == SPECIES_HWP) | (cur_st.unit_species[idx] == SPECIES_HOVERTANK), cur_st.unit_turret_facing[idx].astype(jnp.int32), cur_st.unit_facing[idx])
                if (params.enable_hwp_turret and cur_st.unit_turret_facing is not None)
                else cur_st.unit_facing[idx]
            )
            if params.enable_large_unit_footprint:
                d2_4 = jnp.sum((a_t4 - upos[None, :]) ** 2, axis=-1)
                in_r_4 = d2_4 <= (max_r * max_r)
                cone_4 = jax.vmap(lambda tp: in_view_sector(upos, r_look_dir, tp))(a_t4) | got_hit_u
                pre_t4 = in_r_4 & cone_4 & a_a4
                pre_spot0 = pre_t4[0]
                pre_spot_ex = jnp.any(pre_t4[1:])
            else:
                d2_0 = jnp.sum((actor_pos - upos) ** 2)
                pre_spot0 = (d2_0 <= (max_r * max_r)) & (in_view_sector(upos, r_look_dir, actor_pos) | got_hit_u)
                pre_spot_ex = jnp.bool_(False)
            acc_ok = jnp.bool_(True)
            if params.enable_oxce_rf_threshold_and_killer_reveal:
                acc_snap_tbl = params.rules.weapon_acc_snap_exact if params.enable_exact_xcom1_rules_and_cqc else params.rules.weapon_acc_snap
                snap_acc_rf = acc_snap_tbl[wid]
                if params.enable_exact_accuracy and cur_st.unit_body_wounds is not None:
                    off_rf = cur_st.unit_offhand_occupied[idx] if cur_st.unit_offhand_occupied is not None else jnp.bool_(False)
                    eff_rf_acc = get_firing_accuracy_exact(
                        cur_st.unit_firing[idx], snap_acc_rf, cur_st.unit_kneeling[idx],
                        cur_st.unit_hp[idx], cur_st.unit_max_hp[idx],
                        cur_st.unit_body_wounds[idx], params.rules.weapon_two_handed[wid], off_rf,
                    )
                else:
                    eff_rf_acc = get_firing_accuracy(
                        cur_st.unit_firing[idx], snap_acc_rf, cur_st.unit_kneeling[idx],
                        cur_st.unit_hp[idx], cur_st.unit_max_hp[idx],
                        firing_wounds(params, cur_st.unit_body_wounds[idx] if cur_st.unit_body_wounds is not None else None,
                                      cur_st.unit_wounds[idx], params.rules.weapon_two_handed[wid]),
                    )
                if params.enable_oxce_accuracy_dropoff:
                    eff_rf_acc = apply_oxce_range_dropoff(eff_rf_acc, upos, actor_pos, jnp.int32(MODE_SNAP))
                melee_exempt_rf = can_gunbutt if params.enable_oxce_rf_overhaul else (can_melee_rf if params.enable_exact_rf_triggers else jnp.bool_(False))
                acc_ok = (eff_rf_acc >= jnp.int32(25)) | melee_exempt_rf
            sc = reaction_score(cur_st.unit_reactions[idx], cur_st.unit_tu[idx], cur_st.unit_max_tu[idx])
            if score_penalty is not None:
                sc = sc - score_penalty[idx]
            pre_elig = (
                enabled & actor_alive & is_enemy & alive & has_tu & has_ammo & acc_ok
                & (pre_spot0 | pre_spot_ex) & (sc >= jnp.float32(0.0)) & (actor_score <= sc)
            )
            return pre_elig, pre_spot0, pre_spot_ex, sc, wid, can_gunbutt, r_look_dir, got_hit_u

        pre_elig_all, pre_spot0_all, pre_spot_ex_all, sc_all, wid_all, can_gunbutt_all, r_look_all, got_hit_all = jax.vmap(_unit_pre)(
            jnp.arange(n_units, dtype=jnp.int32)
        )
        any_pre_elig = jnp.any(pre_elig_all)

        # Stage 2: Gated shade + edge_code + LOS + explosive-RF check (skipped completely when no enemy can beat actor_score/range/cone!)
        def _eval_los_and_exp(_):
            # merged R3 carry: shade map of THIS state passed by the caller, else computed here (only when Stage 1 passes)
            eff_shade_map = eff_shade_in if eff_shade_in is not None else _esh(cur_st)
            if eff_shade_in is not None and _R3.selfcheck_on():
                _R3.check_equal("rf_eff_shade", eff_shade_in, _esh(cur_st))
            if geom is not None:
                t_flat = cur_st.terrain.reshape(-1)
                s_flat = cur_st.smoke.reshape(-1)
                wall_bits = pack_tile_bitmask((t_flat == 2) | (t_flat == 3), geom.ray_bitmask.shape[-1]) if geom.use_table else None
                has_smoke = jnp.any(s_flat > 0)
            ec_rf = ec_in if ec_in is not None else _ec(cur_st)
            if ec_in is not None and _R3.selfcheck_on():
                _R3.check_equal("rf_edge_code", ec_in, _ec(cur_st))

            def _spot_at_tile(idx, tp):
                upos = cur_st.unit_pos[idx]
                max_r = params.rules.weapon_max_range[wid_all[idx]]
                has_darkvis = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (cur_st.unit_team[idx] == 1)
                d2_k = jnp.sum((tp - upos) ** 2)
                in_r_k = d2_k <= (max_r * max_r)
                esh_k = (
                    eff_shade_map[tp[0], tp[1]]
                    if eff_shade_map is not None
                    else jnp.clip(jnp.int32(params.world_shade) - cur_st.light_map[tp[0], tp[1]].astype(jnp.int32), 0, 15)
                )
                if params.enable_oxce_vision_and_flammability:
                    esh_k = jnp.where(cur_st.unit_fire_turns[actor_idx] > 0, jnp.int32(0), esh_k)
                if params.enable_oxce_vision_and_flammability and params.enable_static_lamps_and_oxce_hand_detonation:
                    nv_lim_k = jnp.where((~has_darkvis) & (esh_k > 9), jnp.float32(9.0), jnp.float32(20.0))
                    nv_k = jnp.bool_(True)
                else:
                    nv_lim_k = None
                    nv_k = (~((~has_darkvis) & (esh_k > 9))) | (d2_k <= 81)
                cone_k = in_view_sector(upos, r_look_all[idx], tp) | got_hit_all[idx]
                if geom is not None:
                    los_k = fast_has_los(
                        geom, t_flat, s_flat, upos[0] * w_map + upos[1], tp[0] * w_map + tp[1],
                        wall_bits=wall_bits, has_smoke=has_smoke,
                        near_smoke_halving=params.enable_oxce_vision_and_flammability,
                        max_dist=nv_lim_k, edge_code=ec_rf,
                    )
                else:
                    los_k = has_los(cur_st.terrain, cur_st.smoke, upos, tp)
                    if nv_lim_k is not None:
                        nv_k = (~((~has_darkvis) & (esh_k > 9))) | (d2_k <= 81)
                return in_r_k & nv_k & cone_k & los_k

            tp0 = a_t4[0] if params.enable_large_unit_footprint else actor_pos
            spot0_all = jax.vmap(lambda idx: _spot_at_tile(idx, tp0))(jnp.arange(n_units, dtype=jnp.int32))
            if params.enable_large_unit_footprint:
                any_extra_los = jnp.any(pre_elig_all & pre_spot_ex_all & (~spot0_all))

                def _eval_extra3(_):
                    return jax.vmap(
                        lambda idx: jnp.any(jax.vmap(lambda k_o: _spot_at_tile(idx, a_t4[k_o]))(jnp.array([1, 2, 3], dtype=jnp.int32))) & is_lrg_a
                    )(jnp.arange(n_units, dtype=jnp.int32))

                spot_ex_all = gwhen(any_extra_los, _eval_extra3, jnp.zeros((n_units,), dtype=jnp.bool_))
                can_spot_all = spot0_all | spot_ex_all
            else:
                can_spot_all = spot0_all

            elig_los = pre_elig_all & can_spot_all

            if params.enable_oxce_rf_overhaul:
                # SupSuper AIModule.cpp:1522 & OXCE TileEngine.cpp:2775 (explosiveEfficacy):
                # Hoist actor-to-all-units distances ONCE and run ray_blast_attenuation ONLY for active explosive reactors!
                is_exp_w_all = (
                    (params.rules.weapon_damage_type[wid_all] == DT_HE)
                    | (wid_all == WEAPON_AUTO_CANNON_HE)
                    | (wid_all == WEAPON_ROCKET_LAUNCHER)
                    | (wid_all == WEAPON_BLASTER_LAUNCHER)
                    | (wid_all == WEAPON_INCENDIARY_ROCKET)
                    | (wid_all == WEAPON_STUN_LAUNCHER)
                    | (wid_all == WEAPON_HWP_ROCKET)
                    | (wid_all == WEAPON_HWP_FUSION)
                    | (wid_all == WEAPON_AC_INCENDIARY)
                    | (wid_all == WEAPON_HC_HE)
                    | (wid_all == WEAPON_HC_INCENDIARY)
                )
                blast_r_all = jnp.maximum(jnp.float32(2.3), params.rules.weapon_blast_radius[wid_all])
                exp_pow_all = (
                    params.rules.weapon_power_exact[wid_all]
                    if params.enable_exact_species_abilities
                    else params.rules.weapon_power[wid_all]
                ).astype(jnp.float32)
                aoe_fall_all = jnp.float32(0.75) / jnp.maximum(blast_r_all, jnp.float32(1.0))

                if params.enable_large_unit_footprint:
                    al_t4 = jnp.minimum(jnp.array([h_map - 1, w_map - 1], dtype=jnp.int32), cur_st.unit_pos[:, None, :] + offs_4[None, :, :])
                    al_a4 = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | cur_st.unit_is_large[:, None]
                    all_d4 = jnp.sqrt(jnp.sum((al_t4 - actor_pos[None, None, :]) ** 2, axis=-1).astype(jnp.float32))  # (N, 4)
                    # (N_reactor, N_ally, 4) pure distance check (no raymarch!)
                    same_team_mat = cur_st.unit_team[None, :] == cur_st.unit_team[:, None]  # (N_r, N_a)
                    al_in_dist = (
                        cur_st.unit_alive[None, :, None]
                        & same_team_mat[:, :, None]
                        & al_a4[None, :, :]
                        & (all_d4[None, :, :] <= (blast_r_all[:, None, None] + jnp.float32(0.2)))
                    )
                    any_dist_all = jnp.any(al_in_dist, axis=(1, 2))
                else:
                    all_d = jnp.sqrt(jnp.sum((cur_st.unit_pos - actor_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))  # (N,)
                    same_team_mat = cur_st.unit_team[None, :] == cur_st.unit_team[:, None]
                    al_in_dist = (
                        cur_st.unit_alive[None, :]
                        & same_team_mat
                        & (all_d[None, :] <= (blast_r_all[:, None] + jnp.float32(0.2)))
                    )
                    any_dist_all = jnp.any(al_in_dist, axis=1)

                if params.enable_wall_blast_block:
                    exp_need = elig_los & is_exp_w_all & (~can_gunbutt_all) & any_dist_all
                    any_exp_need = jnp.any(exp_need)

                    def _eval_exp_rays(_):
                        n_exp = jnp.sum(exp_need.astype(jnp.int32))
                        e_idxs = jnp.nonzero(exp_need, size=n_units, fill_value=0)[0].astype(jnp.int32)

                        def _ebody(carry):
                            k, blocked_arr = carry
                            ri = e_idxs[k]
                            if params.enable_large_unit_footprint:
                                al_bp4 = exp_pow_all[ri] * jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - aoe_fall_all[ri] * all_d4)
                                al_p4 = jax.vmap(lambda tp4, bp4: jax.vmap(lambda tp, bp: ray_blast_attenuation(cur_st.terrain, actor_pos, tp, bp))(tp4, bp4))(al_t4, al_bp4)
                                hit_ally = jnp.any(al_in_dist[ri] & (al_p4 > jnp.float32(0.0)))
                            else:
                                al_bp = exp_pow_all[ri] * jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - aoe_fall_all[ri] * all_d)
                                al_p = jax.vmap(lambda tp, bp: ray_blast_attenuation(cur_st.terrain, actor_pos, tp, bp))(cur_st.unit_pos, al_bp)
                                hit_ally = jnp.any(al_in_dist[ri] & (al_p > jnp.float32(0.0)))
                            blocked_arr = jnp.where((k < n_exp) & (jnp.arange(n_units, dtype=jnp.int32) == ri), hit_ally, blocked_arr)
                            return k + jnp.int32(1), blocked_arr

                        _, blk = jax.lax.while_loop(lambda c: c[0] < n_exp, _ebody, (jnp.int32(0), jnp.zeros((n_units,), dtype=jnp.bool_)))
                        return blk

                    ally_in_blast_all = gwhen(any_exp_need, _eval_exp_rays, jnp.zeros((n_units,), dtype=jnp.bool_))
                else:
                    ally_in_blast_all = any_dist_all
                block_exp_rf = is_exp_w_all & ally_in_blast_all & (~can_gunbutt_all)
                elig_los = elig_los & (~block_exp_rf)
            return elig_los

        final_elig = gwhen(any_pre_elig, _eval_los_and_exp, jnp.zeros((n_units,), dtype=jnp.bool_))
        scores = jnp.where(final_elig, sc_all, jnp.float32(-1.0))
        best_idx = jnp.argmax(scores)
        best_score = scores[best_idx]

        # Exact OpenXcom TileEngine.cpp#L971: triggers iff actor_score <= best_score
        should_fire = (best_score >= 0.0) & (actor_score <= best_score)
        return best_idx, should_fire

    def _fire(s, best_idx):
        # Exact OpenXcom melee reaction priority (TileEngine.cpp#L1028):
        # If enable_melee & actor stepped adjacent (Chebyshev == 1) & reactor has melee TU -> Stun Rod / Melee!
        r_pos = s.unit_pos[best_idx]
        a_pos = s.unit_pos[actor_idx]
        if params.enable_large_unit_footprint:
            h_f, w_f = s.terrain.shape
            offs_f = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
            r_t4_f = jnp.minimum(jnp.array([h_f - 1, w_f - 1], dtype=jnp.int32), r_pos[None, :] + offs_f)
            a_t4_f = jnp.minimum(jnp.array([h_f - 1, w_f - 1], dtype=jnp.int32), a_pos[None, :] + offs_f)
            r_a4_f = jnp.array([True, False, False, False], dtype=jnp.bool_) | s.unit_is_large[best_idx]
            a_a4_f = jnp.array([True, False, False, False], dtype=jnp.bool_) | s.unit_is_large[actor_idx]
            if params.enable_exact_melee:
                pair_f = jax.vmap(lambda rt: is_valid_melee_pair(s.terrain, rt, a_t4_f))(r_t4_f)
            else:
                pair_f = jnp.maximum(jnp.abs(r_t4_f[:, None, 0] - a_t4_f[None, :, 0]), jnp.abs(r_t4_f[:, None, 1] - a_t4_f[None, :, 1])) == 1
            is_adj = jnp.any(pair_f & r_a4_f[:, None] & a_a4_f[None, :])
        else:
            if params.enable_exact_melee:
                is_adj = is_valid_melee_pair(s.terrain, r_pos, a_pos)
            else:
                is_adj = jnp.maximum(jnp.abs(r_pos[0] - a_pos[0]), jnp.abs(r_pos[1] - a_pos[1])) == 1
        if params.enable_oxce_rf_overhaul:
            # OXCE TileEngine.cpp:2596, 2810: adjacent non-large reactor (or 2x2 Reaper) uses melee/gun-butt (>= melee_tu)
            is_chry_z = (s.unit_species[best_idx] == SPECIES_CHRYSSALID) | (s.unit_species[best_idx] == SPECIES_ZOMBIE)
            is_reap_f = jnp.bool_(False)
            if params.enable_full_xcom1_roster:
                is_reap_f = s.unit_species[best_idx] == SPECIES_REAPER
                is_chry_z = is_chry_z | is_reap_f | (s.unit_species[best_idx] == SPECIES_SILACOID)
            melee_tu = jnp.where(
                (params.enable_exact_zombification | params.enable_exact_melee | params.enable_full_xcom1_roster) & is_chry_z,
                jnp.int32(15),
                get_action_tu_cost(s.unit_max_tu[best_idx], jnp.int32(params.rules.stun_rod_tu_pct)),
            )
            got_hit_f1 = (
                s.unit_was_hit_by[best_idx, actor_idx]
                if (params.enable_exact_hit_memory_and_berserk and s.unit_was_hit_by is not None)
                else s.unit_got_hit[best_idx]
            )
            if params.enable_large_unit_footprint:
                facing_ok = jnp.any(
                    jax.vmap(lambda rt: jax.vmap(lambda at: in_view_sector(rt, s.unit_facing[best_idx], at))(a_t4_f))(r_t4_f)
                    & pair_f & r_a4_f[:, None] & a_a4_f[None, :]
                ) | got_hit_f1
            else:
                facing_ok = in_view_sector(r_pos, s.unit_facing[best_idx], a_pos) | got_hit_f1
            use_melee = params.enable_melee & ((~s.unit_is_large[best_idx]) | is_reap_f) & is_adj & facing_ok & (s.unit_tu[best_idx] >= melee_tu)
        elif params.enable_exact_rf_triggers:
            # OpenXcom TileEngine.cpp:1028 & validMeleeRange (TileEngine.cpp:2875):
            # Melee RF requires reactor facing/in_view_sector toward actor & a melee-capable weapon/species!
            is_chry_z = (s.unit_species[best_idx] == SPECIES_CHRYSSALID) | (s.unit_species[best_idx] == SPECIES_ZOMBIE)
            is_reap_f = jnp.bool_(False)
            if params.enable_full_xcom1_roster:
                is_reap_f = s.unit_species[best_idx] == SPECIES_REAPER
                is_chry_z = is_chry_z | is_reap_f | (s.unit_species[best_idx] == SPECIES_SILACOID)
            melee_tu = jnp.where(
                (params.enable_exact_zombification | params.enable_exact_melee | params.enable_full_xcom1_roster) & is_chry_z,
                jnp.int32(15),
                get_action_tu_cost(s.unit_max_tu[best_idx], jnp.int32(params.rules.stun_rod_tu_pct)),
            )
            melee_cap = ((~s.unit_is_large[best_idx]) & ((s.unit_orig_team[best_idx] == 0) | (s.unit_species[best_idx] == SPECIES_SOLDIER) | is_chry_z)) | is_reap_f
            got_hit_f2 = (
                s.unit_was_hit_by[best_idx, actor_idx]
                if (params.enable_exact_hit_memory_and_berserk and s.unit_was_hit_by is not None)
                else s.unit_got_hit[best_idx]
            )
            # OpenXcom TileEngine.cpp canMakeSnap: BT_MELEE needs validMeleeRange(unit, target, unit->getDirection()):
            # the target must be on the tile the reactor FACES (got-hit only makes it a candidate, it does not turn it).
            _face_dir = lambda rt, at: direction_from_delta(at[0] - rt[0], at[1] - rt[1]) == s.unit_facing[best_idx]
            if params.enable_large_unit_footprint:
                facing_ok = jnp.any(
                    jax.vmap(lambda rt: jax.vmap(lambda at: _face_dir(rt, at))(a_t4_f))(r_t4_f)
                    & pair_f & r_a4_f[:, None] & a_a4_f[None, :]
                )
            else:
                facing_ok = _face_dir(r_pos, a_pos)
            use_melee = params.enable_melee & melee_cap & is_adj & facing_ok & (s.unit_tu[best_idx] > melee_tu)
        else:
            melee_tu = get_action_tu_cost(s.unit_max_tu[best_idx], jnp.int32(params.rules.stun_rod_tu_pct))
            use_melee = params.enable_melee & (~s.unit_is_large[best_idx]) & is_adj & (s.unit_tu[best_idx] > melee_tu)
        s_m, d_m, k_m = resolve_melee_attack(s, params, best_idx, actor_idx, jnp.bool_(True))
        s_f, d_f, k_f = resolve_fire_action(s, params, best_idx, actor_idx, jnp.int32(MODE_SNAP), jnp.bool_(True), max_pellets=1)
        sel = lambda a, b: a if a is b else jnp.where(use_melee, a, b)
        s_rf_out = jax.tree_util.tree_map(sel, s_m, s_f)
        if params.enable_exact_xcom1_rules_and_cqc and params.enable_oxce_rf_threshold_and_killer_reveal:
            # OpenXcom BattlescapeGame.cpp:717-720: attribute RF kills to the actual reactor `best_idx`!
            from jaxcom.mechanics.equipment import apply_killer_reveal
            s_rf_out = apply_killer_reveal(s_rf_out, params, s.unit_alive, best_idx)
        return s_rf_out, sel(d_m, d_f), sel(k_m, k_f)

    def _apply_armed_civ_rf(carry_rf, esh_in=None, ec_in=None):
        """OXCE MeridianOXC TileEngine.cpp:2567: armed neutral civilians reaction-fire at hostile Team 1 aliens!
        esh_in / ec_in: shade map / edge code of carry_rf's state (R3 carry), else recomputed."""
        s_c, td_c, tk_c = carry_rf
        if not params.enable_oxce_sneak_and_rf_threshold:
            return carry_rf
        a_pos_c = s_c.unit_pos[actor_idx]
        a_sc_c = reaction_score(s_c.unit_reactions[actor_idx], s_c.unit_tu[actor_idx], s_c.unit_max_tu[actor_idx])
        civ_rf_sc = jnp.float32(30.0)
        can_civ_try = (
            enabled
            & jnp.asarray(params.enable_civilians, dtype=jnp.bool_)
            & jnp.asarray(params.enable_exact_civilians, dtype=jnp.bool_)
            & s_c.unit_alive[actor_idx]
            & (s_c.unit_team[actor_idx] == 1)
            & (civ_rf_sc >= a_sc_c)
            & jnp.any(s_c.civ_alive)  # w_R3.3: exact (no live civilian -> civ_elig all False)
        )
        h_c, w_c = s_c.terrain.shape
        if params.enable_large_unit_footprint:
            offs_c = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
            a_t4_c = jnp.minimum(jnp.array([h_c - 1, w_c - 1], dtype=jnp.int32), a_pos_c[None, :] + offs_c)
            a_act4_c = jnp.array([True, False, False, False], dtype=jnp.bool_) | s_c.unit_is_large[actor_idx]
            d2_all_c = jnp.sum((s_c.civ_pos[:, None, :] - a_t4_c[None, :, :]) ** 2, axis=-1)
            any_civ_cand = can_civ_try & jnp.any(s_c.civ_alive & jnp.any(a_act4_c[None, :] & (d2_all_c <= 36), axis=-1))
        else:
            d2_c_pre = jnp.sum((s_c.civ_pos - a_pos_c[None, :]) ** 2, axis=-1)
            any_civ_cand = can_civ_try & jnp.any(s_c.civ_alive & (d2_c_pre <= 36))

        def _eval_and_fire_civ(c_in):
            sc, tdc, tkc = c_in
            # Note: (d2 <= 36) & ((esh <= 9) | (d2 <= 81)) is identically (d2 <= 36), so night-shade
            # compute_effective_shade_from_state (JFA fire/lamp/radial light) is mathematically dead here!
            # Hoist edge_code ONCE outside the civilian x footprint LOS vmaps.
            # merged R3 carry: reuse the edge code of this state passed by the caller, else compute it here
            ec_c = ec_in if ec_in is not None else _ec(sc)
            if ec_in is not None and _R3.selfcheck_on():
                _R3.check_equal("civrf_ec", (ec_in,), (_ec(sc),))
            if geom is not None:
                t_f_c = sc.terrain.reshape(-1)
                s_f_c = sc.smoke.reshape(-1)
                wb_c = pack_tile_bitmask((t_f_c == 2) | (t_f_c == 3), geom.ray_bitmask.shape[-1]) if geom.use_table else None
                hs_c = jnp.any(s_f_c > 0)
            if params.enable_large_unit_footprint:
                def _civ_chk(cp):
                    def _t4(k):
                        tp = a_t4_c[k]
                        d2_k = jnp.sum((cp - tp) ** 2)
                        if geom is not None:
                            los_k = fast_has_los(geom, t_f_c, s_f_c, cp[0] * w_c + cp[1], tp[0] * w_c + tp[1], wall_bits=wb_c, has_smoke=hs_c, near_smoke_halving=params.enable_oxce_vision_and_flammability, edge_code=ec_c)
                        else:
                            los_k = has_los(sc.terrain, sc.smoke, cp, tp)
                        ok_k = a_act4_c[k] & (d2_k <= 36) & los_k
                        return ok_k, d2_k
                    oks, d2s = jax.vmap(_t4)(jnp.arange(4, dtype=jnp.int32))
                    return jnp.any(oks), jnp.min(jnp.where(oks, d2s, jnp.int32(999)))
                c_ok_v, d2_c = jax.vmap(_civ_chk)(sc.civ_pos)
                civ_elig = sc.civ_alive & c_ok_v
            else:
                d2_c = d2_c_pre
                if geom is not None:
                    a_f_c = a_pos_c[0] * w_c + a_pos_c[1]
                    c_los = jax.vmap(
                        lambda cp: fast_has_los(geom, t_f_c, s_f_c, cp[0] * w_c + cp[1], a_f_c, wall_bits=wb_c, has_smoke=hs_c, near_smoke_halving=params.enable_oxce_vision_and_flammability, edge_code=ec_c)
                    )(sc.civ_pos)
                else:
                    c_los = jax.vmap(lambda cp: has_los(sc.terrain, sc.smoke, cp, a_pos_c))(sc.civ_pos)
                civ_elig = sc.civ_alive & (d2_c <= 36) & c_los
            best_civ = jnp.argmin(jnp.where(civ_elig, d2_c, jnp.int32(9999)))
            fire_civ = can_civ_try & jnp.any(civ_elig)

            def _do_civ_shot(c_s):
                sc, tdc, tkc = c_s
                rng_c, k_hit_c, k_dmg_c, k_side_c, k_st_c = jax.random.split(sc.rng, 5)
                hit_c = jax.random.uniform(k_hit_c, ()) < jnp.float32(0.55)
                # Pistol AP shot (power=26, 0..200% roll, DT_AP) using exact directional armor side & armor wear (BattleUnit.cpp:1118,1198,1213)!
                raw_c = jax.random.randint(k_dmg_c, (), 0, 53)
                dm_c = get_damage_modifier(params, sc.unit_armor_id[actor_idx], jnp.int32(DT_AP))
                civ_p = sc.civ_pos[best_civ]
                side_c = jnp.where(
                    jnp.asarray(params.enable_directional_armor, dtype=jnp.bool_),
                    compute_hit_side(k_side_c, civ_p, a_pos_c, sc.unit_facing[actor_idx]),
                    jnp.int32(0),
                )
                arm_c = sc.unit_armor[actor_idx, side_c]
                net_c = jnp.where(hit_c, jnp.maximum(jnp.int32(0), jnp.floor(raw_c.astype(jnp.float32) * dm_c).astype(jnp.int32) - arm_c), jnp.int32(0))
                nhp_c = jnp.maximum(jnp.int32(0), sc.unit_hp[actor_idx] - net_c)
                # BattleUnit.cpp:1213 armor wear & BattleUnit.cpp:1198 collateral stun
                wear_c = jnp.where(net_c > 0, (net_c // 10) + 1, jnp.int32(0))
                new_arm_c = set_at(sc.unit_armor, (actor_idx, side_c), jnp.maximum(jnp.int32(0), arm_c - wear_c))
                can_st_c = (~sc.unit_is_large[actor_idx]) & (get_damage_modifier(params, sc.unit_armor_id[actor_idx], jnp.int32(DT_STUN)) > 0.0)
                st_add_c = jnp.where((net_c > 0) & can_st_c, jax.random.randint(k_st_c, (), 0, jnp.maximum(jnp.int32(1), (net_c // 4) + 1)), jnp.int32(0))
                nst_c = sc.unit_stun[actor_idx] + st_add_c
                stun_ko_c = hit_c & (nhp_c > 0) & (nst_c >= nhp_c)
                killed_c = hit_c & (net_c > 0) & ((nhp_c <= 0) | stun_ko_c)
                if params.enable_exact_unconscious:
                    non_cap_c = sc.unit_is_large[actor_idx] | (sc.unit_species[actor_idx] == SPECIES_ZOMBIE)
                    nhp_c = jnp.where(stun_ko_c & non_cap_c, jnp.int32(0), nhp_c)
                    stun_ko_c = stun_ko_c & (~non_cap_c)
                nunc_c = jnp.where(jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & stun_ko_c, jnp.bool_(True), sc.unit_unconscious[actor_idx])
                if params.enable_large_unit_footprint:
                    ng_c = jnp.where(killed_c, stamp_grid_unit(sc.unit_grid, a_pos_c, sc.unit_is_large[actor_idx], jnp.int8(-1)), sc.unit_grid)
                else:
                    ng_c = jnp.where(killed_c, set_at(sc.unit_grid, (a_pos_c[0], a_pos_c[1]), jnp.int8(-1)), sc.unit_grid)
                so = sc.replace(
                    rng=rng_c,
                    unit_hp=set_at(sc.unit_hp, actor_idx, nhp_c),
                    unit_stun=set_at(sc.unit_stun, actor_idx, nst_c),
                    unit_armor=new_arm_c,
                    unit_alive=set_at(sc.unit_alive, actor_idx, sc.unit_alive[actor_idx] & (~killed_c)),
                    unit_unconscious=set_at(sc.unit_unconscious, actor_idx, nunc_c),
                    unit_grid=ng_c,
                    unit_got_hit=set_at(sc.unit_got_hit, actor_idx, sc.unit_got_hit[actor_idx] | (net_c > 0)),
                )
                if params.enable_exact_zombification:
                    km_c = (jnp.arange(sc.unit_alive.shape[0], dtype=jnp.int32) == actor_idx) & (killed_c & (nhp_c <= 0))
                    so = hatch_dead_zombies(so, params, km_c)
                if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
                    cas_cr = (killed_c & (nhp_c <= 0)) if params.enable_exact_throw_facing_and_blast_cleanup else killed_c
                    km_c = (jnp.arange(sc.unit_alive.shape[0], dtype=jnp.int32) == actor_idx) & cas_cr
                    so = so.replace(
                        unit_morale=apply_casualty_morale(
                            so.unit_morale, sc.unit_alive, sc.unit_orig_team, sc.unit_team,
                            sc.unit_bravery, sc.unit_is_large, params, km_c, killer_idx=None, unit_rank=sc.unit_rank,
                        )
                    )
                return so, tdc + net_c, tkc + killed_c.astype(jnp.int32)

            # only the games that actually fire run the shot (merged compact_gwhen)
            return compact_gwhen(fire_civ, _do_civ_shot, c_in)

        return gwhen(any_civ_cand, _eval_and_fire_civ, carry_rf)

    if params.enable_oxce_rf_overhaul:
        # OXCE TileEngine.cpp:2515-2538: up to 10 reaction shots with floating-point virtual reactionReduction decrement!
        n_u_rf = state.unit_alive.shape[0]
        pen0 = jnp.zeros((n_u_rf,), dtype=jnp.float32)
        best0, should0 = _pick_reactor(state, pen0, eff_shade_in=esh0, ec_in=ec0)
        fire0 = enabled & should0

        if r3_pick:
            def _run_oxce_rf_r3(carry0):
                s0, td0, tk0, esh_i, ec_i = carry0

                def _cond(wc):
                    return wc[5] & (wc[8] < 10)

                def _fire_and_pick(c_in):
                    sc, tdc, tkc, penc, bi, _, esh_c, ec_cc = c_in
                    sn, dn, kn = _fire(sc, bi)
                    # OXCE TileEngine.cpp:2535, 2716 (see the plain loop below)
                    pen_next = penc if params.enable_exact_hit_memory_and_berserk else add_at(penc, bi, jnp.float32(0.5))
                    esh_n = _esh(sn)
                    ec_n = _ec(sn)
                    bi_n, sh_n = _pick_reactor(sn, pen_next, eff_shade_in=esh_n, ec_in=ec_n)
                    return sn, tdc + dn, tkc + kn, pen_next, bi_n, enabled & sh_n, esh_n, ec_n

                def _body(wc):
                    go, it = wc[5], wc[8]
                    out = compact_gwhen(go, _fire_and_pick, wc[:8])
                    if _R3.selfcheck_on():
                        _R3.check_equal("rf_loop_shade_ec", (out[6], out[7]), (_esh(out[0]), _ec(out[0])))
                        bchk, schk = _pick_reactor(out[0], out[3], eff_shade_in=out[6], ec_in=out[7])
                        _R3.check_equal("rf_loop_pick", jnp.where(go, out[5], False), jnp.where(go, enabled & schk, False))
                        _R3.check_equal("rf_loop_bi", jnp.where(go & out[5], out[4], 0), jnp.where(go & out[5], bchk, 0))
                    return tuple(out) + (it + jnp.int32(1),)

                wf = jax.lax.while_loop(
                    _cond, _body, (s0, td0, tk0, pen0, best0, fire0, esh_i, ec_i, jnp.int32(0))
                )
                return wf[0], wf[1], wf[2], wf[6], wf[7]

            sf, tdf, tkf, eshf, ecf = gwhen(fire0, _run_oxce_rf_r3, (state, jnp.int32(0), jnp.int32(0), esh0, ec0))
            return _apply_armed_civ_rf((sf, tdf, tkf), eshf, ecf)

        def _run_oxce_rf(carry0):
            s0, td0, tk0, esh_i, ec_i = carry0

            def _cond(wc):
                return wc[4] & (wc[5] < 10)

            def _body(wc):
                sc, tdc, tkc, penc, _, it, esh_c, ec_cc = wc
                bi, sh = _pick_reactor(sc, penc, eff_shade_in=esh_c, ec_in=ec_cc)
                fn = enabled & sh
                def _do_next(c_in):
                    sn, dn, kn = _fire(c_in[0], bi)
                    # OXCE TileEngine.cpp:2535, 2716: _fire already deducts shot TU from sn.unit_tu[bi], which
                    # reduces reaction_score by exact 1.0 * shot_tu * react / max_tu; avoid extra +0.5 double-penalty!
                    pen_next = c_in[3] if params.enable_exact_hit_memory_and_berserk else add_at(c_in[3], bi, jnp.float32(0.5))
                    if r3_carry:
                        return sn, c_in[1] + dn, c_in[2] + kn, pen_next, _esh(sn), _ec(sn)
                    return sn, c_in[1] + dn, c_in[2] + kn, pen_next, c_in[4], c_in[5]
                # Compacted: only the games whose reactor fires in this iteration resolve the shot.
                sc2, tdc2, tkc2, penc2, esh2, ec2 = compact_gwhen(fn, _do_next, (sc, tdc, tkc, penc, esh_c, ec_cc))
                return sc2, tdc2, tkc2, penc2, fn, it + jnp.int32(1), esh2, ec2

            sf, tdf, tkf, _, _, _, eshf, ecf = jax.lax.while_loop(
                _cond, _body, (s0, td0, tk0, pen0, fire0, jnp.int32(0), esh_i, ec_i)
            )
            return sf, tdf, tkf, eshf, ecf

        sf, tdf, tkf, eshf, ecf = gwhen(fire0, _run_oxce_rf, (state, jnp.int32(0), jnp.int32(0), esh0, ec0))
        return _apply_armed_civ_rf((sf, tdf, tkf), eshf, ecf)

    if params.enable_exact_rf_triggers:
        # OpenXcom TileEngine.cpp:839: uncapped while-loop (safety cap 8) inside a single gwhen
        # -> O(1) trace/compile size (traced ONCE instead of N nested levels!) and zero cost when no reactor fires!
        best0, should0 = _pick_reactor(state, eff_shade_in=esh0, ec_in=ec0)
        fire0 = enabled & should0

        if r3_pick:
            def _run_rf_loop_r3(carry0):
                s0, td0, tk0, esh_i, ec_i = carry0

                def _cond(wc):
                    return wc[4] & (wc[7] < 8)

                def _fire_and_pick(c_in):
                    sc, tdc, tkc, bi, _, esh_c, ec_cc = c_in
                    sn, dn, kn = _fire(sc, bi)
                    esh_n = _esh(sn)
                    ec_n = _ec(sn)
                    bi_n, sh_n = _pick_reactor(sn, eff_shade_in=esh_n, ec_in=ec_n)
                    return sn, tdc + dn, tkc + kn, bi_n, enabled & sh_n, esh_n, ec_n

                def _body(wc):
                    go, it = wc[4], wc[7]
                    out = compact_gwhen(go, _fire_and_pick, wc[:7])
                    if _R3.selfcheck_on():
                        _R3.check_equal("rf_loop_shade_ec", (out[5], out[6]), (_esh(out[0]), _ec(out[0])))
                    return tuple(out) + (it + jnp.int32(1),)

                wf = jax.lax.while_loop(
                    _cond, _body, (s0, td0, tk0, best0, fire0, esh_i, ec_i, jnp.int32(0))
                )
                return wf[0], wf[1], wf[2], wf[5], wf[6]

            sf, tdf, tkf, eshf, ecf = gwhen(fire0, _run_rf_loop_r3, (state, jnp.int32(0), jnp.int32(0), esh0, ec0))
            return _apply_armed_civ_rf((sf, tdf, tkf), eshf, ecf)

        def _run_rf_loop(carry0):
            s0, td0, tk0, esh_i, ec_i = carry0

            def _cond(wc):
                return wc[3] & (wc[4] < 8)

            def _body(wc):
                sc, tdc, tkc, _, it, esh_c, ec_cc = wc
                bi, sh = _pick_reactor(sc, eff_shade_in=esh_c, ec_in=ec_cc)
                fn = enabled & sh
                def _do_next(c_in):
                    sn, dn, kn = _fire(c_in[0], bi)
                    if r3_carry:
                        return sn, c_in[1] + dn, c_in[2] + kn, _esh(sn), _ec(sn)
                    return sn, c_in[1] + dn, c_in[2] + kn, c_in[3], c_in[4]
                sc2, tdc2, tkc2, esh2, ec2 = compact_gwhen(fn, _do_next, (sc, tdc, tkc, esh_c, ec_cc))
                return sc2, tdc2, tkc2, fn, it + jnp.int32(1), esh2, ec2

            sf, tdf, tkf, _, _, eshf, ecf = jax.lax.while_loop(
                _cond, _body, (s0, td0, tk0, fire0, jnp.int32(0), esh_i, ec_i)
            )
            return sf, tdf, tkf, eshf, ecf

        sf, tdf, tkf, eshf, ecf = gwhen(fire0, _run_rf_loop, (state, jnp.int32(0), jnp.int32(0), esh0, ec0))
        return _apply_armed_civ_rf((sf, tdf, tkf), eshf, ecf)

    def _sub_step(level, carry):
        cur_st, tot_dmg, tot_kills = carry
        if level == 0:
            best_idx, should_fire = _pick_reactor(cur_st, eff_shade_in=esh0, ec_in=ec0)
        else:
            best_idx, should_fire = _pick_reactor(cur_st)
        fire_now = enabled & should_fire

        def _do(c):
            s, td, tk = c
            s2, dmg, killed = _fire(s, best_idx)
            out = (s2, td + dmg, tk + killed)
            if level + 1 < MAX_REACTIONS_PER_ACTION:
                out = gwhen(fire_now, lambda cc: _sub_step(level + 1, cc), out)
            return out

        return gwhen(fire_now, _do, carry)

    return _apply_armed_civ_rf(_sub_step(0, (state, jnp.int32(0), jnp.int32(0))))
