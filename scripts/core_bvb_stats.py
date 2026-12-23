"""Brutal-vs-Brutal statistics, unused-TU audit, invariant checks, and hit-rate-by-distance/mode report for JaxCom-Core.

Usage:
  python scripts/core_bvb_stats.py --presets core_easy,core_hard,core_exact --games 256 --hit-range
  python scripts/core_bvb_stats.py --presets core_easy --games 16 --max-steps 1024 --hit-range   # fast CPU smoke

Reports per preset:
  - Win/loss/draw balance (w0, w1, draw, draw%, decisive%, w0 share of decisive, first-mover win%)
  - Episode length (mean/median/p90 turns and steps)
  - Unused TU at end of turn (mean unused TU per alive unit, % of max_tu unused, early/mid/late breakdown)
  - Action mix (% move, turn, kneel, snap, aimed, auto, HE, reload, end_turn)
  - Combat stats (kills/game, damage/game, survivors/game, min morale, freezes/game)
  - Empirical in-game hit rate by distance bucket AND by fire mode (Snap / Aimed / Auto)
  - Zero-violation runtime invariant audit (neg_tu, dead_act, teleport, wall_shot, unseen_tgt, nan)
  - Optional controlled open-field hit-rate-by-distance & fire-mode table (--hit-range)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.core_config import (
    CORE_CLASS_RIFLE,
    CORE_CLASS_SHOTGUN,
    CORE_CLASS_SNIPER,
    make_core_env_params,
)
from jaxcom.mechanics.combat import (
    MODE_AIMED,
    MODE_AUTO,
    MODE_SNAP,
    get_firing_accuracy,
    resolve_fire_action,
    trace_physical_ballistic_ray,
)
from jaxcom.mechanics.core_tables import (
    has_los_bitset,
    precompute_core_lit_bits,
    precompute_core_los_bits,
    precompute_core_tile_tables,
)


def _build_core_tables(terrain: jnp.ndarray):
    los_b = precompute_core_los_bits(terrain)
    tinfo, wadj, sscore = precompute_core_tile_tables(terrain, None, False, los_b)
    lit_b = precompute_core_lit_bits(jnp.ones(terrain.shape, dtype=jnp.bool_), False)
    return los_b, tinfo, wadj, sscore, lit_b
from jaxcom.state import TILE_HALF_COVER, TILE_OPEN

DIST_BUCKETS = ((1, 3), (4, 6), (7, 10), (11, 15), (16, 20))
MODE_NAMES = ("snap", "aimed", "auto")
ACTION_NAMES = ("move", "turn", "kneel", "snap", "aimed", "auto", "he", "reload", "end_turn")


def run_bvb_stats(
    preset: str,
    n_games: int = 64,
    max_steps: int = 2560,
    seed: int = 200,
    difficulty: str = "veteran",
    chunk_len: int = 64,
    map_gen: str | None = None,
) -> dict:
    """Run N balanced Brutal-vs-Brutal mirror games with full telemetry & invariant checks."""
    t0 = time.time()
    kwargs = {"difficulty": difficulty, "apply_difficulty_stats": False}
    if map_gen is not None:
        kwargs["map_gen"] = map_gen
    env, params = make_core_env_params(preset, **kwargs)
    n = env.units_per_team
    k_per_u = env.actions_per_unit
    end_turn_a = env.end_turn_action
    w_map = env.width

    def _step_one(carry, _):
        (
            rng, st, obs, steps,
            act_counts,        # (9,) int32
            shot_att_bkt,      # (5,) int32
            shot_hit_bkt,      # (5,) int32
            shot_att_mode,     # (3,) int32: snap/aimed/auto
            shot_hit_mode,     # (3,) int32: snap/aimed/auto
            inv_viol,          # (6,) int32: [neg_tu, dead_act, teleport, wall_shot, unseen_tgt, nan]
            min_morale,        # int32
            freeze_cnt,        # int32
            et_tu_sum,         # (3,) float32: sum of remaining TU at ALL end_turns (explicit + forced) [t<=5, 6..20, >20]
            et_max_tu_sum,     # (3,) float32: sum of max TU of alive finishing-team units at ALL end_turns
            et_alive_cnt,      # (3,) int32: sum of alive finishing-team units at ALL end_turns
            et_turns_cnt,      # (3,) int32: number of ALL end_turn events per phase
            et_forced_cnt,     # (3,) int32: number of FORCED end_turn events (max_steps_per_turn / no legal acts)
            et_expl_tu_sum,    # float32: explicit-only unused TU sum (for comparison)
            et_expl_max_sum,   # float32: explicit-only max TU sum (for comparison)
        ) = carry
        rng, k_ai, k_st = jax.random.split(rng, 3)
        prev_done = st.done
        live = ~prev_done

        a = brutal_ai_action(env, k_ai, st, params, action_mask=obs["action_mask"], core_mode=True, difficulty=difficulty)

        # Decode action kind & actor/target before stepping
        is_et = a == jnp.int32(end_turn_a)
        lu = jnp.where(is_et, jnp.int32(0), a // jnp.int32(k_per_u))
        la = jnp.where(is_et, jnp.int32(-1), a % jnp.int32(k_per_u))
        team = st.active_team
        uid = team * jnp.int32(n) + lu

        is_move = (~is_et) & (la >= 0) & (la < 8)
        is_turn = (~is_et) & (la >= 8) & (la < 10)
        is_kneel = (~is_et) & (la == 10)
        is_fire = (~is_et) & (la >= 11) & (la < 11 + 3 * n)
        fire_idx = jnp.clip(la - 11, 0, 3 * n - 1)
        f_mode = fire_idx // jnp.int32(n)
        is_snap = is_fire & (f_mode == 0)
        is_aimed = is_fire & (f_mode == 1)
        is_auto = is_fire & (f_mode == 2)
        is_he = (~is_et) & (la >= 11 + 3 * n) & (la < 11 + 4 * n)
        is_reload = (~is_et) & (la == 11 + 4 * n)

        le_fire = fire_idx % jnp.int32(n)
        le_he = jnp.clip(la - (11 + 3 * n), 0, n - 1)
        le = jnp.where(is_fire, le_fire, le_he)
        eid = (jnp.int32(1) - team) * jnp.int32(n) + le

        # Pre-step invariant inputs
        actor_alive_pre = st.unit_alive[uid]
        tgt_alive_pre = st.unit_alive[eid]
        u_pos_pre = st.unit_pos[uid]
        e_pos_pre = st.unit_pos[eid]
        e_vis_pre = st.visible[team, e_pos_pre[0], e_pos_pre[1]]
        u_flat = u_pos_pre[0] * jnp.int32(w_map) + u_pos_pre[1]
        e_flat = e_pos_pre[0] * jnp.int32(w_map) + e_pos_pre[1]
        los_ok = (
            has_los_bitset(st.core_los_bits, u_flat, e_flat)
            if st.core_los_bits is not None
            else jnp.bool_(True)
        )
        e_hp_pre = st.unit_hp[eid]
        e_arm_pre = jnp.sum(st.unit_armor[eid])

        obs2, st2, r, _, _ = env.step(k_st, st, a, params)

        # Action histogram
        a_vec = jnp.array(
            [is_move, is_turn, is_kneel, is_snap, is_aimed, is_auto, is_he, is_reload, is_et],
            dtype=jnp.int32,
        )
        act_counts = act_counts + jnp.where(live, a_vec, jnp.int32(0))

        # Empirical hit rate by distance bucket AND by fire mode
        dy = e_pos_pre[0] - u_pos_pre[0]
        dx = e_pos_pre[1] - u_pos_pre[1]
        dist = jnp.sqrt((dy * dy + dx * dx).astype(jnp.float32))
        bkt_idx = jnp.where(
            dist <= 3.5, 0,
            jnp.where(dist <= 6.5, 1,
            jnp.where(dist <= 10.5, 2,
            jnp.where(dist <= 15.5, 3, 4))),
        )
        did_hit_any = (st2.unit_hp[eid] < e_hp_pre) | (jnp.sum(st2.unit_armor[eid]) < e_arm_pre)
        bkt_oh = (jnp.arange(5, dtype=jnp.int32) == bkt_idx).astype(jnp.int32)
        shot_att_bkt = shot_att_bkt + jnp.where(live & is_fire, bkt_oh, jnp.int32(0))
        shot_hit_bkt = shot_hit_bkt + jnp.where(live & is_fire & did_hit_any, bkt_oh, jnp.int32(0))

        mode_oh = (jnp.arange(3, dtype=jnp.int32) == f_mode).astype(jnp.int32)
        shot_att_mode = shot_att_mode + jnp.where(live & is_fire, mode_oh, jnp.int32(0))
        shot_hit_mode = shot_hit_mode + jnp.where(live & is_fire & did_hit_any, mode_oh, jnp.int32(0))

        # Unused TU at ALL end-turns (explicit end_turn_action AND forced end-turns from max_steps_per_turn
        # or no legal actions). _apply_end_turn only resets next_team's unit_tu, so st2.unit_tu holds the
        # exact post-final-action remaining TU of the finishing team (`team`).
        turn_ended = live & (st2.turn_count > st.turn_count)
        forced_et = turn_ended & (~is_et)
        fin_alive_post = (st2.unit_team == team) & st2.unit_alive
        rem_tu_team = jnp.sum(jnp.where(fin_alive_post, st2.unit_tu, jnp.int32(0))).astype(jnp.float32)
        max_tu_team = jnp.sum(jnp.where(fin_alive_post, st2.unit_max_tu, jnp.int32(0))).astype(jnp.float32)
        n_alive_team = jnp.sum(fin_alive_post).astype(jnp.int32)
        phase_idx = jnp.where(st.turn_count <= jnp.int32(5), 0, jnp.where(st.turn_count <= jnp.int32(20), 1, 2))
        phase_oh = (jnp.arange(3, dtype=jnp.int32) == phase_idx)
        et_tu_sum = et_tu_sum + jnp.where(turn_ended & phase_oh, rem_tu_team, jnp.float32(0.0))
        et_max_tu_sum = et_max_tu_sum + jnp.where(turn_ended & phase_oh, max_tu_team, jnp.float32(0.0))
        et_alive_cnt = et_alive_cnt + jnp.where(turn_ended & phase_oh, n_alive_team, jnp.int32(0))
        et_turns_cnt = et_turns_cnt + jnp.where(turn_ended & phase_oh, jnp.int32(1), jnp.int32(0))
        et_forced_cnt = et_forced_cnt + jnp.where(forced_et & phase_oh, jnp.int32(1), jnp.int32(0))
        et_expl_tu_sum = et_expl_tu_sum + jnp.where(turn_ended & is_et, rem_tu_team, jnp.float32(0.0))
        et_expl_max_sum = et_expl_max_sum + jnp.where(turn_ended & is_et, max_tu_team, jnp.float32(0.0))

        # Runtime invariant checks
        v_neg_tu = live & jnp.any(st2.unit_tu < 0)
        v_dead_act = live & (~is_et) & (~actor_alive_pre)
        cheb = jnp.max(jnp.abs(st2.unit_pos - st.unit_pos), axis=-1)
        stayed_alive = st.unit_alive & st2.unit_alive
        v_teleport = live & (jnp.any(cheb > 1) | ((~is_move) & jnp.any(stayed_alive & (cheb > 0))))
        v_wall_shot = live & (is_fire | is_he) & (~los_ok)
        v_unseen_tgt = live & (is_fire | is_he) & (~(tgt_alive_pre & e_vis_pre))
        v_nan = jnp.any(jnp.isnan(r)) | jnp.any(jnp.isnan(obs2["spatial"]))
        v_vec = jnp.array([v_neg_tu, v_dead_act, v_teleport, v_wall_shot, v_unseen_tgt, v_nan], dtype=jnp.int32)
        inv_viol = inv_viol + v_vec

        # Morale & freeze telemetry
        alive_mor = jnp.where(st2.unit_alive, st2.unit_morale, jnp.int32(100))
        min_morale = jnp.minimum(min_morale, jnp.min(alive_mor))
        freeze_cnt = freeze_cnt + jnp.where(
            turn_ended, jnp.sum(st2.unit_alive & st2.unit_panicked).astype(jnp.int32), jnp.int32(0)
        )

        return (
            rng, st2, obs2, steps + live.astype(jnp.int32),
            act_counts, shot_att_bkt, shot_hit_bkt, shot_att_mode, shot_hit_mode,
            inv_viol, min_morale, freeze_cnt,
            et_tu_sum, et_max_tu_sum, et_alive_cnt, et_turns_cnt,
            et_forced_cnt, et_expl_tu_sum, et_expl_max_sum,
        ), None

    v_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    v_obs = jax.jit(jax.vmap(env.get_obs, in_axes=(0, None)))
    v_chunk = jax.jit(jax.vmap(lambda c: jax.lax.scan(_step_one, c, None, length=chunk_len)[0]))

    rkeys = jax.random.split(jax.random.PRNGKey(seed + 10000), n_games)
    obs, st = v_reset(rkeys, params)
    start_team = (jnp.arange(n_games, dtype=jnp.int32) >= (n_games // 2)).astype(jnp.int32)
    st = st.replace(active_team=start_team)
    obs = v_obs(st, params)

    carry = (
        jax.random.split(jax.random.PRNGKey(seed), n_games),
        st,
        obs,
        jnp.zeros((n_games,), jnp.int32),
        jnp.zeros((n_games, 9), jnp.int32),
        jnp.zeros((n_games, 5), jnp.int32),
        jnp.zeros((n_games, 5), jnp.int32),
        jnp.zeros((n_games, 3), jnp.int32),
        jnp.zeros((n_games, 3), jnp.int32),
        jnp.zeros((n_games, 6), jnp.int32),
        jnp.full((n_games,), 100, dtype=jnp.int32),
        jnp.zeros((n_games,), jnp.int32),
        jnp.zeros((n_games, 3), jnp.float32),
        jnp.zeros((n_games, 3), jnp.float32),
        jnp.zeros((n_games, 3), jnp.int32),
        jnp.zeros((n_games, 3), jnp.int32),
        jnp.zeros((n_games, 3), jnp.int32),
        jnp.zeros((n_games,), jnp.float32),
        jnp.zeros((n_games,), jnp.float32),
    )

    n_chunks = max(1, max_steps // chunk_len)
    for _ in range(n_chunks):
        carry = v_chunk(carry)
        if bool(jnp.all(carry[1].done)):
            break

    st_f = carry[1]
    steps_np = np.asarray(carry[3])
    act_np = np.asarray(carry[4]).sum(axis=0)
    att_np = np.asarray(carry[5]).sum(axis=0)
    hit_np = np.asarray(carry[6]).sum(axis=0)
    att_mode_np = np.asarray(carry[7]).sum(axis=0)
    hit_mode_np = np.asarray(carry[8]).sum(axis=0)
    viol_np = np.asarray(carry[9]).sum(axis=0)
    min_mor_np = np.asarray(carry[10])
    freeze_np = np.asarray(carry[11])
    et_tu_np = np.asarray(carry[12]).sum(axis=0)
    et_max_np = np.asarray(carry[13]).sum(axis=0)
    et_alive_np = np.asarray(carry[14]).sum(axis=0)
    et_turns_np = np.asarray(carry[15]).sum(axis=0)
    et_forced_np = np.asarray(carry[16]).sum(axis=0)
    et_expl_tu = float(np.asarray(carry[17]).sum())
    et_expl_max = max(1.0, float(np.asarray(carry[18]).sum()))

    winners = np.asarray(st_f.winner)
    dones = np.asarray(st_f.done)
    turns = np.asarray(st_f.turn_count)
    start_np = np.asarray(start_team)
    alive_f = np.asarray(st_f.unit_alive)

    w0 = int(np.sum(winners == 0))
    w1 = int(np.sum(winners == 1))
    dr = int(np.sum((winners == 2) | (~dones)))
    dec = w0 + w1
    fm_wins = int(np.sum((winners == start_np) & ((winners == 0) | (winners == 1))))
    tot_acts = max(1, int(act_np.sum()))

    tot_et_tu = float(et_tu_np.sum())
    tot_et_max = max(1.0, float(et_max_np.sum()))
    tot_et_alive = max(1, int(et_alive_np.sum()))
    tot_et_turns = max(1, int(et_turns_np.sum()))
    tot_et_forced = int(et_forced_np.sum())
    phase_names = ("t1_5", "t6_20", "t21_plus")

    dmg_tot = np.asarray(st_f.stats.damage_dealt).sum(axis=-1)
    kills_tot = np.asarray(st_f.stats.kills).sum(axis=-1)
    surv_tot = alive_f.sum(axis=-1)

    res = {
        "preset": preset,
        "map_gen": map_gen or params.core_map_gen,
        "difficulty": difficulty,
        "n_games": n_games,
        "elapsed_s": round(time.time() - t0, 2),
        "w0": w0,
        "w1": w1,
        "draw": dr,
        "draw_pct": round(100.0 * dr / n_games, 1),
        "decisive_pct": round(100.0 * dec / n_games, 1),
        "w0_decisive_pct": round(100.0 * w0 / max(dec, 1), 1),
        "first_mover_win_pct": round(100.0 * fm_wins / max(dec, 1), 1),
        "turns_mean": round(float(np.mean(turns)), 1),
        "turns_median": round(float(np.median(turns)), 1),
        "turns_p90": round(float(np.percentile(turns, 90)), 1),
        "steps_mean": round(float(np.mean(steps_np)), 1),
        "unused_tu_at_end_turn": {
            "mean_per_alive_unit": round(tot_et_tu / tot_et_alive, 2),
            "pct_of_max_tu": round(100.0 * tot_et_tu / tot_et_max, 1),
            "total_turns": int(et_turns_np.sum()),
            "forced_turns": tot_et_forced,
            "forced_pct": round(100.0 * tot_et_forced / tot_et_turns, 1),
            "explicit_only_pct_of_max_tu": round(100.0 * et_expl_tu / et_expl_max, 1),
            "by_phase": {
                phase_names[i]: {
                    "turns": int(et_turns_np[i]),
                    "forced_turns": int(et_forced_np[i]),
                    "forced_pct": round(100.0 * int(et_forced_np[i]) / max(int(et_turns_np[i]), 1), 1),
                    "mean_per_unit": round(float(et_tu_np[i]) / max(int(et_alive_np[i]), 1), 2),
                    "pct_of_max_tu": round(100.0 * float(et_tu_np[i]) / max(float(et_max_np[i]), 1.0), 1),
                }
                for i in range(3)
            },
        },
        "damage_per_game": round(float(np.mean(dmg_tot)), 1),
        "kills_per_game": round(float(np.mean(kills_tot)), 2),
        "survivors_per_game": round(float(np.mean(surv_tot)), 2),
        "min_morale_mean": round(float(np.mean(min_mor_np)), 1),
        "freeze_events_per_game": round(float(np.mean(freeze_np)), 2),
        "action_mix_pct": {
            name: round(100.0 * int(act_np[i]) / tot_acts, 2)
            for i, name in enumerate(ACTION_NAMES)
        },
        "in_game_hit_by_dist": {
            f"{lo}-{hi}": {
                "shots": int(att_np[i]),
                "hits": int(hit_np[i]),
                "hit_rate": round(float(hit_np[i] / max(int(att_np[i]), 1)), 3),
            }
            for i, (lo, hi) in enumerate(DIST_BUCKETS)
        },
        "in_game_hit_by_mode": {
            MODE_NAMES[i]: {
                "shots": int(att_mode_np[i]),
                "hits": int(hit_mode_np[i]),
                "hit_rate": round(float(hit_mode_np[i] / max(int(att_mode_np[i]), 1)), 3),
            }
            for i in range(3)
        },
        "invariant_violations": {
            "neg_tu": int(viol_np[0]),
            "dead_act": int(viol_np[1]),
            "teleport": int(viol_np[2]),
            "wall_shot": int(viol_np[3]),
            "unseen_tgt": int(viol_np[4]),
            "nan": int(viol_np[5]),
        },
    }
    return res


def run_controlled_hit_range(n_trials: int = 256, preset: str = "core_easy") -> list[dict]:
    """Measure controlled open-field hit rate by distance AND fire mode (Snap/Aimed/Auto) for Core vs ballistic ray."""
    env, params = make_core_env_params(preset, height=20, width=20, units_per_team=4, map_gen="buildings")
    _, st = env.reset(jax.random.PRNGKey(0), params)
    H, W = env.height, env.width
    terr_open = jnp.full((H, W), TILE_OPEN, dtype=jnp.int8)

    configs = [
        ("Rifle Snap", CORE_CLASS_RIFLE, MODE_SNAP, False, False, (2, 5, 10, 15)),
        ("Rifle Aimed", CORE_CLASS_RIFLE, MODE_AIMED, False, False, (2, 5, 10, 15)),
        ("Rifle Auto (1-bul)", CORE_CLASS_RIFLE, MODE_AUTO, False, False, (2, 5, 10, 15)),
        ("Rifle Snap (HalfCov)", CORE_CLASS_RIFLE, MODE_SNAP, False, True, (2, 5, 10, 15)),
        ("Sniper Aimed", CORE_CLASS_SNIPER, MODE_AIMED, False, False, (2, 5, 10, 15)),
        ("Sniper Aimed (Kneel)", CORE_CLASS_SNIPER, MODE_AIMED, True, False, (2, 5, 10, 15)),
        ("Shotgun Snap", CORE_CLASS_SHOTGUN, MODE_SNAP, False, False, (2, 5, 8)),
    ]
    rows = []
    for label, wid, mode, kneel, half_cov, dists in configs:
        if mode == MODE_SNAP:
            mode_acc = int(params.rules.weapon_acc_snap[wid])
        elif mode == MODE_AIMED:
            mode_acc = int(params.rules.weapon_acc_aimed[wid])
        else:
            mode_acc = int(params.rules.weapon_acc_auto[wid])
        eff_acc = int(get_firing_accuracy(jnp.int32(65), jnp.int32(mode_acc), jnp.bool_(kneel), jnp.int32(40), jnp.int32(40), jnp.int32(0)))
        if kneel and wid == CORE_CLASS_SNIPER:
            eff_acc = (eff_acc * 135) // 115

        entry = {"config": label, "eff_acc": eff_acc, "core_fire": {}, "ballistic_ray": {}}
        for d in dists:
            terr = terr_open.at[10, 2 + d - 1].set(TILE_HALF_COVER) if half_cov else terr_open
            ugrid = jnp.full((H, W), -1, dtype=jnp.int8).at[10, 2].set(jnp.int8(0)).at[10, 2 + d].set(jnp.int8(4))
            pos = st.unit_pos.at[0].set(jnp.array([10, 2], jnp.int32)).at[4].set(jnp.array([10, 2 + d], jnp.int32))
            alive = jnp.zeros_like(st.unit_alive).at[0].set(True).at[4].set(True)
            kn = jnp.zeros_like(st.unit_kneeling).at[0].set(jnp.bool_(kneel))
            los_b, tinfo, wadj, sscore, lit_b = _build_core_tables(terr)
            st_i = st.replace(
                terrain=terr, unit_grid=ugrid, unit_pos=pos, unit_alive=alive,
                unit_hp=st.unit_hp.at[4].set(jnp.int32(500)),
                unit_armor=st.unit_armor.at[4].set(jnp.zeros((4,), dtype=jnp.int32)),
                unit_firing=st.unit_firing.at[0].set(jnp.int32(65)),
                unit_tu=st.unit_tu.at[0].set(jnp.int32(60)),
                unit_weapon_id=st.unit_weapon_id.at[0].set(jnp.int32(wid)),
                unit_ammo=st.unit_ammo.at[0].set(jnp.int32(12)),
                unit_kneeling=kn,
                core_los_bits=los_b, core_tile_info=tinfo, core_walk_adj=wadj,
                core_static_score=sscore, core_lit_bits=lit_b,
            )
            keys = jax.random.split(jax.random.PRNGKey(2000 + d * 31 + wid * 7 + mode + int(half_cov) * 11), n_trials)

            def _one_core(k):
                _, dmg, _ = resolve_fire_action(
                    st_i.replace(rng=k), params, jnp.int32(0), jnp.int32(4), jnp.int32(mode), jnp.bool_(False), max_pellets=1
                )
                return dmg > 0

            def _one_ray(k):
                out = trace_physical_ballistic_ray(
                    k, terr, ugrid, alive, kn, st_i.unit_is_large,
                    jnp.int32(0), jnp.int32(4), pos[0], pos[4],
                    jnp.int32(eff_acc), jnp.bool_(False), jnp.bool_(kneel), jnp.bool_(False),
                )
                return out[0] & (out[1] == 4)

            entry["core_fire"][str(d)] = round(float(jnp.mean(jax.jit(jax.vmap(_one_core))(keys))), 3)
            entry["ballistic_ray"][str(d)] = round(float(jnp.mean(jax.jit(jax.vmap(_one_ray))(keys))), 3)
        rows.append(entry)
    return rows


def print_bvb_report(res: dict) -> None:
    v = res["invariant_violations"]
    tot_v = sum(v.values())
    utu = res["unused_tu_at_end_turn"]
    ph = utu["by_phase"]
    print(
        f"\n[{res['preset']} / map={res['map_gen']}] Brutal vs Brutal ({res['difficulty']}) N={res['n_games']} ({res['elapsed_s']:.1f}s)\n"
        f"  Balance  : w0={res['w0']} w1={res['w1']} draw={res['draw']} ({res['draw_pct']:.1f}%) | "
        f"decisive={res['decisive_pct']:.1f}% w0_dec={res['w0_decisive_pct']:.1f}% first_mover={res['first_mover_win_pct']:.1f}%\n"
        f"  Length   : turns mean={res['turns_mean']:.1f} med={res['turns_median']:.1f} p90={res['turns_p90']:.1f} | steps mean={res['steps_mean']:.1f}\n"
        f"  UnusedTU : {utu['mean_per_alive_unit']:.1f} TU/unit ({utu['pct_of_max_tu']:.1f}% of max; "
        f"forced={utu['forced_turns']}/{utu['total_turns']} [{utu['forced_pct']:.1f}%], expl_only={utu['explicit_only_pct_of_max_tu']:.1f}%) | "
        f"t1-5: {ph['t1_5']['mean_per_unit']:.1f} ({ph['t1_5']['pct_of_max_tu']:.1f}%, f={ph['t1_5']['forced_pct']:.0f}%) | "
        f"t6-20: {ph['t6_20']['mean_per_unit']:.1f} ({ph['t6_20']['pct_of_max_tu']:.1f}%, f={ph['t6_20']['forced_pct']:.0f}%) | "
        f"t21+: {ph['t21_plus']['mean_per_unit']:.1f} ({ph['t21_plus']['pct_of_max_tu']:.1f}%, f={ph['t21_plus']['forced_pct']:.0f}%)\n"
        f"  Combat   : kills/g={res['kills_per_game']:.2f} dmg/g={res['damage_per_game']:.1f} surv/g={res['survivors_per_game']:.2f} "
        f"min_morale={res['min_morale_mean']:.1f} freezes/g={res['freeze_events_per_game']:.2f}\n"
        f"  Actions  : " + " ".join(f"{k}={val:.1f}%" for k, val in res["action_mix_pct"].items()) + "\n"
        f"  Hit/Dist : " + " | ".join(
            f"d={bk}: {d['hit_rate']:.2f} ({d['hits']}/{d['shots']})"
            for bk, d in res["in_game_hit_by_dist"].items()
        ) + "\n"
        f"  Hit/Mode : " + " | ".join(
            f"{m}: {d['hit_rate']:.2f} ({d['hits']}/{d['shots']})"
            for m, d in res["in_game_hit_by_mode"].items()
        ) + "\n"
        f"  Sanity   : violations={tot_v} {v}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="JaxCom-Core Brutal-vs-Brutal stats, unused-TU & invariant audit")
    ap.add_argument("--presets", default="core_easy,core_medium,core_hard,core_night,core_exact", help="Comma-separated Core presets")
    ap.add_argument("--map-gen", default=None, help="Optional map_gen override (e.g. buildings, blocks, blocks_fair)")
    ap.add_argument("--games", type=int, default=64, help="Number of parallel games per preset (B<=1024 on writer GPU)")
    ap.add_argument("--max-steps", type=int, default=2560, help="Max env steps per game")
    ap.add_argument("--seed", type=int, default=200, help="Base PRNG seed")
    ap.add_argument("--difficulty", default="veteran", help="Brutal AI difficulty (normal/veteran/superhuman)")
    ap.add_argument("--hit-range", action="store_true", help="Also print controlled open-field hit-rate-by-distance/mode table")
    ap.add_argument("--hit-preset", default="core_easy", help="Preset to use for --hit-range (e.g. core_easy or core_v4_brutal)")
    ap.add_argument("--hit-trials", type=int, default=256, help="Monte Carlo trials per distance for --hit-range")
    ap.add_argument("--json", default="", help="Optional path to write full JSON summary")
    args = ap.parse_args()

    print(f"=== CORE BRUTAL-VS-BRUTAL STATS (backend={jax.default_backend()}, N={args.games}) ===", flush=True)
    all_results = {"backend": jax.default_backend(), "bvb": [], "hit_range": []}
    total_violations = 0

    for i, pr in enumerate([p.strip() for p in args.presets.split(",") if p.strip()]):
        res = run_bvb_stats(
            pr,
            n_games=args.games,
            max_steps=args.max_steps,
            seed=args.seed + i * 17,
            difficulty=args.difficulty,
            map_gen=args.map_gen,
        )
        print_bvb_report(res)
        all_results["bvb"].append(res)
        total_violations += sum(res["invariant_violations"].values())

    if args.hit_range:
        print(f"\n=== CONTROLLED OPEN-FIELD HIT RATE BY DISTANCE & MODE (preset={args.hit_preset}, trials={args.hit_trials}) ===", flush=True)
        rows = run_controlled_hit_range(n_trials=args.hit_trials, preset=args.hit_preset)
        all_results["hit_range"] = rows
        for row in rows:
            c_str = " ".join(f"d={d}:{v:.3f}" for d, v in row["core_fire"].items())
            r_str = " ".join(f"d={d}:{v:.3f}" for d, v in row["ballistic_ray"].items())
            print(f"  {row['config']:22s} (eff={row['eff_acc']:3d}) | core_fire: [{c_str}] | ray: [{r_str}]", flush=True)

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nWrote JSON summary to {args.json}", flush=True)

    if total_violations > 0:
        print(f"\nERROR: {total_violations} runtime invariant violations detected!", flush=True)
        sys.exit(1)
    print("\n=== BvB STATS OK (0 INVARIANT VIOLATIONS) ===", flush=True)


if __name__ == "__main__":
    main()
