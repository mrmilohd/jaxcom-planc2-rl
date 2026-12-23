"""autoresearch training entry point (THE AGENT EDITS THIS, plus jaxcom/agents/*).

Started from the v16 champion recipe (DAgger BC from BrutalAI_OXCE v2 -> AlphaStar KL-anchored masked PPO + PFSP).
Contract with the harness (do not break):
    python scripts/ar_train.py --seed <int> --out_dir <dir> --budget_min <float>
must write <out_dir>/final.pkl (same dict format as below) before budget_min minutes elapse, else the run counts as a crash.
The env/reward params from make_stage5_v16_params are the TASK; the evaluator uses its own frozen copy,
so changing reward shaping here only changes training, not the score.
"""
from __future__ import annotations
import argparse, functools, json, pickle, time
from pathlib import Path
from typing import Any, Dict
import numpy as np

def make_stage5_v16_params(rules):
    from jaxcom.rules import WEAPON_LASER_RIFLE, WEAPON_PLASMA_PISTOL, ARMOR_PERSONAL, ARMOR_SECTOID
    from jaxcom.state import EnvParams

    return EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        world_shade=15,
        team0_weapon_id=WEAPON_LASER_RIFLE,
        team1_weapon_id=WEAPON_PLASMA_PISTOL,
        team0_armor_id=ARMOR_PERSONAL,
        team1_armor_id=ARMOR_SECTOID,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
        enable_physical_ballistics=True,  # FIDELITY1: OXCE applyAccuracy ray
        enable_ballistic_lof=True,
        enable_exact_morale_panic=True,  # FIDELITY1: +15 recovery, 33/67 split
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_elevation=True,
        enable_psionics=True,
        enable_large_units=True,
        enable_civilians=True,
        # ALL 9 STAGE 5 HARDCORE OPENXCOM ULTRA-PARITY MECHANICS ENABLED!
        enable_panic_actions=True,
        enable_throw_scatter=True,
        enable_fuse_delay=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_auto_close_doors=False,  # FIDELITY1
        enable_true_2x2_footprint=True,
        enable_sound_cues=True,
        enable_alien_roster=True,
        map_mode=3,
        close_start_prob=0.75,
        max_turns=64,
        max_steps_per_turn=48,
        win_reward=20.0,
        draw_penalty_mult=1.25,
        dmg_weight=0.06,
        kill_weight=2.5,
        death_weight=2.5,          # Balanced survival reward (was 1.0 -> 2.5:1 suicide-trade bias; FM#1/2)
        turn_penalty=0.02,
    )


def _write_post_save_diag(out_dir: Path, env, params, net, hdim: int, params_host, n_sampled: int = 16, n_greedy: int = 16) -> None:
    """Fast jax.vmap-batched post-save diagnostic writing <out_dir>/diag.json (~15-25s for 32 games)."""
    import jax, jax.numpy as jnp
    from jaxcom.bots.brutal_ai import brutal_ai_action
    t_diag = time.time()
    p_dev = jax.device_put(params_host)
    batch_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))
    batch_brutal = jax.vmap(lambda k, s, m: brutal_ai_action(env, k, s, params, action_mask=m), in_axes=(0, 0, 0))
    n, kpu = env.units_per_team, env.actions_per_unit
    end_act = env.end_turn_action

    def _tick(st, obs, carry, done_m, ateam, is_greedy, prev_team, kn_seen, fspot_a, fspot_o,
              act_cnt, kn_flips, early_ends, leg_sh, tak_sh, rng):
        b = ateam.shape[0]
        e_idx = jnp.arange(b, dtype=jnp.int32)
        rng, ka, ko, ks = jax.random.split(rng, 4)
        active = ~done_m
        ct = st.active_team
        is_ag = active & (ct == ateam)
        turn_chg = active & (ct != prev_team)
        kn_seen = jnp.where(turn_chg[:, None], jnp.zeros_like(kn_seen), kn_seen)

        # First-spot tracking
        u_idx = jnp.arange(n, dtype=jnp.int32)[None, :]
        a_uids = ateam[:, None] * n + u_idx
        o_uids = (1 - ateam)[:, None] * n + u_idx
        a_pos = st.unit_pos[e_idx[:, None], a_uids]
        o_pos = st.unit_pos[e_idx[:, None], o_uids]
        a_al = st.unit_alive[e_idx[:, None], a_uids]
        o_al = st.unit_alive[e_idx[:, None], o_uids]
        va_sees_o = jnp.any(o_al & st.visible[e_idx[:, None], ateam[:, None], o_pos[:, :, 0], o_pos[:, :, 1]], axis=-1)
        vo_sees_a = jnp.any(a_al & st.visible[e_idx[:, None], (1 - ateam)[:, None], a_pos[:, :, 0], a_pos[:, :, 1]], axis=-1)
        tc = st.turn_count
        fspot_a = jnp.where(active & (fspot_a < 0) & va_sees_o, tc, fspot_a)
        fspot_o = jnp.where(active & (fspot_o < 0) & vo_sees_a, tc, fspot_o)

        lg, _, next_c = net.apply(p_dev, obs, carry, jnp.zeros((b,), dtype=jnp.bool_))
        act_g = jnp.argmax(lg, axis=-1).astype(jnp.int32)
        act_s = jax.random.categorical(ka, lg).astype(jnp.int32)
        act_ag = jnp.where(is_greedy, act_g, act_s)
        act_op = batch_brutal(jax.random.split(ko, b), st, obs["action_mask"])
        act = jnp.where(ct == ateam, act_ag, act_op)
        new_carry = jnp.where(is_ag[:, None], next_c, carry)

        # Per-tick failure-mode telemetry on agent turns
        um = obs["action_mask"][:, :-1].reshape(b, n, kpu)
        has_leg_sh = jnp.any(um[:, :, 11:11 + 3 * n], axis=(1, 2))
        is_not_end = (act_ag != end_act)
        u_loc = jnp.clip(act_ag // kpu, 0, n - 1)
        la = act_ag % kpu
        is_sh = is_not_end & (la >= 11) & (la < 11 + 3 * n)
        leg_sh = leg_sh + (is_ag & has_leg_sh).astype(jnp.int32)
        tak_sh = tak_sh + (is_ag & has_leg_sh & is_sh).astype(jnp.int32)

        # Action buckets: 0=move, 1=turn, 2=kneel, 3=shoot, 4=flare, 5=psi, 6=item, 7=end_turn
        b_id = jnp.where(
            ~is_not_end, 7,
            jnp.where(la < 8, 0,
            jnp.where(la < 10, 1,
            jnp.where(la == 10, 2,
            jnp.where(la < 11 + 3 * n, 3,
            jnp.where(la == 12 + 4 * n, 4,
            jnp.where(la == 17 + 4 * n, 5, 6))))))
        )
        act_cnt = act_cnt + jax.nn.one_hot(b_id, 8, dtype=jnp.int32) * is_ag[:, None].astype(jnp.int32)

        is_kn = is_ag & is_not_end & (la == 10)
        already_kn = kn_seen[e_idx, u_loc]
        kn_flips = kn_flips + (is_kn & already_kn).astype(jnp.int32)
        kn_seen = kn_seen.at[e_idx, u_loc].set(already_kn | is_kn)

        tu_u = st.unit_tu[e_idx[:, None], a_uids].astype(jnp.float32)
        mtu_u = jnp.maximum(st.unit_max_tu[e_idx[:, None], a_uids].astype(jnp.float32), 1.0)
        avg_tu = jnp.sum((tu_u / mtu_u) * a_al.astype(jnp.float32), axis=-1) / jnp.maximum(jnp.sum(a_al.astype(jnp.float32), axis=-1), 1.0)
        early_ends = early_ends + (is_ag & (~is_not_end) & (avg_tu > 0.50)).astype(jnp.int32)

        next_obs, next_st, _, step_done, _ = batch_step(jax.random.split(ks, b), st, act, params)
        fin_st = jax.tree_util.tree_map(lambda o, nw: jnp.where(done_m.reshape((b,) + (1,) * (o.ndim - 1)), o, nw), st, next_st)
        fin_obs = jax.tree_util.tree_map(lambda o, nw: jnp.where(done_m.reshape((b,) + (1,) * (o.ndim - 1)), o, nw), obs, next_obs)
        new_done = done_m | step_done
        return fin_st, fin_obs, new_carry, new_done, ct, kn_seen, fspot_a, fspot_o, act_cnt, kn_flips, early_ends, leg_sh, tak_sh, rng

    # R3.4 (trainspeed): the whole tick loop (agent + Brutal AI opponent turns) runs on device, 64 ticks per jitted call
    # (lax.fori_loop with a static trip count) instead of one host round trip per tick. Same ticks in the same order
    # with the same keys; the all-done early exit is checked after every 64 ticks exactly as before.
    @functools.partial(jax.jit, static_argnums=(0,))
    def _ticks(n_t, st, obs, carry, done_m, ateam, is_greedy, prev_team, kn_seen, fspot_a, fspot_o,
               act_cnt, kn_flips, early_ends, leg_sh, tak_sh, rng):
        def _body(_, c):
            (st_, obs_, carry_, done_, prev_, kn_, fa_, fo_, ac_, kf_, ee_, ls_, ts_, rng_) = c
            return _tick(st_, obs_, carry_, done_, ateam, is_greedy, prev_, kn_, fa_, fo_, ac_, kf_, ee_, ls_, ts_, rng_)

        return jax.lax.fori_loop(
            0, n_t, _body,
            (st, obs, carry, done_m, prev_team, kn_seen, fspot_a, fspot_o, act_cnt, kn_flips, early_ends, leg_sh, tak_sh, rng),
        )

    def _run_suite(num_g: int, greedy: bool, seed0: int):
        ateam = jnp.zeros((num_g,), dtype=jnp.int32) if greedy else jnp.concatenate([
            jnp.zeros((num_g // 2,), dtype=jnp.int32), jnp.ones((num_g - num_g // 2,), dtype=jnp.int32)
        ])
        rng = jax.random.PRNGKey(seed0)
        rng, kr = jax.random.split(rng)
        obs, st = batch_reset(jax.random.split(kr, num_g), params)
        carry = net.init_carry(num_g, hdim)
        done_m = jnp.zeros((num_g,), dtype=jnp.bool_)
        prev_team = st.active_team
        kn_seen = jnp.zeros((num_g, n), dtype=jnp.bool_)
        fspot_a = jnp.full((num_g,), -1, dtype=jnp.int32)
        fspot_o = jnp.full((num_g,), -1, dtype=jnp.int32)
        act_cnt = jnp.zeros((num_g, 8), dtype=jnp.int32)
        kn_flips = jnp.zeros((num_g,), dtype=jnp.int32)
        early_ends = jnp.zeros((num_g,), dtype=jnp.int32)
        leg_sh = jnp.zeros((num_g,), dtype=jnp.int32)
        tak_sh = jnp.zeros((num_g,), dtype=jnp.int32)
        is_g = jnp.bool_(greedy)
        for t0 in range(0, 2400, 64):
            n_t = min(64, 2400 - t0)
            st, obs, carry, done_m, prev_team, kn_seen, fspot_a, fspot_o, act_cnt, kn_flips, early_ends, leg_sh, tak_sh, rng = _ticks(
                n_t, st, obs, carry, done_m, ateam, is_g, prev_team, kn_seen, fspot_a, fspot_o,
                act_cnt, kn_flips, early_ends, leg_sh, tak_sh, rng,
            )
            if n_t == 64 and bool(jax.device_get(jnp.all(done_m))):
                break

        ateam_np = np.array(ateam)
        winner_np = np.array(st.winner)
        kills_np = np.array(st.stats.kills)
        flares_np = np.array(st.stats.flares_thrown)
        tu_sum_np = np.array(st.stats.tu_reserved_sum)
        tu_end_np = np.array(st.stats.total_unit_turn_ends)
        fa_np, fo_np = np.array(fspot_a), np.array(fspot_o)
        ac_np = np.array(act_cnt).sum(axis=0)
        kf_np, ee_np = np.array(kn_flips), np.array(early_ends)
        ls_tot, ts_tot = int(np.sum(np.array(leg_sh))), int(np.sum(np.array(tak_sh)))

        scores, draws, kl_a, kl_o, fl_a, tur_a = [], [], [], [], [], []
        t0_s, t1_s = [], []
        opp_fs = ag_fs = 0
        for g in range(num_g):
            at, ot = int(ateam_np[g]), 1 - int(ateam_np[g])
            w = int(winner_np[g])
            sc = 1.0 if w == at else (0.5 if w == 2 else 0.0)
            scores.append(sc); draws.append(1.0 if w == 2 else 0.0)
            (t0_s if at == 0 else t1_s).append(sc)
            kl_a.append(float(kills_np[g, at])); kl_o.append(float(kills_np[g, ot]))
            fl_a.append(float(flares_np[g, at]))
            tur_a.append(float(tu_sum_np[g, at]) / max(1.0, float(tu_end_np[g, at])))
            if fo_np[g] >= 0 and (fa_np[g] < 0 or fo_np[g] < fa_np[g]): opp_fs += 1
            elif fa_np[g] >= 0 and (fo_np[g] < 0 or fa_np[g] < fo_np[g]): ag_fs += 1

        names = ("move", "turn", "kneel", "shoot", "flare", "psi", "item", "end_turn")
        T = max(1, int(ac_np.sum()))
        return dict(
            n_games=num_g,
            score=round(float(np.mean(scores)), 3),
            t0_score=round(float(np.mean(t0_s)), 3) if t0_s else None,
            t1_score=round(float(np.mean(t1_s)), 3) if t1_s else None,
            draw_rate=round(float(np.mean(draws)), 3),
            kills=round(float(np.mean(kl_a)), 2),
            opp_kills=round(float(np.mean(kl_o)), 2),
            flares=round(float(np.mean(fl_a)), 2),
            kneel_flips=round(float(np.mean(kf_np)), 2),
            early_end_turns=round(float(np.mean(ee_np)), 2),
            tu_res=round(float(np.mean(tur_a)), 3),
            shot_disc_pct=round(100.0 * ts_tot / max(1, ls_tot), 1),
            opp_first_spot=opp_fs, agent_first_spot=ag_fs,
            shares_pct={k: round(100.0 * int(ac_np[i]) / T, 1) for i, k in enumerate(names)},
        )

    diag = dict(sampled=_run_suite(n_sampled, False, 881000), greedy=_run_suite(n_greedy, True, 882000),
                diag_sec=round(time.time() - t_diag, 1))
    (out_dir / "diag.json").write_text(json.dumps(diag, indent=1))
    print(f"[DIAG {diag['diag_sec']}s sampled] {diag['sampled']}", flush=True)
    print(f"[DIAG {diag['diag_sec']}s greedy ] {diag['greedy']}", flush=True)


def run_single_40x40_worker(
    out_dir: Path,
    mtype: str,
    tag: str,
    bc_updates: int,
    ppo_updates: int,
    eval_games: int,
    seed: int,
    budget_min: float = 80.0,
    t_start: float | None = None,
    preset: str = "default",
    num_envs: int | None = None,
    num_steps: int | None = None,
    full_game: bool = False,
    cache_dir: str | None = None,
    xla_profile: str = "default",
) -> None:
    if t_start is None:
        t_start = time.time()
    bc_deadline = t_start + max(10.0, budget_min * 0.38) * 60.0
    ppo_deadline = t_start + max(15.0, budget_min - 2.5) * 60.0
    import gc, os
    if xla_profile and xla_profile != "default":
        from jaxcom.compile_utils import apply_xla_flags
        apply_xla_flags(profile=xla_profile, preserve_existing=True)
    import jax
    from jaxcom.compile_utils import auto_configure_compile_cache, configure_compile_cache
    if cache_dir:
        configure_compile_cache(cache_dir=cache_dir)
    else:
        auto_configure_compile_cache()
    from jaxcom.rules import load_openxcom_rules
    from jaxcom.env import JaxComEnv
    from jaxcom.agents.networks import TacticalActorCritic
    from jaxcom.agents.bc import BCConfig, pretrain_bc_from_brutal
    from jaxcom.agents.ppo import PPOConfig, train_ppo
    from jaxcom.agents.train_configs import (
        TRAINING_PRESETS,
        make_bc_config,
        make_full_game_params,
        make_ppo_config,
    )

    name_bc = f"Stage5_40x40_{mtype.upper()}_BC_v16"
    name_rl = f"Stage5_40x40_{mtype.upper()}_KL_SLRL_v16"
    print(
        f"\n[{tag}] v16 KL-ANCHORED ALPHASTAR SL->RL 40x40 8v8 ({name_rl}: preset={preset} BC={bc_updates} -> KL-PPO={ppo_updates}) "
        f"| JAX {jax.__version__} | Devices: {jax.devices()}",
        flush=True,
    )
    rules = load_openxcom_rules()
    env = JaxComEnv(height=40, width=40, units_per_team=8, enable_fow=True)
    params = make_stage5_v16_params(rules)
    if full_game or (preset in TRAINING_PRESETS and TRAINING_PRESETS[preset].get("full_game", False)):
        params = make_full_game_params(rules, params)

    hdim = 256
    net = TacticalActorCritic(num_actions=env.num_actions, hidden_dim=hdim, use_gru=True, memory_type=mtype, use_asymmetric_critic=True)

    # ===== STAGE 1: GPU-NATIVE DAgger BEHAVIORAL CLONING from BrutalAI_OXCE v2 =====
    if preset in TRAINING_PRESETS:
        bc_ov: Dict[str, Any] = dict(
            num_updates=bc_updates,
            hidden_dim=hdim,
            memory_type=mtype,
            log_interval=max(1, bc_updates // 10),
            seed=seed,
            deadline_ts=bc_deadline,
            compile_lock_path="/tmp/jaxcom_compile.lock",
        )
        if num_envs is not None:
            bc_ov["num_envs"] = min(num_envs, 4096)
        if num_steps is not None:
            bc_ov["num_steps"] = num_steps
        bc_cfg = make_bc_config(preset, **bc_ov)
    else:
        bc_cfg = BCConfig(
            num_envs=num_envs or 64,
            num_steps=num_steps or 64,
            num_updates=bc_updates,
            update_epochs=3,
            num_minibatches=4,
            lr=5e-4,
            gamma=0.997,
            gae_lambda=0.97,
            vf_coef=0.05,
            ent_coef=0.0,                # Validated on envs=64 bc_prescreen_v2: bc_loss 1.987, top1 40.8%, greedy 0.188, fl6 1.38!
            hidden_dim=hdim,
            use_gru=True,
            memory_type=mtype,
            use_asymmetric_critic=True,
            train_both_sides=True,
            bc_all_ticks=True,           # Clean control: 2x free BrutalAI labels, standard 1.0 weights!
            dagger_start_frac=0.50,
            dagger_end_prob=0.25,
            log_interval=max(1, bc_updates // 10),
            seed=seed,
            deadline_ts=bc_deadline,
            compile_lock_path="/tmp/jaxcom_compile.lock",
        )
    bc_res = pretrain_bc_from_brutal(env, params, bc_cfg, verbose=True)
    bc_params_host = jax.device_get(bc_res["params"])
    bc_ckpt = out_dir / "bc.pkl"
    with bc_ckpt.open("wb") as f:
        pickle.dump(
            {
                "params": bc_params_host,
                "height": 40,
                "width": 40,
                "units_per_team": 8,
                "hidden_dim": hdim,
                "use_gru": True,
                "memory_type": mtype,
                "use_asymmetric_critic": True,
                "stage5": True,
                "bc_only": True,
            },
            f,
        )


    # ===== STAGE 2: EXACT ALPHASTAR KL-ANCHORED MASKED PPO + PFSP =====
    if preset in TRAINING_PRESETS:
        ppo_ov: Dict[str, Any] = dict(
            num_updates=ppo_updates,
            hidden_dim=hdim,
            memory_type=mtype,
            log_interval=max(1, ppo_updates // 12),
            seed=seed + 100,
            deadline_ts=ppo_deadline,
            compile_lock_path="/tmp/jaxcom_compile.lock",
        )
        if num_envs is not None:
            ppo_ov["num_envs"] = num_envs
        if num_steps is not None:
            ppo_ov["num_steps"] = num_steps
        ppo_cfg = make_ppo_config(preset, **ppo_ov)
    else:
        ppo_cfg = PPOConfig(
            mode="pfsp_brutal",
            num_envs=num_envs or 64,
            num_steps=num_steps or 128,
            num_updates=ppo_updates,
            lr=2.2e-4,
            lr_end_frac=0.35,          # Unfrozen late PPO (lr 2.2e-4 -> 7.7e-5; fixes f78e70d clip_frac=0.0000 freeze upd 97-152!)
            gamma=0.997,
            gae_lambda=0.97,
            clip_eps=0.20,
            ent_coef=0.003,
            ent_coef_end=0.001,
            kl_anchor_coef=0.05,       # FIXED strong anchor (NO KL decay -> prevents b870b96 kl=0.24 drift!)
            hidden_dim=hdim,
            use_gru=True,
            memory_type=mtype,
            use_asymmetric_critic=True,
            train_both_sides=True,
            team0_env_frac=0.50,
            t0_draw_bonus=21.0,        # Team-asymmetric draw: T0 Draw=-4 (survive darkvision!), T1 Draw=-25 (keep Alien lethality!)
            repeat_kneel_penalty=0.25, # Kills same-turn repeat kneel flips without freezing standing up
            reverse_turn_penalty=0.25, # Kills same-unit consecutive TurnL<->TurnR 2-cycles (fixed cf34bc5 s1601 turn=11.4%!)
            pfsp_heuristic_prob=0.65,
            pfsp_snapshot_interval=20,
            alpha_start=1.0,
            alpha_end=0.25,
            enable_difficulty_curriculum=False,
            log_interval=max(1, ppo_updates // 12),
            seed=seed + 100,
            deadline_ts=ppo_deadline,
            compile_lock_path="/tmp/jaxcom_compile.lock",
        )
    rl_res = train_ppo(
        env,
        params,
        ppo_cfg,
        init_params=bc_params_host,
        kl_anchor_params=bc_params_host,
        verbose=True,
    )
    rl_params_host = jax.device_get(rl_res["params"])
    rl_ckpt = out_dir / "final.pkl"
    with rl_ckpt.open("wb") as f:
        pickle.dump(
            {
                "params": rl_params_host,
                "height": 40,
                "width": 40,
                "units_per_team": 8,
                "hidden_dim": hdim,
                "use_gru": True,
                "memory_type": mtype,
                "use_asymmetric_critic": True,
                "stage5": True,
                "v16_kl_slrl": True,
            },
            f,
        )

    import json as _j
    (out_dir / "train_history.json").write_text(_j.dumps({"bc": bc_res["history"], "rl": rl_res["history"]}, default=float))

    # Local kratos diag_replay.py computes diag.json post-download to save 5-6m cloud PPO budget
    del bc_res, rl_res
    jax.clear_caches()
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1602)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--budget_min", type=float, default=80.0)
    ap.add_argument("--mtype", type=str, default="gru_gated")
    # Sized cleanly for Colab L4 (~24m BC=145 + ~53.5m PPO=170, deadline-guarded at 77.5m; local diag)
    ap.add_argument("--bc_updates", type=int, default=145)
    ap.add_argument("--ppo_updates", type=int, default=170)
    ap.add_argument("--preset", type=str, default="default", choices=["default", "b1024", "b4096", "b8192", "full_b8192"])
    ap.add_argument("--num_envs", type=int, default=None)
    ap.add_argument("--num_steps", type=int, default=None)
    ap.add_argument("--full_game", action="store_true")
    ap.add_argument("--cache_dir", type=str, default=None, help="Persistent JAX compilation cache directory.")
    ap.add_argument("--xla_profile", type=str, default="default", choices=["default", "balanced", "fast_compile"])
    t_start = time.time()
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    run_single_40x40_worker(
        out, a.mtype, "AR", a.bc_updates, a.ppo_updates, 0,
        seed=a.seed, budget_min=a.budget_min, t_start=t_start,
        preset=a.preset, num_envs=a.num_envs, num_steps=a.num_steps, full_game=a.full_game,
        cache_dir=a.cache_dir, xla_profile=a.xla_profile,
    )


if __name__ == "__main__":
    main()
