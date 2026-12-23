"""Ultra-fast PureJaxRL Masked PPO Trainer (zero nested while_loops!).

Architecture:
- Single-step alternating-turn lax.scan: ONE env.step per scan tick -> compiles in ~5s and flies on GPU!
- Exact cross-turn reward accumulation in GAE: opponent-turn events (including Reaction Fire kills
  scored by the learner during the opponent's turn!) are attributed with exact credit to the
  learner's preceding decision!
- Supports all 5 research regimes cleanly:
    1. pve_greedy / pve_tactical: PvE vs GPU-native scripted bots
    2. naive_sp: Latest-vs-latest self-play (single shared forward pass, learns from BOTH sides!)
    3. pfsp: Prioritized Fictitious Self-Play over historical pool + heuristic anchors
    4. mmd: Magnetic Mirror Descent (Sokota et al., ICLR 2023) — PPO + moving-magnet KL regularization
    5. exploiter: Fresh RL best-response trained against a frozen policy (exploitability probe)
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from jaxcom.state import EnvParams, EnvState
from jaxcom.env import JaxComEnv
from jaxcom.bots.heuristic import greedy_bot_action, tactical_bot_action
from jaxcom.bots.ai_module import openxcom_ai_action
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.fast_step import run_opponent_turn_batch, run_brutal_turn_fast, step_brutal_compacted, replan_batch_compacted
from jaxcom.mechanics.map_pool import (
    build_fixed_map_pool,
    reset_batch_from_pool,
    auto_reset_from_pool,
)
from jaxcom.agents.networks import (
    TacticalActorCritic,
    _resolve_obs_store_dtype,
    _base_memory_type,
    masked_categorical_log_prob_and_entropy,
    masked_kl_divergence,
)


@dataclass
class PPOConfig:
    mode: str = "pve_tactical"          # pve_greedy, pve_tactical, naive_sp, pfsp, mmd, exploiter
    num_envs: int = 512                 # scale to 512-1024 on Kaggle T4 GPU
    num_steps: int = 64                 # crisp BPTT horizon (~2x faster on T4 than 128)
    num_updates: int = 120
    update_epochs: int = 3
    num_minibatches: int = 4
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.006             # tuned down from 0.02 (which froze v1 at ent=2.09!)
    ent_coef_end: float = 0.001         # linearly anneal entropy bonus for sharp execution
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_dim: int = 128
    use_gru: bool = True
    memory_type: str = "gru"             # "gru" | "retnet" (Sable ICML 2025) | "none"
    use_asymmetric_critic: bool = True
    use_mixed_precision: bool = True
    compute_dtype: str = "auto"          # "auto" (bf16 on Ampere+/Blackwell) | "bf16" | "fp16" | "fp32"
    obs_store_dtype: str = "fp16"        # rollout spatial storage (default fp16 per review): "auto" (bf16 on bf16 GPUs, fp16 else) | "bf16" | "fp16" | "fp32"
    arch_version: str = "v1"             # "v1" | "v1_lite" | "fast" | "fast_c" | "v2"
    train_both_sides: bool = False       # If True, train both Team 0 (X-COM) & Team 1 (Aliens) even in asymmetric_mode!
    alpha_start: float = 1.0
    alpha_end: float = 0.15
    # MMD (Magnetic Mirror Descent) & AlphaStar KL-to-BC SL Anchor
    mmd_coef: float = 0.08
    magnet_update_interval: int = 10
    kl_anchor_coef: float = 0.0         # >0 anchors PPO/PFSP to frozen kl_anchor_params (BC teacher) via KL penalty!
    # PFSP League
    pfsp_snapshot_interval: int = 10
    pfsp_max_pool: int = 8
    pfsp_p: float = 2.0
    pfsp_heuristic_prob: float = 0.20
    # Adaptive OpenXcom Difficulty Curriculum (Beginner 0.60x -> Standard 1.0x -> Superhuman 1.30x -> Impossible 1.45x)
    enable_difficulty_curriculum: bool = False
    curriculum_start_tier: int = 0
    curriculum_max_tier: int = 5
    curriculum_promote_wr: float = 0.54
    curriculum_demote_wr: float = 0.30
    curriculum_min_updates: int = 6
    curriculum_mix_standard_prob: float = 0.45  # Once >= Veteran (1.0x), mix standard 1.0x + Boss tiers!
    log_interval: int = 10
    seed: int = 42
    # Auto-reset from a per-update map pool: fresh reset states are generated ONCE per update (outside the
    # per-tick scan) and each env that finishes takes the next unused one (no reuse within or across updates).
    # False = original behaviour (batch_reset of all envs on every tick, keeping only the finished ones).
    reset_pool: bool = True
    # Reuse previous obs spatial buffers incrementally inside env.step_with_obs (R3.2; bit-exact).
    incremental_obs: bool = False
    # Memory-cut knobs for B=4096-8192 training on 16GB GPUs (R2.8):
    # All R2.8 PPO memory switches are OPT-IN (premerge, per REVIEW_GEMINI): the defaults keep the old trainer.
    # reset_pool_size: 0 = full pool (old behaviour); N > 0 = cap at N; -1 = auto-cap max(256, num_envs//4) when num_envs >= 2048.
    reset_pool_size: int = 0
    # (R2.8 "uint8" rollout storage is an extra value of obs_store_dtype above: uint8 spatial + int8 priv_spatial.)
    # Activation rematerialization in PPO update (False/None = off, old behaviour; True = on).
    remat_update: Optional[bool] = False
    # Microbatch gradient-accumulation chunks along time axis for non-recurrent cores
    # (0 or 1 = disabled, old behaviour; N > 1 = N chunks; -1 = auto <=4096 samples/chunk).
    grad_accum_chunks: int = 0
    # MMD magnet logits via a per-tick scan instead of one batched forward when num_steps*num_envs > 8192 (opt-in).
    mmd_magnet_scan_large: bool = False
    # R3.4: Run the entire scripted opponent turn (e.g. Brutal AI) inside one fused on-device lax.while_loop
    # using step_no_obs (skips all intermediate get_obs and neural forwards on opponent ticks).
    fuse_opponent_turn: bool = False
    # Drop rollout scan unroll from 2 to 1 when num_envs >= 2048 to cut compile/peak VRAM (opt-in; False = always unroll=2).
    rollout_unroll_1_large: bool = False
    # Auto-skip forced end-turn steps (no legal unit actions or team_step_count >= max_steps_per_turn)
    # inside env.step_skip_forced (R3.7). False = original 1-action-per-tick behaviour.
    skip_forced_steps: bool = False
    skip_forced_max_skips: int = 2
    # R4.1 Async double-buffered overlap of rollout and PPO update (1-step bounded policy lag):
    # Splits rollout and PPO update into two jitted executables with donated buffers so rollout k+1
    # runs concurrently with PPO update k (using a read-only snapshot of theta_{k-1} while update k
    # mutates train_state in place).
    overlap_rollout_update: bool = False
    overlap_use_thread: bool = True        # Dedicated actor thread + Queue(maxsize=2); False = main-thread async
    overlap_multi_device: bool = False     # Place actor on devices[0] and learner on devices[1] when >=2 devices exist
    vtrace_clip: float = 0.0               # >0 (e.g. 1.0): alternating-turn V-trace IS clipping for 1-step lag
    # R6.11 (DEEP_ANALYSIS_1H §2.6 #11): Compact rollout network.apply onto active-team envs only (~50% of batch
    # in PvE / neural_opp; bit-exact for every learner/opponent decision, single-compile chunked while_loop).
    rollout_net_compact: bool = True
    # Plan C Stage 3/4 opt-in Fixed Map Pool (0 = OFF, default procedural resets untouched; e.g. 256/512 = map bank)
    fixed_map_pool_size: int = 0
    fixed_map_pool_seed: int = 0
    # Plan C v2 Opt 1/3/4: precomputed StaticMapTables in FixedMapPool + learner-only compacted get_obs
    fixed_map_pool_static_tables: bool = True
    compact_lrn_obs: bool = False
    use_brutal_enemy_cache: bool = True
    # Plan C Stage 4: active-Brutal compaction chunk fraction (K_opp = B // frac) when fuse_opponent_turn=True
    brutal_turn_compact_frac: int = 8


# OpenXcom-inspired 7-tier difficulty ladder: (label, opp_hp_mult, opp_stat_mult, enemy_aggression)
DIFFICULTY_TIERS = [
    ("Rookie",      0.45, 0.72, 0),
    ("Beginner",    0.65, 0.84, 0),
    ("Experienced", 0.82, 0.92, 1),
    ("Veteran",     1.00, 1.00, 1),
    ("Genius",      1.15, 1.08, 1),
    ("Superhuman",  1.30, 1.16, 2),
    ("Impossible",  1.45, 1.24, 2),
]


def _extract_episode_metrics(stats, winner: jnp.ndarray, learner_team: jnp.ndarray, turns: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """Compute per-env episode tactical & outcome metrics from learner_team's perspective."""
    t = learner_team
    won = (winner == t).astype(jnp.float32)
    lost = (winner == (1 - t)).astype(jnp.float32)
    draw = (winner == 2).astype(jnp.float32)

    shots = jnp.maximum(stats.shots_fired[t].astype(jnp.float32), 1.0)
    has_shots = (stats.shots_fired[t] > 0).astype(jnp.float32)
    intent_shots = jnp.maximum((stats.snap_shots[t] + stats.aimed_shots[t] + stats.auto_shots[t]).astype(jnp.float32), 1.0)
    turn_ends = jnp.maximum(stats.total_unit_turn_ends[t].astype(jnp.float32), 1.0)

    return {
        "win": won,
        "loss": lost,
        "draw": draw,
        "hit_rate": jnp.where(has_shots > 0, stats.shots_hit[t] / shots, 0.0),
        "flank_pct": jnp.where(has_shots > 0, stats.flank_shots[t] / shots, 0.0),
        "rear_pct": jnp.where(has_shots > 0, stats.rear_shots[t] / shots, 0.0),
        "kneel_pct": jnp.where(has_shots > 0, stats.kneel_shots[t] / shots, 0.0),
        "cover_shot_pct": jnp.where(has_shots > 0, stats.cover_shots_taken[t] / shots, 0.0),
        "cover_end_pct": stats.cover_turn_ends[t] / turn_ends,
        "tu_reserved_pct": stats.tu_reserved_sum[t] / turn_ends,
        "snap_pct": stats.snap_shots[t] / intent_shots,
        "aimed_pct": stats.aimed_shots[t] / intent_shots,
        "auto_pct": stats.auto_shots[t] / intent_shots,
        "reaction_shots": stats.reaction_shots[t].astype(jnp.float32),
        "reaction_kills": stats.reaction_kills[t].astype(jnp.float32),
        "focus_fire": stats.focus_fire_events[t].astype(jnp.float32),
        "kills": stats.kills[t].astype(jnp.float32),
        "damage": stats.damage_dealt[t].astype(jnp.float32),
        "tiles_moved": stats.tiles_moved[t].astype(jnp.float32),
        "tiles_explored": stats.tiles_explored[t].astype(jnp.float32),
        "turns": turns.astype(jnp.float32),
        "he_thrown": stats.he_grenades_thrown[t].astype(jnp.float32),
        "smoke_thrown": stats.smoke_grenades_thrown[t].astype(jnp.float32),
        "grenade_kills": stats.grenade_kills[t].astype(jnp.float32),
        "cover_destroyed": stats.cover_destroyed[t].astype(jnp.float32),
        "flares_thrown": stats.flares_thrown[t].astype(jnp.float32),
        "doors_opened": stats.doors_opened[t].astype(jnp.float32),
        "stray_hits": stats.stray_hits[t].astype(jnp.float32),
        "friendly_fire_hits": stats.friendly_fire_hits[t].astype(jnp.float32),
        "reloads": stats.reloads[t].astype(jnp.float32),
        "melee_attacks": stats.melee_attacks[t].astype(jnp.float32),
        "melee_kills": stats.melee_kills[t].astype(jnp.float32),
        "medikit_heals": stats.medikit_heals[t].astype(jnp.float32),
        "prox_mines_placed": stats.prox_mines_placed[t].astype(jnp.float32),
        "prox_mine_triggers": stats.prox_mine_triggers[t].astype(jnp.float32),
        "fire_damage": stats.fire_damage_dealt[t].astype(jnp.float32),
        "psi_attacks": stats.psi_attacks[t].astype(jnp.float32),
        "psi_panics": stats.psi_panics[t].astype(jnp.float32),
        "psi_mind_controls": stats.psi_mind_controls[t].astype(jnp.float32),
        "civilians_killed": stats.civilians_killed[t].astype(jnp.float32),
    }


def _compute_masked_turn_gae(
    rew_t: jnp.ndarray,       # (T, E) learner team's reward at EVERY env tick (incl. opp ticks!)
    done_t: jnp.ndarray,      # (T, E) bool
    val_t: jnp.ndarray,       # (T, E) learner value estimates (valid on learner ticks)
    is_lrn_t: jnp.ndarray,    # (T, E) bool: True when learner acted on tick t
    last_val: jnp.ndarray,    # (E,) bootstrap value for learner
    gamma: float,
    gae_lambda: float,
):
    """Exact alternating-turn GAE: attributes all opponent-turn rewards (damage taken,
    Reaction Fire kills!) directly to the learner's preceding decision with zero while_loops!
    """
    def _scan_body(carry, xs):
        next_v_eff, next_gae = carry
        rew, done, val, is_lrn = xs
        not_done = 1.0 - done.astype(jnp.float32)

        # If episode ended at tick t, future return after t is 0
        nv = next_v_eff * not_done
        ng = next_gae * not_done

        # On a learner tick: delta = r_t + nv - V_t, gae = delta + gamma*lambda*ng
        delta_lrn = rew + nv - val
        gae_lrn = delta_lrn + gamma * gae_lambda * ng

        # Carry backward:
        # - After passing a learner tick: the tick before it sees discounted bootstrap gamma * val
        # - After passing an opponent tick: the tick before it inherits rew + nv (undiscounted within turn)
        out_next_v = jnp.where(is_lrn, gamma * val, rew + nv)
        out_next_gae = jnp.where(is_lrn, gae_lrn, ng)
        return (out_next_v, out_next_gae), gae_lrn

    _, adv_t = jax.lax.scan(
        _scan_body,
        (gamma * last_val, jnp.zeros_like(last_val)),
        (rew_t, done_t, val_t, is_lrn_t),
        reverse=True,
    )
    ret_t = adv_t + val_t
    return adv_t, ret_t


def _compute_masked_turn_vtrace(
    rew_t: jnp.ndarray,       # (T, E) learner team's reward at EVERY env tick
    done_t: jnp.ndarray,      # (T, E) bool
    val_t: jnp.ndarray,       # (T, E) behavior value estimates
    is_lrn_t: jnp.ndarray,    # (T, E) bool
    old_lp_t: jnp.ndarray,    # (T, E) behavior log_pi_{theta_{k-1}}(a|s)
    cur_lp_t: jnp.ndarray,    # (T, E) current target log_pi_{theta_k}(a|s) (stop_gradient)
    last_val: jnp.ndarray,    # (E,) bootstrap value
    gamma: float,
    gae_lambda: float,
    vtrace_clip: float,
):
    """Alternating-turn V-trace for 1-step-lagged overlapped rollouts.

    Reduces identically to `_compute_masked_turn_gae` when cur_lp_t == old_lp_t (rho = c = 1).
    Opponent ticks accumulate reward undiscounted without IS weighting; learner ticks apply
    truncated IS weights rho = c = min(vtrace_clip, exp(cur_lp - old_lp)) to the value-target
    recursion and return (adv_pg, ret_v) where ret_v is the V-trace critic target and adv_pg is
    the un-weighted advantage (PPO's clipped surrogate supplies the policy IS ratio).
    """
    log_ratio = jnp.clip(cur_lp_t - old_lp_t, -20.0, 20.0)
    is_w = jnp.minimum(jnp.float32(vtrace_clip), jnp.exp(log_ratio))

    def _scan_body(carry, xs):
        next_v_eff, next_gv = carry
        rew, done, val, is_lrn, w = xs
        not_done = 1.0 - done.astype(jnp.float32)

        nv = next_v_eff * not_done
        ng = next_gv * not_done

        delta = rew + nv - val
        gv_lrn = w * delta + gamma * gae_lambda * w * ng
        adv_pg_lrn = delta + gamma * gae_lambda * ng

        out_next_v = jnp.where(is_lrn, gamma * val, rew + nv)
        out_next_gv = jnp.where(is_lrn, gv_lrn, ng)
        return (out_next_v, out_next_gv), (adv_pg_lrn, gv_lrn)

    _, (adv_t, gv_t) = jax.lax.scan(
        _scan_body,
        (gamma * last_val, jnp.zeros_like(last_val)),
        (rew_t, done_t, val_t, is_lrn_t, is_w),
        reverse=True,
    )
    ret_t = gv_t + val_t
    return adv_t, ret_t


def train_ppo(
    env: JaxComEnv,
    base_params: EnvParams,
    config: PPOConfig,
    frozen_opp_params: Optional[Any] = None,
    init_params: Optional[Any] = None,
    kl_anchor_params: Optional[Any] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train a Masked PPO / PFSP / MMD / Exploiter agent cleanly without nested while_loops."""
    from jaxcom.compile_utils import auto_configure_compile_cache
    auto_configure_compile_cache()
    rng = jax.random.PRNGKey(config.seed)
    network = TacticalActorCritic(
        num_actions=env.num_actions,
        hidden_dim=config.hidden_dim,
        use_gru=config.use_gru,
        memory_type=config.memory_type,
        use_asymmetric_critic=config.use_asymmetric_critic,
        use_mixed_precision=config.use_mixed_precision,
        compute_dtype=config.compute_dtype,
        arch_version=config.arch_version,
    )
    obs_store_dt = (
        None if config.obs_store_dtype == "uint8"
        else _resolve_obs_store_dtype(config.use_mixed_precision, config.compute_dtype, config.obs_store_dtype)
    )

    rng, k_init_env, k_init_net = jax.random.split(rng, 3)
    dummy_obs, _ = jax.jit(lambda k: env.reset(k, base_params))(k_init_env)
    dummy_obs_b = jax.tree_util.tree_map(lambda x: x[None, ...], dummy_obs)
    dummy_carry = network.init_carry(1, config.hidden_dim)
    dummy_done = jnp.zeros((1,), dtype=jnp.bool_)
    if init_params is None:
        init_params = network.init(k_init_net, dummy_obs_b, dummy_carry, dummy_done)
    else:
        # Deep-copy onto device so donate_argnums never invalidates caller's checkpoint buffer!
        init_params = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), init_params)

    total_grad_steps = config.num_updates * config.update_epochs * config.num_minibatches
    lr_schedule = optax.linear_schedule(config.lr, config.lr * 0.1, total_grad_steps)
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(lr_schedule, eps=1e-5),
    )
    train_state = TrainState.create(apply_fn=network.apply, params=init_params, tx=tx)

    # Half envs assign learner to Team 0, half to Team 1 (symmetric or train_both_sides) or all Team 0 (asymmetric)
    if base_params.asymmetric_mode and (not config.train_both_sides):
        default_learner_teams = jnp.zeros((config.num_envs,), dtype=jnp.int32)
    else:
        default_learner_teams = jnp.concatenate([
            jnp.zeros((config.num_envs // 2,), dtype=jnp.int32),
            jnp.ones((config.num_envs - config.num_envs // 2,), dtype=jnp.int32),
        ])
    all_team0 = jnp.zeros((config.num_envs,), dtype=jnp.int32)
    all_team1 = jnp.ones((config.num_envs,), dtype=jnp.int32)

    # Does the network's memory core actually carry state across ticks? (networks.py: only "gru" and "retnet"
    # read the carry; any other memory_type, or use_gru=False, is a pass-through.)
    recurrent_core = bool(config.use_gru) and _base_memory_type(config.memory_type) in ("gru", "retnet")

    batch_reset = jax.vmap(env.reset, in_axes=(0, None))
    if config.skip_forced_steps and config.skip_forced_max_skips > 0:
        _max_sk = int(config.skip_forced_max_skips)
        batch_step = jax.vmap(
            lambda k, s, a, p: env.step_skip_forced(k, s, a, p, max_skips=_max_sk),
            in_axes=(0, 0, 0, None),
        )
    else:
        batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))
    batch_step_inc = jax.vmap(env.step_with_obs, in_axes=(0, 0, 0, 0, None))
    batch_step_no_obs = jax.vmap(env.step_no_obs, in_axes=(0, 0, 0, None))
    batch_step_no_obs_skip_bf = jax.vmap(
        lambda k, s, a, p: env.step_no_obs(k, s, a, p, skip_brutal_post_step=True),
        in_axes=(0, 0, 0, None),
    )
    batch_get_obs = jax.vmap(env.get_obs, in_axes=(0, None))

    _pool_need_obs = not (bool(config.fuse_opponent_turn) or (bool(base_params.core_brutal_full) and config.mode in ("pve_brutal", "pfsp_brutal")))
    _pool_use_st = bool(config.fixed_map_pool_static_tables) and bool(base_params.core_brutal_fast) and bool(base_params.core_brutal_full)
    fixed_pool = (
        build_fixed_map_pool(
            env,
            base_params,
            pool_size=int(config.fixed_map_pool_size),
            base_seed=int(config.fixed_map_pool_seed),
            chunk_size=64,
            include_obs=_pool_need_obs,
            include_static_tables=_pool_use_st,
            include_static_dist=_pool_use_st,
        )
        if int(config.fixed_map_pool_size) > 0
        else None
    )
    # When fuse_opponent_turn=True + core_brutal_full + fixed_pool and Team-1 learners exist,
    # pre-advance a Team-1 reset bank by 1 Team-0 Brutal turn ONCE at startup so resets never
    # compile or execute a second Brutal turn loop inside _rollout_step.
    fixed_pool_t1 = None
    if (
        fixed_pool is not None
        and bool(config.fuse_opponent_turn)
        and bool(base_params.core_brutal_full)
        and (config.mode in ("pve_brutal", "pfsp_brutal"))
        and bool(jnp.any(default_learner_teams == 1))
    ):
        _t1_runner = jax.jit(
            lambda k, st: run_brutal_turn_fast(
                env, k, st, base_params, jnp.zeros((st.turn_count.shape[0],), dtype=jnp.int32),
                plan_opp_only=True,
            )[0]
        )
        _k_t1 = jax.random.split(jax.random.PRNGKey(int(config.fixed_map_pool_seed) + 77777), fixed_pool.size)
        _st_t1_chunks = []
        for _s0 in range(0, fixed_pool.size, 64):
            _s1 = min(fixed_pool.size, _s0 + 64)
            _sub_st = jax.tree_util.tree_map(lambda x: x[_s0:_s1], fixed_pool.states)
            _sub_st1 = _t1_runner(_k_t1[_s0:_s1], _sub_st)
            _st_t1_chunks.append(_sub_st1)
        fixed_pool_t1 = fixed_pool.replace(
            states=jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *_st_t1_chunks),
            obs=None,
        )
        del _t1_runner, _st_t1_chunks
    batch_greedy = jax.vmap(lambda k, s, m, p: greedy_bot_action(env, k, s, p, action_mask=m), in_axes=(0, 0, 0, None))
    batch_tactical = jax.vmap(lambda k, s, m, p: tactical_bot_action(env, k, s, p, action_mask=m), in_axes=(0, 0, 0, None))
    batch_openxcom = jax.vmap(lambda k, s, m, p: openxcom_ai_action(env, k, s, p, action_mask=m), in_axes=(0, 0, 0, None))
    batch_brutal = jax.vmap(lambda k, s, m, p: brutal_ai_action(env, k, s, p, action_mask=m), in_axes=(0, 0, 0, None))
    batch_metrics = jax.vmap(_extract_episode_metrics, in_axes=(0, 0, 0, 0))
    _bot_fn_map = {
        "greedy": greedy_bot_action,
        "tactical": tactical_bot_action,
        "openxcom_ai": openxcom_ai_action,
        "brutal_ai": brutal_ai_action,
    }

    def _bot_where_needed(batch_fn, keys, st, masks, env_params, need):
        """batch_fn(keys, st, masks, env_params) evaluated only for envs with need=True (others return 0).

        Scripted bots are per-env pure functions, so running them on a gathered sub-batch with each env's own key
        gives exactly the same action for every env that needs one. Sub-batch size K = 5/8 of the envs (about half
        the envs have the bot's team active on any tick); falls back to the full batch if more envs need it."""
        n = config.num_envs
        k = max(1, min(n, (5 * n + 7) // 8))
        if k >= n:
            return batch_fn(keys, st, masks, env_params)

        def _compact(_):
            idx = jnp.nonzero(need, size=k, fill_value=n)[0]
            idx_c = jnp.minimum(idx, n - 1)
            st_k = jax.tree_util.tree_map(lambda x: x[idx_c], st)
            a_k = batch_fn(keys[idx_c], st_k, masks[idx_c], env_params).astype(jnp.int32)
            return jnp.zeros((n,), jnp.int32).at[idx].set(a_k, mode="drop")

        def _full(_):
            return batch_fn(keys, st, masks, env_params).astype(jnp.int32)

        return jax.lax.cond(jnp.sum(need.astype(jnp.int32)) <= k, _compact, _full, None)

    def _net_where_needed(prm, obs_in, carry_in, dn_in, need):
        """R6.11: Chunked single-compile rollout network.apply evaluated ONLY on envs with need=True (~50%).

        Inactive rows keep carry_in unchanged, value=0, and uniform masked logits over legal actions.
        Bit-exact for every env with need=True.
        """
        n = config.num_envs
        k = min(n, max(16, -(-n // 4)))
        n_chunks = -(-n // k)
        cnt = jnp.sum(need.astype(jnp.int32))
        idx_all = jnp.nonzero(need, size=n_chunks * k, fill_value=0)[0].astype(jnp.int32)
        first = jnp.argmax(need).astype(jnp.int32)
        lane_iota = jnp.arange(k, dtype=jnp.int32)
        sentinel = jnp.int32(n)

        obs_k_s = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct((k,) + x.shape[1:], x.dtype), obs_in)
        c_k_s = jax.ShapeDtypeStruct((k,) + carry_in.shape[1:], carry_in.dtype)
        d_k_s = jax.ShapeDtypeStruct((k,) + dn_in.shape[1:], dn_in.dtype)
        lg_s, v_s, c_s = jax.eval_shape(network.apply, prm, obs_k_s, c_k_s, d_k_s)

        lg0 = jnp.where(obs_in["action_mask"], 0.0, jnp.float32(-1e9)).astype(lg_s.dtype)
        v0 = jnp.zeros((n,) + v_s.shape[1:], dtype=v_s.dtype)
        c0_init = carry_in.astype(c_s.dtype)

        def _body(st_c):
            j, lg, val, nc = st_c
            base = j * jnp.int32(k)
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            valid_slot = (base + lane_iota) < cnt
            sel = jnp.where(valid_slot, sl, first)
            obs_k = jax.tree_util.tree_map(lambda x: x[sel], obs_in)
            lg_k, v_k, c_k = network.apply(prm, obs_k, carry_in[sel], dn_in[sel])
            dst = jnp.where(valid_slot, sl, sentinel)
            lg = lg.at[dst].set(lg_k, mode="drop")
            val = val.at[dst].set(v_k, mode="drop")
            nc = nc.at[dst].set(c_k, mode="drop")
            return j + jnp.int32(1), lg, val, nc

        _, lg_f, v_f, c_f = jax.lax.while_loop(
            lambda s: s[0] * jnp.int32(k) < cnt,
            _body,
            (jnp.int32(0), lg0, v0, c0_init),
        )
        return lg_f, v_f, c_f

    def _get_obs_where_needed(st_in, prev_obs, env_params, need, st_tbl=None, map_ids=None):
        """Plan C v2 Opt 4: Compact `env.get_obs` onto learner-turn envs ONLY (~50% of batch).

        Inactive (opponent-turn) lanes retain their previous valid finite obs (their PPO loss/carry
        is masked out by `is_lrn=False`, so all gradients, logits, values, and GRU carries are
        100% mathematically identical while cutting `get_obs` + 8-unit 3D LOF mask work in half!).
        When `st_tbl` (StaticMapTables) is active, strips `core_los_bits` before gather (zero-copy!).
        """
        n = config.num_envs
        k = min(n, max(64, (n // 2) + 64))
        n_chunks = -(-n // k)
        cnt = jnp.sum(need.astype(jnp.int32))
        idx_all = jnp.nonzero(need, size=n_chunks * k, fill_value=0)[0].astype(jnp.int32)
        first = jnp.argmax(need).astype(jnp.int32)
        lane_iota = jnp.arange(k, dtype=jnp.int32)
        sentinel = jnp.int32(n)
        use_st_o = (st_tbl is not None) and (map_ids is not None) and (st_tbl.los_bits is not None)
        if use_st_o:
            st_src = st_in.replace(
                core_los_bits=None,
                core_los_bits_closed=None if st_tbl.los_bits_closed is not None else st_in.core_los_bits_closed,
            )
            def _obs_st(st_l, mid):
                st_f = st_l.replace(
                    core_los_bits=st_tbl.los_bits[mid],
                    core_los_bits_closed=(
                        st_tbl.los_bits_closed[mid]
                        if st_tbl.los_bits_closed is not None
                        else st_l.core_los_bits_closed
                    ),
                )
                return env.get_obs(st_f, env_params)
            batch_obs_k = jax.vmap(_obs_st, in_axes=(0, 0))
        else:
            st_src = st_in
            batch_obs_k = lambda st_k: batch_get_obs(st_k, env_params)

        def _body(cc):
            j, obs_acc = cc
            base = j * jnp.int32(k)
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            valid_slot = (base + lane_iota) < cnt
            sel = jnp.where(valid_slot, sl, first)
            st_k = jax.tree_util.tree_map(lambda x: x[sel], st_src)
            obs_k = batch_obs_k(st_k, map_ids[sel]) if use_st_o else batch_obs_k(st_k)
            dst = jnp.where(valid_slot, sl, sentinel)
            obs_acc = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), obs_acc, obs_k)
            return j + jnp.int32(1), obs_acc

        _, obs_fin = jax.lax.while_loop(
            lambda cc: cc[0] * jnp.int32(k) < cnt,
            _body,
            (jnp.int32(0), prev_obs),
        )
        return obs_fin

    _static_flags = {
        f: getattr(base_params, f)
        for f in base_params.__dataclass_fields__
        if f.startswith("enable_")
    }

    def make_update_fn(opp_kind: str, use_mmd: bool):
        """opp_kind in {'greedy', 'tactical', 'openxcom_ai', 'self', 'neural_opp'}."""
        # donate_argnums=(0..6) mutates train_state, env_states, obs, carries, map_ids in-place in VRAM!
        @jax.jit(donate_argnums=(0, 1, 2, 3, 4, 5, 6))
        def _update_step(
            t_state: TrainState,
            env_states: EnvState,
            last_obs: Dict[str, jnp.ndarray],
            carry_t0: jnp.ndarray,
            carry_t1: jnp.ndarray,
            last_done: jnp.ndarray,
            env_map_ids: jnp.ndarray,
            opp_params: Any,
            magnet_params: Any,
            env_params: EnvParams,
            cur_ent_coef: jnp.ndarray,
            learner_teams: jnp.ndarray,
            rng_in: jnp.ndarray,
        ):
            env_params = env_params.replace(**_static_flags)
            init_carry_lrn = jnp.where((learner_teams == 0)[:, None], carry_t0, carry_t1)
            use_fused_opp = bool(config.fuse_opponent_turn) and (opp_kind in _bot_fn_map)
            use_brutal_full = bool(base_params.core_brutal_full) and (opp_kind == "brutal_ai")
            use_fixed_pool = fixed_pool is not None
            st_tbl_pool = fixed_pool.static_tables if (use_fixed_pool and fixed_pool.static_tables is not None) else None
            use_st_tbl = (st_tbl_pool is not None) and (st_tbl_pool.los_bits is not None)
            use_ec_interleaved = (
                bool(config.use_brutal_enemy_cache)
                and use_brutal_full
                and (not use_fused_opp)
                and bool(base_params.core_brutal_cpp_info)
                and ((not use_st_tbl) or (not bool(base_params.core_brutal_fast)))
            )
            opp_teams = jnp.int32(1) - learner_teams

            if config.reset_pool and (not use_fixed_pool):
                if config.reset_pool_size > 0:
                    pool_cap = min(config.num_envs, config.reset_pool_size)
                elif config.reset_pool_size < 0 and config.num_envs >= 2048:
                    pool_cap = min(config.num_envs, max(256, config.num_envs // 4))
                else:
                    pool_cap = config.num_envs
                rng_in, k_pool = jax.random.split(rng_in)
                pool_obs, pool_st = batch_reset(jax.random.split(k_pool, pool_cap), env_params)

            def _pack_obs(obs_d):
                if config.obs_store_dtype == "uint8":
                    return {
                        **obs_d,
                        "spatial": jnp.round(jnp.clip(obs_d["spatial"], 0.0, 1.0) * 255.0).astype(jnp.uint8),
                        "priv_spatial": jnp.round(jnp.clip(obs_d["priv_spatial"], -1.0, 1.0) * 127.0).astype(jnp.int8),
                    }
                return {
                    **obs_d,
                    "spatial": obs_d["spatial"].astype(obs_store_dt),
                    "priv_spatial": obs_d["priv_spatial"].astype(obs_store_dt),
                }

            def _unpack_obs(obs_d):
                if config.obs_store_dtype == "uint8":
                    return {
                        **obs_d,
                        "spatial": obs_d["spatial"].astype(jnp.float16) * jnp.float16(1.0 / 255.0),
                        "priv_spatial": obs_d["priv_spatial"].astype(jnp.float16) * jnp.float16(1.0 / 127.0),
                    }
                return obs_d

            ep_m_keys = tuple(
                jax.eval_shape(batch_metrics, env_states.stats, env_states.winner, learner_teams, env_states.turn_count).keys()
            )
            init_ep_m_sum = {k: jnp.float32(0.0) for k in ep_m_keys}

            def _run_brutal_opp_compacted(k_opp_all, st_in):
                """Compact active Brutal-turn envs into chunks of K_opp and run fused `run_brutal_turn_fast`."""
                b_n = config.num_envs
                opp_act = (~st_in.done) & (st_in.active_team == opp_teams)
                cnt_o = jnp.sum(opp_act.astype(jnp.int32))
                k_opp = min(b_n, max(64, b_n // max(1, int(config.brutal_turn_compact_frac))))
                n_och = -(-b_n // k_opp)
                o_iota = jnp.arange(k_opp, dtype=jnp.int32)
                o_sent = jnp.int32(b_n)

                def _do(_):
                    idx_o = jnp.nonzero(opp_act, size=n_och * k_opp, fill_value=0)[0].astype(jnp.int32)
                    first_o = jnp.argmax(opp_act).astype(jnp.int32)
                    rew_z = jnp.zeros((b_n, 2), dtype=jnp.float32)
                    stp_z = jnp.zeros((b_n,), dtype=jnp.int32)

                    def _oc_body(cc):
                        j, st_c, rw_c, sp_c = cc
                        base = j * jnp.int32(k_opp)
                        sl = jax.lax.dynamic_slice(idx_o, (base,), (k_opp,))
                        val = (base + o_iota) < cnt_o
                        sel = jnp.where(val, sl, first_o)
                        dst = jnp.where(val, sl, o_sent)
                        st_sub = jax.tree_util.tree_map(lambda x: x[sel], st_c)
                        # Mark padded slots done so they exit run_brutal_turn_fast immediately
                        st_sub = st_sub.replace(done=st_sub.done | (~val))
                        st_out, rw_sub, _, stp_sub, _ = run_brutal_turn_fast(
                            env,
                            k_opp_all[sel],
                            st_sub,
                            env_params,
                            opp_teams[sel],
                            step_chunk_size=k_opp,
                            plan_chunk_size=min(k_opp, max(32, k_opp // 2)),
                            plan_opp_only=True,
                        )
                        st_c = jax.tree_util.tree_map(lambda o, r: o.at[dst].set(r, mode="drop"), st_c, st_out)
                        rw_c = rw_c.at[dst].set(rw_sub, mode="drop")
                        sp_c = sp_c.at[dst].set(stp_sub, mode="drop")
                        return j + jnp.int32(1), st_c, rw_c, sp_c

                    _, st_f, rw_f, sp_f = jax.lax.while_loop(
                        lambda cc: cc[0] * jnp.int32(k_opp) < cnt_o,
                        _oc_body,
                        (jnp.int32(0), st_in, rew_z, stp_z),
                    )
                    return st_f, rw_f, st_f.done, sp_f

                return jax.lax.cond(
                    cnt_o > jnp.int32(0),
                    _do,
                    lambda _: (st_in, jnp.zeros((b_n, 2), dtype=jnp.float32), st_in.done, jnp.zeros((b_n,), dtype=jnp.int32)),
                    None,
                )

            if use_fused_opp:
                opp_bot_fn = _bot_fn_map[opp_kind]
                if not (use_brutal_full and use_fixed_pool):
                    # Ensure all envs start on learner's turn (no-op when learner is Team 0 or fixed_pool_t1 pre-advanced)
                    need_init_opp = (~env_states.done) & (env_states.active_team == opp_teams)
                    rng_in, k_i_opp = jax.random.split(rng_in)
                    i_opp_keys = jax.random.split(k_i_opp, config.num_envs)
                    if use_brutal_full:
                        env_states, _, _, _ = _run_brutal_opp_compacted(i_opp_keys, env_states)
                    else:
                        env_states, _, _, _, _ = run_opponent_turn_batch(
                            env, opp_bot_fn, i_opp_keys, env_states, env_params, opp_teams, compact=True
                        )
                    last_obs = jax.lax.cond(
                        jnp.any(need_init_opp),
                        lambda _: batch_get_obs(env_states, env_params),
                        lambda _: last_obs,
                        None,
                    )

            def _rollout_step(runner_carry, _):
                st, obs, c0, c1, l_done, r_key, pool_ptr, ep_m_sum, opp_steps_sum, ill_sum, mids, ec_cur = runner_carry
                r_key, k_a1, k_a2, k_stp, k_rst = jax.random.split(r_key, 5)

                if use_fused_opp:
                    # Every tick is a learner decision: run learner policy, step_no_obs, then fuse the ENTIRE
                    # opponent turn into one on-device lax.while_loop (zero intermediate get_obs or net forwards).
                    cur_team = st.active_team
                    is_lrn = jnp.ones((config.num_envs,), dtype=jnp.bool_)
                    cur_carry = jnp.where((cur_team == 0)[:, None], c0, c1)
                    c0_r = jnp.where(l_done[:, None], jnp.zeros_like(c0), c0)
                    c1_r = jnp.where(l_done[:, None], jnp.zeros_like(c1), c1)

                    logits_lrn, val_lrn, next_c_lrn = network.apply(t_state.params, obs, cur_carry, l_done)
                    act_lrn = jax.random.categorical(k_a1, logits_lrn).astype(jnp.int32)
                    logp_lrn, _ = masked_categorical_log_prob_and_entropy(logits_lrn, act_lrn, obs["action_mask"])
                    ill_tick = jnp.sum((~obs["action_mask"][jnp.arange(config.num_envs), act_lrn]).astype(jnp.float32))
                    ill_sum = ill_sum + ill_tick

                    new_c0 = jnp.where((cur_team == 0)[:, None], next_c_lrn, c0_r)
                    new_c1 = jnp.where((cur_team == 1)[:, None], next_c_lrn, c1_r)

                    stp_keys = jax.random.split(k_stp, config.num_envs)
                    if use_brutal_full:
                        st_mid, rews_lrn, _, _ = batch_step_no_obs_skip_bf(stp_keys, st, act_lrn, env_params)
                    else:
                        st_mid, rews_lrn, _, _ = batch_step_no_obs(stp_keys, st, act_lrn, env_params)

                    k_opp1, k_opp2 = jax.random.split(k_a2)
                    opp_keys = jax.random.split(k_opp1, config.num_envs)
                    if use_brutal_full:
                        next_st, rews_opp, done, opp_steps_b = _run_brutal_opp_compacted(opp_keys, st_mid)
                    else:
                        next_st, rews_opp, done, opp_steps_b, _ = run_opponent_turn_batch(
                            env, opp_bot_fn, opp_keys, st_mid, env_params, opp_teams, compact=True
                        )
                    opp_steps_sum = opp_steps_sum + jnp.sum(opp_steps_b.astype(jnp.float32))
                    rews_2 = rews_lrn + rews_opp
                    r_lrn = jnp.where(learner_teams == 0, rews_2[:, 0], rews_2[:, 1])
                    # --- V4 HOOK trunc begin ---
                    if env_params.core_trunc_v4:
                        from jaxcom.mechanics.core_acc_v4 import trunc_bootstrap
                        r_lrn = r_lrn + trunc_bootstrap(env, network.apply, t_state.params, next_st, env_params, learner_teams, new_c0, new_c1, done, config.gamma)
                    # --- V4 HOOK trunc end ---
                    ep_m = batch_metrics(next_st.stats, next_st.winner, learner_teams, next_st.turn_count)
                    done_f_step = done.astype(jnp.float32)
                    ep_m_sum = {k: ep_m_sum[k] + jnp.sum(ep_m[k] * done_f_step) for k in ep_m_keys}

                    if use_fixed_pool:
                        k_r0, k_r1 = jax.random.split(k_rst)
                        if fixed_pool_t1 is not None:
                            _, fin_st, fin_mids = auto_reset_from_pool(fixed_pool, k_r0, next_st, None, done & (learner_teams == 0), chunk_size=64, map_ids=mids)
                            _, fin_st, fin_mids = auto_reset_from_pool(fixed_pool_t1, k_r1, fin_st, None, done & (learner_teams == 1), chunk_size=64, map_ids=fin_mids)
                        else:
                            _, fin_st, fin_mids = auto_reset_from_pool(fixed_pool, k_r0, next_st, None, done, chunk_size=64, map_ids=mids)
                    else:
                        fin_mids = mids
                        rst_keys = jax.random.split(k_rst, config.num_envs)
                        if config.reset_pool:
                            n_done = jnp.sum(done.astype(jnp.int32))
                            src = pool_ptr + jnp.cumsum(done.astype(jnp.int32)) - 1
                            overflow = pool_ptr + n_done > pool_cap

                            def _from_pool(_):
                                src_c = jnp.clip(src, 0, pool_cap - 1)
                                return jax.tree_util.tree_map(lambda x: x[src_c], pool_st)

                            rst_st = jax.lax.cond(
                                overflow, lambda _: batch_reset(rst_keys, env_params)[1], _from_pool, None
                            )
                            pool_ptr = jnp.where(overflow, pool_ptr, pool_ptr + n_done)
                        else:
                            _, rst_st = batch_reset(rst_keys, env_params)

                        fin_st = jax.tree_util.tree_map(
                            lambda rs, ns: jnp.where(done.reshape((-1,) + (1,) * (ns.ndim - 1)), rs, ns),
                            rst_st,
                            next_st,
                        )
                        # If any freshly reset env starts on the opponent's turn (Team 1 learner), advance it on device.
                        rst_opp_keys = jax.random.split(k_opp2, config.num_envs)
                        if use_brutal_full:
                            fin_st, _, _, _ = _run_brutal_opp_compacted(rst_opp_keys, fin_st)
                        else:
                            fin_st, _, _, _, _ = run_opponent_turn_batch(
                                env, opp_bot_fn, rst_opp_keys, fin_st, env_params, opp_teams, compact=True
                            )
                    fin_obs = batch_get_obs(fin_st, env_params)
                    obs_store = _pack_obs(obs)
                    transition = (obs_store, act_lrn, r_lrn, done, val_lrn, logp_lrn, is_lrn)
                    return (fin_st, fin_obs, new_c0, new_c1, done, r_key, pool_ptr, ep_m_sum, opp_steps_sum, ill_sum, fin_mids, ec_cur), transition

                # Select the active team's GRU hidden state
                cur_team = st.active_team
                is_lrn = (cur_team == learner_teams)
                cur_carry = jnp.where((cur_team == 0)[:, None], c0, c1)

                # Reset carries on episode boundary
                c0_r = jnp.where(l_done[:, None], jnp.zeros_like(c0), c0)
                c1_r = jnp.where(l_done[:, None], jnp.zeros_like(c1), c1)

                # Forward learner network (R6.11: compacted onto is_lrn envs only when opp_kind != "self")
                if config.rollout_net_compact and opp_kind != "self":
                    logits_lrn, val_lrn, next_c_lrn = _net_where_needed(t_state.params, obs, cur_carry, l_done, is_lrn)
                else:
                    logits_lrn, val_lrn, next_c_lrn = network.apply(t_state.params, obs, cur_carry, l_done)
                act_lrn = jax.random.categorical(k_a1, logits_lrn).astype(jnp.int32)
                logp_lrn, _ = masked_categorical_log_prob_and_entropy(logits_lrn, act_lrn, obs["action_mask"])
                ill_tick = jnp.sum((is_lrn & (~obs["action_mask"][jnp.arange(config.num_envs), act_lrn])).astype(jnp.float32))
                ill_sum = ill_sum + ill_tick

                if use_brutal_full:
                    # Plan C v2 Opt 1-4 interleaved walk-lane-compacted streaming Brutal-full path:
                    # 1. ONE batch_step_no_obs across ALL B envs (brutal_think=~is_lrn, throw_tile=tt) — ZERO tail barrier!
                    # 2. O(1) post_step_walk_prep (using StaticMapTables when available)
                    # 3. Opt 1+2+3 replan_batch_compacted ONLY on the ~11% replanning Brutal envs (Pass 0 k_plan + Tail k_tail)
                    # 4. Opt 4 learner-only compacted get_obs ONLY on ~50% learner-turn envs (0 wasted get_obs on Brutal!)
                    from jaxcom.core_brutal_full import (
                        _norm_tt as _bf_norm_tt,
                        _update_tracking as _bf_utrk,
                        full_brutal_action_cache_check as _bf_cc,
                        post_step_walk_prep as _bf_wp,
                    )
                    b_n = config.num_envs
                    opp_act = (~is_lrn) & (~st.done)
                    k_plan = min(b_n, max(64, b_n // 4))
                    k_tail = min(k_plan, max(16, b_n // 32))
                    st_tbl_arg = st_tbl_pool if use_st_tbl else None
                    mids_arg = mids if use_st_tbl else None
                    ec_arg = ec_cur if use_ec_interleaved else None

                    act_c, tt_c, hit_c = jax.vmap(lambda s, a: _bf_cc(env, s, env_params, active=a), in_axes=(0, 0))(st, opp_act)
                    need_miss = opp_act & (~hit_c)
                    batch_ut = jax.vmap(lambda s: _bf_utrk(env, s, env_params, _bf_norm_tt(s.core_ai_mem), s.active_team, jnp.bool_(False)))

                    def _resolve_miss(_):
                        m_trk = batch_ut(st)
                        if use_ec_interleaved:
                            m_out, _, ec_m = replan_batch_compacted(
                                env, env_params, st, m_trk, need_miss,
                                plan_chunk_size=k_plan, plan_tail_chunk_size=k_tail,
                                static_tables=st_tbl_arg, map_ids=mids_arg, enemy_caches=ec_arg,
                                compact_plan_iters=True,
                            )
                        else:
                            m_out, _ = replan_batch_compacted(
                                env, env_params, st, m_trk, need_miss,
                                plan_chunk_size=k_plan, plan_tail_chunk_size=k_tail,
                                static_tables=st_tbl_arg, map_ids=mids_arg, enemy_caches=None,
                                compact_plan_iters=True,
                            )
                            ec_m = ec_cur
                        ac_f = jnp.where(need_miss, m_out.plan_next_action, act_c)
                        tc_f = jnp.where(need_miss, m_out.plan_throw_tile, tt_c)
                        return ac_f, tc_f, ec_m

                    act_opp, tt_opp, ec_mid = jax.lax.cond(
                        jnp.any(need_miss), _resolve_miss, lambda _: (act_c, tt_c, ec_cur), None
                    )
                    act_step = jnp.where(is_lrn, act_lrn, act_opp)
                    tt_step = jnp.where(is_lrn, jnp.int32(-1), tt_opp)

                    new_c0 = jnp.where((is_lrn & (cur_team == 0))[:, None], next_c_lrn, c0_r)
                    new_c1 = jnp.where((is_lrn & (cur_team == 1))[:, None], next_c_lrn, c1_r)

                    stp_keys = jax.random.split(k_stp, b_n)
                    next_mid, rews_2, done, _ = jax.vmap(
                        lambda k, s, a, bt, tt: env.step_no_obs(
                            k, s, a, env_params, brutal_think=bt, throw_tile=tt, skip_brutal_post_step=True
                        ),
                        in_axes=(0, 0, 0, 0, 0),
                    )(stp_keys, st, act_step, ~is_lrn, tt_step)

                    ptm_opp = jnp.int32(1) << opp_teams
                    if use_st_tbl:
                        mem_pre, need_rp = jax.vmap(
                            lambda ps, m, a, ns, ptm, mid: _bf_wp(
                                env, env_params, ps, m, a, ns, plan_teams_mask=ptm, static_tables=st_tbl_pool, map_id=mid,
                            ),
                            in_axes=(0, 0, 0, 0, 0, 0),
                        )(st, st.core_ai_mem, act_step, next_mid, ptm_opp, mids)
                    else:
                        mem_pre, need_rp = jax.vmap(
                            lambda ps, m, a, ns, ptm: _bf_wp(env, env_params, ps, m, a, ns, plan_teams_mask=ptm),
                            in_axes=(0, 0, 0, 0, 0),
                        )(st, st.core_ai_mem, act_step, next_mid, ptm_opp)
                    next_st = next_mid.replace(core_ai_mem=mem_pre)

                    if use_ec_interleaved:
                        mem_fin, _, ec_fin = replan_batch_compacted(
                            env, env_params, next_st, next_st.core_ai_mem, need_rp,
                            plan_chunk_size=k_plan, plan_tail_chunk_size=k_tail,
                            static_tables=st_tbl_arg, map_ids=mids_arg, enemy_caches=ec_mid,
                            compact_plan_iters=True,
                        )
                        # Invalidate cache on done episodes
                        ec_fin = ec_fin.replace(valid=ec_fin.valid & (~done))
                    else:
                        mem_fin, _ = replan_batch_compacted(
                            env, env_params, next_st, next_st.core_ai_mem, need_rp,
                            plan_chunk_size=k_plan, plan_tail_chunk_size=k_tail,
                            static_tables=st_tbl_arg, map_ids=mids_arg, enemy_caches=None,
                            compact_plan_iters=True,
                        )
                        ec_fin = ec_cur
                    next_st = next_st.replace(core_ai_mem=mem_fin)

                    r_lrn = jnp.where(learner_teams == 0, rews_2[:, 0], rews_2[:, 1])
                    if env_params.core_trunc_v4:
                        from jaxcom.mechanics.core_acc_v4 import trunc_bootstrap
                        r_lrn = r_lrn + trunc_bootstrap(env, network.apply, t_state.params, next_st, env_params, learner_teams, new_c0, new_c1, done, config.gamma)
                    ep_m = batch_metrics(next_st.stats, next_st.winner, learner_teams, next_st.turn_count)
                    done_f_step = done.astype(jnp.float32)
                    ep_m_sum = {k: ep_m_sum[k] + jnp.sum(ep_m[k] * done_f_step) for k in ep_m_keys}

                    if use_fixed_pool:
                        _, fin_st, fin_mids = auto_reset_from_pool(fixed_pool, k_rst, next_st, None, done, chunk_size=64, map_ids=mids)
                    else:
                        fin_mids = mids
                        rst_keys = jax.random.split(k_rst, b_n)
                        _, rst_st = batch_reset(rst_keys, env_params)
                        fin_st = jax.tree_util.tree_map(
                            lambda rs, ns: jnp.where(done.reshape((-1,) + (1,) * (ns.ndim - 1)), rs, ns),
                            rst_st,
                            next_st,
                        )
                    if config.compact_lrn_obs:
                        fin_is_lrn = (fin_st.active_team == learner_teams) & (~fin_st.done)
                        fin_obs = _get_obs_where_needed(
                            fin_st, obs, env_params, fin_is_lrn,
                            st_tbl=st_tbl_arg, map_ids=fin_mids if use_st_tbl else None,
                        )
                    else:
                        fin_obs = batch_get_obs(fin_st, env_params)
                    obs_store = _pack_obs(obs)
                    transition = (obs_store, act_lrn, r_lrn, done, val_lrn, logp_lrn, is_lrn)
                    return (fin_st, fin_obs, new_c0, new_c1, done, r_key, pool_ptr, ep_m_sum, opp_steps_sum, ill_sum, fin_mids, ec_fin), transition

                if opp_kind == "self":
                    # Symmetric self-play / MMD: both teams use the exact same learner policy!
                    act = act_lrn
                    next_c_opp = next_c_lrn
                elif opp_kind == "greedy":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_greedy, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                elif opp_kind == "tactical":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_tactical, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                elif opp_kind == "openxcom_ai":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_openxcom, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                elif opp_kind == "brutal_ai":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_brutal, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                else:
                    # Distinct neural opponent (PFSP checkpoint or frozen target in Exploiter mode)
                    if config.rollout_net_compact:
                        logits_opp, _, next_c_opp = _net_where_needed(opp_params, obs, cur_carry, l_done, ~is_lrn)
                    else:
                        logits_opp, _, next_c_opp = network.apply(opp_params, obs, cur_carry, l_done)
                    act_opp = jax.random.categorical(k_a2, logits_opp).astype(jnp.int32)
                    act = jnp.where(is_lrn, act_lrn, act_opp)

                # Update ONLY the active team's recurrent carry!
                next_active_c = jnp.where(is_lrn[:, None], next_c_lrn, next_c_opp)
                new_c0 = jnp.where((cur_team == 0)[:, None], next_active_c, c0_r)
                new_c1 = jnp.where((cur_team == 1)[:, None], next_active_c, c1_r)

                # Single env.step per scan tick!
                stp_keys = jax.random.split(k_stp, config.num_envs)
                if config.incremental_obs:
                    next_obs, next_st, rews_2, done, _ = batch_step_inc(stp_keys, st, obs, act, env_params)
                else:
                    next_obs, next_st, rews_2, done, _ = batch_step(stp_keys, st, act, env_params)

                # Learner's reward on this tick (works whether learner or opponent acted!)
                r_lrn = jnp.where(learner_teams == 0, rews_2[:, 0], rews_2[:, 1])
                # --- V4 HOOK trunc begin ---
                if env_params.core_trunc_v4:
                    from jaxcom.mechanics.core_acc_v4 import trunc_bootstrap
                    r_lrn = r_lrn + trunc_bootstrap(env, network.apply, t_state.params, next_st, env_params, learner_teams, new_c0, new_c1, done, config.gamma)
                # --- V4 HOOK trunc end ---
                ep_m = batch_metrics(next_st.stats, next_st.winner, learner_teams, next_st.turn_count)
                done_f_step = done.astype(jnp.float32)
                ep_m_sum = {k: ep_m_sum[k] + jnp.sum(ep_m[k] * done_f_step) for k in ep_m_keys}

                # Clean vectorized auto-reset (no while_loop!)
                if use_fixed_pool:
                    fin_obs, fin_st = auto_reset_from_pool(fixed_pool, k_rst, next_st, next_obs, done, chunk_size=64)
                else:
                    rst_keys = jax.random.split(k_rst, config.num_envs)
                    if config.reset_pool:
                        # Finished env j (in env order) takes pool entry pool_ptr + rank_j. If the pool would run out
                        # (more than pool_cap episodes ending in one update), fall back to fresh per-tick resets.
                        n_done = jnp.sum(done.astype(jnp.int32))
                        src = pool_ptr + jnp.cumsum(done.astype(jnp.int32)) - 1
                        overflow = pool_ptr + n_done > pool_cap

                        def _from_pool(_):
                            src_c = jnp.clip(src, 0, pool_cap - 1)
                            take = lambda x: x[src_c]
                            return jax.tree_util.tree_map(take, pool_obs), jax.tree_util.tree_map(take, pool_st)

                        rst_obs, rst_st = jax.lax.cond(
                            overflow, lambda _: batch_reset(rst_keys, env_params), _from_pool, None
                        )
                        pool_ptr = jnp.where(overflow, pool_ptr, pool_ptr + n_done)
                    else:
                        rst_obs, rst_st = batch_reset(rst_keys, env_params)

                    fin_st = jax.tree_util.tree_map(
                        lambda rs, ns: jnp.where(done.reshape((-1,) + (1,) * (ns.ndim - 1)), rs, ns),
                        rst_st,
                        next_st,
                    )
                    fin_obs = jax.tree_util.tree_map(
                        lambda ro, no: jnp.where(done.reshape((-1,) + (1,) * (no.ndim - 1)), ro, no),
                        rst_obs,
                        next_obs,
                    )

                # Store spatial observations in the rollout buffer as obs_store_dt (R4.2 bf16/fp16) or uint8/int8 (R2.8).
                obs_store = _pack_obs(obs)
                transition = (obs_store, act_lrn, r_lrn, done, val_lrn, logp_lrn, is_lrn)
                return (fin_st, fin_obs, new_c0, new_c1, done, r_key, pool_ptr, ep_m_sum, opp_steps_sum, ill_sum, mids, ec_cur), transition

            if use_ec_interleaved:
                from jaxcom.core_brutal_full import init_enemy_cache as _bf_init_ec
                ec_init_roll = jax.vmap(lambda _: _bf_init_ec(env, fast_mode=bool(base_params.core_brutal_fast)))(jnp.arange(config.num_envs))
            else:
                ec_init_roll = jnp.int32(0)

            runner_out, traj = jax.lax.scan(
                _rollout_step,
                (env_states, last_obs, carry_t0, carry_t1, last_done, rng_in, jnp.int32(0), init_ep_m_sum, jnp.float32(0.0), jnp.float32(0.0), env_map_ids, ec_init_roll),
                None,
                length=config.num_steps,
                unroll=1 if (use_brutal_full or (config.rollout_unroll_1_large and config.num_envs >= 2048)) else 2,
            )
            env_states, last_obs, carry_t0, carry_t1, last_done, rng_out, _, ep_m_sum, opp_steps_sum, ill_sum, env_map_ids, _ = runner_out
            obs_t, act_t, rew_t, done_t, val_t, logp_t, is_lrn_t = traj

            # Bootstrap value from learner's perspective on final state
            last_lrn_carry = jnp.where((learner_teams == 0)[:, None], carry_t0, carry_t1)
            last_lrn_obs = jax.vmap(env.get_obs_for_team, in_axes=(0, None, 0))(env_states, env_params, learner_teams)
            _, last_val, _ = network.apply(t_state.params, last_lrn_obs, last_lrn_carry, last_done)

            # Exact alternating-turn GAE across opponent turns
            adv_t, ret_t = _compute_masked_turn_gae(
                rew_t, done_t, val_t, is_lrn_t, last_val, config.gamma, config.gae_lambda
            )

            done_prev_t = jnp.concatenate([last_done[None, :], done_t[:-1]], axis=0)

            # Precompute moving-magnet logits for MMD (skip allocation entirely when use_mmd=False!)
            if use_mmd:
                def _mag_scan(c, xs):
                    ob, dn, il = xs
                    ob_u = _unpack_obs(ob)
                    c_r = jnp.where(dn[:, None], jnp.zeros_like(c), c)
                    ml, _, nc = network.apply(magnet_params, ob_u, c_r, dn)
                    out_c = jnp.where(il[:, None], nc, c_r)
                    return out_c, ml
                if recurrent_core or (config.mmd_magnet_scan_large and config.num_steps * config.num_envs > 8192):
                    _, mag_logits_t = jax.lax.scan(_mag_scan, init_carry_lrn, (obs_t, done_prev_t, is_lrn_t))
                else:
                    tbm = config.num_steps * config.num_envs
                    ob_flat = jax.tree_util.tree_map(lambda x: x.reshape((tbm,) + x.shape[2:]), _unpack_obs(obs_t))
                    ml_flat, _, _ = network.apply(
                        magnet_params, ob_flat, jnp.zeros((tbm, init_carry_lrn.shape[-1]), init_carry_lrn.dtype),
                        done_prev_t.reshape(tbm),
                    )
                    mag_logits_t = ml_flat.reshape(config.num_steps, config.num_envs, -1)
                mag_logits_t = jax.lax.stop_gradient(mag_logits_t)
            else:
                mag_logits_t = None

            # PPO / MMD-PPO Epoch Updates (gather each minibatch on demand -> zero full-buffer shuffle copy!)
            envs_per_mb = config.num_envs // config.num_minibatches
            use_remat = bool(config.remat_update)  # opt-in (R2.8 auto-on at num_envs >= 2048 removed)
            tb = config.num_steps * envs_per_mb
            # Choose microbatch chunk count dividing num_steps for non-recurrent gradient accumulation
            if recurrent_core:
                n_chunks = 1
            elif config.grad_accum_chunks >= 0:
                n_chunks = 1
                for c_try in range(min(config.num_steps, config.grad_accum_chunks), 0, -1):
                    if config.num_steps % c_try == 0:
                        n_chunks = c_try
                        break
            else:
                target_chunks = max(1, (tb + 4095) // 4096)
                n_chunks = config.num_steps
                for c_try in range(target_chunks, config.num_steps + 1):
                    if config.num_steps % c_try == 0:
                        n_chunks = c_try
                        break
            t_per_chunk = config.num_steps // n_chunks
            kl_w = config.kl_anchor_coef if (kl_anchor_params is not None and config.kl_anchor_coef > 0.0) else config.mmd_coef

            def _update_epoch(epoch_carry, _):
                ts, ek = epoch_carry
                ek, k_perm = jax.random.split(ek)
                mb_perms = jax.random.permutation(k_perm, config.num_envs).reshape(config.num_minibatches, envs_per_mb)

                def _update_mb(ts_in, mb_idx):
                    def _gather_mb(arr):
                        if arr.ndim >= 2 and arr.shape[0] == config.num_steps and arr.shape[1] == config.num_envs:
                            return jnp.take(arr, mb_idx, axis=1)
                        return jnp.take(arr, mb_idx, axis=0)

                    ob = _unpack_obs(jax.tree_util.tree_map(_gather_mb, obs_t))
                    ac = _gather_mb(act_t)
                    old_lp = _gather_mb(logp_t)
                    old_v = _gather_mb(val_t)
                    ad = _gather_mb(adv_t)
                    rt = _gather_mb(ret_t)
                    dp = _gather_mb(done_prev_t)
                    il = _gather_mb(is_lrn_t)
                    c0 = _gather_mb(init_carry_lrn)
                    mg = _gather_mb(mag_logits_t) if use_mmd else None

                    # Normalize advantages strictly over learner turns ONCE per minibatch (exact across chunks!)
                    ad_f = ad.reshape(tb)
                    il_f = il.reshape(tb).astype(jnp.float32)
                    denom = jnp.maximum(jnp.sum(il_f), 1.0)
                    ad_mean = jnp.sum(ad_f * il_f) / denom
                    ad_var = jnp.sum(((ad_f - ad_mean) ** 2) * il_f) / denom
                    ad_norm_tb = ((ad_f - ad_mean) / jnp.sqrt(ad_var + 1e-8)).reshape(config.num_steps, envs_per_mb)

                    if (not recurrent_core) and (n_chunks > 1):
                        # Exact microbatched gradient accumulation over time chunks -> O(1/n_chunks) CNN activation VRAM!
                        ck_tb = t_per_chunk * envs_per_mb

                        def _chunk_loss(p, ck):
                            c_ob, c_ac, c_olp, c_ov, c_adn, c_rt, c_dp, c_il, c_mg = ck
                            ob_flat = jax.tree_util.tree_map(lambda x: x.reshape((ck_tb,) + x.shape[2:]), c_ob)
                            lg_f, v_f, _ = network.apply(
                                p, ob_flat, jnp.zeros((ck_tb, c0.shape[-1]), c0.dtype), c_dp.reshape(ck_tb)
                            )
                            lg_f = lg_f.reshape(ck_tb, env.num_actions)
                            v_f = v_f.reshape(ck_tb)
                            ac_c = c_ac.reshape(ck_tb)
                            mask_c = c_ob["action_mask"].reshape(ck_tb, env.num_actions)
                            olp_c = c_olp.reshape(ck_tb)
                            ov_c = c_ov.reshape(ck_tb)
                            adn_c = c_adn.reshape(ck_tb)
                            rt_c = c_rt.reshape(ck_tb)
                            il_c = c_il.reshape(ck_tb).astype(jnp.float32)

                            new_lp, ent = masked_categorical_log_prob_and_entropy(lg_f, ac_c, mask_c)
                            log_ratio = new_lp - olp_c
                            ratio = jnp.exp(log_ratio)
                            pg1 = -adn_c * ratio
                            pg2 = -adn_c * jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                            pg_part = jnp.sum(jnp.maximum(pg1, pg2) * il_c) / denom

                            v_clipped = ov_c + jnp.clip(v_f - ov_c, -config.clip_eps, config.clip_eps)
                            vf1 = (v_f - rt_c) ** 2
                            vf2 = (v_clipped - rt_c) ** 2
                            vf_part = 0.5 * jnp.sum(jnp.maximum(vf1, vf2) * il_c) / denom

                            ent_part = jnp.sum(ent * il_c) / denom
                            kl_part = jnp.sum(((ratio - 1.0) - log_ratio) * il_c) / denom
                            clip_part = jnp.sum((jnp.abs(ratio - 1.0) > config.clip_eps).astype(jnp.float32) * il_c) / denom
                            if use_mmd:
                                mg_c = c_mg.reshape(ck_tb, env.num_actions)
                                mmd_part = jnp.sum(masked_kl_divergence(lg_f, mg_c, mask_c) * il_c) / denom
                            else:
                                mmd_part = jnp.float32(0.0)
                            loss_part = (
                                pg_part
                                + config.vf_coef * vf_part
                                - cur_ent_coef * ent_part
                                + (kl_w * mmd_part if use_mmd else 0.0)
                            )
                            return loss_part, (pg_part, vf_part, ent_part, kl_part, clip_part, mmd_part)

                        ck_vg = jax.value_and_grad(_chunk_loss, has_aux=True)

                        def _split_chunks(arr):
                            return arr.reshape((n_chunks, t_per_chunk) + arr.shape[1:])

                        ck_xs = (
                            jax.tree_util.tree_map(_split_chunks, ob),
                            _split_chunks(ac),
                            _split_chunks(old_lp),
                            _split_chunks(old_v),
                            _split_chunks(ad_norm_tb),
                            _split_chunks(rt),
                            _split_chunks(dp),
                            _split_chunks(il),
                            _split_chunks(mg) if use_mmd else jnp.zeros((n_chunks,), dtype=jnp.int8),
                        )

                        def _acc_step(acc, ck):
                            g_acc, l_acc, aux_acc = acc
                            (l_p, aux_p), g_p = ck_vg(ts_in.params, ck)
                            g_acc = jax.tree_util.tree_map(jnp.add, g_acc, g_p)
                            l_acc = l_acc + l_p
                            aux_acc = tuple(a + b for a, b in zip(aux_acc, aux_p))
                            return (g_acc, l_acc, aux_acc), None

                        z_grads = jax.tree_util.tree_map(jnp.zeros_like, ts_in.params)
                        z_aux = (jnp.float32(0.0),) * 6
                        (grads, loss, aux), _ = jax.lax.scan(_acc_step, (z_grads, jnp.float32(0.0), z_aux), ck_xs)
                        ts_out = ts_in.apply_gradients(grads=grads)
                        return ts_out, (loss, *aux)

                    def _loss_fn(p):
                        if recurrent_core:
                            def _fwd_step(c, xs):
                                o_s, d_s, il_s = xs
                                c_r = jnp.where(d_s[:, None], jnp.zeros_like(c), c)
                                lg, vl, nc = network.apply(p, o_s, c_r, d_s)
                                out_c = jnp.where(il_s[:, None], nc, c_r)
                                return out_c, (lg, vl)
                            step_fn = jax.checkpoint(_fwd_step) if use_remat else _fwd_step
                            _, (lg_seq, v_seq) = jax.lax.scan(
                                step_fn, c0, (ob, dp, il), unroll=1 if use_remat else 4
                            )
                        else:
                            ob_flat = jax.tree_util.tree_map(lambda x: x.reshape((tb,) + x.shape[2:]), ob)
                            lg_flat, v_flat, _ = network.apply(
                                p, ob_flat, jnp.zeros((tb, c0.shape[-1]), c0.dtype), dp.reshape(tb)
                            )
                            lg_seq, v_seq = lg_flat, v_flat

                        lg_f = lg_seq.reshape(tb, env.num_actions)
                        v_f = v_seq.reshape(tb)
                        ac_f = ac.reshape(tb)
                        mask_f = ob["action_mask"].reshape(tb, env.num_actions)
                        old_lp_f = old_lp.reshape(tb)
                        old_v_f = old_v.reshape(tb)
                        ad_norm = ad_norm_tb.reshape(tb)
                        rt_f = rt.reshape(tb)

                        new_lp, ent = masked_categorical_log_prob_and_entropy(lg_f, ac_f, mask_f)
                        log_ratio = new_lp - old_lp_f
                        ratio = jnp.exp(log_ratio)

                        pg1 = -ad_norm * ratio
                        pg2 = -ad_norm * jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                        pg_loss = jnp.sum(jnp.maximum(pg1, pg2) * il_f) / denom

                        v_clipped = old_v_f + jnp.clip(v_f - old_v_f, -config.clip_eps, config.clip_eps)
                        vf1 = (v_f - rt_f) ** 2
                        vf2 = (v_clipped - rt_f) ** 2
                        vf_loss = 0.5 * jnp.sum(jnp.maximum(vf1, vf2) * il_f) / denom

                        ent_mean = jnp.sum(ent * il_f) / denom
                        approx_kl = jnp.sum(((ratio - 1.0) - log_ratio) * il_f) / denom
                        clip_frac = jnp.sum((jnp.abs(ratio - 1.0) > config.clip_eps).astype(jnp.float32) * il_f) / denom

                        if use_mmd:
                            mg_f = mg.reshape(tb, env.num_actions)
                            mmd_kl = jnp.sum(masked_kl_divergence(lg_f, mg_f, mask_f) * il_f) / denom
                        else:
                            mmd_kl = jnp.float32(0.0)

                        total_loss = (
                            pg_loss
                            + config.vf_coef * vf_loss
                            - cur_ent_coef * ent_mean
                            + (kl_w * mmd_kl if use_mmd else 0.0)
                        )
                        return total_loss, (pg_loss, vf_loss, ent_mean, approx_kl, clip_frac, mmd_kl)

                    (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ts_in.params)
                    ts_out = ts_in.apply_gradients(grads=grads)
                    return ts_out, (loss, *aux)

                ts_fin, mb_logs = jax.lax.scan(_update_mb, ts, mb_perms)
                return (ts_fin, ek), mb_logs

            (t_state, rng_out), epoch_logs = jax.lax.scan(
                _update_epoch, (t_state, rng_out), None, length=config.update_epochs
            )

            done_f = done_t.astype(jnp.float32)
            n_eps = jnp.maximum(jnp.sum(done_f), 1.0)
            agg_ep = {k: ep_m_sum[k] / n_eps for k in ep_m_keys}
            agg_ep["episodes_completed"] = jnp.sum(done_f)
            agg_ep["pg_loss"] = jnp.mean(epoch_logs[1])
            agg_ep["vf_loss"] = jnp.mean(epoch_logs[2])
            agg_ep["entropy"] = jnp.mean(epoch_logs[3])
            agg_ep["approx_kl"] = jnp.mean(epoch_logs[4])
            agg_ep["clip_frac"] = jnp.mean(epoch_logs[5])
            agg_ep["mmd_kl"] = jnp.mean(epoch_logs[6])
            agg_ep["opp_steps"] = opp_steps_sum
            agg_ep["total_env_steps_upd"] = jnp.float32(config.num_envs * config.num_steps) + opp_steps_sum
            agg_ep["illegal_actions"] = ill_sum

            return t_state, env_states, last_obs, carry_t0, carry_t1, last_done, env_map_ids, rng_out, agg_ep

        return _update_step

    def make_rollout_and_update_fns(opp_kind: str, use_mmd: bool):
        """Split rollout and PPO update into two jitted executables for async double-buffered overlap.

        `_rollout_fn` donates env/carry states (args 0..4) and outputs a compact trajectory buffer
        (episode metrics already aggregated to scalars). `_ppo_update_fn` donates `t_state` (arg 0)
        so rollout k+1 can execute concurrently on a read-only parameter snapshot while update k runs.
        """
        use_vtrace = config.vtrace_clip > 0.0

        @jax.jit(donate_argnums=(0, 1, 2, 3, 4))
        def _rollout_fn(
            env_states: EnvState,
            last_obs: Dict[str, jnp.ndarray],
            carry_t0: jnp.ndarray,
            carry_t1: jnp.ndarray,
            last_done: jnp.ndarray,
            policy_params: Any,
            opp_params: Any,
            env_params: EnvParams,
            learner_teams: jnp.ndarray,
            rng_in: jnp.ndarray,
        ):
            env_params = env_params.replace(**_static_flags)
            init_carry_lrn = jnp.where((learner_teams == 0)[:, None], carry_t0, carry_t1)
            start_done = last_done

            if config.reset_pool:
                rng_in, k_pool = jax.random.split(rng_in)
                pool_obs, pool_st = batch_reset(jax.random.split(k_pool, config.num_envs), env_params)

            def _rollout_step(runner_carry, _):
                st, obs, c0, c1, l_done, r_key, pool_ptr = runner_carry
                r_key, k_a1, k_a2, k_stp, k_rst = jax.random.split(r_key, 5)

                cur_team = st.active_team
                is_lrn = (cur_team == learner_teams)
                cur_carry = jnp.where((cur_team == 0)[:, None], c0, c1)

                c0_r = jnp.where(l_done[:, None], jnp.zeros_like(c0), c0)
                c1_r = jnp.where(l_done[:, None], jnp.zeros_like(c1), c1)

                if config.rollout_net_compact and opp_kind != "self":
                    logits_lrn, val_lrn, next_c_lrn = _net_where_needed(policy_params, obs, cur_carry, l_done, is_lrn)
                else:
                    logits_lrn, val_lrn, next_c_lrn = network.apply(policy_params, obs, cur_carry, l_done)
                act_lrn = jax.random.categorical(k_a1, logits_lrn).astype(jnp.int32)
                logp_lrn, _ = masked_categorical_log_prob_and_entropy(logits_lrn, act_lrn, obs["action_mask"])

                if opp_kind == "self":
                    act = act_lrn
                    next_c_opp = next_c_lrn
                elif opp_kind == "greedy":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_greedy, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                elif opp_kind == "tactical":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_tactical, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                elif opp_kind == "openxcom_ai":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_openxcom, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                elif opp_kind == "brutal_ai":
                    opp_keys = jax.random.split(k_a2, config.num_envs)
                    act_opp = _bot_where_needed(batch_brutal, opp_keys, st, obs["action_mask"], env_params, ~is_lrn)
                    act = jnp.where(is_lrn, act_lrn, act_opp)
                    next_c_opp = cur_carry
                else:
                    if config.rollout_net_compact:
                        logits_opp, _, next_c_opp = _net_where_needed(opp_params, obs, cur_carry, l_done, ~is_lrn)
                    else:
                        logits_opp, _, next_c_opp = network.apply(opp_params, obs, cur_carry, l_done)
                    act_opp = jax.random.categorical(k_a2, logits_opp).astype(jnp.int32)
                    act = jnp.where(is_lrn, act_lrn, act_opp)

                next_active_c = jnp.where(is_lrn[:, None], next_c_lrn, next_c_opp)
                new_c0 = jnp.where((cur_team == 0)[:, None], next_active_c, c0_r)
                new_c1 = jnp.where((cur_team == 1)[:, None], next_active_c, c1_r)

                stp_keys = jax.random.split(k_stp, config.num_envs)
                if config.incremental_obs:
                    next_obs, next_st, rews_2, done, _ = batch_step_inc(stp_keys, st, obs, act, env_params)
                else:
                    next_obs, next_st, rews_2, done, _ = batch_step(stp_keys, st, act, env_params)

                r_lrn = jnp.where(learner_teams == 0, rews_2[:, 0], rews_2[:, 1])
                ep_m = batch_metrics(next_st.stats, next_st.winner, learner_teams, next_st.turn_count)

                rst_keys = jax.random.split(k_rst, config.num_envs)
                if config.reset_pool:
                    n_done = jnp.sum(done.astype(jnp.int32))
                    src = pool_ptr + jnp.cumsum(done.astype(jnp.int32)) - 1
                    overflow = pool_ptr + n_done > config.num_envs

                    def _from_pool(_):
                        src_c = jnp.clip(src, 0, config.num_envs - 1)
                        take = lambda x: x[src_c]
                        return jax.tree_util.tree_map(take, pool_obs), jax.tree_util.tree_map(take, pool_st)

                    rst_obs, rst_st = jax.lax.cond(
                        overflow, lambda _: batch_reset(rst_keys, env_params), _from_pool, None
                    )
                    pool_ptr = jnp.where(overflow, pool_ptr, pool_ptr + n_done)
                else:
                    rst_obs, rst_st = batch_reset(rst_keys, env_params)

                fin_st = jax.tree_util.tree_map(
                    lambda rs, ns: jnp.where(done.reshape((-1,) + (1,) * (ns.ndim - 1)), rs, ns),
                    rst_st,
                    next_st,
                )
                fin_obs = jax.tree_util.tree_map(
                    lambda ro, no: jnp.where(done.reshape((-1,) + (1,) * (no.ndim - 1)), ro, no),
                    rst_obs,
                    next_obs,
                )

                _store_dt = obs_store_dt if obs_store_dt is not None else jnp.float16
                obs_store = {
                    **obs,
                    "spatial": obs["spatial"].astype(_store_dt),
                    "priv_spatial": obs["priv_spatial"].astype(_store_dt),
                }
                transition = (obs_store, act_lrn, r_lrn, done, val_lrn, logp_lrn, is_lrn, ep_m)
                return (fin_st, fin_obs, new_c0, new_c1, done, r_key, pool_ptr), transition

            runner_out, traj = jax.lax.scan(
                _rollout_step,
                (env_states, last_obs, carry_t0, carry_t1, last_done, rng_in, jnp.int32(0)),
                None,
                length=config.num_steps,
                unroll=2,
            )
            env_states, last_obs, carry_t0, carry_t1, last_done, _, _ = runner_out
            obs_t, act_t, rew_t, done_t, val_t, logp_t, is_lrn_t, ep_metrics_t = traj

            last_lrn_carry = jnp.where((learner_teams == 0)[:, None], carry_t0, carry_t1)
            last_lrn_obs = jax.vmap(env.get_obs_for_team, in_axes=(0, None, 0))(env_states, env_params, learner_teams)
            _, last_val, _ = network.apply(policy_params, last_lrn_obs, last_lrn_carry, last_done)

            done_prev_t = jnp.concatenate([start_done[None, :], done_t[:-1]], axis=0)
            done_f = done_t.astype(jnp.float32)
            n_eps = jnp.maximum(jnp.sum(done_f), 1.0)
            agg_ep = {k: jnp.sum(v * done_f) / n_eps for k, v in ep_metrics_t.items()}
            agg_ep["episodes_completed"] = jnp.sum(done_f)

            if use_vtrace:
                aux_a, aux_b = rew_t, done_t
            else:
                aux_a, aux_b = _compute_masked_turn_gae(
                    rew_t, done_t, val_t, is_lrn_t, last_val, config.gamma, config.gae_lambda
                )

            buf = (obs_t, act_t, logp_t, val_t, aux_a, aux_b, last_val, done_prev_t, is_lrn_t, init_carry_lrn, agg_ep)
            return env_states, last_obs, carry_t0, carry_t1, last_done, buf

        @jax.jit(donate_argnums=(0,))
        def _ppo_update_fn(
            t_state: TrainState,
            buf: Tuple[Any, ...],
            magnet_params: Any,
            cur_ent_coef: jnp.ndarray,
            rng_in: jnp.ndarray,
        ):
            obs_t, act_t, logp_t, val_t, aux_a, aux_b, last_val, done_prev_t, is_lrn_t, init_carry_lrn, agg_ep = buf

            if use_vtrace:
                rew_t, done_t = aux_a, aux_b
                if recurrent_core:
                    def _cur_scan(c, xs):
                        ob, dn, il = xs
                        c_r = jnp.where(dn[:, None], jnp.zeros_like(c), c)
                        lg, _, nc = network.apply(t_state.params, ob, c_r, dn)
                        return jnp.where(il[:, None], nc, c_r), lg
                    _, cur_lg_t = jax.lax.scan(_cur_scan, init_carry_lrn, (obs_t, done_prev_t, is_lrn_t))
                else:
                    tbm = config.num_steps * config.num_envs
                    ob_flat = jax.tree_util.tree_map(lambda x: x.reshape((tbm,) + x.shape[2:]), obs_t)
                    lg_flat, _, _ = network.apply(
                        t_state.params, ob_flat,
                        jnp.zeros((tbm, init_carry_lrn.shape[-1]), init_carry_lrn.dtype),
                        done_prev_t.reshape(tbm),
                    )
                    cur_lg_t = lg_flat.reshape(config.num_steps, config.num_envs, -1)
                tbm = config.num_steps * config.num_envs
                cur_lp_flat, _ = masked_categorical_log_prob_and_entropy(
                    cur_lg_t.reshape(tbm, env.num_actions),
                    act_t.reshape(tbm),
                    obs_t["action_mask"].reshape(tbm, env.num_actions),
                )
                cur_lp_t = jax.lax.stop_gradient(cur_lp_flat.reshape(config.num_steps, config.num_envs))
                adv_t, ret_t = _compute_masked_turn_vtrace(
                    rew_t, done_t, val_t, is_lrn_t, logp_t, cur_lp_t, last_val,
                    config.gamma, config.gae_lambda, config.vtrace_clip,
                )
            else:
                adv_t, ret_t = aux_a, aux_b

            if use_mmd:
                def _mag_scan(c, xs):
                    ob, dn, il = xs
                    c_r = jnp.where(dn[:, None], jnp.zeros_like(c), c)
                    ml, _, nc = network.apply(magnet_params, ob, c_r, dn)
                    out_c = jnp.where(il[:, None], nc, c_r)
                    return out_c, ml
                if recurrent_core:
                    _, mag_logits_t = jax.lax.scan(_mag_scan, init_carry_lrn, (obs_t, done_prev_t, is_lrn_t))
                else:
                    tbm = config.num_steps * config.num_envs
                    ob_flat = jax.tree_util.tree_map(lambda x: x.reshape((tbm,) + x.shape[2:]), obs_t)
                    ml_flat, _, _ = network.apply(
                        magnet_params, ob_flat,
                        jnp.zeros((tbm, init_carry_lrn.shape[-1]), init_carry_lrn.dtype),
                        done_prev_t.reshape(tbm),
                    )
                    mag_logits_t = ml_flat.reshape(config.num_steps, config.num_envs, -1)
                mag_logits_t = jax.lax.stop_gradient(mag_logits_t)
            else:
                mag_logits_t = jnp.zeros((config.num_steps, config.num_envs, env.num_actions), dtype=jnp.float32)

            envs_per_mb = config.num_envs // config.num_minibatches

            def _update_epoch(epoch_carry, _):
                ts, ek = epoch_carry
                ek, k_perm = jax.random.split(ek)
                perm = jax.random.permutation(k_perm, config.num_envs)

                def _slice_env(arr):
                    if arr.ndim >= 2 and arr.shape[0] == config.num_steps and arr.shape[1] == config.num_envs:
                        shuf = jnp.take(arr, perm, axis=1)
                        return shuf.reshape(config.num_steps, config.num_minibatches, envs_per_mb, *arr.shape[2:]).swapaxes(0, 1)
                    else:
                        shuf = jnp.take(arr, perm, axis=0)
                        return shuf.reshape(config.num_minibatches, envs_per_mb, *arr.shape[1:])

                mb_obs = jax.tree_util.tree_map(_slice_env, obs_t)
                mb_act = _slice_env(act_t)
                mb_logp = _slice_env(logp_t)
                mb_val = _slice_env(val_t)
                mb_adv = _slice_env(adv_t)
                mb_ret = _slice_env(ret_t)
                mb_dp = _slice_env(done_prev_t)
                mb_il = _slice_env(is_lrn_t)
                mb_c0 = _slice_env(init_carry_lrn)
                mb_mag = _slice_env(mag_logits_t)

                def _update_mb(ts_in, mb):
                    ob, ac, old_lp, old_v, ad, rt, dp, il, c0, mg = mb

                    def _loss_fn(p):
                        tb = config.num_steps * envs_per_mb
                        if recurrent_core:
                            def _fwd_step(c, xs):
                                o_s, d_s, il_s = xs
                                c_r = jnp.where(d_s[:, None], jnp.zeros_like(c), c)
                                lg, vl, nc = network.apply(p, o_s, c_r, d_s)
                                out_c = jnp.where(il_s[:, None], nc, c_r)
                                return out_c, (lg, vl)
                            _, (lg_seq, v_seq) = jax.lax.scan(_fwd_step, c0, (ob, dp, il), unroll=4)
                        else:
                            ob_flat = jax.tree_util.tree_map(lambda x: x.reshape((tb,) + x.shape[2:]), ob)
                            lg_flat, v_flat, _ = network.apply(
                                p, ob_flat, jnp.zeros((tb, c0.shape[-1]), c0.dtype), dp.reshape(tb)
                            )
                            lg_seq, v_seq = lg_flat, v_flat

                        lg_f = lg_seq.reshape(tb, env.num_actions)
                        v_f = v_seq.reshape(tb)
                        ac_f = ac.reshape(tb)
                        mask_f = ob["action_mask"].reshape(tb, env.num_actions)
                        old_lp_f = old_lp.reshape(tb)
                        old_v_f = old_v.reshape(tb)
                        ad_f = ad.reshape(tb)
                        rt_f = rt.reshape(tb)
                        il_f = il.reshape(tb).astype(jnp.float32)
                        denom = jnp.maximum(jnp.sum(il_f), 1.0)

                        ad_mean = jnp.sum(ad_f * il_f) / denom
                        ad_var = jnp.sum(((ad_f - ad_mean) ** 2) * il_f) / denom
                        ad_norm = (ad_f - ad_mean) / jnp.sqrt(ad_var + 1e-8)

                        new_lp, ent = masked_categorical_log_prob_and_entropy(lg_f, ac_f, mask_f)
                        log_ratio = new_lp - old_lp_f
                        ratio = jnp.exp(log_ratio)

                        pg1 = -ad_norm * ratio
                        pg2 = -ad_norm * jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                        pg_loss = jnp.sum(jnp.maximum(pg1, pg2) * il_f) / denom

                        v_clipped = old_v_f + jnp.clip(v_f - old_v_f, -config.clip_eps, config.clip_eps)
                        vf1 = (v_f - rt_f) ** 2
                        vf2 = (v_clipped - rt_f) ** 2
                        vf_loss = 0.5 * jnp.sum(jnp.maximum(vf1, vf2) * il_f) / denom

                        ent_mean = jnp.sum(ent * il_f) / denom
                        approx_kl = jnp.sum(((ratio - 1.0) - log_ratio) * il_f) / denom
                        clip_frac = jnp.sum((jnp.abs(ratio - 1.0) > config.clip_eps).astype(jnp.float32) * il_f) / denom

                        if use_mmd:
                            mg_f = mg.reshape(tb, env.num_actions)
                            mmd_kl = jnp.sum(masked_kl_divergence(lg_f, mg_f, mask_f) * il_f) / denom
                        else:
                            mmd_kl = jnp.float32(0.0)

                        kl_w = config.kl_anchor_coef if (kl_anchor_params is not None and config.kl_anchor_coef > 0.0) else config.mmd_coef
                        total_loss = (
                            pg_loss
                            + config.vf_coef * vf_loss
                            - cur_ent_coef * ent_mean
                            + (kl_w * mmd_kl if use_mmd else 0.0)
                        )
                        return total_loss, (pg_loss, vf_loss, ent_mean, approx_kl, clip_frac, mmd_kl)

                    (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ts_in.params)
                    ts_out = ts_in.apply_gradients(grads=grads)
                    return ts_out, (loss, *aux)

                ts_fin, mb_logs = jax.lax.scan(
                    _update_mb,
                    ts,
                    (mb_obs, mb_act, mb_logp, mb_val, mb_adv, mb_ret, mb_dp, mb_il, mb_c0, mb_mag),
                )
                return (ts_fin, ek), mb_logs

            (t_state, _), epoch_logs = jax.lax.scan(
                _update_epoch, (t_state, rng_in), None, length=config.update_epochs
            )

            out_metrics = dict(agg_ep)
            out_metrics["pg_loss"] = jnp.mean(epoch_logs[1])
            out_metrics["vf_loss"] = jnp.mean(epoch_logs[2])
            out_metrics["entropy"] = jnp.mean(epoch_logs[3])
            out_metrics["approx_kl"] = jnp.mean(epoch_logs[4])
            out_metrics["clip_frac"] = jnp.mean(epoch_logs[5])
            out_metrics["mmd_kl"] = jnp.mean(epoch_logs[6])
            return t_state, out_metrics

        return _rollout_fn, _ppo_update_fn

    # Compile ONLY the function(s) actually used by config.mode!
    use_kl_anchor = (kl_anchor_params is not None) and (config.kl_anchor_coef > 0.0)
    mode_specs: Dict[str, List[Tuple[str, bool]]] = {
        "pve_greedy": [("greedy", use_kl_anchor)],
        "pve_tactical": [("tactical", use_kl_anchor)],
        "pve_openxcom": [("openxcom_ai", use_kl_anchor)],
        "pve_brutal": [("brutal_ai", use_kl_anchor)],
        "naive_sp": [("self", use_kl_anchor)],
        "mmd": [("self", True)],
        "exploiter": [("neural_opp", use_kl_anchor)],
        "pfsp": [("neural_opp", use_kl_anchor), ("openxcom_ai", use_kl_anchor)],
        "pfsp_brutal": [("neural_opp", use_kl_anchor), ("brutal_ai", use_kl_anchor)],
    }
    if config.mode not in mode_specs:
        raise ValueError(f"Unknown mode: {config.mode}")

    upd_fns: Dict[str, Any] = {}
    roll_fns: Dict[str, Any] = {}
    ppo_fns: Dict[str, Any] = {}
    for kind, mmd_flag in mode_specs[config.mode]:
        if config.overlap_rollout_update:
            roll_fns[kind], ppo_fns[kind] = make_rollout_and_update_fns(kind, use_mmd=mmd_flag)
        else:
            upd_fns[kind] = make_update_fn(kind, use_mmd=mmd_flag)

    # Optional multi-device placement for overlapped mode (actor on devices[0], learner on devices[1])
    devs = jax.devices()
    actor_dev = devs[0] if (config.overlap_rollout_update and config.overlap_multi_device and len(devs) >= 2) else None
    learner_dev = devs[1] if (config.overlap_rollout_update and config.overlap_multi_device and len(devs) >= 2) else None
    cross_dev = (actor_dev is not None) and (learner_dev is not None) and (actor_dev != learner_dev)

    def _put(tree: Any, dev: Optional[Any]) -> Any:
        return jax.device_put(tree, dev) if dev is not None else tree

    def _snap(params: Any, dev: Optional[Any]) -> Any:
        copied = jax.tree_util.tree_map(jnp.copy, params)
        return jax.device_put(copied, dev) if dev is not None else copied

    # Initialize parallel environments
    rng, k_rst = jax.random.split(rng)
    if fixed_pool is not None:
        if fixed_pool_t1 is not None:
            k_r0, k_r1 = jax.random.split(k_rst)
            _, st0, mid0 = jax.jit(lambda k: reset_batch_from_pool(fixed_pool, k, config.num_envs, return_map_ids=True))(k_r0)
            _, st1, mid1 = jax.jit(lambda k: reset_batch_from_pool(fixed_pool_t1, k, config.num_envs, return_map_ids=True))(k_r1)
            is_t0 = default_learner_teams == 0
            env_states = jax.tree_util.tree_map(
                lambda a, b_: jnp.where(is_t0.reshape((config.num_envs,) + (1,) * (a.ndim - 1)), a, b_),
                st0, st1,
            )
            env_map_ids = jnp.where(is_t0, mid0, mid1)
            last_obs = jax.jit(batch_get_obs)(env_states, base_params)
            del st0, st1
        else:
            last_obs, env_states, env_map_ids = jax.jit(
                lambda k: reset_batch_from_pool(fixed_pool, k, config.num_envs, return_map_ids=True)
            )(k_rst)
            if last_obs is None:
                last_obs = jax.jit(batch_get_obs)(env_states, base_params)
    else:
        last_obs, env_states = jax.jit(batch_reset)(jax.random.split(k_rst, config.num_envs), base_params)
        env_map_ids = jnp.zeros((config.num_envs,), dtype=jnp.int32)
    carry_t0 = network.init_carry(config.num_envs, config.hidden_dim)
    carry_t1 = network.init_carry(config.num_envs, config.hidden_dim)
    last_done = jnp.zeros((config.num_envs,), dtype=jnp.bool_)

    if learner_dev is not None:
        train_state = jax.device_put(train_state, learner_dev)
    if actor_dev is not None:
        env_states = jax.device_put(env_states, actor_dev)
        last_obs = jax.device_put(last_obs, actor_dev)
        carry_t0 = jax.device_put(carry_t0, actor_dev)
        carry_t1 = jax.device_put(carry_t1, actor_dev)
        last_done = jax.device_put(last_done, actor_dev)

    pfsp_pool: List[Any] = [jax.tree_util.tree_map(lambda x: x.copy(), train_state.params)]
    pfsp_wrs: List[float] = [0.5]
    if kl_anchor_params is not None:
        magnet_params = _put(jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), kl_anchor_params), learner_dev)
    else:
        magnet_params = _put(jax.tree_util.tree_map(lambda x: x.copy(), train_state.params), learner_dev)

    history: List[Dict[str, float]] = []
    pending_metrics: List[Tuple[int, float, int, float, float, Any]] = []
    cum_total_env_steps = 0.0
    t0 = time.time()
    py_rng = np.random.default_rng(config.seed)

    # Adaptive OpenXcom Difficulty Curriculum state
    curr_tier = int(np.clip(config.curriculum_start_tier, 0, len(DIFFICULTY_TIERS) - 1))
    max_tier = int(np.clip(config.curriculum_max_tier, 0, len(DIFFICULTY_TIERS) - 1))
    curr_wr_ema = 0.45
    curr_tier_updates = 0
    curr_ai_side = 0

    if verbose:
        curr_tag = f" CURR=ON(T{curr_tier}->T{max_tier})" if config.enable_difficulty_curriculum else ""
        ov_tag = (
            f" OVERLAP=ON({'thread' if config.overlap_use_thread else 'async'}"
            f"{',2dev' if cross_dev else ''}"
            f"{f',vt={config.vtrace_clip}' if config.vtrace_clip > 0 else ''})"
            if config.overlap_rollout_update
            else ""
        )
        print(
            f"=== START TRAIN [{config.mode}] | envs={config.num_envs} steps={config.num_steps} "
            f"updates={config.num_updates} FoW={base_params.enable_fow} RF={base_params.enable_reaction_fire} "
            f"GRU={config.use_gru}({config.memory_type}) AAC={config.use_asymmetric_critic}{curr_tag}{ov_tag} ===",
            flush=True,
        )

    def _select_step_ctx(upd_idx: int, policy_ref: Any):
        nonlocal curr_ai_side
        frac = (upd_idx - 1) / max(config.num_updates - 1, 1)
        alpha_cur = config.alpha_start + frac * (config.alpha_end - config.alpha_start)
        ent_cur = config.ent_coef + frac * (config.ent_coef_end - config.ent_coef)

        pfsp_idx = -1
        is_ai_opp = False
        if config.mode == "pve_greedy":
            opp_key, cur_opp, is_ai_opp = "greedy", policy_ref, True
        elif config.mode == "pve_tactical":
            opp_key, cur_opp, is_ai_opp = "tactical", policy_ref, True
        elif config.mode == "pve_openxcom":
            opp_key, cur_opp, is_ai_opp = "openxcom_ai", policy_ref, True
        elif config.mode == "pve_brutal":
            opp_key, cur_opp, is_ai_opp = "brutal_ai", policy_ref, True
        elif config.mode == "exploiter":
            assert frozen_opp_params is not None
            opp_key, cur_opp = "neural_opp", frozen_opp_params
        elif config.mode == "naive_sp":
            opp_key, cur_opp = "self", policy_ref
        elif config.mode == "mmd":
            opp_key, cur_opp = "self", policy_ref
        elif config.mode in ("pfsp", "pfsp_brutal"):
            if py_rng.random() < config.pfsp_heuristic_prob:
                opp_key = "brutal_ai" if config.mode == "pfsp_brutal" else "openxcom_ai"
                cur_opp, is_ai_opp = policy_ref, True
            else:
                wrs_arr = np.clip(np.array(pfsp_wrs, dtype=np.float64), 0.02, 0.98)
                weights = (1.0 - wrs_arr) ** config.pfsp_p
                weights /= np.sum(weights)
                pfsp_idx = int(py_rng.choice(len(pfsp_pool), p=weights))
                opp_key, cur_opp = "neural_opp", pfsp_pool[pfsp_idx]
        else:
            raise ValueError(f"Unknown mode: {config.mode}")

        active_tier = curr_tier
        if (
            config.enable_difficulty_curriculum
            and is_ai_opp
            and curr_tier > 3
            and py_rng.random() < config.curriculum_mix_standard_prob
        ):
            active_tier = 3
        _, tier_hp, tier_stat, tier_agg = DIFFICULTY_TIERS[active_tier]
        if config.enable_difficulty_curriculum and is_ai_opp:
            if base_params.asymmetric_mode and (not config.train_both_sides):
                cur_lrn_teams = all_team0
                cur_env_params = base_params.replace(
                    alpha_shaping=float(alpha_cur),
                    team0_hp_mult=1.0,
                    team0_stat_mult=1.0,
                    team1_hp_mult=float(tier_hp),
                    team1_stat_mult=float(tier_stat),
                    enemy_aggression=int(tier_agg),
                )
            else:
                curr_ai_side = 1 - curr_ai_side
                if curr_ai_side == 0:
                    cur_lrn_teams = all_team0
                    cur_env_params = base_params.replace(
                        alpha_shaping=float(alpha_cur),
                        team0_hp_mult=1.0,
                        team0_stat_mult=1.0,
                        team1_hp_mult=float(tier_hp),
                        team1_stat_mult=float(tier_stat),
                        enemy_aggression=int(tier_agg),
                    )
                else:
                    cur_lrn_teams = all_team1
                    cur_env_params = base_params.replace(
                        alpha_shaping=float(alpha_cur),
                        team0_hp_mult=float(tier_hp),
                        team0_stat_mult=float(tier_stat),
                        team1_hp_mult=1.0,
                        team1_stat_mult=1.0,
                        enemy_aggression=int(tier_agg),
                    )
        else:
            cur_lrn_teams = default_learner_teams
            cur_env_params = base_params.replace(alpha_shaping=float(alpha_cur))

        return (
            alpha_cur, ent_cur, opp_key, cur_opp, is_ai_opp, pfsp_idx,
            cur_lrn_teams, cur_env_params, curr_tier, tier_hp, tier_stat,
        )

    def _sync_and_log(upd: int, is_ai_opp: bool, pfsp_idx: int):
        nonlocal curr_tier, curr_wr_ema, curr_tier_updates, cum_total_env_steps
        need_sync = (
            (upd == 1)
            or (upd % config.log_interval == 0)
            or (upd == config.num_updates)
            or (config.mode in ("pfsp", "pfsp_brutal"))
            or (config.enable_difficulty_curriculum and is_ai_opp)
        )
        if not need_sync:
            return
        fetched = jax.device_get([pm[5] for pm in pending_metrics])
        elapsed = time.time() - t0
        for (u_i, a_i, t_i, hp_i, st_i, _), m_raw in zip(pending_metrics, fetched):
            m_np = {k: float(v) for k, v in m_raw.items()}
            tick_steps = config.num_envs * config.num_steps
            upd_env_steps = float(m_np.get("total_env_steps_upd", tick_steps))
            cum_total_env_steps += upd_env_steps
            total_env_steps = u_i * tick_steps
            m_np["update"] = float(u_i)
            m_np["env_steps"] = float(total_env_steps)
            m_np["total_env_steps"] = float(cum_total_env_steps)
            m_np["sps"] = float(total_env_steps / max(elapsed, 1e-6))
            m_np["total_sps"] = float(cum_total_env_steps / max(elapsed, 1e-6))
            m_np["elapsed_s"] = float(elapsed)
            m_np["alpha_shaping"] = float(a_i)
            m_np["curr_tier"] = float(t_i)
            m_np["curr_opp_hp"] = float(hp_i)
            m_np["curr_opp_stat"] = float(st_i)
            history.append(m_np)
        pending_metrics.clear()
        m_last = history[-1]

        if config.enable_difficulty_curriculum and is_ai_opp and m_last["episodes_completed"] > 0:
            curr_wr_ema = 0.65 * curr_wr_ema + 0.35 * m_last["win"]
            curr_tier_updates += 1
            if curr_tier_updates >= config.curriculum_min_updates:
                if curr_wr_ema >= config.curriculum_promote_wr and curr_tier < max_tier:
                    curr_tier += 1
                    curr_tier_updates = 0
                    curr_wr_ema = 0.45
                    tl, thp, tst, tagg = DIFFICULTY_TIERS[curr_tier]
                    if verbose:
                        print(
                            f"  [CURRICULUM PROMOTE @ upd={upd}] -> Tier {curr_tier} {tl} "
                            f"(OppHP={thp:.2f}x OppStat={tst:.2f}x Agg={tagg})",
                            flush=True,
                        )
                elif curr_wr_ema < config.curriculum_demote_wr and curr_tier > 0:
                    curr_tier -= 1
                    curr_tier_updates = 0
                    curr_wr_ema = 0.45
                    tl, thp, tst, tagg = DIFFICULTY_TIERS[curr_tier]
                    if verbose:
                        print(
                            f"  [CURRICULUM STEP-BACK @ upd={upd}] -> Tier {curr_tier} {tl} "
                            f"(OppHP={thp:.2f}x OppStat={tst:.2f}x Agg={tagg})",
                            flush=True,
                        )

        if config.mode in ("pfsp", "pfsp_brutal"):
            if pfsp_idx >= 0 and m_last["episodes_completed"] > 0:
                pfsp_wrs[pfsp_idx] = 0.7 * pfsp_wrs[pfsp_idx] + 0.3 * m_last["win"]
            if upd % config.pfsp_snapshot_interval == 0:
                pfsp_pool.append(jax.tree_util.tree_map(lambda x: x.copy(), train_state.params))
                pfsp_wrs.append(0.5)
                if len(pfsp_pool) > config.pfsp_max_pool:
                    pfsp_pool.pop(1)
                    pfsp_wrs.pop(1)

        if verbose and (upd == 1 or upd % config.log_interval == 0 or upd == config.num_updates):
            total_env_steps = upd * config.num_envs * config.num_steps
            t_str = f" T{curr_tier}({DIFFICULTY_TIERS[curr_tier][1]:.2f}x)" if config.enable_difficulty_curriculum else ""
            print(
                f"[{config.mode:12s}] upd={upd:4d}/{config.num_updates} steps={total_env_steps:8d} "
                f"sps={m_last['sps']:7.0f}{t_str} | WR={m_last['win']:.2f} DR={m_last['draw']:.2f} eps={m_last['episodes_completed']:4.0f} "
                f"turns={m_last['turns']:4.1f} | mv={m_last['tiles_moved']:4.1f} k={m_last['kills']:.2f} hit={m_last['hit_rate']:.2f} "
                f"cov={m_last['cover_end_pct']:.2f} knl={m_last['kneel_pct']:.2f} "
                f"flk={m_last['flank_pct']:.2f} tuR={m_last['tu_reserved_pct']:.2f} "
                f"RFk={m_last['reaction_kills']:.2f} ent={m_last['entropy']:.2f} kl={m_last['mmd_kl']:.3f}",
                flush=True,
            )

    if not config.overlap_rollout_update:
        for upd in range(1, config.num_updates + 1):
            if config.mode == "mmd" and upd % config.magnet_update_interval == 0:
                magnet_params = jax.tree_util.tree_map(lambda x: x.copy(), train_state.params)
            (
                alpha_cur, ent_cur, opp_key, cur_opp, is_ai_opp, pfsp_idx,
                cur_lrn_teams, cur_env_params, tier_cur, tier_hp, tier_stat,
            ) = _select_step_ctx(upd, train_state.params)
            rng, k_upd = jax.random.split(rng)
            train_state, env_states, last_obs, carry_t0, carry_t1, last_done, env_map_ids, rng, metrics = upd_fns[opp_key](
                train_state,
                env_states,
                last_obs,
                carry_t0,
                carry_t1,
                last_done,
                env_map_ids,
                cur_opp,
                magnet_params,
                cur_env_params,
                jnp.float32(ent_cur),
                cur_lrn_teams,
                k_upd,
            )
            pending_metrics.append((upd, alpha_cur, tier_cur, tier_hp, tier_stat, metrics))
            _sync_and_log(upd, is_ai_opp, pfsp_idx)
    elif config.num_updates > 0:
        # R4.1 Async double-buffered overlap: rollout k+1 runs on snap_{k-1} while PPO update k
        # trains on buf_{k-1} (strictly 1-step bounded policy lag, zero buffer aliasing).
        snap_params = _snap(train_state.params, actor_dev)
        ctx_cur = _select_step_ctx(1, snap_params)

        if config.overlap_use_thread:
            param_q: queue.Queue = queue.Queue(maxsize=2)
            batch_q: queue.Queue = queue.Queue(maxsize=2)
            actor_state: Dict[str, Any] = {
                "env_states": env_states, "last_obs": last_obs,
                "carry_t0": carry_t0, "carry_t1": carry_t1, "last_done": last_done,
                "error": None,
            }

            def _actor_worker():
                e_st = actor_state["env_states"]
                l_obs = actor_state["last_obs"]
                c0 = actor_state["carry_t0"]
                c1 = actor_state["carry_t1"]
                l_dn = actor_state["last_done"]
                try:
                    while True:
                        job = param_q.get()
                        if job is None:
                            break
                        opp_key_j, p_snap_j, opp_p_j, env_p_j, lrn_t_j, k_roll_j = job
                        e_st, l_obs, c0, c1, l_dn, buf = roll_fns[opp_key_j](
                            e_st, l_obs, c0, c1, l_dn, p_snap_j, opp_p_j, env_p_j, lrn_t_j, k_roll_j,
                        )
                        if cross_dev:
                            buf = jax.device_put(buf, learner_dev)
                        batch_q.put((buf, None))
                except BaseException as exc:
                    actor_state["error"] = exc
                    batch_q.put((None, exc))
                finally:
                    actor_state["env_states"] = e_st
                    actor_state["last_obs"] = l_obs
                    actor_state["carry_t0"] = c0
                    actor_state["carry_t1"] = c1
                    actor_state["last_done"] = l_dn

            actor_thread = threading.Thread(target=_actor_worker, name="ppo-actor", daemon=True)
            actor_thread.start()
            try:
                # Prime double buffer with rollout 1
                rng, k_roll0 = jax.random.split(rng)
                param_q.put((
                    ctx_cur[2], snap_params, _put(ctx_cur[3], actor_dev),
                    ctx_cur[7], _put(ctx_cur[6], actor_dev), _put(k_roll0, actor_dev),
                ))

                for upd in range(1, config.num_updates + 1):
                    buf, err = batch_q.get()
                    if err is not None:
                        raise err

                    if config.mode == "mmd" and upd % config.magnet_update_interval == 0:
                        magnet_params = _put(jax.tree_util.tree_map(lambda x: x.copy(), train_state.params), learner_dev)

                    # Enqueue next rollout BEFORE PPO update so actor thread dispatches concurrently
                    ctx_next = None
                    if upd < config.num_updates:
                        ctx_next = _select_step_ctx(upd + 1, snap_params)
                        rng, k_roll_next = jax.random.split(rng)
                        param_q.put((
                            ctx_next[2], snap_params, _put(ctx_next[3], actor_dev),
                            ctx_next[7], _put(ctx_next[6], actor_dev), _put(k_roll_next, actor_dev),
                        ))

                    rng, k_ppo = jax.random.split(rng)
                    train_state, metrics = ppo_fns[ctx_cur[2]](
                        train_state,
                        buf,
                        magnet_params,
                        _put(jnp.float32(ctx_cur[1]), learner_dev),
                        _put(k_ppo, learner_dev),
                    )
                    del buf
                    if upd < config.num_updates:
                        snap_params = _snap(train_state.params, actor_dev)

                    pending_metrics.append((upd, ctx_cur[0], ctx_cur[8], ctx_cur[9], ctx_cur[10], metrics))
                    _sync_and_log(upd, ctx_cur[4], ctx_cur[5])
                    if ctx_next is not None:
                        ctx_cur = ctx_next
            finally:
                param_q.put(None)
                actor_thread.join(timeout=30.0)
            if actor_state["error"] is not None:
                raise actor_state["error"]
        else:
            # Main-thread double-buffered async dispatch (bit-identical RNG order to threaded mode)
            rng, k_roll0 = jax.random.split(rng)
            env_states, last_obs, carry_t0, carry_t1, last_done, pending_buf = roll_fns[ctx_cur[2]](
                env_states, last_obs, carry_t0, carry_t1, last_done,
                snap_params, _put(ctx_cur[3], actor_dev), ctx_cur[7],
                _put(ctx_cur[6], actor_dev), _put(k_roll0, actor_dev),
            )
            for upd in range(1, config.num_updates + 1):
                buf = jax.device_put(pending_buf, learner_dev) if cross_dev else pending_buf
                pending_buf = None

                if config.mode == "mmd" and upd % config.magnet_update_interval == 0:
                    magnet_params = _put(jax.tree_util.tree_map(lambda x: x.copy(), train_state.params), learner_dev)

                ctx_next = None
                k_roll_next = None
                if upd < config.num_updates:
                    ctx_next = _select_step_ctx(upd + 1, snap_params)
                    rng, k_roll_next = jax.random.split(rng)

                rng, k_ppo = jax.random.split(rng)
                train_state, metrics = ppo_fns[ctx_cur[2]](
                    train_state,
                    buf,
                    magnet_params,
                    _put(jnp.float32(ctx_cur[1]), learner_dev),
                    _put(k_ppo, learner_dev),
                )
                del buf

                if upd < config.num_updates:
                    env_states, last_obs, carry_t0, carry_t1, last_done, pending_buf = roll_fns[ctx_next[2]](
                        env_states, last_obs, carry_t0, carry_t1, last_done,
                        snap_params, _put(ctx_next[3], actor_dev), ctx_next[7],
                        _put(ctx_next[6], actor_dev), _put(k_roll_next, actor_dev),
                    )
                    snap_params = _snap(train_state.params, actor_dev)

                pending_metrics.append((upd, ctx_cur[0], ctx_cur[8], ctx_cur[9], ctx_cur[10], metrics))
                _sync_and_log(upd, ctx_cur[4], ctx_cur[5])
                if ctx_next is not None:
                    ctx_cur = ctx_next

    return {
        "params": train_state.params,
        "history": history,
        "config": config,
    }
