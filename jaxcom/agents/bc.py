"""GPU-Native Behavioral Cloning + DAgger Pre-Trainer from BrutalAI_OXCE v2 (AlphaStar SL -> RL Stage 1).

Generates exact (pure symbolic obs, BrutalAI_OXCE v2 expert action) trajectories on-the-fly
inside a single JIT-compiled jax.lax.scan across parallel GPU environments — zero disk datasets,
100% FoW-legal pure symbolic observations ((H, W, 19) + (2N, 32)), and calibrated Asymmetric
Critic bootstrapping so Stage 2 Masked PPO + PFSP launches cleanly at ~BrutalAI skill!
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from jaxcom.agents.networks import (
    TacticalActorCritic,
    _resolve_obs_store_dtype,
    _base_memory_type,
    masked_categorical_log_prob_and_entropy,
)
from jaxcom.agents.ppo import _compute_masked_turn_gae
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.env import JaxComEnv
from jaxcom.state import EnvParams


@dataclass
class BCConfig:
    num_envs: int = 64
    num_steps: int = 64
    num_updates: int = 160
    update_epochs: int = 3
    num_minibatches: int = 4
    lr: float = 5e-4
    gamma: float = 0.997
    gae_lambda: float = 0.97
    vf_coef: float = 0.25
    ent_coef: float = 0.004
    max_grad_norm: float = 1.0
    hidden_dim: int = 256
    use_gru: bool = True
    memory_type: str = "gru"
    use_asymmetric_critic: bool = True
    use_mixed_precision: bool = True
    compute_dtype: str = "auto"
    obs_store_dtype: str = "fp16"
    arch_version: str = "v1"
    train_both_sides: bool = False       # If True, half envs learn Team 0 (X-COM) & half learn Team 1 (Aliens)!
    bc_all_ticks: bool = False           # If True, train actor BC CE on BOTH Team 0 and Team 1 ticks (2x free labels!)
    unroll_steps: int = 2                # Scan unroll factor in BC backprop (1 for large-batch VRAM safety)
    compile_lock_path: Optional[str] = None
    # DAgger schedule: 0.0 pure teacher forcing for first half -> ramps up to dagger_end_prob student actions!
    dagger_start_frac: float = 0.50
    dagger_end_prob: float = 0.35
    log_interval: int = 20
    seed: int = 1500
    deadline_ts: Optional[float] = None
    # Auto-reset from a per-update map pool (see PPOConfig.reset_pool); False = original per-tick batch_reset.
    reset_pool: bool = True
    # Auto-skip forced end-turn steps inside env.step_skip_forced (R3.7). False = original behaviour.
    skip_forced_steps: bool = False
    skip_forced_max_skips: int = 2
    # R5.9 memory & learning optimizations:
    obs_fp16: bool = True                # Store spatial & priv_spatial obs in fp16 inside rollout buffer (2x lower VRAM)
    stored_carry: bool = True            # Feed rollout GRU carry instead of zero carry on non-recurrent update path
    rollout_net_compact: bool = False    # When bc_all_ticks=False, run student net only on learner-active envs (5/8 sub-batch)


def pretrain_bc_from_brutal(
    env: JaxComEnv,
    params: EnvParams,
    config: BCConfig,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Pre-train TacticalActorCritic (actor + asymmetric critic) via GPU-native DAgger BC from BrutalAI_OXCE v2."""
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
    obs_store_dt = _resolve_obs_store_dtype(config.use_mixed_precision, config.compute_dtype, config.obs_store_dtype)

    rng, k_rst, k_init = jax.random.split(rng, 3)
    dummy_obs, _ = env.reset(k_rst, params)
    dummy_obs_b = jax.tree_util.tree_map(lambda x: x[None, ...], dummy_obs)
    dummy_carry = network.init_carry(1, config.hidden_dim)
    dummy_done = jnp.zeros((1,), dtype=jnp.bool_)
    init_params = network.init(k_init, dummy_obs_b, dummy_carry, dummy_done)

    total_grad_steps = config.num_updates * config.update_epochs * config.num_minibatches
    lr_sched = optax.cosine_decay_schedule(config.lr, total_grad_steps, alpha=0.15)
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adamw(lr_sched, weight_decay=1e-4, eps=1e-5),
    )
    train_state = TrainState.create(apply_fn=network.apply, params=init_params, tx=tx)

    # Only "gru"/"retnet" cores read the carry (networks.py); others are carry-independent pass-throughs.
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
    _brutal_has_mask = "action_mask" in inspect.signature(brutal_ai_action).parameters
    if _brutal_has_mask:
        batch_brutal = jax.vmap(lambda k, s, m, p: brutal_ai_action(env, k, s, p, action_mask=m), in_axes=(0, 0, 0, None))
    else:
        batch_brutal = jax.vmap(lambda k, s, _m, p: brutal_ai_action(env, k, s, p), in_axes=(0, 0, 0, None))

    _static_flags = {
        f: getattr(params, f)
        for f in params.__dataclass_fields__
        if f.startswith("enable_")
    }
    params_static = params.replace(**_static_flags)

    def _net_where_needed(prm, obs, carry, dn, need):
        n = config.num_envs
        k = max(1, min(n, (5 * n + 7) // 8))
        if k >= n:
            return network.apply(prm, obs, carry, dn)

        def _compact(_):
            idx = jnp.nonzero(need, size=k, fill_value=n)[0]
            idx_c = jnp.minimum(idx, n - 1)
            obs_k = jax.tree_util.tree_map(lambda x: x[idx_c], obs)
            lg_k, v_k, c_k = network.apply(prm, obs_k, carry[idx_c], dn[idx_c])
            lg = jnp.zeros((n,) + lg_k.shape[1:], lg_k.dtype).at[idx].set(lg_k, mode="drop")
            lg = jnp.where(need[:, None], lg, jnp.where(obs["action_mask"], 0.0, jnp.float32(-1e9)).astype(lg.dtype))
            v = jnp.zeros((n,), v_k.dtype).at[idx].set(v_k, mode="drop")
            c = carry.at[idx].set(c_k, mode="drop")
            return lg, v, c

        return jax.lax.cond(
            jnp.sum(need.astype(jnp.int32)) <= k,
            _compact,
            lambda _: network.apply(prm, obs, carry, dn),
            None,
        )

    # Assign each parallel env a fixed learner team so carries & rewards NEVER mix across factions!
    train_both = bool(config.train_both_sides) or (not bool(params.asymmetric_mode))
    if train_both:
        learner_teams = jnp.concatenate([
            jnp.zeros((config.num_envs // 2,), dtype=jnp.int32),
            jnp.ones((config.num_envs - config.num_envs // 2,), dtype=jnp.int32),
        ])
    else:
        learner_teams = jnp.zeros((config.num_envs,), dtype=jnp.int32)
    env_indices = jnp.arange(config.num_envs, dtype=jnp.int32)

    # Donate train state / env buffers / carries (all are replaced by the outputs every update).
    @jax.jit(donate_argnums=(0, 1, 2, 3, 4, 5))
    def _bc_update_step(
        t_state: TrainState,
        env_st,
        env_obs,
        carry_t0: jnp.ndarray,
        carry_t1: jnp.ndarray,
        last_done: jnp.ndarray,
        student_prob: jnp.ndarray,
        rng_in: jnp.ndarray,
    ):
        init_carry_lrn = jnp.where((learner_teams == 0)[:, None], carry_t0, carry_t1)
        init_c0 = carry_t0
        init_c1 = carry_t1
        p_run = params_static

        if config.reset_pool:
            rng_in, k_pool = jax.random.split(rng_in)
            pool_obs, pool_st = batch_reset(jax.random.split(k_pool, config.num_envs), p_run)

        def _rollout_step(runner_carry, _):
            st, obs, c0, c1, l_done, r_key, pool_ptr = runner_carry
            r_key, k_exp, k_stu, k_mix, k_stp, k_rst = jax.random.split(r_key, 6)

            cur_team = st.active_team
            is_lrn = (cur_team == learner_teams)
            c0_r = jnp.where(l_done[:, None], jnp.zeros_like(c0), c0)
            c1_r = jnp.where(l_done[:, None], jnp.zeros_like(c1), c1)
            cur_carry = jnp.where((cur_team == 0)[:, None], c0_r, c1_r)

            # Student forward pass (compacted to learner-active envs when bc_all_ticks=False & rollout_net_compact=True)
            if config.rollout_net_compact and (not config.bc_all_ticks):
                logits_stu, val_stu, next_c_stu = _net_where_needed(t_state.params, obs, cur_carry, l_done, is_lrn)
            else:
                logits_stu, val_stu, next_c_stu = network.apply(t_state.params, obs, cur_carry, l_done)
            act_stu = jax.random.categorical(k_stu, logits_stu).astype(jnp.int32)

            # Expert BrutalAI_OXCE v2 label for EVERY tick (100% FoW-legal! Reuses obs["action_mask"])
            exp_keys = jax.random.split(k_exp, config.num_envs)
            act_exp = batch_brutal(exp_keys, st, obs["action_mask"], p_run)

            # DAgger action selection: follow expert or student on learner turns, expert on opp turns!
            use_stu = is_lrn & (jax.random.uniform(k_mix, (config.num_envs,)) < student_prob)
            act_exec = jnp.where(use_stu, act_stu, act_exp)

            new_c0 = jnp.where((cur_team == 0)[:, None], next_c_stu, c0_r)
            new_c1 = jnp.where((cur_team == 1)[:, None], next_c_stu, c1_r)

            stp_keys = jax.random.split(k_stp, config.num_envs)
            next_obs, next_st, rew_both, done, _ = batch_step(stp_keys, st, act_exec, p_run)

            # Learner reward strictly from each env's assigned learner_team (0=XCOM, 1=Aliens)
            rew_lrn = rew_both[env_indices, learner_teams]

            # Auto-reset finished environments
            rst_keys = jax.random.split(k_rst, config.num_envs)
            if config.reset_pool:
                # Finished env j (in env order) takes pool entry pool_ptr + rank_j; per-tick fresh resets only if
                # the pool would run out.
                n_done = jnp.sum(done.astype(jnp.int32))
                src = pool_ptr + jnp.cumsum(done.astype(jnp.int32)) - 1
                overflow = pool_ptr + n_done > config.num_envs

                def _from_pool(_):
                    src_c = jnp.clip(src, 0, config.num_envs - 1)
                    take = lambda x: x[src_c]
                    return jax.tree_util.tree_map(take, pool_obs), jax.tree_util.tree_map(take, pool_st)

                rst_obs, rst_st = jax.lax.cond(overflow, lambda _: batch_reset(rst_keys, p_run), _from_pool, None)
                pool_ptr = jnp.where(overflow, pool_ptr, pool_ptr + n_done)
            else:
                rst_obs, rst_st = batch_reset(rst_keys, p_run)
            final_obs = jax.tree_util.tree_map(
                lambda r, n: jnp.where(done.reshape((config.num_envs,) + (1,) * (r.ndim - 1)), r, n),
                rst_obs,
                next_obs,
            )
            final_st = jax.tree_util.tree_map(
                lambda r, n: jnp.where(done.reshape((config.num_envs,) + (1,) * (r.ndim - 1)), r, n),
                rst_st,
                next_st,
            )

            if config.obs_fp16:
                # premerge: R5.9 obs_fp16 switch kept; dtype from R4.2 obs_store_dtype (auto/bf16/fp16/fp32)
                obs_store = {
                    **obs,
                    "spatial": obs["spatial"].astype(obs_store_dt),
                    "priv_spatial": obs["priv_spatial"].astype(obs_store_dt),
                }
            else:
                obs_store = obs
            transition = {
                "obs": obs_store,
                "act_exp": act_exp,
                "val": val_stu,
                "rew": rew_lrn,
                "done": done,
                "prev_done": l_done,
                "is_lrn": is_lrn,
                "cur_team": cur_team,
            }
            if config.stored_carry and (not recurrent_core):
                transition["carry"] = cur_carry
            return (final_st, final_obs, new_c0, new_c1, done, r_key, pool_ptr), transition

        (final_st, final_obs, final_c0, final_c1, final_done, rng_mid, _), traj = jax.lax.scan(
            _rollout_step,
            (env_st, env_obs, carry_t0, carry_t1, last_done, rng_in, jnp.int32(0)),
            None,
            length=config.num_steps,
        )

        # Compute GAE value targets to calibrate Asymmetric Critic right alongside BC actor!
        final_lrn_carry = jnp.where((learner_teams == 0)[:, None], final_c0, final_c1)
        final_lrn_obs = jax.vmap(env.get_obs_for_team, in_axes=(0, None, 0))(final_st, p_run, learner_teams)
        _, last_val, _ = network.apply(t_state.params, final_lrn_obs, final_lrn_carry, final_done)
        _, returns = _compute_masked_turn_gae(
            traj["rew"],
            traj["done"],
            traj["val"],
            traj["is_lrn"],
            last_val,
            config.gamma,
            config.gae_lambda,
        )

        # Minibatch supervised BC + Critic calibration epochs
        batch_size = config.num_envs
        mb_size = batch_size // config.num_minibatches

        def _epoch_step(carry_ep, _):
            ts, r_ep = carry_ep
            r_ep, k_perm = jax.random.split(r_ep)
            perm = jax.random.permutation(k_perm, batch_size)

            def _mb_step(ts_in, mb_idx):
                idx = jax.lax.dynamic_slice(perm, (mb_idx * mb_size,), (mb_size,))
                mb_obs = jax.tree_util.tree_map(lambda x: x[:, idx], traj["obs"])
                mb_exp = traj["act_exp"][:, idx]
                mb_ret = returns[:, idx]
                mb_pdone = traj["prev_done"][:, idx]
                mb_lrn = traj["is_lrn"][:, idx].astype(jnp.float32)
                mb_ct = traj["cur_team"][:, idx]
                mb_c0 = init_carry_lrn[idx]
                mb_c0_t0 = init_c0[idx]
                mb_c0_t1 = init_c1[idx]
                mb_stored_c = traj["carry"][:, idx] if (config.stored_carry and (not recurrent_core)) else None

                def _loss_fn(p):
                    tb = config.num_steps * mb_size
                    if recurrent_core:
                        if config.bc_all_ticks:
                            def _step_net_both(cs, inputs):
                                c0, c1 = cs
                                ob, pd, ct = inputs
                                c0_r = jnp.where(pd[:, None], jnp.zeros_like(c0), c0)
                                c1_r = jnp.where(pd[:, None], jnp.zeros_like(c1), c1)
                                cur_c = jnp.where((ct == 0)[:, None], c0_r, c1_r)
                                lg, vl, nc = network.apply(p, ob, cur_c, pd)
                                new_c0 = jnp.where((ct == 0)[:, None], nc, c0_r)
                                new_c1 = jnp.where((ct == 1)[:, None], nc, c1_r)
                                return (new_c0, new_c1), (lg, vl)
                            _, (lg_seq, vl_seq) = jax.lax.scan(
                                _step_net_both, (mb_c0_t0, mb_c0_t1), (mb_obs, mb_pdone, mb_ct),
                                unroll=config.unroll_steps,
                            )
                        else:
                            def _step_net(c, inputs):
                                ob, pd, il_s = inputs
                                c_r = jnp.where(pd[:, None], jnp.zeros_like(c), c)
                                lg, vl, nc = network.apply(p, ob, c_r, pd)
                                out_c = jnp.where(il_s[:, None], nc, c_r)
                                return out_c, (lg, vl)
                            _, (lg_seq, vl_seq) = jax.lax.scan(
                                _step_net, mb_c0, (mb_obs, mb_pdone, mb_lrn > 0.5),
                                unroll=config.unroll_steps,
                            )
                    else:
                        # Non-recurrent update path: one batched forward over all T*M samples.
                        # stored_carry=True feeds the real rollout GRU carry (fixes carry-blind BC!).
                        ob_flat = jax.tree_util.tree_map(lambda x: x.reshape((tb,) + x.shape[2:]), mb_obs)
                        c_in = (
                            mb_stored_c.reshape((tb, mb_c0.shape[-1]))
                            if mb_stored_c is not None
                            else jnp.zeros((tb, mb_c0.shape[-1]), mb_c0.dtype)
                        )
                        lg_seq, vl_seq, _ = network.apply(p, ob_flat, c_in, mb_pdone.reshape(tb))
                    lg_f = lg_seq.reshape(tb, env.num_actions)
                    vl_f = vl_seq.reshape(tb)
                    exp_f = mb_exp.reshape(tb)
                    ret_f = mb_ret.reshape(tb)
                    mask_f = mb_obs["action_mask"].reshape(tb, env.num_actions)
                    lrn_f = mb_lrn.reshape(tb)
                    bc_w = jnp.ones_like(lrn_f) if config.bc_all_ticks else lrn_f

                    logp_exp, ent = masked_categorical_log_prob_and_entropy(lg_f, exp_f, mask_f)
                    bc_w_sum = jnp.maximum(jnp.sum(bc_w), 1.0)
                    vf_w_sum = jnp.maximum(jnp.sum(lrn_f), 1.0)
                    bc_loss = -jnp.sum(logp_exp * bc_w) / bc_w_sum
                    ent_mean = jnp.sum(ent * bc_w) / bc_w_sum
                    # Huber critic loss prevents terminal +/-25 return spikes from swamping BC actor gradients!
                    vf_err = optax.huber_loss(vl_f, ret_f, delta=5.0)
                    vf_loss = jnp.sum(vf_err * lrn_f) / vf_w_sum
                    top1 = jnp.sum((jnp.argmax(lg_f, axis=-1) == exp_f).astype(jnp.float32) * bc_w) / bc_w_sum
                    loss = bc_loss + config.vf_coef * vf_loss - config.ent_coef * ent_mean
                    return loss, (bc_loss, vf_loss, ent_mean, top1)

                (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ts_in.params)
                ts_out = ts_in.apply_gradients(grads=grads)
                return ts_out, aux

            ts_new, auxs = jax.lax.scan(_mb_step, ts, jnp.arange(config.num_minibatches))
            return (ts_new, r_ep), jax.tree_util.tree_map(jnp.mean, auxs)

        (t_state_new, rng_out), ep_auxs = jax.lax.scan(
            _epoch_step, (t_state, rng_mid), None, length=config.update_epochs
        )
        bc_l, vf_l, ent_m, top1_m = jax.tree_util.tree_map(jnp.mean, ep_auxs)
        metrics = {
            "bc_loss": bc_l,
            "vf_loss": vf_l,
            "entropy": ent_m,
            "top1_acc": top1_m,
        }
        return t_state_new, final_st, final_obs, final_c0, final_c1, final_done, metrics, rng_out

    rng, k_env = jax.random.split(rng)
    env_obs, env_st = jax.jit(batch_reset)(jax.random.split(k_env, config.num_envs), params_static)
    env_obs, env_st = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), (env_obs, env_st))
    carry_t0 = network.init_carry(config.num_envs, config.hidden_dim)
    carry_t1 = network.init_carry(config.num_envs, config.hidden_dim)
    last_done = jnp.zeros((config.num_envs,), dtype=jnp.bool_)

    history: List[Dict[str, float]] = []
    t0 = time.time()
    if verbose:
        print(
            f"=== START DAgger BC PRE-TRAIN from BrutalAI_OXCE v2 | envs={config.num_envs} "
            f"steps={config.num_steps} updates={config.num_updates} mem={config.memory_type} h={config.hidden_dim} ===",
            flush=True,
        )

    for upd in range(1, config.num_updates + 1):
        if config.deadline_ts is not None and upd > 1 and time.time() >= config.deadline_ts:
            if verbose:
                print(f"[BC-BrutalAI ] deadline reached at upd={upd - 1}/{config.num_updates}; stopping cleanly.", flush=True)
            break
        frac = upd / float(config.num_updates)
        if frac <= config.dagger_start_frac:
            stu_p = 0.0
        else:
            ramp = (frac - config.dagger_start_frac) / max(1e-6, 1.0 - config.dagger_start_frac)
            stu_p = config.dagger_end_prob * ramp

        train_state, env_st, env_obs, carry_t0, carry_t1, last_done, m_dev, rng = _bc_update_step(
            train_state,
            env_st,
            env_obs,
            carry_t0,
            carry_t1,
            last_done,
            jnp.float32(stu_p),
            rng,
        )
        if upd == 1 or upd % config.log_interval == 0 or upd == config.num_updates:
            m = {k: float(v) for k, v in jax.device_get(m_dev).items()}
            sps = (upd * config.num_envs * config.num_steps) / max(1e-3, time.time() - t0)
            m["update"] = float(upd)
            m["sps"] = float(sps)
            m["dagger_p"] = float(stu_p)
            history.append(m)
            if verbose:
                print(
                    f"[BC-BrutalAI ] upd={upd:4d}/{config.num_updates} sps={sps:6.0f} dag={stu_p:.2f} | "
                    f"bc_loss={m['bc_loss']:.3f} top1={100*m['top1_acc']:5.1f}% vf_loss={m['vf_loss']:.2f} ent={m['entropy']:.2f}",
                    flush=True,
                )

    return {"params": train_state.params, "network": network, "history": history}
