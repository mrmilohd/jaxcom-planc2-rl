"""Bit-exact CPU unit tests for R3.4 fused on-device whole-opponent-turn execution."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.state import EnvParams
from jaxcom.rules import load_openxcom_rules
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.bots.heuristic import tactical_bot_action
from jaxcom.fast_step import (
    run_opponent_turn_single,
    run_opponent_turn_batch,
    make_fused_learner_step,
)
from jaxcom.agents.ppo import PPOConfig, train_ppo


def _assert_tree_exact(name: str, a, b):
    la = jax.tree_util.tree_leaves(a)
    lb = jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb), f"{name}: leaf count {len(la)} != {len(lb)}"
    for i, (xa, xb) in enumerate(zip(la, lb)):
        na, nb = np.asarray(xa), np.asarray(xb)
        assert na.shape == nb.shape and na.dtype == nb.dtype, f"{name}[{i}]: {na.shape}/{na.dtype} vs {nb.shape}/{nb.dtype}"
        assert np.array_equal(na, nb), f"{name}[{i}] mismatch!"


def _make_small_env():
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(rules=load_openxcom_rules(), max_turns=10, max_steps_per_turn=6)
    return env, params


def test_step_no_obs_bit_exact():
    env, params = _make_small_env()
    _, st = env.reset(jax.random.PRNGKey(1), params)
    mask = np.asarray(env.get_action_mask(st, params))
    act = jnp.int32(np.flatnonzero(mask)[0])
    k = jax.random.PRNGKey(2)
    _, st_full, r_full, d_full, inf_full = env.step(k, st, act, params)
    st_no, r_no, d_no, inf_no = env.step_no_obs(k, st, act, params)
    _assert_tree_exact("step_no_obs.state", st_full, st_no)
    _assert_tree_exact("step_no_obs.rew", r_full, r_no)
    _assert_tree_exact("step_no_obs.done", d_full, d_no)
    _assert_tree_exact("step_no_obs.info", inf_full, inf_no)


def test_fused_opponent_turn_single_and_batch_bit_exact():
    env, params = _make_small_env()
    B = 7
    rkeys = jax.random.split(jax.random.PRNGKey(10), B)
    _, states = jax.vmap(env.reset, in_axes=(0, None))(rkeys, params)

    # Mix: games 0,1,3,4,6 on opponent's turn (active_team=1, opp=1); game 2 on learner turn (active_team=0, opp=1);
    # game 5 already done. End team 0's turn on games 0,1,3,4,6 so team 1 (opponent) is active.
    et_keys = jax.random.split(jax.random.PRNGKey(11), B)
    end_acts = jnp.full((B,), env.end_turn_action, dtype=jnp.int32)
    st_t1, _, _, _ = jax.vmap(env.step_no_obs, in_axes=(0, 0, 0, None))(et_keys, states, end_acts, params)
    use_t1 = jnp.array([True, True, False, True, True, True, True])
    mixed_st = jax.tree_util.tree_map(
        lambda a, b: jnp.where(use_t1.reshape((B,) + (1,) * (a.ndim - 1)), a, b),
        st_t1,
        states,
    )
    mixed_st = mixed_st.replace(done=mixed_st.done.at[5].set(True))
    opp_teams = jnp.ones((B,), dtype=jnp.int32)
    opp_keys = jax.random.split(jax.random.PRNGKey(20), B)

    # 1. Reference: sequential Python loop per game using env.step + brutal_ai_action
    ref_sts, ref_rews, ref_dones, ref_steps, ref_keys = [], [], [], [], []
    for i in range(B):
        st_i = jax.tree_util.tree_map(lambda x: x[i], mixed_st)
        k_i = opp_keys[i]
        rew_i = jnp.zeros((2,), dtype=jnp.float32)
        cnt_i = 0
        while (not bool(st_i.done)) and (int(st_i.active_team) == 1) and (cnt_i < int(params.max_steps_per_turn) + 2):
            k_i, kb, ks = jax.random.split(k_i, 3)
            act_i = brutal_ai_action(env, kb, st_i, params).astype(jnp.int32)
            _, st_i, r_step, _, _ = env.step(ks, st_i, act_i, params)
            rew_i = rew_i + r_step
            cnt_i += 1
        ref_sts.append(st_i)
        ref_rews.append(rew_i)
        ref_dones.append(st_i.done)
        ref_steps.append(jnp.int32(cnt_i))
        ref_keys.append(k_i)

    # 2. Single-game fused loop
    st_s0, rw_s0, dn_s0, sp_s0, kf_s0 = run_opponent_turn_single(
        env, brutal_ai_action, opp_keys[0], jax.tree_util.tree_map(lambda x: x[0], mixed_st), params, opp_teams[0]
    )
    _assert_tree_exact("single.state", ref_sts[0], st_s0)
    _assert_tree_exact("single.rew", ref_rews[0], rw_s0)
    _assert_tree_exact("single.done", ref_dones[0], dn_s0)
    _assert_tree_exact("single.steps", ref_steps[0], sp_s0)
    _assert_tree_exact("single.key", ref_keys[0], kf_s0)
    assert int(sp_s0) > 0, "Expected opponent to execute at least one action"

    # 3. Batched fused loop: uncompacted AND multi-chunk compacted (B=7, min_k=2, chunk_frac=3 -> k=2, 3 chunks w/ partial last!)
    ref_st_b = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *ref_sts)
    ref_rew_b = jnp.stack(ref_rews, axis=0)
    ref_done_b = jnp.stack(ref_dones, axis=0)
    ref_steps_b = jnp.stack(ref_steps, axis=0)
    ref_keys_b = jnp.stack(ref_keys, axis=0)

    for tag, compact in [("dense", False), ("compact_multichunk", True)]:
        st_b, rw_b, dn_b, sp_b, kf_b = jax.jit(
            lambda ks, st, ot: run_opponent_turn_batch(
                env, brutal_ai_action, ks, st, params, ot, compact=compact, chunk_frac=3, min_k=2
            )
        )(opp_keys, mixed_st, opp_teams)
        _assert_tree_exact(f"{tag}.state", ref_st_b, st_b)
        _assert_tree_exact(f"{tag}.rew", ref_rew_b, rw_b)
        _assert_tree_exact(f"{tag}.done", ref_done_b, dn_b)
        _assert_tree_exact(f"{tag}.steps", ref_steps_b, sp_b)
        _assert_tree_exact(f"{tag}.keys", ref_keys_b, kf_b)
        assert int(sp_b[2]) == 0 and int(sp_b[5]) == 0

    # 4. make_fused_learner_step end-to-end check
    fused_step = make_fused_learner_step(env, tactical_bot_action, compact=True, donate=False)
    skeys = jax.random.split(jax.random.PRNGKey(30), B)
    okeys = jax.random.split(jax.random.PRNGKey(31), B)
    lrn_teams = jnp.zeros((B,), dtype=jnp.int32)
    obs_f, st_f, rew_f, done_f, opp_sp = fused_step(skeys, okeys, states, end_acts, lrn_teams, params)
    assert np.all((np.asarray(st_f.active_team) == 0) | np.asarray(done_f))
    assert np.all(np.asarray(opp_sp) > 0)
    assert obs_f["spatial"].shape[0] == B


def test_ppo_fuse_opponent_turn_smoke():
    env, params = _make_small_env()
    cfg = PPOConfig(
        mode="pve_tactical",
        num_envs=4,
        num_steps=4,
        num_updates=1,
        update_epochs=1,
        num_minibatches=2,
        hidden_dim=32,
        use_gru=False,
        memory_type="none",
        reset_pool=True,
        fuse_opponent_turn=True,
        log_interval=1,
    )
    res = train_ppo(env, params, cfg, verbose=False)
    assert np.isfinite(float(res["history"][0]["pg_loss"]))
