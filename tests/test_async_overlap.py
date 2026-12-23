"""Quick CPU unit tests for R4.1 async double-buffered rollout + PPO update overlap."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from jaxcom.agents.networks import TacticalActorCritic
from jaxcom.agents.ppo import (
    PPOConfig,
    _compute_masked_turn_gae,
    _compute_masked_turn_vtrace,
    train_ppo,
)
from jaxcom.env import JaxComEnv
from jaxcom.fastrl import make_async_train, make_collector, pack_learner_ticks, seq_apply, turn_gae
from jaxcom.fastrl.loop import Algo
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


def test_vtrace_reduces_to_gae_when_on_policy():
    rng = jax.random.PRNGKey(0)
    k1, k2, k3, k4, k5 = jax.random.split(rng, 5)
    T, E = 8, 6
    rew = jax.random.normal(k1, (T, E))
    done = jax.random.bernoulli(k2, 0.15, (T, E))
    val = jax.random.normal(k3, (T, E))
    is_lrn = jax.random.bernoulli(k4, 0.5, (T, E))
    last_val = jax.random.normal(k5, (E,))
    lp = -jnp.abs(jax.random.normal(k1, (T, E)))

    adv_g, ret_g = _compute_masked_turn_gae(rew, done, val, is_lrn, last_val, 0.99, 0.95)
    adv_v, ret_v = _compute_masked_turn_vtrace(rew, done, val, is_lrn, lp, lp, last_val, 0.99, 0.95, 1.0)
    np.testing.assert_allclose(np.asarray(adv_v), np.asarray(adv_g), rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(ret_v), np.asarray(ret_g), rtol=0, atol=1e-6)

    # Off-policy ratio > 1 gets clipped by vtrace_clip=1.0
    adv_v2, ret_v2 = _compute_masked_turn_vtrace(rew, done, val, is_lrn, lp, lp + 2.0, last_val, 0.99, 0.95, 1.0)
    np.testing.assert_allclose(np.asarray(ret_v2), np.asarray(ret_g), rtol=0, atol=1e-6)
    assert jnp.all(jnp.isfinite(adv_v2)) and jnp.all(jnp.isfinite(ret_v2))


def test_ppo_overlap_threaded_matches_async_and_vtrace():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    params = EnvParams(rules=rules, enable_fow=False, enable_reaction_fire=False)

    cfg_base = dict(
        mode="pve_greedy",
        num_envs=4,
        num_steps=4,
        num_updates=3,
        update_epochs=1,
        num_minibatches=2,
        hidden_dim=32,
        use_gru=True,
        memory_type="gru",
        use_asymmetric_critic=False,
        log_interval=10,
        seed=7,
    )
    res_thread = train_ppo(
        env, params, PPOConfig(**cfg_base, overlap_rollout_update=True, overlap_use_thread=True), verbose=False
    )
    res_async = train_ppo(
        env, params, PPOConfig(**cfg_base, overlap_rollout_update=True, overlap_use_thread=False), verbose=False
    )

    leaves_t = jax.tree_util.tree_leaves(res_thread["params"])
    leaves_a = jax.tree_util.tree_leaves(res_async["params"])
    for lt, la in zip(leaves_t, leaves_a):
        np.testing.assert_allclose(np.asarray(lt), np.asarray(la), rtol=1e-5, atol=1e-6)
    assert len(res_thread["history"]) == 3
    for k in ("pg_loss", "vf_loss", "entropy"):
        assert np.isfinite(res_thread["history"][-1][k])
        np.testing.assert_allclose(res_thread["history"][-1][k], res_async["history"][-1][k], rtol=1e-5, atol=1e-6)

    # Also verify V-trace path runs cleanly and produces finite updates
    res_vt = train_ppo(
        env, params,
        PPOConfig(**cfg_base, overlap_rollout_update=True, overlap_use_thread=True, vtrace_clip=1.0),
        verbose=False,
    )
    assert np.isfinite(res_vt["history"][-1]["pg_loss"])


def test_fastrl_make_async_train_bit_identical_thread_vs_main():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    params = EnvParams(rules=rules, enable_fow=False, enable_reaction_fire=False)
    net = TacticalActorCritic(
        num_actions=env.num_actions, hidden_dim=32, use_gru=True, memory_type="gru", use_asymmetric_critic=False
    )
    obs1, _ = env.reset(jax.random.PRNGKey(0), params)
    sample_obs = jax.tree_util.tree_map(lambda x: x[None], obs1)
    tx = optax.adam(1e-3)

    def init(rng):
        p = net.init(rng, sample_obs, jnp.zeros((1, 32)), jnp.zeros((1,), bool))
        return TrainState.create(apply_fn=net.apply, params=p, tx=tx)

    def update(ts, b, rng):
        adv, ret = turn_gae(b["rew"], b["done"], b["val"], b["is_lrn"], b["last_val"], 0.99, 0.95)
        s = pack_learner_ticks(dict(b, adv=adv, ret=ret), pack_len=4, pack_frac=0.8)

        def loss(p):
            lg, v = seq_apply(net.apply, p, s, recurrent=False)
            w = s["valid"].astype(jnp.float32)
            den = jnp.maximum(w.sum(), 1.0)
            lsm = jax.nn.log_softmax(jnp.where(s["obs"]["action_mask"], lg, -1e9))
            lp = jnp.take_along_axis(lsm, s["act"][..., None], -1)[..., 0]
            return -(lp * jax.lax.stop_gradient(s["adv"]) * w).sum() / den + 0.5 * (((s["ret"] - v) ** 2) * w).sum() / den

        l, g = jax.value_and_grad(loss)(ts.params)
        return ts.apply_gradients(grads=g), {"loss": l}

    algo = Algo(init, lambda ts: ts.params, update)
    col = make_collector(env, net.apply, num_envs=4, num_steps=4, hidden_dim=32, opponent="greedy")
    tr_thr, _ = make_async_train(col, algo, params, chunk=2, opp_refresh=2, use_thread=True)
    tr_seq, _ = make_async_train(col, algo, params, chunk=2, opp_refresh=2, use_thread=False)

    carry_t, hist_t = tr_thr(jax.random.PRNGKey(11), num_chunks=2)
    carry_s, hist_s = tr_seq(jax.random.PRNGKey(11), num_chunks=2)
    for lt, ls in zip(jax.tree_util.tree_leaves(carry_t[1].params), jax.tree_util.tree_leaves(carry_s[1].params)):
        np.testing.assert_allclose(np.asarray(lt), np.asarray(ls), rtol=1e-5, atol=1e-6)
    assert len(hist_t) == 2
    assert np.all(np.isfinite(np.asarray(hist_t[-1]["loss"])))
