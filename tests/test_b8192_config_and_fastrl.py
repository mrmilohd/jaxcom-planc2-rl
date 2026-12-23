"""Quick CPU unit tests for R4.3 B=8192 training configs and fastrl defaults/lazy packing."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.agents.networks import TacticalActorCritic
from jaxcom.agents.train_configs import (
    TRAINING_PRESETS,
    make_bc_config,
    make_full_game_params,
    make_ppo_config,
)
from jaxcom.env import JaxComEnv
from jaxcom.fastrl import (
    B8192_DEFAULTS,
    FASTRL_DEFAULTS,
    gather_packed_mb,
    get_fastrl_preset,
    make_collector,
    make_train,
    pack_learner_indices,
    pack_learner_ticks,
)
from jaxcom.fastrl.examples.ppo import make_ppo
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


def test_b8192_presets_and_full_game_params():
    rules = load_openxcom_rules()
    P = make_full_game_params(rules)
    assert P.enable_fow and P.enable_edge_walls and P.enable_full_inventory
    assert not P.enable_multi_storey and not P.enable_elevation

    ppo_cfg = make_ppo_config("b8192")
    assert ppo_cfg.num_envs == 8192
    assert ppo_cfg.num_steps == 8
    assert ppo_cfg.update_epochs == 1
    assert ppo_cfg.num_minibatches == 16
    assert ppo_cfg.reset_pool is True

    bc_cfg = make_bc_config("full_b8192")
    assert bc_cfg.num_envs == 4096
    assert bc_cfg.num_steps == 8
    assert TRAINING_PRESETS["full_b8192"]["full_game"] is True

    fd = get_fastrl_preset("b8192")
    assert fd == B8192_DEFAULTS == FASTRL_DEFAULTS
    assert fd["num_envs"] == 8192 and fd["num_steps"] == 8 and fd["chunk"] == 1 and fd["pack_frac"] == 0.8


def test_lazy_pack_bit_identical_to_eager_pack():
    rng = jax.random.PRNGKey(3)
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    T, E = 8, 16
    obs = {
        "spatial": jax.random.normal(k1, (T, E, 4, 4, 3)).astype(jnp.float16),
        "action_mask": jax.random.bernoulli(k2, 0.5, (T, E, 10)),
    }
    b = dict(
        obs=obs,
        act=jax.random.randint(k3, (T, E), 0, 10),
        logp=jax.random.normal(k1, (T, E)),
        val=jax.random.normal(k2, (T, E)),
        adv=jax.random.normal(k3, (T, E)),
        ret=jax.random.normal(k4, (T, E)),
        lrn_carry=jax.random.normal(k1, (T, E, 8)),
        is_lrn=jax.random.bernoulli(k2, 0.55, (T, E)),
        done_prev=jax.random.bernoulli(k3, 0.1, (T, E)),
        rew=jax.random.normal(k4, (T, E)),
    )
    keep = ("obs", "act", "logp", "val", "adv", "ret", "lrn_carry")
    eager = pack_learner_ticks(b, pack_len=8, pack_frac=0.8, row_multiple=4, keep_keys=keep)
    meta = pack_learner_indices(b, pack_len=8, pack_frac=0.8, row_multiple=4)
    assert "rew" not in eager
    R = meta["rows"]
    perm = jax.random.permutation(k4, R).reshape(4, -1)
    for mb_i in range(4):
        ids = perm[mb_i]
        m_lazy = gather_packed_mb(b, meta, ids, keep_keys=keep)
        m_eager = jax.tree_util.tree_map(lambda x: x[:, ids] if hasattr(x, "ndim") and x.ndim >= 2 else x, eager)
        assert set(m_lazy.keys()) == set(m_eager.keys())
        for l_a, l_b in zip(jax.tree_util.tree_leaves(m_lazy), jax.tree_util.tree_leaves(m_eager)):
            np.testing.assert_array_equal(np.asarray(l_a), np.asarray(l_b))


def test_fastrl_ppo_lazy_pack_matches_eager_pack():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    params = EnvParams(rules=rules, enable_fow=False, enable_reaction_fire=False)
    net = TacticalActorCritic(
        num_actions=env.num_actions, hidden_dim=32, use_gru=True, memory_type="gru", use_asymmetric_critic=False
    )
    obs1, _ = env.reset(jax.random.PRNGKey(0), params)
    sample_obs = jax.tree_util.tree_map(lambda x: x[None], obs1)
    col = make_collector(env, net.apply, num_envs=4, num_steps=4, hidden_dim=32, opponent="greedy")
    algo_lazy = make_ppo(net, sample_obs, 32, epochs=1, minibatches=2, pack_len=4, pack_frac=0.8, lazy_pack=True)
    algo_eager = make_ppo(net, sample_obs, 32, epochs=1, minibatches=2, pack_len=4, pack_frac=0.8, lazy_pack=False)
    tr_lazy, _ = make_train(col, algo_lazy, params, chunk=1)
    tr_eager, _ = make_train(col, algo_eager, params, chunk=1)

    c_l, h_l = tr_lazy(jax.random.PRNGKey(5), num_chunks=2)
    c_e, h_e = tr_eager(jax.random.PRNGKey(5), num_chunks=2)
    for ll, le in zip(jax.tree_util.tree_leaves(c_l[1].params), jax.tree_util.tree_leaves(c_e[1].params)):
        np.testing.assert_allclose(np.asarray(ll), np.asarray(le), rtol=1e-5, atol=1e-6)
    assert np.isfinite(float(h_l[-1]["pg_loss"][-1]))
