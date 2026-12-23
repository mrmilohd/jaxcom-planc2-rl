"""Quick CPU unit tests for R5.9 DAgger BC optimizations (stored_carry, fp16 obs, compact net, static flags)."""
from __future__ import annotations

import jax
import numpy as np

from jaxcom.agents.bc import BCConfig, pretrain_bc_from_brutal
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


def test_bc_compact_rollout_matches_dense_and_fp16_stored_carry():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    # Include enable_brutal_ai_v9 + enable_directional_armor to exercise static flag pinning
    params = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=False,
        enable_directional_armor=True,
        enable_brutal_ai_v9=True,
    )

    base_kw = dict(
        num_envs=8,
        num_steps=4,
        num_updates=2,
        update_epochs=1,
        num_minibatches=2,
        hidden_dim=32,
        use_gru=True,
        memory_type="gru",
        use_asymmetric_critic=False,
        train_both_sides=True,
        bc_all_ticks=False,
        obs_fp16=True,
        stored_carry=True,
        dagger_start_frac=1.0,
        log_interval=10,
        seed=19,
    )
    res_dense = pretrain_bc_from_brutal(env, params, BCConfig(**base_kw, rollout_net_compact=False), verbose=False)
    res_comp = pretrain_bc_from_brutal(env, params, BCConfig(**base_kw, rollout_net_compact=True), verbose=False)

    for ld, lc in zip(
        jax.tree_util.tree_leaves(res_dense["params"]),
        jax.tree_util.tree_leaves(res_comp["params"]),
    ):
        np.testing.assert_allclose(np.asarray(ld), np.asarray(lc), rtol=1e-5, atol=1e-6)
    assert np.isfinite(res_comp["history"][-1]["bc_loss"])

    # Exercise non-recurrent + bc_all_ticks + stored_carry path
    res_all = pretrain_bc_from_brutal(
        env, params,
        BCConfig(**{**base_kw, "memory_type": "none", "use_gru": False, "bc_all_ticks": True}),
        verbose=False,
    )
    assert np.isfinite(res_all["history"][-1]["bc_loss"])
    assert 0.0 <= res_all["history"][-1]["top1_acc"] <= 1.0
