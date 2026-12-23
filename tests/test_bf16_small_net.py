"""Tests for R4.2: bf16 compute / obs storage and compact policy networks (v1_lite, fast)."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.agents.networks import (
    TacticalActorCritic,
    _resolve_compute_dtype,
    _resolve_obs_store_dtype,
    masked_categorical_log_prob_and_entropy,
)


def _dummy_obs(B=4, H=40, W=40, N=8, C_s=25, C_p=10, C_e=32, A_u=51):
    rng = jax.random.PRNGKey(0)
    k1, k2, k3, k4, k5 = jax.random.split(rng, 5)
    A = N * A_u + 1
    mask = jnp.zeros((B, A), dtype=jnp.bool_).at[:, -1].set(True).at[:, 0:8].set(True)
    ent = jax.random.uniform(k3, (B, 2 * N, C_e), dtype=jnp.float32)
    return {
        "spatial": jax.random.uniform(k1, (B, H, W, C_s), dtype=jnp.float32),
        "priv_spatial": jax.random.uniform(k2, (B, H, W, C_p), dtype=jnp.float32),
        "entities": ent,
        "priv_entities": jax.random.uniform(k4, (B, 2 * N, C_e), dtype=jnp.float32),
        "turn_info": jax.random.uniform(k5, (B, 8), dtype=jnp.float32),
        "action_mask": mask,
    }, A


def _count_params(params) -> int:
    return int(sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params)))


def test_dtype_resolution():
    assert _resolve_compute_dtype(True, "bf16") == jnp.bfloat16
    assert _resolve_compute_dtype(True, "bfloat16") == jnp.bfloat16
    assert _resolve_compute_dtype(True, "fp16") == jnp.float16
    assert _resolve_compute_dtype(True, "fp32") == jnp.float32
    assert _resolve_compute_dtype(False, "bf16") == jnp.float32
    assert _resolve_obs_store_dtype(True, "bf16", "auto") == jnp.bfloat16
    assert _resolve_obs_store_dtype(True, "fp16", "auto") == jnp.float16
    assert _resolve_obs_store_dtype(True, "bf16", "fp16") == jnp.float16


def test_compact_architectures_and_bf16_forward_backward():
    obs, A = _dummy_obs(B=4, H=40, W=40, N=8)
    done = jnp.zeros((4,), dtype=jnp.bool_)
    k = jax.random.PRNGKey(1)

    param_counts = {}
    for arch, mem, hdim in [
        ("v1", "gru", 128),
        ("v1", "gru_lite", 128),
        ("v1_lite", "gru", 128),
        ("fast", "gru", 128),
        ("fast", "retnet", 128),
        ("fast", "none", 64),
    ]:
        net = TacticalActorCritic(
            num_actions=A,
            hidden_dim=hdim,
            use_gru=(mem != "none"),
            memory_type=mem,
            use_asymmetric_critic=True,
            use_mixed_precision=True,
            arch_version=arch,
            compute_dtype="bf16",
        )
        carry = net.init_carry(4, hdim)
        params = net.init(k, obs, carry, done)
        # Master weights must stay float32
        for leaf in jax.tree_util.tree_leaves(params):
            assert leaf.dtype == jnp.float32, f"{arch}/{mem}: param dtype {leaf.dtype} != float32"

        # Forward with bf16 spatial obs (as stored in rollout buffer)
        obs_bf16 = {**obs, "spatial": obs["spatial"].astype(jnp.bfloat16), "priv_spatial": obs["priv_spatial"].astype(jnp.bfloat16)}
        logits, val, new_carry = net.apply(params, obs_bf16, carry, done)
        assert logits.shape == (4, A) and logits.dtype == jnp.float32
        assert val.shape == (4,) and val.dtype == jnp.float32
        assert new_carry.shape == (4, hdim) and new_carry.dtype == jnp.float32
        assert np.all(np.isfinite(np.asarray(logits)))
        assert np.all(np.isfinite(np.asarray(val)))
        # Invalid actions must remain masked to -1e9
        inv = ~np.asarray(obs["action_mask"])
        assert np.all(np.asarray(logits)[inv] == np.float32(-1e9))

        # Verify clean bf16 backward pass
        act = jnp.zeros((4,), dtype=jnp.int32)
        def loss_fn(p):
            lg, v, _ = net.apply(p, obs_bf16, carry, done)
            lp, ent = masked_categorical_log_prob_and_entropy(lg, act, obs["action_mask"])
            return -jnp.mean(lp) + 0.5 * jnp.mean(v ** 2) - 0.01 * jnp.mean(ent)
        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        assert np.isfinite(float(loss_val))
        grad_norm = sum(float(jnp.sum(g ** 2)) for g in jax.tree_util.tree_leaves(grads))
        assert np.isfinite(grad_norm) and grad_norm > 0.0

        param_counts[(arch, mem, hdim)] = _count_params(params)

    # Verify parameter reduction: fast(128) < v1_lite(128) < v1(128)
    assert param_counts[("fast", "gru", 128)] < param_counts[("v1_lite", "gru", 128)]
    assert param_counts[("v1_lite", "gru", 128)] < param_counts[("v1", "gru", 128)]
    assert param_counts[("v1", "gru_lite", 128)] < param_counts[("v1", "gru", 128)]
