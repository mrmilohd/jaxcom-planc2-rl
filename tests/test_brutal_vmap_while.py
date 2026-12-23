"""Regression: brutal_ai_action under vmap(while_loop(cond(...))) (evaluator path).

Before the fix, module-level jnp constants captured by the custom_vmap LOS kernel became
batched closure consts and raised `AssertionError: [True, True]` in jax custom_batching.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from jaxcom.env import JaxComEnv
from jaxcom.bots.brutal_ai import brutal_ai_action
from tests.test_brutal_ai_r52 import _make_full_params


@pytest.mark.parametrize("omniscient", [False, True])
def test_brutal_ai_under_vmap_while_loop(omniscient):
    env = JaxComEnv(height=20, width=20, units_per_team=4)
    params = _make_full_params()
    B = 2
    obs, st = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(jax.random.PRNGKey(0), B), params)

    def ai(k, s, o):
        return brutal_ai_action(env, k, s, params, omniscient=omniscient, action_mask=o["action_mask"])

    def one(k, s, o):
        def body(c):
            s, o, k, n = c
            k, kp, ks = jax.random.split(k, 3)
            a = jax.lax.cond(s.active_team == 0, lambda _: ai(kp, s, o), lambda _: ai(kp, s, o), None)
            o2, s2, _, _, _ = env.step(ks, s, a, params)
            return s2, o2, k, n + 1

        return jax.lax.while_loop(lambda c: (~c[0].done) & (c[3] < 2), body, (s, o, k, jnp.int32(0)))[3]

    n = jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(1), B), st, obs)
    assert n.shape == (B,)
