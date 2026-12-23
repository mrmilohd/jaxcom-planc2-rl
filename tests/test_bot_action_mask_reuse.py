"""Bit-exact CPU test for R5.1: reusing obs['action_mask'] in all scripted bots."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.bots.ai_module import openxcom_ai_action
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.bots.heuristic import greedy_bot_action, random_bot_action, tactical_bot_action
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


def test_all_bots_bit_exact_with_precomputed_action_mask():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4, enable_fow=True)
    skip = ("multi_storey", "elevation")
    full_flags = {
        f: True
        for f in EnvParams.__dataclass_fields__
        if f.startswith("enable_") and not any(s in f for s in skip)
    }
    params = EnvParams(rules=rules, **full_flags)

    B = 4
    rng = jax.random.PRNGKey(123)
    rng, kr = jax.random.split(rng)
    obs, st = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(kr, B), params)

    # Advance 4 steps so units move/spot/shoot under full rules
    vstep = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    vrand = jax.jit(jax.vmap(lambda k, s, m: random_bot_action(env, k, s, params, action_mask=m), in_axes=(0, 0, 0)))
    for _ in range(4):
        rng, ka, ks = jax.random.split(rng, 3)
        act = vrand(jax.random.split(ka, B), st, obs["action_mask"])
        obs, st, _, _, _ = vstep(jax.random.split(ks, B), st, act, params)

    bots = [
        ("random", random_bot_action),
        ("greedy", greedy_bot_action),
        ("tactical", tactical_bot_action),
        ("openxcom", openxcom_ai_action),
        ("brutal", brutal_ai_action),
    ]
    for name, fn in bots:
        rng, kb = jax.random.split(rng)
        keys = jax.random.split(kb, B)
        a_none = jax.jit(jax.vmap(lambda k, s: fn(env, k, s, params), in_axes=(0, 0)))(keys, st)
        a_mask = jax.jit(jax.vmap(lambda k, s, m: fn(env, k, s, params, action_mask=m), in_axes=(0, 0, 0)))(
            keys, st, obs["action_mask"]
        )
        np.testing.assert_array_equal(np.asarray(a_mask), np.asarray(a_none), err_msg=f"Mismatch in {name}")
