"""Bit-exact CPU tests for R3.2: incremental spatial observations (in-state buffer + step_with_obs)."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams


_RULES = load_openxcom_rules()


def _assert_trees_bitexact(a, b, label=""):
    la = jax.tree_util.tree_flatten_with_path(a)[0]
    lb = jax.tree_util.tree_flatten_with_path(b)[0]
    assert len(la) == len(lb), f"{label}: tree length mismatch {len(la)} vs {len(lb)}"
    for (ka, va), (kb, vb) in zip(la, lb):
        assert ka == kb, f"{label}: key mismatch {ka} vs {kb}"
        na, nb = np.asarray(va), np.asarray(vb)
        assert na.shape == nb.shape and na.dtype == nb.dtype, (
            f"{label} {jax.tree_util.keystr(ka)}: shape/dtype {na.shape}/{na.dtype} vs {nb.shape}/{nb.dtype}"
        )
        assert np.array_equal(
            np.ascontiguousarray(na).reshape(-1).view(np.uint8),
            np.ascontiguousarray(nb).reshape(-1).view(np.uint8),
        ), f"{label} {jax.tree_util.keystr(ka)}: max diff {np.max(np.abs(na.astype(np.float64) - nb.astype(np.float64)))}"


def test_default_state_has_no_extra_leaves():
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    p_off = EnvParams(rules=_RULES, enable_fow=True)
    p_on = EnvParams(rules=_RULES, enable_fow=True, incremental_obs=True)
    _, st_off = env.reset(jax.random.PRNGKey(0), p_off)
    _, st_on = env.reset(jax.random.PRNGKey(0), p_on)
    assert st_off.obs_buf_spatial is None
    assert st_off.obs_buf_priv_spatial is None
    assert st_off.obs_buf_team is None
    assert st_on.obs_buf_spatial is not None
    assert st_on.obs_buf_priv_spatial is not None
    assert st_on.obs_buf_team is not None
    assert len(jax.tree_util.tree_leaves(st_on)) == len(jax.tree_util.tree_leaves(st_off)) + 3


def test_incremental_obs_bitexact_vmapped_rollout():
    env = JaxComEnv(height=12, width=12, units_per_team=4, enable_fow=True)
    p_ref = EnvParams(
        rules=_RULES,
        enable_fow=True,
        enable_grenades=True,
        enable_doors=True,
        enable_edge_walls=True,
        enable_fire_light=True,
        enable_personal_light=True,
        enable_large_unit_footprint=True,
        enable_free_walk_turn=True,
        enable_morale=True,
        world_shade=12,
        max_steps_per_turn=6,
    )
    p_inc = p_ref.replace(incremental_obs=True)

    B = 6
    T = 20
    ks = jax.random.split(jax.random.PRNGKey(11), B)

    v_reset_ref = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    v_reset_inc = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    v_step_ref = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    v_step_inc = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    v_step_swo = jax.jit(jax.vmap(env.step_with_obs, in_axes=(0, 0, 0, 0, None)))

    obs_ref, st_ref = v_reset_ref(ks, p_ref)
    obs_inc, st_inc = v_reset_inc(ks, p_inc)
    obs_swo, st_swo = obs_ref, st_ref

    _assert_trees_bitexact(obs_inc, obs_ref, "reset.obs")

    def pick(k, m):
        return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)
    pickv = jax.jit(jax.vmap(pick))

    for t in range(T):
        a = pickv(jax.random.split(jax.random.PRNGKey(1000 + t), B), obs_ref["action_mask"])
        sk = jax.random.split(jax.random.PRNGKey(5000 + t), B)

        obs_ref, st_ref, r_ref, d_ref, i_ref = v_step_ref(sk, st_ref, a, p_ref)
        obs_inc, st_inc, r_inc, d_inc, i_inc = v_step_inc(sk, st_inc, a, p_inc)
        obs_swo, st_swo, r_swo, d_swo, i_swo = v_step_swo(sk, st_swo, obs_swo, a, p_ref)

        _assert_trees_bitexact(obs_inc, obs_ref, f"t={t}.in_state.obs")
        _assert_trees_bitexact(r_inc, r_ref, f"t={t}.in_state.rew")
        _assert_trees_bitexact(d_inc, d_ref, f"t={t}.in_state.done")
        _assert_trees_bitexact(
            st_inc.replace(obs_buf_spatial=None, obs_buf_priv_spatial=None, obs_buf_team=None),
            st_ref,
            f"t={t}.in_state.state",
        )

        _assert_trees_bitexact(obs_swo, obs_ref, f"t={t}.step_with_obs.obs")
        _assert_trees_bitexact(r_swo, r_ref, f"t={t}.step_with_obs.rew")
        _assert_trees_bitexact(d_swo, d_ref, f"t={t}.step_with_obs.done")
        _assert_trees_bitexact(st_swo, st_ref, f"t={t}.step_with_obs.state")
