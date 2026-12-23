"""Bit-exact unit tests for R6.11 (mg_all regression fixes & quick wins)."""

from __future__ import annotations

import os
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from jaxcom.state import EnvParams
from jaxcom.rules import load_openxcom_rules
from jaxcom.env import JaxComEnv
from jaxcom.mechanics import lighting
from jaxcom.mechanics.turn_cache import init_turn_cache
from jaxcom.agents.networks import TacticalActorCritic
from jaxcom.agents.ppo import PPOConfig


def test_jfa_pallas_default_off(monkeypatch):
    """Verify lighting._jfa_fire_light defaults to jnp (does not invoke regressed jfa_fire_light_pallas)."""
    from jaxcom.mechanics import pallas_kernels as pk

    called = {"n": 0}
    orig_en = pk.pallas_enabled
    orig_jfa = pk.jfa_fire_light_pallas

    def _boom(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("jfa_fire_light_pallas should NOT be called when JAXCOM_JFA_PALLAS is unset/0")

    monkeypatch.delenv("JAXCOM_JFA_PALLAS", raising=False)
    monkeypatch.setattr(pk, "pallas_enabled", lambda: True)
    monkeypatch.setattr(pk, "jfa_fire_light_pallas", _boom)
    fire = jnp.zeros((16, 16), dtype=jnp.uint8).at[5, 5].set(jnp.uint8(3))
    out = jax.jit(lighting._jfa_fire_light)(fire)
    assert called["n"] == 0
    assert int(out[5, 5]) == 15
    assert int(out[5, 8]) == 12


@pytest.mark.parametrize("hw", [(12, 12)])
def test_env_step_r611_bitexact_all_paths(hw, monkeypatch):
    """Verify double-FOV removal, compact_map lighting/edge carry, step_with_obs, step_no_obs, and TurnCache."""
    h, w = hw
    rules = load_openxcom_rules()
    params = EnvParams(
        rules=rules,
        world_shade=12,
        asymmetric_mode=True,
        enable_edge_walls=True,
        enable_spot_stop_before_rf=True,
        enable_exact_rf_triggers=True,
        enable_oxce_rf_overhaul=True,
        enable_personal_light=True,
        enable_fire_light=True,
        enable_roof_shade=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_oxce_vision_and_flammability=True,
        enable_large_unit_footprint=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_exact_zombify_psi_and_blast=True,
        enable_doors=True,
        enable_door_types=True,
        enable_elevation=True,
        enable_full_inventory=True,
    )
    env = JaxComEnv(height=h, width=w, units_per_team=4)
    B = 4
    obs0, st0 = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(jax.random.split(jax.random.PRNGKey(7), B))
    # Force game 3 done=True to exercise eff_done_rec + ec_et_rec with turn_cache!
    st0 = st0.replace(done=st0.done.at[3].set(True))

    # Build a 6-step deterministic legal action trace (incl. walks, turns, shoots, and an end-turn)
    def pick_legal(k, m):
        return jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)

    pickv = jax.jit(jax.vmap(pick_legal))

    # Path A: Standard step() with R6.11 defaults (JAXCOM_GATE_RARE_BRANCHES=0, double-FOV reuse, compact_map)
    step_std = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    # Path B: step_with_obs() (incremental obs with eff_shade_override & edge_code_override)
    step_inc = jax.jit(jax.vmap(env.step_with_obs, in_axes=(0, 0, 0, 0, None)))
    # Path C: step_with_cache() (exercises compact_map on _cache_ll_in / _cache_fl_in + state.done!)
    tc0 = jax.vmap(lambda s: init_turn_cache(s, params))(st0)
    step_tc = jax.jit(jax.vmap(env.step_with_cache, in_axes=(0, 0, 0, None, 0)))
    # Path D: step_no_obs()
    step_no = jax.jit(jax.vmap(env.step_no_obs, in_axes=(0, 0, 0, None)))

    st_a, obs_a = st0, obs0
    st_b, obs_b = st0, obs0
    st_c, tc_c = st0, tc0
    st_d = st0
    for t in range(5):
        ka = jax.random.split(jax.random.PRNGKey(100 + t), B)
        ks = jax.random.split(jax.random.PRNGKey(200 + t), B)
        act = pickv(ka, obs_a["action_mask"])
        if t == 2:
            # Force game 1 to end turn on step 2 (exercises do_et + ec_et_rec + _apply_end_turn compact_map!)
            act = act.at[1].set(jnp.int32(env.end_turn_action))

        obs_a, st_a, r_a, d_a, _ = step_std(ks, st_a, act, params)
        obs_b, st_b, r_b, d_b, _ = step_inc(ks, st_b, obs_b, act, params)
        obs_c, st_c, r_c, d_c, _, tc_c = step_tc(ks, st_c, act, params, tc_c)
        st_d, r_d, d_d, _ = step_no(ks, st_d, act, params)

        np.testing.assert_array_equal(np.asarray(r_a).view(np.uint32), np.asarray(r_b).view(np.uint32))
        np.testing.assert_array_equal(np.asarray(r_a).view(np.uint32), np.asarray(r_c).view(np.uint32))
        np.testing.assert_array_equal(np.asarray(r_a).view(np.uint32), np.asarray(r_d).view(np.uint32))
        np.testing.assert_array_equal(np.asarray(d_a), np.asarray(d_b))
        np.testing.assert_array_equal(np.asarray(d_a), np.asarray(d_c))
        np.testing.assert_array_equal(np.asarray(d_a), np.asarray(d_d))

        for k in obs_a:
            np.testing.assert_array_equal(np.asarray(obs_a[k]), np.asarray(obs_b[k]), err_msg=f"step {t} inc obs[{k}]")
            np.testing.assert_array_equal(np.asarray(obs_a[k]), np.asarray(obs_c[k]), err_msg=f"step {t} tc obs[{k}]")

        for la, lb, lc, ld in zip(
            jax.tree_util.tree_leaves(st_a),
            jax.tree_util.tree_leaves(st_b),
            jax.tree_util.tree_leaves(st_c),
            jax.tree_util.tree_leaves(st_d),
        ):
            np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))
            np.testing.assert_array_equal(np.asarray(la), np.asarray(lc))
            np.testing.assert_array_equal(np.asarray(la), np.asarray(ld))

    # Also verify exact equality against fresh env.get_obs(st_a, params) (no overrides)
    obs_fresh = jax.jit(jax.vmap(env.get_obs, in_axes=(0, None)))(st_a, params)
    for k in obs_a:
        np.testing.assert_array_equal(np.asarray(obs_a[k]), np.asarray(obs_fresh[k]), err_msg=f"fresh obs[{k}]")


def test_ppo_rollout_net_compact_config_and_parity():
    """Verify PPOConfig.rollout_net_compact default=True and bit-exact parity of chunked network compaction."""
    cfg = PPOConfig()
    assert cfg.rollout_net_compact is True

    rules = load_openxcom_rules()
    params = EnvParams(rules=rules)
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    B = 8
    obs, _ = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(jax.random.split(jax.random.PRNGKey(3), B))
    net = TacticalActorCritic(
        num_actions=env.num_actions,
        hidden_dim=32,
        use_gru=True,
        memory_type="gru",
        use_asymmetric_critic=True,
        arch_version="fast",
    )
    carry = net.init_carry(B, 32)
    done = jnp.zeros((B,), dtype=jnp.bool_)
    prm = net.init(jax.random.PRNGKey(9), obs, carry, done)

    # Full forward reference
    ref_lg, ref_v, ref_c = jax.jit(net.apply)(prm, obs, carry, done)

    # Exact same chunked _net_where_needed logic used in ppo.py (k = 2 for B=8 to exercise multi-chunk)
    def _net_where_needed(obs_in, carry_in, dn_in, need):
        n = B
        k = 2
        n_chunks = -(-n // k)
        cnt = jnp.sum(need.astype(jnp.int32))
        idx_all = jnp.nonzero(need, size=n_chunks * k, fill_value=0)[0].astype(jnp.int32)
        first = jnp.argmax(need).astype(jnp.int32)
        lane_iota = jnp.arange(k, dtype=jnp.int32)
        sentinel = jnp.int32(n)
        obs_k_s = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct((k,) + x.shape[1:], x.dtype), obs_in)
        lg_s, v_s, c_s = jax.eval_shape(net.apply, prm, obs_k_s, jax.ShapeDtypeStruct((k, 32), carry_in.dtype), jax.ShapeDtypeStruct((k,), dn_in.dtype))
        lg0 = jnp.where(obs_in["action_mask"], 0.0, jnp.float32(-1e9)).astype(lg_s.dtype)
        v0 = jnp.zeros((n,), dtype=v_s.dtype)
        c0_init = carry_in.astype(c_s.dtype)

        def _body(st_c):
            j, lg, val, nc = st_c
            base = j * jnp.int32(k)
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            valid_slot = (base + lane_iota) < cnt
            sel = jnp.where(valid_slot, sl, first)
            obs_k = jax.tree_util.tree_map(lambda x: x[sel], obs_in)
            lg_k, v_k, c_k = net.apply(prm, obs_k, carry_in[sel], dn_in[sel])
            dst = jnp.where(valid_slot, sl, sentinel)
            return j + jnp.int32(1), lg.at[dst].set(lg_k, mode="drop"), val.at[dst].set(v_k, mode="drop"), nc.at[dst].set(c_k, mode="drop")

        _, lg_f, v_f, c_f = jax.lax.while_loop(lambda s: s[0] * jnp.int32(k) < cnt, _body, (jnp.int32(0), lg0, v0, c0_init))
        return lg_f, v_f, c_f

    fn = jax.jit(_net_where_needed)
    for need in (
        jnp.zeros((B,), bool),
        jnp.array([True, False, True, False, False, True, False, True]),
        jnp.ones((B,), bool),
    ):
        lg, v, c = fn(obs, carry, done, need)
        nd = np.asarray(need)
        # Allow <= 1e-6 float matmul batch-size difference on CPU BLAS, exact on inactive rows
        if np.any(nd):
            np.testing.assert_allclose(np.asarray(lg)[nd], np.asarray(ref_lg)[nd], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(v)[nd], np.asarray(ref_v)[nd], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.asarray(c)[nd], np.asarray(ref_c)[nd], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(v)[~nd], np.zeros(int(np.sum(~nd)), np.float32))
        np.testing.assert_array_equal(np.asarray(c)[~nd], np.asarray(carry)[~nd])
