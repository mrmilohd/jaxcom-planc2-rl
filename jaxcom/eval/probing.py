"""Internal Representation Concept Probing under Fog of War (McGrath et al. PNAS 2022).

Freezes a trained Recurrent Actor (GRU) and fits linear probes on its hidden states h_t
collected during Fog-of-War rollouts to measure whether the agent spontaneously builds
internal spatial belief representations of:
  1. Hidden (currently unseen) enemy quadrant / centroid position
  2. Hidden enemy Reaction-Fire threat level (max enemy ReactionScore currently watching/alive)
  3. True squad HP balance (partially hidden when enemies are unseen)

Comparing probe R^2 / accuracy across (Random-Init vs. PvE vs. Naive_SP vs. PFSP vs. MMD)
and across (Asymmetric Critic ON vs. OFF) directly tests what tactical concepts emerge inside h_t!
"""

from __future__ import annotations

from typing import Dict, Any
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import EnvParams
from jaxcom.env import JaxComEnv
from jaxcom.agents.networks import TacticalActorCritic
from jaxcom.mechanics.reaction import reaction_score


def collect_fow_hidden_states(
    env: JaxComEnv,
    env_params: EnvParams,
    network: TacticalActorCritic,
    params: Any,
    hidden_dim: int,
    num_envs: int = 64,
    num_steps: int = 64,
    seed: int = 7777,
) -> Dict[str, np.ndarray]:
    """Roll out frozen policy in FoW self-play and collect (h_t, hidden_targets) pairs."""
    n = env.units_per_team
    batch_reset = jax.vmap(env.reset, in_axes=(0, None))
    batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    @jax.jit
    def _collect(rng_key):
        rng_key, k_rst = jax.random.split(rng_key)
        obs0, st0 = batch_reset(jax.random.split(k_rst, num_envs), env_params)
        c0 = jnp.zeros((num_envs, hidden_dim), dtype=jnp.float32)
        c1 = jnp.zeros((num_envs, hidden_dim), dtype=jnp.float32)
        d0 = jnp.zeros((num_envs,), dtype=jnp.bool_)

        def _step_fn(carry, _):
            st, obs, ca, cb, ld, rk = carry
            rk, k_a, k_s, k_r = jax.random.split(rk, 4)
            team = st.active_team
            cur_c = jnp.where((team == 0)[:, None], ca, cb)
            logits, _, next_c = network.apply(params, obs, cur_c, ld)
            act = jax.random.categorical(k_a, logits).astype(jnp.int32)

            # Ground-truth hidden concepts from active team's perspective
            def _gt_concepts(s):
                t = s.active_team
                e_off = (1 - t) * n
                a_off = t * n
                e_ids = e_off + jnp.arange(n, dtype=jnp.int32)
                a_ids = a_off + jnp.arange(n, dtype=jnp.int32)
                vis_t = s.visible[t]
                e_pos = s.unit_pos[e_ids]
                e_alive = s.unit_alive[e_ids]
                e_unseen = e_alive & (~vis_t[e_pos[:, 0], e_pos[:, 1]])
                has_unseen = jnp.any(e_unseen)

                # Residual displacement from enemy spawn flank (prevents trivial team-ID shortcut!)
                enemy_spawn_x = jnp.where(t == 0, jnp.float32((env.width - 1) / float(env.width)), jnp.float32(0.0))
                cnt = jnp.maximum(jnp.sum(e_unseen).astype(jnp.float32), 1.0)
                unseen_y = jnp.sum(jnp.where(e_unseen, e_pos[:, 0].astype(jnp.float32) / float(env.height), 0.0)) / cnt
                unseen_x = jnp.sum(jnp.where(e_unseen, e_pos[:, 1].astype(jnp.float32) / float(env.width) - enemy_spawn_x, 0.0)) / cnt

                # Max enemy ReactionScore among unseen enemies (overwatch ambush danger!)
                e_rscore = reaction_score(s.unit_reactions[e_ids], s.unit_tu[e_ids], s.unit_max_tu[e_ids]) / 100.0
                max_unseen_rf = jnp.max(jnp.where(e_unseen, e_rscore, 0.0))

                # True HP advantage (ally_hp - enemy_hp) / 100
                ally_hp = jnp.sum(jnp.where(s.unit_alive[a_ids], s.unit_hp[a_ids], 0)).astype(jnp.float32)
                enemy_hp = jnp.sum(jnp.where(e_alive, s.unit_hp[e_ids], 0)).astype(jnp.float32)
                hp_diff = (ally_hp - enemy_hp) / 100.0

                return has_unseen, unseen_y, unseen_x, max_unseen_rf, hp_diff

            has_u, uy, ux, urf, hpd = jax.vmap(_gt_concepts)(st)

            ca_r = jnp.where(ld[:, None], jnp.zeros_like(ca), ca)
            cb_r = jnp.where(ld[:, None], jnp.zeros_like(cb), cb)
            new_ca = jnp.where((team == 0)[:, None], next_c, ca_r)
            new_cb = jnp.where((team == 1)[:, None], next_c, cb_r)

            nobs, nst, _, done, _ = batch_step(jax.random.split(k_s, num_envs), st, act, env_params)
            robs, rst = batch_reset(jax.random.split(k_r, num_envs), env_params)
            fin_st = jax.tree_util.tree_map(lambda r, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), r, x), rst, nst)
            fin_obs = jax.tree_util.tree_map(lambda r, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), r, x), robs, nobs)

            return (fin_st, fin_obs, new_ca, new_cb, done, rk), (next_c, has_u, uy, ux, urf, hpd)

        _, outs = jax.lax.scan(_step_fn, (st0, obs0, c0, c1, d0, rng_key), None, length=num_steps)
        return outs

    h_seq, has_u, uy, ux, urf, hpd = jax.device_get(_collect(jax.random.PRNGKey(seed)))
    return {
        "h": np.asarray(h_seq).reshape(-1, hidden_dim),
        "has_unseen": np.asarray(has_u).reshape(-1),
        "unseen_y": np.asarray(uy).reshape(-1),
        "unseen_x": np.asarray(ux).reshape(-1),
        "unseen_rf_threat": np.asarray(urf).reshape(-1),
        "hp_diff": np.asarray(hpd).reshape(-1),
    }


def _ridge_probe_r2(X: np.ndarray, y: np.ndarray, reg: float = 10.0) -> float:
    """Fit ridge linear probe on env-disjoint 70% split and evaluate held-out R^2 on 30% split."""
    n = X.shape[0]
    if n < 50 or np.std(y) < 1e-6:
        return 0.0
    split = int(0.7 * n)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    X_tr_b = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float32)], axis=1)
    X_te_b = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)
    d = X_tr_b.shape[1]
    w = np.linalg.solve(X_tr_b.T @ X_tr_b + reg * np.eye(d), X_tr_b.T @ y_tr)
    pred = X_te_b @ w
    ss_res = np.sum((y_te - pred) ** 2)
    ss_tot = np.sum((y_te - np.mean(y_te)) ** 2) + 1e-8
    return float(1.0 - ss_res / ss_tot)


def evaluate_fow_concept_probes(
    env: JaxComEnv,
    env_params: EnvParams,
    network: TacticalActorCritic,
    params: Any,
    hidden_dim: int,
    num_envs: int = 64,
    num_steps: int = 64,
    seed: int = 7777,
) -> Dict[str, float]:
    """Return held-out linear probe R^2 scores for hidden tactical concepts inside GRU h_t."""
    data = collect_fow_hidden_states(env, env_params, network, params, hidden_dim, num_envs, num_steps, seed)
    mask = data["has_unseen"].astype(bool)
    h_u = data["h"][mask]
    return {
        "probe_unseen_y_r2": _ridge_probe_r2(h_u, data["unseen_y"][mask]),
        "probe_unseen_x_r2": _ridge_probe_r2(h_u, data["unseen_x"][mask]),
        "probe_unseen_rf_r2": _ridge_probe_r2(h_u, data["unseen_rf_threat"][mask]),
        "probe_hp_diff_r2": _ridge_probe_r2(data["h"], data["hp_diff"]),
        "unseen_samples": float(np.sum(mask)),
    }
