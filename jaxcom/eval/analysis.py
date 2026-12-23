"""Game-theoretic & behavioral analysis suite for comparing heterogeneous OpenXcom RL policies.

Implements:
- Cached-JIT mirrored GPU-vectorized head-to-head matchup evaluation (compiles ONCE per kind pair!)
- Full MxM Cross-Play Payoff Matrix
- Elo, Max-Entropy Nash Equilibrium (multiplicative weights), and alpha-Rank (Omidshafiei et al. 2019)
- Emergent Tactical Behavior Profiles across all policy families
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import EnvParams
from jaxcom.env import JaxComEnv
from jaxcom.bots.heuristic import random_bot_action, greedy_bot_action, tactical_bot_action
from jaxcom.bots.ai_module import openxcom_ai_action
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.agents.networks import TacticalActorCritic
from jaxcom.agents.ppo import _extract_episode_metrics


@dataclass
class PolicySpec:
    name: str
    kind: str  # "random", "greedy", "tactical", "neural"
    params: Optional[Any] = None
    network: Optional[TacticalActorCritic] = None
    hidden_dim: int = 128


class MatchupEvaluator:
    """Caches compiled JAX matchup runners by (kind0, kind1, hidden0, hidden1) so an entire
    MxM cross-play matrix compiles only once per policy-kind pair!"""

    def __init__(self, env: JaxComEnv, env_params: EnvParams, greedy_eval: bool = False):
        self.env = env
        self.env_params = env_params
        self.greedy_eval = greedy_eval
        self._cache: Dict[Tuple, Any] = {}

    def _get_runner(self, p0: PolicySpec, p1: PolicySpec):
        key_id = (
            p0.kind,
            p1.kind,
            p0.hidden_dim,
            p1.hidden_dim,
            p0.network.use_gru if p0.network is not None else False,
            p1.network.use_gru if p1.network is not None else False,
            p0.network.memory_type if p0.network is not None else "none",
            p1.network.memory_type if p1.network is not None else "none",
            p0.network.use_asymmetric_critic if p0.network is not None else False,
            p1.network.use_asymmetric_critic if p1.network is not None else False,
        )
        if key_id in self._cache:
            return self._cache[key_id]

        env = self.env
        env_params = self.env_params
        greedy_eval = self.greedy_eval
        max_total_steps = env_params.max_turns * (env_params.max_steps_per_turn + 2) + 8
        net0, net1 = p0.network, p1.network
        k0, k1 = p0.kind, p1.kind
        h0, h1 = p0.hidden_dim, p1.hidden_dim

        _scripted_kinds = ("random", "greedy", "tactical", "openxcom_ai", "brutal_ai", "brutal_ai_omniscient")
        both_scripted = (k0 in _scripted_kinds) and (k1 in _scripted_kinds)

        def _act(kind, net, par, key, st, obs, carry):
            mask = obs["action_mask"] if obs is not None else None
            if kind == "random":
                return random_bot_action(env, key, st, env_params, action_mask=mask), carry
            elif kind == "greedy":
                return greedy_bot_action(env, key, st, env_params, action_mask=mask), carry
            elif kind == "tactical":
                return tactical_bot_action(env, key, st, env_params, action_mask=mask), carry
            elif kind == "openxcom_ai":
                return openxcom_ai_action(env, key, st, env_params, action_mask=mask), carry
            elif kind == "brutal_ai":
                return brutal_ai_action(env, key, st, env_params, action_mask=mask), carry
            elif kind == "brutal_ai_omniscient":
                return brutal_ai_action(env, key, st, env_params, omniscient=True, action_mask=mask), carry
            else:
                obs_b = jax.tree_util.tree_map(lambda x: x[None, ...], obs)
                logits_b, _, new_c = net.apply(par, obs_b, carry[None, :], jnp.array([False], dtype=jnp.bool_))
                act = jnp.argmax(logits_b[0]).astype(jnp.int32) if greedy_eval else jax.random.categorical(key, logits_b[0]).astype(jnp.int32)
                return act, new_c[0]

        @jax.jit
        def _play_batch(keys, params0, params1):
            def _play_one(k):
                k_rst, k_loop = jax.random.split(k)
                obs0, st0 = env.reset(k_rst, env_params)
                c0 = jnp.zeros((h0,), dtype=jnp.float32)
                c1 = jnp.zeros((h1,), dtype=jnp.float32)

                if both_scripted:
                    def _cond_s(carry):
                        st, _, _, _, cnt = carry
                        return (~st.done) & (cnt < max_total_steps)

                    def _body_s(carry):
                        st, k_c, ca, cb, cnt = carry
                        k_c, k_p, k_s = jax.random.split(k_c, 3)

                        def _a0(_):
                            a, nca = _act(k0, net0, params0, k_p, st, None, ca)
                            return a, nca, cb

                        def _a1(_):
                            a, ncb = _act(k1, net1, params1, k_p, st, None, cb)
                            return a, ca, ncb

                        act, nca, ncb = jax.lax.cond(st.active_team == 0, _a0, _a1, None)
                        st2, _, _, _ = env.step_no_obs(k_s, st, act, env_params)
                        return (st2, k_c, nca, ncb, cnt + 1)

                    st_fin, _, _, _, _ = jax.lax.while_loop(_cond_s, _body_s, (st0, k_loop, c0, c1, jnp.int32(0)))
                else:
                    def _cond(carry):
                        st, _, _, _, _, cnt = carry
                        return (~st.done) & (cnt < max_total_steps)

                    def _body(carry):
                        st, obs, k_c, ca, cb, cnt = carry
                        k_c, k_p, k_s = jax.random.split(k_c, 3)

                        def _a0(_):
                            a, nca = _act(k0, net0, params0, k_p, st, obs, ca)
                            return a, nca, cb

                        def _a1(_):
                            a, ncb = _act(k1, net1, params1, k_p, st, obs, cb)
                            return a, ca, ncb

                        act, nca, ncb = jax.lax.cond(st.active_team == 0, _a0, _a1, None)
                        obs2, st2, _, _, _ = env.step(k_s, st, act, env_params)
                        return (st2, obs2, k_c, nca, ncb, cnt + 1)

                    st_fin, _, _, _, _, _ = jax.lax.while_loop(_cond, _body, (st0, obs0, k_loop, c0, c1, jnp.int32(0)))
                m0 = _extract_episode_metrics(st_fin.stats, st_fin.winner, jnp.int32(0), st_fin.turn_count)
                m1 = _extract_episode_metrics(st_fin.stats, st_fin.winner, jnp.int32(1), st_fin.turn_count)
                return m0, m1

            return jax.vmap(_play_one)(keys)

        self._cache[key_id] = _play_batch
        return _play_batch

    def evaluate(
        self,
        pol_a: PolicySpec,
        pol_b: PolicySpec,
        num_games: int = 64,
        seed: int = 1000,
        swap_sides: bool = True,
    ) -> Dict[str, Any]:
        dummy = jnp.zeros(1)
        pa = pol_a.params if pol_a.params is not None else dummy
        pb = pol_b.params if pol_b.params is not None else dummy

        if not swap_sides:
            keys = jax.random.split(jax.random.PRNGKey(seed), max(num_games, 1))
            run_ab = self._get_runner(pol_a, pol_b)
            m_a0, m_b1 = run_ab(keys, pa, pb)
            prof_a = {k: float(jnp.mean(m_a0[k])) for k in m_a0}
            prof_b = {k: float(jnp.mean(m_b1[k])) for k in m_b1}
        else:
            half = max(num_games // 2, 1)
            base_keys = jax.random.split(jax.random.PRNGKey(seed), half)
            run_ab = self._get_runner(pol_a, pol_b)
            run_ba = self._get_runner(pol_b, pol_a)
            m_a0, m_b1 = run_ab(base_keys, pa, pb)
            m_b0, m_a1 = run_ba(base_keys, pb, pa)

            def _merge(d1, d2):
                return {k: float(jnp.mean(jnp.concatenate([d1[k], d2[k]], axis=0))) for k in d1}

            prof_a = _merge(m_a0, m_a1)
            prof_b = _merge(m_b1, m_b0)
        score_a = prof_a["win"] + 0.5 * prof_a["draw"]
        return {
            "score_a": score_a,
            "win_a": prof_a["win"],
            "loss_a": prof_a["loss"],
            "draw": prof_a["draw"],
            "profile_a": prof_a,
            "profile_b": prof_b,
        }


def evaluate_matchup(
    env: JaxComEnv,
    env_params: EnvParams,
    pol_a: PolicySpec,
    pol_b: PolicySpec,
    num_games: int = 64,
    seed: int = 1000,
    greedy_eval: bool = False,
) -> Dict[str, Any]:
    return MatchupEvaluator(env, env_params, greedy_eval=greedy_eval).evaluate(pol_a, pol_b, num_games, seed)


def compute_cross_play_matrix(
    env: JaxComEnv,
    env_params: EnvParams,
    policies: List[PolicySpec],
    num_games: int = 64,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate all pairs of policies using cached JIT runners + compute Elo, Nash, alpha-Rank."""
    evaluator = MatchupEvaluator(env, env_params)
    m = len(policies)
    payoff = np.full((m, m), 0.5, dtype=np.float64)
    win_mat = np.full((m, m), 0.5, dtype=np.float64)
    profiles_accum: List[List[Dict[str, float]]] = [[] for _ in range(m)]

    for i in range(m):
        for j in range(i + 1, m):
            res = evaluator.evaluate(policies[i], policies[j], num_games=num_games, seed=seed + i * 100 + j)
            payoff[i, j] = res["score_a"]
            payoff[j, i] = 1.0 - res["score_a"]
            win_mat[i, j] = res["win_a"]
            win_mat[j, i] = res["loss_a"]
            profiles_accum[i].append(res["profile_a"])
            profiles_accum[j].append(res["profile_b"])
            if verbose:
                print(
                    f"  [Matchup] {policies[i].name:16s} vs {policies[j].name:16s} -> "
                    f"score={res['score_a']:.3f} (W={res['win_a']:.2f} D={res['draw']:.2f} L={res['loss_a']:.2f}) "
                    f"turns={res['profile_a']['turns']:.1f}",
                    flush=True,
                )

    avg_profiles = {}
    for i, pol in enumerate(policies):
        keys = profiles_accum[i][0].keys()
        avg_profiles[pol.name] = {k: float(np.mean([d[k] for d in profiles_accum[i]])) for k in keys}

    elo = compute_elo(payoff)
    nash = compute_nash_equilibrium(payoff)
    alpha_rank = compute_alpha_rank(payoff, alpha=5.0, m_pop=50)

    return {
        "names": [p.name for p in policies],
        "payoff": payoff,
        "win_matrix": win_mat,
        "elo": elo,
        "nash": nash,
        "alpha_rank": alpha_rank,
        "profiles": avg_profiles,
    }


def compute_elo(payoff: np.ndarray, n_iters: int = 1000, lr: float = 0.05) -> np.ndarray:
    m = payoff.shape[0]
    r = np.zeros(m, dtype=np.float64)
    for _ in range(n_iters):
        diff = r[:, None] - r[None, :]
        pred = 1.0 / (1.0 + np.exp(-diff))
        grad = np.sum(payoff - pred, axis=1)
        r += lr * grad
        r -= np.mean(r)
    return 1000.0 + r * (400.0 / np.log(10.0))


def compute_nash_equilibrium(payoff: np.ndarray, n_iters: int = 5000, eta: float = 0.2) -> np.ndarray:
    m = payoff.shape[0]
    a_mat = payoff - 0.5
    w = np.ones(m, dtype=np.float64) / m
    avg_w = np.zeros(m, dtype=np.float64)
    for _ in range(n_iters):
        u = a_mat @ w
        w = w * np.exp(eta * u)
        w /= np.sum(w)
        avg_w += w
    return avg_w / n_iters


def compute_alpha_rank(payoff: np.ndarray, alpha: float = 5.0, m_pop: int = 50) -> np.ndarray:
    k = payoff.shape[0]
    if k == 1:
        return np.array([1.0])
    trans = np.zeros((k, k), dtype=np.float64)
    eta = 1.0 / (k - 1)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            diff = payoff[j, i] - payoff[i, i]
            if abs(diff) < 1e-12:
                rho = 1.0 / m_pop
            else:
                num = 1.0 - np.exp(-alpha * diff)
                den = 1.0 - np.exp(-alpha * m_pop * diff)
                rho = num / den if abs(den) > 1e-15 else (1.0 if diff > 0 else 0.0)
            trans[i, j] = eta * rho
        trans[i, i] = 1.0 - np.sum(trans[i])

    pi = np.ones(k, dtype=np.float64) / k
    for _ in range(2000):
        pi = pi @ trans
    pi = np.maximum(pi, 0.0)
    return pi / np.sum(pi)
