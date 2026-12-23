"""Opponent policies for the fast collector.

An opponent is fn(opp_params, obs, carry, done, st, key, need) -> (action[int32, E], new_carry[E, H]).
`need` marks envs where the opponent acts; bots run on a gathered sub-batch of those envs only (bit-identical
actions for every env that needs one), network opponents through compact_apply.
kinds: "brutal", "greedy", "tactical", "openxcom" (scripted bots, carry passes through), "frozen" (a Flax net with
its own params, e.g. a past copy of the learner / a PFSP pool entry), "self" (handled by the collector: same
forward as the learner, no extra cost)."""
from __future__ import annotations
import jax
import jax.numpy as jnp


def bot_where_needed(batch_fn, keys, st, env_params, need, frac=5 / 8, masks=None):
    """masks (R5.1): optional (E, A) obs["action_mask"] of st; batch_fn then takes (keys, st, masks, env_params)."""
    n = need.shape[0]
    k = max(1, min(n, (5 * n + 7) // 8)) if frac == 5 / 8 else max(1, min(n, int(frac * n + 0.999)))
    if k >= n:
        return (batch_fn(keys, st, env_params) if masks is None else batch_fn(keys, st, masks, env_params)).astype(jnp.int32)

    def _compact(_):
        idx = jnp.nonzero(need, size=k, fill_value=n)[0]
        idx_c = jnp.minimum(idx, n - 1)
        st_k = jax.tree_util.tree_map(lambda x: x[idx_c], st)
        a_k = (batch_fn(keys[idx_c], st_k, env_params) if masks is None
               else batch_fn(keys[idx_c], st_k, masks[idx_c], env_params)).astype(jnp.int32)
        return jnp.zeros((n,), jnp.int32).at[idx].set(a_k, mode="drop")

    return jax.lax.cond(jnp.sum(need.astype(jnp.int32)) <= k, _compact,
                        lambda _: (batch_fn(keys, st, env_params) if masks is None
                                   else batch_fn(keys, st, masks, env_params)).astype(jnp.int32), None)


def compact_apply(apply_fn, prm, obs, carry, done, need):
    """apply_fn(prm, obs, carry, done) -> (logits, value, carry) only on envs with need=True (5/8 sub-batch, full
    batch if more need it). Rows with need=False: logits = uniform over legal actions, value 0, carry unchanged."""
    n = need.shape[0]
    k = max(1, min(n, (5 * n + 7) // 8))
    if k >= n:
        return apply_fn(prm, obs, carry, done)

    def _compact(_):
        idx = jnp.nonzero(need, size=k, fill_value=n)[0]
        idx_c = jnp.minimum(idx, n - 1)
        lg_k, v_k, c_k = apply_fn(prm, jax.tree_util.tree_map(lambda x: x[idx_c], obs), carry[idx_c], done[idx_c])
        lg = jnp.zeros((n,) + lg_k.shape[1:], lg_k.dtype).at[idx].set(lg_k, mode="drop")
        lg = jnp.where(need[:, None], lg, jnp.where(obs["action_mask"], 0.0, jnp.float32(-1e9)).astype(lg.dtype))
        return lg, jnp.zeros((n,), v_k.dtype).at[idx].set(v_k, mode="drop"), carry.at[idx].set(c_k, mode="drop")

    return jax.lax.cond(jnp.sum(need.astype(jnp.int32)) <= k, _compact,
                        lambda _: apply_fn(prm, obs, carry, done), None)


def make_opponent(kind: str, env, apply_fn=None):
    if kind == "self":
        return None
    if kind == "frozen":
        assert apply_fn is not None

        def _frozen(opp_params, obs, carry, done, st, env_params, key, need):
            lg, _, nc = compact_apply(apply_fn, opp_params, obs, carry, done, need)
            return jax.random.categorical(key, lg).astype(jnp.int32), nc
        return _frozen
    if kind == "brutal":
        from jaxcom.bots.brutal_ai import brutal_ai_action as f
    elif kind == "openxcom":
        from jaxcom.bots.ai_module import openxcom_ai_action as f
    elif kind == "greedy":
        from jaxcom.bots.heuristic import greedy_bot_action as f
    elif kind == "tactical":
        from jaxcom.bots.heuristic import tactical_bot_action as f
    else:
        raise ValueError(kind)
    # R5.1: reuse obs["action_mask"] (computed by env.step/reset on this exact st) instead of recomputing it.
    batch = jax.vmap(lambda k, s, m, p: f(env, k, s, p, action_mask=m), in_axes=(0, 0, 0, None))

    def _bot(opp_params, obs, carry, done, st, env_params, key, need):
        keys = jax.random.split(key, need.shape[0])
        return bot_where_needed(batch, keys, st, env_params, need, masks=obs["action_mask"]), carry
    return _bot
