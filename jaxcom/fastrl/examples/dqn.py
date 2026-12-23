"""Double DQN on jaxcom.fastrl: GPU replay of packed learner-tick rows, epsilon-greedy over the masked 401 actions,
double-Q target with a periodically refreshed target net. Same fast collector / opponent wrapper / jitted loop as
the PPO and REINFORCE examples. The Q-values are the policy-head logits of TacticalActorCritic (value head unused).
A transition is (learner tick j -> the same env's next learner tick j+1 inside a packed row); its reward is the
learner's reward on tick j plus every opponent-tick reward until j+1 (undiscounted within the opponent turn, like
turn_gae), and it is terminal if an episode ended in between.
Usage: python -m jaxcom.fastrl.examples.dqn [num_envs] [num_steps] [num_chunks] [chunk] [replay_updates]"""
from __future__ import annotations
import sys
import jax, jax.numpy as jnp, optax
from flax import struct
from typing import Any
from jaxcom.fastrl import make_collector, pack_learner_ticks, seq_apply, make_train
from jaxcom.fastrl.loop import Algo


def eps_greedy(eps):
    def f(key, lg):
        k1, k2 = jax.random.split(key)
        legal = lg > -1e8
        rand = jax.random.categorical(k1, jnp.where(legal, 0.0, -1e9))
        return jnp.where(jax.random.uniform(k2, lg.shape[:1]) < eps, rand, jnp.argmax(lg, -1))
    return f


def turn_returns(rew, done, is_lrn):
    """G_t = r_t + sum of following opponent-tick rewards until the next learner tick; D_t = episode ended between."""
    def body(c, xs):
        g_n, d_n, il_n = c
        r, d, il = xs
        cont = (~d) & (~il_n)
        g = r + jnp.where(cont, g_n, 0.0)
        dd = d | (cont & d_n)
        return (g, dd, il), (g, dd)
    z = jnp.zeros_like(rew[0])
    _, (g, d) = jax.lax.scan(body, (z, jnp.zeros_like(done[0]), jnp.ones_like(is_lrn[0])), (rew, done, is_lrn), reverse=True)
    return g, d


@struct.dataclass
class DQNState:
    params: Any
    target: Any
    opt: Any
    buf: Any
    ptr: jnp.ndarray
    full: jnp.ndarray
    step: jnp.ndarray


def make_dqn(net, sample_obs, hidden_dim, rows_per_update, replay_updates=2, lr=1e-4, gamma=0.997,
             pack_len=16, pack_frac=0.8, batch_rows=256, grad_steps=2, target_every=20):
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    cap = rows_per_update * replay_updates

    def init(rng):
        p = net.init(rng, sample_obs, jnp.zeros((1, hidden_dim)), jnp.zeros((1,), bool))
        L = pack_len
        z = lambda shp, dt: jnp.zeros((L, cap) + tuple(shp), dt)
        obs = {k: z(v.shape[1:], jnp.float16 if k in ("spatial", "priv_spatial") else v.dtype) for k, v in sample_obs.items()}
        buf = dict(obs=obs, act=z((), jnp.int32), done_prev=z((), bool), is_lrn=z((), bool),
                   lrn_carry=z((hidden_dim,), jnp.float32), G=z((), jnp.float32), D=z((), bool),
                   valid=z((), bool), load=z((), bool), od=z((), bool), dp=z((), bool))
        return DQNState(p, jax.tree_util.tree_map(jnp.copy, p), tx.init(p), buf, jnp.int32(0), jnp.bool_(False), jnp.int32(0))

    def update(st, b, rng):
        g, d = turn_returns(b["rew"], b["done"], b["is_lrn"])
        b2 = {k: b[k] for k in ("obs", "act", "done_prev", "is_lrn", "lrn_carry")}
        b2.update(G=g, D=d)
        s = pack_learner_ticks(b2, pack_len, pack_frac)
        s = {k: v for k, v in s.items() if k != "drop"}
        buf = st.buf
        R = s["valid"].shape[1]
        ptr = st.ptr
        buf = jax.tree_util.tree_map(lambda B, x: jax.lax.dynamic_update_slice_in_dim(B, x, ptr, axis=1), buf, s)
        n_fill = jnp.where(st.full | (ptr + R >= cap), cap, ptr + R)
        new_ptr = (ptr + R) % cap

        def loss_fn(p, tgt, m):
            q, _ = seq_apply(net.apply, p, m, recurrent=False)            # (L, N, A) masked logits = Q
            qn_t, _ = seq_apply(net.apply, tgt, m, recurrent=False)
            q_sa = jnp.take_along_axis(q, m["act"][..., None], -1)[..., 0][:-1]
            a_star = jnp.argmax(jax.lax.stop_gradient(q[1:]), -1)          # double-Q: online argmax
            q_next = jnp.take_along_axis(qn_t[1:], a_star[..., None], -1)[..., 0]
            y = m["G"][:-1] + gamma * (1.0 - m["D"][:-1].astype(jnp.float32)) * q_next
            pair = m["valid"][:-1] & m["valid"][1:] & (~m["load"][1:])     # same env, consecutive learner ticks
            w = pair.astype(jnp.float32)
            td = q_sa - jax.lax.stop_gradient(y)
            return jnp.sum(optax.huber_loss(td) * w) / jnp.maximum(w.sum(), 1.0), jnp.sum(jnp.abs(td) * w) / jnp.maximum(w.sum(), 1.0)

        def gstep(c, k):
            p, o = c
            ids = jax.random.randint(k, (batch_rows,), 0, n_fill)
            m = jax.tree_util.tree_map(lambda x: x[:, ids], buf)
            (l, td), gr = jax.value_and_grad(loss_fn, has_aux=True)(p, st.target, m)
            up, o = tx.update(gr, o, p)
            return (optax.apply_updates(p, up), o), (l, td)
        (p, o), (l, td) = jax.lax.scan(gstep, (st.params, st.opt), jax.random.split(rng, grad_steps))
        step = st.step + 1
        tgt = jax.tree_util.tree_map(lambda a, t: jnp.where(step % target_every == 0, a, t), p, st.target)
        return DQNState(p, tgt, o, buf, new_ptr, st.full | (ptr + R >= cap), step), dict(loss=l.mean(), td=td.mean(), replay_rows=n_fill.astype(jnp.float32))

    return Algo(init, lambda st: st.params, update)


if __name__ == "__main__":
    import time, os
    sys.path.insert(0, "scripts")
    from ar_train import make_stage5_v16_params
    from jaxcom.rules import load_openxcom_rules
    from jaxcom.env import JaxComEnv
    from jaxcom.agents.networks import TacticalActorCritic
    E, T, NC, CH, RU = (int(x) for x in (sys.argv[1:6] + ["1024", "16", "4", "1", "2"][len(sys.argv[1:6]):]))
    env = JaxComEnv(height=40, width=40, units_per_team=8, enable_fow=True)
    P = make_stage5_v16_params(load_openxcom_rules())
    if os.environ.get("FULL"):
        P = P.replace(**{f: True for f in P.__dataclass_fields__ if f.startswith("enable_") and "multi_storey" not in f and "elevation" not in f})
    net = TacticalActorCritic(num_actions=env.num_actions, hidden_dim=256, use_gru=True,
                              memory_type=os.environ.get("MEM", "gru"), use_asymmetric_critic=True)
    obs1, _ = env.reset(jax.random.PRNGKey(0), P)
    rows = -(-int(0.8 * E * T) // 16)
    algo = make_dqn(net, jax.tree_util.tree_map(lambda x: x[None], obs1), 256, rows, replay_updates=RU)
    col = make_collector(env, net.apply, E, T, 256, opponent="brutal", sample_fn=eps_greedy(0.1))
    train, _ = make_train(col, algo, P, chunk=CH)
    log = lambda i, m, el: print(f"chunk {i} t={el:.1f}s loss={float(m['loss'][-1]):.4f} td={float(m['td'][-1]):.3f} win={float(m['win_rate'][-1]):.3f}", flush=True)
    t0 = time.time(); train(jax.random.PRNGKey(1), 1, log=log); t1 = time.time()
    train(jax.random.PRNGKey(2), NC, log=log); t2 = time.time()
    print(f"RESULT fastrl_dqn E={E} T={T} sps={E * T * CH * NC / (t2 - t1):.0f} compile+1chunk={t1 - t0:.1f}s", flush=True)
