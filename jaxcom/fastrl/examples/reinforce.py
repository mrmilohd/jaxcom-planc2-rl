"""Tiny second algorithm on jaxcom.fastrl: REINFORCE with a value baseline, one gradient step per batch, learner
ticks only (packing) and no BPTT. Shows another algorithm reuses the collector / packing / jitted loop unchanged.
Usage: python -m jaxcom.fastrl.examples.reinforce [num_envs] [num_steps] [num_chunks] [chunk]"""
from __future__ import annotations
import sys
import jax, jax.numpy as jnp, optax
from flax.training.train_state import TrainState
from jaxcom.fastrl import make_collector, turn_gae, pack_learner_ticks, seq_apply, make_train
from jaxcom.fastrl.loop import Algo


def make_reinforce(net, sample_obs, hidden_dim, lr=1e-4, gamma=0.997):
    tx = optax.adam(lr)   # one object: no re-jit per init

    def init(rng):
        p = net.init(rng, sample_obs, jnp.zeros((1, hidden_dim)), jnp.zeros((1,), bool))
        return TrainState.create(apply_fn=net.apply, params=p, tx=tx)

    def update(ts, b, rng):
        _, ret = turn_gae(b["rew"], b["done"], b["val"], b["is_lrn"], b["last_val"], gamma, 1.0)  # MC return
        s = pack_learner_ticks(dict(b, ret=ret), pack_len=8, pack_frac=0.8,
                               keep_keys=("obs", "act", "ret", "lrn_carry"))

        def loss(p):
            lg, v = seq_apply(net.apply, p, s, recurrent=False)
            w = s["valid"].astype(jnp.float32); den = jnp.maximum(w.sum(), 1.0)
            lp = jnp.take_along_axis(jax.nn.log_softmax(lg), s["act"][..., None], -1)[..., 0]
            adv = jax.lax.stop_gradient(s["ret"] - v)
            return (-(lp * adv) * w).sum() / den + 0.5 * (((s["ret"] - v) ** 2) * w).sum() / den
        l, g = jax.value_and_grad(loss)(ts.params)
        return ts.apply_gradients(grads=g), dict(loss=l)

    return Algo(init, lambda ts: ts.params, update)


if __name__ == "__main__":
    import time
    sys.path.insert(0, "scripts")
    from ar_train import make_stage5_v16_params
    from jaxcom.rules import load_openxcom_rules
    from jaxcom.env import JaxComEnv
    from jaxcom.agents.networks import TacticalActorCritic
    E, T, NC, CH = (int(x) for x in (sys.argv[1:5] + ["8192", "8", "4", "1"][len(sys.argv[1:5]):]))
    env = JaxComEnv(height=40, width=40, units_per_team=8, enable_fow=True)
    P = make_stage5_v16_params(load_openxcom_rules())
    import os
    if os.environ.get("FULL"):   # full single-floor game
        P = P.replace(**{f: True for f in P.__dataclass_fields__ if f.startswith("enable_") and "multi_storey" not in f and "elevation" not in f})
    net = TacticalActorCritic(num_actions=env.num_actions, hidden_dim=256, use_gru=True,
                              memory_type=os.environ.get("MEM", "gru"), use_asymmetric_critic=True)
    obs1, _ = env.reset(jax.random.PRNGKey(0), P)
    algo = make_reinforce(net, jax.tree_util.tree_map(lambda x: x[None], obs1), 256)
    train, _ = make_train(make_collector(env, net.apply, E, T, 256, opponent="brutal"), algo, P, chunk=CH)
    log = lambda i, m, el: print(f"chunk {i} t={el:.1f}s loss={float(m['loss'][-1]):.4f} win={float(m['win_rate'][-1]):.3f}", flush=True)
    t0 = time.time(); train(jax.random.PRNGKey(1), 1, log=log); t1 = time.time()
    train(jax.random.PRNGKey(2), NC, log=log); t2 = time.time()
    print(f"RESULT fastrl_reinforce E={E} T={T} sps={E * T * CH * NC / (t2 - t1):.0f} compile+1chunk={t1 - t0:.1f}s", flush=True)
