"""PPO on jaxcom.fastrl (same loss as jaxcom/agents/ppo.py without its reward shaping / KL anchor / PFSP league).
Usage: python -m jaxcom.fastrl.examples.ppo [num_envs] [num_steps] [num_chunks] [chunk] [opponent]"""
from __future__ import annotations
import sys
import jax, jax.numpy as jnp, optax
from flax.training.train_state import TrainState
from jaxcom.fastrl import (
    B8192_DEFAULTS,
    gather_packed_mb,
    make_async_train,
    make_collector,
    make_train,
    pack_learner_indices,
    pack_learner_ticks,
    seq_apply,
    turn_gae,
)
from jaxcom.fastrl.loop import Algo

_PPO_KEEP_KEYS = ("obs", "act", "logp", "val", "adv", "ret", "lrn_carry")


def masked_lp_ent(lg, a, mask):
    lsm = jax.nn.log_softmax(jnp.where(mask, lg, -1e9))
    p = jnp.exp(lsm)
    return jnp.take_along_axis(lsm, a[..., None], -1)[..., 0], -jnp.sum(jnp.where(mask, p * lsm, 0.0), -1)


def make_ppo(net, sample_obs, hidden_dim, lr=4e-4, epochs=1, minibatches=16, pack_len=8, pack_frac=0.8,
             gamma=0.997, lam=0.97, clip=0.2, vf_coef=0.5, ent_coef=0.003, recurrent=False, init_params=None,
             lazy_pack=True):
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5))   # one object: no re-jit per init

    def init(rng):
        p = init_params if init_params is not None else net.init(
            rng, sample_obs, jnp.zeros((1, hidden_dim)), jnp.zeros((1,), bool))
        return TrainState.create(apply_fn=net.apply, params=p, tx=tx)

    def update(ts, b, rng):
        adv, ret = turn_gae(b["rew"], b["done"], b["val"], b["is_lrn"], b["last_val"], gamma, lam)
        b_full = dict(b, adv=adv, ret=ret)
        if lazy_pack:
            meta = pack_learner_indices(b_full, pack_len, pack_frac, minibatches)
            R = meta["rows"]
            drop = meta["drop"]
        else:
            s = pack_learner_ticks(b_full, pack_len, pack_frac, minibatches, keep_keys=_PPO_KEEP_KEYS)
            R = s["valid"].shape[1]
            drop = s["drop"]

        def loss_fn(p, m):
            lg, v = seq_apply(net.apply, p, m, recurrent)
            w = m["valid"].astype(jnp.float32); den = jnp.maximum(w.sum(), 1.0)
            a = m["adv"]; mu = (a * w).sum() / den
            a = (a - mu) / jnp.sqrt((((a - mu) ** 2) * w).sum() / den + 1e-8)
            lp, ent = masked_lp_ent(lg, m["act"], m["obs"]["action_mask"])
            ratio = jnp.exp(lp - m["logp"])
            pg = (jnp.maximum(-a * ratio, -a * jnp.clip(ratio, 1 - clip, 1 + clip)) * w).sum() / den
            vc = m["val"] + jnp.clip(v - m["val"], -clip, clip)
            vf = 0.5 * (jnp.maximum((v - m["ret"]) ** 2, (vc - m["ret"]) ** 2) * w).sum() / den
            kl = (((ratio - 1) - (lp - m["logp"])) * w).sum() / den
            return pg + vf_coef * vf - ent_coef * (ent * w).sum() / den, (pg, vf, (ent * w).sum() / den, kl)

        def epoch(c, k):
            ts = c
            perm = jax.random.permutation(k, R).reshape(minibatches, -1)

            def mb(ts, ids):
                if lazy_pack:
                    m = gather_packed_mb(b_full, meta, ids, keep_keys=_PPO_KEEP_KEYS)
                else:
                    m = jax.tree_util.tree_map(lambda x: x[:, ids] if hasattr(x, "ndim") and x.ndim >= 2 else x, s)
                (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(ts.params, m)
                return ts.apply_gradients(grads=g), aux
            return jax.lax.scan(mb, ts, perm)
        ts, aux = jax.lax.scan(epoch, ts, jax.random.split(rng, epochs))
        return ts, dict(pg_loss=aux[0].mean(), vf_loss=aux[1].mean(), entropy=aux[2].mean(),
                        approx_kl=aux[3].mean(), pack_drop=drop)

    return Algo(init, lambda ts: ts.params, update)


if __name__ == "__main__":
    import time
    sys.path.insert(0, "scripts")
    from ar_train import make_stage5_v16_params
    from jaxcom.rules import load_openxcom_rules
    from jaxcom.env import JaxComEnv
    from jaxcom.agents.networks import TacticalActorCritic
    d = B8192_DEFAULTS
    E, T, NC, CH = (int(x) for x in (sys.argv[1:5] + [str(d["num_envs"]), str(d["num_steps"]), "4", str(d["chunk"])][len(sys.argv[1:5]):]))
    opp = sys.argv[5] if len(sys.argv) > 5 else d["opponent"]
    env = JaxComEnv(height=40, width=40, units_per_team=8, enable_fow=True)
    P = make_stage5_v16_params(load_openxcom_rules())
    import os
    if os.environ.get("FULL"):   # full single-floor game
        P = P.replace(**{f: True for f in P.__dataclass_fields__ if f.startswith("enable_") and "multi_storey" not in f and "elevation" not in f})
    hdim = int(os.environ.get("HDIM", d["hidden_dim"]))
    net = TacticalActorCritic(num_actions=env.num_actions, hidden_dim=hdim, use_gru=True,
                              memory_type=os.environ.get("MEM", "gru"), use_asymmetric_critic=True)
    obs1, _ = env.reset(jax.random.PRNGKey(0), P)
    algo = make_ppo(
        net, jax.tree_util.tree_map(lambda x: x[None], obs1), hdim,
        lr=float(os.environ.get("LR", d["lr"])),
        epochs=int(os.environ.get("EPOCHS", d["epochs"])),
        minibatches=int(os.environ.get("MB", d["minibatches"])),
        pack_len=int(os.environ.get("PACK_LEN", min(T, d["pack_len"]))),
        pack_frac=float(os.environ.get("PACK_FRAC", d["pack_frac"])),
        lazy_pack=os.environ.get("LAZY_PACK", "1") != "0",
    )
    col = make_collector(env, net.apply, E, T, hdim, opponent=opp, obs_dtype=os.environ.get("OBS_DTYPE", d["obs_dtype"]))
    if os.environ.get("OVERLAP"):
        train, _ = make_async_train(col, algo, P, chunk=CH, opp_refresh=10 if opp == "frozen" else 0,
                                    use_thread=os.environ.get("OVERLAP_THREAD", "1") != "0")
    else:
        train, _ = make_train(col, algo, P, chunk=CH, opp_refresh=10 if opp == "frozen" else 0)
    def log(i, m, el):
        print(f"chunk {i} t={el:.1f}s " + " ".join(f"{k}={float(v[-1]):.4f}" for k, v in m.items()), flush=True)
    t0 = time.time(); train(jax.random.PRNGKey(1), 1, log=log); t1 = time.time()
    train(jax.random.PRNGKey(2), NC, log=log); t2 = time.time()
    print(f"RESULT fastrl_ppo E={E} T={T} opp={opp} sps={E * T * CH * NC / (t2 - t1):.0f} "
          f"compile+1chunk={t1 - t0:.1f}s", flush=True)
