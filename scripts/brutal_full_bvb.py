"""Brutal-vs-Brutal on core_v4_full with the full brutalThink search (core_brutal_full).

  games B T_MAX CHUNK : B games to the end (or T_MAX steps): W/L/D, NaN check, per-game feature use, doors opened.
  speed B STEPS       : ms/step at batch B, core_brutal_full on vs off.
"""
import sys, time, jax, jax.numpy as jnp, numpy as np
from jaxcom.core_config import make_core_env_params
from jaxcom.bots.brutal_ai import brutal_ai_action

mode = sys.argv[1]


def setup(full):
    env, p = make_core_env_params("core_v4_full")
    return env, p.replace(core_brutal_full=full)


def make_step(env, p, lut, n_names):
    def one(carry, _):
        s, cnt, kk = carry
        kk, k1, k2 = jax.random.split(kk, 3)
        a, tt = brutal_ai_action(env, k1, s, p, return_throw_tile=True)
        live = ~s.done
        slot = jnp.where(a == env.end_turn_action, -1, lut[a % env.actions_per_unit])
        cnt = cnt + live * (jnp.arange(n_names) == slot)
        s2 = env.step(k2, s, a, p, brutal_think=True, throw_tile=tt)[1]
        s2 = jax.tree_util.tree_map(lambda x, y: jnp.where(s.done, x, y) if hasattr(x, "shape") and x.shape == y.shape else y, s, s2)
        return (s2, cnt, kk), None
    return one


if mode == "games":
    B, TMAX, CH = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    env, p = setup(sys.argv[5] != "off" if len(sys.argv) > 5 else True)
    n, k = env.units_per_team, env.actions_per_unit
    names = dict(move=range(0, 8), turn=range(8, 10), kneel=[10], shot=range(11, 11 + 3 * n), he=range(11 + 3 * n, 11 + 4 * n),
                 reload=[11 + 4 * n], flare=[12 + 4 * n], melee=[13 + 4 * n], medikit=[14 + 4 * n], prox=[15 + 4 * n])
    lut = np.full(k, -1)
    for i, (_, r) in enumerate(names.items()):
        lut[list(r)] = i
    one = make_step(env, p, jnp.asarray(lut), len(names))
    _, st = jax.vmap(lambda kk: env.reset(kk, p))(jax.random.split(jax.random.PRNGKey(11), B))

    @jax.jit
    def chunk(st, cnt, keys):
        def g(s, c, kk):
            (s, c, kk), _ = jax.lax.scan(one, (s, c, kk), None, length=CH)
            return s, c, kk
        return jax.vmap(g)(st, cnt, keys)

    cnt = jnp.zeros((B, len(names)), jnp.int32); keys = jax.random.split(jax.random.PRNGKey(3), B)
    t0 = time.time(); steps = 0
    while steps < TMAX:
        st, cnt, keys = chunk(st, cnt, keys); steps += CH
        nd = int(st.done.sum())
        print(f"steps={steps} done={nd}/{B} {time.time()-t0:.0f}s", flush=True)
        if nd == B:
            break
    c = np.asarray(cnt); win = np.asarray(st.winner)
    leaves = [x for x in jax.tree_util.tree_leaves(st) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)]
    nan = any(bool(jnp.any(~jnp.isfinite(x))) for x in leaves)
    print(f"RESULT B={B} steps={steps} done={int(st.done.sum())} W0={int((win==0).sum())} W1={int((win==1).sum())} "
          f"D={int((win==2).sum())} ongoing={int((win==-1).sum())} nan={nan} turns_mean={float(np.asarray(st.turn_count).mean()):.1f}")
    print("per-game mean: " + "  ".join(f"{nm}={c[:, i].mean():.2f}" for i, nm in enumerate(names)))
    dop = np.asarray(st.stats.doors_opened).sum(-1)
    print(f"doors_opened per game mean={dop.mean():.2f} games_with_door_open={(dop>0).sum()}/{B} "
          f"closed_doors_at_start_mean={float(np.asarray((st.door_orig_mask)).sum((1,2)).mean()):.1f}")
else:
    B, S = int(sys.argv[2]), int(sys.argv[3])
    for full in (False, True):
        env, p = setup(full)
        one = make_step(env, p, jnp.zeros(env.actions_per_unit, jnp.int32), 1)
        _, st = jax.vmap(lambda kk: env.reset(kk, p))(jax.random.split(jax.random.PRNGKey(5), B))

        @jax.jit
        def run(st, keys):
            def g(s, kk):
                (s, _, _), _ = jax.lax.scan(one, (s, jnp.zeros(1, jnp.int32), kk), None, length=S)
                return s
            return jax.vmap(g)(st, keys)
        keys = jax.random.split(jax.random.PRNGKey(1), B)
        st = jax.block_until_ready(run(st, keys))  # compile + warm
        t0 = time.time(); st2 = jax.block_until_ready(run(st, keys)); dt = time.time() - t0
        print(f"SPEED core_brutal_full={full} B={B} steps={S}: {1000*dt/S:.1f} ms/step", flush=True)
