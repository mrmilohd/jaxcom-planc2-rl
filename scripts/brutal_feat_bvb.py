"""Count per-game Brutal feature use on core_v4_full, Brutal vs Brutal (core_brutal_feat on vs off)."""
import sys, time, jax, jax.numpy as jnp, numpy as np
from jaxcom.core_config import make_core_env_params
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.state import TILE_DOOR_CLOSED
B, T = int(sys.argv[1]), int(sys.argv[2])
for feat in (True, False):
    env, p = make_core_env_params("core_v4_full"); p = p.replace(core_brutal_feat=feat)
    n, k = env.units_per_team, env.actions_per_unit
    names = dict(move=range(0, 8), turn=range(8, 10), kneel=[10], shot=range(11, 11 + 3 * n), he=range(11 + 3 * n, 11 + 4 * n),
                 reload=[11 + 4 * n], flare=[12 + 4 * n], melee=[13 + 4 * n], medikit=[14 + 4 * n], prox=[15 + 4 * n])
    lut = np.full(k, -1)
    for i, (_, r) in enumerate(names.items()):
        lut[list(r)] = i
    lut = jnp.asarray(lut)
    keys = jax.random.split(jax.random.PRNGKey(7), B)
    _, st = jax.vmap(lambda kk: env.reset(kk, p))(keys)
    doors0 = jax.vmap(lambda s: jnp.sum(s.terrain == TILE_DOOR_CLOSED))(st)

    def one(carry, _):
        s, cnt, kk = carry
        kk, k1, k2 = jax.random.split(kk, 3)
        a, tt = brutal_ai_action(env, k1, s, p, return_throw_tile=True)
        live = ~s.done
        slot = jnp.where(a == env.end_turn_action, -1, lut[a % k])
        cnt = cnt + live * (jnp.arange(len(names)) == slot)
        s2 = env.step(k2, s, a, p, brutal_think=True, throw_tile=tt)[1]
        s2 = jax.tree_util.tree_map(lambda x, y: jnp.where(s.done, x, y) if hasattr(x, "shape") and x.shape == y.shape else y, s, s2)
        return (s2, cnt, kk), None

    @jax.jit
    def run(st, keys):
        def g(s, kk):
            (s, c, _), _ = jax.lax.scan(one, (s, jnp.zeros(len(names), jnp.int32), kk), None, length=T)
            return s, c
        return jax.vmap(g)(st, keys)

    t0 = time.time(); sf, c = run(st, keys); c = np.asarray(c)
    doors_opened = np.asarray(doors0 - jax.vmap(lambda s: jnp.sum(s.terrain == TILE_DOOR_CLOSED))(sf))
    print(f"feat={feat} B={B} T={T} done={int(sf.done.sum())}/{B} {time.time()-t0:.0f}s  per-game mean:", flush=True)
    print("  " + "  ".join(f"{nm}={c[:, i].mean():.2f}" for i, nm in enumerate(names)) + f"  doors_opened={doors_opened.mean():.2f}"
          + f"  prox_placed={float(np.asarray(sf.stats.prox_mines_placed).sum(-1).mean()):.2f}", flush=True)
