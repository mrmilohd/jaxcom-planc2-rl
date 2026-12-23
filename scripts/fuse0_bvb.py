"""Brutal-vs-Brutal (core_v4_full_fair, core_brutal_full) rollout: fuse-0 grenades stored, then exploding at END_TURN.
usage: fuse0_bvb.py B TMAX CHUNK"""
import sys, time, jax, jax.numpy as jnp, numpy as np
from jaxcom.core_config import make_core_env_params
from jaxcom.bots.brutal_ai import brutal_ai_action

B, TMAX, CH = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
env, p = make_core_env_params("core_v4_full_fair", core_brutal_full=True)
assert p.core_cpp_rules and p.core_brutal_full


def one(carry, _):
    s, kk = carry
    kk, k1, k2 = jax.random.split(kk, 3)
    a = brutal_ai_action(env, k1, s, p); a = a[0] if isinstance(a, tuple) else a
    s2 = env.step(k2, s, a, p, brutal_think=True)[1]
    s2 = jax.tree_util.tree_map(lambda x, y: jnp.where(s.done, x, y) if hasattr(x, "shape") and x.shape == y.shape else y, s, s2)
    g0 = jnp.sum(s.core_gren_fuse == 0); g1 = jnp.sum(s2.core_gren_fuse == 0)
    hp0 = jnp.sum(jnp.where(s.unit_alive, s.unit_hp, 0)); hp1 = jnp.sum(jnp.where(s2.unit_alive, s2.unit_hp, 0))
    et = (s2.active_team != s.active_team) & (~s.done)
    out = jnp.stack([g0, g1, et.astype(jnp.int32), hp0 - hp1, (~s.done).astype(jnp.int32),
                     jnp.sum(s.unit_alive) - jnp.sum(s2.unit_alive)])
    return (s2, kk), out


_, st = jax.vmap(lambda kk: env.reset(kk, p))(jax.random.split(jax.random.PRNGKey(21), B))


@jax.jit
def chunk(st, keys):
    def g(s, kk):
        (s, kk), ys = jax.lax.scan(one, (s, kk), None, length=CH)
        return s, kk, ys
    return jax.vmap(g)(st, keys)


keys = jax.random.split(jax.random.PRNGKey(4), B)
t0 = time.time(); steps = 0; ys_all = []
while steps < TMAX:
    st, keys, ys = chunk(st, keys); steps += CH; ys_all.append(np.asarray(ys))
    print(f"steps={steps} done={int(st.done.sum())}/{B} {time.time()-t0:.0f}s", flush=True)
    if int(st.done.sum()) == B:
        break
Y = np.concatenate(ys_all, 1)  # (B, T, 6)
stored = ((Y[..., 1] > Y[..., 0]) & (Y[..., 2] == 0)).sum()
exploded_et = ((Y[..., 2] == 1) & (Y[..., 0] > 0) & (Y[..., 1] == 0)).sum()
dmg_et = Y[..., 3][(Y[..., 2] == 1) & (Y[..., 0] > 0)].sum()
kills_et = Y[..., 5][(Y[..., 2] == 1) & (Y[..., 0] > 0)].sum()
dangling = ((Y[..., 2] == 0) & (Y[..., 1] < Y[..., 0])).sum()  # grenade vanished without an end turn (should be 0)
leaves = [x for x in jax.tree_util.tree_leaves(st) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)]
nan = any(bool(jnp.any(~jnp.isfinite(x))) for x in leaves)
win = np.asarray(st.winner)
print(f"RESULT B={B} steps={steps} done={int(st.done.sum())} W0={int((win==0).sum())} W1={int((win==1).sum())} nan={nan}")
print(f"FUSE0 throws_stored={stored} endturn_steps_with_grenades_exploding={exploded_et} hp_lost_at_those_endturns={dmg_et} "
      f"deaths_at_those_endturns={kills_et} grenades_vanished_without_endturn={dangling} "
      f"he_thrown_total={int(np.asarray(st.stats.he_grenades_thrown).sum())} grenade_kills={int(np.asarray(st.stats.grenade_kills).sum())}")
