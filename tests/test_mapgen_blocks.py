"""Block map generator (map_mode 4..7): numpy/JAX parity, density, spawns, connectivity, env reset."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from jaxcom.mechanics import mapgen_blocks as M


def _seeds(k):
    s = (np.arange(k, dtype=np.uint64) * 2654435761 % (2**31)).astype(np.uint32)
    s[1::4] = M.EVAL_SEED_BASE + np.arange(len(s[1::4]), dtype=np.uint32)
    return s


@pytest.mark.parametrize("size", [40, 50, 60])
def test_parity_np_jax(size):
    seeds = _seeds(128)
    fair = np.arange(128) % 3 == 0
    f = jax.jit(jax.vmap(lambda s, fr: M.generate_block_map(s, size, size, 8, fair=fr)[:3]))
    t, a, b = (np.asarray(x) for x in f(jnp.asarray(seeds), jnp.asarray(fair)))
    for i, s in enumerate(seeds):
        r = M.generate_block_map_np(s, size, size, 8, fair=bool(fair[i]))
        assert np.array_equal(r[0], t[i]) and np.array_equal(r[1], a[i]) and np.array_equal(r[2], b[i]), (size, s)


def test_density_spawns_connectivity():
    dens = []
    for i, s in enumerate(_seeds(200)):
        fair = i % 2 == 1
        t, a, b, _ = M.generate_block_map_np(s, 40, 40, 8, fair=fair)
        dens.append((t != 0).mean())
        assert (t[a[:, 0], a[:, 1]] == 0).all() and (t[b[:, 0], b[:, 1]] == 0).all()
        assert len({tuple(x) for x in np.concatenate([a, b]).tolist()}) == 16
        assert M.reachable_share(t, a[0]) > 0.9
        # enemy spawn reachable from the player spawn (doors passable)
        tt = t.copy(); tt[b[0, 0], b[0, 1]] = 0
        n_all = M.reachable_share(tt, a[0]) * (tt != 2).sum()
        tt2 = tt.copy(); tt2[b[0, 0], b[0, 1]] = 2
        assert M.reachable_share(tt2, a[0]) * (tt2 != 2).sum() < n_all, s
        if fair:
            assert np.array_equal(b, 39 - a)
    assert 0.22 <= np.mean(dens) <= 0.35


def test_env_reset_map_mode_4():
    from jaxcom.env import JaxComEnv
    import dataclasses, sys, os


def test_core_reset_blocks():
    from jaxcom.core_config import make_core_env_params
    for g in ("blocks", "blocks_fair", "blocks_eval"):
        env, P = make_core_env_params("core_hard", map_gen=g)
        _, st = env.reset(jax.random.PRNGKey(7), P)
        t = np.asarray(st.terrain); p = np.asarray(st.unit_pos)
        assert 0.2 < (t != 0).mean() < 0.4 and (t[p[:, 0], p[:, 1]] == 0).all()
