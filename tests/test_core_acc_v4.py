"""tests for jaxcom/mechanics/core_acc_v4.py (exact accuracy, vanilla dropoff, applyAccuracy spread, truncation)."""
import math
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jaxcom.core_config import make_core_env_params  # noqa: E402
from jaxcom.mechanics import core_acc_v4 as A  # noqa: E402
from jaxcom.state import TILE_OPEN  # noqa: E402

N_MC = int(os.environ.get("ACC_N", "4000"))


# ---------------- numpy reimplementation of the C++ (Projectile.cpp:611-760, spread mode 1)
def cpp_apply_accuracy(rng, org, tgt, accuracy):
    xd, yd, zd = abs(org[1] - tgt[1]), abs(org[0] - tgt[0]), abs(org[2] - tgt[2])
    xy = xd // 4 + yd if xd <= yd else xd + yd // 4
    xy = int(xy * 0.839)
    zs = xy // 2 + zd if xy <= zd else xy + zd // 2
    dev = int(rng.integers(0, 101) - accuracy * 100)
    dev = dev + 50 if dev >= 0 else dev + 10
    dev = max(1, int(zs * dev / 200))
    shifted = False
    for _ in range(15):
        dx = int(rng.integers(0, dev + 1)) - dev // 2
        dy = int(rng.integers(0, dev + 1)) - dev // 2
        if dx * dx + dy * dy <= (dev // 2) ** 2:
            break
        if not shifted:
            shifted = True
            dev = int(dev * 0.85)
    z = tgt[2] + int(rng.integers(0, dev // 2 + 1)) // 2 - dev // 8
    return (tgt[0] + dy, tgt[1] + dx, z)


def np_cyl_hit(org, aim, tpos, top=22.0, r=3.0):
    d = np.array(aim, float) - np.array(org, float)
    d = d / max(math.hypot(d[0], d[1]), 1.0)
    rel = np.array([tpos[0] * 16 + 8, tpos[1] * 16 + 8], float) - np.array(org[:2], float)
    along = rel @ d[:2]
    off2 = rel @ rel - along ** 2
    if off2 > r * r or along <= 0:
        return False
    t_in = along - math.sqrt(max(r * r - off2, 0.0))
    z_in, z_mid = org[2] + t_in * d[2], org[2] + along * d[2]
    return (0 <= z_in <= top) or (0 <= z_mid <= top)


def _state(dist):
    env, p = make_core_env_params("core_v4_day")
    _, st = env.reset(jax.random.PRNGKey(0), p)
    n = st.unit_alive.shape[0] // 2
    alive = jnp.zeros_like(st.unit_alive).at[0].set(True).at[n].set(True)
    pos = jnp.zeros_like(st.unit_pos).at[0].set(jnp.array([5, 5])).at[n].set(jnp.array([5, 5 + dist]))
    st = st.replace(terrain=jnp.full_like(st.terrain, TILE_OPEN), unit_alive=alive, unit_pos=pos,
                    unit_kneeling=jnp.zeros_like(st.unit_kneeling))
    return env, p, st, n


def accuracy_table(pct=60, dists=(3, 8, 15, 20), n_mc=N_MC):
    from jaxcom.mechanics.core_fire_v4 import _find_aim, core_ballistic_hit, core_mode_accuracy
    rows = []
    for d in dists:
        env, p, st, n = _state(d)
        keys = jax.random.split(jax.random.PRNGKey(d), n_mc)
        new = jax.jit(jax.vmap(lambda k: A.core_ballistic_hit_exact(k, st, 0, n, jnp.int32(pct), True)[0]))(keys)
        old_acc = core_mode_accuracy(jnp.int32(pct), st.unit_pos[0], st.unit_pos[n], jnp.int32(0))  # snap: 15-tile limit
        old = jax.jit(jax.vmap(lambda k: core_ballistic_hit(k, st, 0, n, old_acc, True)[0]))(keys)
        aim = np.floor(np.asarray(_find_aim(st, 0, n)[1])).astype(int)
        org = (5 * 16 + 8, 5 * 16 + 8, 18)
        rng = np.random.default_rng(d)
        ref = np.mean([np_cyl_hit(org, cpp_apply_accuracy(rng, org, tuple(aim), pct / 100.0), (5, 5 + d))
                       for _ in range(n_mc)])
        rows.append((d, float(np.mean(old)), float(np.mean(new)), float(ref)))
    return rows


def test_flags_and_presets():
    _, p3 = make_core_env_params("core_hard")
    assert not p3.core_acc_v4 and not p3.core_trunc_v4
    _, p4 = make_core_env_params("core_v4_day")
    assert p4.core_acc_v4 and p4.core_trunc_v4 and int(p4.max_turns) == 200


def test_firing_accuracy_cpp():
    for f, m, k, hp, mh, w in [(60, 60, False, 30, 30, 0), (55, 110, True, 20, 35, 1), (70, 35, True, 3, 40, 9)]:
        acc = (f * m) // 100
        acc = acc * 115 // 100 if k else acc
        ref = acc * max(10, 25 * hp // mh + 75 - 10 * w) // 100
        got = int(A.firing_accuracy_pct(jnp.int32(f), jnp.int32(m), jnp.bool_(k), jnp.int32(hp), jnp.int32(mh), jnp.int32(w)))
        assert got == ref


def test_no_dropoff_below_200():
    for d in (3, 8, 15, 20, 56):
        assert int(A.vanilla_dropoff_pct(jnp.int32(40), jnp.array([0, 0]), jnp.array([0, d]))) == 40
    assert int(A.vanilla_dropoff_pct(jnp.int32(40), jnp.array([0, 0]), jnp.array([0, 210]))) == 20


def test_accuracy_table_matches_cpp():
    rows = accuracy_table()
    for d, old, new, ref in rows:
        print(f"dist {d:2d}: before {old:.3f}  after {new:.3f}  C++ {ref:.3f}")
        se = math.sqrt(max(ref * (1 - ref), 0.01) / N_MC) * math.sqrt(2)
        assert abs(new - ref) < 4 * se + 0.01, (d, new, ref)


def test_truncation():
    env, p, st, n = _state(4)
    st = st.replace(turn_count=jnp.int32(p.max_turns), winner=jnp.int32(2))
    assert bool(A.is_truncated(st, p))
    r0, r1 = A.no_draw_reward_on_trunc(st, p, jnp.bool_(True), jnp.bool_(True), jnp.bool_(False),
                                       jnp.float32(-5.0), jnp.float32(-5.0))
    assert float(r0) == 0.0 and float(r1) == 0.0
    st2 = st.replace(unit_alive=st.unit_alive.at[n].set(False), winner=jnp.int32(0))
    assert not bool(A.is_truncated(st2, p))


if __name__ == "__main__":
    for r in accuracy_table():
        print("dist %2d: before %.3f after %.3f C++ %.3f" % r)


def test_trunc_bootstrap_batched():
    env, p, st, n = _state(4)
    B = 3
    bst = jax.tree_util.tree_map(lambda x: jnp.stack([x] * B), st)
    bst = bst.replace(turn_count=jnp.array([p.max_turns, 3, p.max_turns], jnp.int32), winner=jnp.array([2, -1, 2], jnp.int32))
    done = jnp.array([True, False, False])
    apply = lambda prm, obs, c, d: (None, jnp.full(d.shape, 2.0), c)
    lt = jnp.zeros(B, jnp.int32)
    c = jnp.zeros((B, 4))
    b = jax.jit(lambda s, d: A.trunc_bootstrap(env, apply, None, s, p, lt, c, c, d, 0.5))(bst, done)
    assert np.allclose(np.asarray(b), [1.0, 0.0, 0.0])
