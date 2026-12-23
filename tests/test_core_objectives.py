import jax, jax.numpy as jnp, numpy as np
from jaxcom.core_config import make_core_env_params
from jaxcom import core_objectives as O


def _mk(preset, **kw):
    env, p = make_core_env_params(preset, height=20, width=20, units_per_team=4, map_gen="buildings", **kw)
    obs, st = jax.jit(env.reset)(jax.random.PRNGKey(3), p)
    return env, p, obs, st


def _victory(env, p, st):
    return env._apply_victory(jnp.bool_(False), jnp.int32(-1), st, jnp.zeros(2), p)


def _into_zone(st, uids):
    zy, zx = np.nonzero(np.asarray(st.core_obj_zone))
    pos = st.unit_pos
    for i, u in enumerate(uids):
        pos = pos.at[u].set(jnp.array([zy[i], zx[i]]))
    return st.replace(unit_pos=pos)


def test_off_by_default():
    env, p, obs, st = _mk("core_hard")
    assert st.core_obj_zone is None and obs["spatial"].shape[-1] == 13


def test_extract():
    env, p, obs, st = _mk("core_v4_extract")
    assert obs["spatial"].shape[-1] == 14 and bool(st.core_obj_zone.any())
    assert not bool(_victory(env, p, _into_zone(st, [0]))[0].done)
    s, r = _victory(env, p, _into_zone(st, [0, 1]))
    assert bool(s.done) and int(s.winner) == 0 and float(r[0]) > 0 > float(r[1])


def test_defend_counts_rounds_and_resets():
    env, p, obs, st = _mk("core_v4_defend", core_obj_turns=2)
    s = _into_zone(st, [0])
    for turn, ctr, done in ((1, 0, False), (2, 1, False), (3, 1, False), (4, 2, True)):
        s, _ = _victory(env, p, s.replace(turn_count=jnp.int32(turn)))
        assert int(s.core_obj_ctr[0]) == ctr and bool(s.done) == done
    s = _into_zone(st, [0]).replace(turn_count=jnp.int32(2))
    s, _ = _victory(env, p, s)
    s = _into_zone(s, [0, 5]).replace(turn_count=jnp.int32(4))  # contested
    assert int(_victory(env, p, s)[0].core_obj_ctr[0]) == 0


def test_capture():
    env, p, obs, st = _mk("core_v4_capture")
    dead = st.unit_alive.at[5].set(False)
    s, _ = _victory(env, p, st.replace(unit_alive=dead, unit_stun=st.unit_stun.at[5].set(99)))
    assert bool(s.done) and int(s.winner) == 0
    s, _ = _victory(env, p, st.replace(unit_alive=dead, unit_hp=st.unit_hp.at[5].set(0)))
    assert not bool(s.done)
    s, _ = _victory(env, p, st.replace(unit_alive=st.unit_alive.at[4:].set(False), unit_hp=st.unit_hp.at[4:].set(0)))
    assert bool(s.done) and int(s.winner) == 2


def _play_end_turns(env, p, s, n_steps):
    step = jax.jit(env.step)
    for i in range(n_steps):
        _, s, r, done, _ = step(jax.random.PRNGKey(i), s, jnp.int32(env.end_turn_action), p)
        if bool(done):
            return i + 1, s, r
    return None, s, r


def test_wins_through_env_step():
    env, p, _, st = _mk("core_v4_extract")
    n, s, r = _play_end_turns(env, p, _into_zone(st, [0, 1]), 3)
    assert n == 1 and int(s.winner) == 0 and float(r[0]) > 0
    env, p, _, st = _mk("core_v4_defend", core_obj_turns=3)
    n, s, r = _play_end_turns(env, p, _into_zone(st, [0]), 10)
    assert n == 6 and int(s.winner) == 0 and bool(s.unit_alive.all())  # 3 full rounds, nobody killed
