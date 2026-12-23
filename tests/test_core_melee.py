import jax, jax.numpy as jnp, numpy as np
from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.combat import get_action_tu_cost
from jaxcom.mechanics.core_melee import melee_slot
from jaxcom.state import TILE_OPEN


def _adjacent(preset="core_v4_melee"):
    """Unit 0 faces enemy 4 on an open map, with consistent grid and visibility."""
    env, p = make_core_env_params(preset, height=20, width=20, units_per_team=4, map_gen="buildings")
    _, st = jax.jit(env.reset)(jax.random.PRNGKey(0), p)
    pos = jnp.array([[10, 9], [1, 1], [2, 1], [3, 1], [10, 10], [1, 18], [2, 18], [3, 18]], dtype=st.unit_pos.dtype)
    grid = jnp.full_like(st.unit_grid, -1).at[pos[:, 0], pos[:, 1]].set(jnp.arange(8, dtype=st.unit_grid.dtype))
    return env, p, st.replace(
        terrain=jnp.full_like(st.terrain, TILE_OPEN), unit_pos=pos, unit_grid=grid,
        unit_facing=st.unit_facing.at[0].set(2), visible=jnp.ones_like(st.visible))


def test_mask():
    env, p, st = _adjacent()
    sl = melee_slot(4)
    m = env.get_action_mask(st, p)
    assert bool(m[sl]) and not bool(m[env.actions_per_unit + sl])
    assert not bool(env.get_action_mask(st.replace(visible=jnp.zeros_like(st.visible)), p)[sl])  # no FoW leak
    assert not bool(env.get_action_mask(st.replace(unit_tu=st.unit_tu.at[0].set(1)), p)[sl])
    env, p, st = _adjacent("core_hard")
    assert not bool(env.get_action_mask(st, p)[sl])


def test_hit_miss_cost_stun():
    env, p, st = _adjacent()
    # 25 % HP gives a real miss chance through the accuracy modifier
    st = st.replace(unit_hp=st.unit_hp.at[0].set(st.unit_max_hp[0] // 2))
    keys = jax.random.split(jax.random.PRNGKey(1), 256)
    _, s2, _, _, _ = jax.jit(jax.vmap(env.step, in_axes=(0, None, None, None)))(keys, st, jnp.int32(melee_slot(4)), p)
    cost = int(get_action_tu_cost(st.unit_max_tu[0], jnp.int32(30)))
    assert (np.asarray(s2.unit_tu[:, 0]) == int(st.unit_tu[0]) - cost).all()
    stun, hp = np.asarray(s2.unit_stun[:, 4]), np.asarray(s2.unit_hp[:, 4])
    assert (hp == int(st.unit_hp[4])).all()  # DT_STUN never touches HP
    assert 0.3 < (stun > 0).mean() < 0.7 and stun.max() <= 130
    assert (np.asarray(s2.unit_alive[:, 4]) == (stun < hp)).all()
    assert (np.asarray(s2.unit_ammo[:, 0]) == int(st.unit_ammo[0])).all()
