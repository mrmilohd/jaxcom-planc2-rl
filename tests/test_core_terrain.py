import jax, jax.numpy as jnp, numpy as np
from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_tables import precompute_core_los_bits, precompute_core_tile_tables
from jaxcom.mechanics.core_terrain import blast_terrain, step_terrain
from jaxcom.state import TILE_FULL_WALL as W, TILE_HALF_COVER as C, TILE_OPEN as O


def test_blast_rule():
    t = jnp.zeros((20, 20), jnp.uint8).at[10, 11].set(W).at[10, 12].set(W).at[10, 7].set(C).at[10, 6].set(C)
    r = blast_terrain(t, jnp.array([10, 10]), jnp.float32(50), 20, 10)
    assert int(r[10, 11]) == C      # 40 >= 2*20
    assert int(r[10, 12]) == W      # shielded and too far
    assert int(r[10, 7]) == O       # 20 >= 2*10
    assert int(r[10, 6]) == C


def test_step_updates_tables_batched():
    env, p = make_core_env_params("core_v4_destruct", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, st = jax.jit(env.reset)(jax.random.PRNGKey(0), p)
    e = st.unit_pos[4]
    st = st.replace(terrain=st.terrain.at[e[0], jnp.where(e[1] > 10, e[1] - 1, e[1] + 1)].set(W))
    acts = jnp.array([11 + 12, 0, 11 + 12, 8])
    f = lambda a: step_terrain(st, st, p, jnp.arange(4, 8), a, 4, jnp.bool_(True))
    out = jax.jit(jax.vmap(f))(acts)
    for i, he in enumerate([1, 0, 1, 0]):
        t = out.terrain[i]
        assert bool((t != st.terrain).any()) == bool(he)
        if he:
            los = precompute_core_los_bits(t)
            info, adj, score = precompute_core_tile_tables(t, st.light_map, False, los)
            assert (out.core_los_bits[i] == los).all() and (out.core_walk_adj[i] == adj).all()
            assert (out.core_tile_info[i] == info).all() and (out.core_static_score[i] == score).all()
        else:
            assert (out.core_los_bits[i] == st.core_los_bits).all()


def test_off_by_default():
    assert make_core_env_params("core_hard")[1].core_destruct is False


def test_fov_matches_fresh_compute_with_lighting_v4():
    env, p = make_core_env_params("core_v4_destruct", height=20, width=20, units_per_team=4,
                                  core_lighting_v4=True, core_night=True)
    _, st = jax.jit(env.reset)(jax.random.PRNGKey(0), p)
    e = st.unit_pos[4]
    st = st.replace(terrain=st.terrain.at[e[0], jnp.where(e[1] > 10, e[1] - 1, e[1] + 1)].set(W))
    out = step_terrain(st, st, p, jnp.arange(4, 8), jnp.int32(11 + 12), 4, jnp.bool_(True))
    assert bool((out.terrain != st.terrain).any())
    from jaxcom.mechanics.core_tables import unit_fov_bits, unpack_bits_hw
    uv = unit_fov_bits(precompute_core_los_bits(out.terrain), st.unit_pos[:, 0] * 20 + st.unit_pos[:, 1], st.unit_facing,
                       st.unit_alive, 20, 20, core_lit_bits=st.core_lit_bits, is_night=True, core_dusk_bits=st.core_dusk_bits)
    assert (out.core_unit_vis_bits == uv).all() and (out.unit_visible == unpack_bits_hw(uv, 20, 20)).all()
