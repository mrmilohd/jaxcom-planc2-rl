"""Fuse-0 primed HE grenade (core_cpp_rules): lands on the ground, explodes at the thrower's END_TURN.

C++: ProjectileFlyBState.cpp:698-712 (fuseThrowEvent false -> dropItem), BattlescapeGame.cpp:585-641 (endTurn)."""
import jax, jax.numpy as jnp, numpy as np
from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_tables import precompute_core_los_bits

Y, X = 20, 8


def _arena(st, enemy):
    n = st.unit_alive.shape[0]
    terr = jnp.zeros_like(st.terrain)
    pos = jnp.stack([jnp.where(jnp.arange(n) < 8, 1, 38), 4 + 4 * (jnp.arange(n) % 8)], 1).astype(st.unit_pos.dtype)
    pos = pos.at[0].set(jnp.array([Y, X])).at[8].set(jnp.array(enemy))
    alive = jnp.zeros(n, bool).at[0].set(True).at[8].set(True).at[9].set(True)
    grid = jnp.full_like(st.unit_grid, -1).at[pos[:, 0], pos[:, 1]].set(
        jnp.where(alive, jnp.arange(n), -1).astype(st.unit_grid.dtype))
    return st.replace(
        terrain=terr, unit_pos=pos, unit_grid=grid, unit_alive=alive, core_tile_info=None, core_walk_adj=None,
        core_static_score=None, core_los_bits=precompute_core_los_bits(terr), unit_kneeling=jnp.zeros(n, bool),
        visible=jnp.ones_like(st.visible), unit_tu=st.unit_max_tu, unit_hp=jnp.full(n, 60),
        unit_max_hp=jnp.full(n, 60), unit_morale=jnp.full(n, 100).astype(st.unit_morale.dtype),
        unit_facing=jnp.where(jnp.arange(n) < 8, 2, 6).astype(st.unit_facing.dtype),
        active_team=jnp.int32(0), unit_unconscious=jnp.zeros(n, bool),
    )


def test_fuse0_grenade_waits_for_end_turn():
    env, p = make_core_env_params("core_v4_full_fair")
    p = p.replace(enable_reaction_fire=False)
    assert p.core_cpp_rules and p.core_exact_he
    _, st0 = env.reset(jax.random.PRNGKey(0), p)
    assert st0.core_gren_fuse is not None and bool(jnp.all(st0.core_gren_fuse < 0))
    st = _arena(st0, (Y, X + 4))
    n, k = env.units_per_team, env.actions_per_unit
    throw = 0 * k + 11 + 3 * n + 0  # unit slot 0 throws HE at enemy slot 0
    step = jax.jit(lambda key, s, a: env.step(key, s, a, p, return_obs=False))
    hurt_any = False
    for seed in range(6):
        _, s1, r1, _, _ = step(jax.random.PRNGKey(seed), st, jnp.int32(throw))
        assert int(s1.stats.he_grenades_thrown[0]) == 1
        stored = np.asarray(s1.core_gren_fuse) == 0
        assert stored.sum() == 1, "grenade must be stored on the ground, not detonated"
        # nobody hurt yet
        assert np.array_equal(np.asarray(s1.unit_hp), np.asarray(st.unit_hp))
        assert np.array_equal(np.asarray(s1.unit_alive), np.asarray(st.unit_alive))
        land = np.asarray(s1.core_gren_pos)[int(np.argmax(stored))]
        _, s2, r2, _, _ = step(jax.random.PRNGKey(100 + seed), s1, jnp.int32(env.end_turn_action))
        assert bool(jnp.all(s2.core_gren_fuse < 0)), "grenade must explode at END_TURN"
        assert int(s2.active_team) == 1
        hp_drop = np.asarray(s1.unit_hp) - np.asarray(s2.unit_hp)
        d = np.abs(np.asarray(st.unit_pos) - land[None, :]).max(1)
        assert np.all(hp_drop[(d > 5)] == 0)
        hurt_any |= bool(hp_drop[8] > 0)
    assert hurt_any, "blast at END_TURN never damaged the target"
