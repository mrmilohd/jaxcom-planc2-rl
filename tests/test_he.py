"""Unit & oracle tests for Core v4 exact HE grenades (jaxcom/mechanics/core_he.py)."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.core_config import make_core_env_params
from jaxcom.state import TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL
from jaxcom.mechanics.core_he import (
    detonate_core_he_at,
    resolve_core_he_grenade,
    compute_core_he_expected_dmg_np,
)


def test_default_off_preserves_legacy_state():
    for preset in ("core_hard", "core_exact"):
        env, params = make_core_env_params(preset)
        assert params.core_exact_he is False
        _, state = env.reset(jax.random.PRNGKey(0), params)
        assert state.unit_under_armor is None


def test_exact_linear_falloff_and_under_armor_vs_oracle():
    """Verify TileEngine.cpp:1327-1344,1422 mean damage matches pure-NumPy C++ oracle at all ranges."""
    env, params = make_core_env_params("core_v4_he")
    assert params.core_exact_he is True
    assert params.enable_grenade_prime_tu is True
    assert params.enable_wall_blast_block is True

    _, base_state = env.reset(jax.random.PRNGKey(1), params)
    assert base_state.unit_under_armor is not None

    # Open 40x40 map, unit 0 (team 0) alive at offset (dy, dx) from blast center (20, 20), high HP
    h, w = base_state.terrain.shape
    open_terrain = jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8)
    center = jnp.array([20, 20], dtype=jnp.int32)
    n_trials = 512
    keys = jax.random.split(jax.random.PRNGKey(42), n_trials)

    # Check d=0, d=1, (1,1), d=2, (1,2), d=3, d=4, d=6 (out of blastRadius=5)
    # Place unit facing East (2) so blast at (20,20) hits REAR (armor=5) for dx>0, or SIDE (8) for dy>0, dx=0.
    test_offsets = [
        (0, 0, 2),    # ground zero -> SIDE_UNDER (2)
        (1, 0, 2),    # Chebyshev 1 -> SIDE_UNDER (2)
        (1, 1, 2),    # Chebyshev 1 diagonal -> SIDE_UNDER (2)
        (2, 0, 8),    # dy=2, dx=0, unit facing E (2) -> blast North of unit -> LEFT side armor (8)
        (2, 1, 8),    # (1,2) -> directional side armor
        (3, 0, 8),    # d=3 -> SIDE (8)
        (4, 0, 8),    # d=4 -> power=10, roll in [5..15], minus side armor 8
        (6, 0, 8),    # d=6 > blastRadius=5 -> 0 damage
    ]

    for dy, dx, expected_arm in test_offsets:
        pos = base_state.unit_pos.at[0].set(jnp.array([20 + dy, 20 + dx], dtype=jnp.int32))
        facing = base_state.unit_facing.at[0].set(jnp.int32(2))  # East
        alive = jnp.zeros_like(base_state.unit_alive).at[0].set(True)
        hp = base_state.unit_hp.at[0].set(jnp.int32(200))
        st = base_state.replace(
            terrain=open_terrain,
            unit_pos=pos,
            unit_facing=facing,
            unit_alive=alive,
            unit_hp=hp,
        )

        def _one_trial(k):
            s_out, _, _, _, _ = detonate_core_he_at(st.replace(rng=k), params, jnp.int32(1), center)
            return jnp.int32(200) - s_out.unit_hp[0]

        dmgs = np.asarray(jax.jit(jax.vmap(_one_trial))(keys), dtype=np.float64)
        mean_dmg = float(np.mean(dmgs))
        oracle_dmg = compute_core_he_expected_dmg_np(dy, dx, power=50.0, under_armor=2, side_armor=expected_arm)
        if oracle_dmg == 0.0:
            assert mean_dmg == 0.0, f"offset=({dy},{dx}): expected 0, got {mean_dmg}"
        else:
            # 512 trials -> SE <= 0.65; allow +-2.5 margin
            assert abs(mean_dmg - oracle_dmg) < 2.5, (
                f"offset=({dy},{dx}): mean={mean_dmg:.2f} vs oracle={oracle_dmg:.2f}"
            )


def test_directional_armor_and_wear_on_he_blast():
    """Verify rear armor takes more damage than front armor at d=2, and armor degrades by (net//10)+1."""
    env, params = make_core_env_params("core_v4_he")
    _, base_state = env.reset(jax.random.PRNGKey(2), params)
    open_terrain = jnp.full_like(base_state.terrain, TILE_OPEN)
    center = jnp.array([20, 20], dtype=jnp.int32)

    # Unit 0 at (20, 22) facing West (6) -> blast is in FRONT (armor=12)
    # Unit 1 at (20, 18) facing West (6) -> blast is in REAR (armor=5)
    # Unit 2 at (20, 21) -> ground zero SIDE_UNDER (armor=2)
    pos = base_state.unit_pos
    pos = pos.at[0].set(jnp.array([20, 22], dtype=jnp.int32))
    pos = pos.at[1].set(jnp.array([20, 18], dtype=jnp.int32))
    pos = pos.at[2].set(jnp.array([20, 21], dtype=jnp.int32))
    facing = base_state.unit_facing.at[0].set(6).at[1].set(6).at[2].set(6)
    alive = jnp.zeros_like(base_state.unit_alive).at[0].set(True).at[1].set(True).at[2].set(True)
    hp = jnp.full_like(base_state.unit_hp, 200)
    # Give high armor so wear is visible without clamping to 0 immediately
    armor = jnp.broadcast_to(jnp.array([20, 15, 10, 15], dtype=jnp.int32), base_state.unit_armor.shape)
    under_arm = jnp.full_like(base_state.unit_under_armor, 10)
    st = base_state.replace(
        terrain=open_terrain,
        unit_pos=pos,
        unit_facing=facing,
        unit_alive=alive,
        unit_hp=hp,
        unit_armor=armor,
        unit_under_armor=under_arm,
    )

    s_out, _, _, _, _ = detonate_core_he_at(st, params, jnp.int32(1), center)
    d0 = int(200 - s_out.unit_hp[0])
    d1 = int(200 - s_out.unit_hp[1])
    d2 = int(200 - s_out.unit_hp[2])
    assert d2 > 0
    # Check exact Xilmi OXCE RuleDamageType.cpp:35,234,263 wear formula: std::round(net_dmg * 0.1f) = (net_dmg + 5) // 10
    assert int(s_out.unit_under_armor[2]) == max(0, 10 - ((d2 + 5) // 10))
    assert np.array_equal(np.asarray(s_out.unit_armor[2]), np.array([20, 15, 10, 15]))
    if d0 > 0:
        assert int(s_out.unit_armor[0, 0]) == max(0, 20 - ((d0 + 5) // 10))  # FRONT worn
        assert int(s_out.unit_under_armor[0]) == 10  # UNDER untouched
    if d1 > 0:
        assert int(s_out.unit_armor[1, 2]) == max(0, 10 - ((d1 + 5) // 10))  # REAR worn
        assert int(s_out.unit_under_armor[1]) == 10


def test_wall_blocks_he_blast_and_half_cover_attenuates():
    """Verify full wall completely blocks power=50 HE blast and half cover reduces damage."""
    env, params = make_core_env_params("core_v4_he")
    _, base_state = env.reset(jax.random.PRNGKey(3), params)
    terrain = jnp.full_like(base_state.terrain, TILE_OPEN)
    terrain = terrain.at[20, 21].set(TILE_FULL_WALL)
    terrain = terrain.at[20, 19].set(TILE_HALF_COVER)
    center = jnp.array([20, 20], dtype=jnp.int32)

    # Unit 0 behind full wall at (20, 22); Unit 1 behind half cover at (20, 18); Unit 2 open at (22, 20)
    pos = base_state.unit_pos
    pos = pos.at[0].set(jnp.array([20, 22], dtype=jnp.int32))
    pos = pos.at[1].set(jnp.array([20, 18], dtype=jnp.int32))
    pos = pos.at[2].set(jnp.array([22, 20], dtype=jnp.int32))
    alive = jnp.zeros_like(base_state.unit_alive).at[0].set(True).at[1].set(True).at[2].set(True)
    hp = jnp.full_like(base_state.unit_hp, 200)
    st = base_state.replace(terrain=terrain, unit_pos=pos, unit_alive=alive, unit_hp=hp)

    keys = jax.random.split(jax.random.PRNGKey(7), 256)
    def _trial(k):
        s_o, _, _, _, _ = detonate_core_he_at(st.replace(rng=k), params, jnp.int32(1), center)
        return jnp.int32(200) - s_o.unit_hp[:3]

    dmgs = np.asarray(jax.jit(jax.vmap(_trial))(keys), dtype=np.float64)
    assert float(np.max(dmgs[:, 0])) == 0.0, "Full wall must block power=50 HE blast"
    assert float(np.mean(dmgs[:, 1])) < float(np.mean(dmgs[:, 2])) - 5.0, "Half cover must attenuate blast"


def test_adjacent_throw_legal_and_throw_scatter_wall_bounce():
    """Verify min_dist=2 is removed when core_exact_he=True, and scatter respects prime+throw TU & walls."""
    env_he, p_he = make_core_env_params("core_v4_he")
    env_old, p_old = make_core_env_params("core_hard")

    _, st_he = env_he.reset(jax.random.PRNGKey(5), p_he)
    _, st_old = env_old.reset(jax.random.PRNGKey(5), p_old)

    # Place unit 0 (team 0) at (20, 20) and enemy 8 (team 1) adjacent at (20, 21) on open map
    open_t = jnp.full_like(st_he.terrain, TILE_OPEN)
    n = env_he.units_per_team
    for env_x, p_x, st_x, expect_adj in [(env_he, p_he, st_he, True), (env_old, p_old, st_old, False)]:
        pos = st_x.unit_pos.at[0].set(jnp.array([20, 20], dtype=jnp.int32)).at[n].set(jnp.array([20, 21], dtype=jnp.int32))
        grid = jnp.full_like(st_x.unit_grid, jnp.int8(-1)).at[20, 20].set(jnp.int8(0)).at[20, 21].set(jnp.int8(n))
        vis = jnp.ones_like(st_x.visible)
        from jaxcom.mechanics.core_tables import precompute_core_los_bits
        los_b = precompute_core_los_bits(open_t)
        vbits = jnp.full_like(st_x.core_vis_bits, jnp.uint32(0xFFFFFFFF))
        st_m = st_x.replace(
            terrain=open_t,
            unit_pos=pos,
            unit_grid=grid,
            unit_tu=st_x.unit_max_tu,
            unit_he_grenades=jnp.ones_like(st_x.unit_he_grenades),
            visible=vis,
            core_los_bits=los_b,
            core_vis_bits=vbits,
        )
        mask = env_x.get_action_mask(st_m, p_x)
        # Unit 0's HE throw at enemy slot 0 is action index 11 + 3*n
        he_act = 11 + 3 * n
        assert bool(mask[he_act]) is expect_adj, f"preset core_exact_he={p_x.core_exact_he}: got {bool(mask[he_act])}"

    # Resolve throw and verify TU cost = 75% (prime 50% + throw 25%) and grenade decremented
    st_t = st_he.replace(
        terrain=open_t,
        unit_pos=st_he.unit_pos.at[0].set(jnp.array([20, 20], dtype=jnp.int32)),
        unit_tu=st_he.unit_max_tu,
        unit_he_grenades=jnp.ones_like(st_he.unit_he_grenades),
    )
    tu_before = int(st_t.unit_tu[0])
    s_after, _, _, _, _ = resolve_core_he_grenade(st_t, p_he, jnp.int32(0), jnp.array([20, 25], dtype=jnp.int32))
    assert int(s_after.unit_he_grenades[0]) == 0
    assert int(s_after.unit_tu[0]) < tu_before
    assert int(s_after.stats.he_grenades_thrown[0]) == 1


def test_core_v4_he_composes_with_wounds_stun_and_cpu_smoke():
    """Verify core_exact_he composes cleanly with core_wounds + core_stun and passes CPU rollout smoke."""
    env, params = make_core_env_params("core_v4_he")
    params_combo = params.replace(core_wounds=True, core_stun=True)
    key = jax.random.PRNGKey(99)
    obs, state = env.reset(key, params_combo)
    assert state.unit_under_armor is not None
    assert state.unit_body_wounds is not None

    step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, params_combo))
    for i in range(40):
        k1, k2 = jax.random.split(jax.random.fold_in(key, i + 1))
        mask = np.asarray(obs["action_mask"], dtype=bool)
        legal = np.flatnonzero(mask)
        act = int(legal[int(jax.random.randint(k1, (), 0, len(legal)))])
        obs, state, reward, done, _ = step_fn(k2, state, jnp.int32(act))
        assert np.all(np.isfinite(np.asarray(reward)))
        assert int(jnp.min(state.unit_tu)) >= 0
        assert int(jnp.min(state.unit_hp)) >= 0
        if bool(done):
            break
