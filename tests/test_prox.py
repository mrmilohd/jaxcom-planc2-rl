"""Unit & oracle tests for Core v4 Proximity Mines (`jaxcom/mechanics/core_prox.py`)."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from jaxcom.core_config import (
    CORE_ENTITY_FEATURES,
    CORE_SPATIAL_CHANNELS,
    make_core_env_params,
)
from jaxcom.mechanics.core_prox import (
    _unit_blast_eff_power,
    check_prox_trigger_np,
    prox_slot,
    prox_tu_cost,
)
from jaxcom.state import (
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    TILE_OPEN,
)


def _open_state(env, params, seed=0):
    """Build a clean open-terrain Core state with coherent Core tables."""
    from jaxcom.mechanics.core_tables import precompute_core_los_bits, precompute_core_tile_tables
    _, state = env.reset(jax.random.PRNGKey(seed), params)
    h, w = state.terrain.shape
    terrain = jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8)
    los_bits = precompute_core_los_bits(terrain)
    tile_info, walk_adj, static_sc = precompute_core_tile_tables(
        terrain, state.light_map, bool(params.core_night), los_bits
    )
    state = state.replace(
        terrain=terrain,
        core_los_bits=los_bits,
        core_tile_info=tile_info,
        core_walk_adj=walk_adj,
        core_static_score=static_sc,
    )
    return state


def test_default_off_unchanged():
    env, params = make_core_env_params("core_hard", height=20, width=20, units_per_team=4, map_gen="buildings")
    assert params.core_prox is False
    obs, state = env.reset(jax.random.PRNGKey(0), params)
    assert obs["spatial"].shape == (20, 20, CORE_SPATIAL_CHANNELS)
    assert obs["entities"].shape == (8, CORE_ENTITY_FEATURES)
    assert int(jnp.sum(state.unit_prox_mines)) == 0
    # Static prox slot 15 + 4*N is False for all units when core_prox is OFF
    n = env.units_per_team
    ap = env.actions_per_unit
    slot = prox_slot(n)
    for u in range(n):
        assert bool(obs["action_mask"][u * ap + slot]) is False


def test_obs_channels_and_fow_zero_leak():
    env, params = make_core_env_params("core_v4_prox", height=20, width=20, units_per_team=4, map_gen="buildings")
    assert params.core_prox is True
    obs, state = env.reset(jax.random.PRNGKey(1), params)
    assert obs["spatial"].shape == (20, 20, CORE_SPATIAL_CHANNELS + 1)
    assert obs["entities"].shape == (8, CORE_ENTITY_FEATURES + 1)

    # Clear visibility completely, place own mine at (2, 2) and enemy mine at (17, 17)
    vis = jnp.zeros_like(state.visible)
    prox = jnp.full_like(state.prox_mine, jnp.int8(-1))
    prox = prox.at[2, 2].set(jnp.int8(0))
    prox = prox.at[17, 17].set(jnp.int8(1))
    st = state.replace(visible=vis, prox_mine=prox)

    obs0 = env.get_obs_for_team(st, params, jnp.int32(0))
    # Own mine is always visible; unseen enemy mine is hidden
    assert float(obs0["spatial"][2, 2, -1]) == 1.0
    assert float(obs0["spatial"][17, 17, -1]) == 0.0
    # Unseen enemies have prox_mines_frac masked to 0 in entities, shown in priv_entities
    assert np.all(np.asarray(obs0["entities"][4:, -1]) == 0.0)
    assert np.all(np.asarray(obs0["priv_entities"][4:, -1]) == 1.0)
    # Ally prox_mines_frac is 1.0
    assert np.all(np.asarray(obs0["entities"][:4, -1]) == 1.0)

    # Once team 0 sees (17, 17), enemy mine becomes visible in spatial obs
    vis2 = vis.at[0, 17, 17].set(True)
    obs0_vis = env.get_obs_for_team(st.replace(visible=vis2), params, jnp.int32(0))
    assert float(obs0_vis["spatial"][17, 17, -1]) == 1.0


def test_placement_mask_and_execution():
    env, params = make_core_env_params("core_v4_prox", height=20, width=20, units_per_team=4, map_gen="buildings")
    st = _open_state(env, params, seed=2)
    n = env.units_per_team
    ap = env.actions_per_unit
    slot = prox_slot(n)

    # Put unit 0 at (10, 10) facing East (dir=2 -> front tile (10, 11)), others far away
    pos = jnp.array([
        [10, 10], [2, 2], [2, 4], [2, 6],
        [18, 18], [18, 16], [18, 14], [18, 12],
    ], dtype=jnp.int32)
    grid = jnp.full((20, 20), jnp.int8(-1), dtype=jnp.int8)
    for i in range(8):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    facing = jnp.full((8,), 2, dtype=jnp.int32)
    tu = jnp.full((8,), 60, dtype=jnp.int32)
    st = st.replace(unit_pos=pos, unit_grid=grid, unit_facing=facing, unit_tu=tu, unit_max_tu=tu)

    mask = env.get_action_mask(st, params)
    assert bool(mask[slot]) is True

    # Wall in front blocks placement
    st_wall = st.replace(terrain=st.terrain.at[10, 11].set(TILE_FULL_WALL))
    assert bool(env.get_action_mask(st_wall, params)[slot]) is False

    # Occupied front tile blocks placement
    st_occ = st.replace(unit_grid=st.unit_grid.at[10, 11].set(jnp.int8(1)))
    assert bool(env.get_action_mask(st_occ, params)[slot]) is False

    # Existing mine in front blocks placement
    st_dup = st.replace(prox_mine=st.prox_mine.at[10, 11].set(jnp.int8(0)))
    assert bool(env.get_action_mask(st_dup, params)[slot]) is False

    # Insufficient TU blocks placement
    expected_tu = int(prox_tu_cost(params, jnp.int32(60)))
    assert expected_tu == 15  # 25% of 60
    st_lowtu = st.replace(unit_tu=st.unit_tu.at[0].set(expected_tu - 1))
    assert bool(env.get_action_mask(st_lowtu, params)[slot]) is False

    # Prime+throw TU when enable_grenade_prime_tu=True -> 75% = 45 TU
    params_prime = params.replace(enable_grenade_prime_tu=True)
    assert int(prox_tu_cost(params_prime, jnp.int32(60))) == 45

    # Execute placement
    obs, st2, _, _, _ = env.step(jax.random.PRNGKey(3), st, jnp.int32(slot), params)
    assert int(st2.prox_mine[10, 11]) == 0
    assert int(st2.unit_prox_mines[0]) == 0
    assert int(st2.unit_tu[0]) == 60 - expected_tu
    assert int(st2.stats.prox_mines_placed[0]) == 1
    # Now unit 0 has 0 mines left -> slot becomes False
    assert bool(obs["action_mask"][slot]) is False


def test_3x3_trigger_enemy_and_friendly_and_no_trigger_outside():
    env, params = make_core_env_params("core_v4_prox", height=20, width=20, units_per_team=4, map_gen="buildings")
    st = _open_state(env, params, seed=4)

    # Unit 0 at (10, 8), unit 4 (enemy) at (10, 12), others far away
    pos = jnp.array([
        [10, 8], [2, 2], [2, 4], [2, 6],
        [10, 12], [18, 16], [18, 14], [18, 12],
    ], dtype=jnp.int32)
    grid = jnp.full((20, 20), jnp.int8(-1), dtype=jnp.int8)
    for i in range(8):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    hp = jnp.full((8,), 100, dtype=jnp.int32)
    arm = jnp.zeros((8, 4), dtype=jnp.int32)
    tu = jnp.full((8,), 60, dtype=jnp.int32)
    # Armed mine placed by team 0 at (10, 11)
    prox = jnp.full((20, 20), jnp.int8(-1), dtype=jnp.int8).at[10, 11].set(jnp.int8(0))
    st = st.replace(
        unit_pos=pos, unit_grid=grid, unit_hp=hp, unit_max_hp=hp,
        unit_armor=arm, unit_tu=tu, unit_max_tu=tu, prox_mine=prox,
    )

    # 1. Unit 0 moves East (dir=2) to (10, 9): Chebyshev dist to (10, 11) is 2 -> NO trigger!
    _, st_far, _, _, _ = env.step(jax.random.PRNGKey(5), st, jnp.int32(2), params)
    assert int(st_far.prox_mine[10, 11]) == 0
    assert int(st_far.stats.prox_mine_triggers[0]) == 0
    assert int(st_far.unit_hp[0]) == 100

    # 2. Unit 0 moves East again to (10, 10): Chebyshev dist to (10, 11) is 1 (inside 3x3!)
    # OpenXcom mines trigger on FRIENDLY units too (no IFF)!
    _, st_trig, _, _, _ = env.step(jax.random.PRNGKey(6), st_far, jnp.int32(2), params)
    assert int(st_trig.prox_mine[10, 11]) == -1
    assert int(st_trig.stats.prox_mine_triggers[0]) == 1
    assert int(st_trig.unit_hp[0]) < 100
    assert int(st_trig.unit_hp[4]) < 100  # enemy at (10, 12) is 1 tile from mine -> also hit!

    # 3. Kill check: low-HP mover dies from mine -> cleared from unit_grid & unit_alive
    st_lowhp = st_far.replace(unit_hp=st_far.unit_hp.at[0].set(10))
    _, st_dead, _, _, _ = env.step(jax.random.PRNGKey(7), st_lowhp, jnp.int32(2), params)
    assert bool(st_dead.unit_alive[0]) is False
    assert int(st_dead.unit_grid[10, 10]) == -1


def test_wall_blast_attenuation():
    terrain = jnp.full((20, 20), TILE_OPEN, dtype=jnp.uint8)
    terrain = terrain.at[10, 11].set(TILE_FULL_WALL)
    terrain = terrain.at[11, 10].set(TILE_HALF_COVER)
    # Mine at (10, 10):
    # - u0 at (10, 12) behind full wall at (10, 11) -> 70 - 20 - 90 = 0
    # - u1 at (12, 10) behind half cover at (11, 10) -> 70 - 20 - 20 = 30
    # - u2 at (10, 8) open -> 70 - 20 = 50
    # - u3 at (10, 16) dist 6 > 5 -> 70 - 60 = 10 (filtered by dist <= 5 in detonation)
    upos = jnp.array([[10, 12], [12, 10], [10, 8], [10, 16]], dtype=jnp.int32)
    dist, eff = _unit_blast_eff_power(terrain, jnp.int32(10), jnp.int32(10), upos, jnp.float32(70.0), True)
    assert float(eff[0]) == pytest.approx(0.0, abs=1e-5)
    assert float(eff[1]) == pytest.approx(30.0, abs=1e-5)
    assert float(eff[2]) == pytest.approx(50.0, abs=1e-5)
    assert float(dist[3]) == pytest.approx(6.0, abs=1e-5)


def test_numpy_oracle_parity_32_scenarios():
    rng = np.random.default_rng(12345)
    h, w, n_u = 20, 20, 12
    for sc in range(32):
        terrain = np.full((h, w), int(TILE_OPEN), dtype=np.uint8)
        # Sprinkle walls & half cover
        wall_mask = rng.random((h, w)) < 0.15
        cov_mask = (~wall_mask) & (rng.random((h, w)) < 0.15)
        terrain[wall_mask] = int(TILE_FULL_WALL)
        terrain[cov_mask] = int(TILE_HALF_COVER)

        unit_pos = np.stack([rng.integers(0, h, size=n_u), rng.integers(0, w, size=n_u)], axis=-1).astype(np.int32)
        unit_alive = rng.random(n_u) < 0.85
        mover = int(rng.integers(0, n_u))
        prox = np.full((h, w), -1, dtype=np.int8)
        # Place 1-3 mines, sometimes near mover
        for _ in range(int(rng.integers(1, 4))):
            if rng.random() < 0.6:
                my = int(np.clip(unit_pos[mover, 0] + rng.integers(-2, 3), 0, h - 1))
                mx = int(np.clip(unit_pos[mover, 1] + rng.integers(-2, 3), 0, w - 1))
            else:
                my, mx = int(rng.integers(0, h)), int(rng.integers(0, w))
            prox[my, mx] = np.int8(rng.integers(0, 2))

        wall_block = bool(sc % 2 == 0)
        trig_np, mine_np, eff_np = check_prox_trigger_np(
            prox, terrain, unit_pos, unit_alive, mover, power=70.0, wall_block=wall_block
        )

        # JAX 3x3 check & blast eff power
        _dy = jnp.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=jnp.int32)
        _dx = jnp.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=jnp.int32)
        py, px = int(unit_pos[mover, 0]), int(unit_pos[mover, 1])
        ny_w, nx_w = py + _dy, px + _dx
        inb_w = (ny_w >= 0) & (ny_w < h) & (nx_w >= 0) & (nx_w < w)
        cy_w, cx_w = jnp.clip(ny_w, 0, h - 1), jnp.clip(nx_w, 0, w - 1)
        cand_w = inb_w & (jnp.asarray(prox)[cy_w, cx_w] >= jnp.int8(0))
        trig_jax = bool(unit_alive[mover]) and bool(jnp.any(cand_w))
        assert trig_jax == trig_np
        if trig_np:
            bk = int(jnp.argmax(cand_w))
            my_j, mx_j = int(cy_w[bk]), int(cx_w[bk])
            assert (my_j, mx_j) == mine_np
            dist_j, eff_j = _unit_blast_eff_power(
                jnp.asarray(terrain), jnp.int32(my_j), jnp.int32(mx_j),
                jnp.asarray(unit_pos), jnp.float32(70.0), wall_block,
            )
            eff_j_masked = np.where(unit_alive & (np.asarray(dist_j) <= 5.0), np.asarray(eff_j), 0.0)
            np.testing.assert_allclose(eff_j_masked, eff_np, atol=1e-5)


def test_core_v4_prox_cpu_smoke_and_jaxpr():
    env, params = make_core_env_params("core_v4_prox", height=20, width=20, units_per_team=4, map_gen="buildings")
    key = jax.random.PRNGKey(42)
    obs, state = env.reset(key, params)
    step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, params))
    for t in range(30):
        key, k_a, k_s = jax.random.split(key, 3)
        mask = np.asarray(obs["action_mask"])
        legal = np.flatnonzero(mask)
        act = int(legal[int(jax.random.randint(k_a, (), 0, len(legal)))])
        obs, state, rew, done, _ = step_fn(k_s, state, jnp.int32(act))
        assert not bool(jnp.any(jnp.isnan(obs["spatial"])))
        assert not bool(jnp.any(jnp.isnan(obs["entities"])))
        assert int(jnp.min(state.unit_tu)) >= 0
        if bool(done):
            break
