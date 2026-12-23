"""Tests for Core v4 Working Doors (jaxcom/mechanics/core_doors.py)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_doors import (
    CORE_DOOR_CLOSE_TU,
    CORE_DOOR_OPEN_TU,
    CORE_DOOR_WALK_OPEN_TU,
    core_door_toggle_action_offset,
    has_los_core_doors,
    init_core_doors_state,
    unit_fov_bits_core_doors,
    update_walk_adj_around_door,
)
from jaxcom.mechanics.core_tables import (
    has_los_bitset,
    precompute_core_los_bits,
    precompute_core_tile_tables,
    unit_fov_bits,
)
from jaxcom.state import TILE_DOOR_CLOSED, TILE_FULL_WALL, TILE_OPEN


def test_default_off_for_existing_presets():
    for preset in ("core_easy", "core_medium", "core_hard", "core_night", "core_exact"):
        env, params = make_core_env_params(preset)
        assert params.enable_core_doors is False
        _, state = env.reset(jax.random.PRNGKey(0), params)
        assert state.core_los_bits_closed is None
        assert state.core_door_pos is None
        assert state.core_door_closed is None


def test_exact_los_with_multiple_doors_on_same_ray():
    """Verify 0-bit error even when 2-4 doors lie on the same ray in arbitrary open/closed combinations."""
    h, w = 20, 20
    terrain = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    # Place walls with 3 consecutive doorways along row 10 and 2 along diagonal
    for x in (6, 10, 14):
        terrain[:, x] = TILE_FULL_WALL
        terrain[10, x] = TILE_DOOR_CLOSED
    # Also add a diagonal door pair
    terrain[5, 5] = TILE_DOOR_CLOSED
    terrain[8, 8] = TILE_DOOR_CLOSED

    t_j = jnp.asarray(terrain)
    los_def = precompute_core_los_bits(t_j)
    _, walk_adj, _ = precompute_core_tile_tables(t_j, None, False, los_def)
    door_orig, los_open, los_closed, door_pos, door_closed, _ = init_core_doors_state(t_j, los_def, walk_adj)

    n_doors = int(jnp.sum(door_closed))
    assert n_doors == 5

    # Test all 2^5 = 32 open/closed combinations of the 5 doors!
    rng = np.random.default_rng(123)
    test_origins = [10 * w + 2, 10 * w + 8, 10 * w + 12, 3 * w + 3, 6 * w + 6]
    test_targets = [10 * w + 17, 10 * w + 12, 10 * w + 2, 12 * w + 12, 9 * w + 9]

    for mask in range(32):
        closed_flags = np.zeros_like(np.asarray(door_closed))
        t_cur = terrain.copy()
        for i in range(n_doors):
            is_c = bool((mask >> i) & 1)
            closed_flags[i] = is_c
            dy, dx = int(door_pos[i, 0]), int(door_pos[i, 1])
            t_cur[dy, dx] = TILE_FULL_WALL if is_c else TILE_OPEN

        ref_los = precompute_core_los_bits(jnp.asarray(t_cur))
        dc_j = jnp.asarray(closed_flags)

        # Check point-to-point LOS
        for a in test_origins:
            for b in test_targets:
                got = bool(has_los_core_doors(los_open, los_closed, door_pos, dc_j, jnp.int32(a), jnp.int32(b), w))
                exp = bool(has_los_bitset(ref_los, jnp.int32(a), jnp.int32(b)))
                assert got == exp, f"mask={mask:05b} a={a} b={b}: got={got} exp={exp}"

        # Check full unit FoW bitset across all 8 facings
        for a in test_origins:
            f = int(rng.integers(0, 8))
            got_fov = unit_fov_bits_core_doors(
                los_open, door_pos, dc_j, jnp.int32(a), jnp.int32(f), jnp.bool_(True), h, w,
            )
            exp_fov = unit_fov_bits(ref_los, jnp.int32(a), jnp.int32(f), jnp.bool_(True), h, w)
            assert np.array_equal(np.asarray(got_fov), np.asarray(exp_fov)), f"FoW mismatch mask={mask:05b} a={a} f={f}"


def test_exact_los_on_40x40_block_maps_random_subsets():
    """Verify 0-bit parity on real 40x40 block maps with half the doors randomly opened."""
    env, params = make_core_env_params("core_v4_doors")
    _, state = env.reset(jax.random.PRNGKey(7), params)
    h, w = env.height, env.width
    n_doors = int(jnp.sum(state.core_door_closed))
    assert n_doors > 0, "Expected at least one door on 40x40 blocks_fair map"

    rng = np.random.default_rng(42)
    closed_np = np.asarray(state.core_door_closed).copy()
    t_cur = np.asarray(state.terrain).copy()
    for i in range(n_doors):
        if rng.random() < 0.5:
            closed_np[i] = False
            dy, dx = int(state.core_door_pos[i, 0]), int(state.core_door_pos[i, 1])
            t_cur[dy, dx] = TILE_OPEN
    t_ref = np.where(t_cur == TILE_DOOR_CLOSED, TILE_FULL_WALL, t_cur)
    ref_los = precompute_core_los_bits(jnp.asarray(t_ref))

    u_flats = state.unit_pos[:, 0] * w + state.unit_pos[:, 1]
    got_fov = unit_fov_bits_core_doors(
        state.core_los_bits, state.core_door_pos, jnp.asarray(closed_np),
        u_flats, state.unit_facing, state.unit_alive, h, w,
    )
    exp_fov = unit_fov_bits(ref_los, u_flats, state.unit_facing, state.unit_alive, h, w)
    assert np.array_equal(np.asarray(got_fov), np.asarray(exp_fov))


def test_open_walk_through_and_close_door_gameplay():
    """End-to-end test: closed door blocks LOS/move, move opens in-place (4 TU, no RF), toggle closes/reopens."""
    env, params = make_core_env_params("core_v4_doors", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width

    # Build a clean dividing wall at x=10 with a single closed door at (10, 10)
    terrain = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    terrain[:, 10] = TILE_FULL_WALL
    terrain[10, 10] = TILE_DOOR_CLOSED
    t_j = jnp.asarray(terrain)
    los_def = precompute_core_los_bits(t_j)
    t_info, w_adj, s_score = precompute_core_tile_tables(t_j, None, False, los_def)
    door_orig, los_open, los_closed, door_pos, door_closed, w_adj = init_core_doors_state(t_j, los_def, w_adj)

    # Place ally 0 at (10, 9) facing East (2) right next to the closed door, enemy 0 at (10, 13) facing West (6)
    upos = np.array([
        [10, 9], [2, 2], [2, 3], [2, 4],
        [10, 13], [17, 17], [17, 16], [17, 15],
    ], dtype=np.int32)
    ufac = np.array([2, 2, 2, 2, 6, 6, 6, 6], dtype=np.int32)
    ugrid = np.full((h, w), -1, dtype=np.int8)
    for i, (y, x) in enumerate(upos):
        ugrid[y, x] = i

    u_flats = jnp.asarray(upos[:, 0] * w + upos[:, 1])
    uvis_bits = unit_fov_bits_core_doors(
        los_open, door_pos, door_closed, u_flats, jnp.asarray(ufac), state.unit_alive, h, w,
    )
    from jaxcom.mechanics.core_tables import team_vis_bits_from_units, unpack_bits_hw
    tvis_bits = team_vis_bits_from_units(uvis_bits, state.unit_team, state.unit_alive)
    vis = unpack_bits_hw(tvis_bits, h, w)

    state = state.replace(
        terrain=t_j,
        door_orig_mask=door_orig,
        unit_pos=jnp.asarray(upos),
        unit_facing=jnp.asarray(ufac),
        unit_grid=jnp.asarray(ugrid),
        unit_tu=jnp.full((8,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((8,), 60, dtype=jnp.int32),
        core_los_bits=los_open,
        core_los_bits_closed=los_closed,
        core_door_pos=door_pos,
        core_door_closed=door_closed,
        core_tile_info=t_info,
        core_walk_adj=w_adj,
        core_static_score=s_score,
        core_unit_vis_bits=uvis_bits,
        core_vis_bits=tvis_bits,
        core_explored_bits=tvis_bits,
        unit_visible=unpack_bits_hw(uvis_bits, h, w),
        visible=vis,
        explored=vis,
    )

    # 1. Closed door blocks enemy visibility and shooting, but move East (action 2) & toggle door are legal
    assert not bool(state.visible[0, 10, 13]), "Enemy behind closed door must not be visible"
    mask0 = env.get_action_mask(state, params)
    assert bool(mask0[2]), "Move East into closed door should be legal (opens in-place)"
    toggle_a = core_door_toggle_action_offset(4)
    assert bool(mask0[toggle_a]), "Manual door toggle should be legal facing closed door"
    assert not bool(mask0[11]), "Snap shot at enemy 0 behind closed door must be illegal"

    # 2. Walk East (action 2) opens door in-place: stays at (10, 9), costs 0 TU (vanilla X-COM 1 TileEngine.cpp:4646-4661), reveals enemy, NO RF!
    k_step = jax.random.PRNGKey(1)
    obs1, state1, _, _, _ = env.step(k_step, state, jnp.int32(2), params)
    assert tuple(np.asarray(state1.unit_pos[0])) == (10, 9), "Opening door via move must keep unit in-place"
    assert int(state1.unit_tu[0]) == 60 - CORE_DOOR_WALK_OPEN_TU
    assert int(state1.terrain[10, 10]) == TILE_OPEN
    assert not bool(state1.core_door_closed[0])
    assert int(state1.stats.doors_opened[0]) == 1
    assert bool(state1.visible[0, 10, 13]), "Opening door must immediately reveal enemy behind it"
    assert bool(obs1["action_mask"][11]), "Snap shot at revealed enemy should now be legal"
    assert int(state1.unit_hp[0]) == int(state.unit_hp[0]), "Opening door must not trigger reaction fire"

    # 3. Walk East again now actually steps onto the open doorway (10, 10)
    _, state2, _, _, _ = env.step(jax.random.PRNGKey(2), state1, jnp.int32(2), params)
    assert tuple(np.asarray(state2.unit_pos[0])) == (10, 10)

    # 4. OpenXcom Tile.cpp:380-424: manual toggle never closes an open door; rClick on closed door opens for 4 TU
    assert not bool(obs1["action_mask"][toggle_a]), "OpenXcom never allows manually closing an open door"
    obs_op, state_op, _, _, _ = env.step(jax.random.PRNGKey(3), state, jnp.int32(toggle_a), params)
    assert int(state_op.terrain[10, 10]) == TILE_OPEN
    assert not bool(state_op.core_door_closed[0])
    assert int(state_op.unit_tu[0]) == 60 - CORE_DOOR_OPEN_TU
    assert bool(state_op.visible[0, 10, 13]), "Manual open must immediately reveal enemy behind it"
    assert bool(obs_op["action_mask"][11]), "Snap shot at revealed enemy should now be legal"


def test_core_v4_doors_cpu_smoke_and_jaxpr():
    """CPU smoke test on 40x40 core_v4_doors + measure jaxpr equation delta vs core_hard."""
    from jaxcom.bots.core_brutal_ai import core_brutal_ai_action

    env, params_doors = make_core_env_params("core_v4_doors")
    _, params_hard = make_core_env_params("core_hard")

    obs, state = env.reset(jax.random.PRNGKey(11), params_doors)
    step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, params_doors))
    ai_fn = jax.jit(lambda k, s: core_brutal_ai_action(env, k, s, params_doors))

    rng = jax.random.PRNGKey(99)
    for _ in range(30):
        rng, k_ai, k_st = jax.random.split(rng, 3)
        act = ai_fn(k_ai, state)
        obs, state, rew, done, _ = step_fn(k_st, state, act)
        assert not bool(jnp.any(jnp.isnan(rew)))
        if bool(done):
            break

    # Measure jaxpr equation delta (step with obs)
    _, st_h = env.reset(jax.random.PRNGKey(11), params_hard)
    _, st_d = env.reset(jax.random.PRNGKey(11), params_doors)
    k0 = jax.random.PRNGKey(0)
    j_hard = jax.make_jaxpr(lambda k, s, a: env.step(k, s, a, params_hard))(k0, st_h, jnp.int32(0))
    j_doors = jax.make_jaxpr(lambda k, s, a: env.step(k, s, a, params_doors))(k0, st_d, jnp.int32(0))
    eq_hard = len(j_hard.jaxpr.eqns)
    eq_doors = len(j_doors.jaxpr.eqns)
    print(f"JAXPR_EQNS core_hard={eq_hard} core_v4_doors={eq_doors} delta={eq_doors - eq_hard:+d}")
    assert eq_doors > 0
