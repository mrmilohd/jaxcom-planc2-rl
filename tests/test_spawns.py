"""Unit, oracle-parity, invariant, and CPU smoke tests for Core v4 spawn rules (jaxcom/mechanics/core_spawns.py)."""

from __future__ import annotations

import numpy as np
import pytest

from jaxcom.mechanics import core_spawns as CS
from jaxcom.mechanics import mapgen_blocks as MB


def _bfs_reachable(terrain: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """8-connected reachability without corner cutting (doors treated as passable)."""
    h, w = terrain.shape
    ok = terrain != 2
    seen = np.zeros((h, w), dtype=bool)
    sy, sx = int(start[0]), int(start[1])
    if not ok[sy, sx]:
        return seen
    seen[sy, sx] = True
    stack = [(sy, sx)]
    while stack:
        y, x = stack.pop()
        for dy, dx in MB._DIRS:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and ok[yy, xx] and not seen[yy, xx] and ok[y, xx] and ok[yy, x]:
                seen[yy, xx] = True
                stack.append((yy, xx))
    return seen


def test_mode_resolution_and_interior_counts():
    assert CS.resolve_core_spawn_mode("legacy", "blocks") == "legacy"
    assert CS.resolve_core_spawn_mode("legacy", "blocks_fair") == "legacy"
    assert CS.resolve_core_spawn_mode("craft_ufo", "blocks") == "craft_ufo"
    assert CS.resolve_core_spawn_mode("fair", "blocks_fair") == "fair"
    assert CS.resolve_core_spawn_mode("auto", "blocks") == "craft_ufo"
    assert CS.resolve_core_spawn_mode("auto", "blocks_eval") == "craft_ufo"
    assert CS.resolve_core_spawn_mode("auto", "blocks_fair") == "fair"
    assert CS.resolve_core_spawn_mode("auto", "blocks_fair_eval") == "fair"
    assert CS.resolve_core_spawn_mode("auto", "buildings") == "legacy"
    assert CS.resolve_core_spawn_mode("auto", "skirmish") == "legacy"
    with pytest.raises(ValueError):
        CS.resolve_core_spawn_mode("unknown_mode", "blocks")

    assert CS.compute_ufo_interior_count(8, 0.0) == 0
    assert CS.compute_ufo_interior_count(8, 0.5) == 4
    assert CS.compute_ufo_interior_count(8, 1.0) == 8
    assert CS.compute_ufo_interior_count(6, 0.5) == 3
    assert CS.compute_ufo_interior_count(4, 0.25) == 1
    assert CS.compute_ufo_interior_count(1, 0.5) == 1


@pytest.mark.parametrize("size,n", [(30, 6), (40, 8), (50, 8), (60, 8)])
@pytest.mark.parametrize("mode", ["legacy", "craft_ufo", "fair"])
def test_numpy_jax_bitexact_parity(size, n, mode):
    import jax
    import jax.numpy as jnp

    fair_map = mode == "fair"
    seeds = np.arange(100, 112, dtype=np.uint32)
    terrains, raw_s0s, raw_s1s = [], [], []
    np_out = []
    for s in seeds:
        t, s0, s1, _ = MB.generate_block_map_np(int(s), size, size, n, fair=fair_map)
        terrains.append(t)
        raw_s0s.append(s0)
        raw_s1s.append(s1)
        np_out.append(CS.resolve_core_spawns_np(int(s), t, s0, s1, mode=mode, ufo_interior_frac=0.5))

    fn = jax.jit(
        jax.vmap(lambda sd, tr, a0, a1: CS.resolve_core_spawns(sd, tr, a0, a1, mode=mode, ufo_interior_frac=0.5))
    )
    js0, js1, jf0, jf1 = fn(
        jnp.asarray(seeds, dtype=jnp.uint32),
        jnp.asarray(np.stack(terrains), dtype=jnp.uint8),
        jnp.asarray(np.stack(raw_s0s), dtype=jnp.int32),
        jnp.asarray(np.stack(raw_s1s), dtype=jnp.int32),
    )
    for i in range(len(seeds)):
        ns0, ns1, nf0, nf1 = np_out[i]
        np.testing.assert_array_equal(np.asarray(js0[i]), ns0)
        np.testing.assert_array_equal(np.asarray(js1[i]), ns1)
        np.testing.assert_array_equal(np.asarray(jf0[i]), nf0)
        np.testing.assert_array_equal(np.asarray(jf1[i]), nf1)


@pytest.mark.parametrize("size,n,n_seeds", [(40, 8, 32), (30, 6, 16)])
def test_craft_ufo_spawn_invariants(size, n, n_seeds):
    n_int = CS.compute_ufo_interior_count(n, 0.5)
    n_ext = n - n_int
    ring_outer = 10 if size >= 40 else 8
    safe_dist = max(4, min(10, size // 4))

    seen_s0_orders = set()
    saw_small_ufo = False
    saw_med_ufo = False

    for seed in range(1, n_seeds + 1):
        terrain, raw_s0, raw_s1, _ = MB.generate_block_map_np(seed, size, size, n, fair=False)
        s0, s1, f0, f1 = CS.resolve_core_spawns_np(seed, terrain, raw_s0, raw_s1, mode="craft_ufo", ufo_interior_frac=0.5)

        # Team 0: permutation of Craft LZ open tiles, facing East (2)
        assert s0.shape == (n, 2) and f0.shape == (n,)
        assert set(map(tuple, s0.tolist())) == set(map(tuple, raw_s0.tolist()))
        assert np.all(terrain[s0[:, 0], s0[:, 1]] == CS.TILE_OPEN)
        assert np.all(f0 == 2)
        seen_s0_orders.add(tuple(map(tuple, s0.tolist())))

        cr0, cr1, cc0, cc1 = CS._infer_block_bbox(np, s0, size, size, allow_medium=False)
        ur0, ur1, uc0, uc1 = CS._infer_block_bbox(np, raw_s1, size, size, allow_medium=True)
        if (ur1 - ur0) > CS.BS:
            saw_med_ufo = True
        else:
            saw_small_ufo = True

        # Team 1: all open, distinct, non-overlapping with Team 0, none inside Craft block
        assert s1.shape == (n, 2) and f1.shape == (n,)
        assert np.all(terrain[s1[:, 0], s1[:, 1]] == CS.TILE_OPEN)
        all_pts = [tuple(p) for p in s0.tolist()] + [tuple(p) for p in s1.tolist()]
        assert len(set(all_pts)) == 2 * n
        for y, x in s1.tolist():
            assert not (cr0 <= y < cr1 and cc0 <= x < cc1)

        # Interior units come from raw UFO interior spawns
        raw_s1_set = set(map(tuple, raw_s1.tolist()))
        for y, x in s1[:n_int].tolist():
            assert (y, x) in raw_s1_set
            assert ur0 <= y < ur1 and uc0 <= x < uc1

        # Exterior units are outside UFO, in surrounding ring, outside Craft safe zone, reachable
        reach = _bfs_reachable(terrain, tuple(s0[0].tolist()))
        for y, x in s1[n_int:].tolist():
            assert not (ur0 <= y < ur1 and uc0 <= x < uc1)
            d_ufo = max(max(0, ur0 - y, y - (ur1 - 1)), max(0, uc0 - x, x - (uc1 - 1)))
            d_craft = max(max(0, cr0 - y, y - (cr1 - 1)), max(0, cc0 - x, x - (cc1 - 1)))
            assert 1 <= d_ufo <= ring_outer
            assert d_craft >= safe_dist
            assert reach[y, x], f"seed={seed}: exterior spawn {(y, x)} unreachable from craft LZ"

        assert len(s1[n_int:]) == n_ext
        # Facings valid [0, 7] and generally facing West-ish (toward col-0 Craft: 5=SW, 6=W, 7=NW, 0=N, 4=S)
        assert np.all((f1 >= 0) & (f1 <= 7))
        assert np.all(~np.isin(f1, [1, 2, 3])), f"seed={seed}: enemy facing away from craft: {f1}"

    assert len(seen_s0_orders) > 1
    assert saw_small_ufo and saw_med_ufo


@pytest.mark.parametrize("size,n,n_seeds", [(40, 8, 32), (30, 6, 16)])
def test_fair_mirrored_spawn_invariants(size, n, n_seeds):
    for seed in range(1, n_seeds + 1):
        terrain, raw_s0, raw_s1, _ = MB.generate_block_map_np(seed, size, size, n, fair=True)
        s0, s1, f0, f1 = CS.resolve_core_spawns_np(seed, terrain, raw_s0, raw_s1, mode="fair")

        assert set(map(tuple, s0.tolist())) == set(map(tuple, raw_s0.tolist()))
        assert np.all(terrain[s0[:, 0], s0[:, 1]] == CS.TILE_OPEN)
        assert np.all(terrain[s1[:, 0], s1[:, 1]] == CS.TILE_OPEN)
        expected_s1 = np.stack([(size - 1) - s0[:, 0], (size - 1) - s0[:, 1]], axis=-1)
        np.testing.assert_array_equal(s1, expected_s1)
        assert np.all(f0 == 2)
        np.testing.assert_array_equal(f1, (f0 + 4) % 8)
        assert np.all(f1 == 6)

    # Safety fallback when mode="fair" is used on an asymmetric synthetic map
    asym = np.zeros((20, 20), dtype=np.uint8)
    s0_in = np.array([[2, 2], [2, 3], [3, 2], [3, 3]], dtype=np.int32)
    s1_in = np.array([[15, 15], [15, 16], [16, 15], [16, 16]], dtype=np.int32)
    asym[17, 17] = 2  # blocks exact mirror of (2, 2)
    s0, s1, f0, f1 = CS.resolve_core_spawns_np(7, asym, s0_in, s1_in, mode="fair")
    assert np.all(asym[s1[:, 0], s1[:, 1]] == CS.TILE_OPEN)


def test_presets_and_default_off():
    from jaxcom.core_config import make_core_env_params, make_core_params
    from jaxcom.rules import load_openxcom_rules
    from jaxcom.state import EnvParams

    # Full mode default OFF
    full_p = EnvParams(rules=load_openxcom_rules())
    assert full_p.core_mode is False
    assert full_p.core_spawn_mode == "legacy"

    # Existing Core presets stay default OFF ("legacy")
    for preset in ("core_easy", "core_medium", "core_hard", "core_night", "core_exact", "core_large"):
        p = make_core_params(preset=preset)
        assert p.core_spawn_mode == "legacy", f"{preset} should keep core_spawn_mode='legacy'"

    # New Core v4 spawn presets
    _, p_ufo = make_core_env_params("core_v4_craft_ufo")
    assert p_ufo.core_map_gen == "blocks"
    assert p_ufo.core_spawn_mode == "craft_ufo"
    assert p_ufo.core_ufo_interior_frac == 0.5

    _, p_fair = make_core_env_params("core_v4_fair")
    assert p_fair.core_map_gen == "blocks_fair"
    assert p_fair.core_spawn_mode == "fair"

    # Aliases & explicit map_gen override
    _, p_eval = make_core_env_params("craft_ufo", map_gen="blocks_eval")
    assert p_eval.core_map_gen == "blocks_eval"
    assert p_eval.core_spawn_mode == "craft_ufo"


@pytest.mark.parametrize("preset", ["core_v4_craft_ufo", "core_v4_fair"])
def test_core_env_cpu_smoke(preset):
    import jax
    import jax.numpy as jnp
    from jaxcom.core_config import make_core_env_params
    from jaxcom.bots.core_brutal_ai import core_brutal_ai_action

    env, params = make_core_env_params(preset)
    B = 4
    keys = jax.random.split(jax.random.PRNGKey(42), B)
    reset_fn = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    step_fn = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))
    ai_fn = jax.jit(jax.vmap(lambda k, s, m: core_brutal_ai_action(env, k, s, params, action_mask=m)))

    obs, state = reset_fn(keys)
    n = env.units_per_team
    # Verify initial spawn invariants directly on EnvState
    pos = np.asarray(state.unit_pos)
    facing = np.asarray(state.unit_facing)
    terrain = np.asarray(state.terrain)
    for b in range(B):
        s0 = pos[b, :n]
        s1 = pos[b, n:]
        assert np.all(terrain[b, s0[:, 0], s0[:, 1]] == 0)
        assert np.all(terrain[b, s1[:, 0], s1[:, 1]] == 0)
        assert len(set(map(tuple, pos[b].tolist()))) == 2 * n
        assert np.all(facing[b, :n] == 2)
        if preset == "core_v4_fair":
            np.testing.assert_array_equal(s1, (env.height - 1) - s0)
            assert np.all(facing[b, n:] == 6)

    # Step 20 ticks with Core Brutal AI
    rng = jax.random.PRNGKey(123)
    for _ in range(20):
        rng, k_ai, k_st = jax.random.split(rng, 3)
        ai_keys = jax.random.split(k_ai, B)
        st_keys = jax.random.split(k_st, B)
        actions = ai_fn(ai_keys, state, obs["action_mask"])
        obs, state, rewards, dones, _ = step_fn(st_keys, state, actions)
        assert np.all(np.isfinite(np.asarray(rewards)))
        assert np.all(np.asarray(state.unit_tu) >= 0)
