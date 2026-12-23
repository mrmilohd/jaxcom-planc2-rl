"""Tests for real OpenXcom map conversion and `core_map_gen="oxc_real*"` (Core V5)."""
from __future__ import annotations

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxcom.core_config import CORE_PRESETS, make_core_env
from jaxcom.mechanics import mapgen_blocks as MB
from jaxcom.mechanics import mapgen_oxc_real as M_OXC


def _connected(t: np.ndarray, a, b) -> bool:
    h, w = t.shape
    ok = t != 2
    seen = np.zeros_like(ok)
    st = [tuple(int(v) for v in a)]
    seen[st[0]] = True
    target = tuple(int(v) for v in b)
    while st:
        y, x = st.pop()
        if (y, x) == target:
            return True
        for dy, dx in M_OXC._DIRS:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and ok[yy, xx] and not seen[yy, xx] and ok[y, xx] and ok[yy, x]:
                seen[yy, xx] = True
                st.append((yy, xx))
    return False


def test_block_table_format_and_invariants():
    bt = M_OXC.BLOCK_TABLE
    assert bt.ndim == 4
    assert bt.shape[1:] == (4, 10, 10)
    assert bt.dtype == np.uint8
    assert set(np.unique(bt).tolist()).issubset({0, 1, 2, 3})
    assert M_OXC.SPAWNS_NP.shape == (3, M_OXC.MAX_SPAWNS, 2)
    assert len(M_OXC.THEMES) == 4
    for i in range(4):
        assert M_OXC.THEME_10_COUNT[i] >= 7
    # Doors exist in real OpenXcom blocks (CULTA/URBAN/UFO_110/UFO_120)
    assert int((bt[:, 0] == 3).sum()) > 0


def test_converter_matches_saved_npz():
    oxc_dir = "/opt/watchdog/users/mrmilohd/autoresearch/jxaudit/Xilmi_OpenXcom/bin/standard/xcom1"
    if not os.path.isdir(oxc_dir):
        pytest.skip("OpenXcom source directory not present")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.oxc_maps import build_oxc_block_library

    rebuilt = build_oxc_block_library(oxc_dir)
    np.testing.assert_array_equal(rebuilt["block_table"], M_OXC.BLOCK_TABLE)
    np.testing.assert_array_equal(rebuilt["spawns"], M_OXC.SPAWNS_NP)


@pytest.mark.parametrize("size", [20, 30, 40, 50, 60])
@pytest.mark.parametrize("fair", [False, True])
def test_numpy_jax_bit_exact_parity(size, fair):
    fn_jit = jax.jit(lambda s: M_OXC.generate_oxc_map(s, size, size, 8, theme=-1, fair=fair))
    for seed in (0, 1, 7, 42, M_OXC.EVAL_SEED_BASE + 5):
        t_np, s0_np, s1_np, th_np = M_OXC.generate_oxc_map_np(seed, size, size, 8, theme=-1, fair=fair)
        t_jx, s0_jx, s1_jx, th_jx = fn_jit(jnp.uint32(seed))
        np.testing.assert_array_equal(np.asarray(t_jx), t_np)
        np.testing.assert_array_equal(np.asarray(s0_jx), s0_np)
        np.testing.assert_array_equal(np.asarray(s1_jx), s1_np)
        assert int(th_jx) == th_np


def test_vmap_and_fair_symmetry():
    seeds = jnp.arange(16, dtype=jnp.uint32)
    t_b, s0_b, s1_b, th_b = jax.vmap(
        lambda s: M_OXC.generate_oxc_map(s, 40, 40, 8, theme=-1, fair=True)
    )(seeds)
    t_b = np.asarray(t_b)
    s0_b = np.asarray(s0_b)
    s1_b = np.asarray(s1_b)
    for i in range(16):
        np.testing.assert_array_equal(t_b[i], t_b[i, ::-1, ::-1])
        np.testing.assert_array_equal(s1_b[i], 39 - s0_b[i])
        assert np.all(t_b[i, s0_b[i, :, 0], s0_b[i, :, 1]] == 0)
        assert np.all(t_b[i, s1_b[i, :, 0], s1_b[i, :, 1]] == 0)


def test_spawns_open_and_connected_across_themes():
    for th in range(4):
        for seed in range(12):
            t, s0, s1, th_out = M_OXC.generate_oxc_map_np(seed, 40, 40, 8, theme=th, fair=False)
            assert th_out == th
            assert np.all(t[s0[:, 0], s0[:, 1]] == 0)
            assert np.all(t[s1[:, 0], s1[:, 1]] == 0)
            assert _connected(t, s0[0], s1[0]), f"disconnected theme={th} seed={seed}"
            assert M_OXC.reachable_share(t, s0[0]) >= 0.80


def test_env_integration_and_default_off():
    # Default-off: legacy presets do not use oxc_real
    for pname in ("core_easy", "core_medium", "core_hard", "core_large", "core_v4_blocks"):
        assert not str(CORE_PRESETS[pname].get("map_gen", "")).startswith("oxc_real")

    # New V5 presets registered and runnable on CPU
    for pname in ("core_v5_oxcmaps", "core_v5_oxcmaps_fair"):
        assert pname in CORE_PRESETS
        env, params = make_core_env(pname)
        assert str(params.core_map_gen).startswith("oxc_real")
        key = jax.random.PRNGKey(123)
        obs, state = jax.jit(env.reset)(key, params)
        assert state.terrain.shape == (40, 40)
        assert not np.any(np.isnan(np.asarray(obs["spatial"])))
        # Doors stripped when enable_doors=False
        if not bool(params.enable_doors):
            assert int((np.asarray(state.terrain) == 3).sum()) == 0
        # Step 10 turns with end-turn/noop action 0
        step_fn = jax.jit(env.step)
        for i in range(10):
            key, sk = jax.random.split(key)
            obs, state, rew, done, info = step_fn(sk, state, jnp.int32(0), params)
        assert not np.any(np.isnan(np.asarray(obs["spatial"])))


def test_doors_preserved_when_enabled():
    env, params = make_core_env("core_v5_oxcmaps")
    params_doors = params.replace(enable_doors=jnp.bool_(True))
    found_doors = 0
    for s in range(8):
        _, st = jax.jit(env.reset)(jax.random.PRNGKey(s), params_doors)
        found_doors += int((np.asarray(st.terrain) == 3).sum())
    assert found_doors > 0


def test_mapgen_blocks_unchanged():
    # Sanity check that mapgen_blocks.py was not modified
    t, s0, s1, th = MB.generate_block_map_np(42, 40, 40, 8, fair=False)
    assert t.shape == (40, 40)
    assert np.all(t[s0[:, 0], s0[:, 1]] == 0)
    assert np.all(t[s1[:, 0], s1[:, 1]] == 0)


def test_ascii_dump_three_converted_maps():
    dumps = []
    for seed, th, label in [(1, 0, "FARM/CULTA"), (2, 2, "URBAN"), (3, 3, "MOUNT")]:
        t, s0, s1, _ = M_OXC.generate_oxc_map_np(seed, 40, 40, 8, theme=th, fair=False)
        txt = M_OXC.ascii_map(t, s0, s1)
        lines = txt.splitlines()
        assert len(lines) == 40 and all(len(r) == 40 for r in lines)
        assert "A" in txt and "E" in txt and "#" in txt
        dumps.append((label, txt))
    assert len(dumps) == 3
