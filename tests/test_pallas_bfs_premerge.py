"""Premerge check (R5.21): Pallas AI BFS kernel (CPU interpret) == jnp Bellman-Ford path, bit-exact."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from jaxcom.bots import ai_module as AM
from jaxcom.state import TILE_FULL_WALL, TILE_DOOR_CLOSED


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("diag", [False, True])
def test_pallas_bfs_matches_jnp(monkeypatch, large, diag):
    rng = np.random.default_rng(7 + 2 * int(large) + int(diag))
    for trial in range(4):
        h, w = (16, 16) if trial % 2 == 0 else (13, 19)
        t = rng.choice([0, 0, 0, 0, 1, TILE_FULL_WALL, TILE_DOOR_CLOSED], size=(h, w)).astype(np.int8)
        terrain = jnp.asarray(t, dtype=jnp.int8)
        goal = jnp.asarray([rng.integers(0, h), rng.integers(0, w)], dtype=jnp.int32)
        monkeypatch.setenv("JAXCOM_PALLAS_BFS", "0")
        ref = AM._bfs_distance_field(terrain, goal, iters=12, large_2x2=large, diag_clip=diag)
        monkeypatch.setenv("JAXCOM_PALLAS_BFS", "1")
        monkeypatch.setenv("JAXCOM_PALLAS_INTERPRET", "1")
        got = AM._bfs_distance_field(terrain, goal, iters=12, large_2x2=large, diag_clip=diag)
        monkeypatch.delenv("JAXCOM_PALLAS_INTERPRET")
        np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))
