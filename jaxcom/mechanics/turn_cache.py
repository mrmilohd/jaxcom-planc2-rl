"""Explicit per-turn cache pytree (`TurnCache`) for cross-step lighting & AI pathfinding reuse.

Kept separate from `EnvState` so `EnvState`'s pytree structure and checksums remain 100% unchanged
for bit-exact references (`integ/ref.py`). Works identically unbatched and under `jax.vmap`/`jax.jit`.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct
from jaxcom.state import EnvParams, EnvState
from jaxcom.mechanics.batching import gcond
from jaxcom.mechanics.lighting import compute_lamp_light, compute_fire_light


@struct.dataclass
class TurnCache:
    """Cached per-turn lighting (JFA lamp/fire fields) and AI BFS distance fields."""
    lamp_light: jnp.ndarray         # int32 (H, W)
    fire_light: jnp.ndarray         # int32 (H, W)
    prev_static_light: jnp.ndarray  # uint8 (H, W)
    prev_fire: jnp.ndarray          # int8  (H, W)
    light_valid: jnp.ndarray        # bool  ()
    ai_team: jnp.ndarray            # int32 ()
    ai_goal: jnp.ndarray            # int32 (2,)
    ai_dist_1x1: jnp.ndarray        # float32 (H, W)
    ai_dist_2x2: jnp.ndarray        # float32 (H, W)
    ai_bfs_valid: jnp.ndarray       # bool  ()
    ai_prev_terrain: jnp.ndarray    # uint8 (H, W)
    ai_prev_edge_w: jnp.ndarray     # uint8 (H, W)
    ai_prev_edge_n: jnp.ndarray     # uint8 (H, W)


def init_turn_cache(state: EnvState, params: EnvParams) -> TurnCache:
    """Create an initialized `TurnCache` for `state` (computes initial JFA lamp/fire light once)."""
    h, w = state.terrain.shape
    z_i32 = jnp.zeros((h, w), dtype=jnp.int32)
    z_u8 = jnp.zeros((h, w), dtype=jnp.uint8)
    slm = state.static_light_map if state.static_light_map is not None else z_u8
    ew = state.edge_w if state.edge_w is not None else z_u8
    en = state.edge_n if state.edge_n is not None else z_u8
    ll = compute_lamp_light(state.static_light_map, params)
    fl = compute_fire_light(state.fire, params)
    return TurnCache(
        lamp_light=ll if ll is not None else z_i32,
        fire_light=fl if fl is not None else z_i32,
        prev_static_light=slm,
        prev_fire=state.fire,
        light_valid=jnp.bool_(True),
        ai_team=jnp.int32(-1),
        ai_goal=jnp.array([-1, -1], dtype=jnp.int32),
        ai_dist_1x1=jnp.full((h, w), jnp.float32(64.0), dtype=jnp.float32),
        ai_dist_2x2=jnp.full((h, w), jnp.float32(64.0), dtype=jnp.float32),
        ai_bfs_valid=jnp.bool_(False),
        ai_prev_terrain=state.terrain,
        ai_prev_edge_w=ew,
        ai_prev_edge_n=en,
    )


def refresh_turn_light_cache(
    state: EnvState,
    params: EnvParams,
    cache: TurnCache,
) -> tuple[jnp.ndarray | None, jnp.ndarray | None, TurnCache]:
    """Recompute JFA lamp/fire light ONLY if `static_light_map` or `fire` changed since `cache`."""
    use_lamp = bool(params.enable_static_lamps_and_oxce_hand_detonation and state.static_light_map is not None)
    use_fire = bool(params.enable_fire_light)
    if use_lamp:
        lamp_dirty = (~cache.light_valid) | jnp.any(state.static_light_map != cache.prev_static_light)
        ll = gcond(
            lamp_dirty,
            lambda _: compute_lamp_light(state.static_light_map, params),
            lambda _: cache.lamp_light,
            None,
        )
        new_slm = state.static_light_map
    else:
        ll = None
        new_slm = cache.prev_static_light

    if use_fire:
        fire_dirty = (~cache.light_valid) | jnp.any(state.fire != cache.prev_fire)
        fl = gcond(
            fire_dirty,
            lambda _: compute_fire_light(state.fire, params),
            lambda _: cache.fire_light,
            None,
        )
        new_fire = state.fire
    else:
        fl = None
        new_fire = cache.prev_fire

    next_cache = cache.replace(
        lamp_light=ll if ll is not None else cache.lamp_light,
        fire_light=fl if fl is not None else cache.fire_light,
        prev_static_light=new_slm,
        prev_fire=new_fire,
        light_valid=jnp.bool_(True),
    )
    return ll, fl, next_cache
