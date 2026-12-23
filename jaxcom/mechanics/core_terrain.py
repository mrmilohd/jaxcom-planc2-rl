"""JaxCom-Core v4 destructible terrain (flag `EnvParams.core_destruct`, default False = OFF).

TileEngine::explode / detonate: HE power falls 10 per tile from the target and is cut by walls on the
way (compute_linear_blast_map); a tile part breaks when the power reaching it is >= 2 * its armor,
with no partial damage. A broken wall or tree becomes half cover (rubble); half cover becomes open.
Leftover power can break the rubble in the same blast.

Core tiles carry no MCD id, so armor is one value per class (params core_wall_armor and
core_cover_armor), not the per-object MCD armor. At the default 20, a 50-power grenade breaks walls
within 1 tile.

Core's reset-time tables depend on terrain, so they are rebuilt for the games where a tile changed
(`compact_gwhen`: nothing runs on steps without a break).
"""

from __future__ import annotations

import jax.numpy as jnp

from jaxcom.state import TILE_FULL_WALL, TILE_HALF_COVER, TILE_OPEN
from jaxcom.mechanics.batching import compact_gwhen
from jaxcom.mechanics.core_tables import (
    precompute_core_los_bits, precompute_core_tile_tables, unit_fov_bits, unpack_bits_hw,
)
from jaxcom.mechanics.explosives import compute_linear_blast_map

# Few games break terrain on the same step: small compacted chunks.
_K = dict(min_k=1, frac=256)


def blast_terrain(terrain, center, power, wall_armor: int, cover_armor: int):
    h, w = terrain.shape
    dy = jnp.arange(h, dtype=jnp.int32)[:, None] - center[0]
    dx = jnp.arange(w, dtype=jnp.int32)[None, :] - center[1]
    dist = jnp.sqrt((dy * dy + dx * dx).astype(jnp.float32))
    p = compute_linear_blast_map(terrain, center, power, dist)
    is_wall = terrain == TILE_FULL_WALL
    wall_brk = is_wall & (p >= 2.0 * wall_armor)
    p = p - jnp.where(wall_brk, 2.0 * wall_armor, 0.0)
    is_cov = (terrain == TILE_HALF_COVER) | wall_brk
    cov_brk = is_cov & (p >= 2.0 * cover_armor)
    out = jnp.where(wall_brk, jnp.uint8(TILE_HALF_COVER), terrain)
    return jnp.where(cov_brk, jnp.uint8(TILE_OPEN), out).astype(terrain.dtype)


def refresh_tables(state, params, changed, wall_changed):
    """Rebuild the Core tables derived from terrain where `changed`. LOS only depends on full walls, so the
    expensive LOS bitset (and the unit FoV cut from it) is rebuilt only where `wall_changed`."""
    h, w = state.terrain.shape
    if state.core_los_bits is None:
        return state
    lit_v4 = bool(params.core_lighting_v4)
    night = lit_v4 or bool(params.core_night)
    darkvis = (state.unit_team == 1) if (lit_v4 and params.asymmetric_mode) else None

    def rebuild_los(_):
        los = precompute_core_los_bits(state.terrain, cpp_los=bool(params.core_cpp_rules))
        flats = state.unit_pos[:, 0] * jnp.int32(w) + state.unit_pos[:, 1]
        uv = unit_fov_bits(los, flats, state.unit_facing, state.unit_alive, h, w,
                           core_lit_bits=state.core_lit_bits, is_night=night,
                           core_dusk_bits=state.core_dusk_bits if lit_v4 else None, has_darkvision=darkvis)
        # --- V4 HOOK core_v4_full begin ---
        if params.enable_core_doors and state.core_door_pos is not None:
            from jaxcom.mechanics.core_v4_full import mask_terrain_rebuild_by_doors
            uv = mask_terrain_rebuild_by_doors(uv, state, flats, h, w)
        # --- V4 HOOK core_v4_full end ---
        return los, uv, unpack_bits_hw(uv, h, w).astype(state.unit_visible.dtype)

    los, uv, uvis = compact_gwhen(
        wall_changed, rebuild_los, (state.core_los_bits, state.core_unit_vis_bits, state.unit_visible), **_K)
    info, adj, score = compact_gwhen(
        changed, lambda _: precompute_core_tile_tables(state.terrain, state.light_map, night, los),
        (state.core_tile_info, state.core_walk_adj, state.core_static_score), **_K)
    # --- V4 HOOK core_v4_full begin ---
    if params.enable_core_doors and state.core_los_bits_closed is not None:
        from jaxcom.mechanics.core_v4_full import rebuild_doors_tables_after_terrain
        los_closed, adj = rebuild_doors_tables_after_terrain(state, adj, changed, wall_changed, cpp_los=bool(params.core_cpp_rules))
        state = state.replace(core_los_bits_closed=los_closed)
    # --- V4 HOOK core_v4_full end ---
    return state.replace(core_los_bits=los, core_tile_info=info, core_walk_adj=adj, core_static_score=score,
                         core_unit_vis_bits=uv, unit_visible=uvis)


def step_terrain(s_pre, s_mid, params, enemy_ids, local_a, n: int, act, tile_on=None, tile_pos=None):
    """Step hook, after the action branch: HE throws (slots 11+3N .. 11+4N-1) break terrain.
    tile_on / tile_pos: Brutal tile throw (env.step(..., throw_tile=...)) centred on tile_pos."""
    slot = local_a - (11 + 3 * n)
    is_he = act & (slot >= 0) & (slot < n)
    center = s_pre.unit_pos[enemy_ids[jnp.clip(slot, 0, n - 1)]]
    if tile_on is not None:
        center = jnp.where(tile_on, tile_pos, center)
    power = jnp.asarray(params.rules.he_grenade_power, dtype=jnp.float32)
    terrain = compact_gwhen(
        is_he,
        lambda t: blast_terrain(t, center, power, int(params.core_wall_armor), int(params.core_cover_armor)),
        s_pre.terrain, **_K)
    changed = is_he & jnp.any(terrain != s_pre.terrain)
    wall_changed = is_he & jnp.any((terrain == TILE_FULL_WALL) != (s_pre.terrain == TILE_FULL_WALL))
    return refresh_tables(s_mid.replace(terrain=terrain), params, changed, wall_changed)


def refresh_obs_planes(spatial, priv, prev_state, next_state, explored):
    """Incremental-obs hook: rewrite the terrain planes when terrain changed."""
    changed = jnp.any(next_state.terrain != prev_state.terrain)
    t = jnp.stack([next_state.terrain == c for c in (TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL)], axis=-1)
    sp = spatial.at[..., 0:3].set((t & explored[..., None]).astype(spatial.dtype))
    pr = priv.at[..., 0:2].set(t[..., 1:].astype(priv.dtype))
    return jnp.where(changed, sp, spatial), jnp.where(changed, pr, priv)


V4_TERRAIN_PRESETS = {
    "core_v4_destruct": dict(core_destruct=True),
}
