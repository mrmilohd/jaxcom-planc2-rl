"""JaxCom-Core v4 Full Preset & Cross-Feature Composition Helpers.

Registers the append-only `core_v4_full` (asymmetric X-COM vs Aliens) and
`core_v4_full_fair` (mirrored fair-play) presets that enable all merged Core v4
features together:
  - Six Core v4 additions:
      1. `enable_core_doors` (`enable_doors=True`)
      2. `enable_core_species` (`core_species_mirrored=False` / `True`)
      3. `core_weapon_set="xcom1"` (`DEFAULT_XCOM1_SQUAD_BY_SIZE[8]`)
      4. `core_stamina=True`
      5. `core_wounds=True`
      6. `core_medikit=True` (`enable_medikit`, `enable_exact_medikit`, `enable_unconscious_wakeup`)
  - Merged Core v4 foundation features:
      - `map_gen="blocks_v2"` / `"blocks_v2_fair"`
      - `core_spawn_mode="craft_ufo"` / `"fair"`
      - `core_lighting_v4=True`, `core_enable_flares=True`, `enable_personal_light=True`
      - `core_destruct=False` (3.4x step time; only in `core_v4_destruct`)
      - `core_melee=True`
      - `core_exact_rf=True`
      - `core_stun=True`
      - `max_steps_per_turn=160` (per CORE_AUDIT #1 so 8v8 turns are not truncated at 48 steps)

Also provides exact cross-feature composition helpers for:
  1. `core_rf` + `core_weapons`: infinite-ammo weapons (`weapon_clip_size < 0`, e.g. Laser Rifle)
     remain eligible to reaction-fire when `unit_ammo == 0` (`xcom1/items.rul:494-517`).
  2. `core_rf` + `core_doors`: retaliation reaction fire checks `has_los_core_doors` so
     units that were hit cannot retaliate through closed doors (`TileEngine.cpp:898-1050`).
  3. `core_stun` / `core_medikit` + `core_doors`: unconscious wake-up and medikit revival
     FOV refreshes apply `mask_fov_bits_by_doors` so revived units do not see through closed doors.
  4. `core_terrain` + `core_doors`: HE terrain destruction updates `core_los_bits_closed` on
     wall breaks, masks rebuilt unit FOV by closed doors, and preserves closed-door diagonal
     corner-clipping in `core_walk_adj` (`Pathfinding.cpp:747-817`).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from jaxcom.mechanics.batching import compact_gwhen
from jaxcom.mechanics.core_doors import has_los_core_doors, mask_fov_bits_by_doors
from jaxcom.mechanics.core_tables import _DIR_DX, _DIR_DY, precompute_core_los_bits
from jaxcom.mechanics.core_weapons import CORE_WEAPON_SET_XCOM1, DEFAULT_XCOM1_SQUAD_BY_SIZE
from jaxcom.state import EnvParams, EnvState, TILE_DOOR_CLOSED, TILE_FULL_WALL

_K_TERRAIN = dict(min_k=1, frac=256)


def register_core_v4_full_presets(
    core_presets: dict[str, dict[str, Any]],
    core_preset_aliases: dict[str, str],
) -> None:
    """Append-only registration of `core_v4_full` and `core_v4_full_fair` presets."""
    shared_extra_flags = frozenset({
        "enable_personal_light",
        "enable_doors",
        "enable_core_doors",
        "enable_core_species",
        "enable_medikit",
        "enable_exact_medikit",
        "enable_unconscious_wakeup",
        "enable_melee",
        "enable_proximity_mines",
        "enable_grenade_prime_tu",
    })
    shared_v4_overrides = {
        "core_destruct": False,  # 3.4x step time: only in core_v4_destruct
        "core_melee": True,
        "core_stamina": True,
        "core_wounds": True,
        "core_medikit": True,
        "core_stun": True,
        "core_exact_he": True,
        "core_prox": True,
        "max_steps_per_turn": 160,
    }

    core_presets["core_v4_full"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": DEFAULT_XCOM1_SQUAD_BY_SIZE[8],
        "map_gen": "blocks_v2",
        "spawn_mode": "craft_ufo",
        "core_lighting_v4": True,
        "core_enable_flares": True,
        "core_weapon_set": CORE_WEAPON_SET_XCOM1,
        "core_exact_rf": True,
        "core_species_mirrored": False,
        "extra_flags": shared_extra_flags,
        "v4_overrides": dict(shared_v4_overrides),
    }

    core_presets["core_v4_full_fair"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": DEFAULT_XCOM1_SQUAD_BY_SIZE[8],
        "map_gen": "blocks_v2_fair",
        "spawn_mode": "fair",
        "core_lighting_v4": True,
        "core_enable_flares": True,
        "core_weapon_set": CORE_WEAPON_SET_XCOM1,
        "core_exact_rf": True,
        "core_species_mirrored": True,
        "extra_flags": shared_extra_flags,
        "v4_overrides": dict(shared_v4_overrides),
    }

    core_preset_aliases["v4_full"] = "core_v4_full"
    core_preset_aliases["v4_full_fair"] = "core_v4_full_fair"


def core_rf_has_ammo_xcom1(
    has_ammo: jnp.ndarray,
    params: EnvParams,
    wids: jnp.ndarray,
) -> jnp.ndarray:
    """Allow infinite-ammo weapons (`weapon_clip_size < 0`, e.g. Laser Rifle) to RF at ammo=0."""
    if params.core_cpp_rules:
        return (wids >= 0) & (has_ammo | (params.rules.weapon_clip_size[jnp.maximum(jnp.int32(0), wids)] < 0))
    return has_ammo | (params.rules.weapon_clip_size[wids] < 0)


def core_rf_retal_los_doors(
    retal_los: jnp.ndarray,
    cur_st: EnvState,
    u_flats: jnp.ndarray,
    a_flat: jnp.ndarray,
    w_map: int,
) -> jnp.ndarray:
    """Mask exact-RF retaliation LOS by closed doors via `has_los_core_doors`."""
    dw = getattr(cur_st, "core_door_west", None)
    dn = getattr(cur_st, "core_door_north", None)
    return retal_los & jax.vmap(
        lambda uf: has_los_core_doors(
            cur_st.core_los_bits,
            cur_st.core_los_bits_closed,
            cur_st.core_door_pos,
            cur_st.core_door_closed,
            uf,
            a_flat,
            w_map,
            door_w=dw,
            door_n=dn,
            terrain=cur_st.terrain,
        )
    )(u_flats)


def mask_stun_woke_fov_by_doors(
    uvis_b: jnp.ndarray,
    state: EnvState,
    new_pos: jnp.ndarray,
    new_alive: jnp.ndarray,
    vis_chg: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """Apply closed-door shadow masking to unit FOV bitsets updated on stun KO / wake-up."""
    from jaxcom.mechanics.batching import gwhen

    def _do(uv):
        all_flats = new_pos[:, 0].astype(jnp.int32) * jnp.int32(w) + new_pos[:, 1].astype(jnp.int32)
        dw = getattr(state, "core_door_west", None)
        dn = getattr(state, "core_door_north", None)
        masked = mask_fov_bits_by_doors(
            uv, state.core_door_pos, state.core_door_closed, all_flats, h, w,
            door_w=dw, door_n=dn, terrain=state.terrain, active=vis_chg,
        )
        return jnp.where(new_alive[:, None], masked, jnp.uint32(0))

    return gwhen(vis_chg, _do, uvis_b)


def mask_medikit_revive_fov_by_doors(
    tgt_bits: jnp.ndarray,
    state: EnvState,
    tgt_flat: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """Apply closed-door shadow masking to a medikit-revived ally's FOV bitset."""
    dw = getattr(state, "core_door_west", None)
    dn = getattr(state, "core_door_north", None)
    return mask_fov_bits_by_doors(
        tgt_bits, state.core_door_pos, state.core_door_closed, tgt_flat, h, w,
        door_w=dw, door_n=dn, terrain=state.terrain,
    )


def mask_terrain_rebuild_by_doors(
    uv: jnp.ndarray,
    state: EnvState,
    flats: jnp.ndarray,
    h: int,
    w: int,
) -> jnp.ndarray:
    """Mask rebuilt unit FOV bitsets by closed doors after a wall break."""
    dw = getattr(state, "core_door_west", None)
    dn = getattr(state, "core_door_north", None)
    out = mask_fov_bits_by_doors(
        uv, state.core_door_pos, state.core_door_closed, flats, h, w,
        door_w=dw, door_n=dn, terrain=state.terrain,
    )
    return jnp.where(state.unit_alive[:, None], out, jnp.uint32(0))


def rebuild_doors_tables_after_terrain(
    state: EnvState,
    adj: jnp.ndarray,
    changed: jnp.ndarray,
    wall_changed: jnp.ndarray,
    cpp_los: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Rebuild `core_los_bits_closed` on wall breaks and preserve closed-door diag-clip in `core_walk_adj`."""
    h, w = state.terrain.shape

    def _rebuild_closed(_):
        t_closed = jnp.where(state.door_orig_mask, jnp.uint8(TILE_FULL_WALL), state.terrain)
        return precompute_core_los_bits(t_closed, cpp_los=cpp_los)

    los_closed = compact_gwhen(
        wall_changed, _rebuild_closed, state.core_los_bits_closed, **_K_TERRAIN
    )

    def _fix_diag(adj_in):
        ys = jnp.arange(h, dtype=jnp.int32)[:, None]
        xs = jnp.arange(w, dtype=jnp.int32)[None, :]
        out = adj_in
        for d in (1, 3, 5, 7):
            sdy, sdx = _DIR_DY[d], _DIR_DX[d]
            ny_c = jnp.clip(ys + sdy, 0, h - 1)
            nx_c = jnp.clip(xs + sdx, 0, w - 1)
            c1_ok = state.terrain[ny_c, xs] != TILE_DOOR_CLOSED
            c2_ok = state.terrain[ys, nx_c] != TILE_DOOR_CLOSED
            keep_bit = ~(jnp.uint8(1) << jnp.uint8(d))
            out = jnp.where(c1_ok & c2_ok, out, out & keep_bit)
        return out

    adj_fixed = compact_gwhen(changed, _fix_diag, adj, **_K_TERRAIN)
    return los_closed, adj_fixed
