"""JaxCom-Core v4 Stamina / Energy mechanics (flag `EnvParams.core_stamina`, default False = OFF).

Exact port of OpenXcom stamina / energy rules from SupSuper_OpenXcom:
  - Initial energy:
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:123  (`_energy = _stats.stamina;`)
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:242  (`_energy = _stats.stamina;`)
      Core reset already initializes `unit_energy = unit_max_energy = 60` (standard soldier stamina).
  - Movement energy cost & legality check:
      SupSuper_OpenXcom/src/Battlescape/UnitWalkBState.cpp:296   (`int energy = tu;`)
      SupSuper_OpenXcom/src/Battlescape/UnitWalkBState.cpp:319   (`if (energy / 2 > _unit->getEnergy())`)
      SupSuper_OpenXcom/src/Battlescape/UnitWalkBState.cpp:404   (`_unit->spendEnergy(energy)`)
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1394-1407    (`int eu = tu / 2; if (eu <= _energy) _energy -= eu;`)
      On flat Core open terrain: orthogonal move_tu=4 -> eu=2, diagonal move_tu=6 -> eu=3.
      Turning while walking and standing from kneel cost 0 energy in OpenXcom.
  - Per-turn energy recovery:
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:3136-3150 (`BattleUnit::recoverTimeUnits()`):
          if (!isOut()) {
              ENRecovery = initStats.tu / 3;
              ENRecovery -= (_energy * (_fatalWounds[BODYPART_TORSO] * 10)) / 100;
              _energy = std::max(0, std::min(baseStats.stamina, _energy + ENRecovery));
          }
      Note: When `unit_body_wounds` is None (wounds off), torso wounds = 0.
      When `core_v4_wounds` is enabled, `BODYPART_TORSO` (index 1) automatically reduces recovery.

Approximations / Core scope notes:
  - Core has no running toggle (`_action.run`), no flying (`dir >= DIR_UP`), and flat open terrain
    (so `move_tu` is 4 orthogonal / 6 diagonal -> `eu = 2 / 3`).
  - Core soldiers use `unit_max_tu // 3` for `ENRecovery` (`BattleUnit.cpp:3141`), matching
    OpenXcom soldier recovery (60 // 3 = 20 EU/turn).
"""

from __future__ import annotations

import jax.numpy as jnp

from jaxcom.mechanics.batching import set_at
from jaxcom.state import BODYPART_TORSO, EnvParams, EnvState, TILE_DOOR_CLOSED


def move_energy_cost(move_tu: jnp.ndarray) -> jnp.ndarray:
    """Energy cost for a walk step: `tu // 2` (BattleUnit.cpp:1396, UnitWalkBState.cpp:296,319)."""
    return jnp.asarray(move_tu, dtype=jnp.int32) // jnp.int32(2)


def wrap_mask(base_fn, state: EnvState, params: EnvParams, ally_ids: jnp.ndarray, move_tu_8: jnp.ndarray):
    """Mask hook: require `unit_energy >= move_tu // 2` for 8-dir move slots 0..7."""
    eu_cost_8 = move_energy_cost(move_tu_8)
    cpp_door_eu = bool(params.core_cpp_rules and params.enable_core_doors)
    if cpp_door_eu:
        from jaxcom.mechanics.core_tables import _DIR_DX, _DIR_DY
        h, w = state.terrain.shape
        dir_dy = jnp.asarray(_DIR_DY, dtype=jnp.int32)
        dir_dx = jnp.asarray(_DIR_DX, dtype=jnp.int32)
        move_tu_i = jnp.asarray(move_tu_8, dtype=jnp.int32)

    def fn(local_u):
        row = base_fn(local_u)
        uid = ally_ids[local_u]
        if cpp_door_eu:
            # UnitWalkBState.cpp:311,328, Pathfinding.cpp:527-568,690,784, Armor.h:145:
            # walking through a closed door adds 4 wall TU (+2 EU).
            pos = state.unit_pos[uid]
            if getattr(state, "core_door_west", None) is not None and getattr(state, "core_door_north", None) is not None:
                from jaxcom.mechanics.core_doors import edge_door_walk_cross_8
                is_door_8 = edge_door_walk_cross_8(state.core_door_west, state.core_door_north, pos, h, w)
            else:
                ny = pos[0] + dir_dy
                nx = pos[1] + dir_dx
                in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                is_door_8 = in_b & (state.terrain[jnp.clip(ny, 0, h - 1), jnp.clip(nx, 0, w - 1)] == TILE_DOOR_CLOSED)
            eff_eu_8 = move_energy_cost(move_tu_i + jnp.where(is_door_8, jnp.int32(4), jnp.int32(0)))
            has_eu = state.unit_energy[uid] >= eff_eu_8
        else:
            has_eu = state.unit_energy[uid] >= eu_cost_8
        return row.at[:8].set(row[:8] & has_eu)

    return fn


def apply_move_energy(
    s_pre: EnvState,
    s_mid: EnvState,
    uid: jnp.ndarray,
    local_a: jnp.ndarray,
    do_act: jnp.ndarray,
    move_tu: jnp.ndarray | None = None,
    params: EnvParams | None = None,
) -> EnvState:
    """Step hook: deduct `move_tu // 2` energy on a move action (local_a in 0..7)."""
    cpp_rules = bool(params is not None and params.core_cpp_rules)
    is_move = do_act & (local_a < jnp.int32(8))
    if cpp_rules:
        # UnitWalkBState.cpp:401: energy is only spent when the unit actually moves to destination.
        is_move = is_move & jnp.any(s_mid.unit_pos[uid] != s_pre.unit_pos[uid])
    d = jnp.clip(local_a, 0, 7)
    is_diag = (d & jnp.int32(1)) == jnp.int32(1)
    if move_tu is None:
        if getattr(s_pre, "terrain_tu_cost", None) is not None:
            dst = s_mid.unit_pos[uid]
            raw = s_pre.terrain_tu_cost[dst[0], dst[1]].astype(jnp.int32)
            orth = jnp.where(raw <= jnp.int32(0), jnp.int32(4), raw)
            diag = (orth * jnp.int32(3)) // jnp.int32(2)
            eff_tu = jnp.minimum(jnp.int32(100), jnp.where(is_diag, diag, orth))
        else:
            eff_tu = jnp.where(is_diag, jnp.int32(6), jnp.int32(4))
        if cpp_rules and bool(params.enable_core_doors):
            if getattr(s_pre, "core_door_west", None) is not None and getattr(s_pre, "core_door_north", None) is not None:
                from jaxcom.mechanics.core_doors import edge_door_walk_cross_8
                h_d, w_d = s_pre.terrain.shape
                crossed = edge_door_walk_cross_8(s_pre.core_door_west, s_pre.core_door_north, s_pre.unit_pos[uid], h_d, w_d)[d]
                eff_tu = eff_tu + jnp.where(crossed, jnp.int32(4), jnp.int32(0))
            else:
                dst = s_mid.unit_pos[uid]
                eff_tu = eff_tu + jnp.where(
                    s_pre.terrain[dst[0], dst[1]] == TILE_DOOR_CLOSED, jnp.int32(4), jnp.int32(0)
                )
    else:
        eff_tu = jnp.asarray(move_tu, dtype=jnp.int32)
    eu_cost = move_energy_cost(eff_tu)
    new_e = jnp.maximum(jnp.int32(0), s_pre.unit_energy[uid] - eu_cost)
    new_energy = jnp.where(is_move, set_at(s_mid.unit_energy, uid, new_e), s_mid.unit_energy)
    return s_mid.replace(unit_energy=new_energy)


def recover_turn_energy(state: EnvState, next_team: jnp.ndarray) -> EnvState:
    """End-turn hook: recover energy for living, conscious units of `next_team` (BattleUnit.cpp:3136-3150)."""
    is_nxt = (state.unit_team == next_team) & state.unit_alive & (~state.unit_unconscious)
    en_rec = state.unit_max_tu.astype(jnp.int32) // jnp.int32(3)
    if state.unit_body_wounds is not None:
        torso_w = state.unit_body_wounds[:, BODYPART_TORSO].astype(jnp.int32)
        en_rec = en_rec - (state.unit_energy.astype(jnp.int32) * (torso_w * jnp.int32(10))) // jnp.int32(100)
    rec_e = jnp.clip(
        state.unit_energy.astype(jnp.int32) + en_rec,
        jnp.int32(0),
        state.unit_max_energy.astype(jnp.int32),
    ).astype(state.unit_energy.dtype)
    new_energy = jnp.where(is_nxt, rec_e, state.unit_energy)
    return state.replace(unit_energy=new_energy)


def append_stamina_obs(feat: jnp.ndarray, state: EnvState, uid: jnp.ndarray) -> jnp.ndarray:
    """Obs hook (append-only): append normalized `energy_frac` after the last existing Core entity channel."""
    energy_frac = state.unit_energy[uid].astype(jnp.float32) / jnp.maximum(
        state.unit_max_energy[uid].astype(jnp.float32), jnp.float32(1.0)
    )
    return jnp.concatenate([feat, jnp.array([energy_frac], dtype=jnp.float32)], axis=0)


V4_STAMINA_PRESETS = {
    "core_v4_stamina": dict(core_stamina=True),
}
