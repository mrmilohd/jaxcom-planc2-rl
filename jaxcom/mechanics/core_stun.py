"""JaxCom-Core v4 Stun, Unconsciousness & Wake-up mechanics (flag `EnvParams.core_stun`, default False = OFF).

Exact port of OpenXcom stun damage, knockout, per-turn stun recovery, and unconscious wake-up
from SupSuper_OpenXcom:
  - Incidental stun on penetrating conventional HP damage (`power = net_dmg > 0`, `type != DT_IN`):
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1196-1202:
          if (type != DT_IN) {
              if (_armor->getDamageModifier(DT_STUN) > 0.0) {
                  // conventional weapons can cause additional stun damage
                  _stunlevel += RNG::generate(0, power / 4);
              }
          }
      Note: `RNG::generate(0, power / 4)` is inclusive `[0, power // 4]`.
  - Knockout (KO) when `stun >= health` and `health > 0`:
      SupSuper_OpenXcom/src/Battlescape/BattlescapeGame.cpp:612,769:
          else if ((*j)->getStunlevel() >= (*j)->getHealth() && (*j)->getStatus() != STATUS_UNCONSCIOUS)
              killStat.status = STATUS_UNCONSCIOUS;
      SupSuper_OpenXcom/src/Battlescape/UnitFallBState.cpp:80:
          if ((*unit)->getHealth() == 0 || (*unit)->getStunlevel() >= (*unit)->getHealth())
      Knocked-out units leave `unit_grid`, lose vision, set `unit_alive=False`, `unit_unconscious=True`,
      `unit_tu=0`, and trigger casualty morale (`apply_core_casualty_morale`).
  - Per-turn stun recovery (1 pt/turn):
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1227-1231 (`healStun`):
          _stunlevel -= power; if (_stunlevel < 0) _stunlevel = 0;
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1705-1709 (`prepareNewTurn`):
          if (_stunlevel > 0 && (_armor->getSize() == 1 || !isOut()))
              healStun(1);
  - Unconscious wake-up & placement:
      SupSuper_OpenXcom/src/Savegame/SavedBattleGame.cpp:1514,1524-1558 (`reviveUnconsciousUnits`):
          if ((*i)->getStatus() == STATUS_UNCONSCIOUS && (*i)->getStunlevel() < (*i)->getHealth() && (*i)->getHealth() > 0)
              if (placeUnitNearPosition((*i), originalPosition, largeUnit)) {
                  (*i)->turn(false);
                  (*i)->kneel(false);
                  getTileEngine()->calculateFOV((*i));
              }
      SupSuper_OpenXcom/src/Savegame/SavedBattleGame.cpp:1791-1822 (`placeUnitNearPosition`):
          Tries `entryPoint` first; if occupied/blocked, searches 8 directions in exact clockwise
          order `dir = 0..7`: `N(-1,0), NE(-1,1), E(0,1), SE(1,1), S(1,0), SW(1,-1), W(0,-1), NW(-1,-1)`.
          If no free open tile exists, the unit remains unconscious.
      Consistent with `env.py:6774` (Full mode), waking units on `next_team` recover TUs (minus
      leg-wound penalty if `core_wounds` is active) and stand up (`unit_kneeling = False`).

Approximations / Core scope notes:
  - Core maps are flat (single elevation, no flying/MT_FLY z+1 fallback in `placeUnitNearPosition`)
    and 1x1 units (`~unit_is_large`), with no body-carrying inventory items.
  - Incidental stun uses `jax.random.bits` modulo `(power // 4 + 1)` to minimize jaxpr cost.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.mechanics.batching import add_at, clear_grid_at, set_at
from jaxcom.mechanics.combat import apply_core_casualty_morale
from jaxcom.mechanics.core_tables import (
    team_vis_bits_from_units,
    unit_fov_bits,
    unpack_bits_hw,
)
from jaxcom.rules import DT_STUN
from jaxcom.state import (
    BODYPART_LEFTLEG,
    BODYPART_RIGHTLEG,
    BODYPART_TORSO,
    EnvParams,
    EnvState,
    TILE_DOOR_CLOSED,
    TILE_FULL_WALL,
    TILE_OPEN,
)

# Exact OpenXcom placeUnitNearPosition search order: entryPoint first, then dir 0..7 (N..NW).
# SavedBattleGame.cpp:1800-1801: xArray={0,1,1,1,0,-1,-1,-1}, yArray={-1,-1,0,1,1,1,0,-1}.
_WAKE_DY = (0, -1, -1, 0, 1, 1, 1, 0, -1)
_WAKE_DX = (0, 0, 1, 1, 1, 0, -1, -1, -1)


def apply_bullet_stun(
    state: EnvState,
    params: EnvParams,
    target_idx: jnp.ndarray,
    shooter_team: jnp.ndarray,
    net_dmg: jnp.ndarray,
    did_hit: jnp.ndarray,
) -> EnvState:
    """Bullet hit hook (BattleUnit.cpp:1196-1202, BattlescapeGame.cpp:612): incidental stun + KO."""
    rng, k_st = jax.random.split(state.rng, 2)
    surv_hit = did_hit & (net_dmg > 0) & state.unit_alive[target_idx]
    at = jnp.clip(state.unit_armor_id[target_idx].astype(jnp.int32), 0, params.rules.armor_dmg_mod.shape[0] - 1)
    can_stun = params.rules.armor_dmg_mod[at, DT_STUN] > jnp.float32(0.0)

    # Xilmi OXCE RuleDamageType.cpp:35,230,330: round(RNG(0, net_dmg) * 0.25f) = (RNG(0, net_dmg) + 2) // 4
    r_u = jax.random.bits(k_st, (), dtype=jnp.uint32)
    span = (jnp.maximum(jnp.int32(0), net_dmg) + jnp.int32(1)).astype(jnp.uint32)
    raw_roll = (r_u % span).astype(jnp.int32)
    stun_add = jnp.where(surv_hit & can_stun, (raw_roll + jnp.int32(2)) // jnp.int32(4), jnp.int32(0))

    n_u = state.unit_hp.shape[0]
    m_tgt = jnp.arange(n_u, dtype=jnp.int32) == target_idx
    # Unit.h:79, BattleUnit.cpp:2035: stun capped at 4 * max_hp
    max_stun_t = jnp.int32(4) * state.unit_max_hp[target_idx].astype(jnp.int32)
    new_stun_t = jnp.minimum(state.unit_stun[target_idx].astype(jnp.int32) + stun_add, max_stun_t)
    new_stun = jnp.where(m_tgt, new_stun_t.astype(state.unit_stun.dtype), state.unit_stun)

    ko = surv_hit & (state.unit_hp[target_idx] > 0) & (new_stun_t >= state.unit_hp[target_idx].astype(jnp.int32))
    ko_mask = m_tgt & ko

    new_alive = state.unit_alive & (~ko_mask)
    new_unconc = state.unit_unconscious | ko_mask
    if params.core_cpp_rules:
        # UnitDieBState.cpp:66,318-321: KO sets direction=3, drops weapon/ammo/HE, and never clears TU.
        new_tu = state.unit_tu
        new_facing = jnp.where(ko_mask, jnp.int32(3), state.unit_facing)
        new_weapon_id = jnp.where(ko_mask, jnp.int32(-1), state.unit_weapon_id)
        new_ammo = jnp.where(ko_mask, jnp.int32(0), state.unit_ammo)
        new_he = jnp.where(ko_mask, jnp.int32(0), state.unit_he_grenades)
    else:
        new_tu = jnp.where(ko_mask, jnp.int32(0), state.unit_tu)
        new_facing = state.unit_facing
        new_weapon_id = state.unit_weapon_id
        new_ammo = state.unit_ammo
        new_he = state.unit_he_grenades
    new_grid = clear_grid_at(state.unit_grid, state.unit_pos, ko_mask)
    new_energy = state.unit_energy  # KO leaves energy unchanged (fix NameError from 2794682)

    new_morale = state.unit_morale
    if params.enable_morale and not params.core_exact_morale:  # V4 HOOK morale: a KO moves nobody's morale
        new_morale = apply_core_casualty_morale(
            new_morale,
            state.unit_alive,
            state.unit_team,
            state.unit_pos,
            state.core_unit_vis_bits,
            ko_mask,
            shooter_team,
            state.terrain.shape[1],
        )

    new_core_uvis = state.core_unit_vis_bits
    if new_core_uvis is not None:
        new_core_uvis = jnp.where(ko_mask[:, None], jnp.uint32(0), new_core_uvis)

    return state.replace(
        rng=rng,
        unit_stun=new_stun,
        unit_alive=new_alive,
        unit_unconscious=new_unconc,
        unit_tu=new_tu,
        unit_facing=new_facing,
        unit_weapon_id=new_weapon_id,
        unit_ammo=new_ammo,
        unit_he_grenades=new_he,
        unit_energy=new_energy,
        unit_grid=new_grid,
        unit_morale=new_morale,
        core_unit_vis_bits=new_core_uvis,
    )


def apply_blast_stun(
    state: EnvState,
    params: EnvParams,
    net_u_dmg: jnp.ndarray,
    u_in_blast: jnp.ndarray,
    t_team: jnp.ndarray,
    include_unconc: bool = False,
) -> EnvState:
    """HE blast hook (BattleUnit.cpp:1196-1202, BattlescapeGame.cpp:612): incidental stun + KO."""
    rng, k_st = jax.random.split(state.rng, 2)
    n_u = state.unit_hp.shape[0]
    elig = (state.unit_alive | (state.unit_unconscious & (state.unit_hp > 0))) if include_unconc else state.unit_alive
    surv = u_in_blast & elig & (net_u_dmg > 0)
    at = jnp.clip(state.unit_armor_id.astype(jnp.int32), 0, params.rules.armor_dmg_mod.shape[0] - 1)
    can_stun = params.rules.armor_dmg_mod[at, DT_STUN] > jnp.float32(0.0)

    # Xilmi OXCE RuleDamageType.cpp:35,230,330: round(RNG(0, net_dmg) * 0.25f) = (RNG(0, net_dmg) + 2) // 4
    r_u = jax.random.bits(k_st, (n_u,), dtype=jnp.uint32)
    span = (jnp.maximum(jnp.int32(0), net_u_dmg) + jnp.int32(1)).astype(jnp.uint32)
    raw_roll = (r_u % span).astype(jnp.int32)
    stun_add = jnp.where(surv & can_stun, (raw_roll + jnp.int32(2)) // jnp.int32(4), jnp.int32(0))

    # Unit.h:79, BattleUnit.cpp:2035: stun capped at 4 * max_hp
    max_stun = jnp.int32(4) * state.unit_max_hp.astype(jnp.int32)
    new_stun = jnp.minimum(state.unit_stun.astype(jnp.int32) + stun_add, max_stun).astype(state.unit_stun.dtype)
    ko_mask = surv & (state.unit_hp > 0) & (new_stun.astype(jnp.int32) >= state.unit_hp.astype(jnp.int32))
    if params.core_cpp_rules:
        ko_mask = ko_mask & state.unit_alive

    new_alive = state.unit_alive & (~ko_mask)
    new_unconc = state.unit_unconscious | ko_mask
    if params.core_cpp_rules:
        # UnitDieBState.cpp:66,318-321: KO sets direction=3, drops weapon/ammo/HE, and never clears TU.
        new_tu = state.unit_tu
        new_facing = jnp.where(ko_mask, jnp.int32(3), state.unit_facing)
        new_weapon_id = jnp.where(ko_mask, jnp.int32(-1), state.unit_weapon_id)
        new_ammo = jnp.where(ko_mask, jnp.int32(0), state.unit_ammo)
        new_he = jnp.where(ko_mask, jnp.int32(0), state.unit_he_grenades)
    else:
        new_tu = jnp.where(ko_mask, jnp.int32(0), state.unit_tu)
        new_facing = state.unit_facing
        new_weapon_id = state.unit_weapon_id
        new_ammo = state.unit_ammo
        new_he = state.unit_he_grenades
    new_grid = clear_grid_at(state.unit_grid, state.unit_pos, ko_mask)
    new_energy = state.unit_energy  # KO leaves energy unchanged (fix NameError from 2794682)

    new_morale = state.unit_morale
    if params.enable_morale and not params.core_exact_morale:  # V4 HOOK morale: a KO moves nobody's morale
        new_morale = apply_core_casualty_morale(
            new_morale,
            state.unit_alive,
            state.unit_team,
            state.unit_pos,
            state.core_unit_vis_bits,
            ko_mask,
            t_team,
            state.terrain.shape[1],
        )

    new_core_uvis = state.core_unit_vis_bits
    if new_core_uvis is not None:
        new_core_uvis = jnp.where(ko_mask[:, None], jnp.uint32(0), new_core_uvis)

    return state.replace(
        rng=rng,
        unit_stun=new_stun,
        unit_alive=new_alive,
        unit_unconscious=new_unconc,
        unit_tu=new_tu,
        unit_facing=new_facing,
        unit_weapon_id=new_weapon_id,
        unit_ammo=new_ammo,
        unit_he_grenades=new_he,
        unit_energy=new_energy,
        unit_grid=new_grid,
        unit_morale=new_morale,
        core_unit_vis_bits=new_core_uvis,
    )


def apply_turn_stun(
    state: EnvState,
    params: EnvParams,
    next_team: jnp.ndarray,
) -> EnvState:
    """End-turn hook (BattleUnit.cpp:1705-1709, SavedBattleGame.cpp:1524-1558,1791-1822):
    bleed-induced KO, -1 stun recovery, and unconscious wake-up with sequential placement.
    """
    h, w = state.terrain.shape
    n_u = state.unit_hp.shape[0]
    is_nxt_team = state.unit_team == next_team

    if params.core_cpp_rules:
        # 1. Recover 1 stun/turn BEFORE checkForCasualties (BattleUnit.cpp:3048-3054,3204).
        can_rec_stun = is_nxt_team & (state.unit_alive | state.unit_unconscious) & ((~state.unit_is_large) | state.unit_alive)
        dec_stun = jnp.maximum(jnp.int32(0), state.unit_stun.astype(jnp.int32) - jnp.int32(1))
        new_stun = jnp.where(can_rec_stun, dec_stun, state.unit_stun.astype(jnp.int32)).astype(state.unit_stun.dtype)

        # 2. Unconscious wake-up (SavedBattleGame.cpp:1283,2590-2614) BEFORE checkForCasualties.
        alive_1 = state.unit_alive
        unconc_1 = state.unit_unconscious
        tu_1 = state.unit_tu
        grid_1 = state.unit_grid
        can_wake = (
            unconc_1
            & (~alive_1)
            & (~state.unit_is_large)
            & (state.unit_hp > 0)
            & (new_stun.astype(jnp.int32) < state.unit_hp.astype(jnp.int32))
        )
    else:
        # 1. Bleed-induced KO (BattlescapeGame.cpp:612,620): if wounds dropped hp <= stun while alive.
        bleed_ko = (
            is_nxt_team
            & state.unit_alive
            & (state.unit_hp > 0)
            & (state.unit_stun.astype(jnp.int32) >= state.unit_hp.astype(jnp.int32))
        )
        alive_1 = state.unit_alive & (~bleed_ko)
        unconc_1 = state.unit_unconscious | bleed_ko
        tu_1 = jnp.where(bleed_ko, jnp.int32(0), state.unit_tu)
        grid_1 = clear_grid_at(state.unit_grid, state.unit_pos, bleed_ko)

        # 2. Recover 1 stun/turn for next_team units (BattleUnit.cpp:1705-1709).
        can_rec_stun = is_nxt_team & (alive_1 | unconc_1) & ((~state.unit_is_large) | alive_1)
        dec_stun = jnp.maximum(jnp.int32(0), state.unit_stun.astype(jnp.int32) - jnp.int32(1))
        new_stun = jnp.where(can_rec_stun, dec_stun, state.unit_stun.astype(jnp.int32)).astype(state.unit_stun.dtype)

        # 3. Unconscious wake-up (SavedBattleGame.cpp:1524-1558, placeUnitNearPosition:1791-1822).
        can_wake = (
            unconc_1
            & (~alive_1)
            & (~state.unit_is_large)
            & (state.unit_hp > 0)
            & (new_stun.astype(jnp.int32) < state.unit_hp.astype(jnp.int32))
        )

    dy9 = jnp.array(_WAKE_DY, dtype=jnp.int32)
    dx9 = jnp.array(_WAKE_DX, dtype=jnp.int32)

    def _place_one(grid_c, u_idx):
        elig = can_wake[u_idx]
        oy = state.unit_pos[u_idx, 0].astype(jnp.int32)
        ox = state.unit_pos[u_idx, 1].astype(jnp.int32)
        cy = oy + dy9
        cx = ox + dx9
        in_b = (cy >= 0) & (cy < h) & (cx >= 0) & (cx < w)
        sy = jnp.clip(cy, 0, h - 1)
        sx = jnp.clip(cx, 0, w - 1)
        t_c1 = state.terrain[oy, sx]
        t_c2 = state.terrain[sy, ox]
        c_blk = (
            (t_c1 == TILE_FULL_WALL)
            | (t_c1 == TILE_DOOR_CLOSED)
            | (t_c2 == TILE_FULL_WALL)
            | (t_c2 == TILE_DOOR_CLOSED)
        )
        is_diag = (dy9 != 0) & (dx9 != 0)
        valid = in_b & (state.terrain[sy, sx] == TILE_OPEN) & (grid_c[sy, sx] < 0) & ((~is_diag) | (~c_blk))
        found = elig & jnp.any(valid)
        best = jnp.argmax(valid)
        py = sy[best]
        px = sx[best]
        new_pos_u = jnp.where(found, jnp.array([py, px], dtype=state.unit_pos.dtype), state.unit_pos[u_idx])
        grid_n = jnp.where(found, grid_c.at[py, px].set(u_idx.astype(jnp.int8)), grid_c)
        return grid_n, (found, new_pos_u)

    new_grid, (woke_mask, new_pos) = jax.lax.scan(_place_one, grid_1, jnp.arange(n_u, dtype=jnp.int32))

    new_alive = alive_1 | woke_mask
    new_unconc = unconc_1 & (~woke_mask)
    new_kneel = jnp.where(woke_mask, jnp.bool_(False), state.unit_kneeling)

    # Restore TU on wakeup turn for next_team units (minus leg wounds if core_wounds is on).
    rec_tu = state.unit_max_tu.astype(jnp.int32)
    if params.core_wounds and state.unit_body_wounds is not None:
        leg_w = (
            state.unit_body_wounds[:, BODYPART_RIGHTLEG].astype(jnp.int32)
            + state.unit_body_wounds[:, BODYPART_LEFTLEG].astype(jnp.int32)
        )
        rec_tu = jnp.maximum(jnp.int32(0), rec_tu - (rec_tu * (leg_w * jnp.int32(10))) // jnp.int32(100))
    new_tu = jnp.where(woke_mask & is_nxt_team, rec_tu.astype(tu_1.dtype), tu_1)

    if params.core_cpp_rules:
        # 3. Bleed-induced KO AFTER prepareStun & reviveUnconsciousUnits across BOTH teams (BattlescapeGame.cpp:699,834,1003-1028).
        bleed_ko = (
            new_alive
            & (state.unit_hp > 0)
            & (new_stun.astype(jnp.int32) >= state.unit_hp.astype(jnp.int32))
        )
        new_alive = new_alive & (~bleed_ko)
        new_unconc = new_unconc | bleed_ko
        # UnitDieBState.cpp:66,318-321: KO sets direction=3, drops weapon/ammo/HE, and never clears TU.
        new_grid = clear_grid_at(new_grid, new_pos, bleed_ko)
        new_facing = jnp.where(bleed_ko, jnp.int32(3), state.unit_facing)
        new_weapon_id = jnp.where(bleed_ko, jnp.int32(-1), state.unit_weapon_id)
        new_ammo = jnp.where(bleed_ko, jnp.int32(0), state.unit_ammo)
        new_he = jnp.where(bleed_ko, jnp.int32(0), state.unit_he_grenades)
    else:
        new_facing = state.unit_facing
        new_weapon_id = state.unit_weapon_id
        new_ammo = state.unit_ammo
        new_he = state.unit_he_grenades

    morale_1 = state.unit_morale
    if params.enable_morale and not params.core_exact_morale:  # V4 HOOK morale: a KO moves nobody's morale
        morale_1 = apply_core_casualty_morale(
            morale_1,
            state.unit_alive,
            state.unit_team,
            state.unit_pos,
            state.core_unit_vis_bits,
            bleed_ko,
            jnp.int32(-1),
            w,
        )

    # SavedBattleGame.cpp:2607 (reviveUnconsciousUnits -> updateUnitStats(true, false)):
    # recover Energy as well as TU on wakeup turn for next_team units.
    new_energy = state.unit_energy
    if params.core_stamina:
        en_rec = state.unit_max_tu.astype(jnp.int32) // jnp.int32(3)
        if state.unit_body_wounds is not None:
            torso_w = state.unit_body_wounds[:, BODYPART_TORSO].astype(jnp.int32)
            en_rec = en_rec - (state.unit_energy.astype(jnp.int32) * (torso_w * jnp.int32(10))) // jnp.int32(100)
        rec_e = jnp.clip(
            state.unit_energy.astype(jnp.int32) + en_rec,
            jnp.int32(0),
            state.unit_max_energy.astype(jnp.int32),
        ).astype(state.unit_energy.dtype)
        new_energy = jnp.where(woke_mask & is_nxt_team, rec_e, state.unit_energy)

    woke_t0 = jnp.sum(woke_mask & (state.unit_team == 0)).astype(jnp.int32)
    woke_t1 = jnp.sum(woke_mask & (state.unit_team == 1)).astype(jnp.int32)
    stats = state.stats.replace(
        unconscious_wakeups=add_at(
            add_at(state.stats.unconscious_wakeups, jnp.int32(0), woke_t0),
            jnp.int32(1),
            woke_t1,
        )
    )

    upd = dict(
        unit_pos=new_pos,
        unit_stun=new_stun,
        unit_alive=new_alive,
        unit_unconscious=new_unconc,
        unit_kneeling=new_kneel,
        unit_tu=new_tu,
        unit_facing=new_facing,
        unit_weapon_id=new_weapon_id,
        unit_ammo=new_ammo,
        unit_he_grenades=new_he,
        unit_energy=new_energy,
        unit_grid=new_grid,
        unit_morale=morale_1,
        stats=stats,
    )

    # Refresh Core visibility bitsets & bool grids only when someone KO'd or woke up.
    if state.core_unit_vis_bits is not None:
        any_ko = jnp.any(bleed_ko)
        any_woke = jnp.any(woke_mask)
        vis_chg = any_ko | any_woke
        if params.core_lighting_v4:
            from jaxcom.mechanics.core_lighting import refresh_core_lighting_bits

            s_tmp = state.replace(**upd)
            lit_n, dusk_n, uvis_b_lit = refresh_core_lighting_bits(s_tmp, params, h, w)
            uvis_b = jnp.where(vis_chg, uvis_b_lit, state.core_unit_vis_bits)
            upd["core_lit_bits"] = jnp.where(vis_chg, lit_n, state.core_lit_bits)
            upd["core_dusk_bits"] = jnp.where(vis_chg, dusk_n, state.core_dusk_bits)
        else:
            all_flats = new_pos[:, 0].astype(jnp.int32) * jnp.int32(w) + new_pos[:, 1].astype(jnp.int32)
            woke_fov = unit_fov_bits(
                state.core_los_bits,
                all_flats,
                new_facing,
                new_alive,
                h,
                w,
                core_lit_bits=state.core_lit_bits,
                is_night=bool(params.core_night),
            )
            uvis_b = jnp.where(woke_mask[:, None], woke_fov, state.core_unit_vis_bits)
            uvis_b = jnp.where(new_alive[:, None], uvis_b, jnp.uint32(0))
        # --- V4 HOOK core_v4_full begin ---
        if params.enable_core_doors and state.core_door_pos is not None:
            from jaxcom.mechanics.core_v4_full import mask_stun_woke_fov_by_doors
            uvis_b = mask_stun_woke_fov_by_doors(uvis_b, state, new_pos, new_alive, vis_chg, h, w)
        # --- V4 HOOK core_v4_full end ---
        tvis_b = jnp.where(
            vis_chg,
            team_vis_bits_from_units(uvis_b, state.unit_team, new_alive),
            state.core_vis_bits,
        )
        uvis = jnp.where(vis_chg, unpack_bits_hw(uvis_b, h, w) & new_alive[:, None, None], state.unit_visible)
        vis = jnp.where(vis_chg, unpack_bits_hw(tvis_b, h, w), state.visible)
        upd.update(
            core_unit_vis_bits=uvis_b,
            core_vis_bits=tvis_b,
            unit_visible=uvis,
            visible=vis,
        )

    return state.replace(**upd)


def append_stun_obs(feat: jnp.ndarray, state: EnvState, uid: jnp.ndarray) -> jnp.ndarray:
    """Obs hook (append-only): append `stun_frac` and `is_unconscious` after existing Core entity channels."""
    stun_frac = jnp.clip(
        state.unit_stun[uid].astype(jnp.float32)
        / jnp.maximum(state.unit_max_hp[uid].astype(jnp.float32), jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    is_unc = state.unit_unconscious[uid].astype(jnp.float32)
    return jnp.concatenate([feat, jnp.array([stun_frac, is_unc], dtype=jnp.float32)], axis=0)


# ---------------------------------------------------------------------------
# Pure-NumPy Oracle for exact parity testing (no JAX dependency)
# ---------------------------------------------------------------------------
def apply_turn_stun_np(
    terrain: np.ndarray,
    unit_grid: np.ndarray,
    unit_pos: np.ndarray,
    unit_team: np.ndarray,
    unit_alive: np.ndarray,
    unit_unconscious: np.ndarray,
    unit_is_large: np.ndarray,
    unit_hp: np.ndarray,
    unit_stun: np.ndarray,
    unit_kneeling: np.ndarray,
    unit_tu: np.ndarray,
    unit_max_tu: np.ndarray,
    next_team: int,
) -> dict[str, np.ndarray]:
    """Reference NumPy implementation of OpenXcom turn stun recovery & wake-up."""
    h, w = terrain.shape
    n_u = len(unit_hp)
    grid = unit_grid.copy()
    pos = unit_pos.copy()
    alive = unit_alive.copy()
    unconc = unit_unconscious.copy()
    stun = unit_stun.astype(np.int32).copy()
    kneel = unit_kneeling.copy()
    tu = unit_tu.astype(np.int32).copy()

    # 1. Bleed-induced KO
    for u in range(n_u):
        if unit_team[u] == next_team and alive[u] and unit_hp[u] > 0 and stun[u] >= unit_hp[u]:
            alive[u] = False
            unconc[u] = True
            tu[u] = 0
            py, px = int(pos[u, 0]), int(pos[u, 1])
            if grid[py, px] == u:
                grid[py, px] = -1

    # 2. Stun recovery (-1/turn for next_team)
    for u in range(n_u):
        if unit_team[u] == next_team and (alive[u] or unconc[u]) and ((not unit_is_large[u]) or alive[u]):
            stun[u] = max(0, stun[u] - 1)

    # 3. Unconscious wake-up (SavedBattleGame::reviveUnconsciousUnits + placeUnitNearPosition)
    woke = np.zeros(n_u, dtype=bool)
    for u in range(n_u):
        if unconc[u] and (not alive[u]) and (not unit_is_large[u]) and unit_hp[u] > 0 and stun[u] < unit_hp[u]:
            oy, ox = int(pos[u, 0]), int(pos[u, 1])
            for dy, dx in zip(_WAKE_DY, _WAKE_DX):
                ny, nx = oy + dy, ox + dx
                if 0 <= ny < h and 0 <= nx < w and terrain[ny, nx] == TILE_OPEN and grid[ny, nx] < 0:
                    if dy != 0 and dx != 0:
                        t_a = int(terrain[oy + dy, ox])
                        t_b = int(terrain[oy, ox + dx])
                        if t_a in (TILE_FULL_WALL, TILE_DOOR_CLOSED) or t_b in (TILE_FULL_WALL, TILE_DOOR_CLOSED):
                            continue
                    pos[u, 0] = ny
                    pos[u, 1] = nx
                    grid[ny, nx] = u
                    alive[u] = True
                    unconc[u] = False
                    kneel[u] = False
                    woke[u] = True
                    if unit_team[u] == next_team:
                        tu[u] = int(unit_max_tu[u])
                    break

    return dict(
        unit_grid=grid,
        unit_pos=pos,
        unit_alive=alive,
        unit_unconscious=unconc,
        unit_stun=stun,
        unit_kneeling=kneel,
        unit_tu=tu,
        woke=woke,
    )


V4_STUN_PRESETS = {
    "core_v4_stun": dict(core_stun=True),
}
