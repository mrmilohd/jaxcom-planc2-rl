"""JaxCom-Core v4 Fatal Wounds & Bleeding mechanics (flag `EnvParams.core_wounds`, default False = OFF).

Exact port of OpenXcom fatal wounds, body-part penalties, and per-turn bleeding from SupSuper_OpenXcom:
  - Body-part hit location (6 parts: HEAD=0, TORSO=1, RIGHTARM=2, LEFTARM=3, RIGHTLEG=4, LEFTLEG=5):
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1154-1176
      Bullet hits use `hit_side` + impact height; HE blasts default to `BODYPART_TORSO` (BattleUnit.cpp:1100,1164).
  - Fatal wound infliction on penetrating HP damage (`power = net_dmg > 0`):
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1203-1211:
          if (isWoundable()) {
              if (RNG::generate(0, 10) < power)
                  _fatalWounds[bodypart] += RNG::generate(1, 3);
              if (_fatalWounds[bodypart])
                  moraleChange(-_fatalWounds[bodypart]);
          }
      Note: `RNG::generate(0, 10)` is inclusive [0, 10]; `RNG::generate(1, 3)` is inclusive [1, 3].
  - Firing accuracy penalty (HEAD + RIGHTARM + LEFTARM for two-handed rifles):
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1548-1571 (`BattleUnit::getAccuracyModifier`):
          wounds = _fatalWounds[HEAD] + _fatalWounds[RIGHTARM] + (twoHanded ? _fatalWounds[LEFTARM] : 0);
          return std::max(10, 25 * _health / baseStats.health + 75 - 10 * wounds);
  - Leg-wound TU recovery penalty:
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:3131-3133 (`BattleUnit::recoverTimeUnits`):
          TURecovery -= (TURecovery * ((_fatalWounds[LEFTLEG] + _fatalWounds[RIGHTLEG]) * 10)) / 100;
          setTimeUnits(TURecovery);  // BattleUnit.cpp:1415: max(0, tu)
  - Per-turn bleeding (including unconscious units):
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1620-1628 (`getFatalWounds()` = sum over 6 body parts)
      SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:1685-1697 (`BattleUnit::prepareNewTurn`):
          _health -= getFatalWounds();
          if (_health < 0) _health = 0;
      Units bleeding to 0 HP die, clear their tile, lose vision, and trigger casualty morale.

Approximations / Core scope notes:
  - Core has no 3D voxel impact height for bullets, so relative impact height is sampled uniformly
    in [0, target_height] (16 kneeling / 22 standing, matching `combat.wound_body_part`).
  - All 3 Core weapons (Rifle, Sniper, Shotgun) are treated as two-handed in `getAccuracyModifier`
    (HEAD + RIGHTARM + LEFTARM).
  - Core soldiers are all woundable (`~unit_is_large`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.mechanics.batching import clear_grid_at, set_at
from jaxcom.mechanics.combat import (
    apply_core_casualty_morale,
    get_firing_accuracy,
    wound_body_part,
)
from jaxcom.mechanics.core_tables import team_vis_bits_from_units, unpack_bits_hw
from jaxcom.state import (
    BODYPART_HEAD,
    BODYPART_LEFTARM,
    BODYPART_LEFTLEG,
    BODYPART_RIGHTARM,
    BODYPART_RIGHTLEG,
    BODYPART_TORSO,
    SIDE_LEFT,
    SIDE_RIGHT,
    EnvParams,
    EnvState,
)


def init_core_wounds(state: EnvState) -> EnvState:
    """Reset hook: allocate per-unit 6-body-part wound array `(MAX_UNITS, 6)`."""
    n_u = state.unit_hp.shape[0]
    return state.replace(
        unit_wounds=jnp.zeros((n_u,), dtype=jnp.int32),
        unit_body_wounds=jnp.zeros((n_u, 6), dtype=jnp.int32),
    )


def accuracy_wounds(state: EnvState, shooter_idx: jnp.ndarray) -> jnp.ndarray:
    """Wound count for `getAccuracyModifier` (BattleUnit.cpp:1548-1571): HEAD + RIGHTARM + LEFTARM."""
    if state.unit_body_wounds is not None:
        bw = state.unit_body_wounds[shooter_idx]
        return (
            bw[BODYPART_HEAD].astype(jnp.int32)
            + bw[BODYPART_RIGHTARM].astype(jnp.int32)
            + bw[BODYPART_LEFTARM].astype(jnp.int32)
        )
    return state.unit_wounds[shooter_idx].astype(jnp.int32)


def get_wounded_firing_accuracy(
    state: EnvState,
    shooter_idx: jnp.ndarray,
    mode_acc: jnp.ndarray,
) -> jnp.ndarray:
    """Compute OpenXcom firing accuracy including HEAD+ARM fatal wounds (BattleUnit.cpp:1548-1571)."""
    return get_firing_accuracy(
        state.unit_firing[shooter_idx],
        mode_acc,
        state.unit_kneeling[shooter_idx],
        state.unit_hp[shooter_idx],
        state.unit_max_hp[shooter_idx],
        accuracy_wounds(state, shooter_idx),
    )


def apply_bullet_wounds(
    state: EnvState,
    params: EnvParams,
    target_idx: jnp.ndarray,
    hit_side: jnp.ndarray,
    net_dmg: jnp.ndarray,
    did_hit: jnp.ndarray,
) -> EnvState:
    """Bullet hit hook (BattleUnit.cpp:1154-1176, 1203-1211): roll fatal wounds on penetrating hit."""
    rng, k_w = jax.random.split(state.rng, 2)
    surv_hit = did_hit & (net_dmg > 0) & state.unit_alive[target_idx] & (~state.unit_is_large[target_idx])
    r4 = jax.random.bits(k_w, (4,), dtype=jnp.uint32)
    w_roll = (r4[0] % jnp.uint32(11)).astype(jnp.int32)
    w_amt = (r4[1] % jnp.uint32(3)).astype(jnp.int32) + jnp.int32(1)
    w_add = jnp.where(surv_hit & (w_roll < net_dmg), w_amt, jnp.int32(0))

    # BattleUnit.cpp:1154-1176: body part from hit_side + impact height z in [0, tgt_h]
    tgt_h = jnp.where(state.unit_kneeling[target_idx], jnp.uint32(17), jnp.uint32(23))
    z = (r4[2] % tgt_h).astype(jnp.int32)
    is_left = hit_side == jnp.int32(SIDE_LEFT)
    is_right = hit_side == jnp.int32(SIDE_RIGHT)
    mid_bp = jnp.where(is_left, jnp.int32(BODYPART_LEFTARM), jnp.where(is_right, jnp.int32(BODYPART_RIGHTARM), jnp.int32(BODYPART_TORSO)))
    rand_leg = jnp.where((r4[3] & jnp.uint32(1)) == jnp.uint32(0), jnp.int32(BODYPART_RIGHTLEG), jnp.int32(BODYPART_LEFTLEG))
    low_bp = jnp.where(is_left, jnp.int32(BODYPART_LEFTLEG), jnp.where(is_right, jnp.int32(BODYPART_RIGHTLEG), rand_leg))
    bp = jnp.where(z >= (tgt_h.astype(jnp.int32) - jnp.int32(1)), jnp.int32(BODYPART_HEAD), jnp.where(z > jnp.int32(4), mid_bp, low_bp))

    n_u = state.unit_hp.shape[0]
    m_tgt = jnp.arange(n_u, dtype=jnp.int32) == target_idx
    new_wounds = jnp.where(m_tgt, state.unit_wounds + w_add.astype(state.unit_wounds.dtype), state.unit_wounds)

    if state.unit_body_wounds is not None:
        old_bp_w = state.unit_body_wounds[target_idx, bp].astype(jnp.int32)
        new_bp_w = old_bp_w + w_add
        m_bp = m_tgt[:, None] & (jnp.arange(6, dtype=jnp.int32)[None, :] == bp)
        new_bw = jnp.where(m_bp, new_bp_w.astype(state.unit_body_wounds.dtype), state.unit_body_wounds)
        # Xilmi OXCE BattleUnit.cpp:2050-2051: moraleChange(-toWound) (only newly inflicted wounds)
        m_pen = jnp.where(surv_hit & (w_add > 0), w_add, jnp.int32(0))
    else:
        new_bw = None
        m_pen = jnp.where(surv_hit & (w_add > 0), w_add, jnp.int32(0))

    new_morale = state.unit_morale
    if params.enable_morale:
        m_t = jnp.maximum(jnp.int32(0), state.unit_morale[target_idx].astype(jnp.int32) - m_pen)
        new_morale = jnp.where(m_tgt, m_t.astype(state.unit_morale.dtype), state.unit_morale)

    return state.replace(
        rng=rng,
        unit_wounds=new_wounds,
        unit_body_wounds=new_bw,
        unit_morale=new_morale,
    )


def apply_blast_wounds(
    state: EnvState,
    params: EnvParams,
    net_u_dmg: jnp.ndarray,
    u_in_blast: jnp.ndarray,
    include_unconc: bool = False,
) -> EnvState:
    """HE blast hook (BattleUnit.cpp:1100,1164,1203-1211): roll torso fatal wounds for surviving blast victims."""
    rng, k_roll, k_amt = jax.random.split(state.rng, 3)
    n_u = state.unit_hp.shape[0]
    elig = (state.unit_alive | (state.unit_unconscious & (state.unit_hp > 0))) if include_unconc else state.unit_alive
    surv = u_in_blast & elig & (net_u_dmg > 0) & (~state.unit_is_large)
    w_roll = jax.random.randint(k_roll, (n_u,), 0, 11)
    w_amt = jax.random.randint(k_amt, (n_u,), 1, 4)
    w_add = jnp.where(surv & (w_roll < net_u_dmg), w_amt, jnp.int32(0))

    if state.unit_body_wounds is not None:
        bp_m = jnp.arange(6, dtype=jnp.int32)[None, :] == jnp.int32(BODYPART_TORSO)
        new_bw = jnp.where(
            bp_m,
            state.unit_body_wounds + w_add[:, None].astype(state.unit_body_wounds.dtype),
            state.unit_body_wounds,
        )
        new_wounds = jnp.sum(new_bw, axis=-1).astype(state.unit_wounds.dtype)
        # Xilmi OXCE BattleUnit.cpp:2050-2051: moraleChange(-toWound)
        m_pen = jnp.where(surv & (w_add > 0), w_add, jnp.int32(0))
    else:
        new_bw = None
        new_wounds = (state.unit_wounds.astype(jnp.int32) + w_add).astype(state.unit_wounds.dtype)
        m_pen = jnp.where(surv & (w_add > 0), w_add, jnp.int32(0))

    new_morale = state.unit_morale
    if params.enable_morale:
        new_morale = jnp.maximum(jnp.int32(0), state.unit_morale.astype(jnp.int32) - m_pen).astype(state.unit_morale.dtype)

    return state.replace(
        rng=rng,
        unit_wounds=new_wounds,
        unit_body_wounds=new_bw,
        unit_morale=new_morale,
    )


def apply_bleed_casualty_morale(
    state: EnvState,
    params: EnvParams,
    killed_morale: jnp.ndarray,
) -> EnvState:
    """Apply checkForCasualties morale for fatal-wound bleed-outs (BattlescapeGame.cpp:699,895-963)."""
    if not params.enable_morale:
        return state
    new_morale = state.unit_morale
    if params.core_exact_morale:
        from jaxcom.mechanics import core_morale as _v4_mor
        new_morale = _v4_mor.casualty_morale(state.unit_morale, state, killed_morale, jnp.int32(-1))
    else:
        new_morale = apply_core_casualty_morale(
            new_morale,
            state.unit_alive,
            state.unit_team,
            state.unit_pos,
            state.core_unit_vis_bits,
            killed_morale,
            jnp.int32(-1),
            state.terrain.shape[1],
        )
    return state.replace(unit_morale=new_morale)


def apply_turn_wounds_with_bleed(
    state: EnvState,
    params: EnvParams,
    next_team: jnp.ndarray,
    apply_morale: bool = False,
) -> tuple[EnvState, jnp.ndarray]:
    """End-turn hook (BattleUnit.cpp:1685-1697, 3131-3133): leg-wound TU penalty + fatal wound bleeding."""
    is_nxt_alive = (state.unit_team == next_team) & state.unit_alive
    is_nxt_bleed = (state.unit_team == next_team) & (state.unit_alive | state.unit_unconscious)

    # 1. Leg-wound TU recovery penalty (BattleUnit.cpp:3131-3133)
    new_tu = state.unit_tu
    if state.unit_body_wounds is not None:
        leg_w = (
            state.unit_body_wounds[:, BODYPART_RIGHTLEG].astype(jnp.int32)
            + state.unit_body_wounds[:, BODYPART_LEFTLEG].astype(jnp.int32)
        )
        tu_pen = (new_tu.astype(jnp.int32) * (leg_w * jnp.int32(10))) // jnp.int32(100)
        new_tu = jnp.where(is_nxt_alive, jnp.maximum(jnp.int32(0), new_tu.astype(jnp.int32) - tu_pen), new_tu).astype(
            state.unit_tu.dtype
        )

    # 2. Fatal wound bleeding (BattleUnit.cpp:1685-1697)
    bleed_amt = jnp.where(is_nxt_bleed, state.unit_wounds.astype(jnp.int32), jnp.int32(0))
    new_hp = jnp.maximum(jnp.int32(0), state.unit_hp.astype(jnp.int32) - bleed_amt).astype(state.unit_hp.dtype)
    bled_out = is_nxt_bleed & (bleed_amt > 0) & (new_hp <= 0)
    died_standing = bled_out & state.unit_alive
    new_alive = state.unit_alive & (~bled_out)
    new_unconscious = state.unit_unconscious & (~bled_out)
    new_tu = jnp.where(bled_out, jnp.int32(0), new_tu)
    new_grid = clear_grid_at(state.unit_grid, state.unit_pos, died_standing)

    # BattlescapeGame.cpp:699,895-963: checkForCasualties treats unconscious units bleeding to <=0 HP as deaths for squad morale.
    killed_morale = bled_out if params.core_cpp_rules else died_standing
    upd = dict(
        unit_hp=new_hp,
        unit_tu=new_tu,
        unit_alive=new_alive,
        unit_unconscious=new_unconscious,
        unit_grid=new_grid,
    )

    if state.core_unit_vis_bits is not None:
        any_died = jnp.any(died_standing)
        h_c, w_c = state.terrain.shape
        uvis_b = jnp.where(new_alive[:, None], state.core_unit_vis_bits, jnp.uint32(0))
        tvis_b = jnp.where(
            any_died,
            team_vis_bits_from_units(uvis_b, state.unit_team, new_alive),
            state.core_vis_bits,
        )
        uvis = jnp.where(any_died, state.unit_visible & new_alive[:, None, None], state.unit_visible)
        vis = jnp.where(any_died, unpack_bits_hw(tvis_b, h_c, w_c), state.visible)
        upd.update(
            core_unit_vis_bits=uvis_b,
            core_vis_bits=tvis_b,
            unit_visible=uvis,
            visible=vis,
        )

    out_state = state.replace(**upd)
    if apply_morale:
        out_state = apply_bleed_casualty_morale(out_state, params, killed_morale)
    return out_state, killed_morale


def apply_turn_wounds(state: EnvState, params: EnvParams, next_team: jnp.ndarray) -> EnvState:
    """End-turn hook (BattleUnit.cpp:1685-1697, 3131-3133): leg-wound TU penalty + fatal wound bleeding."""
    out_state, _ = apply_turn_wounds_with_bleed(state, params, next_team, apply_morale=True)
    return out_state


def append_wounds_obs(feat: jnp.ndarray, state: EnvState, uid: jnp.ndarray) -> jnp.ndarray:
    """Obs hook (append-only): append normalized `unit_wounds / 5.0` after existing Core entity channels."""
    w_norm = state.unit_wounds[uid].astype(jnp.float32) / jnp.float32(5.0)
    return jnp.concatenate([feat, jnp.array([w_norm], dtype=jnp.float32)], axis=0)


V4_WOUNDS_PRESETS = {
    "core_v4_wounds": dict(core_wounds=True),
}
