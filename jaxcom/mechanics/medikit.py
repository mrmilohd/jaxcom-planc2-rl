"""Exact OpenXcom Medikit (Heal / Stimulant / Painkiller) mechanics.

Directly mirrors:
- ActionMenuState.cpp:237-274 (no self-heal; adjacent conscious or same-tile unconscious woundable target)
- MedikitState.cpp:216-334 (separate Heal / Stimulant / Painkiller charges & 0-TU wakeup)
- BattleUnit.cpp:2350-2394 (heal, painKillers, stimulant)
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxcom.state import EnvParams, EnvState, TILE_OPEN
from jaxcom.mechanics.los import DIR_DY, DIR_DX, direction_from_delta
from jaxcom.mechanics.batching import set_at, add_at, stamp_grid_unit

MEDIKIT_MODE_HEAL = 0
MEDIKIT_MODE_STIMULANT = 1
MEDIKIT_MODE_PAINKILLER = 2


def get_medikit_charges(state: EnvState, medic_idx: jnp.ndarray) -> jnp.ndarray:
    """Return int32 (3,) [heal, stimulant, painkiller] charges for medic_idx."""
    if state.unit_medikit_charges is not None:
        return state.unit_medikit_charges[medic_idx]
    c = state.unit_medikit[medic_idx]
    return jnp.array([c, c, c], dtype=jnp.int32)


def get_morale_restored(state: EnvState) -> jnp.ndarray:
    if state.unit_morale_restored is not None:
        return state.unit_morale_restored
    return jnp.zeros_like(state.unit_hp)


def apply_medikit_mode(
    state: EnvState,
    params: EnvParams,
    medic_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    mode: jnp.ndarray,
) -> EnvState:
    """Execute a single OpenXcom Medikit mode (0=Heal, 1=Stimulant, 2=Painkiller) from medic_idx onto target_idx.

    Enforces:
    - No self-heal (target_idx != medic_idx) and woundable target (~unit_is_large)
    - Heal ONLY restores HP when target has fatal wounds > 0 (BattleUnit.cpp:2352)
    - Stimulant restores +energyRecovery (10) energy and -stunRecovery (4) stun (BattleUnit.cpp:2388)
    - Painkiller restores min(100, morale + (lostHP - moraleRestored)) (BattleUnit.cpp:2373)
    - Reviving an unconscious unit sets its TUs to 0 (MedikitState.cpp:236, 288)
    """
    team = state.unit_team[medic_idx]
    charges = get_medikit_charges(state, medic_idx)
    mr_all = get_morale_restored(state)
    is_valid_tgt = (
        (target_idx != medic_idx)
        & (~state.unit_is_large[target_idx])
        & (state.unit_alive[target_idx] | state.unit_unconscious[target_idx])
    )

    is_heal = is_valid_tgt & (mode == MEDIKIT_MODE_HEAL) & (charges[0] > 0) & (state.unit_wounds[target_idx] > 0)
    is_stim = is_valid_tgt & (mode == MEDIKIT_MODE_STIMULANT) & (charges[1] > 0)
    lost_hp = jnp.maximum(0, state.unit_max_hp[target_idx] - state.unit_hp[target_idx])
    pk_gain = jnp.maximum(0, lost_hp - mr_all[target_idx])
    is_pk = is_valid_tgt & (mode == MEDIKIT_MODE_PAINKILLER) & (charges[2] > 0)
    applied = is_heal | is_stim | is_pk

    # Mode 0: Heal (-1 wound, +healthRecovery HP; NO stun/energy/morale change)
    new_wounds = jnp.where(is_heal, jnp.maximum(0, state.unit_wounds[target_idx] - 1), state.unit_wounds[target_idx])
    new_hp = jnp.where(
        is_heal,
        jnp.minimum(state.unit_max_hp[target_idx], state.unit_hp[target_idx] + params.rules.medikit_hp_rec),
        state.unit_hp[target_idx],
    )

    # Mode 1: Stimulant (-stunRecovery [4] stun, +energyRecovery [10] energy; NO wound/HP/morale change)
    new_stun = jnp.where(
        is_stim,
        jnp.maximum(0, state.unit_stun[target_idx] - params.rules.medikit_stun_rec),
        state.unit_stun[target_idx],
    )
    new_energy = jnp.where(
        is_stim,
        jnp.minimum(state.unit_max_energy[target_idx], state.unit_energy[target_idx] + params.rules.medikit_energy_rec),
        state.unit_energy[target_idx],
    )

    # Mode 2: Painkiller (BattleUnit.cpp:2373-2381)
    pk_effective = is_pk & (pk_gain > 0)
    new_morale = jnp.where(
        pk_effective,
        jnp.minimum(jnp.int32(100), state.unit_morale[target_idx] + pk_gain),
        state.unit_morale[target_idx],
    )
    new_mr = jnp.where(pk_effective, lost_hp, mr_all[target_idx])

    # Unconscious wakeup check (MedikitState.cpp:232-236, 286-289 & SavedBattleGame.cpp:1541-1556):
    # Woken unit gets 0 TU, stands up (kneeling=False), and if its tile is occupied (e.g. medic standing on body),
    # searches the 8 adjacent open/unoccupied tiles under enable_exact_unconscious!
    tp = state.unit_pos[target_idx]
    h_m, w_m = state.terrain.shape
    wake_ready = (
        jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_)
        & (is_heal | is_stim)
        & state.unit_unconscious[target_idx]
        & (new_hp > 0)
        & (new_stun < new_hp)
    )
    if params.enable_carry_and_unload and state.unit_carrying_body is not None:
        # Inventory.cpp:335: a body currently carried in inventory cannot revive onto the ground!
        being_carried = jnp.any(state.unit_carrying_body == target_idx.astype(jnp.int8))
        wake_ready = wake_ready & (~being_carried)
    orig_free = state.unit_grid[tp[0], tp[1]] < 0
    if params.enable_exact_unconscious:
        adj_y = jnp.clip(tp[0] + DIR_DY, 0, h_m - 1)
        adj_x = jnp.clip(tp[1] + DIR_DX, 0, w_m - 1)
        adj_ok = (state.terrain[adj_y, adj_x] == TILE_OPEN) & (state.unit_grid[adj_y, adj_x] < 0)
        has_adj = jnp.any(adj_ok)
        first_d = jnp.argmax(adj_ok)
        adj_tp = jnp.array([adj_y[first_d], adj_x[first_d]], dtype=jnp.int32)
        wake_pos = jnp.where(orig_free, tp, adj_tp)
        can_wake = wake_ready & (orig_free | has_adj)
    else:
        wake_pos = tp
        can_wake = wake_ready & orig_free
    if params.enable_large_unit_footprint:
        woke_grid = stamp_grid_unit(state.unit_grid, wake_pos, state.unit_is_large[target_idx], target_idx.astype(jnp.int8))
    else:
        woke_grid = set_at(state.unit_grid, (wake_pos[0], wake_pos[1]), target_idx.astype(jnp.int8))
    new_grid = jnp.where(can_wake, woke_grid, state.unit_grid)
    new_u_pos = jnp.where(can_wake, set_at(state.unit_pos, target_idx, wake_pos), state.unit_pos)
    new_u_kneel = jnp.where(can_wake, set_at(state.unit_kneeling, target_idx, jnp.bool_(False)), state.unit_kneeling)
    # ActionMenuState.cpp:251-263: medic faces adjacent target when treating
    mp = state.unit_pos[medic_idx]
    diff_pos = (tp[0] != mp[0]) | (tp[1] != mp[1])
    new_m_face = jnp.where(applied & diff_pos, direction_from_delta(tp[0] - mp[0], tp[1] - mp[1]), state.unit_facing[medic_idx])

    # Spend TU for medic and set woken target's TU to 0 (target_idx != medic_idx is guaranteed)
    tu_after_medic = set_at(
        state.unit_tu,
        medic_idx,
        jnp.where(applied, jnp.maximum(0, state.unit_tu[medic_idx] - params.rules.medikit_tu), state.unit_tu[medic_idx]),
    )
    new_tu = jnp.where(can_wake, set_at(tu_after_medic, target_idx, jnp.int32(0)), tu_after_medic)

    # Spend 1 charge from the chosen mode
    new_ch = jnp.array([
        jnp.where(is_heal, jnp.maximum(0, charges[0] - 1), charges[0]),
        jnp.where(is_stim, jnp.maximum(0, charges[1] - 1), charges[1]),
        jnp.where(is_pk, jnp.maximum(0, charges[2] - 1), charges[2]),
    ], dtype=jnp.int32)
    new_med_scalar = jnp.max(new_ch)  # keeps legacy scalar > 0 while any mode has charges

    kw = dict(
        unit_pos=new_u_pos,
        unit_facing=set_at(state.unit_facing, medic_idx, new_m_face),
        unit_kneeling=new_u_kneel,
        unit_hp=set_at(state.unit_hp, target_idx, new_hp),
        unit_stun=set_at(state.unit_stun, target_idx, new_stun),
        unit_energy=set_at(state.unit_energy, target_idx, new_energy),
        unit_morale=set_at(state.unit_morale, target_idx, new_morale),
        unit_alive=set_at(state.unit_alive, target_idx, state.unit_alive[target_idx] | can_wake),
        unit_unconscious=set_at(
            state.unit_unconscious,
            target_idx,
            jnp.where(can_wake, jnp.bool_(False), state.unit_unconscious[target_idx]),
        ),
        unit_grid=new_grid,
        unit_tu=new_tu,
        unit_medikit=set_at(state.unit_medikit, medic_idx, new_med_scalar),
        stats=state.stats.replace(
            medikit_heals=add_at(state.stats.medikit_heals, team, applied.astype(jnp.int32)),
            unconscious_wakeups=add_at(state.stats.unconscious_wakeups, team, can_wake.astype(jnp.int32)),
        ),
    )
    if state.unit_medikit_charges is not None:
        kw["unit_medikit_charges"] = set_at(state.unit_medikit_charges, medic_idx, new_ch)
    if state.unit_morale_restored is not None:
        kw["unit_morale_restored"] = set_at(state.unit_morale_restored, target_idx, new_mr)
    if state.unit_body_wounds is not None:
        worst_bp = jnp.argmax(state.unit_body_wounds[target_idx])
        cur_bp_w = state.unit_body_wounds[target_idx, worst_bp]
        new_bw = set_at(
            state.unit_body_wounds,
            (target_idx, worst_bp),
            jnp.where(is_heal, jnp.maximum(0, cur_bp_w - 1), cur_bp_w),
        )
        kw["unit_body_wounds"] = new_bw
        kw["unit_wounds"] = set_at(state.unit_wounds, target_idx, jnp.sum(new_bw[target_idx]))
    else:
        kw["unit_wounds"] = set_at(state.unit_wounds, target_idx, new_wounds)
    return state.replace(**kw)
