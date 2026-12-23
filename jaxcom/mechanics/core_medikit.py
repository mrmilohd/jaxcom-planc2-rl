"""JaxCom-Core v4 Medikit (Heal / Stimulant / Painkiller) mechanics (flag `EnvParams.core_medikit`, default False = OFF).

Exact port of OpenXcom STR_MEDI_KIT rules from SupSuper_OpenXcom:
  - Item rules (`SupSuper_OpenXcom/bin/standard/xcom1/items.rul:594-611`):
      heal=10, stimulant=10, painKiller=10, woundRecovery=1, healthRecovery=3,
      stunRecovery=4, energyRecovery=10, tuUse=10 (flatRate=true).
  - Targeting & no self-heal (`SupSuper_OpenXcom/src/Battlescape/ActionMenuState.cpp:237-274`):
      Target must be non-self (`target != medic`), woundable (`~unit_is_large`), same team,
      and either same-tile unconscious (`ActionMenuState.cpp:244`) or adjacent (Chebyshev dist 1).
      Medic faces adjacent target (`ActionMenuState.cpp:251-263`).
  - Mode 0 — Heal (`SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:2350-2368`, `MedikitState.cpp:216-264`):
      Requires heal charges > 0 and target fatal wounds > 0 (cannot heal unwounded units).
      Reduces worst-bleeding body part (and total wounds) by 1 (`woundRecovery`), restores
      `+3 HP` (`healthRecovery`, clamped to `max_hp`), revives unconscious unit with 0 TU if
      `new_hp > 0` and `stun < new_hp`.
  - Mode 1 — Stimulant (`SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:2388-2394`, `MedikitState.cpp:270-309`):
      Requires stimulant charges > 0 and target has stun > 0, is unconscious, or energy < max_energy.
      Restores `+10` energy (`energyRecovery`, clamped to `max_energy`) and `-4` stun (`stunRecovery`,
      clamped to >= 0), revives unconscious unit with 0 TU if `hp > 0` and `new_stun < hp`.
  - Mode 2 — Painkiller (`SupSuper_OpenXcom/src/Savegame/BattleUnit.cpp:2373-2381`, `MedikitState.cpp:315-334`):
      Requires painkiller charges > 0 and `lost_hp > morale_restored` and `morale < 100`.
      Restores `min(100, morale + (lost_hp - morale_restored))` and sets `morale_restored = lost_hp`.

Action encoding:
  - Reuses Core's existing static medikit slot `14 + 4*N` (scored by `core_brutal_ai` when
    `enable_medikit=True`, zero conflict with lighting flare at `12 + 4*N` or melee at `13 + 4*N`).
  - Automatically selects the highest-priority valid adjacent/same-tile ally and appropriate mode
    (Heal > Stimulant > Painkiller) in a single action slot.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.mechanics.batching import set_at
from jaxcom.mechanics.core_tables import unit_fov_bits
from jaxcom.mechanics.medikit import (
    MEDIKIT_MODE_HEAL,
    MEDIKIT_MODE_PAINKILLER,
    MEDIKIT_MODE_STIMULANT,
    apply_medikit_mode,
    get_medikit_charges,
    get_morale_restored,
)
from jaxcom.state import EnvParams, EnvState


def medikit_slot(n: int) -> int:
    """Core per-unit action slot for medikit (matches `core_brutal_ai.py:1048`)."""
    return 14 + 4 * n


def init_core_medikit(state: EnvState) -> EnvState:
    """Reset hook: equip every woundable Core unit with a 10/10/10 STR_MEDI_KIT."""
    n_u = state.unit_hp.shape[0]
    med = jnp.where(~state.unit_is_large, jnp.full((n_u,), 10, dtype=jnp.int32), jnp.zeros((n_u,), dtype=jnp.int32))
    charges = jnp.broadcast_to(med[:, None], (n_u, 3))
    mr = jnp.zeros((n_u,), dtype=jnp.int32)
    return state.replace(
        unit_medikit=med,
        unit_medikit_charges=charges,
        unit_morale_restored=mr,
    )


def _select_target_and_mode(state: EnvState, uid: jnp.ndarray, ally_ids: jnp.ndarray):
    """Select best valid ally target and OpenXcom medikit mode (0=Heal, 1=Stim, 2=Painkiller)."""
    pos = state.unit_pos[uid]
    a_pos = state.unit_pos[ally_ids]
    ch = get_medikit_charges(state, uid)
    mr = get_morale_restored(state)

    dy = jnp.abs(a_pos[:, 0] - pos[0])
    dx = jnp.abs(a_pos[:, 1] - pos[1])
    cheb = jnp.maximum(dy, dx)

    is_unc = state.unit_unconscious[ally_ids]
    is_alive = state.unit_alive[ally_ids]
    not_self = ally_ids != uid
    woundable = ~state.unit_is_large[ally_ids]
    in_range = not_self & woundable & (((cheb == 0) & is_unc) | ((cheb == 1) & (is_alive | is_unc)))

    wounds = state.unit_wounds[ally_ids]
    stun = state.unit_stun[ally_ids]
    need_heal = (ch[0] > 0) & (wounds > 0)
    need_stim_urgent = (ch[1] > 0) & ((stun > 0) | is_unc)
    need_stim_energy = (ch[1] > 0) & (state.unit_energy[ally_ids] < state.unit_max_energy[ally_ids])
    need_stim = need_stim_urgent | need_stim_energy

    lost_hp = jnp.maximum(jnp.int32(0), state.unit_max_hp[ally_ids] - state.unit_hp[ally_ids])
    pk_gain = jnp.maximum(jnp.int32(0), lost_hp - mr[ally_ids])
    need_pk = (ch[2] > 0) & (pk_gain > 0) & (state.unit_morale[ally_ids] < jnp.int32(100))

    valid = in_range & (need_heal | need_stim | need_pk)

    prio = (
        jnp.where(is_unc & (need_stim | need_heal), jnp.int32(400), jnp.int32(0))
        + jnp.where(need_heal, jnp.int32(200) + wounds * jnp.int32(20), jnp.int32(0))
        + jnp.where(need_stim_urgent, jnp.int32(150) + stun, jnp.int32(0))
        + jnp.where(need_pk, jnp.int32(80) + pk_gain, jnp.int32(0))
        + jnp.where(need_stim_energy, jnp.int32(40), jnp.int32(0))
    )
    score = jnp.where(valid, prio, jnp.int32(-1))
    best_local = jnp.argmax(score)
    tgt_id = ally_ids[best_local]
    mode = jnp.where(
        need_heal[best_local],
        jnp.int32(MEDIKIT_MODE_HEAL),
        jnp.where(need_stim[best_local], jnp.int32(MEDIKIT_MODE_STIMULANT), jnp.int32(MEDIKIT_MODE_PAINKILLER)),
    )
    return jnp.any(valid), tgt_id, mode


def wrap_mask(base_fn, state: EnvState, params: EnvParams, ally_ids: jnp.ndarray, n: int):
    """Mask hook: enable medikit slot `14 + 4*N` when medic has TU and a valid ally needs treatment."""
    slot = medikit_slot(n)
    med_tu = jnp.int32(params.rules.medikit_tu)

    def fn(local_u):
        row = base_fn(local_u)
        uid = ally_ids[local_u]
        has_tgt, _, _ = _select_target_and_mode(state, uid, ally_ids)
        alive = state.unit_alive[uid] & (~state.done)
        ok = alive & has_tgt & (state.unit_tu[uid] >= med_tu)
        return row.at[slot].set(ok)

    return fn


def step_medikit(
    s_pre: EnvState,
    s_mid: EnvState,
    params: EnvParams,
    uid: jnp.ndarray,
    ally_ids: jnp.ndarray,
    local_a: jnp.ndarray,
    n: int,
    do_act: jnp.ndarray,
) -> EnvState:
    """Step hook: when action is medikit slot `14 + 4*N`, apply OpenXcom Heal/Stim/Painkiller."""
    is_med = do_act & (local_a == jnp.int32(medikit_slot(n)))
    _, tgt_id, mode = _select_target_and_mode(s_pre, uid, ally_ids)
    p_med = params.replace(enable_unconscious_wakeup=True, enable_exact_unconscious=True)
    s_m = apply_medikit_mode(s_pre, p_med, uid, tgt_id, mode)

    # Refresh revived ally's FOV bitset when unconscious wakeup occurs so team FoW updates immediately
    if (s_pre.core_los_bits is not None) and (s_pre.core_unit_vis_bits is not None):
        h_c, w_c = s_pre.terrain.shape
        woke = (~s_pre.unit_alive[tgt_id]) & s_m.unit_alive[tgt_id]
        tgt_flat = s_m.unit_pos[tgt_id, 0] * jnp.int32(w_c) + s_m.unit_pos[tgt_id, 1]
        tgt_bits = unit_fov_bits(
            s_m.core_los_bits, tgt_flat, s_m.unit_facing[tgt_id], s_m.unit_alive[tgt_id],
            h_c, w_c, core_lit_bits=s_m.core_lit_bits, is_night=bool(params.core_night),
        )
        # --- V4 HOOK core_v4_full begin ---
        if params.enable_core_doors and s_m.core_door_pos is not None:
            from jaxcom.mechanics.core_v4_full import mask_medikit_revive_fov_by_doors
            tgt_bits = mask_medikit_revive_fov_by_doors(tgt_bits, s_m, tgt_flat, h_c, w_c)
        # --- V4 HOOK core_v4_full end ---
        new_uvis = jnp.where(
            woke,
            set_at(s_m.core_unit_vis_bits, tgt_id, tgt_bits),
            s_m.core_unit_vis_bits,
        )
        s_m = s_m.replace(core_unit_vis_bits=new_uvis)

    pick = lambda a, b: jnp.where(is_med, a, b) if (a is not None and b is not None) else b
    return jax.tree_util.tree_map(pick, s_m, s_mid)


def append_medikit_obs(feat: jnp.ndarray, state: EnvState, uid: jnp.ndarray) -> jnp.ndarray:
    """Obs hook (append-only): append normalized `[heal, stim, painkiller]` charges / 10."""
    ch = get_medikit_charges(state, uid).astype(jnp.float32) / jnp.float32(10.0)
    return jnp.concatenate([feat, ch], axis=0)


V4_MEDIKIT_PRESETS = {
    "core_v4_medikit": dict(core_medikit=True, enable_medikit=True, enable_exact_medikit=True, enable_unconscious_wakeup=True),
}
