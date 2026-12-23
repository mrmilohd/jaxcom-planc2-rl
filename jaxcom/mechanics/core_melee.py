"""JaxCom-Core v4 melee (flag `EnvParams.core_melee`, default False = OFF).

Every Core soldier carries an OpenXcom STR_STUN_ROD (xcom1 items.rul): tuMelee 30 % of max TU,
accuracyMelee 100 with skillApplied=false (BattleUnit.cpp:1514-1521 accuracy modifier from hp/wounds),
power 65 DT_STUN, 0..200 % damage roll minus directional armor, KO when stun >= hp
(MeleeAttackBState.cpp). Resolution reuses `combat.resolve_melee_attack` with enable_exact_melee=True,
so the hit roll is real (no always-hit) and a miss still spends the TU.

Action encoding: no new slot. Core rows already have a static melee slot at 13 + 4N, the one
core_brutal_ai scores when enable_melee is set. It hits the adjacent (validMeleeRange) alive enemy
that the team can see and that has the lowest HP. Melee triggers no reaction fire, as in
MeleeAttackBState::think.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.mechanics.combat import (
    apply_core_casualty_morale, get_action_tu_cost, is_valid_melee_pair, resolve_melee_attack,
)


def melee_slot(n: int) -> int:
    return 13 + 4 * n


def _melee_tu(params, max_tu):
    return get_action_tu_cost(max_tu, jnp.int32(params.rules.stun_rod_tu_pct))


def _target(state, uid, enemy_ids):
    pos = state.unit_pos[uid]
    e_pos = state.unit_pos[enemy_ids]
    adj = is_valid_melee_pair(state.terrain, pos, e_pos) & state.unit_alive[enemy_ids]
    adj = adj & state.visible[state.unit_team[uid]][e_pos[:, 0], e_pos[:, 1]]
    hp = jnp.where(adj, state.unit_hp[enemy_ids], jnp.int32(1 << 20))
    return jnp.any(adj), enemy_ids[jnp.argmin(hp)]


def wrap_mask(base_fn, state, params, ally_ids, enemy_ids, n: int):
    """Mask hook: returns a per-unit row fn with the melee slot filled in."""
    slot = melee_slot(n)

    def fn(local_u):
        row = base_fn(local_u)
        uid = ally_ids[local_u]
        ok_t, _ = _target(state, uid, enemy_ids)
        alive = state.unit_alive[uid] & (~state.done)
        ok = alive & ok_t & (state.unit_tu[uid] >= _melee_tu(params, state.unit_max_tu[uid]))
        return row.at[slot].set(ok)

    return fn


def step_melee(s_pre, s_mid, dmg, kills, params, uid, enemy_ids, local_a, n: int, act):
    """Step hook: when the action is the melee slot, replace the branch result with the melee result."""
    is_m = act & (local_a == melee_slot(n))
    _, eid = _target(s_pre, uid, enemy_ids)
    p_m = params.replace(enable_exact_melee=True)
    s_m, d_m, k_m = resolve_melee_attack(s_pre, p_m, uid, eid, jnp.bool_(False))
    if params.enable_morale:
        killed = s_pre.unit_alive & (~s_m.unit_alive)
        s_m = s_m.replace(unit_morale=apply_core_casualty_morale(
            s_m.unit_morale, s_pre.unit_alive, s_pre.unit_team, s_pre.unit_pos, s_pre.core_unit_vis_bits,
            killed, s_pre.unit_team[uid], s_pre.terrain.shape[1],
        ).astype(s_m.unit_morale.dtype))
    # --- V4 HOOK morale begin ---
    if params.core_exact_morale and params.enable_morale:
        from jaxcom.mechanics import core_morale as _v4_mor
        net = (s_m.unit_stun[eid] - s_pre.unit_stun[eid]) + (s_pre.unit_hp[eid] - s_m.unit_hp[eid])
        s_m = s_m.replace(unit_morale=_v4_mor.hit_morale(s_pre.unit_morale, s_pre, eid, net))
    # --- V4 HOOK morale end ---
    pick = lambda a, b: jnp.where(is_m, a, b) if (a is not None and b is not None) else b
    s_out = jax.tree_util.tree_map(pick, s_m, s_mid)
    d_out = jnp.where(is_m, jnp.asarray(d_m, jnp.int32), jnp.asarray(dmg, jnp.int32))
    k_out = jnp.where(is_m, jnp.asarray(k_m, jnp.int32), jnp.asarray(kills, jnp.int32))
    return s_out, d_out.astype(jnp.asarray(dmg).dtype), k_out.astype(jnp.asarray(kills).dtype)


V4_MELEE_PRESETS = {
    "core_v4_melee": dict(core_melee=True, enable_melee=True),
}
