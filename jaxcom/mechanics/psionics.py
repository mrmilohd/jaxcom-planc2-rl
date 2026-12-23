"""Exact OpenXcom Psionics: Psi Panic & Mind Control (PsiAttackBState.cpp#L131-L157).

Directly mirrors OpenXcom C++ formulas:
  attackStrength  = (psiStrength * psiSkill) / 50.0 - dist + RNG(0, 55)
  defenseStrength = target.psiStrength + 10.0 + (target.psiSkill / 5.0 if target.psiSkill > 0 else 0.0)
  Mind Control adds +20 to defenseStrength (PsiAttackBState.cpp#L140-L143).
  - If attackStrength > defenseStrength + 20: Mind Control (target switches to attacker's team until next turn!)
  - Else if attackStrength > defenseStrength: Psi Panic (target morale -= 30 & immediately panics!)
  - Large units (2x2 Tanks / Cyberdiscs) are immune to psionics (AIModule.cpp#L1913).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxcom.state import EnvParams, EnvState
from jaxcom.rules import SPECIES_SOLDIER
from jaxcom.mechanics.batching import set_at, add_at

PSI_TU_COST = 25
PSI_MODE_PANIC = 0  # OpenXcom BA_PANIC (PsiAttackBState.cpp:162)
PSI_MODE_MC = 1     # OpenXcom BA_MINDCONTROL (PsiAttackBState.cpp:140, 179)


def resolve_psi_attack(
    state: EnvState,
    params: EnvParams,
    attacker_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    psi_mode: jnp.ndarray | None = None,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """Execute exact OpenXcom Psi Panic / Mind Control attempt from attacker_idx onto target_idx.

    When `psi_mode` is None (legacy combined mode), checks MC (`> def+20`) then falls back to Panic (`> def`).
    When `psi_mode` is provided (OpenXcom `PsiAttackBState.cpp:140-179`):
      - `PSI_MODE_PANIC (0)`: rolls ONLY `att_str > def_panic` (morale -= max(0, 110 - bravery), never triggers MC).
      - `PSI_MODE_MC (1)`: rolls ONLY `att_str > def_panic + 20` (Mind Control, never falls back to Panic on miss).

    Returns (new_state, panic_success_i32, mind_control_success_i32).
    """
    rng, k_roll = jax.random.split(state.rng)
    att_team = state.unit_team[attacker_idx]
    att_pos = state.unit_pos[attacker_idx]
    tgt_pos = state.unit_pos[target_idx]

    dist = jnp.sqrt(jnp.sum((att_pos - tgt_pos).astype(jnp.float32) ** 2))
    att_str = (
        state.unit_psi_strength[attacker_idx].astype(jnp.float32)
        * state.unit_psi_skill[attacker_idx].astype(jnp.float32)
        / 50.0
        - dist
        + jax.random.randint(k_roll, (), 0, 56).astype(jnp.float32)
    )
    tgt_psi_sk = state.unit_psi_skill[target_idx].astype(jnp.float32)
    def_panic = (
        state.unit_psi_strength[target_idx].astype(jnp.float32)
        + 10.0
        + jnp.where(tgt_psi_sk > 0.0, tgt_psi_sk / 5.0, 0.0)
    )
    def_mc = def_panic + 20.0

    # Large 2x2 units (Tanks / Cyberdiscs) are completely immune to psionics!
    valid_tgt = state.unit_alive[target_idx] & (~state.unit_is_large[target_idx])
    if psi_mode is not None:
        m_i = jnp.asarray(psi_mode, dtype=jnp.int32)
        mc_success = valid_tgt & (m_i == PSI_MODE_MC) & (att_str > def_mc)
        panic_success = valid_tgt & (m_i == PSI_MODE_PANIC) & (att_str > def_panic)
    else:
        mc_success = valid_tgt & (att_str > def_mc)
        panic_success = valid_tgt & (~mc_success) & (att_str > def_panic)

    # Mind Control & Psi Panic resolution
    new_team = jnp.where(mc_success, att_team, state.unit_team[target_idx])
    # Fix counter-MC: if a team mind-controls its own unit back, unit_mind_controlled clears (new_team == orig_team)!
    new_mc = jnp.where(
        mc_success,
        (new_team != state.unit_orig_team[target_idx]) if params.enable_exact_mind_control else jnp.bool_(True),
        state.unit_mind_controlled[target_idx],
    )
    unit_energy_after = state.unit_energy
    unit_kneeling_after = state.unit_kneeling
    if params.enable_exact_mind_control:
        # OpenXcom PsiAttackBState.cpp:162-193 & BattleUnit.cpp:3122-3150 (recoverTimeUnits + abortTurn):
        # - Psi Panic subtracts max(0, 110 - bravery) morale (panic check happens on victim's next turn, NOT forced immediately).
        # - Mind Control switches team, clears panic & kneeling, does NOT reduce morale, and calls recoverTimeUnits()
        #   (recovering BOTH TU subject to encumbrance/leg wounds AND energy subject to species_energy_rec/torso wounds)!
        panic_morale_loss = jnp.maximum(jnp.int32(0), jnp.int32(110) - state.unit_bravery[target_idx])
        new_morale = jnp.where(
            panic_success,
            jnp.maximum(0, state.unit_morale[target_idx] - panic_morale_loss),
            state.unit_morale[target_idx],
        )
        new_panicked = jnp.where(mc_success, jnp.bool_(False), state.unit_panicked[target_idx])
        new_tu_att = jnp.maximum(0, state.unit_tu[attacker_idx] - jnp.int32(PSI_TU_COST))
        # Exact BattleUnit::recoverTimeUnits() for mind-controlled victim!
        base_tu_mc = state.unit_max_tu[target_idx]
        if params.enable_encumbrance:
            from jaxcom.mechanics.equipment import compute_carried_weight_single, apply_encumbrance_tu
            from jaxcom.mechanics.combat import get_effective_alien_strength
            u_str_mc = (
                get_effective_alien_strength(state.unit_species[target_idx], state.unit_orig_team[target_idx], params)
                if params.enable_exact_xcom1_rules_and_cqc
                else params.rules.species_strength[state.unit_species[target_idx]]
            )
            u_wt_mc = compute_carried_weight_single(state, params, target_idx)
            base_tu_mc = apply_encumbrance_tu(base_tu_mc, u_str_mc, u_wt_mc)
        if (params.enable_exact_accuracy or params.enable_body_part_wounds) and state.unit_body_wounds is not None:
            leg_w_mc = state.unit_body_wounds[target_idx, 4] + state.unit_body_wounds[target_idx, 5]
            torso_w_mc = state.unit_body_wounds[target_idx, 1]
            rec_tu_mc = jnp.maximum(0, base_tu_mc - (base_tu_mc * (leg_w_mc * 10)) // 100)
        else:
            rec_tu_mc = base_tu_mc
            torso_w_mc = state.unit_wounds[target_idx]
        if params.enable_species_energy_rec:
            sp_mc = state.unit_species[target_idx]
            base_en_mc = jnp.where(sp_mc == SPECIES_SOLDIER, state.unit_max_tu[target_idx] // 3, params.rules.species_energy_rec[sp_mc])
        else:
            base_en_mc = jnp.where(
                params.asymmetric_mode & (state.unit_orig_team[target_idx] == 1),
                jnp.int32(params.rules.sectoid_stats[6]),
                state.unit_max_tu[target_idx] // 3,
            )
        en_rec_mc = base_en_mc - (state.unit_energy[target_idx] * torso_w_mc * 10) // 100
        rec_en_mc = jnp.clip(state.unit_energy[target_idx] + en_rec_mc, 0, state.unit_max_energy[target_idx])
        n_u = state.unit_tu.shape[0]
        u_idx = jnp.arange(n_u, dtype=jnp.int32)
        att_i = jnp.asarray(attacker_idx, dtype=jnp.int32)
        att_i = jnp.where(att_i < 0, att_i + n_u, att_i)
        tgt_i = jnp.asarray(target_idx, dtype=jnp.int32)
        tgt_i = jnp.where(tgt_i < 0, tgt_i + n_u, tgt_i)
        mc_tgt_mask = mc_success & (u_idx == tgt_i)
        unit_tu_after = jnp.where(
            mc_tgt_mask,
            jnp.asarray(rec_tu_mc, dtype=state.unit_tu.dtype),
            jnp.where(u_idx == att_i, jnp.asarray(new_tu_att, dtype=state.unit_tu.dtype), state.unit_tu),
        )
        unit_energy_after = jnp.where(
            mc_tgt_mask,
            jnp.asarray(rec_en_mc, dtype=state.unit_energy.dtype),
            state.unit_energy,
        )
        if not params.enable_exact_xcom1_rules_and_cqc:
            unit_kneeling_after = jnp.where(mc_tgt_mask, jnp.bool_(False), state.unit_kneeling)
    else:
        new_morale = jnp.where(
            panic_success | mc_success,
            jnp.maximum(0, state.unit_morale[target_idx] - jnp.where(mc_success, jnp.int32(40), jnp.int32(30))),
            state.unit_morale[target_idx],
        )
        new_panicked = jnp.where(panic_success, jnp.bool_(True), state.unit_panicked[target_idx])
        new_tu = jnp.maximum(0, state.unit_tu[attacker_idx] - jnp.int32(PSI_TU_COST))
        unit_tu_after = set_at(state.unit_tu, attacker_idx, new_tu)

    stats = state.stats.replace(
        psi_attacks=add_at(state.stats.psi_attacks, att_team, 1),
        psi_panics=add_at(state.stats.psi_panics, att_team, panic_success.astype(jnp.int32)),
        psi_mind_controls=add_at(state.stats.psi_mind_controls, att_team, mc_success.astype(jnp.int32)),
    )
    kw = dict(
        rng=rng,
        unit_tu=unit_tu_after,
        unit_energy=unit_energy_after,
        unit_kneeling=unit_kneeling_after,
        unit_team=set_at(state.unit_team, target_idx, new_team),
        unit_mind_controlled=set_at(state.unit_mind_controlled, target_idx, new_mc),
        unit_morale=set_at(state.unit_morale, target_idx, new_morale),
        unit_panicked=set_at(state.unit_panicked, target_idx, new_panicked),
        stats=stats,
    )
    if params.enable_exact_zombify_psi_and_blast and state.unit_did_psi is not None:
        # SupSuper AIModule.cpp:1901: mark _didPsi = true for attacker this turn!
        kw["unit_did_psi"] = set_at(state.unit_did_psi, attacker_idx, jnp.bool_(True))
    return state.replace(**kw), panic_success.astype(jnp.int32), mc_success.astype(jnp.int32)
