"""Regression tests for Core v4 preset flag coupling and Brutal AI feature gating."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.bots.core_brutal_ai import core_brutal_ai_action
from jaxcom.core_config import make_core_env, make_core_env_params


def test_core_v4_full_companion_flags():
    """core_v4_full / core_v4_full_fair / core_v4_faithful enable companion flags for melee, prox, and HE prime TU."""
    for name in ("core_v4_full", "core_v4_full_fair", "core_v4_faithful"):
        _, p = make_core_env_params(name)
        assert p.core_melee and p.enable_melee
        assert p.core_prox and p.enable_proximity_mines
        assert p.core_exact_he and p.enable_grenade_prime_tu
        assert p.core_stamina and (not p.enable_stamina)  # core_stamina handles EU without double-charging


def test_core_v4_full_prox_mine_action_legal_and_he_prime_tu():
    """In core_v4_full, units start with prox mines, can legally place them, and HE grenades require 75% TU (prime+throw)."""
    env, params = make_core_env(
        "core_v4_full_fair",
        height=12,
        width=12,
        units_per_team=2,
        map_gen="empty",
        core_spawn_mode="legacy",
        core_lighting_v4=False,
    )
    _, state = env.reset(jax.random.PRNGKey(0), params)
    # Prox mines initialized and legal in action mask
    assert int(state.unit_prox_mines[0]) >= 1
    mask = env.get_action_mask(state, params)
    n = env.units_per_team
    prox_slot = 15 + 4 * n  # Core static prox-mine slot for unit 0
    assert bool(mask[prox_slot]), "prox mine placement must be legal in core_v4_full"

    # HE grenade requires 50% prime + 25% throw = 75% TU (not just 25%)
    max_tu = int(state.unit_max_tu[0])
    # Place enemy within throw range and in sight (unit 0 facing East=2)
    state_e = state.replace(
        terrain=jnp.zeros_like(state.terrain),
        unit_pos=state.unit_pos.at[0].set(jnp.array([5, 5], dtype=jnp.int32))
        .at[n].set(jnp.array([5, 8], dtype=jnp.int32)),
        unit_facing=state.unit_facing.at[0].set(jnp.int32(2)),
        unit_tu=state.unit_tu.at[0].set(jnp.int32(int(0.40 * max_tu))),
        unit_he_grenades=state.unit_he_grenades.at[0].set(jnp.int32(2)),
    )
    # Mark team 0 vision over all tiles so enemy at [5, 8] is visible
    all_vis = jnp.ones_like(state_e.visible)
    all_vis_bits = jnp.full_like(state_e.core_vis_bits, jnp.uint32(0xFFFFFFFF))
    state_e = state_e.replace(visible=all_vis, core_vis_bits=all_vis_bits)
    mask_low = env.get_action_mask(state_e, params)
    gren_slot = 11 + 3 * n  # throw grenade at enemy 0
    assert not bool(mask_low[gren_slot]), "40% TU must NOT suffice when enable_grenade_prime_tu=True (needs 75%)"
    state_hi = state_e.replace(unit_tu=state_e.unit_tu.at[0].set(jnp.int32(max_tu)))
    mask_hi = env.get_action_mask(state_hi, params)
    assert bool(mask_hi[gren_slot]), "100% TU must suffice for primed grenade throw"


def test_brutal_ai_stamina_gate_active_for_core_v4_stamina():
    """core_brutal_ai respects core_stamina=True even when enable_stamina=False."""
    env, params = make_core_env(
        "core_v4_stamina",
        height=12,
        width=12,
        units_per_team=2,
        map_gen="empty",
        core_spawn_mode="legacy",
    )
    assert params.core_stamina and (not params.enable_stamina)
    _, state = env.reset(jax.random.PRNGKey(1), params)
    # Run with low energy vs full energy; must execute cleanly without NaN/error
    state_low = state.replace(unit_energy=jnp.full_like(state.unit_energy, 5))
    act_hi = core_brutal_ai_action(env, jax.random.PRNGKey(2), state, params)
    act_lo = core_brutal_ai_action(env, jax.random.PRNGKey(2), state_low, params)
    assert int(act_hi) >= 0 and int(act_lo) >= 0
