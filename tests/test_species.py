"""Tests for Core v4 Alien Species Roster (jaxcom/mechanics/core_species.py)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_species import (
    CORE_SPECIES_FLOATER,
    CORE_SPECIES_MUTON,
    CORE_SPECIES_SECTOID,
    CORE_SPECIES_SNAKEMAN,
    CORE_SPECIES_SOLDIER,
)


def test_default_off_for_existing_presets():
    for preset in ("core_easy", "core_medium", "core_hard", "core_night", "core_exact"):
        env, params = make_core_env_params(preset)
        assert params.enable_core_species is False


def test_exact_openxcom_alien_stats_and_armor():
    """Verify exact OpenXcom xcom1/units.rul & armors.rul stats for Sectoid, Floater, Snakeman, Muton."""
    env, params = make_core_env_params(
        "core_v4_species",
        height=20,
        width=20,
        units_per_team=4,
        map_gen="buildings",
        core_species_team1=(
            CORE_SPECIES_SECTOID,
            CORE_SPECIES_FLOATER,
            CORE_SPECIES_SNAKEMAN,
            CORE_SPECIES_MUTON,
        ),
    )
    _, state = env.reset(jax.random.PRNGKey(0), params)

    # Team 0 (0..3): X-COM Soldiers
    assert np.all(np.asarray(state.unit_species[:4]) == CORE_SPECIES_SOLDIER)

    # Team 1 (4..7): Sectoid, Floater, Snakeman, Muton (Veteran = 1.0x mult)
    expected = {
        4: (CORE_SPECIES_SECTOID,  54, 30,  63, 52, [4, 3, 2, 3],     80, 90, 58),
        5: (CORE_SPECIES_FLOATER,  50, 35,  50, 50, [8, 6, 4, 6],     80, 90, 58),
        6: (CORE_SPECIES_SNAKEMAN, 40, 45,  45, 58, [20, 18, 16, 18], 80, 80, 65),
        7: (CORE_SPECIES_MUTON,    56, 125, 60, 54, [20, 20, 20, 20], 80, 90, 62),
    }
    for uid, (sp, tu, hp, react, fire, arm, brav, stam, thr) in expected.items():
        assert int(state.unit_species[uid]) == sp
        assert int(state.unit_max_tu[uid]) == tu
        assert int(state.unit_tu[uid]) == tu
        assert int(state.unit_max_hp[uid]) == hp
        assert int(state.unit_hp[uid]) == hp
        assert int(state.unit_reactions[uid]) == react
        assert int(state.unit_firing[uid]) == fire
        assert list(np.asarray(state.unit_armor[uid])) == arm
        assert int(state.unit_bravery[uid]) == brav
        assert int(state.unit_max_energy[uid]) == stam
        assert int(state.unit_throwing[uid]) == thr


def test_mirrored_fair_play_species():
    """core_v4_species_fair mirrors the exact 4-species roster on both teams for fair play."""
    env, params = make_core_env_params("core_v4_species_fair")
    assert params.enable_core_species is True
    assert params.core_species_mirrored is True
    _, state = env.reset(jax.random.PRNGKey(5), params)
    n = env.units_per_team

    assert np.array_equal(np.asarray(state.unit_species[:n]), np.asarray(state.unit_species[n:]))
    assert np.array_equal(np.asarray(state.unit_max_tu[:n]), np.asarray(state.unit_max_tu[n:]))
    assert np.array_equal(np.asarray(state.unit_max_hp[:n]), np.asarray(state.unit_max_hp[n:]))
    assert np.array_equal(np.asarray(state.unit_reactions[:n]), np.asarray(state.unit_reactions[n:]))
    assert np.array_equal(np.asarray(state.unit_firing[:n]), np.asarray(state.unit_firing[n:]))
    assert np.array_equal(np.asarray(state.unit_armor[:n]), np.asarray(state.unit_armor[n:]))


def test_difficulty_scaling_on_species():
    """Superhuman scales alien HP (1.15x) and stats (1.20x) cleanly."""
    env, params = make_core_env_params(
        "core_v4_species", height=20, width=20, units_per_team=4, map_gen="buildings", difficulty="superhuman",
    )
    _, state = env.reset(jax.random.PRNGKey(2), params)
    # Muton is slot 7 (base HP=125, TU=56)
    assert int(state.unit_max_hp[7]) == round(125 * 1.15)
    assert int(state.unit_max_tu[7]) == round(56 * 1.20)


def test_core_v4_species_cpu_smoke_and_jaxpr():
    """CPU smoke test on 40x40 core_v4_species + verify 0 added jaxpr eqns in step()."""
    from jaxcom.bots.core_brutal_ai import core_brutal_ai_action

    env, params_sp = make_core_env_params("core_v4_species")
    _, params_base = make_core_env_params("core_v4_species", enable_core_species=False)
    assert params_base.enable_core_species is False

    _, state = env.reset(jax.random.PRNGKey(13), params_sp)
    step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, params_sp))
    ai_fn = jax.jit(lambda k, s: core_brutal_ai_action(env, k, s, params_sp))

    rng = jax.random.PRNGKey(77)
    for _ in range(30):
        rng, k_ai, k_st = jax.random.split(rng, 3)
        act = ai_fn(k_ai, state)
        _, state, rew, done, _ = step_fn(k_st, state, act)
        assert not bool(jnp.any(jnp.isnan(rew)))
        if bool(done):
            break

    _, st_b = env.reset(jax.random.PRNGKey(13), params_base)
    _, st_s = env.reset(jax.random.PRNGKey(13), params_sp)
    k0 = jax.random.PRNGKey(0)
    eq_base = len(jax.make_jaxpr(lambda k, s, a: env.step(k, s, a, params_base))(k0, st_b, jnp.int32(0)).jaxpr.eqns)
    eq_sp = len(jax.make_jaxpr(lambda k, s, a: env.step(k, s, a, params_sp))(k0, st_s, jnp.int32(0)).jaxpr.eqns)
    print(f"JAXPR_EQNS core_v4_species(off)={eq_base} core_v4_species(on)={eq_sp} delta={eq_sp - eq_base:+d}")
    assert eq_sp == eq_base
