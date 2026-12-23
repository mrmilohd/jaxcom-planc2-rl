"""FINISH1D: enable_difficulty_scaling (difficulty.rul StatAdjustment).

OpenXcom refs: xcom1/difficulty.rul:1-14 (statGrowthMultipliers tu 4, stamina 4, health 0, bravery 0, reactions 6,
firing 6, throwing 0, strength 2, psiStrength 4, psiSkill 4, melee 4; aimAndArmorMultipliers [0.5,1,1,1,1];
difficultyCoefficient [0..4]), Mod.cpp:1386,1560-1581, BattleUnit.cpp:236-239 (only FACTION_HOSTILE),
BattleUnit.cpp:2894-2914 (adjustStats: stat += growth * coeff * stat / 100, then firing/armor *= aimAndArmor),
SupSuper AIModule.cpp:1560-1561 / Xilmi AIModule.cpp:2200-2201 (explosiveEfficacy += diff/2).
"""
import jax
import jax.numpy as jnp
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules, SPECIES_SECTOID
from jaxcom.state import EnvParams
from jaxcom.mechanics.combat import get_effective_alien_strength, get_effective_alien_melee
from jaxcom.bots.brutal_ai import brutal_ai_action


def _reset(params):
    env = JaxComEnv(height=16, width=16, units_per_team=4)
    _, st = env.reset(jax.random.PRNGKey(3), params)
    return env, st


def _grow(x, coeff, pct):
    return x + (x * coeff * pct) // 100


def test_alien_stat_growth_per_level_and_beginner_half():
    rules = load_openxcom_rules()
    base = EnvParams(rules=rules, asymmetric_mode=True)
    _, s0 = _reset(base)
    al = s0.unit_team == 1
    xc = s0.unit_team == 0
    for lvl in range(5):
        p = base.replace(enable_difficulty_scaling=True, difficulty_level=lvl)
        _, s = _reset(p)
        # X-COM (FACTION_PLAYER) never adjusted (BattleUnit.cpp:236)
        assert bool(jnp.all(jnp.where(xc, s.unit_max_tu == s0.unit_max_tu, True)))
        assert bool(jnp.all(jnp.where(xc, s.unit_firing == s0.unit_firing, True)))
        exp_tu = _grow(s0.unit_max_tu, lvl, 4)
        exp_en = _grow(s0.unit_max_energy, lvl, 4)
        exp_re = _grow(s0.unit_reactions, lvl, 6)
        exp_fi = _grow(s0.unit_firing, lvl, 6)
        if lvl == 0:
            exp_fi = exp_fi // 2  # aimAndArmorMultipliers[0] = 0.5
            exp_ar = s0.unit_armor // 2
        else:
            exp_ar = s0.unit_armor
        assert bool(jnp.all(jnp.where(al, s.unit_max_tu == exp_tu, True))), lvl
        assert bool(jnp.all(jnp.where(al, s.unit_max_energy == exp_en, True))), lvl
        assert bool(jnp.all(jnp.where(al, s.unit_reactions == exp_re, True))), lvl
        assert bool(jnp.all(jnp.where(al, s.unit_firing == exp_fi, True))), lvl
        assert bool(jnp.all(jnp.where(al[:, None], s.unit_armor == exp_ar, True))), lvl
        # health +0%, bravery +0%
        assert bool(jnp.all(s.unit_max_hp == s0.unit_max_hp))
        assert bool(jnp.all(s.unit_bravery == s0.unit_bravery))
        # strength +2%, melee +4% (species-derived getters)
        sp = jnp.int8(SPECIES_SECTOID)
        bs = int(rules.species_strength[SPECIES_SECTOID])
        bm = int(rules.species_melee[SPECIES_SECTOID])
        assert int(get_effective_alien_strength(sp, jnp.int32(1), p)) == bs + (bs * lvl * 2) // 100
        assert int(get_effective_alien_melee(sp, jnp.int32(1), p)) == bm + (bm * lvl * 4) // 100
        assert int(get_effective_alien_strength(sp, jnp.int32(0), p)) == bs


def test_flag_off_is_old_behaviour():
    rules = load_openxcom_rules()
    base = EnvParams(rules=rules, asymmetric_mode=True)
    _, s0 = _reset(base)
    _, s4 = _reset(base.replace(difficulty_level=4))  # level alone does nothing without a flag
    for a, b in zip(jax.tree_util.tree_leaves(s0), jax.tree_util.tree_leaves(s4)):
        assert bool(jnp.all(a == b))


def test_brutal_ai_runs_with_difficulty():
    rules = load_openxcom_rules()
    p = EnvParams(rules=rules, asymmetric_mode=True, enable_grenades=True, enable_difficulty_scaling=True, difficulty_level=4)
    env, s = _reset(p)
    a = int(brutal_ai_action(env, jax.random.PRNGKey(0), s, p))
    assert 0 <= a < env.num_actions
