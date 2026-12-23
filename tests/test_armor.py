"""Unit tests for Core v4 X-COM armor tiers & damage-type multipliers (jaxcom/mechanics/core_armor.py)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.core_config import make_core_env_params, make_core_params
from jaxcom.mechanics.combat import resolve_single_bullet
from jaxcom.mechanics.core_armor import (
    CORE_ARMOR_DMG_MOD_NP,
    CORE_ARMOR_SIDES_NP,
    MIXED_ARMOR_BY_SIZE,
    apply_core_armor_dmg_mod,
    compute_core_armor_hit_np,
)
from jaxcom.mechanics.core_weapons import XCOM1_WPN_HEAVY_PLASMA, XCOM1_WPN_RIFLE
from jaxcom.rules import (
    ARMOR_FLOATER,
    ARMOR_FLYING_SUIT,
    ARMOR_MUTON,
    ARMOR_NONE,
    ARMOR_PERSONAL,
    ARMOR_POWER_SUIT,
    ARMOR_SECTOID,
    ARMOR_SNAKEMAN,
    DT_AP,
    DT_IN,
    DT_LASER,
    DT_PLASMA,
    DT_STUN,
)


def test_default_off_gating():
    """Existing presets stay default-OFF and allocate zero extra EnvState leaves."""
    env_h, p_h = make_core_env_params("core_hard")
    assert p_h.enable_core_armor is False
    _, p_e = make_core_env_params("core_exact")
    assert p_e.enable_core_armor is False

    _, s_h = env_h.reset(jax.random.PRNGKey(0), p_h)
    np.testing.assert_array_equal(np.asarray(s_h.unit_armor_id), np.full((16,), ARMOR_NONE, dtype=np.int8))
    np.testing.assert_array_equal(
        np.asarray(s_h.unit_armor),
        np.tile(np.array([12, 8, 5, 8], dtype=np.int32), (16, 1)),
    )


def test_armor_tier_presets_and_exact_rul_values():
    """Presets populate exact OpenXcom armors.rul front/right/rear/left values and armor IDs."""
    # Mixed mirrored preset
    env_m, p_m = make_core_env_params("core_v4_armor")
    assert p_m.enable_core_armor is True
    _, s_m = env_m.reset(jax.random.PRNGKey(1), p_m)
    exp_ids = list(MIXED_ARMOR_BY_SIZE[8]) + list(MIXED_ARMOR_BY_SIZE[8])
    np.testing.assert_array_equal(np.asarray(s_m.unit_armor_id), np.array(exp_ids, dtype=np.int8))
    np.testing.assert_array_equal(np.asarray(s_m.unit_armor), CORE_ARMOR_SIDES_NP[exp_ids])

    # Personal armor preset (50/40/30/40)
    env_p, p_p = make_core_env_params("core_v4_armor_personal")
    _, s_p = env_p.reset(jax.random.PRNGKey(2), p_p)
    np.testing.assert_array_equal(np.asarray(s_p.unit_armor_id), np.full((16,), ARMOR_PERSONAL, dtype=np.int8))
    np.testing.assert_array_equal(np.asarray(s_p.unit_armor), np.tile([50, 40, 30, 40], (16, 1)))

    # Power suit preset (100/80/70/80)
    env_pw, p_pw = make_core_env_params("core_v4_armor_power")
    _, s_pw = env_pw.reset(jax.random.PRNGKey(3), p_pw)
    np.testing.assert_array_equal(np.asarray(s_pw.unit_armor_id), np.full((16,), ARMOR_POWER_SUIT, dtype=np.int8))
    np.testing.assert_array_equal(np.asarray(s_pw.unit_armor), np.tile([100, 80, 70, 80], (16, 1)))

    # Explicit per-team override (Flying Suit vs Personal Armor)
    p_ov = make_core_params(
        preset="core_v4_armor",
        core_armor_team0=(ARMOR_FLYING_SUIT,),
        core_armor_team1=(ARMOR_PERSONAL,),
    )
    _, s_ov = env_m.reset(jax.random.PRNGKey(4), p_ov)
    np.testing.assert_array_equal(np.asarray(s_ov.unit_armor[:8]), np.tile([110, 90, 80, 90], (8, 1)))
    np.testing.assert_array_equal(np.asarray(s_ov.unit_armor[8:]), np.tile([50, 40, 30, 40], (8, 1)))


def test_composition_with_core_species():
    """Asymmetric X-COM vs Aliens gives X-COM armor tiers and Aliens their exact species armor IDs."""
    env, params = make_core_env_params(
        "core_v4_species",
        enable_core_armor=True,
        core_armor_tier="power",
    )
    _, s = env.reset(jax.random.PRNGKey(7), params)
    # Team 0 (X-COM soldiers) gets Power Suit
    np.testing.assert_array_equal(np.asarray(s.unit_armor_id[:8]), np.full((8,), ARMOR_POWER_SUIT, dtype=np.int8))
    np.testing.assert_array_equal(np.asarray(s.unit_armor[:8]), np.tile([100, 80, 70, 80], (8, 1)))
    # Team 1 (Sectoidx2, Floaterx2, Snakemanx2, Mutonx2) keeps species armor + gets species armor IDs
    exp_alien_ids = np.array(
        [ARMOR_SECTOID, ARMOR_SECTOID, ARMOR_FLOATER, ARMOR_FLOATER,
         ARMOR_SNAKEMAN, ARMOR_SNAKEMAN, ARMOR_MUTON, ARMOR_MUTON],
        dtype=np.int8,
    )
    np.testing.assert_array_equal(np.asarray(s.unit_armor_id[8:]), exp_alien_ids)
    np.testing.assert_array_equal(np.asarray(s.unit_armor[8:]), CORE_ARMOR_SIDES_NP[exp_alien_ids])


def test_damage_modifier_oracle_parity():
    """JAX apply_core_armor_dmg_mod matches pure-NumPy C++ BattleUnit::damage oracle bit-exact."""
    _, params = make_core_env_params("core_v4_weapons", enable_core_armor=True)
    rules = params.rules

    rng = np.random.default_rng(42)
    armor_ids = [
        ARMOR_NONE, ARMOR_PERSONAL, ARMOR_POWER_SUIT, ARMOR_FLYING_SUIT,
        ARMOR_SECTOID, ARMOR_FLOATER, ARMOR_SNAKEMAN, ARMOR_MUTON,
    ]
    for _ in range(64):
        raw = int(rng.integers(1, 200))
        aid = int(rng.choice(armor_ids))
        wid = int(rng.integers(0, 7))
        dt = int(rules.weapon_damage_type[wid])
        side_val = int(rng.integers(0, 110))

        jax_mod = int(apply_core_armor_dmg_mod(jnp.int32(raw), jnp.int8(aid), jnp.int32(wid), rules))
        np_mod, np_net, np_wear, np_new_arm = compute_core_armor_hit_np(raw, aid, dt, side_val)
        assert jax_mod == np_mod
        assert np_net == max(0, np_mod - side_val)
        assert np_new_arm == max(0, side_val - np_wear)

    # Spot-check Muton 0.6x AP resistance (armors.rul:443) vs Plasma 1.0x
    assert CORE_ARMOR_DMG_MOD_NP[ARMOR_MUTON, DT_AP] == np.float32(0.6)
    assert CORE_ARMOR_DMG_MOD_NP[ARMOR_MUTON, DT_PLASMA] == np.float32(1.0)
    assert CORE_ARMOR_DMG_MOD_NP[ARMOR_POWER_SUIT, DT_IN] == np.float32(0.0)
    assert CORE_ARMOR_DMG_MOD_NP[ARMOR_POWER_SUIT, DT_STUN] == np.float32(0.8)
    assert CORE_ARMOR_DMG_MOD_NP[ARMOR_POWER_SUIT, DT_LASER] == np.float32(1.0)


def test_muton_ap_resistance_in_resolve_single_bullet():
    """End-to-end Core bullet resolution applies Muton 0.6x AP modifier and directional armor wear."""
    env, params = make_core_env_params(
        "core_v4_weapons",
        enable_core_armor=True,
        enable_core_species=True,
        core_ballistics_v4=False,
    )
    _, s = env.reset(jax.random.PRNGKey(11), params)
    # Place shooter (u0, Rifle DT_AP) directly in front of Muton (u14, facing shooter) on open tiles
    p0 = jnp.array([10, 10], dtype=jnp.int32)
    p1 = jnp.array([10, 12], dtype=jnp.int32)
    terrain = s.terrain.at[10, 10:13].set(jnp.uint8(0))
    unit_pos = s.unit_pos.at[0].set(p0).at[14].set(p1)
    unit_facing = s.unit_facing.at[0].set(jnp.int32(2)).at[14].set(jnp.int32(6))
    unit_weapon_id = s.unit_weapon_id.at[0].set(jnp.int32(XCOM1_WPN_RIFLE))
    # Muton has 20 front armor. With raw power=50 (range 0..100), AP 0.6x -> max mod_dmg=60, net <= 40.
    # Compare exact same RNG with AP rifle vs Heavy Plasma (DT_PLASMA, mod=1.0) at identical power=50.
    s_ap = s.replace(
        terrain=terrain,
        unit_pos=unit_pos,
        unit_facing=unit_facing,
        unit_weapon_id=unit_weapon_id,
        unit_hp=s.unit_hp.at[14].set(jnp.int32(200)),
        unit_armor=s.unit_armor.at[14].set(jnp.array([20, 20, 20, 20], dtype=jnp.int32)),
        unit_armor_id=s.unit_armor_id.at[14].set(jnp.int8(ARMOR_MUTON)),
    )
    s_pl = s_ap.replace(unit_weapon_id=s_ap.unit_weapon_id.at[0].set(jnp.int32(XCOM1_WPN_HEAVY_PLASMA)))

    # Guaranteed hit (eff_acc_pct=200) across 32 keys: plasma dmg strictly exceeds AP dmg on Muton
    ap_dmgs, pl_dmgs = [], []
    for i in range(32):
        k = jax.random.PRNGKey(100 + i)
        sa_out, da, _ = resolve_single_bullet(
            s_ap.replace(rng=k), params, jnp.int32(0), jnp.int32(14),
            jnp.float32(200.0), jnp.int32(50), jnp.bool_(False), jnp.bool_(True),
        )
        sp_out, dp, _ = resolve_single_bullet(
            s_pl.replace(rng=k), params, jnp.int32(0), jnp.int32(14),
            jnp.float32(200.0), jnp.int32(50), jnp.bool_(False), jnp.bool_(True),
        )
        ap_dmgs.append(int(da))
        pl_dmgs.append(int(dp))
        # Armor wear strictly >= 0 and never negative
        assert int(sa_out.unit_armor[14, 0]) >= 0
        assert int(sp_out.unit_armor[14, 0]) >= 0
    assert np.mean(pl_dmgs) > np.mean(ap_dmgs) + 10.0


def test_core_v4_armor_cpu_smoke():
    """CPU smoke rollout on core_v4_armor (and species+weapons+armor combo) has no NaNs or invalid state."""
    from jaxcom.bots.core_brutal_ai import core_brutal_ai_action

    for preset, extra in [
        ("core_v4_armor", {}),
        ("core_v4_armor_power", {"enable_core_species": True, "core_weapon_set": "xcom1"}),
    ]:
        env, params = make_core_env_params(preset, **extra)
        step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, params))
        ai_fn = jax.jit(lambda k, s: core_brutal_ai_action(env, k, s, params))

        key = jax.random.PRNGKey(77)
        obs, s = env.reset(key, params)
        for t in range(40):
            key, ka, ks = jax.random.split(key, 3)
            act = ai_fn(ka, s)
            obs, s, rew, done, _ = step_fn(ks, s, act)
            assert np.all(np.isfinite(np.asarray(obs["spatial"])))
            assert np.all(np.isfinite(np.asarray(obs["entities"])))
            assert int(jnp.min(s.unit_tu)) >= 0
            assert int(jnp.min(s.unit_armor)) >= 0
            if bool(done):
                break
