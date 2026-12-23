"""Brutal AI v4 (Xilmi AIModule.cpp) tactical sanity & all-54-single-floor-flags stress tests.

Cites:
  - Xilmi AIModule.cpp:3189-3318, 6724 (pre-primed live grenade priority & active medic ordering)
  - Xilmi AIModule.cpp:4881-4948 (isPathToPositionSave: exact armor-aware proximity mine survival)
  - Xilmi AIModule.cpp:4949-5065 (brutalPsiAction: MC vs Panic mode selection)
  - Xilmi AIModule.cpp:6738 (getSideFacingToPosition: flanking/crossfire angular separation)
  - Xilmi AIModule.cpp:6795 (getUnitPower: prioritizing heavily armed live threats over unarmed units)
  - Xilmi AIModule.cpp:5419-5849 & OXCE 2678 (brutal_ai_throw_tile_action: Smoke fire extinguish, night Flare, Prox choke)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_PISTOL,
    WEAPON_HEAVY_PLASMA,
    WEAPON_BLASTER_LAUNCHER,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    ARMOR_SECTOID,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_DOOR_CLOSED
from jaxcom.mechanics.explosives import THROW_ITEM_SMOKE, THROW_ITEM_FLARE, THROW_ITEM_PROX
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_throw_tile_action,
)


def _open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = env.height, env.width
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        prox_mine=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_timer=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_owner=jnp.full((h, w), -1, dtype=jnp.int8),
        light_map=jnp.zeros((h, w), dtype=jnp.int16),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
    )


def test_brutal_ai_v4_unit_power_preprimed_order_and_tile_throw_planner():
    """Verify Xilmi AIModule.cpp v4 tactics:
    1. getUnitPower (AIModule.cpp:6795): among two identical-distance/HP enemies, shoots the one holding
       a loaded Heavy Plasma instead of the unarmed/dry-ammo enemy!
    2. Pre-primed grenade turn priority (AIModule.cpp:3189, 6724): unit holding a live pre-primed grenade
       throws it BEFORE a rear squadmate acts (and needs only 25% throw TU!).
    3. `brutal_ai_throw_tile_action`:
       - Smoke grenade extinguishes fire burning a fire-vulnerable ally (`THROW_ITEM_SMOKE`).
       - Night Electro-Flare lights unlit dark area toward enemy (`THROW_ITEM_FLARE`).
       - Proximity Mine chooses doorway choke tile (`THROW_ITEM_PROX`) without placing under enemy feet.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=False,
        enable_grenades=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_doors=True,
        enable_under_armor=True,
        enable_grenade_prime_tu=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_throw_arc_block=True,
        enable_carry_and_unload=True,
        enable_psi_modes_and_grenade_fuse=True,
        enable_brutal_ai_v3=True,
        enable_brutal_ai_v4=True,
    )

    # 1. getUnitPower: shooter 0 at (5,2) faces two equidistant enemies at (5,7) [dry pistol, 0 ammo] and (5,7->(7,6))
    # Put e0 at (3,6) [dry pistol, ammo=0] and e1 at (7,6) [loaded Heavy Plasma, ammo=35] — symmetric distance!
    st_up = _open_state(env, params, seed=1)
    st_up = st_up.replace(
        unit_pos=jnp.array([[5, 2], [1, 1], [3, 6], [7, 6]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True]),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_SECTOID, ARMOR_SECTOID], dtype=jnp.int8),
        unit_armor=jnp.full((4, 4), 4, dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_PISTOL, WEAPON_HEAVY_PLASMA], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 0, 35], dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[3, 6].set(2).at[7, 6].set(3),
    )
    act_up = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_up, params))
    # Shoot actions for unit 0: 11 + mode*2 + le (le=1 is the Heavy Plasma enemy!)
    assert act_up in (11 + 1, 11 + 2 + 1, 11 + 4 + 1, 10), (
        f"Brutal AI v4 getUnitPower must target armed Heavy Plasma enemy (le=1), got act={act_up}"
    )

    # 2. Pre-primed live grenade priority (unit 1 holds primed grenade with 30 TU -> throws HE before unit 0 acts!)
    st_pp = _open_state(env, params, seed=3)
    st_pp = st_pp.replace(
        unit_pos=jnp.array([[5, 1], [5, 3], [5, 7], [10, 10]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 40, 40], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_SECTOID, ARMOR_SECTOID], dtype=jnp.int8),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_under_armor=jnp.zeros((4,), dtype=jnp.int32),
        unit_tu=jnp.array([60, 30, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 0, 20, 20], dtype=jnp.int32),
        unit_he_grenades=jnp.array([0, 1, 0, 0], dtype=jnp.int32),
        unit_primed_grenade=jnp.array([-1, 0, -1, -1], dtype=jnp.int8),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 1].set(0).at[5, 3].set(1).at[5, 7].set(2),
    )
    act_pp = int(brutal_ai_action(env, jax.random.PRNGKey(4), st_pp, params))
    k_per_u = env.actions_per_unit
    a_u1_he_e0 = k_per_u + 11 + 3 * 2 + 0
    assert act_pp == a_u1_he_e0, f"Unit 1 holding live pre-primed grenade must throw HE first ({a_u1_he_e0}), got {act_pp}"

    # 3a. brutal_ai_throw_tile_action: Smoke extinguishes fire burning ally at (5, 7)
    st_smk = _open_state(env, params, seed=5)
    st_smk = st_smk.replace(
        fire=st_smk.fire.at[5, 7].set(jnp.uint8(4)),
        unit_pos=jnp.array([[5, 3], [5, 7], [10, 10], [10, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False]),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_SECTOID, ARMOR_SECTOID], dtype=jnp.int8),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        unit_flares=jnp.zeros((4,), dtype=jnp.int32),
        unit_prox_mines=jnp.zeros((4,), dtype=jnp.int32),
    )
    ok_s, pos_s, it_s, _, _ = brutal_ai_throw_tile_action(env, st_smk, params, jnp.int32(0))
    assert bool(ok_s) and int(it_s) == THROW_ITEM_SMOKE
    assert max(abs(int(pos_s[0]) - 5), abs(int(pos_s[1]) - 7)) <= 1, "Smoke must cover burning ally at (5,7)"

    # 3b. brutal_ai_throw_tile_action: Night Flare lights unlit area toward enemy
    p_night = params.replace(world_shade=14)
    st_fl = _open_state(env, p_night, seed=6).replace(
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 10], [10, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_flares=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        unit_prox_mines=jnp.zeros((4,), dtype=jnp.int32),
    )
    ok_f, pos_f, it_f, _, _ = brutal_ai_throw_tile_action(env, st_fl, p_night, jnp.int32(0))
    assert bool(ok_f) and int(it_f) == THROW_ITEM_FLARE
    assert int(pos_f[1]) >= 5, "Flare should be thrown forward into dark zone toward enemy"

    # 3c. brutal_ai_throw_tile_action: Prox Mine picks doorway choke tile without dropping under enemy feet
    st_px = _open_state(env, params, seed=7).replace(
        terrain=jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 6].set(TILE_DOOR_CLOSED),
        door_orig_mask=jnp.zeros((12, 12), dtype=jnp.bool_).at[5, 6].set(True),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32).at[0, 5, 8].set(1.0),
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 8], [10, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False]),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_flares=jnp.zeros((4,), dtype=jnp.int32),
        unit_prox_mines=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 8].set(2),
    )
    ok_p, pos_p, it_p, _, _ = brutal_ai_throw_tile_action(env, st_px, params, jnp.int32(0))
    assert bool(ok_p) and int(it_p) == THROW_ITEM_PROX
    assert tuple(int(x) for x in pos_p) != (5, 8), "OXCE prox offset must NOT drop mine under enemy feet"
    assert abs(int(pos_p[0]) - 5) + abs(int(pos_p[1]) - 6) == 1, f"Expected doorway-adjacent choke tile, got {tuple(int(x) for x in pos_p)}"


def test_all_54_single_floor_flags_combined_jit_vmap_and_brutal_ai_v4():
    """Stress test ALL 54 single-floor ported flags + Stage 5 simultaneously under jit(vmap) with Brutal AI v4!"""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_directional_armor=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        world_shade=12,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_elevation=True,
        enable_psionics=True,
        enable_large_units=True,
        enable_civilians=True,
        enable_panic_actions=True,
        enable_throw_scatter=True,
        enable_fuse_delay=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_auto_close_doors=True,
        enable_true_2x2_footprint=True,
        enable_sound_cues=True,
        enable_alien_roster=True,
        # All 54 single-floor ported flags ON!
        enable_kneel_standup=True,
        enable_diag_clip=True,
        enable_free_walk_turn=True,
        enable_large_unit_footprint=True,
        enable_door_types=True,
        enable_under_armor=True,
        enable_grenade_prime_tu=True,
        enable_exact_medikit=True,
        enable_species_energy_rec=True,
        enable_exact_accuracy=True,
        enable_exact_damage_types=True,
        enable_exact_fire_smoke=True,
        enable_exact_mind_control=True,
        enable_exact_zombification=True,
        enable_personal_light=True,
        enable_fire_light=True,
        enable_roof_shade=True,
        enable_ballistic_lof=True,
        enable_free_fire=True,
        enable_exact_rf_triggers=True,
        enable_wall_blast_block=True,
        enable_exact_morale_panic=True,
        enable_motion_scanner=True,
        enable_blaster_waypoints=True,
        enable_ground_loot=True,
        enable_exact_melee=True,
        enable_throw_arc_block=True,
        enable_exact_unconscious=True,
        enable_exact_terrain_armor=True,
        enable_exact_species_abilities=True,
        enable_exact_alien_ai_rules=True,
        difficulty_level=2,
        enable_encumbrance=True,
        enable_exact_civilians=True,
        enable_terrain_tu_costs=True,
        enable_exact_aoe_weapons=True,
        enable_full_xcom1_roster=True,
        enable_officer_morale_and_full_panic=True,
        enable_exact_spotting_memory=True,
        enable_secondary_inventory=True,
        enable_hwp_turret=True,
        enable_physical_ballistics=True,
        enable_oxce_rf_overhaul=True,
        enable_strafe_and_run=True,
        enable_oxce_vision_and_flammability=True,
        enable_mission_objectives=True,
        enable_mind_probe_and_c4=True,
        enable_oxce_accuracy_dropoff=True,
        enable_hwp_variants_and_ammo=True,
        enable_deep_brutal_ai=True,
        enable_spot_stop_before_rf=True,
        enable_carry_and_unload=True,
        enable_brutal_ai_v3=True,
        enable_psi_modes_and_grenade_fuse=True,
        enable_brutal_ai_v4=True,
        map_mode=3,
    )

    B = 8
    keys = jax.random.split(jax.random.PRNGKey(54), B)
    obs, states = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(keys)

    @jax.jit
    def _rollout_step(st_b, k_b):
        k_ai, k_st = jax.vmap(lambda k: jax.random.split(k))(k_b).transpose(1, 0, 2)
        masks = jax.vmap(lambda s: env.get_action_mask(s, params))(st_b)
        acts = jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params))(k_ai, st_b)
        legal = jax.vmap(lambda m, a: m[a])(masks, acts) | st_b.done
        ob2, st2, rew2, done2, _ = jax.vmap(lambda k, s, a: env.step(k, s, a, params))(k_st, st_b, acts)
        return st2, ob2, rew2, legal

    k_cur = jax.random.PRNGKey(540)
    for _ in range(12):
        k_cur, k_step = jax.random.split(k_cur)
        states, obs, rews, legal = _rollout_step(states, jax.random.split(k_step, B))
        assert bool(jnp.all(legal)), "Brutal AI v4 emitted an illegal action under all 54 single-floor flags!"
        assert bool(jnp.all(jnp.isfinite(rews))), "Non-finite rewards under all 54 single-floor flags!"
        assert bool(jnp.all(jnp.isfinite(obs["spatial"]))), "Non-finite spatial obs under all 54 single-floor flags!"
        assert bool(jnp.all(jnp.isfinite(obs["entities"]))), "Non-finite entity obs under all 54 single-floor flags!"
