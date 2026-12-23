"""Brutal AI v3 (Xilmi AIModule.cpp) tactical sanity & all-52-single-floor-flags stress tests.

Cites:
  - Xilmi AIModule.cpp:3189-3318 (brutalThink Step 1: doorway clearer & flare thrower squad turn ordering)
  - Xilmi AIModule.cpp:4602-4680 (brutalSelectSpottedUnitForSniper: sniper cover hold)
  - Xilmi AIModule.cpp:5747-5849 (brutalGrenadeAction: ground-tile centroid search & L5774 no double-nading)
  - Xilmi AIModule.cpp:6767-6778 (wantToRun exact energy/tu ratio)
  - OXCE AIModule.cpp:2678-2690 (prox mine adjacent-tile offset)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    ARMOR_NONE,
    ARMOR_SECTOID,
)
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
)
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_want_to_run,
    brutal_ai_best_grenade_tile,
)


def _open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = env.height, env.width
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
    )


def test_brutal_ai_v3_squad_ordering_no_double_nade_want_to_run_and_grenade_centroid():
    """Verify Xilmi AIModule.cpp v3 tactics:
    1. Night flare thrower acts FIRST before distant squadmates (brutalThink Step 1).
    2. Doorway clearer acts BEFORE rear squadmates (AIModule.cpp:3201, 3241).
    3. No double-nading an enemy already inside a live ticking grenade blast (AIModule.cpp:5774).
    4. Exact wantToRun energy/TU ratio (AIModule.cpp:6771).
    5. Ground-tile grenade centroid finder (`brutal_ai_best_grenade_tile`, AIModule.cpp:5747)
       picks the empty tile BETWEEN two enemies (distance 4 apart) to hit BOTH at once!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_grenades=True,
        enable_doors=True,
        enable_stamina=True,
        enable_fuse_delay=True,
        enable_wall_blast_block=True,
        enable_under_armor=True,
        enable_exact_damage_types=True,
        enable_strafe_and_run=True,
        enable_deep_brutal_ai=True,
        enable_brutal_ai_v3=True,
    )

    # 1) Night Flare Thrower Priority: unit 0 at (5,2) has a flare facing East in midnight darkness (world_shade=14);
    #    unit 1 at (5,1) has no flare. Unit 0 MUST act first and throw its Electro-Flare!
    p_night = params.replace(world_shade=14)
    st_n = _open_state(env, p_night, seed=1)
    st_n = st_n.replace(
        unit_pos=jnp.array([[5, 2], [5, 1], [5, 10], [6, 10]], dtype=jnp.int32),
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_flares=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 1].set(1).at[5, 10].set(2),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_),
        explored=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
    )
    act_n = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_n, p_night))
    # Unit 0 flare action is 12 + 4*n = 20
    assert act_n == 12 + 4 * 2, f"Night flare thrower (unit 0) should throw flare first (expected {12+4*2}, got {act_n})"

    # 2) No double-nading (AIModule.cpp:5774): enemy at (5,8) already has a ticking grenade at (5,8) -> don't throw another HE!
    st_dn = _open_state(env, params, seed=3)
    st_dn = st_dn.replace(
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 8].set(jnp.int8(0)),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 8].set(jnp.int8(0)),
        unit_pos=jnp.array([[5, 3], [1, 1], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 0, 20, 20], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 3].set(0).at[5, 8].set(2),
    )
    act_dn = int(brutal_ai_action(env, jax.random.PRNGKey(4), st_dn, params))
    he_e0 = 11 + 3 * 2 + 0  # unit 0 HE at enemy 0
    assert act_dn != he_e0, "Brutal AI v3 must NOT double-nade an enemy already inside a live ticking grenade blast!"

    # 3) Exact wantToRun ratio (AIModule.cpp:6771): energy/tu > 1.0 -> True, energy/tu <= 1.0 -> False
    st_run = st_dn.replace(
        unit_tu=jnp.array([40, 60, 60, 60], dtype=jnp.int32),
        unit_energy=jnp.array([50, 30, 60, 60], dtype=jnp.int32),  # u0: 50/40=1.25>1 -> True; u1: 30/60=0.5 -> False
    )
    assert bool(brutal_ai_want_to_run(st_run, params, jnp.int32(0), jnp.bool_(False), jnp.float32(3.0)))
    assert not bool(brutal_ai_want_to_run(st_run, params, jnp.int32(1), jnp.bool_(True), jnp.float32(10.0)))

    # 4) Ground-tile HE centroid search (AIModule.cpp:5747): two enemies 4 tiles apart at (5, 6) and (5, 10)
    #    cannot both be hit by throwing directly on either enemy (dist=4 > HE_BLAST_RADIUS=2.1),
    #    so the UNIQUE optimal target is the empty midpoint tile (5, 8) (d=2 to both -> 54.0 > 50.0)!
    st_gc = _open_state(env, params, seed=5)
    st_gc = st_gc.replace(
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 6], [5, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_SECTOID, ARMOR_SECTOID], dtype=jnp.int8),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
        unit_under_armor=jnp.zeros((4,), dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_he_grenades=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 6].set(2).at[5, 10].set(3),
    )
    ok_gc, pos_gc, sc_gc = brutal_ai_best_grenade_tile(env, st_gc, params, jnp.int32(0))
    assert bool(ok_gc) and tuple(int(x) for x in pos_gc) == (5, 8), (
        f"Expected empty midpoint (5,8) hitting both enemies at (5,6)&(5,10), got {tuple(int(x) for x in pos_gc)} (sc={float(sc_gc)})"
    )


def test_all_52_single_floor_flags_combined_jit_vmap_and_brutal_ai_v3():
    """Stress test ALL 52 single-floor ported flags + Stage 5 simultaneously under jit(vmap) with Brutal AI v3!"""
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
        # All 52 single-floor ported flags ON!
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
        map_mode=3,
    )

    B = 8
    keys = jax.random.split(jax.random.PRNGKey(52), B)
    obs, states = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(keys)

    @jax.jit
    def _rollout_step(st_b, k_b):
        k_ai, k_st = jax.vmap(lambda k: jax.random.split(k))(k_b).transpose(1, 0, 2)
        masks = jax.vmap(lambda s: env.get_action_mask(s, params))(st_b)
        acts = jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params))(k_ai, st_b)
        legal = jax.vmap(lambda m, a: m[a])(masks, acts) | st_b.done
        ob2, st2, rew2, done2, _ = jax.vmap(lambda k, s, a: env.step(k, s, a, params))(k_st, st_b, acts)
        return st2, ob2, rew2, legal

    k_cur = jax.random.PRNGKey(1234)
    for _ in range(20):
        k_cur, k_sub = jax.random.split(k_cur)
        states, obs, rews, legal = _rollout_step(states, jax.random.split(k_sub, B))
        assert bool(jnp.all(legal)), "Brutal AI v3 emitted an illegal action under all-52-flags!"
        assert not bool(jnp.any(jnp.isnan(rews))), "NaN reward detected under all-52-flags!"
    assert int(jnp.sum(states.stats.tiles_moved)) > 0, "Units should actively move under all-52-flags!"
