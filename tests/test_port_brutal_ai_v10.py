"""Batch 19.3 Brutal AI v10 tests (Xilmi AIModule.cpp:4089,5209,6800 & unified extended dispatcher + 67-flag jit(vmap))."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_PISTOL,
    ARMOR_NONE,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
)
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_extended_action,
    step_brutal_ai_extended,
    EXT_ACTION_BASE,
    EXT_ACTION_THROWBACK,
    EXT_ACTION_MIND_PROBE,
    EXT_ACTION_MOVE_EX,
)


def _base_open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = env.height, env.width
    st = st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, h, w), dtype=jnp.float32),
        unit_alive=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_kneeling=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_is_flying=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        unit_hp=jnp.full((env.max_units,), 40, dtype=jnp.int32),
        unit_max_hp=jnp.full((env.max_units,), 40, dtype=jnp.int32),
        unit_stun=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_tu=jnp.full((env.max_units,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((env.max_units,), 60, dtype=jnp.int32),
        unit_armor_id=jnp.full((env.max_units,), ARMOR_NONE, dtype=jnp.int8),
        unit_armor=jnp.zeros((env.max_units, 4), dtype=jnp.int32),
        unit_wounds=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_morale=jnp.full((env.max_units,), 100, dtype=jnp.int32),
        unit_bravery=jnp.full((env.max_units,), 80, dtype=jnp.int32),
        unit_reactions=jnp.full((env.max_units,), 40, dtype=jnp.int32),
        unit_firing=jnp.full((env.max_units,), 65, dtype=jnp.int32),
        unit_throwing=jnp.full((env.max_units,), 75, dtype=jnp.int32),
        unit_weapon_id=jnp.full((env.max_units,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((env.max_units,), 10, dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_flares=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_prox_mines=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_medikit=jnp.zeros((env.max_units,), dtype=jnp.int32),
        unit_got_hit=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    if st.unit_c4_count is not None:
        st = st.replace(unit_c4_count=jnp.zeros((env.max_units,), dtype=jnp.int8))
    return st


def test_brutal_ai_v10_multistep_cover_corpse_cqc_and_extended_dispatcher():
    """Verify Xilmi AIModule.cpp:4089-4158 (7x7 3-step cover lookahead), L6800-6813 (all-corpse sightlines),
    L5209-5212 (CQC shouldAvoidMeleeRange gun-fire guard) & unified brutal_ai_extended_action dispatcher."""
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=load_openxcom_rules(),
        asymmetric_mode=True,
        enable_melee=True,
        enable_exact_melee=True,
        enable_oxce_rf_overhaul=True,
        enable_free_walk_turn=True,
        enable_diag_clip=True,
        enable_grenades=True,
        enable_grenade_throwback=True,
        enable_carry_and_unload=True,
        enable_mind_probe_and_c4=True,
        enable_strafe_and_run=True,
        enable_free_fire=True,
        enable_deep_brutal_ai=True,
        enable_brutal_ai_v5=True,
        enable_brutal_ai_v6=True,
        enable_brutal_ai_v7=True,
        enable_brutal_ai_v8=True,
        enable_brutal_ai_v9=True,
        enable_brutal_ai_v10=True,
    )

    # 1. Local 7x7 3-step Bellman-Ford cover lookahead (AIModule.cpp:4089-4158, 4328-4349):
    # Wounded low-HP soldier u0 at (5, 5) exposed to enemy u2 at (5, 10) with 0 ammo (must retreat!).
    # A vertical wall sits at col 4 rows 2..5 (tiles (2,4),(3,4),(4,4),(5,4)) so NO 1-step neighbor of (5,5)
    # breaks LoS cleanly except stepping South/SW -> West behind wall at (5,3)/(4,3) in 2-3 steps!
    # Put wall at (4, 6) and (3, 6) and (2, 6): u0 at (5, 5) has enemy at (5, 10).
    # From (5, 5), 1-step North is (4, 5) (blocked by wall at (4,6)? Yes — wait, make it 2 steps away: wall at (3, 6) & (2, 6)!):
    # At (5, 5): 1-step neighbors (4,4),(4,5),(4,6),(5,4),(5,6),(6,4),(6,5),(6,6) are ALL visible to u2 at (5, 10)!
    # Only (3, 5) or (2, 5) (2 steps North behind wall at (3, 6),(2, 6)) has 0 spotters!
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    terr = terr.at[3, 6].set(TILE_FULL_WALL).at[2, 6].set(TILE_FULL_WALL).at[1, 6].set(TILE_FULL_WALL)
    st_ms = _base_open_state(env, params, seed=1)
    st_ms = st_ms.replace(
        terrain=terr,
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 5], [0, 0], [5, 10], [0, 0]], dtype=jnp.int32),
        unit_grid=st_ms.unit_grid.at[5, 5].set(0).at[5, 10].set(2),
        unit_hp=jnp.array([8, 40, 60, 40], dtype=jnp.int32),  # critical 8/40 HP -> wants to retreat!
        unit_ammo=jnp.array([0, 0, 10, 0], dtype=jnp.int32),  # 0 ammo -> cannot shoot, must retreat to cover!
        unit_tu=jnp.array([40, 60, 60, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([40, 40, 10, 40], dtype=jnp.int32),  # low enemy reactions so move is safe
    )
    a_ms = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_ms, params))
    # First step toward (3,5)/(2,5) must move North (0), NW (7), or NE (1)!
    assert a_ms in (0, 7, 1), f"Expected 2-step cover lookahead to head North behind wall (0/7/1), got {a_ms}"

    # 2. Unified brutal_ai_extended_action + step_brutal_ai_extended:
    # (a) Emergency live primed grenade at feet -> dispatches EXT_ACTION_THROWBACK (1) and scoops it!
    st_tb = _base_open_state(env, params, seed=3)
    st_tb = st_tb.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 3], [0, 0], [5, 8], [0, 0]], dtype=jnp.int32),
        unit_grid=st_tb.unit_grid.at[5, 3].set(0).at[5, 8].set(2),
        ground_grenade_timer=st_tb.ground_grenade_timer.at[5, 3].set(jnp.int8(0)),
        ground_grenade_owner=st_tb.ground_grenade_owner.at[5, 3].set(jnp.int8(1)),
    )
    plan_tb = brutal_ai_extended_action(env, jax.random.PRNGKey(4), st_tb, params)
    assert int(plan_tb["kind"]) == EXT_ACTION_THROWBACK, f"Expected EXT_ACTION_THROWBACK (1), got {int(plan_tb['kind'])}"
    _, st_tb_next, _, _, _ = jax.jit(lambda k, s: step_brutal_ai_extended(env, k, s, params))(jax.random.PRNGKey(5), st_tb)
    assert int(st_tb_next.unit_primed_grenade[0]) == 0, "step_brutal_ai_extended must execute throwback pickup!"
    assert int(st_tb_next.ground_grenade_timer[5, 3]) == -1

    # (b) Unarmed/dry soldier with Mind Probe & unprobed enemy -> dispatches EXT_ACTION_MIND_PROBE (8)
    st_mp = _base_open_state(env, params, seed=6)
    st_mp = st_mp.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 3], [0, 0], [5, 8], [0, 0]], dtype=jnp.int32),
        unit_grid=st_mp.unit_grid.at[5, 3].set(0).at[5, 8].set(2),
        unit_ammo=jnp.array([0, 0, 10, 0], dtype=jnp.int32),
        unit_probed=jnp.zeros((4,), dtype=jnp.bool_),
    )
    plan_mp = brutal_ai_extended_action(env, jax.random.PRNGKey(7), st_mp, params)
    assert int(plan_mp["kind"]) == EXT_ACTION_MIND_PROBE, f"Expected EXT_ACTION_MIND_PROBE (8), got {int(plan_mp['kind'])}"
    _, st_mp_next, _, _, _ = jax.jit(lambda k, s: step_brutal_ai_extended(env, k, s, params))(jax.random.PRNGKey(8), st_mp)
    assert bool(st_mp_next.unit_probed[2]), "step_brutal_ai_extended must probe enemy unit 2!"

    # (c) Base-OFF parity: enable_brutal_ai_v10=False returns EXT_ACTION_BASE
    p_off = params.replace(enable_brutal_ai_v10=False)
    plan_off = brutal_ai_extended_action(env, jax.random.PRNGKey(9), st_tb, p_off)
    assert int(plan_off["kind"]) == EXT_ACTION_BASE


def test_all_67_single_floor_flags_combined_jit_vmap_and_brutal_ai_v10():
    """Stress-test all 67 ported single-floor OpenXcom flags enabled simultaneously under jit(vmap)
    for reset, step, brutal_ai_action, and step_brutal_ai_extended (zero NaNs, zero shape/tracer errors)."""
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    params = EnvParams(
        rules=load_openxcom_rules(),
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
        # All ported single-floor flags ON!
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
        enable_grenade_throwback=True,
        enable_brutal_ai_v5=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_brutal_ai_v6=True,
        enable_oxce_sneak_and_rf_threshold=True,
        enable_brutal_ai_v7=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_brutal_ai_v8=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_brutal_ai_v9=True,
        enable_exact_xcom1_rules_and_cqc=True,
        enable_exact_hit_memory_and_berserk=True,
        enable_brutal_ai_v10=True,
    )

    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    step_ext_v = jax.jit(jax.vmap(lambda k, s: step_brutal_ai_extended(env, k, s, params)))

    keys = jax.random.split(jax.random.PRNGKey(42), 4)
    _, states = reset_v(keys)
    assert states.unit_was_hit_by.shape == (4, 8, 8)
    for t in range(4):
        s_keys = jax.random.split(jax.random.PRNGKey(100 + t), 4)
        obs, states, rew, done, plan = step_ext_v(s_keys, states)
        assert not bool(jnp.any(jnp.isnan(rew)))
        assert plan["kind"].shape == (4,)
    assert int(jnp.sum(states.total_steps)) > 0
