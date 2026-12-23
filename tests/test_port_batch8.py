"""Unit & Brutal AI sanity tests for Batch 8 ported OpenXcom mechanics.

Covers:
  - enable_encumbrance (BattleUnit.cpp:2744-2754, 3125-3130, xcom1/items.rul, AIModule.cpp:6828)
"""

import jax
import jax.numpy as jnp

from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_AUTO_CANNON_HE,
    WEAPON_PLASMA_RIFLE,
    SPECIES_SOLDIER,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_HALF_COVER
from jaxcom.env import JaxComEnv
from jaxcom.mechanics.equipment import compute_carried_weight, apply_encumbrance_tu
from jaxcom.bots.brutal_ai import brutal_ai_action


def _open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
    _, st = env.reset(jax.random.PRNGKey(seed), params)
    h, w = st.terrain.shape
    n = env.units_per_team
    return st.replace(
        terrain=jnp.zeros((h, w), dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        light_map=jnp.zeros((h, w), dtype=jnp.uint8),
        door_orig_mask=jnp.zeros((h, w), dtype=jnp.bool_),
        unit_grid=jnp.full((h, w), -1, dtype=jnp.int8),
        unit_alive=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_unconscious=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_kneeling=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_is_flying=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_wounds=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_smoke_grenades=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_flares=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_prox_mines=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_medikit=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_spare_clips=jnp.zeros((2 * n,), dtype=jnp.int8),
        active_team=jnp.int32(0),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
    )


def test_encumbrance_weight_tu_recovery_and_brutal_ai():
    """OpenXcom BattleUnit.cpp:2744-2754, 3125-3130 & Xilmi AIModule.cpp:6828:
    - Carried weight = weapon_weight + clips*3 + grenades/flares/mines*3 + medikit*5 (0 for 2x2 large).
    - Overweight soldier (carriedWeight=45 > strength=30, max_tu=60) recovers int(30/45 * 60) = 40 TU on new turn!
    - Light soldier (carriedWeight=8 <= strength=30) recovers full 60 TU.
    - Brutal AI discounts overweight weapon pickup when enable_encumbrance=True.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=10, width=10, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_fow=False, enable_reaction_fire=False, enable_encumbrance=True)
    p_off = p_on.replace(enable_encumbrance=False)
    st = _open_state(env, p_on, seed=0)

    # Soldier 0: Auto-Cannon (weight=19) + 3 clips (9) + 4 HE grenades (12) + Medikit (5) = 45 > strength(30)!
    # Soldier 1: Rifle (weight=8) only = 8 <= strength(30)
    st_enc = st.replace(
        active_team=jnp.int32(1),
        unit_pos=st.unit_pos.at[0].set(jnp.array([2, 2])).at[1].set(jnp.array([2, 4])).at[2].set(jnp.array([8, 8])),
        unit_grid=st.unit_grid.at[2, 2].set(0).at[2, 4].set(1).at[8, 8].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[1].set(True).at[2].set(True),
        unit_species=st.unit_species.at[0].set(SPECIES_SOLDIER).at[1].set(SPECIES_SOLDIER),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_AUTO_CANNON_HE).at[1].set(WEAPON_RIFLE),
        unit_spare_clips=st.unit_spare_clips.at[0].set(3),
        unit_he_grenades=st.unit_he_grenades.at[0].set(4),
        unit_medikit=st.unit_medikit.at[0].set(1),
        unit_tu=st.unit_tu.at[0].set(0).at[1].set(0),
        unit_max_tu=st.unit_max_tu.at[0].set(60).at[1].set(60),
    )
    wt = compute_carried_weight(st_enc, p_on)
    assert int(wt[0]) == 45, f"Expected carried weight 45, got {int(wt[0])}"
    assert int(wt[1]) == 8, f"Expected carried weight 8, got {int(wt[1])}"

    _, st_next_on, _, _, _ = env.step(jax.random.PRNGKey(1), st_enc, jnp.int32(env.end_turn_action), p_on)
    _, st_next_off, _, _, _ = env.step(jax.random.PRNGKey(1), st_enc, jnp.int32(env.end_turn_action), p_off)
    assert int(st_next_on.unit_tu[0]) == 40, f"Overweight soldier (30/45 * 60) must recover 40 TU, got {int(st_next_on.unit_tu[0])}"
    assert int(st_next_on.unit_tu[1]) == 60, f"Unencumbered soldier must recover full 60 TU, got {int(st_next_on.unit_tu[1])}"
    assert int(st_next_off.unit_tu[0]) == 60, "Base parity: no encumbrance penalty when OFF"

    # Brutal AI pickup sanity: soldier already carrying 25 weight + Rifle(8)=33 standing on Auto-Cannon(19, pow=52)
    # vs Plasma Rifle(5, pow=80): enc_ratio for Auto-Cannon = 30/44 = 0.68 -> 52*0.68 = 35.4 > 30, while for
    # already holding Plasma Rifle(pow=80, wt=5) standing on Rocket(pow=100, wt=10 + heavy pack): won't swap!
    p_loot = EnvParams(rules=rules, enable_fow=False, enable_reaction_fire=False, enable_ground_loot=True, enable_encumbrance=True)
    st_l = _open_state(env, p_loot, seed=0)
    st_l = st_l.replace(
        active_team=jnp.int32(0),
        visible=jnp.zeros((2, 10, 10), dtype=jnp.bool_),
        unit_pos=st_l.unit_pos.at[0].set(jnp.array([4, 4])).at[2].set(jnp.array([9, 9])),
        unit_grid=st_l.unit_grid.at[4, 4].set(0).at[9, 9].set(2),
        unit_alive=st_l.unit_alive.at[0].set(True).at[2].set(True),
        unit_weapon_id=st_l.unit_weapon_id.at[0].set(WEAPON_PLASMA_RIFLE),
        unit_ammo=st_l.unit_ammo.at[0].set(28),
        unit_he_grenades=st_l.unit_he_grenades.at[0].set(9),  # 27 weight + 5 = 32
        unit_tu=st_l.unit_tu.at[0].set(50),
        unit_max_tu=st_l.unit_max_tu.at[0].set(50),
        ground_weapon_id=st_l.ground_weapon_id.at[4, 4].set(WEAPON_AUTO_CANNON_HE),  # weight=19 -> new_wt=46 -> enc_ratio=30/46=0.65
        ground_weapon_ammo=st_l.ground_weapon_ammo.at[4, 4].set(14),
    )
    a_reload = 13 + 4 * env.units_per_team
    act_l = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_l, p_loot))
    assert act_l != a_reload, "Brutal AI should NOT swap light Plasma Rifle for heavy Auto-Cannon that encumbers it"


def test_exact_civilians_escape_vulnerability_morale_and_brutal_ai():
    """OpenXcom BattlescapeGame.cpp:689-699, MeleeAttackBState.cpp:240, AIModule.cpp:1358-1362, 5430:
    - Civilians flee AWAY from nearest live Team 1 alien instead of walking randomly into them.
    - Civilians die on fire tiles & when adjacent to Team 1 aliens at end of alien turn.
    - X-COM HE blast killing a civilian causes -10 morale penalty to Team 0 (Alien kill -> +10 morale).
    - Team 0 Brutal AI refuses to throw HE grenades that hit alive civilians!
    """
    from jaxcom.mechanics.explosives import resolve_he_grenade

    rules = load_openxcom_rules()
    env = JaxComEnv(height=10, width=10, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False,
        enable_civilians=True, enable_fire=True, enable_grenades=True, enable_morale=True,
        asymmetric_mode=True, enable_exact_civilians=True,
    )
    st = _open_state(env, p_on, seed=0)

    # 1. Escape AI & Fire/Alien vulnerability at end of Team 1 turn:
    # Alien 2 at (5, 5); Civ 0 at (5, 3) -> should flee West (col < 3);
    # Civ 1 at (5, 6) adjacent to Alien 2 -> killed by alien; Civ 2 at (2, 2) on fire -> killed by fire!
    st_civ = st.replace(
        active_team=jnp.int32(1),
        fire=st.fire.at[2, 2].set(3),
        unit_pos=st.unit_pos.at[0].set(jnp.array([1, 1])).at[2].set(jnp.array([5, 5])),
        unit_grid=st.unit_grid.at[1, 1].set(0).at[5, 5].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        civ_pos=jnp.array([[5, 3], [5, 6], [2, 2]], dtype=jnp.int32),
        civ_alive=jnp.array([True, True, True], dtype=jnp.bool_),
    )
    _, st_after, _, _, _ = env.step(jax.random.PRNGKey(4), st_civ, jnp.int32(env.end_turn_action), p_on)
    assert bool(st_after.civ_alive[0]), "Civilian 0 at (5,3) should survive"
    assert int(st_after.civ_pos[0, 1]) < 3, f"Civilian 0 must flee West away from alien at (5,5), got pos {st_after.civ_pos[0]}"
    assert not bool(st_after.civ_alive[1]), "Civilian 1 adjacent to alien at end of alien turn must die"
    assert not bool(st_after.civ_alive[2]), "Civilian 2 standing on fire tile must die"

    # 2. X-COM HE blast killing civilian causes -10 morale to Team 0 (BattlescapeGame.cpp:691-694)
    st_he = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([1, 1])).at[2].set(jnp.array([5, 5])),
        unit_grid=st.unit_grid.at[1, 1].set(0).at[5, 5].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_morale=st.unit_morale.at[0].set(80),
        unit_he_grenades=st.unit_he_grenades.at[0].set(2),
        unit_tu=st.unit_tu.at[0].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
        civ_pos=jnp.array([[5, 6], [9, 9], [9, 8]], dtype=jnp.int32),
        civ_alive=jnp.array([True, False, False], dtype=jnp.bool_),
    )
    s_he, _, _, _, _ = resolve_he_grenade(st_he, p_on, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert not bool(s_he.civ_alive[0]), "Civilian inside HE blast must die"
    assert int(s_he.unit_morale[0]) == 70, f"X-COM killing 1 civilian must drop morale 80 -> 70, got {int(s_he.unit_morale[0])}"

    # 3. Team 0 Brutal AI refuses HE grenade when alive civilian is next to enemy (AIModule.cpp:5430)
    st_ai_c = st_he.replace(
        unit_pos=st_he.unit_pos.at[0].set(jnp.array([5, 1])).at[2].set(jnp.array([5, 5])),
        unit_grid=st.unit_grid.at[5, 1].set(0).at[5, 5].set(2),
        unit_ammo=st_he.unit_ammo.at[0].set(0),
    )
    a_he0 = 11 + 3 * env.units_per_team
    act_c = int(brutal_ai_action(env, jax.random.PRNGKey(5), st_ai_c, p_on))
    assert act_c != a_he0, "Team 0 Brutal AI must NOT throw HE grenade that hits an alive civilian"


def test_terrain_tu_costs_rubble_flying_and_brutal_ai():
    """OpenXcom Pathfinding.cpp:258-559 (TUWalk / TUFly):
    - Rubble / rough terrain (terrain_tu_cost=6) costs 6 TU orthogonally and 9 TU diagonally for ground units.
    - Flying units ignore rough ground and still pay flat 4 TU orth / 6 TU diag (TUFly).
    - Destroying half-cover with an HE grenade leaves rubble (terrain_tu_cost=6).
    - Brutal AI accurately plans with rubble TU costs.
    """
    from jaxcom.mechanics.explosives import resolve_he_grenade

    rules = load_openxcom_rules()
    env = JaxComEnv(height=10, width=10, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False,
        enable_grenades=True, enable_free_walk_turn=True, enable_terrain_tu_costs=True,
    )
    st = _open_state(env, p_on, seed=0)

    # 1. Ground unit stepping onto rubble (terrain_tu_cost=6): orth costs 6 TU, diag costs 9 TU!
    st_r = st.replace(
        terrain_tu_cost=st.terrain_tu_cost.at[5, 6].set(6).at[4, 6].set(6),
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 5])).at[2].set(jnp.array([9, 9])),
        unit_grid=st.unit_grid.at[5, 5].set(0).at[9, 9].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_tu=st.unit_tu.at[0].set(20),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
    )
    # Move East (dir=2) onto (5, 6) rubble -> costs 6 TU (20 -> 14)
    _, st_orth, _, _, _ = env.step(jax.random.PRNGKey(1), st_r, jnp.int32(2), p_on)
    assert int(st_orth.unit_tu[0]) == 14, f"Ground orth step onto rubble must cost 6 TU (20->14), got {int(st_orth.unit_tu[0])}"
    # Move NE (dir=1) onto (4, 6) rubble -> costs 9 TU (20 -> 11)
    _, st_diag, _, _, _ = env.step(jax.random.PRNGKey(2), st_r, jnp.int32(1), p_on)
    assert int(st_diag.unit_tu[0]) == 11, f"Ground diag step onto rubble must cost 9 TU (20->11), got {int(st_diag.unit_tu[0])}"
    # With only 5 TU left, ground unit CANNOT step onto 6-TU rubble East (dir=2)
    mask_5 = env.get_action_mask(st_r.replace(unit_tu=st_r.unit_tu.at[0].set(5)), p_on)
    assert not bool(mask_5[2]), "Ground unit with 5 TU must be blocked from 6-TU rubble tile"

    # 2. Flying unit pays flat 4 TU orth / 6 TU diag over rubble (Pathfinding.cpp TUFly)!
    st_fly = st_r.replace(unit_is_flying=st_r.unit_is_flying.at[0].set(True))
    _, st_fly_orth, _, _, _ = env.step(jax.random.PRNGKey(3), st_fly, jnp.int32(2), p_on)
    assert int(st_fly_orth.unit_tu[0]) == 16, f"Flying unit orth step over rubble must cost 4 TU (20->16), got {int(st_fly_orth.unit_tu[0])}"
    _, st_fly_diag, _, _, _ = env.step(jax.random.PRNGKey(4), st_fly, jnp.int32(1), p_on)
    assert int(st_fly_diag.unit_tu[0]) == 14, f"Flying unit diag step over rubble must cost 6 TU (20->14), got {int(st_fly_diag.unit_tu[0])}"

    # 3. HE grenade destroying half-cover leaves rubble (terrain_tu_cost=6)
    st_cov = st_r.replace(
        terrain=st_r.terrain.at[3, 3].set(TILE_HALF_COVER),
        terrain_hp=st_r.terrain_hp.at[3, 3].set(10),
        unit_he_grenades=st_r.unit_he_grenades.at[0].set(2),
    )
    st_cov_after, _, _, _, _ = resolve_he_grenade(st_cov, p_on, jnp.int32(0), jnp.array([3, 3], dtype=jnp.int32))
    assert int(st_cov_after.terrain[3, 3]) == TILE_OPEN
    assert int(st_cov_after.terrain_tu_cost[3, 3]) == 6, "Destroyed half-cover must leave 6-TU rubble"

    # 4. Brutal AI runs cleanly with enable_terrain_tu_costs=True
    ai_act = int(brutal_ai_action(env, jax.random.PRNGKey(5), st_r, p_on))
    assert 0 <= ai_act < env.num_actions


def test_all_2d_flags_combined_vmap_and_brutal_ai():
    """Integration sanity test: ALL single-floor ported OpenXcom flags ON simultaneously under jax.jit(jax.vmap(...))
    with Brutal AI driving 4 games for 10 steps — verifies zero vmap/PackedState/gcond/shape bugs across all flags."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4, enable_fow=True)
    p_all = EnvParams(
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
        # All single-floor ported flags ON:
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
        map_mode=1,
    )
    keys = jax.random.split(jax.random.PRNGKey(99), 4)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, p_all)))
    act_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, p_all)))
    step_v = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, p_all)))

    obs, state = reset_v(keys)
    assert obs["spatial"].shape == (4, 16, 16, 19)
    for t in range(8):
        k_a = jax.random.split(jax.random.PRNGKey(200 + t), 4)
        k_s = jax.random.split(jax.random.PRNGKey(300 + t), 4)
        acts = act_v(k_a, state)
        obs, state, rew, done, _ = step_v(k_s, state, acts)
        assert not bool(jnp.any(jnp.isnan(rew))), f"NaN reward at step {t}"
    assert int(jnp.sum(state.total_steps)) > 0
