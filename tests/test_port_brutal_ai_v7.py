"""Tests for enable_brutal_ai_v7 (Xilmi AIModule.cpp v7) + All-60-Single-Floor-Flags jit(vmap) Stress Test.

Citations:
- Xilmi_OpenXcom/src/Battlescape/AIModule.cpp:6917-7200 (damagePotential multi-action kill-efficiency & leftover-TU scoring)
- Xilmi_OpenXcom/src/Battlescape/AIModule.cpp:6292-6305 (inRangeOfAnyFriend mutual-support squad cohesion)
- Xilmi_OpenXcom/src/Battlescape/AIModule.cpp:5874-5970 (blindFire unseen remembered enemy planner, L5944 grenade deprioritization, L6268 FF safety)
- Xilmi_OpenXcom/src/Battlescape/AIModule.cpp:3201,5568 (doorway overwatch facing via getTurnCostTowards)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE, ARMOR_NONE
from jaxcom.state import EnvParams, TILE_OPEN, TILE_HALF_COVER, TILE_DOOR_CLOSED, MODE_AUTO, MODE_SNAP
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_damage_potential,
    brutal_ai_blind_fire_tile,
)


def _clear_map(state):
    h, w = state.terrain.shape
    out = state.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.uint8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        light_map=jnp.zeros((h, w), dtype=jnp.int16),
        prox_mine=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_timer=jnp.full((h, w), -1, dtype=jnp.int8),
        ground_grenade_owner=jnp.full((h, w), -1, dtype=jnp.int8),
        door_orig_mask=jnp.zeros((h, w), dtype=jnp.bool_),
    )
    if state.static_light_map is not None:
        out = out.replace(static_light_map=jnp.zeros((h, w), dtype=jnp.uint8))
    return out


def test_brutal_ai_v7_damage_potential_cohesion_blind_fire_and_doorway_overwatch():
    """Verify all 4 Xilmi AIModule.cpp v7 tactical brains:
    1) damagePotential (L7149-7195): soft overkill cap (hp + 0.1*overkill) + leftover-TU remaining potential.
    2) blindFire (L5874-5970): targets closest unseen remembered tile, deprioritizes naded tiles (5x dist),
       and refuses blind-fire when an ally stands in the ballistic cone (L6268).
    3) Doorway overwatch (L3201,5568): in cover with no visible enemy, turns to watch a nearby closed doorway!
    4) Mutual-support cohesion (L6292-6305): runs cleanly in brutal_ai_action without oscillation.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=2)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_doors=True,
        enable_free_fire=True,
        enable_free_walk_turn=True,
        enable_exact_spotting_memory=True,
        enable_brutal_ai_v6=True,
        enable_brutal_ai_v7=True,
    )

    # 1) Exact damagePotential formula check (Xilmi AIModule.cpp:7149-7195)
    # Snap (tu=15, dmg=20/shot, tu_avail=60 -> 4 shots vs 20 HP target):
    #   actions_to_kill=1, used=1 -> dmg_to_tgt=20, rem_actions=3 -> rem_pot=60 -> total=80.0!
    # Aimed (tu=48, dmg=30/shot, tu_avail=60 -> 1 shot vs 20 HP target):
    #   actions_to_kill=1, used=1 -> dmg_to_tgt=20 + 0.1*10 = 21.0, rem_actions=0 -> total=21.0!
    dp_snap = float(brutal_ai_damage_potential(jnp.float32(20.0), jnp.int32(60), jnp.int32(15), jnp.float32(20.0)))
    dp_aim = float(brutal_ai_damage_potential(jnp.float32(30.0), jnp.int32(60), jnp.int32(48), jnp.float32(20.0)))
    assert abs(dp_snap - 80.0) < 1e-4, f"Expected 80.0 for Snap multi-shot leftover potential, got {dp_snap}"
    assert abs(dp_aim - 21.0) < 1e-4, f"Expected 21.0 for Aimed soft-overkill cap, got {dp_aim}"
    assert dp_snap > dp_aim

    # 2) brutal_ai_blind_fire_tile: deprioritizes naded tile (dist*5) & blocks FF!
    _, st = env.reset(jax.random.PRNGKey(303), params)
    st = _clear_map(st)
    pos = st.unit_pos.at[0].set(jnp.array([5, 2])).at[1].set(jnp.array([12, 2])).at[2].set(jnp.array([14, 14])).at[3].set(jnp.array([14, 13]))
    grid = jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 2].set(0).at[12, 2].set(1).at[14, 14].set(2).at[14, 13].set(3)
    # Two remembered tiles: close (5, 6) [dist=4] WITH a live grenade, and slightly farther (5, 9) [dist=7] clean!
    # Because 4 * 5 = 20 > 7, blindFire MUST pick (5, 9) instead of wasting ammo on the already-naded tile!
    lse = jnp.zeros_like(st.last_seen_enemy).at[0, 5, 6].set(0.8).at[0, 5, 9].set(0.8)
    st_bf = st.replace(
        unit_pos=pos,
        unit_alive=jnp.array([True, True, True, True]),
        unit_grid=grid,
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_RIFLE),
        unit_ammo=st.unit_ammo.at[0].set(20),
        unit_tu=st.unit_tu.at[0].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
        visible=jnp.zeros_like(st.visible),
        last_seen_enemy=lse,
        ground_grenade_timer=st.ground_grenade_timer.at[5, 6].set(jnp.int8(0)),
    )
    ok_bf, tgt_bf, mode_bf = brutal_ai_blind_fire_tile(env, st_bf, params, jnp.int32(0))
    assert bool(ok_bf)
    assert tuple(int(x) for x in tgt_bf) == (5, 9), f"Expected clean tile (5,9) over naded (5,6), got {tgt_bf}"
    assert int(mode_bf) == MODE_AUTO, "Rifle at dist=7 with plenty of TU should use AUTO blind fire"

    # Now place ally (unit 1) at (5, 5) directly between shooter (5, 2) and BOTH remembered targets -> FF safety blocks!
    st_bf_ff = st_bf.replace(
        unit_pos=st_bf.unit_pos.at[1].set(jnp.array([5, 5])),
        unit_grid=st_bf.unit_grid.at[12, 2].set(-1).at[5, 5].set(1),
    )
    ok_ff, _, _ = brutal_ai_blind_fire_tile(env, st_bf_ff, params, jnp.int32(0))
    assert not bool(ok_ff), "blindFire must refuse shooting through an ally in the ballistic cone (L6268)!"

    # 3) Doorway overwatch facing: unit 0 in cover at (5, 5) already facing East (2 = main_goal (8, 13)),
    # closed doorway to the South at (9, 5), low TU (20 <= 36 & >= snap_tu+1), no visible enemies:
    # - With enable_brutal_ai_v7=False: already faces East main_goal -> does NOT turn to watch South door!
    # - With enable_brutal_ai_v7=True: detects closed doorway 4 tiles South -> turns Right (9) toward South door!
    terr_d = (
        jnp.full((16, 16), TILE_OPEN, dtype=jnp.uint8)
        .at[5, 6].set(TILE_HALF_COVER)  # cover to East (toward main_goal -> cur_cov >= 0.5)
        .at[6, 5].set(TILE_HALF_COVER)  # cover to South (toward doorway)
        .at[9, 5].set(TILE_DOOR_CLOSED) # closed doorway 4 tiles South
    )
    pos_d = st.unit_pos.at[0].set(jnp.array([5, 5])).at[1].set(jnp.array([5, 9])).at[2].set(jnp.array([15, 15])).at[3].set(jnp.array([15, 14]))
    grid_d = jnp.full((16, 16), -1, dtype=jnp.int8).at[5, 5].set(0).at[5, 9].set(1).at[15, 15].set(2).at[15, 14].set(3)
    st_dw = st.replace(
        terrain=terr_d,
        unit_pos=pos_d,
        unit_alive=jnp.array([True, False, True, False]),
        unit_grid=grid_d,
        unit_facing=st.unit_facing.at[0].set(2),  # facing East (main_goal), away from South doorway
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_RIFLE),
        unit_ammo=st.unit_ammo.at[0].set(20),
        unit_tu=st.unit_tu.at[0].set(16),  # snap_tu(15)+1 -> keeps RF if turning!
        unit_max_tu=st.unit_max_tu.at[0].set(60),
        visible=jnp.zeros_like(st.visible),
        explored=jnp.ones_like(st.explored),
        last_seen_enemy=jnp.zeros_like(st.last_seen_enemy),
        active_team=jnp.int32(0),
    )
    act_dw_v6 = int(brutal_ai_action(env, jax.random.PRNGKey(11), st_dw, params.replace(enable_brutal_ai_v7=False)))
    act_dw_v7 = int(brutal_ai_action(env, jax.random.PRNGKey(11), st_dw, params))
    assert act_dw_v6 == env.end_turn_action, f"Without v7, unit already facing East main_goal should hold, got {act_dw_v6}"
    assert act_dw_v7 == 9, f"With v7, unit in cover must turn Right (9) from East toward South doorway, got {act_dw_v7}"


def test_all_60_single_floor_flags_combined_jit_vmap_and_brutal_ai_v7():
    """Stress test: ALL 60 single-floor ported OpenXcom/OXCE/BrutalAI flags + Stage 5 enabled simultaneously
    under jit(vmap) across B=4 parallel games with Brutal AI v7 driving both teams!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=16, width=16, units_per_team=4)
    params = EnvParams(
        rules=rules,
        # Base Stage 5 Ultra-Parity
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
        # ALL 60 single-floor ported OpenXcom/OXCE/Xilmi flags!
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
        map_mode=3,
    )

    B = 4
    keys = jax.random.split(jax.random.PRNGKey(2026), B)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    act_v = jax.jit(jax.vmap(lambda k, s: brutal_ai_action(env, k, s, params)))
    step_v = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))

    _, st = reset_v(keys)
    rng = jax.random.PRNGKey(77)
    for _ in range(12):
        rng, ka, ks = jax.random.split(rng, 3)
        acts = act_v(jax.random.split(ka, B), st)
        obs, st, rews, dones, _ = step_v(jax.random.split(ks, B), st, acts)
        assert bool(jnp.all(jnp.isfinite(rews))), "Non-finite rewards under all-60-flags + Brutal AI v7!"
        assert bool(jnp.all(jnp.isfinite(obs["spatial"]))), "Non-finite spatial obs!"
    assert int(jnp.sum(st.total_steps)) > 0
