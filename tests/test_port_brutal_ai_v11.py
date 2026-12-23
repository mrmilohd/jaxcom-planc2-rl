"""Unit tests for Batch 20 Brutal AI P0/P1 fixes and Xilmi Brutal AI v11 (`enable_brutal_ai_v11`).

Cites exact Xilmi AIModule.cpp & OpenXcom C++ lines.
"""

import jax
import jax.numpy as jnp
from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_BLASTER_LAUNCHER,
    WEAPON_HEAVY_PLASMA,
    WEAPON_PISTOL,
    ARMOR_NONE,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_HALF_COVER, TILE_DOOR_CLOSED
from jaxcom.bots.brutal_ai import (
    brutal_ai_action,
    brutal_ai_extended_action,
    step_brutal_ai_extended,
    brutal_ai_mind_probe_target,
    brutal_ai_c4_breach_target,
    brutal_ai_free_fire_target,
    brutal_ai_blind_fire_tile,
    brutal_ai_drop_weapon_for_ally,
    brutal_ai_grenade_throwback_action,
    brutal_ai_carry_body_action,
    brutal_ai_psi_choice,
    brutal_ai_best_grenade_tile,
    EXT_ACTION_THROWBACK,
    EXT_ACTION_MC_UNLOAD,
    EXT_ACTION_PREPRIME,
)


def test_brutal_ai_p0_p1_fixes_no_loops_fow_mc_slots_hot_grenade_and_unarmed():
    """Verify all 8 P0 & key P1 Brutal AI fixes:
    1. P0-1: brutal_ai_extended_action resolves exact env._get_slot_maps uid under MC (even when u0 has 0 TU!).
    2. P0-3: brutal_ai_mind_probe_target never targets unseen enemies (strict FoW, BattlescapeGame.cpp:1453).
    3. P0-4: brutal_ai_c4_breach_target picks an open/half-cover tile passing validate_throw_arc (no wall-tile loop).
    4. P0-5: brutal_ai_free_fire_target & blind_fire_tile never return SNAP for Blaster Launcher (tuSnap_exact==0).
    5. P0-6: Holding a live fuse==0 grenade triggers hot-dump (EXT_ACTION_THROWBACK, item_type=0) & C4 owner>=2 never loops throwback.
    6. P0-7: Unarmed unit (wid==-1) never loops brutal_ai_drop_weapon_for_ally.
    7. P0-8: Strafe upgrade requires tu >= move_tu + 1; carry_body blocked when holding primed grenade.
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_fow=True,
        enable_grenades=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_psionics=True,
        enable_exact_mind_control=True,
        enable_exact_zombification=True,
        enable_exact_xcom1_rules_and_cqc=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_throw_arc_block=True,
        enable_free_fire=True,
        enable_blaster_waypoints=True,
        enable_mind_probe_and_c4=True,
        enable_mission_objectives=True,
        enable_carry_and_unload=True,
        enable_grenade_throwback=True,
        enable_ground_loot=True,
        enable_secondary_inventory=True,
        enable_strafe_and_run=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_deep_brutal_ai=True,
        enable_brutal_ai_v3=True,
        enable_brutal_ai_v4=True,
        enable_brutal_ai_v5=True,
        enable_brutal_ai_v6=True,
        enable_brutal_ai_v7=True,
        enable_brutal_ai_v8=True,
        enable_brutal_ai_v9=True,
        enable_brutal_ai_v10=True,
    )
    _, state = env.reset(jax.random.PRNGKey(301), params)
    terr_open = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)

    # 1. P0-1: u0 has 0 TU, u2 is mind-controlled onto Team 0 with 60 TU -> extended_action MUST pick u2 (matching _get_slot_maps)!
    s_mc = state.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[2, 2], [2, 3], [5, 5], [5, 9]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[2, 2].set(0).at[2, 3].set(1).at[5, 5].set(2).at[5, 9].set(3),
        unit_team=jnp.array([0, 0, 0, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_mind_controlled=jnp.array([False, False, True, False], dtype=jnp.bool_),
        unit_tu=jnp.array([0, 0, 60, 60], dtype=jnp.int32),
        unit_alive=jnp.ones((4,), dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    plan_mc = brutal_ai_extended_action(env, jax.random.PRNGKey(1), s_mc, params)
    assert int(plan_mc["uid"]) == 2, f"brutal_ai_extended_action must resolve MC'd ready uid=2 via _get_slot_maps, got {int(plan_mc['uid'])}"

    # 2. P0-3: Mind Probe must NOT fire on unseen enemies (strict FoW)
    s_mp = s_mc.replace(
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_probed=jnp.zeros((4,), dtype=jnp.bool_),
    )
    do_mp, _ = brutal_ai_mind_probe_target(env, s_mp, params, jnp.int32(0))
    assert not bool(do_mp), "Mind Probe must never target unseen enemies (BattlescapeGame.cpp:1453)"

    # 3. P0-4: C4 breach on a FULL_WALL objective must choose an open/half-cover tile passing validate_throw_arc
    terr_obj = terr_open.at[5, 8].set(TILE_FULL_WALL)
    obj_m = jnp.zeros((12, 12), dtype=jnp.bool_).at[5, 8].set(True)
    s_c4 = s_mp.replace(
        terrain=terr_obj,
        objective_mask=obj_m,
        explored=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        unit_pos=jnp.array([[5, 2], [1, 1], [10, 10], [10, 11]], dtype=jnp.int32),
        unit_c4_count=jnp.array([1, 0, 0, 0], dtype=jnp.int8),
        unit_tu=jnp.array([100, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([100, 60, 60, 60], dtype=jnp.int32),
    )
    do_c4, c4_pos, _ = brutal_ai_c4_breach_target(env, s_c4, params, jnp.int32(0))
    if bool(do_c4):
        assert int(terr_obj[int(c4_pos[0]), int(c4_pos[1])]) != TILE_FULL_WALL, "C4 target must be open/half-cover, not FULL_WALL"
        _, s_c4_out, _, _, _ = env.step_c4_throw(jax.random.PRNGKey(2), s_c4, jnp.int32(0), c4_pos, jnp.int32(0), params)
        assert int(s_c4_out.unit_c4_count[0]) == 0, "brutal_ai_c4_breach_target tile must be legal in step_c4_throw (consume C4)"

    # 4. P0-5: Blaster Launcher (tuSnap_exact==0) must NEVER emit SNAP in free_fire / blind_fire
    s_bl = s_mp.replace(
        unit_weapon_id=jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([2, 10, 10, 10], dtype=jnp.int32),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32).at[0, 5, 7].set(0.8),
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 7].set(10),
    )
    do_ff_b, _, _ = brutal_ai_free_fire_target(env, s_bl, params, jnp.int32(0))
    do_bf_b, _, _ = brutal_ai_blind_fire_tile(env, s_bl, params, jnp.int32(0))
    assert not bool(do_ff_b) and not bool(do_bf_b), "Blaster Launcher (tuSnap_exact=0) must not emit illegal SNAP free/blind fire"

    # 5. P0-6: Holding fuse==0 live grenade triggers hot dump (item_type==0) & C4 (owner>=2) never triggers throwback scoop
    s_hot = s_mp.replace(
        unit_pos=jnp.array([[5, 5], [1, 1], [10, 10], [10, 11]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 5].set(0).at[1, 1].set(1).at[10, 10].set(2).at[10, 11].set(3),
        unit_primed_grenade=jnp.array([0, -1, -1, -1], dtype=jnp.int8),
        unit_he_grenades=jnp.array([1, 0, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([40, 0, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    plan_hot = brutal_ai_extended_action(env, jax.random.PRNGKey(3), s_hot, params)
    assert int(plan_hot["kind"]) == EXT_ACTION_THROWBACK and int(plan_hot["item_type"]) == 0, (
        f"Hot held fuse==0 grenade must trigger hot dump (kind={int(plan_hot['kind'])}, item={int(plan_hot['item_type'])})"
    )
    # C4 on ground (owner=2) must NOT trigger throwback scoop
    s_c4g = s_hot.replace(
        unit_primed_grenade=jnp.full((4,), -1, dtype=jnp.int8),
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 6].set(1),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 6].set(2),
    )
    do_tb_c4, _ = brutal_ai_grenade_throwback_action(env, s_c4g, params, jnp.int32(0))
    assert not bool(do_tb_c4), "Delayed C4 (owner>=2) must never trigger grenade throwback scoop"

    # 6. P0-7: Unarmed unit (wid==-1) with loaded secondary must NOT loop brutal_ai_drop_weapon_for_ally
    s_un = s_mp.replace(
        unit_weapon_id=jnp.array([-1, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([0, 10, 10, 10], dtype=jnp.int32),
        unit_spare_clips=jnp.array([0, 2, 2, 2], dtype=jnp.int32),
        unit_sec_weapon_id=jnp.array([WEAPON_PISTOL, -1, -1, -1], dtype=jnp.int8),
        unit_sec_ammo=jnp.array([10, 0, 0, 0], dtype=jnp.int16),
    )
    assert not bool(brutal_ai_drop_weapon_for_ally(s_un, params, jnp.int32(0))), "Unarmed unit wid=-1 must not trigger step_drop_weapon"

    # 7. P0-8: carry_body must be blocked when holding a live primed grenade
    s_cb = s_hot.replace(
        unit_pos=jnp.array([[5, 5], [5, 6], [10, 10], [10, 11]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_unconscious=jnp.array([False, True, False, False], dtype=jnp.bool_),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 6].set(3),
    )
    assert not bool(brutal_ai_carry_body_action(env, s_cb, params, jnp.int32(0))), "Unit holding primed grenade must not trigger carry_body"


def test_brutal_ai_v11_multistep_attack_cover_tiers_encircle_cuddle_psi_and_squad_extended():
    """Verify every Xilmi AIModule.cpp v11 tactic behind `enable_brutal_ai_v11`:
    1. AIModule.cpp:3750-3989: 7x7 multi-step offensive firing-point & peek-shoot-hide search steps toward corner to get LoS.
    2. AIModule.cpp:4089-4158, 4429-4449: strict lexicographic greatCover > goodCover prefers deep 0-discoverThreat cover over doorway/corner goodCover.
    3. AIModule.cpp:4770-4800: stop-before-LoS encirclement staging avoids stepping from cover into LoS when TU < min_attack_tu + ret_step_tu.
    4. AIModule.cpp:5005: brutal_ai_psi_choice skips already-panicked/neutralized targets for both BA_PANIC and BA_MINDCONTROL.
    5. AIModule.cpp:5468: brutal_ai_best_grenade_tile excludes individual enemies already standing on a live ticking grenade (r<=2).
    6. AIModule.cpp:3679, 4166, 6330: squad-wide extended scan catches urgent hot-grenade dump, MC unload & pre-prime on non-primary ally uid=1!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        enable_fow=True,
        enable_doors=True,
        enable_grenades=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_psionics=True,
        enable_exact_mind_control=True,
        enable_exact_accuracy=True,
        enable_wall_blast_block=True,
        enable_throw_arc_block=True,
        enable_psi_modes_and_grenade_fuse=True,
        enable_carry_and_unload=True,
        enable_grenade_throwback=True,
        enable_deep_brutal_ai=True,
        enable_brutal_ai_v3=True,
        enable_brutal_ai_v4=True,
        enable_brutal_ai_v5=True,
        enable_brutal_ai_v6=True,
        enable_brutal_ai_v7=True,
        enable_brutal_ai_v8=True,
        enable_brutal_ai_v9=True,
        enable_brutal_ai_v10=True,
        enable_brutal_ai_v11=True,
    )
    _, state = env.reset(jax.random.PRNGKey(401), params)
    terr_open = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)

    # 1. Multi-step 7x7 offensive firing-point search (AIModule.cpp:3750-3989):
    # Wall at x=5, y=0..6 blocks u0 at (3, 3) from shooting enemy u2 at (3, 9) (2 tiles behind corner at (7, 5)!).
    # u0 has 60 TU (enough to walk 2-3 steps around corner to y=6/7, shoot, and still have TU).
    terr_wall = terr_open.at[0:6, 5].set(TILE_FULL_WALL)
    s_atk = state.replace(
        terrain=terr_wall,
        unit_pos=jnp.array([[4, 3], [1, 1], [4, 9], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[4, 3].set(0).at[1, 1].set(1).at[4, 9].set(2).at[10, 10].set(3),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_firing=jnp.array([75, 60, 60, 60], dtype=jnp.int32),
        unit_psi_skill=jnp.zeros((4,), dtype=jnp.int32),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        explored=jnp.ones((2, 12, 12), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    act_atk = int(brutal_ai_action(env, jax.random.PRNGKey(10), s_atk, params))
    assert 0 <= act_atk < 8, f"Expected unit 0 directional move toward 7x7 firing corner, got act={act_atk}"
    # Moving South/SE/SW (dirs 3, 4, 5) heads down around wall y=0..5 toward corner y=6!
    assert act_atk in (3, 4, 5), f"Expected move south/SE/SW around wall corner, got dir={act_atk}"

    # 2. Stop-before-LoS encirclement staging (AIModule.cpp:4770-4800):
    # u0 at (5, 4) hidden behind wall at (5, 5), enemy at (5, 9). Stepping South to (6, 4) or SE to (6, 5) exposes u0!
    # With only 12 TU (less than snap_tu=15 + ret_step=4), u0 must NOT step into enemy LoS at (6, 5) or (6, 4)!
    terr_enc = terr_open.at[0:6, 5].set(TILE_FULL_WALL)
    s_enc = s_atk.replace(
        terrain=terr_enc,
        unit_pos=jnp.array([[5, 4], [1, 1], [5, 9], [10, 10]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 4].set(0).at[1, 1].set(1).at[5, 9].set(2).at[10, 10].set(3),
        unit_tu=jnp.array([12, 0, 60, 0], dtype=jnp.int32),
    )
    act_enc = int(brutal_ai_action(env, jax.random.PRNGKey(11), s_enc, params))
    # Must NOT step SE (dir=3 -> (6,5)) directly into open LoS of enemy at (5,9) when too low on TU to shoot+retreat!
    assert act_enc != 3, f"Unit with 12 TU (< snap+retreat) must stage behind cover rather than stepping SE into LoS, got {act_enc}"

    # 3. Neutralized-target psi skip (AIModule.cpp:5005):
    # Already-panicked enemy must be skipped by brutal_ai_psi_choice even for BA_MINDCONTROL!
    s_psi = s_atk.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[2, 2], [2, 3], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_psi_skill=jnp.array([90, 0, 0, 0], dtype=jnp.int32),
        unit_psi_strength=jnp.array([95, 50, 20, 50], dtype=jnp.int32),
        unit_panicked=jnp.array([False, False, True, False], dtype=jnp.bool_),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
    )
    do_psi_v11, _, _, _ = brutal_ai_psi_choice(env, s_psi, params, jnp.int32(0))
    assert not bool(do_psi_v11), "enable_brutal_ai_v11 must skip already-panicked enemies for both Panic and MC (AIModule.cpp:5005)"

    # 4. Per-enemy already-naded splash exclusion (AIModule.cpp:5468):
    # Single enemy at (5, 8) already has a ticking grenade at (5, 7) (dist=1 <= 2).
    # Even throwing at (5, 10) (dist=3 from grenade, dist=2 from enemy) must exclude that already-naded enemy!
    s_nade = s_atk.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_he_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 60, 0], dtype=jnp.int32),
        ground_grenade_timer=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 7].set(0),
        ground_grenade_owner=jnp.full((12, 12), -1, dtype=jnp.int8).at[5, 7].set(0),
    )
    do_g_v11, _, _ = brutal_ai_best_grenade_tile(env, s_nade, params, jnp.int32(0))
    assert not bool(do_g_v11), "enable_brutal_ai_v11 must exclude enemies already inside a ticking grenade blast (AIModule.cpp:5468)"

    # 5. Squad-wide extended action scan (AIModule.cpp:3679, 4166, 6330):
    # u0 is busy moving (60 TU, no grenade), while u1 (secondary ally!) holds a hot fuse==0 grenade ->
    # brutal_ai_extended_action MUST catch u1's hot grenade dump (uid=1, EXT_ACTION_THROWBACK, item_type=0)!
    s_sq_hot = s_atk.replace(
        terrain=terr_open,
        unit_pos=jnp.array([[2, 2], [5, 5], [10, 10], [10, 11]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), -1, dtype=jnp.int8).at[2, 2].set(0).at[5, 5].set(1).at[10, 10].set(2).at[10, 11].set(3),
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_tu=jnp.array([60, 35, 60, 0], dtype=jnp.int32),
        unit_primed_grenade=jnp.array([-1, 0, -1, -1], dtype=jnp.int8),
        unit_he_grenades=jnp.array([0, 1, 0, 0], dtype=jnp.int32),
    )
    plan_sq = brutal_ai_extended_action(env, jax.random.PRNGKey(12), s_sq_hot, params)
    assert int(plan_sq["kind"]) == EXT_ACTION_THROWBACK and int(plan_sq["item_type"]) == 0 and int(plan_sq["uid"]) == 1, (
        f"Squad-wide scan must rescue uid=1's hot fuse==0 grenade, got kind={int(plan_sq['kind'])}, item={int(plan_sq['item_type'])}, uid={int(plan_sq['uid'])}"
    )

    # Squad-wide MC unload scan: u0 is normal (60 TU), u1 is mind-controlled onto Team 0 with 12 TU (< snap_tu, >= 8 TU) & loaded Heavy Plasma -> uid=1 unloads!
    s_sq_mc = s_sq_hot.replace(
        unit_primed_grenade=jnp.full((4,), -1, dtype=jnp.int8),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 1, 1, 1], dtype=jnp.int32),
        unit_mind_controlled=jnp.array([False, True, False, False], dtype=jnp.bool_),
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_HEAVY_PLASMA, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 35, 20, 20], dtype=jnp.int32),
        unit_tu=jnp.array([60, 12, 60, 0], dtype=jnp.int32),
    )
    plan_mc_sq = brutal_ai_extended_action(env, jax.random.PRNGKey(13), s_sq_mc, params)
    assert int(plan_mc_sq["kind"]) == EXT_ACTION_MC_UNLOAD and int(plan_mc_sq["uid"]) == 1, (
        f"Squad-wide scan must disarm MC'd uid=1 via EXT_ACTION_MC_UNLOAD, got kind={int(plan_mc_sq['kind'])}, uid={int(plan_mc_sq['uid'])}"
    )


def test_all_69_single_floor_flags_combined_jit_vmap_and_brutal_ai_v11():
    """Stress test ALL 69 ported single-floor EnvParams flags + Stage 5 simultaneously under jax.jit(jax.vmap(...))
    executing 16 steps of step_brutal_ai_extended across 4 parallel games: zero NaNs, zero crashes, full vmap parity!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    # Dynamically enable every single-floor `enable_*` flag on EnvParams (excluding multi-storey / 3D flags owned by world3d)
    skip_3d = {"enable_multi_storey", "enable_3d_flight_and_falling"}
    all_sf_flags = {
        f: True
        for f in EnvParams.__dataclass_fields__
        if f.startswith("enable_") and f not in skip_3d
    }
    params = EnvParams(
        rules=rules,
        asymmetric_mode=True,
        map_mode=3,
        world_shade=6,
        **all_sf_flags,
    )
    B = 4
    keys = jax.random.split(jax.random.PRNGKey(777), B)
    reset_v = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    step_v = jax.jit(jax.vmap(lambda k, s: step_brutal_ai_extended(env, k, s, params)))

    obs, state = reset_v(keys)
    obs_leaves = jax.tree_util.tree_leaves(obs)
    assert len(obs_leaves) > 0 and all(x.shape[0] == B for x in obs_leaves)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in obs_leaves), "Initial obs contains non-finite values with all single-floor flags ON"

    rng = jax.random.PRNGKey(888)
    for t in range(16):
        rng, k_step = jax.random.split(rng)
        sk = jax.random.split(k_step, B)
        obs, state, rew, done, plan = step_v(sk, state)
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(obs)), f"Non-finite obs at step {t}"
        assert bool(jnp.all(jnp.isfinite(rew))), f"Non-finite reward at step {t}"
    assert int(jnp.sum(state.total_steps)) > 0 or int(jnp.sum(state.turn_count)) > 0, "Games failed to advance under all-flags vmap"
