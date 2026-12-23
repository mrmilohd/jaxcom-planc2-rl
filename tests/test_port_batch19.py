"""Batch 19 unit & Brutal AI tests (OpenXcom exact X-COM 1 rules/CQC, hit memory/berserk)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.state import (
    EnvParams,
    TILE_OPEN,
    MODE_SNAP,
    MODE_AIMED,
)
from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_BLASTER_LAUNCHER,
    WEAPON_HWP_ROCKET,
    WEAPON_STUN_LAUNCHER,
    WEAPON_PLASMA_RIFLE,
    ARMOR_NONE,
    ARMOR_HWP,
    SPECIES_SOLDIER,
    SPECIES_MUTON,
    SPECIES_SILACOID,
    SPECIES_SECTOPOD,
    SPECIES_ETHEREAL,
    SPECIES_ZOMBIE,
    SPECIES_HWP,
    SPECIES_SECTOID,
)
from jaxcom.mechanics.combat import (
    get_weapon_mode_stats,
    get_effective_alien_strength,
    get_effective_alien_melee,
    resolve_melee_attack,
    resolve_fire_action,
)
from jaxcom.mechanics.explosives import resolve_smoke_grenade
from jaxcom.mechanics.equipment import compute_carried_weight
from jaxcom.mechanics.psionics import resolve_psi_attack, PSI_MODE_MC
from jaxcom.bots.brutal_ai import brutal_ai_action


def _clean_open_state(env: JaxComEnv, params: EnvParams, seed: int = 0):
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
        unit_firing=jnp.full((env.max_units,), 70, dtype=jnp.int32),
        unit_throwing=jnp.full((env.max_units,), 80, dtype=jnp.int32),
        unit_weapon_id=jnp.full((env.max_units,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((env.max_units,), 10, dtype=jnp.int32),
        unit_got_hit=jnp.zeros((env.max_units,), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )
    if st.unit_under_armor is not None:
        st = st.replace(unit_under_armor=jnp.zeros((env.max_units,), dtype=jnp.int32))
    return st


def test_exact_xcom1_rules_blaster_silacoid_cqc_stun_ko_carry_wake_and_brutal_ai():
    """Verify OpenXcom xcom1/items.rul, units.rul, difficulty.rul, MeleeAttackBState.cpp,
    TileEngine.cpp, SavedBattleGame.cpp, UnitTurnBState.cpp, BattlescapeGame.cpp & PsiAttackBState.cpp
    under enable_exact_xcom1_rules_and_cqc=True."""
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=load_openxcom_rules(),
        asymmetric_mode=True,
        enable_fire=True,
        enable_melee=True,
        enable_exact_melee=True,
        enable_exact_damage_types=True,
        enable_exact_aoe_weapons=True,
        enable_exact_unconscious=True,
        enable_unconscious_wakeup=True,
        enable_exact_fire_smoke=True,
        enable_exact_mind_control=True,
        enable_psionics=True,
        enable_carry_and_unload=True,
        enable_hwp_turret=True,
        enable_free_walk_turn=True,
        enable_exact_alien_ai_rules=True,
        difficulty_level=4,  # Superhuman: str +8%, melee +16%
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_exact_rf_triggers=True,
        enable_exact_spotting_memory=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_blaster_waypoints=True,
        enable_motion_scanner=True,
        enable_mind_probe_and_c4=True,
        enable_brutal_ai_v9=True,
        enable_exact_xcom1_rules_and_cqc=True,
    )

    # 1. Exact Blaster Launcher & Tank Rocket Launcher stats (xcom1/items.rul:814-815, 100)
    b_s_acc, b_s_tu, _ = get_weapon_mode_stats(params, jnp.int32(WEAPON_BLASTER_LAUNCHER), jnp.int32(MODE_SNAP))
    b_a_acc, b_a_tu, _ = get_weapon_mode_stats(params, jnp.int32(WEAPON_BLASTER_LAUNCHER), jnp.int32(MODE_AIMED))
    tr_a_acc, _, _ = get_weapon_mode_stats(params, jnp.int32(WEAPON_HWP_ROCKET), jnp.int32(MODE_AIMED))
    assert int(b_s_acc) == 0 and int(b_s_tu) == 0
    assert int(b_a_acc) == 120 and int(b_a_tu) == 66
    assert int(tr_a_acc) == 115

    # Exact units.rul species stats & intelligence
    assert list(map(int, params.rules.species_stats_exact[SPECIES_SECTOPOD])) == [62, 96, 90, 64, 60, 0, 110, 0, 100]
    assert list(map(int, params.rules.species_stats_exact[SPECIES_SILACOID])) == [40, 114, 80, 40, 0, 0, 100, 0, 80]
    assert list(map(int, params.rules.species_stats_exact[SPECIES_ETHEREAL])) == [68, 55, 96, 75, 74, 80, 80, 40, 50]
    assert list(map(int, params.rules.species_stats_exact[SPECIES_ZOMBIE])) == [40, 84, 110, 40, 0, 0, 110, 0, 80]
    assert int(params.rules.species_intelligence_exact[SPECIES_SECTOPOD]) == 4
    assert int(params.rules.species_intelligence_exact[SPECIES_ETHEREAL]) == 6
    assert int(params.rules.species_intelligence_exact[SPECIES_SECTOID]) == 3

    # 2. Difficulty scaling for alien strength (+2%/lvl) and melee (+4%/lvl) (xcom1/difficulty.rul:11,14)
    # Superhuman diff=4: Muton str=70 -> 70 + 70*8//100 = 75; melee=76 -> 76 + 76*16//100 = 88
    assert int(get_effective_alien_strength(jnp.int32(SPECIES_MUTON), jnp.int32(1), params)) == 75
    assert int(get_effective_alien_melee(jnp.int32(SPECIES_MUTON), jnp.int32(1), params)) == 88
    # Human soldier NOT scaled by alien difficulty
    assert int(get_effective_alien_strength(jnp.int32(SPECIES_SOLDIER), jnp.int32(0), params)) == 30

    # 3. Blaster Launcher Snap shot masked OFF; Aimed masked ON at 66% TU (60*66//100 = 39 TU)
    st = _clean_open_state(env, params)
    st = st.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 2], [0, 0], [5, 7], [0, 0]], dtype=jnp.int32),
        unit_grid=st.unit_grid.at[5, 2].set(0).at[5, 7].set(2),
        unit_weapon_id=jnp.array([WEAPON_BLASTER_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_tu=jnp.array([42, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    mask = env.get_action_mask(st, params)
    # Unit 0: Snap at enemy 0 = 11 + 0 = 11 (MUST be False); Aimed at enemy 0 = 11 + 2 = 13 (MUST be True since 42 >= 39!)
    assert not bool(mask[11]), "Blaster Launcher has tuSnap=0 -> Snap action must be illegal"
    assert bool(mask[13]), "Blaster Launcher Aimed at 66% TU (39 <= 42) must be legal"
    # Brutal AI with Blaster Launcher & 42 TU chooses Aimed shot (action 13), not Snap!
    ai_a = int(brutal_ai_action(env, jax.random.PRNGKey(0), st, params))
    assert ai_a == 13, f"Expected Brutal AI Blaster Aimed (13), got {ai_a}"

    # 4. Ranged-only alien (Muton) melee deals DT_STUN, NOT lethal HP damage (MeleeAttackBState.cpp:249-262)
    st_m = _clean_open_state(env, params, seed=7)
    st_m = st_m.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 5], [0, 0], [5, 6], [0, 0]], dtype=jnp.int32),
        unit_grid=st_m.unit_grid.at[5, 5].set(0).at[5, 6].set(2),
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_MUTON, SPECIES_SECTOID], dtype=jnp.int8),
        unit_hp=jnp.array([100, 40, 125, 30], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 40, 125, 30], dtype=jnp.int32),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        active_team=jnp.int32(1),
    )
    # Run multiple RNG seeds to guarantee a hit occurs
    got_stun_hit = False
    for k_i in range(10):
        s_out, _, _ = resolve_melee_attack(st_m.replace(rng=jax.random.PRNGKey(k_i + 100)), params, jnp.int32(2), jnp.int32(0), jnp.bool_(False))
        assert int(s_out.unit_hp[0]) == 100, "Ranged-only Muton gun-butt melee must NOT deal lethal HP damage!"
        if int(s_out.unit_stun[0]) > 0:
            got_stun_hit = True
    assert got_stun_hit, "Ranged-only Muton melee must deal DT_STUN damage"

    # 5. Silacoid melee ignites target tile (MeleeAttackBState.cpp:139-142)
    st_sil = st_m.replace(
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_SOLDIER, SPECIES_SILACOID, SPECIES_SECTOID], dtype=jnp.int8),
    )
    s_sil_out, _, _ = resolve_melee_attack(st_sil, params, jnp.int32(2), jnp.int32(0), jnp.bool_(False))
    assert int(s_sil_out.fire[5, 5]) >= 3, "Silacoid melee must ignite target tile!"

    # 6. Stun Bomb (DT_STUN) AOE adds stun to already-unconscious uncarried body (TileEngine.cpp:1314-1320)
    st_sb = _clean_open_state(env, params, seed=11)
    st_sb = st_sb.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_unconscious=jnp.array([False, True, False, False]),
        unit_pos=jnp.array([[5, 2], [5, 7], [5, 7], [0, 0]], dtype=jnp.int32),
        unit_grid=st_sb.unit_grid.at[5, 2].set(0).at[5, 7].set(2),
        unit_weapon_id=jnp.array([WEAPON_STUN_LAUNCHER, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_firing=jnp.array([120, 70, 70, 70], dtype=jnp.int32),
        unit_hp=jnp.array([40, 30, 40, 40], dtype=jnp.int32),
        unit_stun=jnp.array([0, 35, 0, 0], dtype=jnp.int32),
    )
    body_stun_increased = False
    for k_i in range(8):
        s_sb_out, _, _ = resolve_fire_action(st_sb.replace(rng=jax.random.PRNGKey(k_i + 20)), params, jnp.int32(0), jnp.int32(2), jnp.int32(MODE_AIMED), jnp.bool_(False))
        if int(s_sb_out.unit_stun[1]) > 35:
            body_stun_increased = True
            break
    assert body_stun_increased, "DT_STUN AOE must add stun to unconscious bodies on ground!"

    # 7. Smoke Grenade RNG(7, 15) density + throw facing (TileEngine.cpp:1363-1367)
    st_sm = _clean_open_state(env, params, seed=3)
    st_sm = st_sm.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 2], [0, 0], [5, 10], [0, 0]], dtype=jnp.int32),
        unit_facing=jnp.array([0, 0, 6, 0], dtype=jnp.int32),  # facing North (0)
        unit_smoke_grenades=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
    )
    s_sm_out = resolve_smoke_grenade(st_sm, params, jnp.int32(0), jnp.array([5, 6], dtype=jnp.int32))
    cloud = s_sm_out.smoke[4:7, 5:8]
    assert int(jnp.min(cloud)) >= 7 and int(jnp.max(cloud)) <= 15
    assert int(jnp.min(cloud)) < 15 or int(jnp.max(cloud)) > 7  # stochastic in [7, 15]
    assert int(s_sm_out.unit_facing[0]) == 2, "Throwing smoke East must turn thrower facing East (2)"

    # 8. Carried unconscious body wakes up onto adjacent open tile of carrier (SavedBattleGame.cpp:1531-1555)
    st_cw = _clean_open_state(env, params, seed=5)
    st_cw = st_cw.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_unconscious=jnp.array([False, True, False, False]),
        unit_pos=jnp.array([[4, 4], [4, 4], [10, 10], [0, 0]], dtype=jnp.int32),
        unit_grid=st_cw.unit_grid.at[4, 4].set(0).at[10, 10].set(2),
        unit_hp=jnp.array([40, 35, 40, 40], dtype=jnp.int32),
        unit_stun=jnp.array([0, 20, 0, 0], dtype=jnp.int32),  # stun < hp -> ready to wake on Team 0 turn!
        unit_carrying_body=jnp.array([1, -1, -1, -1], dtype=jnp.int8),
        unit_offhand_occupied=jnp.array([True, False, False, False], dtype=jnp.bool_),
        active_team=jnp.int32(1),  # Ending Team 1 turn starts Team 0 turn -> triggers wakeup!
    )
    _, st_cw_out, _, _, _ = env.step(jax.random.PRNGKey(5), st_cw, env.end_turn_action, params)
    assert bool(st_cw_out.unit_alive[1]), "Carried unconscious soldier with stun < hp must wake up!"
    assert not bool(st_cw_out.unit_unconscious[1])
    assert int(st_cw_out.unit_carrying_body[0]) == -1, "Carrier slot must clear when carried body wakes up!"
    assert not bool(st_cw_out.unit_offhand_occupied[0]), "Carrier offhand must clear when carried body wakes up!"
    cheb_w = int(jnp.max(jnp.abs(st_cw_out.unit_pos[1] - st_cw_out.unit_pos[0])))
    assert cheb_w == 1, f"Woken carried body must spawn adjacent to carrier, got cheb={cheb_w}"

    # 9. HWP standalone Turn rotates hull + turret together; walking carries turret by hull delta (UnitTurnBState.cpp:68)
    st_hwp = _clean_open_state(env, params, seed=9)
    st_hwp = st_hwp.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_species=jnp.array([SPECIES_HWP, SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int8),
        unit_armor_id=jnp.array([ARMOR_HWP, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_pos=jnp.array([[5, 5], [0, 0], [10, 10], [0, 0]], dtype=jnp.int32),
        unit_grid=st_hwp.unit_grid.at[5, 5].set(0).at[10, 10].set(2),
        unit_facing=jnp.array([0, 0, 6, 0], dtype=jnp.int32),
        unit_turret_facing=jnp.array([2, 0, 6, 0], dtype=jnp.int8),  # Turret offset +2 (East) relative to North hull!
    )
    # Turn Right (action 9): both hull (0->1) and turret (2->3) rotate +1!
    _, st_hwp1, _, _, _ = env.step(jax.random.PRNGKey(9), st_hwp, 9, params)
    assert int(st_hwp1.unit_facing[0]) == 1 and int(st_hwp1.unit_turret_facing[0]) == 3
    # Walk East (action 2): hull turns 1->2 (+1), so turret carries 3->4!
    _, st_hwp2, _, _, _ = env.step(jax.random.PRNGKey(10), st_hwp1, 2, params)
    assert int(st_hwp2.unit_facing[0]) == 2 and int(st_hwp2.unit_turret_facing[0]) == 4

    # 10. Exact RF Killer Reveal (BattlescapeGame.cpp:717-720): Team 0 reactor killing advancing alien reveals reactor!
    st_rf = _clean_open_state(env, params, seed=13)
    st_rf = st_rf.replace(
        unit_alive=jnp.array([True, False, True, True]),
        unit_pos=jnp.array([[5, 2], [0, 0], [5, 5], [10, 10]], dtype=jnp.int32),
        unit_grid=st_rf.unit_grid.at[5, 2].set(0).at[5, 5].set(2).at[10, 10].set(3),
        unit_facing=jnp.array([2, 0, 6, 6], dtype=jnp.int32),  # u0 facing East toward u2
        unit_reactions=jnp.array([95, 40, 10, 10], dtype=jnp.int32),
        unit_firing=jnp.array([120, 70, 50, 50], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_PLASMA_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_hp=jnp.array([50, 40, 5, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([50, 40, 5, 40], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        active_team=jnp.int32(1),  # Team 1 alien u2 walks West (action 6) -> gets RF-killed by u0 at (5,2)!
    )
    revealed_reactor = False
    for k_i in range(10):
        _, st_rf_out, _, _, _ = env.step(jax.random.PRNGKey(k_i + 50), st_rf, 6, params)
        if not bool(st_rf_out.unit_alive[2]):
            assert float(st_rf_out.last_seen_enemy[1, 5, 2]) == 1.0, "Team 0 RF killer at (5,2) must be revealed to Team 1!"
            revealed_reactor = True
            break
    assert revealed_reactor, "Team 0 reactor should kill 5-HP advancing alien via RF"

    # 11. Mind Control preserves kneeling (PsiAttackBState.cpp:193)
    st_mc = _clean_open_state(env, params, seed=17)
    st_mc = st_mc.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 2], [0, 0], [5, 7], [0, 0]], dtype=jnp.int32),
        unit_psi_skill=jnp.array([150, 0, 0, 0], dtype=jnp.int32),
        unit_psi_strength=jnp.array([80, 50, 10, 50], dtype=jnp.int32),
        unit_morale=jnp.array([100, 100, 10, 100], dtype=jnp.int32),
        unit_kneeling=jnp.array([False, False, True, False], dtype=jnp.bool_),
    )
    s_mc_out, _, mc_ok = resolve_psi_attack(st_mc, params, jnp.int32(0), jnp.int32(2), psi_mode=jnp.int32(PSI_MODE_MC))
    assert bool(mc_ok), "150 psi skill vs 10 psi strength should mind-control"
    assert bool(s_mc_out.unit_kneeling[2]), "Mind Control must preserve victim unit_kneeling=True!"

    # 12. Utility gear carried weight (xcom1/items.rul: Stun Rod=6, Psi Amp=10, Mind Probe=5, Motion Scanner=3 -> +24)
    st_wt = _clean_open_state(env, params, seed=19)
    st_wt = st_wt.replace(
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_spare_clips=jnp.zeros((4,), dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_flares=jnp.zeros((4,), dtype=jnp.int32),
        unit_prox_mines=jnp.zeros((4,), dtype=jnp.int32),
        unit_medikit=jnp.zeros((4,), dtype=jnp.int32),
        unit_psi_skill=jnp.array([50, 0, 0, 0], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
    )
    if st_wt.unit_c4_count is not None:
        st_wt = st_wt.replace(unit_c4_count=jnp.zeros((4,), dtype=jnp.int8))
    w_exact = compute_carried_weight(st_wt, params)
    # Unit 0 (soldier w/ psi_skill>0): Rifle(8) + StunRod(6) + PsiAmp(10) + MindProbe(5) + Scanner(3) = 32
    # Unit 1 (soldier w/ psi_skill=0): Rifle(8) + StunRod(6) + MindProbe(5) + Scanner(3) = 22
    # Unit 2 (alien): Rifle(8) only (no human utility gear)
    assert int(w_exact[0]) == 32, f"Expected 32, got {int(w_exact[0])}"
    assert int(w_exact[1]) == 22, f"Expected 22, got {int(w_exact[1])}"
    assert int(w_exact[2]) == 8, f"Expected 8, got {int(w_exact[2])}"


def test_exact_hit_memory_per_attacker_rf_berserk_scatter_oxce_score_and_brutal_ai():
    """Verify SupSuper TileEngine.cpp:923,1168, BattleUnit.cpp:1209, OXCE TileEngine.cpp:2535,2716
    & UnitPanicBState.cpp:64-121 under enable_exact_hit_memory_and_berserk=True."""
    from jaxcom.mechanics.reaction import check_reaction_fire

    env = JaxComEnv(height=12, width=12, units_per_team=2)
    params = EnvParams(
        rules=load_openxcom_rules(),
        asymmetric_mode=True,
        enable_morale=True,
        enable_panic_actions=True,
        enable_exact_morale_panic=True,
        enable_officer_morale_and_full_panic=True,
        enable_exact_accuracy=True,
        enable_exact_rf_triggers=True,
        enable_oxce_rf_overhaul=True,
        enable_free_fire=True,
        enable_free_walk_turn=True,
        enable_brutal_ai_v9=True,
        enable_exact_xcom1_rules_and_cqc=True,
        enable_exact_hit_memory_and_berserk=True,
    )

    # 1. Per-attacker aggressor hit memory (TileEngine.cpp:923):
    # u0 shoots u2 (facing South=4, away from both u0 North and u1 East); u2 remembers ONLY u0, NOT flanker u1!
    st = _clean_open_state(env, params, seed=21)
    st = st.replace(
        unit_alive=jnp.array([True, True, True, False]),
        unit_pos=jnp.array([[3, 5], [5, 8], [5, 5], [0, 0]], dtype=jnp.int32),
        unit_grid=st.unit_grid.at[3, 5].set(0).at[5, 8].set(1).at[5, 5].set(2),
        unit_facing=jnp.array([4, 6, 4, 0], dtype=jnp.int32),  # u2 faces South (4) — neither u0 (North) nor u1 (East) is in view cone!
        unit_hp=jnp.array([50, 50, 120, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([50, 50, 120, 40], dtype=jnp.int32),
        unit_reactions=jnp.array([20, 20, 95, 40], dtype=jnp.int32),
        unit_firing=jnp.array([120, 90, 90, 70], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    # u0 fires Aimed at u2 -> sets unit_was_hit_by[2, 0] = True (NOT [2, 1]!)
    st_hit = None
    for k_i in range(10):
        s_t, _, _ = resolve_fire_action(st.replace(rng=jax.random.PRNGKey(k_i + 1)), params, jnp.int32(0), jnp.int32(2), jnp.int32(MODE_AIMED), jnp.bool_(False))
        if bool(s_t.unit_was_hit_by[2, 0]):
            st_hit = s_t
            break
    assert st_hit is not None, "u0 should hit u2 and set unit_was_hit_by[2, 0]"
    assert bool(st_hit.unit_was_hit_by[2, 0]) and not bool(st_hit.unit_was_hit_by[2, 1])

    # Unseen flanker u1 triggers RF check behind u2 -> u2 MUST NOT react to u1!
    _, rd_flank, _ = check_reaction_fire(st_hit, params, jnp.int32(1), geom=env.geom)
    assert int(rd_flank) == 0, "u2 must NOT spin 180 deg to RF at flanker u1 who never hit u2!"
    s_rf1, _, _ = check_reaction_fire(st_hit, params, jnp.int32(1), geom=env.geom)
    assert int(s_rf1.stats.reaction_shots[1]) == 0

    # Actual attacker u0 triggers RF check behind u2 -> u2 DOES spin 180 deg and reaction-fires at u0!
    s_rf0, _, _ = check_reaction_fire(st_hit, params, jnp.int32(0), geom=env.geom)
    assert int(s_rf0.stats.reaction_shots[1]) >= 1, "u2 MUST spin 180 deg and RF at actual attacker u0!"

    # Brutal AI runs cleanly with per-attacker unit_was_hit_by awareness
    ai_a = int(brutal_ai_action(env, jax.random.PRNGKey(22), st_hit.replace(unit_tu=jnp.array([0, 60, 60, 60], dtype=jnp.int32)), params))
    assert ai_a != env.end_turn_action, "Unseen flanker u1 with 60 TU should act against u2 (not freeze from u0's hitState)"

    # End Team 0 turn -> starts Team 1 turn -> resets Team 1's unit_was_hit_by rows!
    _, st_t1, _, _, _ = env.step(jax.random.PRNGKey(23), st_hit, env.end_turn_action, params)
    assert not bool(st_t1.unit_was_hit_by[2, 0]), "Team 1 turn start must clear Team 1 unit_was_hit_by!"

    # 2. OXCE RF Overhaul removes +0.5 double-penalty (OXCE TileEngine.cpp:2535, 2716)
    st_ox = _clean_open_state(env, params, seed=31)
    st_ox = st_ox.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 2], [0, 0], [5, 6], [0, 0]], dtype=jnp.int32),
        unit_grid=st_ox.unit_grid.at[5, 2].set(0).at[5, 6].set(2),
        unit_facing=jnp.array([2, 0, 6, 0], dtype=jnp.int32),  # u2 faces West directly at u0
        unit_hp=jnp.array([200, 40, 100, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([200, 40, 100, 40], dtype=jnp.int32),
        unit_reactions=jnp.array([75, 40, 100, 40], dtype=jnp.int32),  # actor_score=75; u2: shot1@60TU(100>=75), shot2@45TU(75>=75)!
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
    )
    s_ox_exact, _, _ = check_reaction_fire(st_ox, params, jnp.int32(0), geom=env.geom)
    params_old_ox = params.replace(enable_exact_hit_memory_and_berserk=False)
    s_ox_old, _, _ = check_reaction_fire(st_ox.replace(unit_was_hit_by=None), params_old_ox, jnp.int32(0), geom=env.geom)
    assert int(s_ox_exact.stats.reaction_shots[1]) >= 2, f"Exact OXCE RF should fire 2 shots (75>=75), got {int(s_ox_exact.stats.reaction_shots[1])}"
    assert int(s_ox_old.stats.reaction_shots[1]) == 1, f"Legacy +0.5 double-penalty stopped at 1 shot, got {int(s_ox_old.stats.reaction_shots[1])}"

    # 3. Exact hit morale leader_mod (TileEngine.cpp:1168) & cumulative body-part wound morale (BattleUnit.cpp:1209)
    st_ml = _clean_open_state(env, params, seed=41)
    st_ml = st_ml.replace(
        unit_alive=jnp.array([True, True, True, False]),
        unit_pos=jnp.array([[5, 2], [2, 2], [5, 5], [0, 0]], dtype=jnp.int32),
        unit_grid=st_ml.unit_grid.at[5, 2].set(0).at[2, 2].set(1).at[5, 5].set(2),
        unit_hp=jnp.array([150, 40, 40, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([150, 40, 40, 40], dtype=jnp.int32),
        unit_bravery=jnp.array([10, 80, 80, 80], dtype=jnp.int32),  # bravery_factor=10 -> huge morale loss
        unit_morale=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_firing=jnp.array([70, 70, 140, 70], dtype=jnp.int32),
        unit_body_wounds=jnp.zeros((4, 6), dtype=jnp.int32).at[0, :].set(4),  # 4 pre-existing wounds on victim u0 only!
        unit_wounds=jnp.array([24, 0, 0, 0], dtype=jnp.int32),
        unit_rank=jnp.array([0, 5, 0, 0], dtype=jnp.int8),  # u1 is alive Commander (leader_mod=150)!
    )
    st_ml_no_cmdr = st_ml.replace(unit_rank=jnp.array([0, 0, 0, 0], dtype=jnp.int8))  # leader_mod=100
    saw_leader_diff = False
    for k_i in range(10):
        s_cmdr, _, _ = resolve_fire_action(st_ml.replace(rng=jax.random.PRNGKey(k_i + 70)), params, jnp.int32(2), jnp.int32(0), jnp.int32(MODE_AIMED), jnp.bool_(False))
        s_rook, _, _ = resolve_fire_action(st_ml_no_cmdr.replace(rng=jax.random.PRNGKey(k_i + 70)), params, jnp.int32(2), jnp.int32(0), jnp.int32(MODE_AIMED), jnp.bool_(False))
        if int(s_cmdr.unit_hp[0]) < 150:
            assert int(s_cmdr.unit_morale[0]) > int(s_rook.unit_morale[0]), "Commander leader_mod=150 must reduce hit morale loss!"
            saw_leader_diff = True
            break
    assert saw_leader_diff

    # 4. Exact Berserk: random tile scatter when NO enemy visible + triggers enemy RF (UnitPanicBState.cpp:64-121)
    st_bk = _clean_open_state(env, params, seed=55)
    st_bk = st_bk.replace(
        unit_alive=jnp.array([True, False, True, False]),
        unit_pos=jnp.array([[5, 2], [0, 0], [5, 7], [0, 0]], dtype=jnp.int32),
        unit_grid=st_bk.unit_grid.at[5, 2].set(0).at[5, 7].set(2),
        unit_facing=jnp.array([6, 0, 6, 0], dtype=jnp.int32),
        unit_hp=jnp.array([200, 40, 300, 40], dtype=jnp.int32),
        unit_max_hp=jnp.array([200, 40, 300, 40], dtype=jnp.int32),
        unit_visible=jnp.zeros((4, 12, 12), dtype=jnp.bool_),  # u0 sees NO enemies!
        unit_morale=jnp.array([0, 100, 100, 100], dtype=jnp.int32),  # 100% panic chance on Team 0 turn start!
        unit_bravery=jnp.array([10, 80, 80, 80], dtype=jnp.int32),
        unit_reactions=jnp.array([10, 40, 100, 40], dtype=jnp.int32),  # u2 watches u0 with 100 reactions!
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_ammo=jnp.array([20, 20, 20, 20], dtype=jnp.int32),
        active_team=jnp.int32(1),  # Ending Team 1 turn starts Team 0 turn -> u0 panics -> 34% Berserk!
    )
    step_jit = jax.jit(lambda k, s, a: env.step(k, s, a, params))
    saw_blind_berserk_and_rf = False
    for k_i in range(25):
        _, s_bk_out, _, _, _ = step_jit(jax.random.PRNGKey(k_i + 200), st_bk, env.end_turn_action)
        if int(s_bk_out.stats.berserk_shots[0]) > 0:
            assert int(s_bk_out.unit_ammo[0]) < 20, "Blind berserker with no visible enemies must still fire random-tile shots!"
            assert int(s_bk_out.stats.reaction_shots[1]) >= 1, "Berserk shots must trigger enemy check_reaction_fire!"
            saw_blind_berserk_and_rf = True
            break
    assert saw_blind_berserk_and_rf, "Should observe blind random-tile berserk triggering enemy RF across seeds"

