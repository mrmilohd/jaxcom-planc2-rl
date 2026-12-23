"""Ported OpenXcom Psionics (Mind Control & Psi Panic) and Chryssalid Zombification/Hatching tests.

Cites OpenXcom C++ ground truth:
- Mind Control & Psi Panic: PsiAttackBState.cpp:131-218, BattleUnit.cpp:1657-1669,
  SavedBattleGame.cpp:906-909, BattlescapeGame.cpp:2056-2085, Xilmi AIModule.cpp:1884-1989, 4949-5065, 5442
- Chryssalid Zombification & Hatching: MeleeAttackBState.cpp:236-246, UnitDieBState.cpp:228-236, xcom1/units.rul
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.mechanics.psionics import resolve_psi_attack
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE
from jaxcom.state import EnvParams, TILE_OPEN


def _clean_state(env: JaxComEnv, params: EnvParams):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    pos = jnp.array([[5, 2], [1, 1], [5, 7], [5, 9]], dtype=jnp.int32)
    grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    vis_all = jnp.ones((2, h, w), dtype=jnp.bool_)
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        prox_mine=jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8),
        visible=vis_all,
        explored=vis_all,
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_hp=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_max_hp=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_firing=jnp.array([75, 75, 75, 75], dtype=jnp.int32),
        unit_bravery=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_morale=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_armor=jnp.full((4, 4), 5, dtype=jnp.int32),
        unit_weapon_id=jnp.full((4,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((4,), 20, dtype=jnp.int32),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_panicked=jnp.zeros((4,), dtype=jnp.bool_),
        unit_mind_controlled=jnp.zeros((4,), dtype=jnp.bool_),
        unit_grid=grid,
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )


def test_exact_mind_control_slot_mapping_duration_panic_and_brutal_ai():
    """OpenXcom PsiAttackBState.cpp:131-218, BattleUnit.cpp:1657-1669, SavedBattleGame.cpp:906-909:
    1. MC converts victim to caster's team and immediately restores full TUs (recoverTimeUnits).
    2. Dynamic slot mapping lets caster immediately command MC'd unit (move/shoot former allies!).
    3. MC persists across opponent's turn (opponent CANNOT control it, CAN shoot it), and reverts
       to orig_team at the start of caster's NEXT turn WITHOUT giving TUs back!
    4. Psi Panic deals exact (110 - bravery) morale loss without forcing instant panic.
    5. Alien psionics (asymmetric_mode, team 1) require no LOS.
    6. Brutal AI commands MC'd unit aggressively to shoot its former ally!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p = EnvParams(
        rules=rules,
        enable_psionics=True,
        enable_reaction_fire=False,
        asymmetric_mode=True,
        enable_exact_mind_control=True,
    )

    # 1. Guaranteed Mind Control: attacker 0 has psi_str=100, psi_skill=100 (att_str >= 200 - dist); victim 2 has psi_str=10, psi_skill=0 (def_mc = 40)
    # Give victim 2 only 5 TU beforehand -> MC must restore full max_tu=60!
    st = _clean_state(env, p).replace(
        unit_psi_skill=jnp.array([100, 0, 0, 0], dtype=jnp.int32),
        unit_psi_strength=jnp.array([100, 50, 10, 80], dtype=jnp.int32),
        unit_tu=jnp.array([60, 0, 5, 60], dtype=jnp.int32),  # unit 1 out of TU so slot opens cleanly
    )
    st_mc, panic_ok, mc_ok = resolve_psi_attack(st, p, jnp.int32(0), jnp.int32(2))
    assert int(mc_ok) == 1 and int(panic_ok) == 0
    assert int(st_mc.unit_team[2]) == 0 and bool(st_mc.unit_mind_controlled[2])
    assert int(st_mc.unit_tu[2]) == 60, "MC must immediately recover victim's TUs (PsiAttackBState.cpp:191)"
    assert int(st_mc.unit_morale[2]) == 100, "OpenXcom MC does not reduce morale"

    # 2. Dynamic slot mapping: Team 0 must now see unit 2 in its ally_ids AND have legal actions for it!
    ally_ids, enemy_ids = env._get_slot_maps(st_mc, p, jnp.int32(0))
    assert 2 in [int(x) for x in ally_ids], f"MC'd unit 2 must be in Team 0 ally_ids, got {ally_ids}"
    assert 2 not in [int(x) for x in enemy_ids], "MC'd unit 2 must NOT be in Team 0 enemy_ids"

    # Brutal AI on Team 0 should immediately command MC'd unit 2 (which is standing 2 tiles from former ally 3!) to shoot unit 3!
    # Give unit 0 0 TU so only MC'd unit 2 can act.
    st_mc_cmd = st_mc.replace(unit_tu=st_mc.unit_tu.at[0].set(0))
    act_mc = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_mc_cmd))
    assert act_mc != env.end_turn_action, "Team 0 Brutal AI must command MC'd unit 2 instead of ending turn!"
    mask_mc = env.get_action_mask(st_mc_cmd, p)
    assert bool(mask_mc[act_mc]), f"Action {act_mc} chosen for MC'd unit must be legal"
    # Execute the move/shot and verify unit 2 spent TU!
    _, st_after_cmd, _, _, _ = jax.jit(lambda k, s, a: env.step(k, s, a, p))(jax.random.PRNGKey(1), st_mc_cmd, jnp.int32(act_mc))
    assert int(st_after_cmd.unit_tu[2]) < 60, "Executing action for MC'd unit 2 must actually spend unit 2's TUs!"

    # 3. End Team 0's turn -> Team 1's turn starts: MC'd unit 2 MUST STAY on Team 0 during Team 1's turn!
    st_t1, _ = jax.jit(lambda s: env._apply_end_turn(s, p))(st_after_cmd)
    assert int(st_t1.active_team) == 1
    assert int(st_t1.unit_team[2]) == 0 and bool(st_t1.unit_mind_controlled[2]), (
        "MC'd unit must stay on controller's team during victim's turn (SavedBattleGame.cpp:906-909)"
    )
    a1, e1 = env._get_slot_maps(st_t1, p, jnp.int32(1))
    assert 2 in [int(x) for x in e1], "Team 1 must be able to target its own MC'd unit 2 as an enemy!"

    # End Team 1's turn -> Team 0's NEXT turn starts: NOW unit 2 reverts to orig_team=1 WITHOUT recovering TUs!
    tu_before_revert = int(st_t1.unit_tu[2])
    st_t2, _ = jax.jit(lambda s: env._apply_end_turn(s, p))(st_t1)
    assert int(st_t2.active_team) == 0
    assert int(st_t2.unit_team[2]) == 1 and not bool(st_t2.unit_mind_controlled[2]), (
        "MC'd unit must revert to orig_team at start of controller's next turn (BattleUnit.cpp:1657)"
    )
    assert int(st_t2.unit_tu[2]) == tu_before_revert, "Reverted MC unit must NOT recover TUs on revert turn (BattleUnit.cpp:1655)"

    # 4. Psi Panic exact formula: bravery=40 -> morale loss = 110 - 40 = 70 (100 -> 30), NOT forced panicked immediately!
    # Tune att_str so panic succeeds (def_panic = 60) but MC fails (def_mc = 80): psi_str=50, psi_skill=60 -> base=60, dist=5 -> 55 + RNG(0..55)
    # Pick deterministic key where roll is ~15 -> att_str ~ 70 in (60, 80)
    st_pan = _clean_state(env, p).replace(
        unit_psi_skill=jnp.array([60, 0, 0, 0], dtype=jnp.int32),
        unit_psi_strength=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_bravery=jnp.array([50, 50, 40, 50], dtype=jnp.int32),
    )
    found_panic = False
    for seed in range(30):
        sp_out, p_ok, m_ok = resolve_psi_attack(st_pan.replace(rng=jax.random.PRNGKey(seed)), p, jnp.int32(0), jnp.int32(2))
        if int(p_ok) == 1 and int(m_ok) == 0:
            found_panic = True
            assert int(sp_out.unit_morale[2]) == 30, f"Psi Panic must subtract 110-bravery=70 (100->30), got {int(sp_out.unit_morale[2])}"
            assert not bool(sp_out.unit_panicked[2]), "OpenXcom Psi Panic does not force immediate panic; checked at prepareNewTurn"
            break
    assert found_panic, "Should hit Psi Panic window across 30 seeds"

    # 5. Alien off-screen psi (AIModule.cpp:1884-1989): Team 1 Ethereal can cast psi even when visible[1] is all False!
    st_nols = _clean_state(env, p).replace(
        active_team=jnp.int32(1),
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        unit_psi_skill=jnp.array([0, 0, 60, 0], dtype=jnp.int32),
    )
    mask_t1 = env.get_action_mask(st_nols, p)
    psi_act_u0 = 17 + 4 * env.units_per_team
    assert bool(mask_t1[psi_act_u0]), "Alien psionics (team 1, asymmetric_mode) must work without LOS!"


def test_exact_chryssalid_zombification_hatching_and_brutal_ai():
    """OpenXcom MeleeAttackBState.cpp:236-246, UnitDieBState.cpp:228-236, BattlescapeGame.cpp:2056-2085, xcom1/units.rul & items.rul:
    1. Chryssalid melee costs 15 flat TU (not 30%=33 TU) and zombifies non-large soldier into Team 1 SPECIES_ZOMBIE (84 HP, armor 4, 40 TU).
    2. Zombified soldier cannot be controlled by Team 0, CAN be targeted/shot by Team 0, CAN be controlled by Team 1,
       and does NOT keep Team 0 alive in victory check!
    3. Killing a Zombie (via bullet OR HE grenade) unconditionally hatches a fresh live SPECIES_CHRYSSALID (96 HP, armor 34, 110 TU)!
    4. Brutal AI on Team 1 commands the Zombie; Brutal AI on Team 0 shoots the Zombie!
    """
    from jaxcom.mechanics.combat import resolve_melee_attack, resolve_single_bullet
    from jaxcom.mechanics.explosives import _detonate_he_at
    from jaxcom.rules import SPECIES_CHRYSSALID, SPECIES_ZOMBIE, ARMOR_CHRYSSALID, ARMOR_ZOMBIE

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p = EnvParams(
        rules=rules,
        enable_melee=True,
        enable_grenades=True,
        enable_reaction_fire=False,
        asymmetric_mode=True,
        enable_alien_roster=True,
        enable_exact_zombification=True,
    )

    # 1. Chryssalid (unit 2) at (5,3) adjacent to Soldier (unit 0) at (5,2) with 110 max_tu, 15 TU remaining!
    st = _clean_state(env, p).replace(
        active_team=jnp.int32(1),
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 3], [10, 10]], dtype=jnp.int32),
        unit_species=jnp.array([0, 0, SPECIES_CHRYSSALID, 1], dtype=jnp.int8),
        unit_tu=jnp.array([60, 60, 15, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 110, 60], dtype=jnp.int32),
        unit_armor=jnp.array([[4, 4, 4, 4], [4, 4, 4, 4], [34, 34, 34, 34], [4, 4, 4, 4]], dtype=jnp.int32),
        unit_grid=jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8).at[5, 2].set(0).at[1, 1].set(1).at[5, 3].set(2).at[10, 10].set(3),
    )
    # With 15 TU (15 < 30% of 110 = 33), Chryssalid melee MUST be legal under enable_exact_zombification=True!
    m1 = env.get_action_mask(st, p)
    melee_act = 14 + 4 * env.units_per_team
    assert bool(m1[melee_act]), "Chryssalid melee costs 15 flat TU (items.rul:1254) and must be legal at 15 TU!"

    # Execute zombification (try seeds until damage roll > armor=4)
    st_z = None
    for seed in range(10):
        s_try, dmg, _ = resolve_melee_attack(st.replace(rng=jax.random.PRNGKey(seed)), p, jnp.int32(2), jnp.int32(0), jnp.bool_(False))
        if int(dmg) > 0:
            st_z = s_try
            break
    assert st_z is not None
    assert int(st_z.unit_tu[2]) == 0, "Chryssalid melee must deduct exact 15 TU (15 -> 0)"
    assert int(st_z.unit_species[0]) == SPECIES_ZOMBIE
    assert int(st_z.unit_team[0]) == 1 and int(st_z.unit_orig_team[0]) == 1
    assert int(st_z.unit_hp[0]) == 84 and int(st_z.unit_armor_id[0]) == ARMOR_ZOMBIE and int(st_z.unit_tu[0]) == 40

    # 2. Team 1 CAN control the Zombie (unit 0 is in Team 1 ally_ids, and Brutal AI moves/uses it!)
    a1, e1 = env._get_slot_maps(st_z, p, jnp.int32(1))
    assert 0 in [int(x) for x in a1], f"Team 1 must control zombified slot 0, got ally_ids={a1}"
    act_zom = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_z))
    assert act_zom != env.end_turn_action, "Team 1 Brutal AI must actively command the Zombie!"

    # Team 0 CANNOT control unit 0, CAN target/shoot unit 0!
    st_t0 = st_z.replace(active_team=jnp.int32(0))
    a0, e0 = env._get_slot_maps(st_t0, p, jnp.int32(0))
    assert 0 in [int(x) for x in e0], f"Team 0 must be able to target zombified slot 0, got enemy_ids={e0}"
    act_t0 = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p))(jax.random.PRNGKey(0), st_t0))
    assert act_t0 != env.end_turn_action, "Team 0 Brutal AI must engage the Zombie!"

    # Victory check: if soldier 1 is also dead, only Zombie (unit 0, team 1) + aliens remain -> Team 1 wins!
    st_last = st_t0.replace(unit_alive=st_t0.unit_alive.at[1].set(False))
    _, st_done, _, done_flag, info = jax.jit(lambda k, s, a: env.step(k, s, a, p))(
        jax.random.PRNGKey(5), st_last, jnp.int32(env.end_turn_action)
    )
    assert bool(done_flag) and int(info["winner"]) == 1, "Zombified soldier must NOT keep Team 0 alive!"

    # 3. Bullet kill on Zombie unconditionally hatches a fresh live Chryssalid (UnitDieBState.cpp:228-236)!
    st_low_z = st_t0.replace(unit_hp=st_t0.unit_hp.at[0].set(1))
    st_hatch_b = None
    for seed in range(20):
        sb, db, _ = resolve_single_bullet(
            st_low_z.replace(rng=jax.random.PRNGKey(seed)), p,
            jnp.int32(1), jnp.int32(0), jnp.int32(120), jnp.int32(60), jnp.bool_(False), jnp.bool_(True),
        )
        if int(db) > 0:
            st_hatch_b = sb
            break
    assert st_hatch_b is not None
    assert bool(st_hatch_b.unit_alive[0]), "Killed Zombie must immediately hatch a LIVE Chryssalid!"
    assert int(st_hatch_b.unit_species[0]) == SPECIES_CHRYSSALID
    assert int(st_hatch_b.unit_hp[0]) == 96 and int(st_hatch_b.unit_armor_id[0]) == ARMOR_CHRYSSALID
    assert int(st_hatch_b.unit_tu[0]) == 110 and int(st_hatch_b.unit_grid[5, 2]) == 0

    # 4. HE grenade kill on Zombie ALSO hatches a Chryssalid (regardless of damage type)!
    st_hatch_he, _, _, _, _ = jax.jit(_detonate_he_at)(st_low_z, p, jnp.int32(0), jnp.array([5, 2], dtype=jnp.int32))
    assert bool(st_hatch_he.unit_alive[0]) and int(st_hatch_he.unit_species[0]) == SPECIES_CHRYSSALID, (
        "OpenXcom UnitDieBState.cpp:228-236: Zombie killed by HE grenade must ALSO hatch a Chryssalid!"
    )
