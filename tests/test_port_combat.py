"""Ported OpenXcom combat & gear mechanic unit tests (with OpenXcom C++ citations).

Covers:
- enable_under_armor: TileEngine.cpp:1305-1345, BattleUnit.cpp:1112-1115,1213, xcom1/armors.rul
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
    ARMOR_MUTON,
    ARMOR_SECTOPOD,
)
from jaxcom.state import EnvParams, TILE_OPEN
from jaxcom.mechanics.explosives import _detonate_he_at


def _clean_state(env: JaxComEnv, params: EnvParams):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    pos = jnp.array([[5, 5], [1, 1], [5, 7], [10, 10]], dtype=jnp.int32)
    grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        prox_mine=jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8),
        unit_pos=pos,
        unit_facing=jnp.array([2, 2, 6, 6], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_max_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_grid=grid,
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )


def test_explosion_side_under_armor_and_wear():
    """OpenXcom TileEngine.cpp:1327-1344 & BattleUnit.cpp:1112-1115,1213:
    Ground-zero HE blasts (|dy|<2 and |dx|<2) use SIDE_UNDER armor (not sideArmor),
    and wear down underArmor by (net_dmg // 10) + 1.
    """
    rules = load_openxcom_rules()
    assert int(rules.armor_under[ARMOR_NONE]) == 2
    assert int(rules.armor_under[ARMOR_POWER_SUIT]) == 60
    assert int(rules.armor_under[ARMOR_MUTON]) == 10
    assert int(rules.armor_under[ARMOR_SECTOPOD]) == 90

    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_grenades=True, enable_under_armor=True)
    p_off = EnvParams(rules=rules, enable_grenades=True, enable_under_armor=False)

    # Power Suit: sideArmor=80 (immune to 50-pow HE grenade, max roll=75), underArmor=60 (penetrated by rolls > 60!)
    # Even starker: give unit 2 sideArmor=100, underArmor=10, and detonate HE grenade (power=50, roll in [25, 75]) at (5,7).
    st_on = _clean_state(env, p_on).replace(
        unit_armor=jnp.full((4, 4), 100, dtype=jnp.int32),
        unit_under_armor=jnp.array([10, 10, 10, 10], dtype=jnp.int32),
    )
    st_off = _clean_state(env, p_off).replace(
        unit_armor=jnp.full((4, 4), 100, dtype=jnp.int32),
    )
    assert st_off.unit_under_armor is None, "Optional field must stay None when flag OFF"

    # Ground-zero blast at unit 2's tile (5, 7)
    s_on2, ed_on, _, _, _ = jax.jit(_detonate_he_at)(st_on, p_on, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32))
    s_off2, ed_off, _, _, _ = jax.jit(_detonate_he_at)(st_off, p_off, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32))
    assert int(ed_off) == 0, "Base mode used sideArmor=100 -> 0 damage from 50-power HE grenade"
    assert int(ed_on) > 0, "With enable_under_armor=True, ground-zero blast uses SIDE_UNDER=10 and deals damage!"
    expected_wear = (int(ed_on) // 10) + 1
    assert int(s_on2.unit_under_armor[2]) == max(0, 10 - expected_wear), "SIDE_UNDER armor must wear by (net_dmg//10)+1"

    # Lateral blast at (5, 9) [dx=2 -> NOT ground zero!]: unit 2 faces West (6), so blast from East hits REAR (armor=5)!
    st_lat = st_on.replace(
        unit_armor=jnp.array([[100, 100, 5, 100]] * 4, dtype=jnp.int32),  # REAR=5, all others=100
        unit_under_armor=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
    )
    s_lat2, ed_lat, _, _, _ = jax.jit(_detonate_he_at)(st_lat, p_on, jnp.int32(0), jnp.array([5, 9], dtype=jnp.int32))
    assert int(ed_lat) > 0, "Lateral blast (dx=2) from behind must hit REAR armor (5), not SIDE_UNDER (100) or side (100)"
    assert int(s_lat2.unit_armor[2, 2]) < 5, "REAR armor must degrade after lateral blast penetration"


def test_grenade_prime_plus_throw_tu():
    """OpenXcom BattleUnit.cpp:1333-1365 & ActionMenuState.cpp:75-79:
    HE, Smoke, and Proximity grenades cost BA_PRIME (50% TU) + BA_THROW (25% TU);
    Electro-Flares (BT_FLARE) do NOT require priming and still cost only 25% TU.
    """
    from jaxcom.mechanics.explosives import (
        resolve_he_grenade, resolve_smoke_grenade, resolve_electro_flare, resolve_proximity_mine_throw,
    )

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_grenades=True, enable_proximity_mines=True,
        world_shade=15, enable_grenade_prime_tu=True,
    )
    p_off = EnvParams(
        rules=rules, enable_grenades=True, enable_proximity_mines=True,
        world_shade=15, enable_grenade_prime_tu=False,
    )
    # max_tu = 60 -> BA_PRIME = floor(60*50/100) = 30, BA_THROW = floor(60*25/100) = 15, total = 45 TU
    # Test odd max_tu = 55 -> floor(55*50/100) = 27, floor(55*25/100) = 13, total = 40 TU (NOT floor(55*75/100)=41!)
    st = _clean_state(env, p_on).replace(
        unit_max_tu=jnp.array([55, 55, 55, 55], dtype=jnp.int32),
        unit_tu=jnp.array([39, 55, 55, 55], dtype=jnp.int32),
        unit_he_grenades=jnp.array([1, 1, 1, 1], dtype=jnp.int32),
        unit_smoke_grenades=jnp.array([1, 1, 1, 1], dtype=jnp.int32),
        unit_prox_mines=jnp.array([1, 1, 1, 1], dtype=jnp.int32),
        unit_flares=jnp.array([1, 1, 1, 1], dtype=jnp.int32),
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 7], [10, 10]], dtype=jnp.int32),
    )
    n = env.units_per_team
    he_act = 11 + 3 * n
    smoke_act = 11 + 4 * n
    flare_act = 12 + 4 * n
    prox_act = 16 + 4 * n

    # With 39 TU (< 27 + 13 = 40): HE/Smoke/Prox masked out, Flare (13 TU) allowed!
    m_39 = env.get_action_mask(st, p_on)
    assert not bool(m_39[he_act]), "39 TU < 40 TU (27 prime + 13 throw) must mask HE grenade"
    assert not bool(m_39[smoke_act]), "39 TU < 40 TU must mask Smoke grenade"
    assert not bool(m_39[prox_act]), "39 TU < 40 TU must mask Proximity mine"
    assert bool(m_39[flare_act]), "Electro-Flare (BT_FLARE) does not require priming -> 13 TU <= 39 TU allowed"

    # With 40 TU: HE/Smoke/Prox allowed, and executing deducts exact 40 TU (leaving 0); Flare deducts 13 TU (leaving 27)
    st_40 = st.replace(unit_tu=st.unit_tu.at[0].set(40))
    m_40 = env.get_action_mask(st_40, p_on)
    assert bool(m_40[he_act]) and bool(m_40[smoke_act]) and bool(m_40[prox_act])
    st_he, _, _, _, _ = resolve_he_grenade(st_40, p_on, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32))
    assert int(st_he.unit_tu[0]) == 0
    st_smk = resolve_smoke_grenade(st_40, p_on, jnp.int32(0), jnp.array([5, 2], dtype=jnp.int32))
    assert int(st_smk.unit_tu[0]) == 0
    st_prx = resolve_proximity_mine_throw(st_40, p_on, jnp.int32(0), jnp.array([5, 4], dtype=jnp.int32))
    assert int(st_prx.unit_tu[0]) == 0
    st_flr = resolve_electro_flare(st_40, p_on, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32))
    assert int(st_flr.unit_tu[0]) == 27

    # Flag OFF: base behavior charges only 13 TU (25%)
    st_he_off, _, _, _, _ = resolve_he_grenade(st_40, p_off, jnp.int32(0), jnp.array([5, 7], dtype=jnp.int32))
    assert int(st_he_off.unit_tu[0]) == 27


def test_exact_medikit_no_self_heal_and_separate_modes():
    """OpenXcom ActionMenuState.cpp:237-274, MedikitState.cpp:216-334, BattleUnit.cpp:2350-2394:
    - No self-heal (ActionMenuState.cpp:244).
    - Heal only restores HP when target has fatal wounds > 0 (-1 wound, +3 HP, NO stun/energy).
    - Stimulant restores -4 stun & +10 energy (NO wound/HP) and wakes unconscious unit with 0 TU.
    - Painkiller restores morale by (lostHP - moraleRestored), capped at 100, non-repeatable for same lostHP.
    """
    from jaxcom.mechanics.medikit import (
        MEDIKIT_MODE_HEAL, MEDIKIT_MODE_STIMULANT, MEDIKIT_MODE_PAINKILLER, apply_medikit_mode,
    )

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_medikit=True, enable_unconscious_wakeup=True,
        enable_reaction_fire=False, enable_exact_medikit=True,
    )
    p_off = EnvParams(
        rules=rules, enable_medikit=True, enable_unconscious_wakeup=True,
        enable_reaction_fire=False, enable_exact_medikit=False,
    )
    n = env.units_per_team
    med_act = 15 + 4 * n

    # 1. Self-heal blocked: unit 0 wounded at (5,5), ally 1 far away at (1,1)
    st_self = _clean_state(env, p_on).replace(
        unit_wounds=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_hp=jnp.array([20, 100, 100, 100], dtype=jnp.int32),
        unit_medikit=jnp.array([10, 10, 10, 10], dtype=jnp.int32),
        unit_medikit_charges=jnp.full((4, 3), 10, dtype=jnp.int32),
    )
    assert not bool(env.get_action_mask(st_self, p_on)[med_act]), "OpenXcom forbids medikit self-heal (ActionMenuState.cpp:244)"
    assert bool(env.get_action_mask(st_self.replace(unit_medikit_charges=None, unit_morale_restored=None), p_off)[med_act]), "Base mode allowed self-heal"

    # 2. Adjacent ally 1 at (5,6) injured (hp=70/100) but NO wounds, NO stun, full morale=100, full energy:
    # Heal must NOT be allowed (BattleUnit.cpp:2352: cannot heal HP without fatal wounds!)
    st_adj = st_self.replace(
        unit_pos=jnp.array([[5, 5], [5, 6], [10, 10], [10, 9]], dtype=jnp.int32),
        unit_hp=jnp.array([100, 70, 100, 100], dtype=jnp.int32),
        unit_wounds=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_stun=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        unit_energy=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_max_energy=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_morale=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
    )
    assert not bool(env.get_action_mask(st_adj, p_on)[med_act]), "Unwounded ally with full morale/energy/0 stun needs no medikit"
    s_no_heal = apply_medikit_mode(st_adj, p_on, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_HEAL))
    assert int(s_no_heal.unit_hp[1]) == 70, "Heal must NOT add HP when wounds == 0"

    # 3. Separate Heal mode: ally has 2 wounds, 12 stun, 30/50 energy, 70/100 HP -> Heal does ONLY (-1 wound, +3 HP)
    st_all = st_adj.replace(
        unit_wounds=jnp.array([0, 2, 0, 0], dtype=jnp.int32),
        unit_stun=jnp.array([0, 12, 0, 0], dtype=jnp.int32),
        unit_energy=jnp.array([50, 30, 50, 50], dtype=jnp.int32),
        unit_morale=jnp.array([100, 50, 100, 100], dtype=jnp.int32),
    )
    s_h = apply_medikit_mode(st_all, p_on, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_HEAL))
    assert int(s_h.unit_wounds[1]) == 1 and int(s_h.unit_hp[1]) == 73
    assert int(s_h.unit_stun[1]) == 12 and int(s_h.unit_energy[1]) == 30 and int(s_h.unit_morale[1]) == 50
    assert list(map(int, s_h.unit_medikit_charges[0])) == [9, 10, 10]

    # 4. Separate Stimulant mode: (-4 stun, +10 energy), NO wound/HP change; wakes unconscious unit with 0 TU!
    s_st = apply_medikit_mode(st_all, p_on, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_STIMULANT))
    assert int(s_st.unit_stun[1]) == 8 and int(s_st.unit_energy[1]) == 40
    assert int(s_st.unit_wounds[1]) == 2 and int(s_st.unit_hp[1]) == 70
    assert list(map(int, s_st.unit_medikit_charges[0])) == [10, 9, 10]

    st_unc = st_all.replace(
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_unconscious=jnp.array([False, True, False, False], dtype=jnp.bool_),
        unit_hp=jnp.array([100, 20, 100, 100], dtype=jnp.int32),
        unit_stun=jnp.array([0, 22, 0, 0], dtype=jnp.int32),  # 22 - 4 = 18 < 20 -> wakes up!
        unit_tu=jnp.array([60, 45, 60, 60], dtype=jnp.int32),
        unit_grid=st_all.unit_grid.at[5, 6].set(jnp.int8(-1)),
    )
    s_woke = apply_medikit_mode(st_unc, p_on, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_STIMULANT))
    assert bool(s_woke.unit_alive[1]) and not bool(s_woke.unit_unconscious[1])
    assert int(s_woke.unit_tu[1]) == 0, "Medikit wakeup must set revived unit's TUs to 0 (MedikitState.cpp:288)"

    # 5. Separate Painkiller mode: lostHP = 100 - 70 = 30 -> morale 50 + 30 = 80; second click adds 0!
    s_pk1 = apply_medikit_mode(st_all, p_on, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_PAINKILLER))
    assert int(s_pk1.unit_morale[1]) == 80 and int(s_pk1.unit_morale_restored[1]) == 30
    assert int(s_pk1.unit_hp[1]) == 70 and int(s_pk1.unit_wounds[1]) == 2
    s_pk2 = apply_medikit_mode(s_pk1, p_on, jnp.int32(0), jnp.int32(1), jnp.int32(MEDIKIT_MODE_PAINKILLER))
    assert int(s_pk2.unit_morale[1]) == 80, "Painkiller must NOT restore more morale than lostHP - moraleRestored"


def test_species_energy_recovery_from_units_rul():
    """OpenXcom BattleUnit.cpp:3138-3149 & xcom1/units.rul:
    Soldiers recover max_tu // 3; aliens/HWPs/zombies recover per-species energyRecovery:
    Sectoid=30, Muton/Chryssalid/Ethereal=40, HWP/Cyberdisc/Sectopod=50, Zombie=20.
    """
    from jaxcom.rules import (
        SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_MUTON, SPECIES_CHRYSSALID,
        SPECIES_ETHEREAL, SPECIES_HWP, SPECIES_CYBERDISC, SPECIES_SECTOPOD, SPECIES_ZOMBIE,
    )

    rules = load_openxcom_rules()
    assert list(map(int, rules.species_energy_rec[:9])) == [0, 30, 40, 40, 40, 50, 50, 50, 20]

    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_stamina=True, asymmetric_mode=True, enable_species_energy_rec=True)
    p_off = EnvParams(rules=rules, enable_stamina=True, asymmetric_mode=True, enable_species_energy_rec=False)

    # Team 1 has Muton (enRec=40) and Cyberdisc (enRec=50), starting at 10 energy; end Team 0's turn -> Team 1 recovers!
    st = _clean_state(env, p_on).replace(
        unit_species=jnp.array([SPECIES_SOLDIER, SPECIES_HWP, SPECIES_MUTON, SPECIES_CYBERDISC], dtype=jnp.int8),
        unit_energy=jnp.array([10, 10, 10, 10], dtype=jnp.int32),
        unit_max_energy=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_wounds=jnp.zeros((4,), dtype=jnp.int32),
        active_team=jnp.int32(0),
    )
    st_on, _ = jax.jit(lambda s: env._apply_end_turn(s, p_on))(st)
    st_off, _ = jax.jit(lambda s: env._apply_end_turn(s, p_off))(st)
    assert int(st_on.unit_energy[2]) == 50, f"Muton must recover +40 energy (10->50), got {int(st_on.unit_energy[2])}"
    assert int(st_on.unit_energy[3]) == 60, f"Cyberdisc must recover +50 energy (10->60), got {int(st_on.unit_energy[3])}"
    assert int(st_off.unit_energy[2]) == 40 and int(st_off.unit_energy[3]) == 40, "Base mode hardcoded +30 for all aliens"

    # End Team 1's turn -> Team 0 recovers: Soldier (max_tu=60 -> +20), HWP (+50)!
    st_on2, _ = jax.jit(lambda s: env._apply_end_turn(s, p_on))(st_on)
    assert int(st_on2.unit_energy[0]) == 30, "Soldier recovers max_tu//3 = 20 (10->30)"
    assert int(st_on2.unit_energy[1]) == 60, "HWP recovers +50 from units.rul (10->60)"


def test_exact_accuracy_body_wounds_two_handed_and_no_high_ground_bonus():
    """OpenXcom BattleUnit.cpp:1506-1571, 3132, 3148:
    - Accuracy wounds = HEAD + RARM (+ LARM if twoHanded); torso & leg wounds do NOT reduce accuracy.
    - Two-handed weapon with off-hand occupied suffers -20% (* 80 // 100) accuracy penalty; 1H pistol does not.
    - Leg wounds reduce TU recovery (-10%/wound); torso wounds reduce energy recovery (-10%*energy/wound).
    - No invented +10% high-ground firing accuracy bonus.
    """
    from jaxcom.mechanics.combat import get_firing_accuracy_exact, resolve_single_bullet
    from jaxcom.state import BODYPART_HEAD, BODYPART_TORSO, BODYPART_LEFTARM, BODYPART_RIGHTLEG
    from jaxcom.rules import WEAPON_RIFLE, WEAPON_PISTOL

    rules = load_openxcom_rules()
    assert bool(rules.weapon_two_handed[WEAPON_RIFLE]) and not bool(rules.weapon_two_handed[WEAPON_PISTOL])

    # 1. Body-part wound specificity: firing=100, mode_acc=100, full HP -> base=100
    w_leg_torso = jnp.array([0, 3, 0, 0, 2, 2], dtype=jnp.int32)  # 3 torso + 4 leg wounds
    acc_lt = int(get_firing_accuracy_exact(
        jnp.int32(100), jnp.int32(100), jnp.bool_(False), jnp.int32(40), jnp.int32(40),
        w_leg_torso, jnp.bool_(True), jnp.bool_(False),
    ))
    assert acc_lt == 100, f"Torso/leg wounds must NOT penalize accuracy, got {acc_lt}"

    # Left-arm wound (2): penalizes 2H rifle (-20% -> 80), does NOT penalize 1H right-hand pistol (100)!
    w_larm = jnp.array([0, 0, 0, 2, 0, 0], dtype=jnp.int32)
    acc_2h_la = int(get_firing_accuracy_exact(
        jnp.int32(100), jnp.int32(100), jnp.bool_(False), jnp.int32(40), jnp.int32(40),
        w_larm, jnp.bool_(True), jnp.bool_(False),
    ))
    acc_1h_la = int(get_firing_accuracy_exact(
        jnp.int32(100), jnp.int32(100), jnp.bool_(False), jnp.int32(40), jnp.int32(40),
        w_larm, jnp.bool_(False), jnp.bool_(False),
    ))
    assert acc_2h_la == 80, f"2H weapon must include left-arm wounds (100 -> 80), got {acc_2h_la}"
    assert acc_1h_la == 100, f"1H right-hand pistol must ignore left-arm wounds, got {acc_1h_la}"

    # 2. Two-handed off-hand penalty: * 80 // 100 on 2H, unaffected on 1H
    w_zero = jnp.zeros((6,), dtype=jnp.int32)
    acc_2h_off = int(get_firing_accuracy_exact(
        jnp.int32(100), jnp.int32(100), jnp.bool_(False), jnp.int32(40), jnp.int32(40),
        w_zero, jnp.bool_(True), jnp.bool_(True),
    ))
    acc_1h_off = int(get_firing_accuracy_exact(
        jnp.int32(100), jnp.int32(100), jnp.bool_(False), jnp.int32(40), jnp.int32(40),
        w_zero, jnp.bool_(False), jnp.bool_(True),
    ))
    assert acc_2h_off == 80 and acc_1h_off == 100

    # 3. Leg vs Torso vs Head wounds on TU & Energy recovery
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(rules=rules, enable_stamina=True, enable_exact_accuracy=True)
    bw = jnp.zeros((4, 6), dtype=jnp.int32)
    # Unit 2: 2 head wounds -> 0 leg pen (full 60 TU), 0 torso pen (full energy rec)!
    bw = bw.at[2, BODYPART_HEAD].set(2)
    # Unit 3: 3 right-leg wounds + 2 torso wounds -> TU = 60 - 30% = 42; energy pen = -(50*20)//100 = -10!
    bw = bw.at[3, BODYPART_RIGHTLEG].set(3).at[3, BODYPART_TORSO].set(2)
    st = _clean_state(env, p_on).replace(
        unit_body_wounds=bw,
        unit_wounds=jnp.sum(bw, axis=-1),
        unit_energy=jnp.array([50, 50, 50, 50], dtype=jnp.int32),
        unit_max_energy=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        active_team=jnp.int32(0),
    )
    st_next, _ = jax.jit(lambda s: env._apply_end_turn(s, p_on))(st)
    assert int(st_next.unit_tu[2]) == 60, "Head wounds must NOT reduce TU recovery"
    assert int(st_next.unit_tu[3]) == 42, f"3 leg wounds must reduce 60 TU by 30% -> 42, got {int(st_next.unit_tu[3])}"
    assert int(st_next.unit_energy[2]) == 70, "Head wounds must NOT reduce energy recovery (50 + 20 = 70)"
    assert int(st_next.unit_energy[3]) == 60, f"2 torso wounds reduce energy rec by 20% of 50 (-10): 50 + (20-10) = 60, got {int(st_next.unit_energy[3])}"

    # 4. No invented +10% high-ground accuracy bonus: compare hit rate on high ground vs flat with 200 keys
    p_elev_on = EnvParams(rules=rules, enable_elevation=True, enable_exact_accuracy=True)
    st_flat = _clean_state(env, p_elev_on).replace(
        unit_pos=jnp.array([[5, 1], [1, 1], [5, 10], [10, 10]], dtype=jnp.int32),
        unit_armor=jnp.zeros((4, 4), dtype=jnp.int32),
    )
    st_high = st_flat.replace(terrain_elev=st_flat.terrain_elev.at[5, 1].set(jnp.int8(2)))
    def _hit(k, s):
        s2, _, _ = resolve_single_bullet(s.replace(rng=k), p_elev_on, jnp.int32(0), jnp.int32(2), jnp.int32(60), jnp.int32(30), jnp.bool_(False), jnp.bool_(True))
        return s2.stats.shots_hit[0]
    ks = jax.random.split(jax.random.PRNGKey(7), 200)
    hits_flat = int(jnp.sum(jax.jit(jax.vmap(_hit, in_axes=(0, None)))(ks, st_flat)))
    hits_high = int(jnp.sum(jax.jit(jax.vmap(_hit, in_axes=(0, None)))(ks, st_high)))
    assert hits_flat == hits_high, f"OpenXcom has no +10% high-ground accuracy bonus: flat={hits_flat} vs high={hits_high}"


def test_exact_damage_types_armors_and_brutal_ai():
    """OpenXcom RuleItem.h:27, BattleUnit.cpp:1106-1108,1198, xcom1/armors.rul, xcom1/units.rul:
    - 10 damage types (incl. DT_MELEE=7, DT_ACID=8, DT_SMOKE=9) loaded with exact xcom1/armors.rul names.
    - Power/Flying Suits: DT_IN=0.0, DT_SMOKE=0.0, Flying Suit frontArmor=110.
    - Chryssalid armor=34 (not 17), Muton AP=0.6, Cyberdisc AP=0.8 & HE=0.6, Sectopod Laser=1.5 & Stun=1.0 & HP=96.
    - Brutal AI scores targets using exact damage-type multipliers (Xilmi AIModule.cpp:5301).
    """
    from jaxcom.rules import (
        DT_AP, DT_IN, DT_HE, DT_LASER, DT_STUN, DT_MELEE, DT_ACID, DT_SMOKE,
        ARMOR_FLYING_SUIT, ARMOR_CHRYSSALID, ARMOR_CYBERDISC, ARMOR_ZOMBIE,
        SPECIES_SECTOPOD, SPECIES_CHRYSSALID, WEAPON_RIFLE, WEAPON_LASER_RIFLE,
    )
    from jaxcom.mechanics.combat import get_damage_modifier, resolve_single_bullet
    from jaxcom.bots.brutal_ai import brutal_ai_action

    rules = load_openxcom_rules()
    assert rules.armor_dmg_mod_exact.shape[0] >= 12 and rules.armor_dmg_mod_exact.shape[1] == 10
    assert float(rules.armor_dmg_mod_exact[ARMOR_POWER_SUIT, DT_IN]) == 0.0
    assert float(rules.armor_dmg_mod_exact[ARMOR_POWER_SUIT, DT_SMOKE]) == 0.0
    assert float(rules.armor_dmg_mod_exact[ARMOR_FLYING_SUIT, DT_IN]) == 0.0
    assert int(rules.armor_sides_exact[ARMOR_FLYING_SUIT, 0]) == 110
    assert int(rules.armor_sides_exact[ARMOR_CHRYSSALID, 0]) == 34
    assert float(rules.armor_dmg_mod_exact[ARMOR_MUTON, DT_AP]) == pytest.approx(0.6)
    assert float(rules.armor_dmg_mod_exact[ARMOR_CYBERDISC, DT_AP]) == pytest.approx(0.8)
    assert float(rules.armor_dmg_mod_exact[ARMOR_CYBERDISC, DT_HE]) == pytest.approx(0.6)
    assert float(rules.armor_dmg_mod_exact[ARMOR_SECTOPOD, DT_LASER]) == pytest.approx(1.5)
    assert float(rules.armor_dmg_mod_exact[ARMOR_SECTOPOD, DT_STUN]) == pytest.approx(1.0)
    assert int(rules.species_hp_exact[SPECIES_SECTOPOD]) == 96
    assert float(rules.armor_dmg_mod_exact[ARMOR_NONE, DT_MELEE]) == pytest.approx(1.2)
    assert float(rules.armor_dmg_mod_exact[ARMOR_NONE, DT_ACID]) == pytest.approx(1.6)
    assert float(rules.armor_dmg_mod_exact[ARMOR_ZOMBIE, DT_SMOKE]) == 0.0

    # Verify spawn HP/armor and AP 0.6x resistance on Muton
    env = JaxComEnv(height=12, width=12, units_per_team=6, enable_fow=False)
    p_on = EnvParams(
        rules=rules, asymmetric_mode=True, enable_large_units=True, enable_alien_roster=True,
        enable_exact_damage_types=True,
    )
    _, st_sp = env.reset(jax.random.PRNGKey(3), p_on)
    # In N=6 alien roster: team 1 local_idx 1 = Chryssalid (slot 7), local_idx 4 = Sectopod (slot 10)
    assert int(st_sp.unit_species[7]) == SPECIES_CHRYSSALID
    assert int(st_sp.unit_armor[7, 0]) == 34
    assert int(st_sp.unit_species[10]) == SPECIES_SECTOPOD
    assert int(st_sp.unit_max_hp[10]) == 96

    # Verify AP rifle (power=30, max roll=60) vs Muton (AP mod 0.6 -> max 36; armor=20 -> max net=16)
    env2 = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_dt = EnvParams(rules=rules, enable_exact_damage_types=True, enable_reaction_fire=False)
    st_m = _clean_state(env2, p_dt).replace(
        unit_weapon_id=jnp.array([WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_MUTON, ARMOR_NONE], dtype=jnp.int8),
        unit_armor=jnp.array([[12, 8, 5, 8], [12, 8, 5, 8], [20, 20, 20, 20], [20, 20, 20, 20]], dtype=jnp.int32),
    )
    # Shoot Muton (2) vs same-armor unresisted human (3) across 40 keys -> Muton takes strictly less damage!
    def _dmg(k, tid):
        _, d, _ = resolve_single_bullet(st_m.replace(rng=k), p_dt, jnp.int32(0), jnp.int32(tid), jnp.int32(120), jnp.int32(30), jnp.bool_(False), jnp.bool_(True))
        return d
    ks = jax.random.split(jax.random.PRNGKey(42), 40)
    d_mut = int(jnp.sum(jax.jit(jax.vmap(_dmg, in_axes=(0, None)))(ks, 2)))
    d_hum = int(jnp.sum(jax.jit(jax.vmap(_dmg, in_axes=(0, None)))(ks, 3)))
    assert d_mut < d_hum, f"Muton 0.6x AP mod must reduce Rifle damage vs identical 20 armor: muton={d_mut} vs human={d_hum}"

    # Brutal AI check: Laser Rifle shooter facing Sectopod (1.5x Laser, 100 armor) vs identical-armor Tank (1.0x Laser)
    # chooses Sectopod because exact damage modifier boosts expected damage!
    st_ai = _clean_state(env2, p_dt).replace(
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 7], [5, 7]], dtype=jnp.int32).at[3].set(jnp.array([4, 7])),
        unit_alive=jnp.array([True, False, True, True], dtype=jnp.bool_),
        unit_weapon_id=jnp.full((4,), WEAPON_LASER_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((4,), 20, dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_SECTOPOD, ARMOR_POWER_SUIT], dtype=jnp.int8),
        unit_armor=jnp.full((4, 4), 70, dtype=jnp.int32),
        unit_hp=jnp.array([40, 0, 96, 96], dtype=jnp.int32),
        unit_max_hp=jnp.array([40, 40, 96, 96], dtype=jnp.int32),
        unit_firing=jnp.full((4,), 80, dtype=jnp.int32),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
    )
    act = int(jax.jit(lambda k, s: brutal_ai_action(env2, k, s, p_dt))(jax.random.PRNGKey(0), st_ai))
    # Shots at enemy 0 (Sectopod, local_e=0) are 11+0, 11+2, 11+4 (even offsets from 11) or kneel (10)
    assert act in (10, 11, 13, 15), f"Laser shooter should prioritize 1.5x Laser-weak Sectopod (local_e=0), got act={act}"


def test_exact_fire_smoke_immunity_spread_extinguish_and_brutal_ai():
    """OpenXcom Tile.cpp:813-858, SavedBattleGame.cpp:1380-1508, TileEngine.cpp:1361-1368, BattleUnit.cpp:1106-1215:
    - Fire ignores armor (uses DT_IN modifier only): Power Suit (DT_IN=0.0) takes 0 fire damage & 0 ignition,
      while high-armor unit with DT_IN=1.0 still takes full unreduced burn damage (5..10).
    - Smoke suffocation checks DT_SMOKE > 0.0 and deals exact (smoke // 4) + 1 stun:
      Power Suit & Sectoid (DT_SMOKE=0.0) take 0 stun; unarmored human takes exact (12 // 4) + 1 = 4 stun.
    - Smoke grenade extinguishes fire on covered tiles.
    - Smoke decays -1 per full round (not -2 every half-turn) and spreads to adjacent open tiles;
      fire tiles do NOT set LOS-blocking smoke=8 on themselves.
    - Brutal AI scales fire fear by DT_IN so fire-immune Power Suit can advance through flames.
    """
    from jaxcom.rules import ARMOR_SECTOID
    from jaxcom.mechanics.explosives import resolve_smoke_grenade
    from jaxcom.bots.brutal_ai import brutal_ai_action

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fire=True, enable_unit_ignition=True, enable_grenades=True,
        enable_exact_fire_smoke=True, enable_reaction_fire=False,
    )

    # 1. Fire armor bypass & Power Suit immunity (Tile.cpp:834):
    # Team 1 units 2 (Power Suit, DT_IN=0.0) and 3 (NONE armor hacked to front=100, DT_IN=1.0) stand on fire tiles.
    st = _clean_state(env, p_on).replace(
        unit_pos=jnp.array([[1, 1], [1, 2], [5, 5], [5, 8]], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_NONE, ARMOR_NONE, ARMOR_POWER_SUIT, ARMOR_NONE], dtype=jnp.int8),
        unit_armor=jnp.full((4, 4), 100, dtype=jnp.int32),
        unit_hp=jnp.array([100, 100, 100, 100], dtype=jnp.int32),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 5].set(3).at[5, 8].set(3),
        active_team=jnp.int32(0),
    )
    st_t1, _ = jax.jit(lambda s: env._apply_end_turn(s, p_on))(st)
    assert int(st_t1.unit_hp[2]) == 100, "Power Suit (DT_IN=0.0) must take 0 fire damage!"
    assert int(st_t1.unit_fire_turns[2]) == 0, "Power Suit (DT_IN=0.0) must NEVER ignite!"
    assert int(st_t1.unit_hp[3]) <= 95, f"Fire ignores armor (100): expected <= 95 HP (5..10 dmg), got {int(st_t1.unit_hp[3])}"

    # 2. Smoke suffocation immunity & exact (smoke // 4) + 1 (Tile.cpp:852-854):
    # Team 1 units 2 (Sectoid, DT_SMOKE=0.0) and 3 (NONE, DT_SMOKE=1.0) stand in smoke=12 (no fire)
    st_smk = _clean_state(env, p_on).replace(
        unit_pos=jnp.array([[1, 1], [1, 2], [5, 5], [5, 8]], dtype=jnp.int32),
        unit_armor_id=jnp.array([ARMOR_POWER_SUIT, ARMOR_NONE, ARMOR_SECTOID, ARMOR_NONE], dtype=jnp.int8),
        unit_stun=jnp.zeros((4,), dtype=jnp.int32),
        smoke=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 5].set(12).at[5, 8].set(12),
        active_team=jnp.int32(0),
    )
    st_smk_t1, _ = jax.jit(lambda s: env._apply_end_turn(s, p_on))(st_smk)
    assert int(st_smk_t1.unit_stun[2]) == 0, "Sectoid (DT_SMOKE=0.0) must be immune to smoke suffocation!"
    assert int(st_smk_t1.unit_stun[3]) == 4, f"Unarmored human in smoke=12 must take (12//4)+1 = 4 stun, got {int(st_smk_t1.unit_stun[3])}"
    # Smoke did NOT tick on half-turn (next_team=1); still 12!
    assert int(st_smk_t1.smoke[5, 5]) == 12, "Smoke must tick once per full round (not half-turn)"

    # End Team 1's turn -> next_team=0 (new round): smoke decays -1 (12 -> 11) and spreads to (5,6)!
    st_smk_t2, _ = jax.jit(lambda s: env._apply_end_turn(s, p_on))(st_smk_t1)
    assert int(st_smk_t2.smoke[5, 5]) == 11, f"Smoke should decay -1/round (12->11), got {int(st_smk_t2.smoke[5, 5])}"
    assert int(st_smk_t2.smoke[5, 6]) > 0, "Smoke must spread to adjacent open tile on new round"

    # 3. Smoke grenade extinguishes fire (TileEngine.cpp:1361-1368)
    st_ext = st.replace(unit_smoke_grenades=jnp.array([1, 0, 0, 0], dtype=jnp.int32))
    st_ext2 = resolve_smoke_grenade(st_ext, p_on, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert int(st_ext2.fire[5, 5]) == 0, "Smoke grenade cloud must extinguish fire!"

    # 4. Fire tile does NOT overwrite itself with LOS-blocking smoke=8 on new round
    st_flos = st.replace(active_team=jnp.int32(1))
    st_flos2, _ = jax.jit(lambda s: env._apply_end_turn(s, p_on))(st_flos)
    assert int(st_flos2.fire[5, 5]) == 2 and int(st_flos2.smoke[5, 5]) == 0, "Burning tile must keep smoke=0 (not LOS-blocking 8)"

    # 5. Brutal AI: Power Suit soldier (DT_IN=0.0) advances East through flames toward enemy,
    #    whereas unarmored soldier (DT_IN=1.0) avoids stepping into the flames!
    #    Place wall at (5,6) so unit at (5,2) is hidden (cur_spotters=0) and advancing toward (5,10).
    terr_f = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 6].set(jnp.uint8(2))
    st_bai = _clean_state(env, p_on).replace(
        terrain=terr_f,
        unit_pos=jnp.array([[5, 2], [1, 1], [5, 10], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        unit_armor_id=jnp.array([ARMOR_POWER_SUIT, ARMOR_NONE, ARMOR_NONE, ARMOR_NONE], dtype=jnp.int8),
        unit_ammo=jnp.array([0, 0, 20, 20], dtype=jnp.int32),  # force movement rather than shooting
        unit_he_grenades=jnp.zeros((4,), dtype=jnp.int32),
        unit_smoke_grenades=jnp.zeros((4,), dtype=jnp.int32),
        fire=jnp.zeros((12, 12), dtype=jnp.uint8).at[5, 3].set(3).at[4, 3].set(3).at[6, 3].set(3),
        visible=jnp.ones((2, 12, 12), dtype=jnp.bool_),
    )
    act_ps = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_on))(jax.random.PRNGKey(0), st_bai))
    assert act_ps in (1, 2, 3), f"Fire-immune Power Suit should advance East through flames toward enemy, got {act_ps}"
    st_unarm = st_bai.replace(unit_armor_id=jnp.full((4,), ARMOR_NONE, dtype=jnp.int8))
    act_unarm = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_on))(jax.random.PRNGKey(0), st_unarm))
    assert act_unarm not in (1, 2, 3), f"Unarmored soldier (DT_IN=1.0) must NOT walk into flames, got {act_unarm}"




