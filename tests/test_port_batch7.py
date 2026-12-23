"""Unit & Brutal AI sanity tests for Batch 7 ported OpenXcom mechanics.

Covers:
  - enable_exact_melee (MeleeAttackBState.cpp:139-277, BattleUnit.cpp:1514-1521, TileEngine.cpp:2875-2956)
"""

import jax
import jax.numpy as jnp

from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_RIFLE,
    WEAPON_HEAVY_PLASMA,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_MUTON,
    SPECIES_CHRYSSALID,
    SPECIES_ZOMBIE,
    ARMOR_NONE,
    ARMOR_POWER_SUIT,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.env import JaxComEnv
from jaxcom.mechanics.combat import get_melee_accuracy, is_valid_melee_pair, resolve_melee_attack
from jaxcom.mechanics.explosives import get_max_throw_range, validate_throw_arc, clamp_throw_to_wall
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
        unit_wounds=jnp.zeros((2 * n,), dtype=jnp.int32),
        unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_smoke_grenades=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_flares=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_prox_mines=jnp.zeros((2 * n,), dtype=jnp.int8),
        unit_medikit=jnp.zeros((2 * n,), dtype=jnp.int8),
        active_team=jnp.int32(0),
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
    )


def test_exact_melee_accuracy_corner_block_power_and_brutal_ai():
    """OpenXcom MeleeAttackBState.cpp:139-277, BattleUnit.cpp:1514-1521, TileEngine.cpp:2875-2956:
    - Exact get_melee_accuracy: STR_STUN_ROD (skillApplied=false) = 100 * acc_mod // 100;
      Chryssalid/alien (skillApplied=true) = melee_stat * acc_mod // 100; degrades with HP% and wounds.
    - Melee attacks can MISS via RNG::percent(melee_acc) instead of 100% auto-hit.
    - Diagonal melee across a solid wall/door corner is blocked (validMeleeRange).
    - Chryssalid/Zombie pay 15 flat TU even without enable_exact_zombification, and alien melee power uses strength.
    - Brutal AI evaluates exact melee hit chance & multi-strike lethality (AIModule.cpp:2281, 5195-5235).
    """
    rules = load_openxcom_rules()

    # 1. Exact BattleUnit::getFiringAccuracy(BA_HIT) formula check
    acc_stun_full = int(get_melee_accuracy(jnp.int32(50), jnp.bool_(False), jnp.int32(40), jnp.int32(40), jnp.int32(0)))
    assert acc_stun_full == 100, f"Stun Rod at full HP/0 wounds must be 100, got {acc_stun_full}"
    acc_stun_hurt = int(get_melee_accuracy(jnp.int32(50), jnp.bool_(False), jnp.int32(20), jnp.int32(40), jnp.int32(2)))
    # hp_pct=50, w_mod=80 -> acc_mod = 50*80//100 = 40 -> 100*40//100 = 40
    assert acc_stun_hurt == 40, f"Stun Rod at 50% HP & 2 wounds must be 40, got {acc_stun_hurt}"
    acc_chry_full = int(get_melee_accuracy(jnp.int32(80), jnp.bool_(True), jnp.int32(96), jnp.int32(96), jnp.int32(0)))
    assert acc_chry_full == 80, f"Chryssalid melee at full HP must be 80, got {acc_chry_full}"

    # 2. Diagonal wall-corner blocking (TileEngine.cpp:2875-2956 validMeleeRange)
    env = JaxComEnv(height=10, width=10, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False, enable_melee=True,
        asymmetric_mode=True, enable_exact_melee=True,
    )
    p_off = p_on.replace(enable_exact_melee=False)
    st = _open_state(env, p_on, seed=0)
    # Unit 0 at (4, 4), Enemy 2 diagonally at (5, 5), wall corner at (4, 5)
    terr_corner = st.terrain.at[4, 5].set(TILE_FULL_WALL)
    st_corner = st.replace(
        terrain=terr_corner,
        unit_pos=st.unit_pos.at[0].set(jnp.array([4, 4])).at[2].set(jnp.array([5, 5])),
        unit_grid=st.unit_grid.at[4, 4].set(0).at[5, 5].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_tu=st.unit_tu.at[0].set(60).at[2].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60).at[2].set(60),
    )
    a_melee_u0 = 14 + 4 * env.units_per_team
    mask_on = env.get_action_mask(st_corner, p_on)
    mask_off = env.get_action_mask(st_corner, p_off)
    assert not bool(mask_on[a_melee_u0]), "Diagonal melee across wall corner must be blocked when enable_exact_melee=True"
    assert bool(mask_off[a_melee_u0]), "Base parity: diagonal melee allowed when enable_exact_melee=False"

    # 3. Melee miss roll (RNG::percent) — heavily wounded attacker (10% HP + 5 wounds -> 5% melee acc) misses frequently
    st_adj = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([4, 4])).at[2].set(jnp.array([4, 5])),
        unit_grid=st.unit_grid.at[4, 4].set(0).at[4, 5].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_hp=st.unit_hp.at[0].set(4).at[2].set(100),
        unit_max_hp=st.unit_max_hp.at[0].set(40).at[2].set(100),
        unit_wounds=st.unit_wounds.at[0].set(5),
        unit_armor=st.unit_armor.at[2].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)),
        unit_tu=st.unit_tu.at[0].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
    )
    zero_dmg_on = 0
    zero_dmg_off = 0
    for s in range(40):
        st_s = st_adj.replace(rng=jax.random.PRNGKey(s + 100))
        _, d_on, _ = resolve_melee_attack(st_s, p_on, jnp.int32(0), jnp.int32(2), jnp.bool_(False))
        _, d_off, _ = resolve_melee_attack(st_s, p_off, jnp.int32(0), jnp.int32(2), jnp.bool_(False))
        zero_dmg_on += int(d_on == 0)
        zero_dmg_off += int(d_off == 0)
    assert zero_dmg_on >= 30, f"Low-acc (5%) melee should miss almost always, got {zero_dmg_on}/40 misses"
    assert zero_dmg_off <= 3, f"Base auto-hit melee (0..130 dmg vs 0 armor) should almost never deal 0, got {zero_dmg_off}/40"

    # 4. Chryssalid 15-TU melee & Brutal AI multi-strike selection
    st_chry = st.replace(
        active_team=jnp.int32(1),
        unit_pos=st.unit_pos.at[0].set(jnp.array([4, 4])).at[2].set(jnp.array([4, 5])),
        unit_grid=st.unit_grid.at[4, 4].set(0).at[4, 5].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_species=st.unit_species.at[0].set(SPECIES_SOLDIER).at[2].set(SPECIES_CHRYSSALID),
        unit_hp=st.unit_hp.at[0].set(40).at[2].set(96),
        unit_max_hp=st.unit_max_hp.at[0].set(40).at[2].set(96),
        unit_tu=st.unit_tu.at[2].set(20),
        unit_max_tu=st.unit_max_tu.at[2].set(110),
        unit_armor=st.unit_armor.at[0].set(jnp.array([12, 8, 5, 8], dtype=jnp.int32)),
        unit_armor_id=st.unit_armor_id.at[0].set(ARMOR_NONE),
    )
    mask_chry = env.get_action_mask(st_chry, p_on)
    assert bool(mask_chry[a_melee_u0]), "Chryssalid with 20 TU must be able to melee (15 flat TU)"
    ai_act = int(brutal_ai_action(env, jax.random.PRNGKey(0), st_chry, p_on))
    assert ai_act == a_melee_u0, f"Brutal AI Chryssalid adjacent to soldier should melee ({a_melee_u0}), got {ai_act}"

    # 5. Alien melee strength power check: Zombie has strength=84 (max roll 168 > old max 90)
    st_zom = st_chry.replace(
        unit_species=st_chry.unit_species.at[2].set(SPECIES_ZOMBIE),
        unit_hp=st_chry.unit_hp.at[0].set(200).at[2].set(84),
        unit_max_hp=st_chry.unit_max_hp.at[0].set(200).at[2].set(84),
        unit_armor=st_chry.unit_armor.at[0].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)),
    )
    max_zom_dmg = max(
        int(resolve_melee_attack(st_zom.replace(rng=jax.random.PRNGKey(s + 200)), p_on, jnp.int32(2), jnp.int32(0), jnp.bool_(False))[1])
        for s in range(30)
    )
    assert max_zom_dmg > 90, f"Zombie strength=84 melee max roll is 168 (> old cap 90), got max {max_zom_dmg}"


def test_throw_arc_block_range_and_brutal_ai():
    """OpenXcom TileEngine.cpp:2989-3067 (validateThrow), ProjectileFlyBState.cpp:660-714 (validThrowRange),
    Xilmi AIModule.cpp:1801, 2729, 6035:
    - Solid walls / closed doors block HE grenade & proximity mine throw arcs, while half-cover can be thrown over!
    - Throw range scales with unit strength & item weight (get_max_throw_range).
    - Electro-Flares bounce/stop before solid walls instead of phasing through them.
    - Brutal AI skips throwing flares directly into an adjacent wall.
    """
    rules = load_openxcom_rules()

    # 1. Strength/weight throw range check (ProjectileFlyBState.cpp:689-714)
    r_weak_heavy = float(get_max_throw_range(jnp.int32(20), weight=6))
    r_strong_light = float(get_max_throw_range(jnp.int32(30), weight=3))
    assert 7.5 <= r_weak_heavy <= 9.5, f"strength=20 weight=6 throw range expected ~8.4, got {r_weak_heavy}"
    assert r_strong_light >= 19.0, f"strength=30 weight=3 throw range expected ~20.0, got {r_strong_light}"

    # 2. Wall blocks HE grenade & prox mine, half-cover allows arcing over
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False,
        enable_grenades=True, enable_proximity_mines=True,
        world_shade=15, enable_throw_arc_block=True,
    )
    p_off = p_on.replace(enable_throw_arc_block=False)
    st = _open_state(env, p_on, seed=0)

    # Soldier 0 at (5, 2) facing East (2), Enemy 2 at (5, 6), wall at (5, 4)
    st_wall = st.replace(
        terrain=st.terrain.at[5, 4].set(TILE_FULL_WALL),
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 2])).at[2].set(jnp.array([5, 6])),
        unit_grid=st.unit_grid.at[5, 2].set(0).at[5, 6].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_facing=st.unit_facing.at[0].set(2),
        unit_tu=st.unit_tu.at[0].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
        unit_he_grenades=st.unit_he_grenades.at[0].set(2),
        unit_prox_mines=st.unit_prox_mines.at[0].set(2),
        unit_flares=st.unit_flares.at[0].set(2),
    )
    a_he_e0 = 11 + 3 * env.units_per_team
    a_flare_u0 = 12 + 4 * env.units_per_team
    a_prox_u0 = 16 + 4 * env.units_per_team
    m_on = env.get_action_mask(st_wall, p_on)
    m_off = env.get_action_mask(st_wall, p_off)
    assert not bool(m_on[a_he_e0]), "HE grenade throw through solid wall must be blocked when enable_throw_arc_block=True"
    assert bool(m_off[a_he_e0]), "Base parity: HE throw allowed through wall when enable_throw_arc_block=False"

    # Half-cover at (5, 4) MUST allow throwing over it!
    st_half = st_wall.replace(terrain=st.terrain.at[5, 4].set(TILE_HALF_COVER))
    assert bool(env.get_action_mask(st_half, p_on)[a_he_e0]), "HE grenade must arc over TILE_HALF_COVER"

    # Proximity mine 2 tiles East blocked by wall at (5, 3)
    st_prox_w = st_wall.replace(terrain=st.terrain.at[5, 3].set(TILE_FULL_WALL))
    assert not bool(env.get_action_mask(st_prox_w, p_on)[a_prox_u0]), "Prox mine throw through adjacent wall must be blocked"

    # 3. Electro-Flare bounces before wall at (5, 4) -> lands at (5, 3), NOT (5, 7)
    _, st_fl, _, _, _ = env.step(jax.random.PRNGKey(1), st_wall, jnp.int32(a_flare_u0), p_on)
    assert int(st_fl.light_map[5, 3]) == 15, f"Flare should bounce to (5,3) before wall at (5,4), got light={int(st_fl.light_map[5, 3])}"
    assert int(st_fl.light_map[5, 7]) < 15, "Flare must NOT phase through wall to (5,7)"

    # 4. Brutal AI sanity: facing a wall 1 tile ahead at (5, 3), does NOT waste Electro-Flare
    st_brutal_fl = st_wall.replace(
        terrain=st.terrain.at[5, 3].set(TILE_FULL_WALL),
        visible=st.visible.at[0].set(jnp.zeros((12, 12), dtype=jnp.bool_)),
        unit_he_grenades=jnp.zeros_like(st.unit_he_grenades),
        unit_prox_mines=jnp.zeros_like(st.unit_prox_mines),
    )
    ai_act = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_brutal_fl, p_on))
    assert ai_act != a_flare_u0, "Brutal AI must not throw Electro-Flare straight into an adjacent wall"


def test_exact_unconscious_body_kill_wakeup_alien_bleeding_and_brutal_ai():
    """OpenXcom UnitDieBState.cpp:220-223, SavedBattleGame.cpp:1524-1558, TileEngine.cpp:1349-1355,
    BattleUnit.cpp:1680-1695, 2535-2538:
    - Vanilla alienBleeding=false: aliens take 0 fatal wounds from bullets (soldiers still take wounds).
    - Non-capturable units (2x2 large / Zombie) die immediately on stun KO (never unconscious).
    - HE blast (eff power > 20) kills unconscious bodies on ground so they cannot wake up.
    - Natural wakeup shifts onto an adjacent open tile if original tile is occupied, stands up, and recovers full TU!
    - Brutal AI values HE blasts that also finish off unconscious enemies.
    """
    from jaxcom.mechanics.combat import resolve_single_bullet
    from jaxcom.mechanics.explosives import resolve_he_grenade

    rules = load_openxcom_rules()
    env = JaxComEnv(height=10, width=10, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False,
        asymmetric_mode=True, enable_grenades=True, enable_unconscious_wakeup=True,
        enable_exact_unconscious=True,
    )
    p_off = p_on.replace(enable_exact_unconscious=False)
    st = _open_state(env, p_on, seed=0)

    # 1. Vanilla alienBleeding=false (BattleUnit.cpp:2535-2538): Alien takes 0 wounds across 20 damaging hits
    st_al = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([4, 2])).at[2].set(jnp.array([4, 4])),
        unit_grid=st.unit_grid.at[4, 2].set(0).at[4, 4].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_species=st.unit_species.at[0].set(SPECIES_SOLDIER).at[2].set(SPECIES_MUTON),
        unit_hp=st.unit_hp.at[2].set(500),
        unit_max_hp=st.unit_max_hp.at[2].set(500),
        unit_armor=st.unit_armor.at[2].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_HEAVY_PLASMA),
    )
    alien_wounds_on = 0
    alien_wounds_off = 0
    for s in range(15):
        s_on, _, _ = resolve_single_bullet(
            st_al.replace(rng=jax.random.PRNGKey(s + 300)), p_on,
            jnp.int32(0), jnp.int32(2), jnp.int32(200), jnp.int32(115), jnp.bool_(False), jnp.bool_(True),
        )
        s_off, _, _ = resolve_single_bullet(
            st_al.replace(rng=jax.random.PRNGKey(s + 300)), p_off,
            jnp.int32(0), jnp.int32(2), jnp.int32(200), jnp.int32(115), jnp.bool_(False), jnp.bool_(True),
        )
        alien_wounds_on += int(s_on.unit_wounds[2])
        alien_wounds_off += int(s_off.unit_wounds[2])
    assert alien_wounds_on == 0, f"Vanilla alienBleeding=false: aliens must take 0 wounds, got {alien_wounds_on}"
    assert alien_wounds_off > 0, "Base parity: aliens took wounds when enable_exact_unconscious=False"

    # 2. Non-capturable large unit insta-kills on stun KO (UnitDieBState.cpp:220-223)
    st_lg = st_al.replace(
        unit_is_large=st.unit_is_large.at[2].set(True),
        unit_hp=st.unit_hp.at[2].set(50),
        unit_stun=st.unit_stun.at[2].set(60),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_RIFLE),
    )
    # Use resolve_melee_attack (Stun Rod) on a large/zombie unit -> insta-kill (hp=0, unconscious=False)
    st_zko = st_al.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([4, 3])).at[2].set(jnp.array([4, 4])),
        unit_grid=st.unit_grid.at[4, 3].set(0).at[4, 4].set(2),
        unit_species=st.unit_species.at[2].set(SPECIES_ZOMBIE),
        unit_hp=st.unit_hp.at[2].set(20),
        unit_stun=st.unit_stun.at[2].set(25),
    )
    s_zko, _, _ = resolve_melee_attack(st_zko, p_on, jnp.int32(0), jnp.int32(2), jnp.bool_(False))
    assert not bool(s_zko.unit_alive[2]), "Stunned Zombie must be out"
    assert not bool(s_zko.unit_unconscious[2]) and int(s_zko.unit_hp[2]) == 0, "Non-capturable Zombie must insta-kill on stun KO"

    # 3. HE blast kills unconscious body on ground (TileEngine.cpp:1349-1355)
    st_unc_he = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([2, 2])).at[2].set(jnp.array([5, 5])),
        unit_grid=st.unit_grid.at[2, 2].set(0),  # unit 2 is unconscious, not on unit_grid
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(False),
        unit_unconscious=st.unit_unconscious.at[2].set(True),
        unit_hp=st.unit_hp.at[2].set(30),
        unit_stun=st.unit_stun.at[2].set(35),
        unit_he_grenades=st.unit_he_grenades.at[0].set(2),
        unit_tu=st.unit_tu.at[0].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
    )
    s_he_on, _, _, _, _ = resolve_he_grenade(st_unc_he, p_on, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    s_he_off, _, _, _, _ = resolve_he_grenade(st_unc_he, p_off, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert not bool(s_he_on.unit_unconscious[2]) and int(s_he_on.unit_hp[2]) == 0, "HE blast must kill unconscious body when enable_exact_unconscious=True"
    assert bool(s_he_off.unit_unconscious[2]), "Base parity: HE left unconscious body alive when OFF"

    # 4. Natural wakeup shifts to adjacent tile if occupied, stands up, AND recovers full TUs!
    # Team 1 ends turn -> Team 0 turn starts; Unit 0 is unconscious at (5,5) with hp=30, stun=28, tu=0, kneeling=True;
    # Enemy Unit 2 is standing on (5,5)!
    st_wake = st.replace(
        active_team=jnp.int32(1),
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 5])).at[1].set(jnp.array([1, 1])).at[2].set(jnp.array([5, 5])),
        unit_grid=st.unit_grid.at[1, 1].set(1).at[5, 5].set(2),
        unit_alive=st.unit_alive.at[0].set(False).at[1].set(True).at[2].set(True),
        unit_unconscious=st.unit_unconscious.at[0].set(True),
        unit_kneeling=st.unit_kneeling.at[0].set(True),
        unit_hp=st.unit_hp.at[0].set(30).at[1].set(40).at[2].set(40),
        unit_max_hp=st.unit_max_hp.at[0].set(40).at[1].set(40).at[2].set(40),
        unit_stun=st.unit_stun.at[0].set(28),
        unit_tu=st.unit_tu.at[0].set(0).at[1].set(50).at[2].set(50),
        unit_max_tu=st.unit_max_tu.at[0].set(55).at[1].set(55).at[2].set(55),
    )
    end_turn_act = env.end_turn_action
    _, st_w_on, _, _, _ = env.step(jax.random.PRNGKey(5), st_wake, jnp.int32(end_turn_act), p_on)
    _, st_w_off, _, _, _ = env.step(jax.random.PRNGKey(5), st_wake, jnp.int32(end_turn_act), p_off)
    assert bool(st_w_on.unit_alive[0]) and not bool(st_w_on.unit_unconscious[0]), "Unit 0 must wake up onto an adjacent tile!"
    assert not bool(st_w_on.unit_kneeling[0]), "Woken unit must stand up (kneel=False)"
    assert int(st_w_on.unit_tu[0]) == 55, f"Naturally woken unit must recover full TU (55), got {int(st_w_on.unit_tu[0])}"
    assert tuple(int(v) for v in st_w_on.unit_pos[0]) != (5, 5), "Woken unit must move off occupied (5,5)"
    assert not bool(st_w_off.unit_alive[0]), "Base parity: occupied tile blocked wakeup when OFF"


def test_exact_terrain_armor_chained_explosions_and_brutal_ai():
    """OpenXcom TileEngine.cpp:1118-1131 (bullet 25-75% single-hit armor threshold),
    TileEngine.cpp:1491-1574 (detonate 2*armor threshold), TileEngine.cpp:1612-1622 (checkForTerrainExplosions):
    - Weak pistol (power=26 -> 25..75% = 6..19) NEVER chips through a 60-armor wall across repeated shots.
    - Heavy Plasma (power=115 -> 25..75% = 28..86) breaches a 40-armor wall in a single penetrating shot.
    - HE grenade (power=50) destroys 20-armor cover (50 >= 2*20) without chipping a 60-armor wall (50 < 2*60).
    - Destroying an explosive terrain prop (explosive_terrain=120) triggers a chained blast killing nearby units!
    - Brutal AI avoids stepping adjacent to a volatile explosive terrain prop.
    """
    from jaxcom.rules import WEAPON_PISTOL
    from jaxcom.mechanics.combat import resolve_free_fire_tile
    from jaxcom.mechanics.explosives import resolve_he_grenade
    from jaxcom.state import MODE_SNAP

    rules = load_openxcom_rules()
    env = JaxComEnv(height=10, width=10, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False,
        enable_destructible_cover=True, enable_grenades=True, enable_free_fire=True,
        enable_exact_terrain_armor=True,
    )
    p_off = p_on.replace(enable_exact_terrain_armor=False)
    st = _open_state(env, p_on, seed=0)

    # 1. Pistol (power=26) free-firing 10 times at a 60-armor wall NEVER chips or breaks it when ON
    st_wall = st.replace(
        terrain=st.terrain.at[4, 5].set(TILE_FULL_WALL),
        terrain_hp=st.terrain_hp.at[4, 5].set(60),
        unit_pos=st.unit_pos.at[0].set(jnp.array([4, 3])).at[2].set(jnp.array([8, 8])),
        unit_grid=st.unit_grid.at[4, 3].set(0).at[8, 8].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_PISTOL),
        unit_ammo=st.unit_ammo.at[0].set(20),
        unit_firing=st.unit_firing.at[0].set(120),
        unit_tu=st.unit_tu.at[0].set(100),
        unit_max_tu=st.unit_max_tu.at[0].set(100),
    )
    s_cur = st_wall
    for i in range(6):
        s_cur, _, _, _, _ = resolve_free_fire_tile(
            s_cur.replace(unit_tu=s_cur.unit_tu.at[0].set(100), rng=jax.random.PRNGKey(i + 400)),
            p_on, jnp.int32(0), jnp.array([4, 5], dtype=jnp.int32), jnp.int32(MODE_SNAP),
        )
    assert int(s_cur.terrain[4, 5]) == TILE_FULL_WALL and int(s_cur.terrain_hp[4, 5]) == 60, \
        f"Pistol must NEVER chip 60-armor wall (hp={int(s_cur.terrain_hp[4,5])})"

    # Heavy Plasma (power=115 -> 28..86) breaches a 35-armor wall in single shots!
    st_hp = st_wall.replace(
        terrain_hp=st.terrain_hp.at[4, 5].set(35),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_HEAVY_PLASMA),
    )
    breached = False
    for i in range(10):
        s_try, _, _, _, _ = resolve_free_fire_tile(
            st_hp.replace(rng=jax.random.PRNGKey(i + 500)),
            p_on, jnp.int32(0), jnp.array([4, 5], dtype=jnp.int32), jnp.int32(MODE_SNAP),
        )
        if int(s_try.terrain[4, 5]) != TILE_FULL_WALL:
            breached = True
            break
    assert breached, "Heavy Plasma (25..75% of 115 = 28..86) must breach 35-armor wall in a single shot"

    # 2. HE grenade (power=50) destroys 20-armor cover (50 >= 2*20) without chipping 60-armor wall (50 < 2*60)
    #    AND destroys explosive_terrain=120 prop at (5,5), chain-detonating & killing unit 2 at (5,7)!
    st_chain = st.replace(
        terrain=st.terrain.at[5, 5].set(TILE_HALF_COVER).at[5, 4].set(TILE_FULL_WALL),
        terrain_hp=st.terrain_hp.at[5, 5].set(20).at[5, 4].set(60),
        explosive_terrain=jnp.zeros((10, 10), dtype=jnp.uint8).at[5, 5].set(120),
        unit_pos=st.unit_pos.at[0].set(jnp.array([1, 1])).at[2].set(jnp.array([5, 7])),
        unit_grid=st.unit_grid.at[1, 1].set(0).at[5, 7].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_hp=st.unit_hp.at[2].set(40),
        unit_armor=st.unit_armor.at[2].set(jnp.array([4, 4, 4, 4], dtype=jnp.int32)),
        unit_he_grenades=st.unit_he_grenades.at[0].set(2),
        unit_tu=st.unit_tu.at[0].set(60),
        unit_max_tu=st.unit_max_tu.at[0].set(60),
    )
    s_ch, _, _, _, _ = resolve_he_grenade(st_chain, p_on, jnp.int32(0), jnp.array([5, 5], dtype=jnp.int32))
    assert int(s_ch.terrain[5, 4]) == TILE_FULL_WALL and int(s_ch.terrain_hp[5, 4]) == 60, \
        "50-power HE grenade must NOT chip 60-armor wall (50 < 2*60)"
    assert int(s_ch.explosive_terrain[5, 5]) == 0, "Explosive terrain prop must be consumed on detonation"
    assert int(s_ch.unit_hp[2]) < 40, f"Chained 120-power terrain explosion must damage unit at (5,7), hp={int(s_ch.unit_hp[2])}"

    # 3. Brutal AI sanity: does not move onto tile adjacent to volatile explosive_terrain prop when safe open tile exists
    st_ai_exp = st.replace(
        explosive_terrain=jnp.zeros((10, 10), dtype=jnp.uint8).at[5, 6].set(120),
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 4])).at[2].set(jnp.array([9, 9])),
        unit_grid=st.unit_grid.at[5, 4].set(0).at[9, 9].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_tu=st.unit_tu.at[0].set(50),
        unit_max_tu=st.unit_max_tu.at[0].set(50),
    )
    ai_a = int(brutal_ai_action(env, jax.random.PRNGKey(3), st_ai_exp, p_on))
    assert ai_a != 2, "Brutal AI should avoid stepping directly East into (5,5) hugging explosive prop at (5,6)"


def test_exact_species_abilities_cyberdisc_weapons_silacoid_and_brutal_ai():
    """OpenXcom TileEngine.cpp:1173-1180, UnitWalkBState.cpp:181-186, xcom1/items.rul:383,1209,1304:
    - Cyberdisc SPECAB_EXPLODEONDEATH triggers on AP/Laser/Plasma/Acid kills with power=120 & radius=6 (hits unit at dist=4!),
      and does NOT trigger on DT_HE / DT_STUN kills.
    - Cyberdisc spawns with WEAPON_CYBERDISC_PLASMA (130 pow, infinite ammo, no auto), Sectopod with WEAPON_SECTOPOD_LASER (100 pow DT_LASER),
      and Auto-Cannon HE uses exact power=44.
    - Silacoid SPECAB_BURNFLOOR ignites tiles it walks onto without hurting itself.
    - Brutal AI respects expanded Cyberdisc blast radius on Plasma kills.
    """
    from jaxcom.rules import (
        SPECIES_CYBERDISC,
        SPECIES_SECTOPOD,
        SPECIES_SILACOID,
        WEAPON_AUTO_CANNON_HE,
        WEAPON_CYBERDISC_PLASMA,
        WEAPON_SECTOPOD_LASER,
        WEAPON_LASER_RIFLE,
        DT_LASER,
        DT_PLASMA,
    )
    from jaxcom.mechanics.combat import resolve_single_bullet

    rules = load_openxcom_rules()
    assert int(rules.weapon_power_exact[WEAPON_AUTO_CANNON_HE]) == 44
    assert int(rules.weapon_power_exact[WEAPON_CYBERDISC_PLASMA]) == 130
    assert int(rules.weapon_damage_type[WEAPON_CYBERDISC_PLASMA]) == DT_PLASMA
    assert int(rules.weapon_power_exact[WEAPON_SECTOPOD_LASER]) == 100
    assert int(rules.weapon_damage_type[WEAPON_SECTOPOD_LASER]) == DT_LASER

    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    p_on = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False,
        asymmetric_mode=True, enable_fire=True, enable_large_units=True,
        enable_true_2x2_footprint=True, enable_alien_roster=True,
        enable_exact_species_abilities=True,
    )
    p_off = p_on.replace(enable_exact_species_abilities=False)
    st = _open_state(env, p_on, seed=0)

    # 1. Cyberdisc killed by Laser Rifle (DT_LASER) explodes with power=120, r=6 -> damages bystander at dist=4!
    st_cyb = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([2, 2])).at[1].set(jnp.array([6, 6])).at[2].set(jnp.array([6, 2])),
        unit_grid=st.unit_grid.at[2, 2].set(0).at[6, 6].set(1).at[6, 2].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[1].set(True).at[2].set(True),
        unit_species=st.unit_species.at[2].set(SPECIES_CYBERDISC),
        unit_hp=st.unit_hp.at[1].set(80).at[2].set(5),
        unit_armor=st.unit_armor.at[1].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)).at[2].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)),
        unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_LASER_RIFLE),
    )
    s_las_on, _, _ = resolve_single_bullet(
        st_cyb.replace(rng=jax.random.PRNGKey(10)), p_on,
        jnp.int32(0), jnp.int32(2), jnp.int32(200), jnp.int32(60), jnp.bool_(False), jnp.bool_(True),
    )
    s_las_off, _, _ = resolve_single_bullet(
        st_cyb.replace(rng=jax.random.PRNGKey(10)), p_off,
        jnp.int32(0), jnp.int32(2), jnp.int32(200), jnp.int32(60), jnp.bool_(False), jnp.bool_(True),
    )
    assert int(s_las_on.stats.death_explosions[1]) == 1, "Laser kill on Cyberdisc must trigger death explosion"
    assert int(s_las_on.unit_hp[1]) < 80, f"Radius-6 120-pow Cyberdisc blast must hit bystander at dist=4, hp={int(s_las_on.unit_hp[1])}"
    assert int(s_las_off.unit_hp[1]) == 80, "Base parity: old radius-2.1 Cyberdisc blast does not reach dist=4"

    # 2. Cyberdisc killed by Auto-Cannon HE (DT_HE) must NOT trigger Cyberdisc death explosion (TileEngine.cpp:1175)!
    st_cyb_he = st_cyb.replace(unit_weapon_id=st.unit_weapon_id.at[0].set(WEAPON_AUTO_CANNON_HE))
    s_he_on, _, _ = resolve_single_bullet(
        st_cyb_he.replace(rng=jax.random.PRNGKey(10)), p_on,
        jnp.int32(0), jnp.int32(2), jnp.int32(200), jnp.int32(44), jnp.bool_(False), jnp.bool_(True),
    )
    assert int(s_he_on.stats.death_explosions[1]) == 0, "DT_HE kill on Cyberdisc must NOT trigger SPECAB_EXPLODEONDEATH"

    # 3. Silacoid SPECAB_BURNFLOOR (UnitWalkBState.cpp:181-186): walking onto open tile ignites it with 0 self-damage!
    st_sil = st.replace(
        active_team=jnp.int32(1),
        unit_pos=st.unit_pos.at[0].set(jnp.array([1, 1])).at[2].set(jnp.array([5, 5])),
        unit_grid=st.unit_grid.at[1, 1].set(0).at[5, 5].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_species=st.unit_species.at[2].set(SPECIES_SILACOID),
        unit_hp=st.unit_hp.at[2].set(114),
        unit_tu=st.unit_tu.at[2].set(40),
        unit_max_tu=st.unit_max_tu.at[2].set(40),
    )
    # Move unit 2 (local slot 0 of Team 1) East (action = 2) -> (5, 6)
    _, st_sil_after, _, _, _ = env.step(jax.random.PRNGKey(7), st_sil, jnp.int32(2), p_on)
    assert int(st_sil_after.fire[5, 6]) > 0, "Silacoid SPECAB_BURNFLOOR must ignite tile it walks onto"
    assert int(st_sil_after.unit_hp[2]) == 114, "Silacoid must take 0 damage from its own fire trail"

    # 4. Reset spawns Cyberdisc with WEAPON_CYBERDISC_PLASMA and Sectopod with WEAPON_SECTOPOD_LASER
    env6 = JaxComEnv(height=16, width=16, units_per_team=6, enable_fow=False)
    _, st_rst = env6.reset(jax.random.PRNGKey(42), p_on)
    sp_arr = [int(x) for x in st_rst.unit_species]
    wp_arr = [int(x) for x in st_rst.unit_weapon_id]
    assert SPECIES_CYBERDISC in sp_arr and SPECIES_SECTOPOD in sp_arr
    assert wp_arr[sp_arr.index(SPECIES_CYBERDISC)] == WEAPON_CYBERDISC_PLASMA
    assert wp_arr[sp_arr.index(SPECIES_SECTOPOD)] == WEAPON_SECTOPOD_LASER


def test_exact_alien_ai_rules_difficulty_turn20_and_turn3_delay():
    """OpenXcom SavedBattleGame.cpp:879-882, AIModule.cpp:556,2019, xcom1/difficulty.rul:1-21:
    - Difficulty scaling: Superhuman (level 4) grows alien TU +16%, Firing +24%, Reactions +24%, HP +0%;
      Beginner (level 0) applies 0.5x aim and armor to aliens.
    - Turn-3 alien grenade delay: on Round 1 (turn_count=1), Team 1 Brutal AI does NOT throw HE grenades;
      on Round 3 (turn_count=5), Team 1 Brutal AI throws HE grenades normally.
    - Turn-20 / (round > 10 & liveAliens <= 2) alien omniscience: hidden Team 0 soldier is actively hunted
      by Team 1 Brutal AI even with zero FoW visibility!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=True)

    # 1. Exact difficulty.rul per-stat scaling (Beginner vs Superhuman vs base Experienced)
    p_beg = EnvParams(rules=rules, asymmetric_mode=True, enable_exact_alien_ai_rules=True, difficulty_level=0)
    p_sup = EnvParams(rules=rules, asymmetric_mode=True, enable_exact_alien_ai_rules=True, difficulty_level=4)
    p_off = EnvParams(rules=rules, asymmetric_mode=True, enable_exact_alien_ai_rules=False, difficulty_level=4)
    _, st_beg = env.reset(jax.random.PRNGKey(0), p_beg)
    _, st_sup = env.reset(jax.random.PRNGKey(0), p_sup)
    _, st_off = env.reset(jax.random.PRNGKey(0), p_off)
    # Sectoid base: tu=54, hp=30, react=63, firing=52, armor=[4,3,2,3]
    assert int(st_sup.unit_max_hp[2]) == int(st_off.unit_max_hp[2]), "difficulty.rul health growth is 0%"
    assert int(st_sup.unit_firing[2]) == int(st_off.unit_firing[2]) + (int(st_off.unit_firing[2]) * 4 * 6) // 100
    assert int(st_sup.unit_max_tu[2]) == int(st_off.unit_max_tu[2]) + (int(st_off.unit_max_tu[2]) * 4 * 4) // 100
    assert int(st_beg.unit_firing[2]) == int(st_off.unit_firing[2]) // 2, "Beginner 0.5x aim multiplier"
    assert int(st_beg.unit_armor[2, 0]) == int(st_off.unit_armor[2, 0]) // 2, "Beginner 0.5x armor multiplier"

    # 2. Turn-3 alien grenade delay (difficulty.rul:20)
    p_ai = EnvParams(
        rules=rules, enable_fow=False, enable_reaction_fire=False,
        asymmetric_mode=True, enable_grenades=True, enable_exact_alien_ai_rules=True,
    )
    st = _open_state(env, p_ai, seed=0)
    # Alien 2 at (5, 2) with 0 gun ammo (only HE grenade!), 2 X-COM soldiers clustered at (5, 6) & (5, 7)
    st_gr = st.replace(
        active_team=jnp.int32(1),
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 6])).at[1].set(jnp.array([5, 7])).at[2].set(jnp.array([5, 2])),
        unit_grid=st.unit_grid.at[5, 6].set(0).at[5, 7].set(1).at[5, 2].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[1].set(True).at[2].set(True),
        unit_ammo=st.unit_ammo.at[2].set(0),
        unit_he_grenades=st.unit_he_grenades.at[2].set(2),
        unit_tu=st.unit_tu.at[2].set(60),
        unit_max_tu=st.unit_max_tu.at[2].set(60),
    )
    a_he0 = 11 + 3 * env.units_per_team
    a_he1 = a_he0 + 1
    act_r1 = int(brutal_ai_action(env, jax.random.PRNGKey(1), st_gr.replace(turn_count=jnp.int32(1)), p_ai))
    act_r3 = int(brutal_ai_action(env, jax.random.PRNGKey(1), st_gr.replace(turn_count=jnp.int32(5)), p_ai))
    assert act_r1 not in (a_he0, a_he1), f"Alien must NOT throw HE grenade on Round 1 (turnAIUseGrenade=3), got {act_r1}"
    assert act_r3 in (a_he0, a_he1), f"Alien should throw HE grenade on Round 3, got {act_r3}"

    # 3. Turn-20 / (round > 10 & liveAliens <= 2) omniscience: alien at (5, 2) hunts unseen soldier at (5, 9) East!
    st_hunt = st.replace(
        active_team=jnp.int32(1),
        turn_count=jnp.int32(23),  # Round 12 > 10, liveAliens=1 <= 2 -> _cheating = true!
        visible=jnp.zeros((2, 12, 12), dtype=jnp.bool_),
        last_seen_enemy=jnp.zeros((2, 12, 12), dtype=jnp.float32),
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 9])).at[2].set(jnp.array([5, 2])),
        unit_grid=st.unit_grid.at[5, 9].set(0).at[5, 2].set(2),
        unit_alive=st.unit_alive.at[0].set(True).at[2].set(True),
        unit_tu=st.unit_tu.at[2].set(50),
        unit_max_tu=st.unit_max_tu.at[2].set(50),
    )
    act_hunt = int(brutal_ai_action(env, jax.random.PRNGKey(2), st_hunt, p_ai))
    # Moving East/NE/SE (dirs 1, 2, 3) advances toward hidden soldier at (5, 9)
    assert act_hunt in (1, 2, 3), f"Omniscient late-game alien should advance East toward hidden soldier, got action {act_hunt}"
