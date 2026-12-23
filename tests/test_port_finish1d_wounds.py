"""FINISH1D: enable_body_part_wounds (+ alien_bleeding).

OpenXcom refs: BattleUnit.cpp:1096-1215 (damage: side & height -> HEAD/TORSO/ARMS/LEGS; RNG(0,10) < power ->
+RNG(1,3) wounds on that part), 1548-1571 (getAccuracyModifier: HEAD + weapon-hand ARM (+ other ARM if twoHanded)),
1686 (prepareNewTurn: health -= total fatal wounds, unconscious too), 2350-2368 (heal one part by woundRecovery),
2535-2538 (isWoundable: SOLDIER || alienBleeding && !player && size 1), 3132 (leg wounds -10% TU recovery each),
3148 (torso wounds -10% energy each), Options.cpp:207 (alienBleeding default false),
Xilmi AIModule.cpp:276-282 (medikit_think: heal when stun + wounds >= health).
"""
import jax
import jax.numpy as jnp
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE, SPECIES_SOLDIER, SPECIES_SECTOID
from jaxcom.state import EnvParams, TILE_OPEN, SIDE_FRONT, SIDE_LEFT, SIDE_RIGHT, BODYPART_HEAD, BODYPART_TORSO, BODYPART_RIGHTARM, BODYPART_LEFTARM, BODYPART_RIGHTLEG, BODYPART_LEFTLEG
from jaxcom.mechanics.combat import wound_body_part, is_woundable_exact, firing_wounds, resolve_single_bullet
from jaxcom.bots.brutal_ai import brutal_ai_action


def test_body_part_from_side_and_height():
    f = jax.jit(jax.vmap(wound_body_part, in_axes=(0, None, None)))
    ks = jax.random.split(jax.random.PRNGKey(0), 400)
    left = set(map(int, f(ks, jnp.int32(SIDE_LEFT), jnp.int32(22))))
    right = set(map(int, f(ks, jnp.int32(SIDE_RIGHT), jnp.int32(22))))
    front = set(map(int, f(ks, jnp.int32(SIDE_FRONT), jnp.int32(22))))
    assert left == {BODYPART_HEAD, BODYPART_LEFTARM, BODYPART_LEFTLEG}
    assert right == {BODYPART_HEAD, BODYPART_RIGHTARM, BODYPART_RIGHTLEG}
    assert front == {BODYPART_HEAD, BODYPART_TORSO, BODYPART_RIGHTLEG, BODYPART_LEFTLEG}


def test_is_woundable_and_alien_bleeding():
    rules = load_openxcom_rules()
    p = EnvParams(rules=rules, enable_body_part_wounds=True)
    large = jnp.array([False, False, True])
    orig = jnp.array([0, 1, 1])
    sp = jnp.array([SPECIES_SOLDIER, SPECIES_SECTOID, SPECIES_SECTOID], dtype=jnp.int8)
    assert list(map(bool, is_woundable_exact(p, large, orig, sp))) == [True, False, False]
    p2 = p.replace(alien_bleeding=True)
    assert list(map(bool, is_woundable_exact(p2, large, orig, sp))) == [True, True, False]


def test_accuracy_counts_head_and_arms_only():
    rules = load_openxcom_rules()
    p = EnvParams(rules=rules, enable_body_part_wounds=True)
    bw = jnp.array([1, 3, 2, 4, 5, 5], dtype=jnp.int32)  # HEAD, TORSO, RARM, LARM, RLEG, LLEG
    assert int(firing_wounds(p, bw, jnp.int32(20), jnp.bool_(False))) == 1 + 2
    assert int(firing_wounds(p, bw, jnp.int32(20), jnp.bool_(True))) == 1 + 2 + 4
    p_off = EnvParams(rules=rules)
    assert int(firing_wounds(p_off, None, jnp.int32(20), jnp.bool_(True))) == 20


def _open_state(env, params):
    _, st = env.reset(jax.random.PRNGKey(1), params)
    h, w = env.height, env.width
    grid = jnp.full((h, w), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 3].set(1).at[5, 7].set(2).at[9, 9].set(3)
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_grid=grid,
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_pos=jnp.array([[5, 2], [5, 3], [5, 7], [9, 9]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True]),
        unit_is_large=jnp.zeros((4,), bool),
        unit_kneeling=jnp.zeros((4,), bool),
        unit_hp=jnp.array([60, 60, 500, 60], dtype=jnp.int32),
        unit_max_hp=jnp.array([60, 60, 500, 60], dtype=jnp.int32),
        unit_armor=jnp.zeros_like(st.unit_armor),
        unit_weapon_id=jnp.full((4,), WEAPON_RIFLE, dtype=jnp.int32),
        active_team=jnp.int32(0),
    )


def test_bullet_wounds_per_part_and_alien_bleeding_default_off():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    for bleed in (False, True):
        p = EnvParams(rules=rules, asymmetric_mode=True, enable_body_part_wounds=True, alien_bleeding=bleed)
        st = _open_state(env, p)
        tot = 0
        for i in range(12):
            out, _, _ = resolve_single_bullet(st.replace(rng=jax.random.PRNGKey(i)), p, jnp.int32(0), jnp.int32(2),
                                              jnp.int32(200), jnp.int32(60), jnp.bool_(False), jnp.bool_(True))
            assert int(out.unit_wounds[2]) == int(jnp.sum(out.unit_body_wounds[2]))
            tot += int(out.unit_wounds[2])
        assert (tot > 0) == bleed  # aliens only bleed with alienBleeding
    # X-COM soldier target is woundable (team 1 shoots at unit 0)
    p = EnvParams(rules=rules, asymmetric_mode=True, enable_body_part_wounds=True)
    st = _open_state(env, p).replace(active_team=jnp.int32(1))
    tot = 0
    for i in range(12):
        out, _, _ = resolve_single_bullet(st.replace(rng=jax.random.PRNGKey(i)), p, jnp.int32(2), jnp.int32(1),
                                          jnp.int32(200), jnp.int32(30), jnp.bool_(False), jnp.bool_(True))
        tot += int(jnp.sum(out.unit_body_wounds[1]))
    assert tot > 0


def test_bleeding_and_leg_wound_tu_recovery():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    p = EnvParams(rules=rules, enable_body_part_wounds=True, enable_reaction_fire=False)
    st = _open_state(env, p)
    bw = jnp.zeros((4, 6), jnp.int32).at[0, BODYPART_RIGHTLEG].set(2).at[0, BODYPART_TORSO].set(1)
    st = st.replace(unit_body_wounds=bw, unit_wounds=jnp.sum(bw, axis=-1), unit_tu=jnp.zeros((4,), jnp.int32))
    end = jnp.int32(env.end_turn_action)
    _, s1, _, _, _ = env.step(jax.random.PRNGKey(0), st, end, p)
    _, s2, _, _, _ = env.step(jax.random.PRNGKey(1), s1, end, p)
    assert int(s2.active_team) == 0
    # BattleUnit.cpp:1686: -3 HP (3 fatal wounds); 3132: TU recovery -20% (2 leg wounds)
    assert int(s2.unit_hp[0]) == 60 - 3
    mt = int(st.unit_max_tu[0])
    assert int(s2.unit_tu[0]) == mt - (mt * 20) // 100
    assert int(s2.unit_tu[1]) == int(st.unit_max_tu[1])


def test_brutal_ai_heals_bleeding_out_ally():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    n = env.units_per_team
    p = EnvParams(rules=rules, enable_medikit=True, enable_body_part_wounds=True)
    st = _open_state(env, p)
    st = st.replace(
        unit_pos=st.unit_pos.at[2].set([10, 10]),
        unit_grid=jnp.full((12, 12), -1, jnp.int8).at[5, 2].set(0).at[5, 3].set(1).at[10, 10].set(2).at[9, 9].set(3),
        visible=jnp.zeros_like(st.visible),
        unit_hp=st.unit_hp.at[1].set(4),
        unit_body_wounds=jnp.zeros((4, 6), jnp.int32).at[1, BODYPART_TORSO].set(5),
        unit_wounds=jnp.array([0, 5, 0, 0], jnp.int32),
        unit_medikit=jnp.array([2, 0, 0, 0], jnp.int32),
    )
    a = int(brutal_ai_action(env, jax.random.PRNGKey(0), st, p))
    assert a == 15 + 4 * n, a  # unit 0 medikit (stun + wounds >= hp: AIModule.cpp:278)
