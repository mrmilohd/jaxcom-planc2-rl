"""FINISH1D round 2 #6: Xilmi AI Blaster waypoint limit + OXCE melee dodge.

Refs: Xilmi AIModule.cpp:2419-2462 (wayPointAction: maxWaypoints = 6 + diff*2, waypoint at previous tile on
terrain collision, BA_RETHINK if target not last waypoint); OXCE TileEngine.cpp:4837-4870 (meleeAttackCalculate,
defense = armor meleeDodge, penalty = clamp(int(defense*arc*backPenalty/4), 0, defense)), BattleItem.cpp:1735-1745
(default script: success = acc - RNG(0,99) - defense + penalty when factions differ; hit if > 0).
"""
import jax
import jax.numpy as jnp
import numpy as np
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL
from jaxcom.mechanics.equipment import blaster_missile_distance_field, blaster_waypoint_count
from jaxcom.mechanics.combat import resolve_melee_attack


def _wp(terrain, s, t):
    s = jnp.array(s, jnp.int32); t = jnp.array(t, jnp.int32)
    d = blaster_missile_distance_field(terrain, s, iters=28)
    return int(blaster_waypoint_count(terrain, d, s, t))


def test_waypoints_open_and_walls():
    # AIModule.cpp:2449-2457: clear line -> only the target waypoint.
    t = jnp.full((16, 16), TILE_OPEN, jnp.int8)
    assert _wp(t, (2, 2), (2, 12)) == 1
    # One wall between them with a gap: path bends -> extra waypoint(s) at the collision point.
    tw = t.at[0:12, 7].set(TILE_FULL_WALL)
    n = _wp(tw, (2, 2), (2, 12))
    assert 2 <= n <= 4
    # Unreachable (sealed) -> no path (AIModule.cpp:2440 empty path -> BA_RETHINK).
    ts = t.at[:, 7].set(TILE_FULL_WALL)
    assert _wp(ts, (2, 2), (2, 12)) == 99


def test_waypoint_limit_formula_serpentine():
    # Serpentine corridor needing many bends: count exceeds 6+2*0 but a high difficulty allows more.
    t = jnp.full((20, 20), TILE_OPEN, jnp.int8)
    for i, c in enumerate(range(2, 18, 2)):
        if i % 2 == 0:
            t = t.at[0:18, c].set(TILE_FULL_WALL)
        else:
            t = t.at[2:20, c].set(TILE_FULL_WALL)
    d = blaster_missile_distance_field(t, jnp.array([10, 0]), iters=28)
    n = int(blaster_waypoint_count(t, d, jnp.array([10, 0]), jnp.array([10, 19]), max_len=60))
    assert n > 6  # beyond Beginner limit 6 + 2*0


def _melee_state(env, params, facing):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    return st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 5])).at[env.max_units // 2].set(jnp.array([5, 6])),
        unit_facing=st.unit_facing.at[env.max_units // 2].set(facing),
    )


def test_melee_dodge():
    env = JaxComEnv(height=12, width=12)
    base = EnvParams(rules=load_openxcom_rules(), enable_exact_melee=True)
    a, v = jnp.int32(0), jnp.int32(env.max_units // 2)
    # victim at (5,6) faces 6 (west, toward attacker at (5,5)) = front; faces 2 = rear.
    for facing in (6, 2):
        st = _melee_state(env, base, facing)
        off = resolve_melee_attack(st, base, a, v, jnp.bool_(False))[0]
        n_arm = 64
        zero = base.replace(enable_oxce_melee_dodge=True, armor_melee_dodge=(0,) * n_arm)
        z = resolve_melee_attack(st, zero, a, v, jnp.bool_(False))[0]
        # vanilla xcom1 meleeDodge 0 -> identical outcome
        assert np.array_equal(np.asarray(off.unit_hp), np.asarray(z.unit_hp))
        assert np.array_equal(np.asarray(off.unit_stun), np.asarray(z.unit_stun))
    # dodge 100 from the front always wins (success = acc - r - 100 <= 0)
    big = base.replace(enable_oxce_melee_dodge=True, armor_melee_dodge=(100,) * 64, armor_melee_dodge_back_penalty=(100,) * 64)
    for k in range(6):
        st = _melee_state(env, base, 6).replace(rng=jax.random.PRNGKey(k))
        r = resolve_melee_attack(st, big, a, v, jnp.bool_(False))[0]
        assert int(r.unit_hp[v]) == int(st.unit_hp[v]) and int(r.unit_stun[v]) == int(st.unit_stun[v])
    # from the rear with backPenalty 1.0: penalty = 100*4*1/4 = defense -> same as no dodge
    st = _melee_state(env, base, 2)
    off = resolve_melee_attack(st, base, a, v, jnp.bool_(False))[0]
    r = resolve_melee_attack(st, big, a, v, jnp.bool_(False))[0]
    assert np.array_equal(np.asarray(off.unit_hp), np.asarray(r.unit_hp))


def test_bot_runs_with_waypoint_limit():
    from jaxcom.bots.brutal_ai import brutal_ai_action
    env = JaxComEnv(height=12, width=12)
    p = EnvParams(rules=load_openxcom_rules(), enable_blaster_waypoints=True, enable_ai_blaster_waypoint_limit=True, difficulty_level=0)
    _, st = env.reset(jax.random.PRNGKey(1), p)
    a = brutal_ai_action(env, jax.random.PRNGKey(2), st, p)
    assert 0 <= int(jnp.ravel(a)[0]) < env.num_actions
