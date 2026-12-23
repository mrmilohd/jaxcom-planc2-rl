"""Brutal AI use of each Core feature vs Xilmi Brutal-OXCE (jaxcom/bots/core_brutal_feat.py, flag core_brutal_feat).

One hand-made position per feature where the C++ choice is clear (line numbers in core_brutal_feat.py)."""
import jax, jax.numpy as jnp, numpy as np, pytest
from jaxcom.bots import core_brutal_feat as F
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.bots.core_brutal_ai import _core_multisource_bfs_i16
from jaxcom.core_config import CORE_PRESETS, make_core_env_params
from jaxcom.mechanics.core_tables import precompute_core_los_bits
from jaxcom.state import TILE_DOOR_CLOSED

Y, X = 20, 8


@pytest.fixture(scope="module", params=[False, True], ids=["rollout", "full_search"])
def base(request):
    """Every behaviour test runs under the rollout Brutal and under the full brutalThink search (core_brutal_full)."""
    env, p = make_core_env_params("core_v4_full")
    p = p.replace(enable_reaction_fire=False, core_brutal_full=request.param)
    _, st = env.reset(jax.random.PRNGKey(0), p)
    return env, p, st


def arena(st, enemies, allies=(), terr=None, **kw):
    """Unit 0 at (Y,X), the listed enemies (slots 8..) and allies (slots 1..) alive, everyone else dead."""
    n, (h, w) = st.unit_alive.shape[0], st.terrain.shape
    terr = jnp.zeros_like(st.terrain) if terr is None else terr
    pos = jnp.stack([jnp.where(jnp.arange(n) < 8, 1, 38), 4 + 4 * (jnp.arange(n) % 8)], 1).astype(st.unit_pos.dtype)
    pos = pos.at[0].set(jnp.array([Y, X]))
    alive = jnp.zeros(n, bool).at[0].set(True)
    for i, e in enumerate(enemies):
        pos = pos.at[8 + i].set(jnp.array(e)); alive = alive.at[8 + i].set(True)
    for i, a in enumerate(allies):
        pos = pos.at[1 + i].set(jnp.array(a)); alive = alive.at[1 + i].set(True)
    grid = jnp.full_like(st.unit_grid, -1).at[pos[:, 0], pos[:, 1]].set(
        jnp.where(alive, jnp.arange(n), -1).astype(st.unit_grid.dtype))
    rep = dict(
        terrain=terr, unit_pos=pos, unit_grid=grid, unit_alive=alive, core_tile_info=None, core_walk_adj=None,
        core_static_score=None, core_los_bits=precompute_core_los_bits(terr), unit_kneeling=jnp.zeros(n, bool),
        visible=jnp.ones_like(st.visible), core_vis_bits=jnp.full_like(st.core_vis_bits, 0xFFFFFFFF),
        unit_facing=jnp.where(jnp.arange(n) < 8, 2, 6).astype(st.unit_facing.dtype),
        unit_tu=st.unit_max_tu, unit_hp=jnp.full(n, 60), unit_max_hp=jnp.full(n, 60),
        unit_morale=jnp.full(n, 100).astype(st.unit_morale.dtype), active_team=jnp.int32(0),
        unit_unconscious=jnp.zeros(n, bool),
    )
    rep.update(kw)
    return st.replace(**rep)


def act(env, p, st, seed=1):
    if p.core_brutal_full:  # fresh brutalThink memory for the hand-built position
        from jaxcom.core_brutal_full import init_mem
        st = st.replace(core_ai_mem=init_mem(env, p, st))
    a = brutal_ai_action(env, jax.random.PRNGKey(seed), st, p)
    a = int(a[0] if isinstance(a, tuple) else a)
    k = env.actions_per_unit
    return (a // k, a % k) if a != env.end_turn_action else (None, "end")


def slots(env):
    n = env.units_per_team
    return dict(reload=11 + 4 * n, flare=12 + 4 * n, melee=13 + 4 * n, medikit=14 + 4 * n, prox=15 + 4 * n,
                he=range(11 + 3 * n, 11 + 4 * n), kneel=10)


def test_flag_default_off_and_v4_on():
    assert make_core_env_params("core_hard")[1].core_brutal_feat is False
    for name in CORE_PRESETS:
        if name.startswith("core_v4"):
            assert make_core_env_params(name)[1].core_brutal_feat is True, name


def test_reload_only_when_empty(base):  # BattleUnit.cpp:3676 / 4178
    env, p, st = base; S = slots(env)
    empty = arena(st, [(Y, X + 12)], unit_ammo=st.unit_ammo.at[0].set(0))
    if p.core_brutal_full and p.core_brutal_cpp_info:
        # C++: think() reloads automatically (15 TU) and AIModule then acts in the same decision: never a RELOAD action
        u, a = act(env, p, empty)
        assert a != S["reload"]
        from jaxcom.core_brutal_full import cpp_auto_reload
        s2, did = cpp_auto_reload(empty, p, 0)
        assert bool(did) and int(s2.unit_ammo[0]) > 0 and int(s2.unit_tu[0]) == int(empty.unit_tu[0]) - 15
        # AI think step, not a game rule: a plain env.step (scripted / RL / game judge) never auto-reloads;
        # env.step(..., brutal_think=True) (action from the Brutal policy) persists the reload in the state.
        turn = jnp.int32(0 * env.actions_per_unit + 8)
        sp = env.step(jax.random.PRNGKey(0), empty, turn, p)[1]
        assert int(sp.unit_ammo[0]) == 0
        sb = env.step(jax.random.PRNGKey(0), empty, turn, p, brutal_think=True)[1]
        assert int(sb.unit_ammo[0]) > 0 and int(sb.unit_tu[0]) <= int(empty.unit_tu[0]) - 15
        sr = env.step(jax.random.PRNGKey(0), empty, turn, p, brutal_think=False)[1]
        assert int(sr.unit_ammo[0]) == 0
        # no TU for the reload: still nothing to do but not a RELOAD
        low = empty.replace(unit_tu=empty.unit_tu.at[0].set(10))
        assert act(env, p, low)[1] != S["reload"]
    else:
        assert act(env, p, empty) == (0, S["reload"])
    part = arena(st, [(Y, 38)], unit_ammo=st.unit_ammo.at[0].set(1), visible=jnp.zeros_like(st.visible),
                 core_vis_bits=jnp.zeros_like(st.core_vis_bits))
    assert act(env, p, part)[1] != S["reload"]


def test_medikit_never(base):  # medikit_think is self-only; Core medikit cannot target self
    env, p, st = base; S = slots(env)
    s = arena(st, [(Y, 38)], allies=[(Y + 1, X)], unit_wounds=st.unit_wounds.at[1].set(3),
              unit_hp=jnp.full(st.unit_hp.shape, 60).at[1].set(10))
    assert bool(env.get_action_mask(s, p)[S["medikit"]])
    for seed in range(4):
        assert act(env, p, s, seed)[1] != S["medikit"]


def test_flare_never(base):  # brutalThink throws no flares
    env, p, st = base; S = slots(env)
    pn = p.replace(core_night=True, world_shade=12)
    s = arena(st, [(Y, 38)], unit_flares=st.unit_flares.at[0].set(2), visible=jnp.zeros_like(st.visible),
              core_vis_bits=jnp.zeros_like(st.core_vis_bits))
    for seed in range(4):
        assert act(env, pn, s, seed)[1] != S["flare"]


def test_stun_rod_scored_like_a_weapon(base):  # 4602-4686 + 5191-5345: melee beats a snap shot next to the enemy
    env, p, st = base; S = slots(env)
    # Enemy armor 70: every rifle mode scores (2*power - 70)/2 <= 0; the stun rod (130 - 70)/2 * TU/cost / 2 > 0.
    s = arena(st, [(Y, X + 1)], unit_he_grenades=jnp.zeros_like(st.unit_he_grenades),
              unit_armor=jnp.full_like(st.unit_armor, 70))
    m = env.get_action_mask(s, p)
    assert bool(m[S["melee"]])
    assert act(env, p, s) == (0, S["melee"])
    # Unarmored enemy: auto fire (3 shots x TU / 35%) outscores the rod, and C++ takes the higher score -> no melee
    assert act(env, p, s.replace(unit_armor=jnp.zeros_like(st.unit_armor)))[1] != S["melee"]


def test_grenade_efficacy_rule():  # brutalExplosiveEfficacy 5419-5501
    from types import SimpleNamespace
    e_pos = jnp.array([[20, 20], [20, 21], [21, 20], [0, 0]]); known = jnp.array([True, True, True, False])
    d = jnp.sqrt(jnp.sum((e_pos[:, None] - e_pos[None]) ** 2, -1).astype(jnp.float32))
    a_pos = jnp.array([[20, 8], [20, 22], [5, 5], [5, 6]]); legal = jnp.ones(4, bool)
    args = (jnp.array([20, 8]), e_pos, known, d, jnp.ones((4, 4), bool), a_pos)
    rules = SimpleNamespace(he_grenade_power=50); neg = jnp.float32(-1e5)
    with_ally = F.he_scores(*args, jnp.array([True, True, False, False]), 0, 60, 60, 0, legal, rules, neg, 5.0)
    no_ally = F.he_scores(*args, jnp.array([True, False, False, False]), 0, 60, 60, 0, legal, rules, neg, 5.0)
    # 3 enemies in radius, one ally next to them: 1 + 2*(5-0.5)/5 - 1 > 0, still worth it; without the ally higher
    assert float(no_ally[0]) > float(with_ally[0]) > 0
    assert float(no_ally[3]) == float(neg)  # unknown target
    lone = F.he_scores(jnp.array([20, 18]), e_pos[:1], known[:1], d[:1, :1], jnp.ones((1, 1), bool), jnp.array([[20, 18]]),
                       jnp.array([True]), 0, 60, 60, 0, legal[:1], rules, neg, 5.0)
    # thrower 2 tiles from a lone target: 1 - (5 - 2/2)/5 = 0.2 > 0 -> still thrown; 0 tiles would be 1 - 1 = 0 -> not
    assert float(lone[0]) > 0
    self_tile = F.he_scores(jnp.array([20, 20]), e_pos[:1], known[:1], d[:1, :1], jnp.ones((1, 1), bool), jnp.array([[20, 20]]),
                            jnp.array([True]), 0, 60, 60, 0, legal[:1], rules, neg, 5.0)
    assert float(self_tile[0]) == float(neg)


def test_grenade_on_cluster(base):
    env, p, st = base; S = slots(env)
    # Armor 70 makes every rifle shot worthless (score 0); the HE throw (under armor 0) on a cluster of 3 is > 0.
    s = arena(st, [(Y, X + 10), (Y + 1, X + 10), (Y - 1, X + 10)], unit_he_grenades=st.unit_he_grenades.at[0].set(1),
              unit_armor=jnp.full_like(st.unit_armor, 70))
    assert bool(env.get_action_mask(s, p)[S["he"][0]:S["he"][-1] + 1].any())
    u, a = act(env, p, s)
    assert u == 0 and a in S["he"], (u, a)


def test_kneel_only_before_aimed_or_auto(base):  # 3560-3564
    env, p, st = base; S = slots(env)
    s = arena(st, [(Y, X + 14)], unit_he_grenades=jnp.zeros_like(st.unit_he_grenades))
    u, a = act(env, p, s)
    low = s.replace(unit_tu=s.unit_tu.at[0].set(20))
    assert act(env, p, low)[1] != S["kneel"]
    if a == S["kneel"]:
        return
    assert a in range(11, 11 + 3 * env.units_per_team)  # shot without kneeling only when snap wins


def test_known_mine_avoided():  # isPathToPositionSave 4881-4946
    from types import SimpleNamespace
    pm = jnp.full((5, 5), -1, jnp.int8).at[1, 1].set(0).at[2, 2].set(1).at[3, 3].set(1)
    vis = jnp.zeros((2, 5, 5), bool).at[0, 3, 3].set(True)
    st = SimpleNamespace(prox_mine=pm, visible=vis)
    ys = jnp.array([1, 2, 3, 0]); xs = jnp.array([1, 2, 3, 0])
    np.testing.assert_array_equal(np.asarray(F.known_mine_danger(st, 0, ys, xs)), [90, 0, 90, 0])


def test_energy_zero_no_walk(base):  # 3355-3360, 3614-3621
    env, p, st = base
    s = arena(st, [(Y, 38)], unit_energy=jnp.zeros_like(st.unit_energy), visible=jnp.zeros_like(st.visible),
              core_vis_bits=jnp.zeros_like(st.core_vis_bits))
    u, a = act(env, p, s)
    assert not (u == 0 and a in range(8))


def test_own_morale_ignored(base):  # brutalThink never reads own morale
    env, p, st = base
    s = arena(st, [(Y + 3, X + 9)], terr=jnp.zeros_like(st.terrain).at[Y + 1, X + 2].set(1))
    lo = s.replace(unit_morale=s.unit_morale.at[0].set(30))
    assert act(env, p, s) == act(env, p, lo)


def test_doors_walkable_in_distance_field():
    terr = jnp.zeros((10, 10), jnp.uint8).at[:, 5].set(2).at[4, 5].set(TILE_DOOR_CLOSED)
    seed = jnp.zeros((10, 10), bool).at[4, 9].set(True)
    old = _core_multisource_bfs_i16(seed, terr, None, 24)
    new = F.door_bfs(seed, terr, None, 24)
    assert int(old[4, 0]) >= 20000 and int(new[4, 0]) == 90


def test_unconscious_enemy_not_targeted(base):  # brutalValidTarget: isOut
    env, p, st = base; S = slots(env)
    s = arena(st, [(Y, X + 1)])
    s = s.replace(unit_alive=s.unit_alive.at[8].set(False), unit_unconscious=s.unit_unconscious.at[8].set(True))
    u, a = act(env, p, s)
    assert a != S["melee"] and not (isinstance(a, int) and 11 <= a < 11 + 4 * env.units_per_team)
