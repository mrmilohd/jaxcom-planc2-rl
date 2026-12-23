"""core_exact_sight against a plain-Python model of _unitsSpottedThisTurn (UnitWalkBState.cpp:202-226)."""
import jax, jax.numpy as jnp, numpy as np

from jaxcom.core_config import CORE_PRESETS, make_core_env_params
from jaxcom.mechanics import core_tables as T

N = 4
ENV, P = make_core_env_params("core_v4_rf_sight", height=20, width=20, units_per_team=N, map_gen="buildings", core_exact_morale=False)
OLD = P.replace(core_exact_sight=False)
_, ST = jax.jit(ENV.reset)(jax.random.PRNGKey(3), P)
K = ENV.actions_per_unit
END = ENV.end_turn_action
STEP = {f: jax.jit(lambda k, s, a, p=p: ENV.step(k, s, a, p, return_obs=False)[1]) for f, p in ((True, P), (False, OLD))}


def scene(pos, facing):
    pos = jnp.asarray(pos, jnp.int32)
    fac = jnp.asarray(facing, ST.unit_facing.dtype)
    terr = jnp.zeros_like(ST.terrain)
    los = T.precompute_core_los_bits(terr)
    info, adj, sc = T.precompute_core_tile_tables(terr, ST.light_map, False, los)
    uv = T.unit_fov_bits(los, pos[:, 0] * 20 + pos[:, 1], fac, ST.unit_alive, 20, 20, core_lit_bits=ST.core_lit_bits, is_night=False)
    tv = T.team_vis_bits_from_units(uv, ST.unit_team, ST.unit_alive)
    vis = T.unpack_bits_hw(tv, 20, 20)
    grid = jnp.full_like(ST.unit_grid, -1).at[pos[:, 0], pos[:, 1]].set(jnp.arange(2 * N, dtype=ST.unit_grid.dtype))
    from jaxcom.mechanics import core_sight as S
    ever = vis[:, pos[:, 0], pos[:, 1]] & (ST.unit_team[None, :] != jnp.arange(2)[:, None])
    s = ST.replace(terrain=terr, unit_pos=pos, unit_facing=fac, unit_grid=grid, core_los_bits=los, core_tile_info=info, core_walk_adj=adj,
                   core_static_score=sc, core_unit_vis_bits=uv, core_vis_bits=tv, visible=vis, unit_visible=T.unpack_bits_hw(uv, 20, 20),
                   unit_spotted_ever=ever, unit_hp=ST.unit_hp * 0 + 5000, unit_reactions=ST.unit_reactions.at[N:].set(5000).at[:N].set(1))
    return S.init_fields(s)


# unit 0 walks east past the west edge of nothing: the enemy 4 (facing it, huge reactions) stands south-east of it
def test_per_unit_not_per_team():
    # Unit 1 already sees enemy 4, so the team "knows" it. Unit 0 faces north, walks east and sees it for the first time.
    pos = [[10, 5], [10, 3], [0, 0], [0, 1], [10, 12], [19, 0], [19, 1], [19, 2]]
    s = scene(pos, [0, 2, 0, 0, 6, 4, 4, 4])
    assert bool(s.unit_spotted_ever[0, 4]) and int(s.core_spotted_turn[0]) == 0 and int(s.core_spotted_turn[1]) == 1 << 4
    k = jax.random.PRNGKey(0)
    rs = lambda a, b: int(a.stats.reaction_shots[1] - b.stats.reaction_shots[1])
    new, old = STEP[True](k, s, jnp.int32(2)), STEP[False](k, s, jnp.int32(2))
    print("first sight by this unit: RF shots new", rs(new, s), "old", rs(old, s))
    assert rs(new, s) == 0 and rs(old, s) > 0
    # the same unit's next step is no longer a new sighting -> it is fired at
    n2 = STEP[True](k, new, jnp.int32(2))
    assert rs(n2, new) > 0


def test_list_is_per_turn():
    pos = [[10, 5], [0, 2], [0, 0], [0, 1], [10, 12], [19, 0], [19, 1], [19, 2]]
    s = scene(pos, [0, 0, 0, 0, 6, 4, 4, 4])
    k = jax.random.PRNGKey(1)
    s1 = STEP[True](k, s, jnp.int32(2))                      # sees unit 4
    assert int(s1.core_spotted_turn[0]) == 1 << 4
    s2 = STEP[True](k, STEP[True](k, s1, jnp.int32(END)), jnp.int32(END))
    assert int(s2.active_team) == 0 and int(s2.core_spotted_turn[0]) == 1 << 4      # still in view: not new
    away = STEP[True](k, s1.replace(unit_facing=s1.unit_facing.at[0].set(7)), jnp.int32(8))   # turns away, then a round passes
    back = STEP[True](k, STEP[True](k, away, jnp.int32(END)), jnp.int32(END))
    assert int(back.core_spotted_turn[0]) == 0
    s3 = STEP[True](k, back, jnp.int32(2))                   # seen before, but not this turn: new again, no RF
    assert int(s3.stats.reaction_shots[1]) == int(back.stats.reaction_shots[1])
    o3 = STEP[False](k, back, jnp.int32(2))
    assert int(o3.stats.reaction_shots[1]) > int(back.stats.reaction_shots[1])


def test_random_play_matches_python_model():
    """Replay 12 games: a walk draws no RF exactly when the model calls it a new sighting, and the lists agree."""
    B, L = 12, 160
    def roll(key):
        _, s = ENV.reset(key, P)
        s = s.replace(unit_hp=s.unit_hp * 0 + 5000)
        def f(s, k):
            a = jax.random.categorical(k, jnp.where(ENV.get_action_mask(s, P), 0.0, -1e9).at[END].add(-2.0))
            s2 = ENV.step(k, s, a, P, return_obs=False)[1]
            return s2, (jnp.where(s2.active_team != s.active_team, END, a), s.active_team, s2.unit_visible[:, s2.unit_pos[:, 0], s2.unit_pos[:, 1]], s2.unit_alive, s2.core_spotted_turn,
                        s2.stats.reaction_shots.sum() - s.stats.reaction_shots.sum())
        v0 = s.unit_visible[:, s.unit_pos[:, 0], s.unit_pos[:, 1]]
        return v0, jax.lax.scan(f, s, jax.random.split(key, L))[1]
    v0, (act, team, see, alive, lst, rf) = jax.tree_util.tree_map(np.asarray, jax.jit(jax.vmap(roll))(jax.random.split(jax.random.PRNGKey(9), B)))
    side = np.arange(2 * N) // N
    foe = side[:, None] != side[None, :]
    news = repeats = 0
    for b in range(B):
        seen = [set(np.nonzero(v0[b][u] & foe[u])[0]) for u in range(2 * N)]
        for t in range(L):
            now = [set(np.nonzero(see[b, t][u] & foe[u] & alive[b, t])[0]) if alive[b, t][u] else set() for u in range(2 * N)]
            a = int(act[b, t])
            if a == END:
                nxt = 1 - int(team[b, t])
                seen = [now[u] if side[u] == nxt else seen[u] | now[u] for u in range(2 * N)]
            else:
                u = a // K + N * int(team[b, t])
                if a % K < 8:
                    fresh = now[u] - seen[u]
                    if fresh:
                        news += 1
                        assert rf[b, t] == 0
                    elif rf[b, t]:
                        repeats += 1
                seen = [seen[u] | now[u] for u in range(2 * N)]
            got = [{e for e in range(2 * N) if (int(lst[b, t][u]) >> e) & 1} for u in range(2 * N)]
            assert got == seen, (b, t)
    print("new sightings", news, "walks with RF", repeats)
    assert news > 10 and repeats > 0


def test_presets():
    for name in CORE_PRESETS:
        p = make_core_env_params(name, height=40, width=40)[1]
        assert p.core_exact_sight == name.startswith("core_v4_"), name
