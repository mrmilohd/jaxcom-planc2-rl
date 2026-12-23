"""core_exact_morale against numbers computed from the OpenXcom C++ rules (see core_morale.py for file:line)."""
import jax, jax.numpy as jnp, numpy as np, pytest

from jaxcom.core_config import CORE_PRESETS, make_core_env_params
from jaxcom.mechanics import core_morale as M

N = 4


def _mk(preset="core_v4_morale", **kw):
    env, p = make_core_env_params(preset, height=20, width=20, units_per_team=N, map_gen="buildings", **kw)
    _, st = jax.jit(env.reset)(jax.random.PRNGKey(3), p)
    return env, p, st


ENV, P, ST = _mk()
STEP = jax.jit(lambda k, s, a: ENV.step(k, s, a, P, return_obs=False)[1:4])
MASK = jax.jit(lambda s: ENV.get_action_mask(s, P))


def _open(st, pos, facing=None):
    """Empty map with the units at pos, all Core tables rebuilt."""
    from jaxcom.mechanics import core_tables as T
    terr = jnp.zeros_like(st.terrain)
    pos = jnp.asarray(pos, jnp.int32)
    fac = st.unit_facing if facing is None else jnp.asarray(facing, st.unit_facing.dtype)
    los = T.precompute_core_los_bits(terr)
    info, adj, sc = T.precompute_core_tile_tables(terr, st.light_map, False, los)
    uv = T.unit_fov_bits(los, pos[:, 0] * 20 + pos[:, 1], fac, st.unit_alive, 20, 20, core_lit_bits=st.core_lit_bits, is_night=False)
    tv = T.team_vis_bits_from_units(uv, st.unit_team, st.unit_alive)
    grid = jnp.full_like(st.unit_grid, -1).at[pos[:, 0], pos[:, 1]].set(jnp.arange(2 * N, dtype=st.unit_grid.dtype))
    return st.replace(terrain=terr, unit_pos=pos, unit_facing=fac, unit_grid=grid, core_los_bits=los, core_tile_info=info,
                      core_walk_adj=adj, core_static_score=sc, core_unit_vis_bits=uv, core_vis_bits=tv,
                      visible=T.unpack_bits_hw(tv, 20, 20), unit_visible=T.unpack_bits_hw(uv, 20, 20))


FAR = [[2, 2], [2, 6], [2, 10], [2, 14], [17, 2], [17, 6], [17, 10], [17, 14]]


def test_panic_probabilities_match_cpp():
    k = 20000
    f = jax.jit(jax.vmap(lambda key, m: M.begin_turn(
        ST.replace(rng=key, unit_morale=jnp.full((2 * N,), m, ST.unit_morale.dtype)), P, jnp.int32(0)), in_axes=(0, None)))
    for m in (0, 20, 39, 45, 49, 50, 80):
        o = f(jax.random.split(jax.random.PRNGKey(m), k), m)
        pan = np.asarray(o.unit_panicked)[:, :N]
        kind = np.asarray(o.core_panic_kind)[:, :N]
        p = max(0, 100 - 2 * m) / 100
        n = pan.size
        for got, want in ((pan.mean(), p), ((kind == M.BERSERK).mean(), p * 34 / 101),
                          ((kind == M.FLEE).mean(), p * 67 / 101 * 51 / 101)):
            print(f"morale {m}: got {got:.4f} C++ {want:.4f}")
            assert abs(got - want) <= 4.5 * np.sqrt(max(want * (1 - want), 1e-9) / n) + 1e-9
        mo = np.asarray(o.unit_morale)[:, :N]
        assert (mo == np.where(pan, m + 15, m)).all()                       # +15 only after a panic, no regeneration
        frozen = pan & (kind == 0)
        assert (np.asarray(o.unit_tu)[:, :N][frozen] == 0).all()
        assert not np.asarray(o.unit_panicked)[:, N:].any()


def test_end_turn_replaces_the_old_regen():
    envh, ph, sth = _mk("core_hard")
    end = jnp.int32(ENV.end_turn_action)
    s1 = STEP(jax.random.PRNGKey(0), ST.replace(unit_morale=ST.unit_morale * 0 + 60), end)[0]
    s0 = jax.jit(lambda s: envh.step(jax.random.PRNGKey(0), s, end, ph, return_obs=False)[1])(sth.replace(unit_morale=sth.unit_morale * 0 + 60))
    assert np.asarray(s1.unit_morale)[N:].tolist() == [60] * N
    assert np.asarray(s0.unit_morale)[N:].tolist() == [70] * N


def _cpp_casualties(m, alive, team, brav, killed, killer):
    m = [int(x) for x in m]
    ch = lambda u, d: m.__setitem__(u, min(100, max(0, m[u] + d)))
    for k in range(len(m)):
        if not killed[k]:
            continue
        if killer >= 0:
            ch(killer, 20 if team[killer] != team[k] else -20)
        for u in range(len(m)):
            if alive[u] and not killed[u]:
                ch(u, -(100 * 200 * ((110 - int(brav[u])) // 10) // 100 // 100) if team[u] == team[k] else 10)
    return m


def test_casualty_and_hit_morale_match_cpp():
    r = np.random.default_rng(0)
    f = jax.jit(lambda m, a, b, k, i: M.casualty_morale(m, ST.replace(unit_alive=a, unit_bravery=b), k, i))
    team = np.asarray(ST.unit_team)
    for _ in range(200):
        m, a = r.integers(0, 101, 2 * N), r.random(2 * N) < 0.9
        b = r.choice([10, 30, 60, 80, 100], 2 * N)
        k = a & (r.random(2 * N) < 0.3)
        i = int(r.integers(-1, 2 * N))
        got = np.asarray(f(jnp.asarray(m, jnp.int32), jnp.asarray(a), jnp.asarray(b, jnp.int32), jnp.asarray(k), i))
        want = np.array(_cpp_casualties(m, a, team, b, k, i))
        live = a & ~k
        assert (got[live] == want[live]).all()
    for d in (0, 1, 7, 19, 40):
        assert int(M.hit_morale(ST.unit_morale * 0 + 90, ST, 1, jnp.int32(d))[1]) == 90 - d * 5 // 10


def test_bullet_uses_damage_based_loss():
    from jaxcom.mechanics.combat import resolve_single_bullet
    s = _open(ST, FAR).replace(unit_hp=ST.unit_hp * 0 + 200, unit_morale=ST.unit_morale * 0 + 90)
    f = jax.jit(jax.vmap(lambda k: resolve_single_bullet(s.replace(rng=k), P, jnp.int32(0), jnp.int32(4), jnp.int32(100),
                                                         jnp.int32(30), jnp.bool_(False), jnp.bool_(True))))
    o, d, _ = f(jax.random.split(jax.random.PRNGKey(1), 200))
    assert (np.asarray(o.unit_morale)[:, 4] == 90 - np.asarray(d) * 5 // 10).all()
    assert (np.asarray(d) == 0).any() and (np.asarray(d) > 0).any()


def _pend(s, u, kind):
    """State whose unit u starts its panic on the next advance()."""
    s = s.replace(core_panic_kind=s.core_panic_kind.at[u].set(kind), unit_panicked=s.unit_panicked.at[u].set(True))
    return M.advance(s, s, P, N, jnp.bool_(True))


def _run(s, key):
    """Step with a wrong action until no forced step is pending; returns the visited states."""
    out = []
    while int(s.core_panic_ctl[0]) >= 0:
        m = np.asarray(MASK(s))
        assert m.sum() == 1 and not m[-1]
        key, k = jax.random.split(key)
        s = STEP(k, s, jnp.int32(ENV.end_turn_action))[0]
        out.append(s)
        assert len(out) < 40
    return out


def test_flee_runs_drops_weapon_and_ends_with_no_tu():
    lens = []
    for seed in range(12):
        s0 = _open(ST, FAR).replace(rng=jax.random.PRNGKey(seed), team_step_count=jnp.int32(7))
        s1 = jax.jit(_pend, static_argnums=(1, 2))(s0, 1, M.FLEE)
        path = [int(d) for d in np.asarray(s1.core_panic_path) if d >= 0]
        tr = _run(s1, jax.random.PRNGKey(100 + seed))
        p0, pe = np.asarray(s0.unit_pos[1]), np.asarray(tr[-1].unit_pos[1])
        want, tu = p0.copy(), int(s0.unit_tu[1])
        for d in path:
            c = 6 if d % 2 else 4
            if tu < c:
                break
            tu -= c
            want = want + [M._DY[d], M._DX[d]]
        assert (pe == want).all() and (pe != p0).any() and np.abs(pe - p0).max() <= 5
        assert len(path) == np.abs(sum(np.array([M._DY[d], M._DX[d]]) for d in path)).max()      # cheapest path on open ground
        e = tr[-1]
        assert int(e.unit_tu[1]) == 0 and int(e.unit_ammo[1]) == 0 and int(e.core_panic_kind[1]) == 0
        assert int(e.active_team) == 0 and int(e.team_step_count) == 7
        lens.append(len(tr))
    assert len(set(lens)) > 1


def test_flee_target_is_uniform_and_retries_20_times():
    s = _open(ST, [[10, 10], [0, 0], [0, 19], [19, 0], [19, 19], [0, 9], [19, 9], [9, 0]])
    wk = s.core_walk_adj.at[:, :].set(0).at[10, 10].set(1 << 2)                # only one reachable tile, to the east
    f = jax.jit(jax.vmap(lambda k, a: M.flee_path(k, s.replace(core_walk_adj=a), jnp.int32(0)), in_axes=(0, None)))
    one = np.asarray(f(jax.random.split(jax.random.PRNGKey(0), 20000), wk))
    want = 1 - (120 / 121) ** 20
    print("one reachable tile:", (one[:, 0] == 2).mean(), "C++", want)
    assert abs((one[:, 0] == 2).mean() - want) < 0.012
    allp = np.asarray(f(jax.random.split(jax.random.PRNGKey(1), 20000), s.core_walk_adj))
    end = np.zeros((11, 11))
    for row in allp:
        q = np.array([5, 5])
        for d in row[row >= 0]:
            q = q + [M._DY[d], M._DX[d]]
        end[q[0], q[1]] += 1
    assert end[5, 5] == 0 and (end.sum() == 20000)
    e = end.reshape(-1)[np.arange(121) != 60]
    assert ((e - 20000 / 120) ** 2 / (20000 / 120)).sum() < 180                # chi2, 119 dof


def _cpp_berserk(tu, cost, rounds, ammo, turn0):
    """UnitPanicBState::think with a visible enemy that survives."""
    shots, turn = 0, turn0
    for _ in range(10):
        if tu < cost or ammo <= 0:
            break
        if tu >= cost + turn:
            tu -= cost + turn
            ammo -= min(rounds, ammo)
            shots += 1
        else:
            tu -= turn
        turn = 0
    return shots, ammo


@pytest.mark.parametrize("facing", [4, 2, 0])
def test_berserk_fires_at_nearest_visible_enemy(facing):
    pos = [[5, 5], [2, 18], [2, 19], [3, 19], [9, 5], [18, 18], [19, 18], [19, 19]]
    s0 = _open(ST, pos, [facing] + [0] * 7).replace(unit_hp=ST.unit_hp * 0 + 5000)
    wid = int(s0.unit_weapon_id[0])
    R = P.rules
    auto = int(R.weapon_tu_auto[wid]) > 0
    cost = int(s0.unit_max_tu[0]) * int(R.weapon_tu_auto[wid] if auto else R.weapon_tu_snap[wid]) // 100
    s1 = jax.jit(_pend, static_argnums=(1, 2))(s0, 0, M.BERSERK)
    tr = _run(s1, jax.random.PRNGKey(5))
    e = tr[-1]
    assert int(e.unit_tu[0]) == 0
    assert int(e.stats.reaction_shots[1]) == int(s0.stats.reaction_shots[1])   # no reaction fire during a berserk
    if facing == 4:                                                            # enemy seen from the start: exact count
        shots, ammo = _cpp_berserk(int(s0.unit_tu[0]), cost, int(R.weapon_auto_shots[wid]) if auto else 1, int(s0.unit_ammo[0]), 0)
        got = int(e.stats.auto_shots[0] + e.stats.snap_shots[0] - s0.stats.auto_shots[0] - s0.stats.snap_shots[0])
        print("berserk shots", got, "C++", shots)
        assert (got, int(e.unit_ammo[0])) == (shots, ammo) and shots >= 1


def test_berserk_can_hit_a_friend_and_earns_no_credit():
    pos = [[5, 5], [7, 5], [19, 0], [18, 0], [0, 19], [0, 18], [1, 19], [1, 18]]
    s0 = _open(ST, pos, [4] * 8).replace(unit_firing=ST.unit_firing * 0 + 500, unit_hp=ST.unit_hp * 0 + 500)
    kind = s0.core_panic_kind.at[0].set(M.BERSERK)
    ctl = jnp.array([0, 11, 1, 4, 0, 0, 0, 0, 0], jnp.int32)
    f = jax.jit(jax.vmap(lambda k: ENV.step(k, s0.replace(core_panic_kind=kind, core_panic_ctl=ctl), jnp.int32(0), P, return_obs=False)[1:3]))
    o, r = f(jax.random.split(jax.random.PRNGKey(2), 64))
    lost = 500 - np.asarray(o.unit_hp)[:, 1]
    assert (lost > 0).any() and (np.asarray(o.stats.damage_dealt)[:, 0] == 0).all()
    # core_ballistics_v4 (on in every v4 preset) books a friendly hit as no credit, so it must never pay.
    assert (np.asarray(r)[lost > 0, 0] <= 0).all()


def test_play_smoke_and_presets():
    for name in CORE_PRESETS:
        on = make_core_env_params(name, height=40, width=40)[1].core_exact_morale if name.startswith("core_") else None
        assert on == name.startswith("core_v4_"), name
    def roll(key):
        s = ST.replace(unit_morale=ST.unit_morale * 0 + 15)
        def f(c, k):
            s, forced = c
            a = jax.random.categorical(k, jnp.where(ENV.get_action_mask(s, P), 0.0, -1e9))
            _, s2, r, d, _ = ENV.step(k, s, a, P, return_obs=False)
            return (s2, forced + (s.core_panic_ctl[0] >= 0)), (jnp.isfinite(r).all(), (s2.unit_tu >= 0).all(), (s2.unit_ammo >= 0).all(),
                    jnp.sum(s2.unit_grid >= 0) == jnp.sum(s2.unit_alive))
        (s, forced), ok = jax.lax.scan(f, (s, 0), jax.random.split(key, 300))
        return forced, s.turn_count, jax.tree_util.tree_map(jnp.all, ok)
    forced, turns, ok = jax.jit(jax.vmap(roll))(jax.random.split(jax.random.PRNGKey(0), 16))
    assert all(bool(jnp.all(o)) for o in ok)
    assert int(forced.sum()) > 50 and int(turns.min()) > 2


def test_reaction_fire_hits_and_stops_the_run():
    pos = [[10, 10], [0, 0], [0, 1], [0, 2], [10, 2], [2, 10], [18, 10], [10, 18]]      # enemies on all four sides, facing in
    s0 = _open(ST, pos, [0, 0, 0, 0, 2, 4, 0, 6])
    s0 = s0.replace(unit_hp=s0.unit_hp * 0 + 5000, unit_reactions=s0.unit_reactions.at[N:].set(5000).at[:N].set(1))
    s1 = jax.jit(_pend, static_argnums=(1, 2))(s0, 0, M.FLEE)
    assert int((s1.core_panic_path >= 0).sum()) > 1
    tr = _run(s1, jax.random.PRNGKey(0))
    assert len(tr) == 1 and int(tr[0].stats.reaction_shots[1]) > int(s0.stats.reaction_shots[1])
    assert int(tr[0].unit_tu[0]) == 0
