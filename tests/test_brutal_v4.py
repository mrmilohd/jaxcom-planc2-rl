"""Behaviour of the v4 Core fire / Brutal rules, measured through env.step and brutal_ai_action."""
import jax, jax.numpy as jnp, numpy as np, pytest
from jaxcom.bots import core_brutal_v4 as B
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.core_config import CORE_PRESETS, make_core_env_params
from jaxcom.mechanics import core_fire_v4 as F
from jaxcom.mechanics.combat import resolve_fire_action
from jaxcom.mechanics.core_tables import precompute_core_los_bits, unpack_bits_hw
from jaxcom.state import MODE_AIMED

SNIPER, ACC = 1, 39  # sniper aimed shot: 30 firing x 130%, no range dropoff
Y, X = 20, 8


@pytest.fixture(scope="module")
def base():
    env, p = make_core_env_params("core_v4_brutal")
    p = p.replace(enable_reaction_fire=False)
    _, st = env.reset(jax.random.PRNGKey(0), p)
    return env, p, st


def arena(st, d, kind="open", friend=None):
    """Unit 0 (sniper, 39% aimed accuracy) at (Y,X), enemy 8 d tiles east; the rest of the squad far away."""
    n, (h, w) = st.unit_alive.shape[0], st.terrain.shape
    terr = jnp.zeros_like(st.terrain)
    if kind == "cover": terr = terr.at[Y, X + d - 1].set(1)
    if kind == "wall": terr = terr.at[Y - 3:Y + 4, X + max(1, d // 2)].set(2)
    pos = jnp.stack([jnp.where(jnp.arange(n) < 8, 1, 38), 4 + 4 * (jnp.arange(n) % 8)], 1).astype(st.unit_pos.dtype)
    pos = pos.at[0].set(jnp.array([Y, X])).at[8].set(jnp.array([Y, X + d]))
    if friend: pos = pos.at[1].set(jnp.array(friend))
    grid = jnp.full_like(st.unit_grid, -1).at[pos[:, 0], pos[:, 1]].set(jnp.arange(n, dtype=st.unit_grid.dtype))
    return st.replace(
        terrain=terr, unit_pos=pos, unit_grid=grid, core_tile_info=None, core_walk_adj=None, core_static_score=None,
        core_los_bits=precompute_core_los_bits(terr), unit_kneeling=jnp.zeros(n, bool),
        visible=jnp.ones_like(st.visible), core_vis_bits=jnp.full_like(st.core_vis_bits, 0xFFFFFFFF),
        unit_weapon_id=st.unit_weapon_id.at[0].set(SNIPER), unit_ammo=st.unit_ammo.at[0].set(5),
        unit_firing=st.unit_firing.at[0].set(30), unit_hp=jnp.full(n, 200), unit_max_hp=jnp.full(n, 200),
        active_team=jnp.int32(0),
    )


def step_rate(env, p, st, n=1500):
    """Share of aimed shots by env.step that hit the target; None when the step refuses the shot."""
    if not bool(env.get_action_mask(st, p)[19]): return None
    f = jax.jit(jax.vmap(lambda k: env.step(k, st.replace(rng=k), jnp.int32(19), p)[1]))
    s = f(jax.random.split(jax.random.PRNGKey(5), n))
    assert (s.stats.shots_fired[:, 0] - st.stats.shots_fired[0] == 1).all()
    return float((s.stats.shots_hit[:, 0] - st.stats.shots_hit[0]).mean())


def cpp_rate(d, cover, n=1500, seed=0):
    """Independent numpy transcription of OXCE Projectile::applyAccuracy (spread mode 1, integer voxels), traced voxel
    by voxel against a 22-high, radius-3 body (loftemps 3) and 12-high cover on the tile before it."""
    rng = np.random.default_rng(seed); D = 16 * d
    # canTargetUnit scan order (TileEngine.cpp:2354): first height whose undeviated line clears the cover tile
    edge = [D - 24.0, D - 8.0]
    aim = next(11 + o for o in (0, -2, 2, -4, 4, -6, 6, -8, 8) if not cover or all(18 + (11 + o - 18) * e / D > 12 for e in edge))
    acc = ACC / 100; hits = 0
    for _ in range(n):
        xy = int(D * 0.839); dz = abs(18 - aim); zs = xy // 2 + dz if xy <= dz else xy + dz // 2
        dev = int(rng.integers(0, 101) - acc * 100); dev = max(1, int(zs * (dev + 50 if dev >= 0 else dev + 10) / 200)); first = True
        for _ in range(15):
            a, b = rng.integers(0, dev + 1, 2) - dev // 2
            if a * a + b * b <= (dev // 2) ** 2: break
            if first: dev, first = int(dev * 0.85), False
        z1 = aim + rng.integers(0, dev // 2 + 1) / 2 - dev / 8
        t = np.arange(1, 640) / np.hypot(D + a, b); x, y, z = t * (D + a), t * b, 18 + t * (z1 - 18)
        body = ((x - D) ** 2 + y ** 2 <= 3.0 ** 2) & (z >= 0) & (z <= 22)
        stop = z < 0
        if cover: stop |= (abs(x - D + 16) <= 8) & (abs(y) <= 8) & (z <= 12)
        ev = body | stop; i = ev.argmax(); hits += bool(ev[i] and body[i])
    return hits / n


def test_hit_rate_matches_cpp_reference_through_env_step(base):
    env, p, st = base; got = {}
    for kind in ("open", "cover", "wall"):
        for d in (3, 8, 15, 20):
            got[kind, d] = (step_rate(env, p, arena(st, d, kind)), None if kind == "wall" else cpp_rate(d, kind == "cover"))
    print("\nHITRATE", {f"{k}@{d}": tuple(None if v is None else round(v, 3) for v in r) for (k, d), r in got.items()})
    for (kind, d), (r, ref) in got.items():
        if kind == "wall": assert r is None
        else: assert abs(r - ref) < 0.05, (kind, d, r, ref)
    for d, audit in ((3, 0.73), (8, 0.53), (15, 0.47), (20, 0.43)): assert abs(got["open", d][0] - audit) < 0.08, d
    o = [got["open", d][0] for d in (3, 8, 15, 20)]
    assert all(a > b for a, b in zip(o, o[1:]))


def test_wall_and_friend_stop_the_bullet_itself(base):
    env, p, st = base; ks = jax.random.split(jax.random.PRNGKey(1), 500)
    f = lambda s: jax.vmap(lambda k: resolve_fire_action(s.replace(rng=k), p, jnp.int32(0), jnp.int32(8), jnp.int32(MODE_AIMED), jnp.bool_(False), max_pellets=1))(ks)
    s, dmg, _ = f(arena(st, 10, "wall")); assert int(dmg.sum()) == 0 and (s.unit_hp[:, 8] == 200).all()
    a = arena(st, 10, friend=(Y, X + 4)); assert not bool(env.get_action_mask(a, p)[11])
    s, dmg, kill = f(a)
    assert float((s.unit_hp[:, 1] < 200).mean()) > 0.5 and (s.unit_hp[:, 8] < 200).mean() < 0.1
    assert (dmg[s.unit_hp[:, 1] < 200] == 0).all() and not kill[s.unit_hp[:, 1] < 200].any()


@pytest.mark.parametrize("rnd", [5, 21])
def test_brutal_never_uses_hidden_enemy_positions(base, rnd):
    """brutalThink has no turn-20 reveal, so moving unseen enemies must not change the bot's action."""
    env, p, st = base

    def hidden(enemy_y):
        s = arena(st, 20); n = s.unit_alive.shape[0]
        pos = s.unit_pos.at[8:].set(jnp.stack([jnp.full(8, enemy_y), 24 + jnp.arange(8)], 1))
        grid = jnp.full_like(s.unit_grid, -1).at[pos[:, 0], pos[:, 1]].set(jnp.arange(n, dtype=s.unit_grid.dtype))
        return s.replace(unit_pos=pos, unit_grid=grid, visible=jnp.zeros_like(s.visible), core_vis_bits=jnp.zeros_like(s.core_vis_bits),
                         explored=jnp.ones_like(s.explored), last_seen_enemy=jnp.zeros_like(s.last_seen_enemy), turn_count=jnp.int32(2 * rnd - 2))

    act = jax.jit(lambda s: brutal_ai_action(env, jax.random.PRNGKey(0), s, p, core_mode=True))
    assert int(act(hidden(3))) == int(act(hidden(36)))


def test_mode_choice_by_range():
    def best(d, acc, costs, shots, power):
        s = B.xilmi_mode_scores(*[jnp.array([a]) for a in acc], power, jnp.array([10.0]), jnp.array([d]), jnp.int32(60), tuple(jnp.int32(c) for c in costs), shots)
        return int(np.argmax([float(x[0]) for x in s]))
    rifle = dict(acc=(0.36, 0.66, 0.21), costs=(15, 36, 21), shots=3.0, power=30.0)
    assert best(4.0, **rifle) == 2 and best(15.0, **rifle) == 0
    assert best(18.0, acc=(0.45, 0.78, 0.0), costs=(27, 45, 999), shots=0.0, power=42.0) == 1


def test_kneeling_behind_cover_loses_the_line(base):
    a = arena(base[2], 10); a = a.replace(terrain=a.terrain.at[Y, X + 2].set(1))
    lof = lambda k: bool(F.core_lof_clear(a, jnp.int32(0), jnp.int32(8), s_kneel=jnp.bool_(k)))
    assert lof(False) and not lof(True)


def test_snap_dropoff():
    acc = lambda d, mode: int(F.core_mode_accuracy(jnp.int32(40), jnp.array([0, 0]), jnp.array([0, d]), jnp.int32(mode)))
    assert [acc(15, 0), acc(20, 0), acc(7, 2), acc(12, 2), acc(20, 1)] == [40, 30, 40, 30, 40]


def test_presets():
    for name in CORE_PRESETS:
        _, p = make_core_env_params(name)
        v4 = name.startswith("core_v4")
        assert p.core_ballistics_v4 == v4 and p.core_brutal_v4 == v4 and int(p.max_steps_per_turn) == (160 if v4 else 48), name
