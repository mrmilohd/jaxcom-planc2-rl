"""FINISH1D: enable_arcing_shots (OpenXcom arcingShot, e.g. Celatid acid spit).

OpenXcom refs: Projectile.cpp:216-322 (calculateThrow), Projectile.cpp:334-415 (applyAccuracy keepRange),
TileEngine.cpp:2989-3067 (validateThrow, fixed str 70 / weight 10), ProjectileFlyBState.cpp:343-380 (spit branch),
ProjectileFlyBState.cpp:660-666 (no range limit for non-throws), xcom1/items.rul:1286 (CELATID_WEAPON arcingShot),
Xilmi AIModule.cpp:5358-5362, 5972 (validateArcingShot).
"""
import jax
import jax.numpy as jnp
from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules, WEAPON_CELATID_ACID, WEAPON_RIFLE
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_HALF_COVER
from jaxcom.mechanics.combat import validate_arcing_shot, resolve_arcing_shot, resolve_single_bullet
from jaxcom.bots.brutal_ai import brutal_ai_action


def _state(env, params, terrain):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    grid = jnp.full((h, w), -1, dtype=jnp.int8).at[5, 2].set(0).at[5, 5].set(1).at[5, 8].set(2)
    st = st.replace(
        terrain=terrain,
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        unit_grid=grid,
        visible=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_visible=jnp.ones((env.max_units, h, w), dtype=jnp.bool_),
        explored=jnp.ones((2, h, w), dtype=jnp.bool_),
        unit_pos=jnp.array([[5, 2], [5, 5], [5, 8], [10, 10]], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, False], dtype=jnp.bool_),
        unit_is_large=jnp.zeros((4,), dtype=jnp.bool_),
        unit_kneeling=jnp.zeros((4,), dtype=jnp.bool_),
        unit_hp=jnp.array([300, 300, 300, 300], dtype=jnp.int32),
        unit_max_hp=jnp.array([300, 300, 300, 300], dtype=jnp.int32),
        unit_weapon_id=jnp.array([WEAPON_CELATID_ACID, WEAPON_RIFLE, WEAPON_RIFLE, WEAPON_RIFLE], dtype=jnp.int32),
        unit_ammo=jnp.array([99, 20, 20, 20], dtype=jnp.int32),
        active_team=jnp.int32(0),
    )
    return st


def _params(rules, on):
    return EnvParams(rules=rules, enable_fow=True, enable_ballistic_lof=True, enable_arcing_shots=on)


def test_validate_arcing_shot_tile_rules():
    # TileEngine.cpp:2989-3067: low cover and units do not stop an arc, full walls / closed doors do; solid target tile fails.
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 4].set(TILE_HALF_COVER)
    o, t = jnp.array([5, 2]), jnp.array([5, 8])
    assert bool(validate_arcing_shot(terr, o, t))
    assert not bool(validate_arcing_shot(terr.at[5, 6].set(TILE_FULL_WALL), o, t))
    assert not bool(validate_arcing_shot(terr.at[5, 8].set(TILE_FULL_WALL), o, t))
    # ProjectileFlyBState.cpp:660-666: no throw-range cap for arcing weapons (long lob still valid)
    big = jnp.full((40, 40), TILE_OPEN, dtype=jnp.uint8)
    assert bool(validate_arcing_shot(big, jnp.array([1, 1]), jnp.array([38, 38])))


def test_arcing_deviation_keeps_range():
    # Projectile.cpp:305 applyAccuracy(keepRange=true, extendLine=false): a miss lands NEAR the target, never past it.
    terr = jnp.full((20, 20), TILE_OPEN, dtype=jnp.uint8)
    grid = jnp.full((20, 20), -1, dtype=jnp.int8).at[10, 2].set(0).at[10, 12].set(1)
    alive = jnp.array([True, True])
    kn = jnp.zeros((2,), bool)
    lg = jnp.zeros((2,), bool)
    f = jax.jit(lambda k, acc: resolve_arcing_shot(k, terr, grid, alive, kn, lg, jnp.int32(0), jnp.int32(1),
                                                    jnp.array([10, 2]), jnp.array([10, 12]), acc, jnp.bool_(False)))
    for i in range(40):
        ok, hu, uid, ly, lx = f(jax.random.PRNGKey(i), jnp.int32(0))
        assert bool(ok)
        # zShift ~ 160 voxels, worst deviation 150*160/200=120 voxels -> +-60 voxels (<4 tiles) around the target
        assert abs(int(lx) - 12) <= 4 and abs(int(ly) - 10) <= 4
    # perfect accuracy (>=109%) -> deviation 1 voxel -> always hits the target
    for i in range(10):
        ok, hu, uid, ly, lx = f(jax.random.PRNGKey(i), jnp.int32(200))
        assert bool(hu) and int(uid) == 1 and (int(ly), int(lx)) == (10, 12)


def test_resolve_single_bullet_arcs_over_ally_and_cover_but_not_walls():
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 4].set(TILE_HALF_COVER)
    p_on = _params(rules, True)
    st = _state(env, p_on, terr)
    hits = 0
    for i in range(6):
        out, _, _ = resolve_single_bullet(st.replace(rng=jax.random.PRNGKey(i)), p_on, jnp.int32(0), jnp.int32(2),
                                          jnp.int32(200), jnp.int32(140), jnp.bool_(False), jnp.bool_(True))
        assert int(out.unit_hp[1]) == 300  # ally in the way is passed over
        hits += int(out.unit_hp[2] < 300)
    assert hits >= 5
    # straight ray (flag OFF): the ally standing in the line intercepts the bullet (enable_ballistic_lof)
    p_off = _params(rules, False)
    st_off = _state(env, p_off, terr)
    out, _, _ = resolve_single_bullet(st_off.replace(rng=jax.random.PRNGKey(0)), p_off, jnp.int32(0), jnp.int32(2),
                                      jnp.int32(200), jnp.int32(140), jnp.bool_(False), jnp.bool_(True))
    assert int(out.unit_hp[2]) == 300
    # wall between -> no valid parabola -> no projectile (ProjectileFlyBState.cpp:367-380)
    st_w = st.replace(terrain=terr.at[5, 6].set(TILE_FULL_WALL))
    for i in range(4):
        out, _, _ = resolve_single_bullet(st_w.replace(rng=jax.random.PRNGKey(i)), p_on, jnp.int32(0), jnp.int32(2),
                                          jnp.int32(200), jnp.int32(140), jnp.bool_(False), jnp.bool_(True))
        assert int(out.unit_hp[2]) == 300 and int(out.unit_hp[1]) == 300


def test_brutal_ai_validates_arc():
    # Xilmi AIModule.cpp:5358-5362: arcing weapons are checked with validateArcingShot instead of a straight LOF test.
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    n = env.units_per_team
    p_on = _params(rules, True)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    # wall column between shooter and target: the bot must never pick a shot at enemy 0
    terr_w = terr.at[:, 6].set(TILE_FULL_WALL)
    st = _state(env, p_on, terr_w)
    a = int(brutal_ai_action(env, jax.random.PRNGKey(3), st, p_on))
    la = a % env.actions_per_unit
    assert not (a < env.actions_per_unit and 11 <= la < 11 + 3 * n and (la - 11) % n == 0), a
    # open ground with an ally in the straight line: the arcing unit shoots over it (straight-LOF bot would not)
    st2 = _state(env, p_on, terr)
    st2 = st2.replace(unit_kneeling=st2.unit_kneeling.at[0].set(True))
    a2 = int(brutal_ai_action(env, jax.random.PRNGKey(3), st2, p_on))
    la2 = a2 % env.actions_per_unit
    assert a2 < env.actions_per_unit and 11 <= la2 < 11 + 3 * n and (la2 - 11) % n == 0, a2
    # same state, flag OFF: the straight-LOF bot refuses to shoot through its ally (AIModule.cpp:5367 quickLineOfFire)
    p_off = _params(rules, False)
    a3 = int(brutal_ai_action(env, jax.random.PRNGKey(3), st2, p_off))
    la3 = a3 % env.actions_per_unit
    assert not (a3 < env.actions_per_unit and 11 <= la3 < 11 + 3 * n and (la3 - 11) % n == 0), a3


def test_invalid_arc_tu_refund_rules():
    # ProjectileFlyBState.cpp:367-380 + BattlescapeGame.cpp:1010-1051: player action fails -> TU not spent;
    # AI unit -> TU spent; berserk -> refunded; no bullet spent in any case.
    from jaxcom.mechanics.combat import resolve_fire_action
    from jaxcom.state import MODE_SNAP
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2)
    p = _params(rules, True)
    terr = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8).at[5, 6].set(TILE_FULL_WALL)
    st = _state(env, p, terr).replace(unit_tu=jnp.full((4,), 60, jnp.int32))
    # unit 0 is team 0 (player), shooting its own turn
    out, _, _ = resolve_fire_action(st, p, jnp.int32(0), jnp.int32(2), jnp.int32(MODE_SNAP), jnp.bool_(False))
    assert int(out.unit_tu[0]) == 60 and int(out.unit_hp[2]) == 300
    # same shot as a reaction shot -> TU spent
    out_r, _, _ = resolve_fire_action(st, p, jnp.int32(0), jnp.int32(2), jnp.int32(MODE_SNAP), jnp.bool_(True))
    assert int(out_r.unit_tu[0]) < 60
    # AI faction shooter (unit 2 = team 1 with the spit) -> TU spent
    st_ai = st.replace(unit_weapon_id=st.unit_weapon_id.at[2].set(WEAPON_CELATID_ACID))
    out_a, _, _ = resolve_fire_action(st_ai, p, jnp.int32(2), jnp.int32(0), jnp.int32(MODE_SNAP), jnp.bool_(False))
    assert int(out_a.unit_tu[2]) < 60
    # berserk AI shot (acc_scale_half) -> refunded
    out_b, _, _ = resolve_fire_action(st_ai, p, jnp.int32(2), jnp.int32(0), jnp.int32(MODE_SNAP), jnp.bool_(False), acc_scale_half=True)
    assert int(out_b.unit_tu[2]) == 60
