"""JaxCom-Core v4 exact OpenXcom morale, panic, flee and berserk (flag `EnvParams.core_exact_morale`, default False).

C++ = SupSuper_OpenXcom/src. Replaces Core's simple morale; nothing is added on top of it.
  - Turn start (BattleUnit.cpp:1710-1717), per conscious unit of the side: chance = 100 - 2*morale,
    RNG(1,100) <= chance -> RNG(0,100) <= 33 berserk, else panic. There is NO per-turn regeneration.
  - BattlescapeGame.cpp:1291-1333: a panicker flees when RNG(0,100) <= 50, else freezes. All three end with
    0 TU and get +15 morale.
  - Flee: drop the weapon, pick up to 20 random tiles within +-5, walk to the first reachable one. Reaction
    fire applies and stops the run; a new sighting does not (getPanicHandled() is false).
  - Berserk (UnitPanicBState.cpp:62-128): up to 10 autoshots (snap if the gun has no auto) at the closest enemy
    the unit sees, else at a random tile within +-6. Turning costs 1 TU per 45 degrees. No reaction fire.
  - Hit: -(damage * (110-bravery)/10 / 10) for bullets/melee (TileEngine.cpp:1166-1171); explosions and
    near misses cost nothing.
  - Death (BattlescapeGame.cpp:672-729): own side -(2 * (110-bravery)/10), other side +10, killer +20 more
    (-20 when the victim is on his own side). A knock-out changes nobody's morale.

Flee and berserk run as FORCED STEPS at the start of the side's turn: the action mask has one legal action, any
submitted action is replaced by it, and it does not count towards max_steps_per_turn. So the normal move, fire and
reaction code resolves them.

Approximations (no Core equivalent):
  - No ground items: the dropped weapon becomes an empty one (Core reload, 15 TU) instead of walk back + pick up.
  - A berserk shot at a random tile can only hit the unit standing ON that tile (friend or foe, with LOS); strays
    along the way need the v4 ballistic ray.
  - Flee paths: at most 16 steps inside a 15x15 window; ties between equal-cost paths may differ from the C++ A*.
  - No ranks in Core, so every leadership modifier is 100. Both sides follow the C++ player order.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.mechanics.batching import _select_tree, compact_gwhen, set_at
from jaxcom.mechanics.core_tables import has_los_bitset, test_bit
from jaxcom.mechanics.los import direction_from_delta, turn_steps

FLEE, BERSERK, FREEZE = 1, 2, 3
PATH_LEN = 16
# core_panic_ctl slots
UID, ACT, TGT, FACE, SHOTS, PATH_I, TURN, TU_USE, AMMO_USE = range(9)
T_MOVE, T_WHIFF = -1, -2          # values of ctl[TGT]; >= 0 is the unit being shot at

_DY = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)
_DX = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32)
_R, _W = 7, 15
_INF = 10000


def _pred_table() -> np.ndarray:
    y, x = np.divmod(np.arange(_W * _W), _W)
    py, px = y[:, None] - _DY, x[:, None] - _DX
    ok = (py >= 0) & (py < _W) & (px >= 0) & (px < _W)
    return np.where(ok, py * _W + px, _W * _W).astype(np.int32)


_PRED = _pred_table()
_COST = np.where(np.arange(8) % 2 == 1, 6, 4).astype(np.int32)


def _rand(key, lo, hi, shape=()):
    """RNG::generate(lo, hi), both ends included."""
    return jax.random.randint(key, shape, lo, hi + 1)


# ---------------------------------------------------------------- morale changes
def _brav10(bravery):
    return (jnp.int32(110) - bravery.astype(jnp.int32)) // jnp.int32(10)


def hit_morale(morale, state, idx, net_dmg):
    """TileEngine::hit / BattleUnit::damage: the unit that was hit loses damage * bravery / 10."""
    loss = (net_dmg.astype(jnp.int32) * _brav10(state.unit_bravery[idx])) // jnp.int32(10)
    loss = jnp.where(state.unit_is_large[idx], jnp.int32(0), loss)
    return set_at(morale, idx, jnp.maximum(jnp.int32(0), morale[idx].astype(jnp.int32) - loss).astype(morale.dtype))


def blast_hit_morale(morale, state, net_u_dmg, include_unconc: bool = False):
    """Vectorized BattleUnit.cpp:2083 explosion hit morale loss for all units damaged by a blast."""
    loss = (jnp.maximum(jnp.int32(0), net_u_dmg.astype(jnp.int32)) * _brav10(state.unit_bravery)) // jnp.int32(10)
    elig = (state.unit_alive | (state.unit_unconscious & (~state.unit_alive))) if include_unconc else state.unit_alive
    loss = jnp.where(state.unit_is_large | (~elig), jnp.int32(0), loss)
    return jnp.maximum(jnp.int32(0), morale.astype(jnp.int32) - loss).astype(morale.dtype)


def casualty_morale(morale, state, killed_mask, killer_idx):
    """checkForCasualties for every unit in killed_mask, in unit order. killer_idx < 0: no known killer."""
    n_u = state.unit_team.shape[0]
    team = state.unit_team
    fear = ~state.unit_is_large
    loss = jnp.int32(2) * _brav10(state.unit_bravery)
    is_killer = jnp.arange(n_u, dtype=jnp.int32) == killer_idx
    m = morale.astype(jnp.int32)
    # BattlescapeGame.cpp:940 (!bu->isOut()): squad loop skips dead AND unconscious units
    uncons = getattr(state, "unit_unconscious", None)
    conscious = state.unit_alive & (~uncons) if uncons is not None else state.unit_alive
    for k in range(n_u):
        on = killed_mask[k] & fear
        same = team == team[k]
        m1 = jnp.clip(m + jnp.where(is_killer, jnp.where(same, -20, 20), 0), 0, 100)
        m1 = jnp.clip(m1 + jnp.where(conscious, jnp.where(same, -loss, 10), 0), 0, 100)
        m = jnp.where(on, m1, m)
    not_out = conscious & (~killed_mask)
    return jnp.where(not_out, m, morale.astype(jnp.int32)).astype(morale.dtype)


# ---------------------------------------------------------------- turn start
def init_fields(state):
    n_u = state.unit_team.shape[0]
    return state.replace(
        core_panic_kind=jnp.zeros((n_u,), dtype=jnp.int32),
        core_panic_ctl=jnp.full((9,), -1, dtype=jnp.int32),
        core_panic_path=jnp.full((PATH_LEN,), -1, dtype=jnp.int32),
    )


def begin_turn(state, params, next_team):
    """Roll panic for next_team. Freezers are resolved here; runners and berserkers get a pending kind."""
    n_u = state.unit_team.shape[0]
    rng, k1, k2, k3 = jax.random.split(state.rng, 4)
    side = state.unit_team == next_team
    m = state.unit_morale.astype(jnp.int32)
    # BattleUnit.cpp:3063 (!isOut()): unconscious units do not roll panic
    uncons = getattr(state, "unit_unconscious", None)
    conscious = state.unit_alive & (~uncons) if uncons is not None else state.unit_alive
    panic = side & conscious & (_rand(k1, 1, 100, (n_u,)) <= jnp.int32(100) - 2 * m)
    if not params.enable_exact_morale_panic:
        panic = panic & False
    # BattleUnit.cpp:3073: RNG::generate(0, 2) == 0 (exact 1/3); BattlescapeGame.cpp:1642: RNG::percent(50) (exact 50/100)
    bers = panic & (_rand(k2, 0, 2, (n_u,)) == jnp.int32(0))
    flee = panic & (~bers) & (_rand(k3, 0, 99, (n_u,)) < jnp.int32(50))
    kind = jnp.where(flee, FLEE, jnp.where(bers, BERSERK, 0)).astype(jnp.int32)
    if not params.enable_panic_actions:
        kind = jnp.zeros_like(kind)
    frozen = panic & (kind == 0)
    if params.core_cpp_rules:
        # BattleUnit.cpp:3060-3089, UnitPanicBState.cpp:142-143, BattlescapeGame.cpp:699,1577:
        # prepareMorale only sets status; tu=0 and +15 morale are applied in finish_frozen_panic() after bleed_ko.
        kind_out = jnp.where(frozen, jnp.int32(FREEZE), kind)
        new_mor = m.astype(state.unit_morale.dtype)
        new_tu = state.unit_tu
    else:
        kind_out = kind
        new_mor = jnp.where(panic, jnp.minimum(100, m + 15), m).astype(state.unit_morale.dtype)
        new_tu = jnp.where(frozen, jnp.int32(0), state.unit_tu)
    return state.replace(
        rng=rng,
        unit_morale=new_mor,
        unit_tu=new_tu,
        unit_panicked=jnp.where(side, panic, state.unit_panicked),
        core_panic_kind=kind_out,
        core_panic_ctl=jnp.full((9,), -1, dtype=jnp.int32),
    )


def finish_frozen_panic(state, params):
    """Apply tu=0 and +15 morale for frozen panicking units not KO'd by bleed_ko (UnitPanicBState.cpp:142-143)."""
    frz_pending = state.core_panic_kind == FREEZE
    frz_alive = frz_pending & state.unit_alive
    new_mor = jnp.where(
        frz_alive,
        jnp.minimum(jnp.int32(100), state.unit_morale.astype(jnp.int32) + jnp.int32(15)),
        state.unit_morale.astype(jnp.int32),
    ).astype(state.unit_morale.dtype)
    return state.replace(
        unit_morale=new_mor,
        unit_tu=jnp.where(frz_alive, jnp.int32(0), state.unit_tu),
        core_panic_kind=jnp.where(frz_pending, jnp.int32(0), state.core_panic_kind),
    )


# ---------------------------------------------------------------- planning
def _step_ok(state, params, u, d):
    h, w = state.terrain.shape
    p = state.unit_pos[u]
    y, x = p[0] + jnp.asarray(_DY)[d], p[1] + jnp.asarray(_DX)[d]
    inb = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    if state.core_walk_adj is not None:
        walk = ((state.core_walk_adj[p[0], p[1]].astype(jnp.int32) >> d) & 1) != 0
    else:
        walk = state.terrain[jnp.clip(y, 0, h - 1), jnp.clip(x, 0, w - 1)] != 2
    free = state.unit_grid[jnp.clip(y, 0, h - 1), jnp.clip(x, 0, w - 1)] < 0
    mv = jnp.asarray(_COST)[d]
    ok = inb & walk & free & (state.unit_tu[u] >= mv + jnp.where(state.unit_kneeling[u], 8, 0))
    if params.core_stamina:
        ok = ok & (state.unit_energy[u] >= mv // 2)
    return ok


def _gun(state, params, u):
    """(mode, weapon TU, rounds) of a berserk shot: auto when the gun has it, else snap."""
    r = params.rules
    wid = jnp.maximum(jnp.int32(0), state.unit_weapon_id[u])
    auto_tu = (state.unit_max_tu[u] * r.weapon_tu_auto[wid]) // 100
    snap_tu = (state.unit_max_tu[u] * r.weapon_tu_snap[wid]) // 100
    if params.core_cpp_rules:
        # UnitPanicBState.cpp:73-82: try BA_AUTOSHOT, fall back to BA_SNAPSHOT if TU < auto_tu.
        auto = (r.weapon_tu_auto[wid] > 0) & (state.unit_tu[u] >= auto_tu)
    else:
        auto = r.weapon_tu_auto[wid] > 0
    return jnp.where(auto, 2, 0), jnp.where(auto, auto_tu, snap_tu), jnp.where(auto, r.weapon_auto_shots[wid], 1)


def _can_shoot(state, params, u):
    _, tu, _ = _gun(state, params, u)
    wid_raw = state.unit_weapon_id[u]
    wid = jnp.maximum(jnp.int32(0), wid_raw)
    has_ammo = (wid_raw >= 0) & ((params.rules.weapon_clip_size[wid] < 0) | (state.unit_ammo[u] > 0))
    ok = (tu > 0) & (state.unit_tu[u] >= tu) & has_ammo
    if params.core_cpp_rules:
        # BattlescapeGame.cpp:147 (BattleActionCost::haveTU): stun >= hp blocks firing.
        ok = ok & (state.unit_stun[u].astype(jnp.int32) < state.unit_hp[u].astype(jnp.int32))
    return ok


def flee_path(key, state, u):
    """First reachable of up to 20 uniform tiles within +-5 -> cheapest path as directions (-1 padded)."""
    h, w = state.terrain.shape
    p = state.unit_pos[u]
    ty = p[0] + jnp.arange(-_R, _R + 1, dtype=jnp.int32)[:, None]
    tx = p[1] + jnp.arange(-_R, _R + 1, dtype=jnp.int32)[None, :]
    inb = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
    cy, cx = jnp.clip(ty, 0, h - 1), jnp.clip(tx, 0, w - 1)
    occ = state.unit_grid[cy, cx].astype(jnp.int32)
    o = jnp.maximum(occ, 0)
    team = state.unit_team[u]
    known = (state.unit_team[o] == team) | state.visible[team][cy, cx]      # unseen enemies do not block planning
    free = (inb & ~((occ >= 0) & known)).reshape(-1)
    if state.core_walk_adj is not None:
        walk_adj = state.core_walk_adj
    else:
        from jaxcom.mechanics.core_tables import precompute_core_tile_tables
        _, walk_adj, _ = precompute_core_tile_tables(state.terrain, None, False)
    adj = jnp.concatenate([jnp.where(inb, walk_adj[cy, cx], 0).reshape(-1).astype(jnp.int32), jnp.zeros((1,), jnp.int32)])
    pred = jnp.asarray(_PRED)
    edge = (((adj[pred] >> jnp.arange(8, dtype=jnp.int32)) & 1) != 0) & free[:, None]
    cost = jnp.where(edge, jnp.asarray(_COST)[None, :], _INF)
    c0 = _R * _W + _R
    dist = jnp.full((_W * _W,), _INF, dtype=jnp.int32).at[c0].set(0)
    pad = jnp.array([_INF], dtype=jnp.int32)
    for _ in range(PATH_LEN):
        dist = jnp.minimum(dist, jnp.min(jnp.concatenate([dist, pad])[pred] + cost, axis=1))
    box = np.zeros((_W, _W), dtype=bool)
    box[_R - 5:_R + 6, _R - 5:_R + 6] = True
    box[_R, _R] = False
    reach = jnp.asarray(box.reshape(-1)) & (dist < _INF)
    k1, k2 = jax.random.split(key)
    p_fail = (1.0 - jnp.sum(reach).astype(jnp.float32) / 121.0) ** 20
    ok = jax.random.uniform(k1) >= p_fail
    t = jnp.argmax(jnp.where(reach, jax.random.uniform(k2, reach.shape), -1.0)).astype(jnp.int32)
    ok = ok & jnp.any(reach)
    dp = jnp.concatenate([dist, pad])
    rec = []
    for _ in range(PATH_LEN):
        d = jnp.argmin(dp[pred[t]] + cost[t]).astype(jnp.int32)
        at0 = t == c0
        rec.append(jnp.where(at0, -1, d))
        t = jnp.where(at0, t, pred[t, d])
    rec = jnp.stack(rec)
    n_hop = jnp.sum(rec >= 0)
    i = n_hop - 1 - jnp.arange(PATH_LEN)
    return jnp.where(ok & (t == c0) & (i >= 0), rec[jnp.clip(i, 0, PATH_LEN - 1)], -1)


def _plan_berserk(key, state, params, u, shots, n):
    """One pass of UnitPanicBState::think -> control vector."""
    h, w = state.terrain.shape
    mode, tu, rounds = _gun(state, params, u)
    p = state.unit_pos[u]
    flats = state.unit_pos[:, 0] * w + state.unit_pos[:, 1]
    d2 = jnp.sum((state.unit_pos - p[None, :]) ** 2, axis=1)
    sees = state.unit_alive & (state.unit_team != state.unit_team[u]) & test_bit(state.core_unit_vis_bits[u], flats)
    dist = jnp.where(sees, jnp.ceil(jnp.sqrt(d2.astype(jnp.float32))).astype(jnp.int32), 255)   # TileEngine::distance
    near, any_vis = jnp.argmin(dist), jnp.any(sees)
    r = p + _rand(key, -6, 6, (2,))
    inb = (r[0] >= 0) & (r[0] < h) & (r[1] >= 0) & (r[1] < w)
    ry, rx = jnp.clip(r[0], 0, h - 1), jnp.clip(r[1], 0, w - 1)
    occ = jnp.where(inb, state.unit_grid[ry, rx].astype(jnp.int32), -1)
    occ_ok = (occ >= 0) & (occ != u) & has_los_bitset(state.core_los_bits, p[0] * w + p[1], ry * w + rx)
    tgt = jnp.where(any_vis, near, jnp.where(occ_ok, occ, T_WHIFF)).astype(jnp.int32)
    aim = jnp.where(any_vis, state.unit_pos[near], r)
    dy, dx = aim[0] - p[0], aim[1] - p[1]
    f0 = state.unit_facing[u].astype(jnp.int32)
    if params.core_cpp_rules:
        from jaxcom.mechanics.los import direction_to_cpp
        face = jnp.where((dy != 0) | (dx != 0), direction_to_cpp(dy, dx), f0)
    else:
        face = jnp.where((dy != 0) | (dx != 0), direction_from_delta(dy, dx), f0)
    turn = turn_steps(f0, face)
    fires = state.unit_tu[u] >= tu + turn               # cannot pay for both: turn only
    # ProjectileFlyBState.cpp:82-86: out-of-bounds blind target aborts after turning without spending TU or ammo.
    fires_act = fires & (any_vis | inb) if params.core_cpp_rules else fires
    tgt = jnp.where(fires_act, tgt, T_WHIFF)
    enemy = (tgt >= 0) & (state.unit_team[jnp.maximum(tgt, 0)] != state.unit_team[u])
    act = 11 + mode * n + jnp.where(enemy, tgt % n, 0)
    return jnp.stack([u, act, tgt, face, shots, jnp.int32(0), turn, jnp.where(fires_act, tu, 0),
                      jnp.where(fires_act, jnp.minimum(rounds, state.unit_ammo[u]), 0)]).astype(jnp.int32)


def advance(prev, st, params, n: int, live):
    """After every step: finish or continue the running panic unit, then start the next pending one."""
    n_u = st.unit_team.shape[0]
    idx = jnp.arange(n_u, dtype=jnp.int32)
    key_f, key_b = jax.random.split(jax.random.fold_in(st.rng, 0x9A71C))
    ctl, kind, path = st.core_panic_ctl, st.core_panic_kind, st.core_panic_path
    pend = live & (ctl[UID] >= 0)
    u = jnp.maximum(ctl[UID], 0)
    shot_at = jnp.any(st.stats.reaction_shots != prev.stats.reaction_shots)
    moved = jnp.any(st.unit_pos[u] != prev.unit_pos[u])
    pi = jnp.clip(ctl[PATH_I] + 1, 0, PATH_LEN - 1)
    nd = path[pi]
    go_f = (kind[u] == FLEE) & (ctl[TGT] == T_MOVE) & moved & (~shot_at) & (ctl[PATH_I] + 1 < PATH_LEN) & (nd >= 0)
    go_f = pend & st.unit_alive[u] & go_f & _step_ok(st, params, u, jnp.maximum(nd, 0))
    go_b = pend & st.unit_alive[u] & (kind[u] == BERSERK) & (ctl[SHOTS] + 1 < 10) & _can_shoot(st, params, u)
    cont = go_f | go_b
    ending = pend & (~cont) & (idx == u)

    # next pending unit; the ones that can do nothing end at once
    waiting = live & (kind > 0) & (st.unit_team == st.active_team) & (~(pend & (idx == u)))
    can_f = jax.vmap(lambda i: jnp.any(jax.vmap(lambda d: _step_ok(st, params, i, d))(jnp.arange(8))))(idx)
    can_b = jax.vmap(lambda i: _can_shoot(st, params, i))(idx)
    viable = waiting & st.unit_alive & jnp.where(kind == FLEE, can_f, can_b)
    start = live & (~cont) & jnp.any(viable)
    v = jnp.argmax(viable).astype(jnp.int32)
    skipped = (~cont) & waiting & jnp.where(start, idx < v, True)
    over = ending | skipped
    start_f = start & (kind[v] == FLEE)
    drop = (skipped & (kind == FLEE)) | (start_f & (idx == v))
    if params.core_cpp_rules:
        # UnitPanicBState.cpp:142-143, BattlescapeGame.cpp:1577: clearTimeUnits and +15 morale only when UnitPanicBState actually runs (not if KO'd before starting).
        panic_morale = ending | (skipped & st.unit_alive)
        new_mor = jnp.where(
            panic_morale,
            jnp.minimum(jnp.int32(100), st.unit_morale.astype(jnp.int32) + jnp.int32(15)),
            st.unit_morale.astype(jnp.int32),
        ).astype(st.unit_morale.dtype)
        # BattlescapeGame.cpp:1647-1656: flee drops hand weapon when alive.
        drop_eff = drop & (~(skipped & (~st.unit_alive)))
        new_wpn = jnp.where(drop_eff, jnp.int32(-1), st.unit_weapon_id)
        new_ammo = jnp.where(drop_eff, jnp.int32(0), st.unit_ammo).astype(st.unit_ammo.dtype)
        st = st.replace(
            unit_morale=new_mor,
            unit_tu=jnp.where(panic_morale, jnp.int32(0), st.unit_tu),
            unit_weapon_id=new_wpn,
            unit_ammo=new_ammo,
            team_step_count=jnp.where(pend, prev.team_step_count, st.team_step_count),
        )
    else:
        st = st.replace(
            unit_tu=jnp.where(over, jnp.int32(0), st.unit_tu),
            unit_ammo=jnp.where(drop, jnp.int32(0), st.unit_ammo).astype(st.unit_ammo.dtype),
            team_step_count=jnp.where(pend, prev.team_step_count, st.team_step_count),
        )
    path = compact_gwhen(start_f, lambda _p: flee_path(key_f, st, v), path)
    cur = jnp.where(cont, u, v)
    i0 = jnp.where(cont, pi, 0)
    d0 = path[i0]
    z = jnp.int32(0)
    c_move = jnp.stack([cur, jnp.where(d0 >= 0, d0, 11), jnp.where(d0 >= 0, T_MOVE, T_WHIFF), st.unit_facing[cur].astype(jnp.int32),
                        z, i0, z, z, z]).astype(jnp.int32)
    c_bers = _plan_berserk(key_b, st, params, cur, jnp.where(cont, ctl[SHOTS] + 1, 0), n)
    new_ctl = jnp.where(cont | start, jnp.where(kind[cur] == FLEE, c_move, c_bers), -1)
    return st.replace(
        core_panic_kind=jnp.where(over, 0, kind),
        core_panic_ctl=jnp.where(live, new_ctl, ctl),
        core_panic_path=path,
    )


# ---------------------------------------------------------------- step hooks
def pending(state):
    return (state.core_panic_ctl[UID] >= 0) & (~state.done)


def force_action(state, action, is_end_turn, n: int, k_per_u: int):
    c = state.core_panic_ctl
    f = pending(state)
    a = (c[UID] % n) * k_per_u + c[ACT]
    return jnp.where(f, a.astype(jnp.asarray(action).dtype), action), is_end_turn & (~f)


def force_mask(state, mask, n: int, k_per_u: int):
    a = (state.core_panic_ctl[UID] % n) * k_per_u + state.core_panic_ctl[ACT]
    return jnp.where(pending(state), jnp.arange(mask.shape[0]) == a, mask)


def shot_target(state, eid):
    t = state.core_panic_ctl[TGT]
    return jnp.where(pending(state) & (t >= 0), t, eid)


def finish_step(s, s_mid, dmg, kills, self_dmg, self_kills, uid, struck_credit=False):
    """Misses into empty ground, the turning cost, and friendly hits booked as self damage."""
    c, f = s.core_panic_ctl, pending(s)
    s_w = s.replace(
        unit_tu=set_at(s.unit_tu, uid, jnp.maximum(0, s.unit_tu[uid] - c[TU_USE] - c[TURN])),
        unit_ammo=set_at(s.unit_ammo, uid, (s.unit_ammo[uid] - c[AMMO_USE]).astype(s.unit_ammo.dtype)),
        unit_facing=set_at(s.unit_facing, uid, c[FACE].astype(s.unit_facing.dtype)),
    )
    whiff = f & (c[TGT] == T_WHIFF)
    shot = f & (c[TGT] >= 0)
    # core_ballistics_v4 already credits by the unit actually struck, not the one aimed at.
    ff = shot & (s.unit_team[jnp.maximum(c[TGT], 0)] == s.unit_team[uid]) & (not struck_credit)
    s_mid = s_mid.replace(
        unit_tu=jnp.where(shot, set_at(s_mid.unit_tu, uid, jnp.maximum(0, s_mid.unit_tu[uid] - c[TURN])), s_mid.unit_tu),
        stats=s_mid.stats.replace(
            damage_dealt=jnp.where(ff, s.stats.damage_dealt, s_mid.stats.damage_dealt),
            kills=jnp.where(ff, s.stats.kills, s_mid.stats.kills),
        ),
    )
    z = jnp.zeros_like(dmg)
    hit_d, hit_k = jnp.where(whiff, z, dmg), jnp.where(whiff, z, kills)
    return (
        _select_tree(whiff, s_w, s_mid),
        jnp.where(ff, z, hit_d), jnp.where(ff, z, hit_k),
        jnp.where(ff, hit_d, jnp.where(whiff, z, self_dmg)), jnp.where(ff, hit_k, jnp.where(whiff, z, self_kills)),
    )


def rf_allowed(state, do_act, rf_act):
    """A forced walk always draws reaction fire; berserk shots never do (getPanicHandled() is false)."""
    return jnp.where(pending(state), do_act & (state.core_panic_ctl[TGT] == T_MOVE), rf_act)


V4_MORALE_PRESETS = {"core_v4_morale": dict(core_exact_morale=True)}


def apply_v4_morale(kw, canon: str) -> None:
    """The correction is on in every core_v4_* preset."""
    if canon.startswith("core_v4_"):
        kw["core_exact_morale"] = True
