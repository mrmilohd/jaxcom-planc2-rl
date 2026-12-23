"""Core v4 Brutal AI feature use, per Xilmi Brutal-OXCE (EnvParams.core_brutal_feat, default OFF; on in core_v4_*).

C++ = Xilmi_OpenXcom/src/Battlescape/AIModule.cpp unless noted. What Brutal does with each Core feature, and the rule
applied here on top of jaxcom/bots/core_brutal_ai.py:
  reload   BattleUnit.cpp:3676 think() calls reloadAmmo() first, every think; reloadAmmo (BattleUnit.cpp:4178-4230)
           loads only when the weapon has no ammo (haveAllAmmo). -> reload top priority iff magazine empty, never
           a partial magazine, never deferred.
  medikit  BattleUnit.cpp:3678-3682 medikit_think (AIModule.cpp:214-410) is self-only (getAllowTargetSelf). Core's
           medikit cannot target self (core_medikit.py, ActionMenuState.cpp:237) -> Brutal never uses it.
  flares   brutalThink (3189-4596) never throws a flare (getGrenadeFromBelt is BT_GRENADE only) -> never.
  melee    brutalSelectSpottedUnitForSniper 4602-4686 adds the utility melee weapon (stun rod) to the weapon list;
           brutalScoreFiringMode 5121-5408 scores BA_HIT: (2*power-armor)/2 * acc * TU/cost * stunMod(1/2, 5315),
           accuracy with no distance bonus (5344). It competes with shots by score. shouldAvoidMeleeRange
           (6306-6313) is false without closeQuartersCombat -> no avoidance of tiles next to enemies.
  grenade  brutalScoreFiringMode BA_THROW (5243-5260) and brutalGrenadeAction (5747-5850):
           score = (2*power - underArmor)/2 * acc * explosionMod, explosionMod = brutalExplosiveEfficacy (5419-5501):
           +1 target, +(r - d/2)/r per other visible enemy in radius with a clear line, -1 per ally, minus the
           thrower's own (r - d/2)/r if inside the radius. Thrown only when efficacy > 0.
  kneel    brutalThink 3560-3564: kneels only for an aimed or auto shot with TU >= kneel cost + shot cost.
  prox     isPathToPositionSave 4881-4946: never walks onto a tile a known armed mine would hurt; Brutal never lays
           mines (no BT_PROXIMITYGRENADE branch in brutalThink).
  stamina  brutalThink 3355-3360/3614-3621: energy 0 -> immobile: attack if it can, else end turn (no walking).
  morale   brutalThink never reads its own morale (only target->hasPanickedLastTurn, 3465) -> no shaken-unit
           cover/RF weighting.
  doors    Pathfinding walks through closed doors (opening them); brutalThink 3906-3926 walks to the door. -> the
           macro distance field passes through closed doors.
  armor    brutalScoreFiringMode 5280-5296 uses the target's armor on the side facing the shooter, always.
  lighting brutalThink has no light logic (view distance only from smoke, 3796-3799) -> no night tile bonus.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.state import TILE_DOOR_CLOSED, TILE_OPEN

SHOT_BASE = 30.0  # same as core_brutal_v4.SHOT_BASE
RELOAD_SC = 1.0e4


def reload_score(ammo, legal, neg_inf):
    return jnp.where(legal & (ammo <= 0), jnp.float32(RELOAD_SC), neg_inf)


def melee_score(e_known, d2_cur, e_arm_side, tu, max_tu, rules, legal, neg_inf):
    """AIModule.cpp:5191-5345 BA_HIT with the stun rod; e_arm_side: (N,) armor on the side facing the attacker."""
    from jaxcom.mechanics.combat import get_action_tu_cost
    cost = get_action_tu_cost(max_tu, jnp.int32(rules.stun_rod_tu_pct)).astype(jnp.float32)
    attacks = tu.astype(jnp.float32) / jnp.maximum(cost, 1.0)
    dmg = jnp.maximum(0.0, (2.0 * jnp.float32(rules.stun_rod_power) - e_arm_side) * 0.5)
    # DT_STUN damageTypeMod = floor(dmg) / (2 * dmg) -> dmg * dtm = floor(dmg) * 0.5
    sc = jnp.where(e_known & (d2_cur <= 2) & (attacks >= 1.0), jnp.floor(dmg) * attacks * 0.5, 0.0)
    best = jnp.max(sc)
    return jnp.where(legal & (best > 0.0), best + jnp.float32(SHOT_BASE), neg_inf)


def he_scores(pos, e_pos, e_known, e_pair_dist, e_pair_los, a_pos, a_alive, self_idx, throwing, tu, he_tu,
              legal, rules, neg_inf, radius):
    """brutalExplosiveEfficacy x throw accuracy, per enemy target slot (AIModule.cpp:5243-5260, 5419-5501)."""
    from jaxcom.core_brutal_full import _damage_type_mod
    r = jnp.float32(radius)
    e_pd = jnp.ceil(e_pair_dist)
    others = e_known[None, :] & (e_pd <= r) & e_pair_los & (~jnp.eye(e_pos.shape[0], dtype=bool))
    eff = 1.0 + jnp.sum(jnp.where(others, (r - e_pd * 0.5) / r, 0.0), axis=1)
    ad_raw = jnp.sqrt(jnp.sum((a_pos[:, None, :] - e_pos[None, :, :]) ** 2, axis=-1).astype(jnp.float32))
    ad = jnp.ceil(ad_raw)  # Position::distance2d (Position.h:118-121)
    ally = a_alive & (jnp.arange(a_pos.shape[0]) != self_idx)
    eff = eff - jnp.sum((ally[:, None] & (ad <= r)).astype(jnp.float32), axis=0)
    sd = ad[self_idx]
    eff = eff - jnp.where(sd <= r, (r - sd * 0.5) / r, 0.0)
    dist = jnp.maximum(ad_raw[self_idx], 1.0)
    acc = jnp.clip(jnp.asarray(throwing).astype(jnp.float32) / 100.0, 0.0, 1.0)
    acc = jnp.minimum(1.0, acc + (1.0 - acc) / dist)
    dmg = jnp.float32(rules.he_grenade_power)  # (2*power - underArmor 0)/2
    dtm = _damage_type_mod(dmg, stun_type=False)
    attacks = jnp.asarray(tu).astype(jnp.float32) / jnp.maximum(jnp.asarray(he_tu).astype(jnp.float32), 1.0)
    sc = dmg * acc * attacks * eff * dtm
    ok = legal & e_known & (eff > 0.0) & (jnp.asarray(tu) >= he_tu)
    return jnp.where(ok, sc + jnp.float32(SHOT_BASE), neg_inf)


def kneel_score(kneel, kneel_legal, kneel_sc, snap_best, aimed_best, auto_best, tu, aimed_tu, auto_tu, neg_inf):
    """Kneel (4 TU) only before a chosen aimed/auto shot (AIModule.cpp:3560-3564); keeps stand-up and LOF gating."""
    best = jnp.maximum(snap_best, jnp.maximum(aimed_best, auto_best))
    mode_cost = jnp.where(aimed_best >= auto_best, aimed_tu, auto_tu)
    want = (best > 0.0) & (jnp.maximum(aimed_best, auto_best) >= snap_best) & (tu >= 4 + mode_cost)
    lof_ok = kneel_sc > neg_inf * 0.5
    return jnp.where(kneel, kneel_sc, jnp.where(kneel_legal & want & lof_ok, best + 1.0, neg_inf))


def known_mine_danger(state, team, wy, wx):
    """Tiles holding a mine the team knows about (own, or in sight). 90 = same weight as Core's has_prox rule."""
    m = state.prox_mine[wy, wx]
    known = (m >= 0) & ((m.astype(jnp.int32) == team) | state.visible[team][wy, wx])
    return jnp.where(known, jnp.float32(90.0), jnp.float32(0.0))


def door_bfs(seed_mask, terrain, core_walk_adj, iters):
    """core_brutal_ai._core_multisource_bfs_i16 with closed doors walkable (walking into a door opens it)."""
    door = terrain == jnp.uint8(TILE_DOOR_CLOSED)
    pas = (terrain == jnp.uint8(TILE_OPEN)) | door
    inf = jnp.int16(20000)
    p_pas = jnp.pad(pas, 1, constant_values=False)
    p_door = jnp.pad(door, 1, constant_values=False)
    nb = {  # neighbour the step comes FROM, for an entry into (y, x) moving in that direction
        "n": (slice(0, -2), slice(1, -1)), "s": (slice(2, None), slice(1, -1)),
        "w": (slice(1, -1), slice(0, -2)), "e": (slice(1, -1), slice(2, None)),
        "nw": (slice(0, -2), slice(0, -2)), "ne": (slice(0, -2), slice(2, None)),
        "sw": (slice(2, None), slice(0, -2)), "se": (slice(2, None), slice(2, None)),
    }
    bit = {"n": 0, "ne": 1, "e": 2, "se": 3, "s": 4, "sw": 5, "w": 6, "nw": 7}
    ok = {}
    for k, sl in nb.items():
        base = (((core_walk_adj.astype(jnp.int32) >> bit[k]) & 1) != 0) if core_walk_adj is not None else (pas & p_pas[sl])
        if len(k) == 1:  # orthogonal steps through a door tile
            base = base | (pas & p_pas[sl] & (door | p_door[sl]))
        ok[k] = base
    dist0 = jnp.where(seed_mask & pas, jnp.int16(0), inf)

    def _relax(_, d):
        p = jnp.pad(d, 1, constant_values=inf)
        cand = d
        for k, sl in nb.items():
            c = jnp.int16(10) if len(k) == 1 else jnp.int16(14)
            cand = jnp.minimum(cand, jnp.where(ok[k], p[sl] + c, inf))
        return jnp.where(pas, cand, inf)

    return jax.lax.fori_loop(0, iters, _relax, dist0)


def apply_feat_preset_kw(kw, canon):
    if canon.startswith("core_v4"):
        kw["core_brutal_feat"] = True
    if canon.startswith("core_v4") or canon.startswith("core_v5"):
        kw["core_cpp_rules"] = True
        kw["core_brutal_cpp_info"] = True  # faithful to Brutal incl. its hidden-info reads (user decision 18 Dec)
