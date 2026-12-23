"""Core v4: exact OpenXcom (Xilmi Brutal-OXCE) firing accuracy, shot spread and turn-limit truncation.

Flags (EnvParams, default OFF; on in every core_v4_* preset):
  core_acc_v4    exact accuracy chain + vanilla range dropoff + integer applyAccuracy spread
  core_trunc_v4  turn limit = time-limit truncation (no terminal draw reward; trainer bootstraps V(s_T))

1. Range dropoff. RuleItem::calculateLimits (RuleItem.cpp:2390-2414): upperLimit = aimRange for every shot mode
   unless Options::battleUFOExtenderAccuracy, which defaults to false (Options.cpp:254). aimRange = 200
   (RuleItem.cpp:203), minRange 0, dropoff 2 (RuleItem.cpp:179). So vanilla applies 2%/tile only past 200 tiles
   (Projectile.cpp:621-637, fractional distance, no floor): never on a Core map. The AI copy
   (AIModule.cpp:5143-5167) is gated by the same option.
2. Firing accuracy. BattleUnit::getFiringAccuracy (BattleUnit.cpp:2804-2862) = firing * modeAcc / 100,
   * kneelBonus(115) / 100, * getAccuracyModifier / 100, where getAccuracyModifier (BattleUnit.cpp:2871-2898) =
   max(10, 25*hp/maxHP + 75 - 10*wounds), wounds = head + both arms for a two-handed weapon, else head + the arm
   holding it (Core: right hand). Then ProjectileFlyBState.cpp:479-561 passes accuracy/100.0 to
   Projectile::applyAccuracy (Projectile.cpp:611-760), spread mode 1 (Options.cpp:591), ported here in integers.
   Hit test: the deviated ray is traced by core_fire_v4._ray_first_hit (cylinder units, tile terrain): LOFTEMPS
   voxel shapes need the original game files, so that part stays an approximation.
3. Truncation. Reaching max_turns with both sides alive is a time-limit cutoff, not a result. The env still sets
   done (episode resets) but gives no terminal reward; the trainer adds gamma * V(s_T) at that tick
   (trunc_bootstrap), which is the standard time-limit bootstrap folded into the reward.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import BODYPART_HEAD, BODYPART_LEFTARM, BODYPART_RIGHTARM

AIM_RANGE = 200.0   # RuleItem.cpp:203 _confAimed.range (used for every mode, battleUFOExtenderAccuracy=false)
DROPOFF = 2         # RuleItem.cpp:179
KNEEL_BONUS = 115   # Mod.cpp:438 _kneelBonusGlobal
_SPREAD_K = 0.839   # Projectile.cpp:651
_SECOND = 0.85      # Projectile.cpp:734


def _trunc_fix_table():
    """Exact IEEE-754 double table for `int(r - (p / 100.0) * 100.0) - (r - p)` (Projectile.cpp:702).

    Indexed by `[r, p]` for `r in 0..100`, `p in 0..511` (~51 KB). Avoids the ULP bug where
    `r - p >= 16` absorbs the `(p / 100.0) * 100.0 - p` rounding error in float64.
    """
    r_arr = np.arange(101, dtype=np.float64)[:, None]
    p_arr = np.arange(512, dtype=np.float64)[None, :]
    exact = np.trunc(r_arr - (p_arr / 100.0) * 100.0).astype(np.int32)
    naive = (np.arange(101, dtype=np.int32)[:, None] - np.arange(512, dtype=np.int32)[None, :])
    return (exact - naive).astype(np.int8)


_FIX = _trunc_fix_table()


def wounds_for_weapon(state, uid, two_handed):
    if state.unit_body_wounds is None:
        return state.unit_wounds[uid].astype(jnp.int32)
    bw = state.unit_body_wounds[uid].astype(jnp.int32)
    return bw[BODYPART_HEAD] + bw[BODYPART_RIGHTARM] + jnp.where(two_handed, bw[BODYPART_LEFTARM], 0)


def firing_accuracy_pct(firing, mode_acc, kneel, hp, max_hp, wounds, two_handed=False, has_offhand=False):
    """BattleUnit::getFiringAccuracy + getAccuracyModifier, integer as in C++ (BattleUnit.cpp:2804-2899)."""
    acc = (firing.astype(jnp.int32) * mode_acc.astype(jnp.int32)) // 100
    acc = jnp.where(jnp.asarray(two_handed) & jnp.asarray(has_offhand), (acc * 80) // 100, acc)
    acc = jnp.where(kneel, (acc * KNEEL_BONUS) // 100, acc)
    mod = jnp.maximum(10, (25 * hp) // jnp.maximum(max_hp, 1) + 75 - 10 * wounds)
    return (acc * mod) // 100


def unit_firing_accuracy(state, params, uid, mode_acc, weapon_id):
    two = params.rules.weapon_two_handed[weapon_id]
    return firing_accuracy_pct(state.unit_firing[uid], mode_acc, state.unit_kneeling[uid], state.unit_hp[uid],
                               state.unit_max_hp[uid], wounds_for_weapon(state, uid, two))


def vanilla_dropoff_pct(acc_pct, s_pos, t_pos):
    """Projectile.cpp:621-637 with upperLimit = 200 (all modes). Exact float subtraction."""
    d = jnp.sqrt(jnp.sum((t_pos - s_pos).astype(jnp.float32) ** 2))
    loss = jnp.float32(DROPOFF) * jnp.maximum(d - jnp.float32(AIM_RANGE), jnp.float32(0.0))
    return jnp.maximum(jnp.float32(0.0), acc_pct.astype(jnp.float32) - loss)


def apply_accuracy_target(key, org, tgt, acc_pct):
    """Projectile::applyAccuracy (Projectile.cpp:611-760), shootingSpreadMode 1, integer voxels (y, x, z).
    Returns the deviated target voxel (the caller extends the line through it)."""
    org = org.astype(jnp.int32)
    tgt = tgt.astype(jnp.int32)
    ydist, xdist, zdist = jnp.abs(org[0] - tgt[0]), jnp.abs(org[1] - tgt[1]), jnp.abs(org[2] - tgt[2])
    xy = jnp.where(xdist <= ydist, xdist // 4 + ydist, xdist + ydist // 4)
    xy = jnp.floor(xy.astype(jnp.float32) * _SPREAD_K).astype(jnp.int32)
    zs = jnp.where(xy <= zdist, xy // 2 + zdist, xy + zdist // 2)
    k_r, k_c, k_z = jax.random.split(key, 3)
    r = jax.random.randint(k_r, (), 0, 101)
    p = jnp.clip(acc_pct.astype(jnp.int32), 0, 511)
    fix = jnp.asarray(_FIX)
    raw = (r - p) + fix[r, p].astype(jnp.int32)
    dev = jnp.where(raw >= 0, raw + 50, raw + 10)
    dev = jnp.maximum(1, jax.lax.div(zs * dev, jnp.int32(200)))
    dev1 = jnp.floor(dev.astype(jnp.float32) * _SECOND).astype(jnp.int32)
    # 15 tries; try 0 uses dev, tries 1..14 use dev*0.85 (set after the first miss); the last try is kept.
    devs = jnp.concatenate([dev[None], jnp.broadcast_to(dev1, (14,))])
    u = jax.random.uniform(k_c, (15, 2))
    d_xy = jnp.floor(u * (devs[:, None] + 1).astype(jnp.float32)).astype(jnp.int32) - (devs // 2)[:, None]
    rad = devs // 2
    inside = jnp.sum(d_xy ** 2, axis=1) <= rad ** 2
    i = jnp.where(jnp.any(inside), jnp.argmax(inside), 14)
    dfin = devs[i]
    dz = jax.random.randint(k_z, (), 0, dfin // 2 + 1) // 2 - dfin // 8
    return jnp.stack([tgt[0] + d_xy[i, 1], tgt[1] + d_xy[i, 0], tgt[2] + dz])


def core_ballistic_hit_exact(key, state, shooter_idx, target_idx, eff_acc_pct, fire_active, full_range: bool = False, aim_vox=None, use_cpp_ray=None, return_pos: bool = False):
    from jaxcom.mechanics.core_fire_v4 import (
        _AIM_STEPS, _N_STEPS, _find_aim, _ray_first_hit, full_map_ray_steps,
        get_origin_voxel_cpp, calc_line_voxel_cpp_pos,
    )

    s_pos = state.unit_pos[shooter_idx]
    s_kneel = state.unit_kneeling[shooter_idx]
    n_steps = full_map_ray_steps(*state.terrain.shape) if full_range else _N_STEPS
    aim_steps = n_steps if full_range else _AIM_STEPS
    neg1 = jnp.int32(-1)

    def _old_hit(_):
        _, aim = _find_aim(state, shooter_idx, target_idx, aim_steps=aim_steps)
        org = jnp.stack([s_pos[0] * 16 + 8, s_pos[1] * 16 + 8, jnp.where(s_kneel, 10, 18)]).astype(jnp.int32)
        new_t = apply_accuracy_target(key, org, jnp.floor(aim), eff_acc_pct).astype(jnp.float32)
        # extendLine: a deviated target on the muzzle itself keeps the original direction
        same = jnp.all(new_t[:2] == org[:2].astype(jnp.float32))
        new_t = jnp.where(same, aim, new_t)
        hit, uid = _ray_first_hit(state, shooter_idx, s_pos, s_kneel, new_t, n_steps)
        hit = hit & fire_active
        out_uid = jnp.where(hit, uid, target_idx).astype(jnp.asarray(target_idx).dtype)
        if return_pos:
            return hit, out_uid, neg1, neg1, neg1
        return hit, out_uid

    if full_range and aim_vox is not None:
        from jaxcom.mechanics.batching import compact_gwhen
        from jaxcom.mechanics.pallas_voxel_3d import pallas_calc_line_voxel_pos, pallas_voxel_enabled

        use_cpp = jnp.bool_(True) if use_cpp_ray is None else jnp.asarray(use_cpp_ray, dtype=jnp.bool_)
        fa_b = jnp.asarray(fire_active, dtype=jnp.bool_)
        cpp_act = fa_b & use_cpp
        old_act = fa_b & (~use_cpp)
        t_dtype = jnp.asarray(target_idx).dtype
        tgt_typed = jnp.asarray(target_idx, dtype=t_dtype)

        def _prep_cpp_ray():
            org = get_origin_voxel_cpp(s_pos, s_kneel, state.unit_pos[target_idx])
            new_t = apply_accuracy_target(key, org, aim_vox, eff_acc_pct)
            # Projectile.cpp:768-783: extendLine to 16000 voxels along (origin -> deviated target)
            dx_f = (new_t[1] - org[1]).astype(jnp.float32)
            dy_f = (new_t[0] - org[0]).astype(jnp.float32)
            dz_f = (new_t[2] - org[2]).astype(jnp.float32)
            xy_f = jnp.sqrt(dx_f * dx_f + dy_f * dy_f)
            has_dir = (xy_f > 0.0) | (dz_f != 0.0)
            rot = jnp.arctan2(dy_f, dx_f)
            tilt = jnp.arctan2(dz_f, xy_f)
            ext_x = jnp.where(has_dir, jnp.trunc(org[1].astype(jnp.float32) + jnp.float32(16000.0) * jnp.cos(rot) * jnp.cos(tilt)).astype(jnp.int32), aim_vox[1])
            ext_y = jnp.where(has_dir, jnp.trunc(org[0].astype(jnp.float32) + jnp.float32(16000.0) * jnp.sin(rot) * jnp.cos(tilt)).astype(jnp.int32), aim_vox[0])
            ext_z = jnp.where(has_dir, jnp.trunc(org[2].astype(jnp.float32) + jnp.float32(16000.0) * jnp.sin(tilt)).astype(jnp.int32), aim_vox[2])
            return org, ext_y, ext_x, ext_z

        if pallas_voxel_enabled():
            org, ext_y, ext_x, ext_z = _prep_cpp_ray()
            c_hit, c_uid, c_hy, c_hx, c_hz = pallas_calc_line_voxel_pos(
                state, shooter_idx, org[0], org[1], org[2], ext_y, ext_x, ext_z, cpp_act,
            )
        else:
            def _trace_cpp(_):
                org, ext_y, ext_x, ext_z = _prep_cpp_ray()
                return calc_line_voxel_cpp_pos(state, shooter_idx, org[0], org[1], org[2], ext_y, ext_x, ext_z)
            c_hit, c_uid, c_hy, c_hx, c_hz = compact_gwhen(
                cpp_act,
                _trace_cpp,
                (jnp.bool_(False), neg1, neg1, neg1, neg1),
            )
        c_hit = c_hit & cpp_act
        c_out_uid = jnp.where(c_hit, c_uid, target_idx).astype(t_dtype)

        def _old_hit_packed(_):
            res_o = _old_hit(None)
            if return_pos:
                return res_o
            return res_o[0], res_o[1], neg1, neg1, neg1

        o_hit, o_uid, o_hy, o_hx, o_hz = compact_gwhen(
            old_act,
            _old_hit_packed,
            (jnp.bool_(False), tgt_typed, neg1, neg1, neg1),
        )
        hit = jnp.where(use_cpp, c_hit, o_hit)
        out_uid = jnp.where(use_cpp, c_out_uid, o_uid).astype(t_dtype)
        hy = jnp.where(use_cpp, c_hy, o_hy)
        hx = jnp.where(use_cpp, c_hx, o_hx)
        hz = jnp.where(use_cpp, c_hz, o_hz)
        if return_pos:
            return hit, out_uid, hy, hx, hz
        return hit, out_uid

    return _old_hit(None)


def ai_mode_scores_exact(acc_pcts, power, armor, dist, tu, tu_costs, auto_shots, shot_base):
    """brutalScoreFiringMode (AIModule.cpp:5121-5401) with exact accuracy, damageTypeMod, and no dropoff (option off):
    score = damage * accuracy * shots * TU/cost * dtm, accuracy = a + (1 - a)/distance."""
    from jaxcom.core_brutal_full import _damage_type_mod
    dmg = jnp.maximum(0.0, (2.0 * power - armor) * 0.5)
    dtm = _damage_type_mod(dmg, stun_type=False)
    dist1 = jnp.maximum(dist, 1.0)

    def one(pct, shots, cost):
        p = pct.astype(jnp.float32) / 100.0
        acc = jnp.where(p > 0.0, jnp.minimum(1.0, p + jnp.maximum(1.0 - p, 0.0) / dist1), 0.0)
        n = shots * tu.astype(jnp.float32) / jnp.maximum(cost.astype(jnp.float32), 1.0)
        sc = jnp.where(n >= 1.0, dmg * acc * n * dtm, 0.0)
        return jnp.where(sc > 0.0, sc + shot_base, -5.0)

    (ps, pa, pu), (cs, ca, cu) = acc_pcts, tu_costs
    return one(ps, 1.0, cs), one(pa, 1.0, ca), one(pu, auto_shots, cu)


# ---------------------------------------------------------------- truncation
def is_truncated(st, params):
    """Batched or single state: turn limit reached with both sides alive and no objective result."""
    n = st.unit_alive.shape[-1] // 2
    both = jnp.any(st.unit_alive[..., :n], axis=-1) & jnp.any(st.unit_alive[..., n:], axis=-1)
    return (st.turn_count >= params.max_turns) & both & (st.winner == 2)


def trunc_bootstrap(env, apply_fn, net_params, next_st, env_params, learner_teams, c0, c1, done, gamma):
    """gamma * V_learner(s_T) on ticks that ended by truncation, else 0. Runs the net only when some env truncated."""
    trunc = done & is_truncated(next_st, env_params)

    def _v(_):
        obs = jax.vmap(env.get_obs_for_team, in_axes=(0, None, 0))(next_st, env_params, learner_teams)
        lc = jnp.where((learner_teams == 0)[:, None], c0, c1)
        _, v, _ = apply_fn(net_params, obs, lc, jnp.zeros_like(done))
        return jnp.where(trunc, gamma * v.astype(jnp.float32), 0.0)

    return jax.lax.cond(jnp.any(trunc), _v, lambda _: jnp.zeros(done.shape, jnp.float32), None)


def no_draw_reward_on_trunc(next_state, params, t0_alive, t1_alive, obj_victory, term_r0, term_r1):
    trunc = (next_state.turn_count >= params.max_turns) & t0_alive & t1_alive & ~obj_victory
    return jnp.where(trunc, 0.0, term_r0), jnp.where(trunc, 0.0, term_r1)


def apply_v4_acc(kw, canon):
    if canon.startswith("core_v4"):
        kw.update(core_acc_v4=True, core_trunc_v4=True, max_turns=200)  # ~100 rounds
