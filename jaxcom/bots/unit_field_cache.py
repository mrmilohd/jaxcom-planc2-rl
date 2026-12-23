"""Per-unit enemy-field cache (`UnitFieldCache`) for the 7 non-acting allies in Brutal AI (R6.10).

Within an AI turn (~17-34 consecutive actions), only ONE ally `u*` acts per step. On ~85-90% of
actions (walk/turn/kneel/reload without spotting/killing enemies or altering terrain/smoke/light),
every enemy-side field (`enemy_reach_tu_v9`, `disc_threat_grid_v9`) and every per-unit enemy-field
table for the 7 non-acting allies `u != u*`:
  - `u_sp7` (7x7 spotters) & `u_sp9` (cur + 8 move spotters)
  - `u_rf9` (cur + 8 move RF danger incl. armed civilians)
  - `u_cov9` (cur + 8 move `_directional_cover_value`)
  - `u_disc7` (7x7 `discover_threat` + cur/8 move)
  - `u_cost7`, `u_fdir7`, `u_best_atk7_sc`, `u_best_atk_fdir` (v10/v11 7x7 Bellman-Ford + 49x8x3 firing-point search)
is **100% mathematically bit-exact** and can be reused without running a single ray, cover check,
RF check, or 7x7 lookahead for those 7 allies!

Dirty `(game, unit)` slots (~1/8 of active units) are evaluated via cross-batch `(B, n)` compaction
(`compact_eval_unit_tree`, `@custom_vmap`), so at `B = 2048` only the ~1/8 dirty slots execute.
Kept completely outside `EnvState` so `EnvState`'s 147 leaves and `integ/ref.py` checksums are
100% untouched.

Switch:
  - `JAXCOM_UNIT_FIELD_CACHE=0`: disable reuse (always mark all units dirty for A/B parity).
"""

from __future__ import annotations

import os
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap
from flax import struct

from jaxcom.state import EnvParams, EnvState

_UFC_ENABLED = os.environ.get("JAXCOM_UNIT_FIELD_CACHE", "1") != "0"


def unit_field_cache_enabled() -> bool:
    return _UFC_ENABLED


@struct.dataclass
class UnitFieldCache:
    """Explicit per-unit enemy-field cache pytree (lives outside EnvState, vmap/jit native)."""
    # Side-wide enemy-environment validity & snapshot
    valid: jnp.ndarray               # bool ()
    team: jnp.ndarray                # int32 ()
    main_goal: jnp.ndarray           # int32 (2,)
    prev_terrain: jnp.ndarray        # uint8 (H, W)
    prev_smoke: jnp.ndarray          # uint8 (H, W)
    prev_eff_shade: jnp.ndarray      # int32 (H, W)
    prev_edge_w: jnp.ndarray         # uint8 (H, W)
    prev_edge_n: jnp.ndarray         # uint8 (H, W)
    prev_door_orig: jnp.ndarray      # bool (H, W)
    prev_roof: jnp.ndarray           # bool (H, W)
    prev_elev: jnp.ndarray           # int8 (H, W)
    prev_unit_team: jnp.ndarray      # int32 (2N,)
    prev_enemy_ids: jnp.ndarray      # int32 (N,)
    prev_e_pos: jnp.ndarray          # int32 (N, 2)
    prev_e_vis: jnp.ndarray          # bool (N,)
    prev_e_vis_strict: jnp.ndarray   # bool (N,)
    prev_e_can_rf: jnp.ndarray       # bool (N,)
    prev_e_rf_score: jnp.ndarray     # float32 (N,)
    prev_e_wpn_pow: jnp.ndarray      # float32 (N,)
    prev_e_max_r_sq: jnp.ndarray     # int32 (N,)
    prev_e_facing: jnp.ndarray       # int32 (N,)
    prev_e_turret: jnp.ndarray       # int32 (N,)
    prev_e_got_hit: jnp.ndarray      # bool (N,)
    prev_e_is_large: jnp.ndarray     # bool (N,)
    prev_e_hp: jnp.ndarray           # int32 (N,)
    prev_e_max_hp: jnp.ndarray       # int32 (N,)
    prev_e_tu: jnp.ndarray           # int32 (N,)
    prev_e_max_tu: jnp.ndarray       # int32 (N,)
    prev_e_wounds: jnp.ndarray       # int32 (N,)
    prev_e_bw: jnp.ndarray           # int32 (N, 6) or (N, 1)
    prev_e_offhand: jnp.ndarray      # bool (N,)
    prev_e_wid: jnp.ndarray          # int32 (N,)
    prev_e_firing: jnp.ndarray       # int32 (N,)
    prev_e_species: jnp.ndarray      # int32 (N,)
    prev_e_armor: jnp.ndarray        # int32 (N, 4)
    prev_e_armor_id: jnp.ndarray     # int32 (N,)
    prev_e_kneeling: jnp.ndarray     # bool (N,)
    prev_civ_pos: jnp.ndarray        # int32 (C, 2)
    prev_civ_alive: jnp.ndarray      # bool (C,)
    prev_dead_ally: jnp.ndarray      # bool (2N,)
    prev_dead_pos: jnp.ndarray       # int32 (2N, 2)
    # Cached side-wide enemy maps
    enemy_reach_tu_v9: jnp.ndarray   # float32 (H, W)
    disc_threat_grid_v9: jnp.ndarray # float32 (H, W)
    # Per-ally (N,) snapshots
    u_valid: jnp.ndarray             # bool (N,)
    u_atk7_valid: jnp.ndarray        # bool (N,)
    u_prev_uid: jnp.ndarray          # int32 (N,)
    u_prev_pos: jnp.ndarray          # int32 (N, 2)
    u_prev_tu: jnp.ndarray           # int32 (N,)
    u_prev_max_tu: jnp.ndarray       # int32 (N,)
    u_prev_kneeling: jnp.ndarray     # bool (N,)
    u_prev_facing: jnp.ndarray       # int32 (N,)
    u_prev_hp: jnp.ndarray           # int32 (N,)
    u_prev_max_hp: jnp.ndarray       # int32 (N,)
    u_prev_wounds: jnp.ndarray       # int32 (N,)
    u_prev_bw: jnp.ndarray           # int32 (N, 6) or (N, 1)
    u_prev_wid: jnp.ndarray          # int32 (N,)
    u_prev_ammo: jnp.ndarray         # int32 (N,)
    u_prev_alive: jnp.ndarray        # bool (N,)
    u_prev_is_large: jnp.ndarray     # bool (N,)
    u_prev_flying: jnp.ndarray       # bool (N,)
    u_prev_reactions: jnp.ndarray    # int32 (N,)
    u_prev_firing: jnp.ndarray       # int32 (N,)
    u_prev_armor_id: jnp.ndarray     # int32 (N,)
    u_prev_hit_by: jnp.ndarray       # bool (N, N) or (N, 1)
    u_prev_grid7: jnp.ndarray        # int8 (N, 7, 7)
    u_prev_fire7: jnp.ndarray        # uint8 (N, 7, 7)
    u_prev_vis7: jnp.ndarray         # bool (N, 7, 7)
    u_prev_tu_cost7: jnp.ndarray     # uint8 (N, 7, 7)
    # Cached per-unit enemy-field tables
    u_sp7: jnp.ndarray               # int32 (N, 7, 7)
    u_sp9: jnp.ndarray               # int32 (N, 9)
    u_rf9: jnp.ndarray               # float32 (N, 9)
    u_cov9: jnp.ndarray              # float32 (N, 9)
    u_disc7: jnp.ndarray             # float32 (N, 7, 7)
    u_cost7: jnp.ndarray             # int32 (N, 7, 7)
    u_fdir7: jnp.ndarray             # int32 (N, 7, 7)
    u_best_atk7_sc: jnp.ndarray      # float32 (N,)
    u_best_atk_fdir: jnp.ndarray     # int32 (N,)


def init_unit_field_cache(state: EnvState, params: EnvParams, n: int) -> UnitFieldCache:
    """Create an invalidated (cold) `UnitFieldCache` with exact shapes/dtypes for `state`."""
    h, w = state.terrain.shape
    n_tot = int(state.unit_alive.shape[0])
    n_civ = int(state.civ_alive.shape[0])
    bw_w = int(state.unit_body_wounds.shape[-1]) if state.unit_body_wounds is not None else 1
    hb_w = n if (params.enable_exact_hit_memory_and_berserk and state.unit_was_hit_by is not None) else 1

    z_u8 = jnp.zeros((h, w), dtype=jnp.uint8)
    z_i8 = jnp.zeros((h, w), dtype=jnp.int8)
    z_b = jnp.zeros((h, w), dtype=jnp.bool_)
    z_i32 = jnp.zeros((h, w), dtype=jnp.int32)
    z_f32 = jnp.zeros((h, w), dtype=jnp.float32)

    return UnitFieldCache(
        valid=jnp.bool_(False),
        team=jnp.int32(-1),
        main_goal=jnp.array([-1, -1], dtype=jnp.int32),
        prev_terrain=z_u8,
        prev_smoke=z_u8,
        prev_eff_shade=z_i32,
        prev_edge_w=z_u8,
        prev_edge_n=z_u8,
        prev_door_orig=z_b,
        prev_roof=z_b,
        prev_elev=z_i8,
        prev_unit_team=jnp.zeros((n_tot,), dtype=jnp.int32),
        prev_enemy_ids=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_pos=jnp.zeros((n, 2), dtype=jnp.int32),
        prev_e_vis=jnp.zeros((n,), dtype=jnp.bool_),
        prev_e_vis_strict=jnp.zeros((n,), dtype=jnp.bool_),
        prev_e_can_rf=jnp.zeros((n,), dtype=jnp.bool_),
        prev_e_rf_score=jnp.zeros((n,), dtype=jnp.float32),
        prev_e_wpn_pow=jnp.zeros((n,), dtype=jnp.float32),
        prev_e_max_r_sq=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_facing=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_turret=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_got_hit=jnp.zeros((n,), dtype=jnp.bool_),
        prev_e_is_large=jnp.zeros((n,), dtype=jnp.bool_),
        prev_e_hp=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_max_hp=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_tu=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_max_tu=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_wounds=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_bw=jnp.zeros((n, bw_w), dtype=jnp.int32),
        prev_e_offhand=jnp.zeros((n,), dtype=jnp.bool_),
        prev_e_wid=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_firing=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_species=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_armor=jnp.zeros((n, 4), dtype=jnp.int32),
        prev_e_armor_id=jnp.zeros((n,), dtype=jnp.int32),
        prev_e_kneeling=jnp.zeros((n,), dtype=jnp.bool_),
        prev_civ_pos=jnp.zeros((n_civ, 2), dtype=jnp.int32),
        prev_civ_alive=jnp.zeros((n_civ,), dtype=jnp.bool_),
        prev_dead_ally=jnp.zeros((n_tot,), dtype=jnp.bool_),
        prev_dead_pos=jnp.full((n_tot, 2), jnp.int32(-1), dtype=jnp.int32),
        enemy_reach_tu_v9=z_f32,
        disc_threat_grid_v9=z_f32,
        u_valid=jnp.zeros((n,), dtype=jnp.bool_),
        u_atk7_valid=jnp.zeros((n,), dtype=jnp.bool_),
        u_prev_uid=jnp.full((n,), jnp.int32(-1), dtype=jnp.int32),
        u_prev_pos=jnp.full((n, 2), jnp.int32(-1), dtype=jnp.int32),
        u_prev_tu=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_max_tu=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_kneeling=jnp.zeros((n,), dtype=jnp.bool_),
        u_prev_facing=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_hp=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_max_hp=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_wounds=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_bw=jnp.zeros((n, bw_w), dtype=jnp.int32),
        u_prev_wid=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_ammo=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_alive=jnp.zeros((n,), dtype=jnp.bool_),
        u_prev_is_large=jnp.zeros((n,), dtype=jnp.bool_),
        u_prev_flying=jnp.zeros((n,), dtype=jnp.bool_),
        u_prev_reactions=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_firing=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_armor_id=jnp.zeros((n,), dtype=jnp.int32),
        u_prev_hit_by=jnp.zeros((n, hb_w), dtype=jnp.bool_),
        u_prev_grid7=jnp.zeros((n, 7, 7), dtype=jnp.int8),
        u_prev_fire7=jnp.zeros((n, 7, 7), dtype=jnp.uint8),
        u_prev_vis7=jnp.zeros((n, 7, 7), dtype=jnp.bool_),
        u_prev_tu_cost7=jnp.zeros((n, 7, 7), dtype=jnp.uint8),
        u_sp7=jnp.zeros((n, 7, 7), dtype=jnp.int32),
        u_sp9=jnp.zeros((n, 9), dtype=jnp.int32),
        u_rf9=jnp.zeros((n, 9), dtype=jnp.float32),
        u_cov9=jnp.zeros((n, 9), dtype=jnp.float32),
        u_disc7=jnp.zeros((n, 7, 7), dtype=jnp.float32),
        u_cost7=jnp.full((n, 7, 7), jnp.int32(999), dtype=jnp.int32),
        u_fdir7=jnp.full((n, 7, 7), jnp.int32(-1), dtype=jnp.int32),
        u_best_atk7_sc=jnp.full((n,), jnp.float32(-1e5), dtype=jnp.float32),
        u_best_atk_fdir=jnp.full((n,), jnp.int32(-1), dtype=jnp.int32),
    )


def compact_eval_unit_tree(
    u_active: jnp.ndarray,
    eval_fn: Callable[[jnp.ndarray], Any],
    default_tree: Any,
    *,
    frac: int = 4,
    min_k: int = 8,
) -> Any:
    """Cross-batch `(B, n)` compacted per-unit evaluator for arbitrary pytree outputs (`@custom_vmap`).

    Evaluates `eval_fn(local_u)` ONLY on `(b, u)` pairs where `u_active[b, u]` is True; inactive
    pairs retain `default_tree[b, u]`. Executes 0 loop iterations when no unit in the batch is active.
    """
    n = int(u_active.shape[0])
    def_leaves, def_tdef = jax.tree_util.tree_flatten(default_tree)
    n_out = len(def_leaves)

    out_tdef_box: list[Any] = []

    def _flat_eval(lu):
        o = eval_fn(lu)
        ols, otd = jax.tree_util.tree_flatten(o)
        if not out_tdef_box:
            out_tdef_box.append(otd)
        return tuple(ols)

    from jaxcom.mechanics.r3cache import suppress as _r3_suppress
    with _r3_suppress():
        closed = jax.make_jaxpr(_flat_eval)(jnp.int32(0))
    consts = list(closed.consts)
    out_avals = [v.aval for v in closed.jaxpr.outvars]

    def _run_one(lu, c_ls):
        ols = jax.core.eval_jaxpr(closed.jaxpr, list(c_ls), lu)
        return tuple(jnp.asarray(o, dtype=av.dtype) for o, av in zip(ols, out_avals))

    @custom_vmap
    def _cu(act_n, *rest):
        d_ls = rest[:n_out]
        c_ls = rest[n_out:]

        def _one(u):
            def _t(_):
                return _run_one(u, c_ls)
            def _f(_):
                return tuple(jnp.asarray(d[u], dtype=av.dtype) for d, av in zip(d_ls, out_avals))
            return jax.lax.cond(act_n[u], _t, _f, None)

        return jax.vmap(_one)(jnp.arange(n, dtype=jnp.int32))

    @_cu.def_vmap
    def _cu_rule(axis_size, in_batched, act_n, *rest):
        bsz = int(axis_size)
        act_b = in_batched[0]
        d_ls = rest[:n_out]
        d_b = in_batched[1 : 1 + n_out]
        c_ls = rest[n_out:]
        c_b = in_batched[1 + n_out :]
        if not act_b:
            act_n = jnp.broadcast_to(act_n, (bsz, n))
        tot = bsz * n
        act_f = act_n.reshape(tot)
        outs0 = tuple(
            (jnp.asarray(d, dtype=av.dtype) if b else jnp.broadcast_to(jnp.asarray(d, dtype=av.dtype), (bsz, n) + tuple(av.shape))).reshape((tot,) + tuple(av.shape))
            for d, b, av in zip(d_ls, d_b, out_avals)
        )

        k = min(tot, max(min_k, -(-tot // max(1, frac))))
        n_chunks = -(-tot // k)
        cnt = jnp.sum(act_f.astype(jnp.int32))
        idx_all = jnp.nonzero(act_f, size=n_chunks * k, fill_value=0)[0].astype(jnp.int32)
        first = jnp.argmax(act_f).astype(jnp.int32)
        lane_iota = jnp.arange(k, dtype=jnp.int32)
        sentinel = jnp.int32(tot)

        v_run = jax.vmap(_run_one, in_axes=(0, tuple(0 if b else None for b in c_b)))

        def _body(carry):
            j, outs = carry
            base = j * jnp.int32(k)
            sl = jax.lax.dynamic_slice(idx_all, (base,), (k,))
            valid_slot = (base + lane_iota) < cnt
            sel = jnp.where(valid_slot, sl, first)
            g_sel = sel // jnp.int32(n)
            u_sel = sel % jnp.int32(n)
            sub_c = tuple(c[g_sel] if b else c for c, b in zip(c_ls, c_b))
            res = v_run(u_sel, sub_c)
            dst = jnp.where(valid_slot, sl, sentinel)
            outs_n = tuple(o.at[dst].set(r, mode="drop") for o, r in zip(outs, res))
            return j + jnp.int32(1), outs_n

        _, outs_fin = jax.lax.while_loop(
            lambda c: c[0] * jnp.int32(k) < cnt,
            _body,
            (jnp.int32(0), outs0),
        )
        outs_shaped = tuple(o.reshape((bsz, n) + tuple(av.shape)) for o, av in zip(outs_fin, out_avals))
        return outs_shaped, (True,) * n_out

    res_ls = _cu(u_active, *def_leaves, *consts)
    return jax.tree_util.tree_unflatten(out_tdef_box[0], list(res_ls))


def compute_unit_cache_dirty(
    cache: UnitFieldCache,
    state: EnvState,
    params: EnvParams,
    team: jnp.ndarray,
    main_goal: jnp.ndarray,
    eff_sh_grid: jnp.ndarray,
    vis_team: jnp.ndarray,
    ally_ids: jnp.ndarray,
    enemy_ids: jnp.ndarray,
    e_pos: jnp.ndarray,
    e_vis: jnp.ndarray,
    e_vis_strict: jnp.ndarray,
    e_can_rf: jnp.ndarray,
    e_rf_score: jnp.ndarray,
    e_wpn_pow: jnp.ndarray,
    e_max_r_sq: jnp.ndarray,
    h: int,
    w: int,
):
    """Compute exact `(side_env_ok, u_dirty, u_atk7_dirty, snap)` for `UnitFieldCache`.

    `side_env_ok` is True iff every side-wide enemy & terrain/smoke/light/door/corpse input matches `cache`.
    `u_dirty[u]` is True iff ally `u` needs its `(sp7, sp9, rf9, cov9, disc7)` recomputed.
    `u_atk7_dirty[u]` is True iff ally `u` needs its 7x7 Bellman-Ford + v11 attack-cell search recomputed.
    """
    n = int(ally_ids.shape[0])
    z_u8 = jnp.zeros((h, w), dtype=jnp.uint8)
    z_b = jnp.zeros((h, w), dtype=jnp.bool_)

    ew_cur = state.edge_w if (params.enable_edge_walls and state.edge_w is not None) else z_u8
    en_cur = state.edge_n if (params.enable_edge_walls and state.edge_n is not None) else z_u8
    roof_cur = state.roof_mask if (params.enable_brutal_ai_v8 and params.enable_roof_shade and state.roof_mask is not None) else z_b

    e_turret_cur = (
        state.unit_turret_facing[enemy_ids].astype(jnp.int32)
        if (params.enable_hwp_turret and state.unit_turret_facing is not None)
        else jnp.zeros((n,), dtype=jnp.int32)
    )
    e_bw_cur = (
        state.unit_body_wounds[enemy_ids].astype(jnp.int32)
        if state.unit_body_wounds is not None
        else jnp.zeros((n, 1), dtype=jnp.int32)
    )
    e_off_cur = (
        state.unit_offhand_occupied[enemy_ids]
        if state.unit_offhand_occupied is not None
        else jnp.zeros((n,), dtype=jnp.bool_)
    )
    dead_ally_cur = (~state.unit_alive) & (state.unit_orig_team == team)
    dead_pos_cur = jnp.where(dead_ally_cur[:, None], state.unit_pos, jnp.int32(-1))

    side_env_ok = (
        jnp.bool_(_UFC_ENABLED)
        & cache.valid
        & (team == cache.team)
        & jnp.all(main_goal == cache.main_goal)
        & jnp.all(state.terrain == cache.prev_terrain)
        & jnp.all(state.smoke == cache.prev_smoke)
        & jnp.all(eff_sh_grid == cache.prev_eff_shade)
        & jnp.all(ew_cur == cache.prev_edge_w)
        & jnp.all(en_cur == cache.prev_edge_n)
        & jnp.all(state.door_orig_mask == cache.prev_door_orig)
        & jnp.all(roof_cur == cache.prev_roof)
        & jnp.all(state.terrain_elev == cache.prev_elev)
        & jnp.all(state.unit_team == cache.prev_unit_team)
        & jnp.all(enemy_ids == cache.prev_enemy_ids)
        & jnp.all(e_pos == cache.prev_e_pos)
        & jnp.all(e_vis == cache.prev_e_vis)
        & jnp.all(e_vis_strict == cache.prev_e_vis_strict)
        & jnp.all(e_can_rf == cache.prev_e_can_rf)
        & jnp.all(e_rf_score == cache.prev_e_rf_score)
        & jnp.all(e_wpn_pow == cache.prev_e_wpn_pow)
        & jnp.all(e_max_r_sq == cache.prev_e_max_r_sq)
        & jnp.all(state.unit_facing[enemy_ids] == cache.prev_e_facing)
        & jnp.all(e_turret_cur == cache.prev_e_turret)
        & jnp.all(state.unit_got_hit[enemy_ids] == cache.prev_e_got_hit)
        & jnp.all(state.unit_is_large[enemy_ids] == cache.prev_e_is_large)
        & jnp.all(state.unit_hp[enemy_ids] == cache.prev_e_hp)
        & jnp.all(state.unit_max_hp[enemy_ids] == cache.prev_e_max_hp)
        & jnp.all(state.unit_tu[enemy_ids] == cache.prev_e_tu)
        & jnp.all(state.unit_max_tu[enemy_ids] == cache.prev_e_max_tu)
        & jnp.all(state.unit_wounds[enemy_ids] == cache.prev_e_wounds)
        & jnp.all(e_bw_cur == cache.prev_e_bw)
        & jnp.all(e_off_cur == cache.prev_e_offhand)
        & jnp.all(state.unit_weapon_id[enemy_ids] == cache.prev_e_wid)
        & jnp.all(state.unit_firing[enemy_ids] == cache.prev_e_firing)
        & jnp.all(state.unit_species[enemy_ids] == cache.prev_e_species)
        & jnp.all(state.unit_armor[enemy_ids] == cache.prev_e_armor)
        & jnp.all(state.unit_armor_id[enemy_ids] == cache.prev_e_armor_id)
        & jnp.all(state.unit_kneeling[enemy_ids] == cache.prev_e_kneeling)
        & jnp.all(state.civ_pos == cache.prev_civ_pos)
        & jnp.all(state.civ_alive == cache.prev_civ_alive)
        & jnp.all(dead_ally_cur == cache.prev_dead_ally)
        & jnp.all(dead_pos_cur == cache.prev_dead_pos)
    )

    u_pos = state.unit_pos[ally_ids]
    u_bw = (
        state.unit_body_wounds[ally_ids].astype(jnp.int32)
        if state.unit_body_wounds is not None
        else jnp.zeros((n, 1), dtype=jnp.int32)
    )
    u_hit_by = (
        state.unit_was_hit_by[enemy_ids[:, None], ally_ids[None, :]].T
        if (params.enable_exact_hit_memory_and_berserk and state.unit_was_hit_by is not None)
        else jnp.zeros((n, 1), dtype=jnp.bool_)
    )

    # Extract each ally's 7x7 local grid / fire / vis / tu_cost patches for exact bf7/atk7 invalidation
    offs7 = jnp.arange(-3, 4, dtype=jnp.int32)
    cy7 = jnp.clip(u_pos[:, 0:1, None] + offs7[None, :, None], 0, h - 1)  # (N, 7, 1)
    cx7 = jnp.clip(u_pos[:, 1:2, None] + offs7[None, None, :], 0, w - 1)  # (N, 1, 7)
    u_grid7 = state.unit_grid[cy7, cx7]          # (N, 7, 7)
    u_fire7 = state.fire[cy7, cx7]               # (N, 7, 7)
    u_vis7 = vis_team[cy7, cx7]                  # (N, 7, 7)
    u_tu_cost7 = (
        state.terrain_tu_cost[cy7, cx7].astype(jnp.uint8)
        if (params.enable_terrain_tu_costs and state.terrain_tu_cost is not None)
        else jnp.zeros((n, 7, 7), dtype=jnp.uint8)
    )

    u_self_same = (
        (ally_ids == cache.u_prev_uid)
        & jnp.all(u_pos == cache.u_prev_pos, axis=-1)
        & (state.unit_tu[ally_ids] == cache.u_prev_tu)
        & (state.unit_max_tu[ally_ids] == cache.u_prev_max_tu)
        & (state.unit_kneeling[ally_ids] == cache.u_prev_kneeling)
        & (state.unit_facing[ally_ids] == cache.u_prev_facing)
        & (state.unit_hp[ally_ids] == cache.u_prev_hp)
        & (state.unit_max_hp[ally_ids] == cache.u_prev_max_hp)
        & (state.unit_wounds[ally_ids] == cache.u_prev_wounds)
        & jnp.all(u_bw == cache.u_prev_bw, axis=-1)
        & (state.unit_weapon_id[ally_ids] == cache.u_prev_wid)
        & (state.unit_ammo[ally_ids] == cache.u_prev_ammo)
        & (state.unit_alive[ally_ids] == cache.u_prev_alive)
        & (state.unit_is_large[ally_ids] == cache.u_prev_is_large)
        & (state.unit_is_flying[ally_ids] == cache.u_prev_flying)
        & (state.unit_reactions[ally_ids] == cache.u_prev_reactions)
        & (state.unit_firing[ally_ids] == cache.u_prev_firing)
        & (state.unit_armor_id[ally_ids] == cache.u_prev_armor_id)
        & jnp.all(u_hit_by == cache.u_prev_hit_by, axis=-1)
    )
    u_patch7_same = (
        jnp.all(u_grid7 == cache.u_prev_grid7, axis=(1, 2))
        & jnp.all(u_fire7 == cache.u_prev_fire7, axis=(1, 2))
        & jnp.all(u_vis7 == cache.u_prev_vis7, axis=(1, 2))
        & jnp.all(u_tu_cost7 == cache.u_prev_tu_cost7, axis=(1, 2))
    )

    # Note: if enable_strafe_and_run and not enable_brutal_ai_v9, move RF depends on want_retreat -> disable u_rf9 reuse
    u_dirty = (~side_env_ok) | (~cache.u_valid) | (~u_self_same) | (~jnp.all(u_tu_cost7 == cache.u_prev_tu_cost7, axis=(1, 2)))
    u_atk7_dirty = u_dirty | (~cache.u_atk7_valid) | (~u_patch7_same)

    snap = dict(
        team=team,
        main_goal=main_goal,
        prev_terrain=state.terrain,
        prev_smoke=state.smoke,
        prev_eff_shade=eff_sh_grid,
        prev_edge_w=ew_cur,
        prev_edge_n=en_cur,
        prev_door_orig=state.door_orig_mask,
        prev_roof=roof_cur,
        prev_elev=state.terrain_elev,
        prev_unit_team=state.unit_team,
        prev_enemy_ids=enemy_ids,
        prev_e_pos=e_pos,
        prev_e_vis=e_vis,
        prev_e_vis_strict=e_vis_strict,
        prev_e_can_rf=e_can_rf,
        prev_e_rf_score=e_rf_score,
        prev_e_wpn_pow=e_wpn_pow,
        prev_e_max_r_sq=e_max_r_sq,
        prev_e_facing=state.unit_facing[enemy_ids],
        prev_e_turret=e_turret_cur,
        prev_e_got_hit=state.unit_got_hit[enemy_ids],
        prev_e_is_large=state.unit_is_large[enemy_ids],
        prev_e_hp=state.unit_hp[enemy_ids],
        prev_e_max_hp=state.unit_max_hp[enemy_ids],
        prev_e_tu=state.unit_tu[enemy_ids],
        prev_e_max_tu=state.unit_max_tu[enemy_ids],
        prev_e_wounds=state.unit_wounds[enemy_ids],
        prev_e_bw=e_bw_cur,
        prev_e_offhand=e_off_cur,
        prev_e_wid=state.unit_weapon_id[enemy_ids],
        prev_e_firing=state.unit_firing[enemy_ids],
        prev_e_species=state.unit_species[enemy_ids],
        prev_e_armor=state.unit_armor[enemy_ids],
        prev_e_armor_id=state.unit_armor_id[enemy_ids],
        prev_e_kneeling=state.unit_kneeling[enemy_ids],
        prev_civ_pos=state.civ_pos,
        prev_civ_alive=state.civ_alive,
        prev_dead_ally=dead_ally_cur,
        prev_dead_pos=dead_pos_cur,
        u_prev_uid=ally_ids,
        u_prev_pos=u_pos,
        u_prev_tu=state.unit_tu[ally_ids],
        u_prev_max_tu=state.unit_max_tu[ally_ids],
        u_prev_kneeling=state.unit_kneeling[ally_ids],
        u_prev_facing=state.unit_facing[ally_ids],
        u_prev_hp=state.unit_hp[ally_ids],
        u_prev_max_hp=state.unit_max_hp[ally_ids],
        u_prev_wounds=state.unit_wounds[ally_ids],
        u_prev_bw=u_bw,
        u_prev_wid=state.unit_weapon_id[ally_ids],
        u_prev_ammo=state.unit_ammo[ally_ids],
        u_prev_alive=state.unit_alive[ally_ids],
        u_prev_is_large=state.unit_is_large[ally_ids],
        u_prev_flying=state.unit_is_flying[ally_ids],
        u_prev_reactions=state.unit_reactions[ally_ids],
        u_prev_firing=state.unit_firing[ally_ids],
        u_prev_armor_id=state.unit_armor_id[ally_ids],
        u_prev_hit_by=u_hit_by,
        u_prev_grid7=u_grid7,
        u_prev_fire7=u_fire7,
        u_prev_vis7=u_vis7,
        u_prev_tu_cost7=u_tu_cost7,
    )
    return side_env_ok, u_dirty, u_atk7_dirty, snap
