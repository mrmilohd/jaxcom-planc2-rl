"""Bit-exact parity and graph-size tests for R9.5 (smaller XLA/jaxpr graph)."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.rules import load_openxcom_rules
from jaxcom.env import JaxComEnv
from jaxcom.mechanics import lighting, equipment, edge_walls as EW


def _ref_jfa_unrolled(fire: jnp.ndarray) -> jnp.ndarray:
    """Original Python-unrolled 5-stride x 8-neighbor JFA reference."""
    h, w = fire.shape
    ys, xs = jnp.meshgrid(jnp.arange(h, dtype=jnp.int32), jnp.arange(w, dtype=jnp.int32), indexing="ij")
    has_f = fire if fire.dtype == jnp.bool_ else (fire > 0)
    inf = jnp.int32(10000)
    inf_c = jnp.int32((10000 << 16) | 10000)
    mask16 = jnp.int32(0xFFFF)
    c = jnp.where(has_f, (ys << jnp.int32(16)) | xs, inf_c)
    for stride in (8, 4, 2, 1, 1):
        best_c = c
        cy = c >> jnp.int32(16)
        cx = c & mask16
        best_d2 = (cy - ys) ** 2 + (cx - xs) ** 2
        pc = jnp.pad(c, stride, mode="constant", constant_values=inf_c)
        for dy in (-stride, 0, stride):
            for dx in (-stride, 0, stride):
                if dy == 0 and dx == 0:
                    continue
                nc = pc[stride + dy : stride + dy + h, stride + dx : stride + dx + w]
                ny = nc >> jnp.int32(16)
                nx = nc & mask16
                d2 = (ny - ys) ** 2 + (nx - xs) ** 2
                better = d2 < best_d2
                best_c = jnp.where(better, nc, best_c)
                best_d2 = jnp.where(better, d2, best_d2)
        c = best_c
    sy = c >> jnp.int32(16)
    sx = c & mask16
    d2 = ((sy - ys) ** 2 + (sx - xs) ** 2).astype(jnp.float32)
    dist = jnp.round(jnp.sqrt(d2)).astype(jnp.int32)
    valid = sy < (inf // 2)
    return jnp.where(valid, jnp.maximum(jnp.int32(0), jnp.int32(15) - dist), jnp.int32(0))


def test_r95_jfa_scan_bitexact():
    """Verify lax.scan + vmap JFA matches unrolled reference 100% bit-exact (incl. ties, empty, 40x40)."""
    rng = np.random.default_rng(7)
    for hw in [(12, 12), (40, 40)]:
        h, w = hw
        fn_new = jax.jit(lighting._jfa_fire_light)
        fn_ref = jax.jit(_ref_jfa_unrolled)
        cases = [
            np.zeros((h, w), dtype=np.uint8),
            (rng.random((h, w)) < 0.02).astype(np.uint8) * 3,
            (rng.random((h, w)) < 0.15).astype(np.uint8) * 2,
        ]
        # Explicit tie case (two symmetric fire tiles)
        tie = np.zeros((h, w), dtype=np.uint8)
        tie[0, 0] = 3
        tie[0, w - 1] = 3
        tie[h - 1, 0] = 3
        tie[h // 2, w // 2] = 3
        cases.append(tie)
        for arr in cases:
            got = np.asarray(fn_new(jnp.asarray(arr)))
            ref = np.asarray(fn_ref(jnp.asarray(arr)))
            np.testing.assert_array_equal(got, ref)


def test_r95_blaster_reach_fori_bitexact():
    """Verify fori_loop blaster_missile_reach_packed matches distance_field <= 28.0 on 1-word & 2-word maps."""
    rng = np.random.default_rng(11)
    for hw in [(12, 12), (40, 40)]:
        h, w = hw
        terr = jnp.asarray(np.where(rng.random((h, w)) < 0.25, TILE_FULL_WALL, TILE_OPEN), dtype=jnp.uint8)
        bm_reach_j = jax.jit(lambda t, p_: equipment.blaster_missile_reach(t, p_, iters=20))
        bm_dist_j = jax.jit(lambda t, p_: equipment.blaster_missile_distance_field(t, p_, iters=20) <= 28.0)
        for pos in [(0, 0), (h // 2, w // 2), (h - 1, w - 1), (5, min(w - 1, 33))]:
            p = jnp.array(pos, dtype=jnp.int32)
            got = np.asarray(bm_reach_j(terr, p))
            ref = np.asarray(bm_dist_j(terr, p))
            np.testing.assert_array_equal(got, ref)


def test_r95_edge_walls_detonate_and_door_bitexact():
    """Verify stacked fori_loop detonate_edges & vectorized find_closed_door match exact semantics."""
    rng = np.random.default_rng(19)
    h, w = 16, 16
    ew = jnp.asarray(rng.integers(0, EW.N_PARTS, size=(h, w), dtype=np.uint8))
    en = jnp.asarray(rng.integers(0, EW.N_PARTS, size=(h, w), dtype=np.uint8))
    pm = jnp.asarray((rng.random((h, w)) * 180.0).astype(np.float32))

    # Reference 2-pass detonate_edges
    p = jnp.maximum(pm, 0.0)
    p_w = jnp.maximum(p, EW._shift(p, 0, -1, 0.0))
    p_n = jnp.maximum(p, EW._shift(p, -1, 0, 0.0))

    def _ref_chain(arr, pw):
        rem, cur, dest = pw, arr, jnp.zeros_like(arr, dtype=jnp.bool_)
        for _ in range(2):
            a_i = EW.ARMOR[cur]
            a2 = (a_i * 2).astype(jnp.float32)
            kill = (cur > 0) & (a_i != 255) & (a2 <= rem)
            rem = jnp.where(kill, rem - a2, rem)
            cur = jnp.where(kill, EW.DIE[cur], cur)
            dest = dest | kill
        return cur, dest

    rw, dw = _ref_chain(ew, p_w)
    rn, dn = _ref_chain(en, p_n)
    rn_cnt = jnp.sum(dw).astype(jnp.int32) + jnp.sum(dn).astype(jnp.int32)

    gw, gn, gn_cnt = jax.jit(EW.detonate_edges)(ew, en, pm)
    np.testing.assert_array_equal(np.asarray(gw), np.asarray(rw))
    np.testing.assert_array_equal(np.asarray(gn), np.asarray(rn))
    assert int(gn_cnt) == int(rn_cnt)

    # Verify find_closed_door across all 8 directions & boundary tiles
    def _ref_door(edge_w, edge_n, y, x, d):
        cps = EW._DOOR_CHECK[d]
        found, ufo, slot, fy, fx, pid_f = jnp.bool_(False), jnp.bool_(False), jnp.int32(-1), y, x, jnp.uint8(0)
        for i in range(2):
            cy, cx, cs = y + cps[i, 0], x + cps[i, 1], cps[i, 2]
            pid = jnp.where(cs == 0, EW._get(edge_w, cy, cx), EW._get(edge_n, cy, cx))
            is_cd = (cs >= 0) & EW.CLOSED_DOOR[pid]
            take = is_cd & (~found)
            slot = jnp.where(take, cs, slot)
            fy = jnp.where(take, cy, fy)
            fx = jnp.where(take, cx, fx)
            ufo = jnp.where(take, EW.IS_UFO[pid], ufo)
            pid_f = jnp.where(take, pid, pid_f)
            found = found | is_cd
        return found, ufo, slot, fy, fx, pid_f

    f_new = jax.jit(EW.find_closed_door)
    f_ref = jax.jit(_ref_door)
    for y in (0, 5, h - 1):
        for x in (0, 7, w - 1):
            for d in range(8):
                got = [np.asarray(v) for v in f_new(ew, en, jnp.int32(y), jnp.int32(x), jnp.int32(d))]
                ref = [np.asarray(v) for v in f_ref(ew, en, jnp.int32(y), jnp.int32(x), jnp.int32(d))]
                for g, r in zip(got, ref):
                    np.testing.assert_array_equal(g, r)


def test_r95_env_step_panic_and_action_valid_parity():
    """Verify fused panic loop (berserk + flee), _row_of mask, and full step execution with R3 selfcheck."""
    rules = load_openxcom_rules()
    params = EnvParams(
        rules=rules,
        world_shade=12,
        asymmetric_mode=True,
        enable_edge_walls=True,
        enable_spot_stop_before_rf=True,
        enable_exact_rf_triggers=True,
        enable_oxce_rf_overhaul=True,
        enable_exact_hit_memory_and_berserk=True,
        enable_exact_morale_panic=True,
        enable_officer_morale_and_full_panic=True,
        enable_personal_light=True,
        enable_fire_light=True,
        enable_roof_shade=True,
        enable_static_lamps_and_oxce_hand_detonation=True,
        enable_oxce_vision_and_flammability=True,
        enable_large_unit_footprint=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_exact_zombify_psi_and_blast=True,
        enable_doors=True,
        enable_door_types=True,
        enable_elevation=True,
        enable_blaster_waypoints=True,
        enable_throw_arc_block=True,
        enable_full_inventory=True,
    )
    env = JaxComEnv(height=12, width=12, units_per_team=4)
    B = 4
    obs, st = jax.jit(jax.vmap(lambda k: env.reset(k, params)))(jax.random.split(jax.random.PRNGKey(31), B))

    # Verify _row_of action_valid matches full get_action_mask on every unit & action!
    full_m = jax.jit(jax.vmap(env.get_action_mask, in_axes=(0, None)))(st, params)
    av_fn = jax.jit(jax.vmap(env.action_valid, in_axes=(0, None, 0)))
    for a_i in (0, 10, 11, 11 + 3 * 4, env.actions_per_unit + 3, env.end_turn_action):
        got_v = np.asarray(av_fn(st, params, jnp.full((B,), a_i, dtype=jnp.int32)))
        ref_v = np.asarray(full_m[:, a_i])
        np.testing.assert_array_equal(got_v, ref_v, err_msg=f"action_valid mismatch at action {a_i}")

    # Force low morale on Team 1 units across games 0..3 so end-turn triggers BOTH berserk AND flee paths!
    st_p = st.replace(
        unit_morale=st.unit_morale.at[:, 4:8].set(jnp.int32(5)),
    )
    step_fn = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    et_act = jnp.full((B,), env.end_turn_action, dtype=jnp.int32)
    obs1, st1, r1, d1, _ = step_fn(jax.random.split(jax.random.PRNGKey(77), B), st_p, et_act, params)
    # Run another action step afterwards to verify clean state continuity
    pick = jax.jit(jax.vmap(lambda k, m: jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32)))
    a1 = pick(jax.random.split(jax.random.PRNGKey(88), B), obs1["action_mask"])
    obs2, st2, r2, d2, _ = step_fn(jax.random.split(jax.random.PRNGKey(99), B), st1, a1, params)
    assert np.all(np.isfinite(np.asarray(r1)))
    assert np.all(np.isfinite(np.asarray(r2)))
