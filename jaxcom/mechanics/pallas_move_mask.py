"""Standalone Pallas (Triton backend) kernel for JaxComEnv.get_action_mask 8-dir movement legality.

Fuses the entire (N, 8) nested vmap(_unit_mask -> _can_move) movement check (2x2 large footprints,
diag_clip, door_types, terrain_tu_cost, elevation, stamina, kneel_standup, and direct register-LUT
edge_walls move_blocked / wall_tu_cost / find_closed_door without needing edge_walls.build_code)
into ONE single Triton kernel launch per game (64 lanes = 8 units x 8 dirs).

Bit-exact with JaxComEnv.get_action_mask._can_move; falls back to the jnp path on CPU/TPU or when
JAXCOM_PALLAS=0. Set JAXCOM_PALLAS_INTERPRET=1 to run the kernel in Pallas CPU interpret mode.
"""
from __future__ import annotations

import os
import jax
import jax.numpy as jnp

from jaxcom.state import TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED

_ENV_PALLAS = (
    os.environ.get("JAXCOM_PALLAS", "1") != "0"
    and os.environ.get("JAXCOM_PALLAS_MOVE_MASK", "1") != "0"
)
_ENV_INTERPRET = os.environ.get("JAXCOM_PALLAS_INTERPRET", "0") == "1"


def move_mask_pallas_enabled() -> bool:
    if _ENV_INTERPRET:
        return True
    if not _ENV_PALLAS:
        return False
    try:
        return jax.default_backend() == "gpu"
    except Exception:  # pragma: no cover
        return False


def _pad_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _tparams(num_warps: int):
    from jax.experimental.pallas import triton as plt
    return plt.CompilerParams(num_warps=num_warps, num_stages=1)


# Bit layout of packed per-tile int32 word (31 bits used; bit 31 always 0):
#   bits  0..1 : terrain (0..3)
#   bits  2..9 : (unit_grid + 1) & 0xFF (-1 -> 0, uid u -> u + 1)
#   bits 10..13: edge_w part id (0..11)
#   bits 14..17: edge_n part id (0..11)
#   bit  18    : door_orig_mask (0/1)
#   bits 19..26: terrain_tu_cost (0..255)
#   bits 27..30: terrain_elev (0..15)


def _move_mask_kernel_factory(
    h: int,
    w: int,
    n_u: int,
    npad_out: int,
    enable_door_types: bool,
    enable_large_unit_footprint: bool,
    enable_diag_clip: bool,
    enable_terrain_tu_costs: bool,
    enable_free_walk_turn: bool,
    enable_kneel_standup: bool,
    use_edges: bool,
):
    def _tu_walk_pid(pid):
        # Exact edge_walls.TU_WALK: [0, 255,255,255,255,255,255,255, 4, 0, 4, 0]
        return jnp.where(
            (pid >= 1) & (pid <= 7),
            jnp.int32(255),
            jnp.where((pid == 8) | (pid == 10), jnp.int32(4), jnp.int32(0)),
        )

    def _is_move_blk_pid(pid):
        return (pid >= 1) & (pid <= 7)

    def _is_closed_door_pid(pid):
        return (pid == 8) | (pid == 10)

    def _is_ufo_pid(pid):
        return (pid == 10) | (pid == 11)

    def _is_any_door_pid(pid):
        return (pid >= 8) & (pid <= 11)

    def kernel(tile_ref, unit_ref, rflags_ref, out_ref):
        # Runtime flags packed into rflags_ref[0]:
        #   bit 0: enable_doors
        #   bit 1: enable_stamina
        #   bit 2: enable_elevation
        #   bit 3: enable_true_2x2_footprint
        rf = rflags_ref[0]
        en_doors = (rf & 1) != 0
        en_stamina = (rf & 2) != 0
        en_elev = (rf & 4) != 0
        en_true_2x2 = (rf & 8) != 0

        idx = jax.lax.broadcasted_iota(jnp.int32, (npad_out,), 0)
        lu = jnp.minimum(idx >> 3, jnp.int32(n_u - 1))
        d = idx & 7

        # Unit record: 8 int32 slots per unit [y, x, facing, tu, energy, uflags, uid, 0]
        ubase = lu << 3
        y = unit_ref[ubase + 0]
        x = unit_ref[ubase + 1]
        facing = unit_ref[ubase + 2]
        tu = unit_ref[ubase + 3]
        energy = unit_ref[ubase + 4]
        uflags = unit_ref[ubase + 5]
        uid = unit_ref[ubase + 6]

        alive = (uflags & 1) != 0
        is_large = (uflags & 2) != 0
        is_flying = (uflags & 4) != 0
        kneeling = (uflags & 8) != 0

        # Exact DIR_DY / DIR_DX for d = 0..7 (N, NE, E, SE, S, SW, W, NW)
        dy = jnp.where(
            (d == 0) | (d == 1) | (d == 7),
            jnp.int32(-1),
            jnp.where((d == 3) | (d == 4) | (d == 5), jnp.int32(1), jnp.int32(0)),
        )
        dx = jnp.where(
            (d == 1) | (d == 2) | (d == 3),
            jnp.int32(1),
            jnp.where((d == 5) | (d == 6) | (d == 7), jnp.int32(-1), jnp.int32(0)),
        )

        def _load_w(yy, xx):
            inb = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            cy_ = jnp.clip(yy, 0, h - 1)
            cx_ = jnp.clip(xx, 0, w - 1)
            return jnp.where(inb, tile_ref[cy_ * w + cx_], jnp.int32(0))

        def _load_clamped(yy, xx):
            cy_ = jnp.clip(yy, 0, h - 1)
            cx_ = jnp.clip(xx, 0, w - 1)
            return tile_ref[cy_ * w + cx_]

        ny = y + dy
        nx = x + dx
        in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        cy = jnp.clip(ny, 0, h - 1)
        cx = jnp.clip(nx, 0, w - 1)

        w00 = _load_clamped(cy, cx)
        t00 = w00 & 3
        g00 = ((w00 >> 2) & 0xFF) - 1
        door_orig00 = ((w00 >> 18) & 1) != 0
        tu_cost00 = (w00 >> 19) & 0xFF
        elev00 = (w00 >> 27) & 0xF

        is_closed_door = en_doors & (t00 == TILE_DOOR_CLOSED)
        if enable_door_types:
            can_open_door = is_closed_door & (~(is_large & (~door_orig00)))
        else:
            can_open_door = is_closed_door

        ny1 = jnp.clip(cy + 1, 0, h - 1)
        nx1 = jnp.clip(cx + 1, 0, w - 1)
        w01 = _load_clamped(cy, nx1)
        w10 = _load_clamped(ny1, cx)
        w11 = _load_clamped(ny1, nx1)
        t01 = w01 & 3
        t10 = w10 & 3
        t11 = w11 & 3

        if enable_large_unit_footprint:
            g01 = ((w01 >> 2) & 0xFF) - 1
            g10 = ((w10 >> 2) & 0xFF) - 1
            g11 = ((w11 >> 2) & 0xFF) - 1
            occ_ok_2x2 = (
                ((g00 == -1) | (g00 == uid))
                & ((g01 == -1) | (g01 == uid))
                & ((g10 == -1) | (g10 == uid))
                & ((g11 == -1) | (g11 == uid))
            )
            terr_ok_2x2 = (
                (cy + 1 < h)
                & (cx + 1 < w)
                & (t00 == TILE_OPEN)
                & (t01 == TILE_OPEN)
                & (t10 == TILE_OPEN)
                & (t11 == TILE_OPEN)
            )
            walk_small = ((t00 == TILE_OPEN) & (g00 == -1)) | can_open_door
            walk_large = (terr_ok_2x2 & occ_ok_2x2) | can_open_door
            walkable = jnp.where(is_large, walk_large, walk_small)
        else:
            clear_2x2 = (
                (cy + 1 < h)
                & (cx + 1 < w)
                & (t00 == TILE_OPEN)
                & (t01 != TILE_FULL_WALL)
                & (t10 != TILE_FULL_WALL)
                & (t11 != TILE_FULL_WALL)
                & (t01 != TILE_DOOR_CLOSED)
                & (t10 != TILE_DOOR_CLOSED)
                & (t11 != TILE_DOOR_CLOSED)
            )
            large_ok = (~(en_true_2x2 & is_large)) | clear_2x2 | can_open_door
            walkable = (((t00 == TILE_OPEN) & (g00 == -1)) | can_open_door) & large_ok

        if enable_diag_clip:
            tc1 = _load_clamped(y, cx) & 3
            tc2 = _load_clamped(cy, x) & 3
            c1_blk = (tc1 == TILE_FULL_WALL) | (tc1 == TILE_DOOR_CLOSED)
            c2_blk = (tc2 == TILE_FULL_WALL) | (tc2 == TILE_DOOR_CLOSED)
            diag_ok = ((d & 1) == 0) | (~(c1_blk | c2_blk))
            walkable = walkable & diag_ok

        w_orig = _load_clamped(y, x)
        elev_orig = (w_orig >> 27) & 0xF
        climb_tu = jnp.where(
            en_elev & (~is_closed_door) & (~is_flying) & (elev00 > elev_orig),
            jnp.int32(2),
            jnp.int32(0),
        )
        is_diag = (d & 1) == 1
        if enable_terrain_tu_costs:
            tile_orth = jnp.where(is_flying, jnp.int32(4), jnp.maximum(jnp.int32(4), tu_cost00))
            step_tu = jnp.where(is_diag, (tile_orth * 3) // 2, tile_orth)
            move_tu = jnp.where(is_closed_door, jnp.int32(4), step_tu + climb_tu)
        else:
            move_tu = jnp.where(is_closed_door, jnp.int32(4), jnp.where(is_diag, jnp.int32(6), jnp.int32(4)) + climb_tu)

        # turn_steps(facing, d) = min((d - facing) % 8, (facing - d) % 8)
        diff_f = (d - facing) & 7
        t_steps = jnp.minimum(diff_f, jnp.int32(8) - diff_f)
        if enable_free_walk_turn:
            t_cost = move_tu
        else:
            t_cost = t_steps + move_tu
        if enable_kneel_standup:
            t_cost = t_cost + jnp.where(kneeling & (~is_closed_door), jnp.int32(8), jnp.int32(0))

        if use_edges:
            def _get_ew(yy, xx):
                return (_load_w(yy, xx) >> 10) & 0xF

            def _get_en(yy, xx):
                return (_load_w(yy, xx) >> 14) & 0xF

            def _side_blk(ty, tx, side):
                # Mirrors edge_walls.build_code side_parts + _get(code, ty, tx)
                inb_t = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
                pid = jnp.where(
                    side == 0,
                    _get_en(ty, tx),
                    jnp.where(
                        side == 1,
                        _get_ew(ty, tx + 1),
                        jnp.where(side == 2, _get_en(ty + 1, tx), _get_ew(ty, tx)),
                    ),
                )
                return inb_t & _is_move_blk_pid(pid)

            vd = jnp.where(dy < 0, jnp.int32(0), jnp.int32(2))
            hd = jnp.where(dx > 0, jnp.int32(1), jnp.int32(3))
            orth_v = dx == 0
            orth_h = dy == 0

            def _move_blk_at(ty, tx):
                pv = _side_blk(ty, tx, vd)
                ph = _side_blk(ty, tx, hd)
                qhb = _side_blk(ty + dy, tx + dx, jnp.int32(4) - hd)
                qvb = _side_blk(ty + dy, tx + dx, jnp.int32(2) - vd)
                return jnp.where(orth_v, pv, jnp.where(orth_h, ph, pv | ph | qhb | qvb))

            e_blk = _move_blk_at(y, x)

            # wall_tu_cost(edge_w, edge_n, y, x, d)
            sn = _tu_walk_pid(_get_en(y, x))
            sw = _tu_walk_pid(_get_ew(y, x))
            dw = _tu_walk_pid(_get_ew(ny, nx))
            dn = _tu_walk_pid(_get_en(ny, nx))
            c_n = (d == 0) | (d == 7) | (d == 1)
            c_dw = (d == 2) | (d == 1) | (d == 3)
            c_dn = (d == 4) | (d == 3) | (d == 5)
            c_sw = (d == 6) | (d == 5) | (d == 7)
            tmp = jnp.int32(0)
            wcost = jnp.int32(0)
            wcnt = jnp.int32(0)
            for cond, val in ((c_n, sn), (c_dw, dw), (c_dn, dn), (c_sw, sw)):
                tmp = tmp + jnp.where(cond, val, jnp.int32(0))
                inc = cond & (tmp > 0)
                wcost = wcost + jnp.where(inc, tmp, jnp.int32(0))
                wcnt = wcnt + inc.astype(jnp.int32)
            e_wallc = jnp.where(wcnt > 0, wcost // jnp.maximum(wcnt, jnp.int32(1)), jnp.int32(0))

            # find_closed_door(edge_w, edge_n, y, x, d) -> exact _DOOR_CHECK[d]
            # i=0: d=0(0,0,1), 1(0,0,1), 2(0,1,0), 3(1,1,0), 4(1,0,1), 5(0,0,0), 6(0,0,0), 7(0,0,0)
            cy0 = y + jnp.where((d == 3) | (d == 4), jnp.int32(1), jnp.int32(0))
            cx0 = x + jnp.where((d == 2) | (d == 3), jnp.int32(1), jnp.int32(0))
            cs0 = jnp.where((d == 0) | (d == 1) | (d == 4), jnp.int32(1), jnp.int32(0))
            pid0 = jnp.where(cs0 == 0, _get_ew(cy0, cx0), _get_en(cy0, cx0))
            cd0 = _is_closed_door_pid(pid0)

            # i=1: d=1(-1,1,0), 3(1,1,1), 5(1,-1,1), 7(0,0,1), else cs=-1
            cy1 = y + jnp.where(d == 1, jnp.int32(-1), jnp.where((d == 3) | (d == 5), jnp.int32(1), jnp.int32(0)))
            cx1 = x + jnp.where((d == 1) | (d == 3), jnp.int32(1), jnp.where(d == 5, jnp.int32(-1), jnp.int32(0)))
            cs1 = jnp.where(d == 1, jnp.int32(0), jnp.where((d == 3) | (d == 5) | (d == 7), jnp.int32(1), jnp.int32(-1)))
            pid1 = jnp.where(cs1 == 0, _get_ew(cy1, cx1), _get_en(cy1, cx1))
            cd1 = (cs1 >= 0) & _is_closed_door_pid(pid1)

            found = cd0 | cd1
            pid_f = jnp.where(cd0, pid0, jnp.where(cd1, pid1, jnp.int32(0)))
            ufo_open = found & _is_ufo_pid(pid_f)
            hinged = found & (~_is_ufo_pid(pid_f))
            e_ufo_tu = _tu_walk_pid(pid_f)

            lg_e = is_large & (jnp.bool_(enable_large_unit_footprint) | en_true_2x2)
            b4 = e_blk | _move_blk_at(y, x + 1) | _move_blk_at(y + 1, x) | _move_blk_at(y + 1, x + 1)
            ny1_e = ny + 1
            nx1_e = nx + 1
            door11 = _is_any_door_pid(_get_ew(ny1_e, nx1_e)) | _is_any_door_pid(_get_en(ny1_e, nx1_e))
            e_blk = jnp.where(lg_e, b4 | door11 | hinged, e_blk)

            t_cost_e = t_cost + jnp.where(is_closed_door, jnp.int32(0), e_wallc)
            eu_e = jnp.where(is_closed_door, jnp.int32(0), (move_tu + e_wallc) // 2)
            has_eu_e = (~en_stamina) | (energy >= eu_e)
            walk_ok = alive & in_b & walkable & (is_closed_door | (~e_blk)) & (tu >= t_cost_e) & has_eu_e
            ufo_cost = e_ufo_tu if enable_free_walk_turn else (t_steps + e_ufo_tu)
            res = jnp.where(ufo_open & (~is_closed_door), alive & (tu >= ufo_cost), walk_ok)
        else:
            eu_cost = jnp.where(is_closed_door, jnp.int32(0), move_tu // 2)
            has_eu = (~en_stamina) | (energy >= eu_cost)
            res = alive & in_b & walkable & (tu >= t_cost) & has_eu

        out_ref[...] = res

    return kernel


def move_mask_pallas(
    state,
    params,
    ally_ids: jnp.ndarray,
    a_alive: jnp.ndarray,
) -> jnp.ndarray:
    """Compute (N, 8) bool movement legality mask in one Triton kernel launch."""
    from jax.experimental import pallas as pl

    h, w = state.terrain.shape
    n_u = ally_ids.shape[0]
    hw = h * w
    hw_pad = _pad_pow2(hw)
    npad_out = _pad_pow2(n_u * 8)

    use_edges = bool(params.enable_edge_walls and state.edge_w is not None)
    use_tu_cost = bool(params.enable_terrain_tu_costs and state.terrain_tu_cost is not None)

    # Pack all 7 per-tile maps into ONE int32 word per tile (fits in L1 cache)
    tile_w = (
        state.terrain.astype(jnp.int32).reshape(-1)
        | (((state.unit_grid.astype(jnp.int32).reshape(-1) + 1) & 0xFF) << 2)
    )
    if use_edges:
        tile_w = (
            tile_w
            | ((state.edge_w.astype(jnp.int32).reshape(-1) & 0xF) << 10)
            | ((state.edge_n.astype(jnp.int32).reshape(-1) & 0xF) << 14)
        )
    if params.enable_door_types:
        tile_w = tile_w | (state.door_orig_mask.astype(jnp.int32).reshape(-1) << 18)
    if use_tu_cost:
        tile_w = tile_w | ((state.terrain_tu_cost.astype(jnp.int32).reshape(-1) & 0xFF) << 19)
    tile_w = tile_w | ((state.terrain_elev.astype(jnp.int32).reshape(-1) & 0xF) << 27)
    tile_w = jnp.pad(tile_w, (0, hw_pad - hw))

    # Pack per-unit records: 8 int32 slots per unit, padded to power-of-2 length
    uflags = (
        a_alive.astype(jnp.int32)
        | (state.unit_is_large[ally_ids].astype(jnp.int32) << 1)
        | (state.unit_is_flying[ally_ids].astype(jnp.int32) << 2)
        | (state.unit_kneeling[ally_ids].astype(jnp.int32) << 3)
    )
    u_rec = jnp.stack([
        state.unit_pos[ally_ids, 0].astype(jnp.int32),
        state.unit_pos[ally_ids, 1].astype(jnp.int32),
        state.unit_facing[ally_ids].astype(jnp.int32),
        state.unit_tu[ally_ids].astype(jnp.int32),
        state.unit_energy[ally_ids].astype(jnp.int32),
        uflags,
        ally_ids.astype(jnp.int32),
        jnp.zeros((n_u,), dtype=jnp.int32),
    ], axis=-1).reshape(-1)
    u_pad = _pad_pow2(u_rec.shape[0])
    if u_pad > u_rec.shape[0]:
        u_rec = jnp.pad(u_rec, (0, u_pad - u_rec.shape[0]))

    rflags = jnp.array([
        jnp.asarray(params.enable_doors, dtype=jnp.bool_).astype(jnp.int32)
        | (jnp.asarray(params.enable_stamina, dtype=jnp.bool_).astype(jnp.int32) << 1)
        | (jnp.asarray(params.enable_elevation, dtype=jnp.bool_).astype(jnp.int32) << 2)
        | (jnp.asarray(params.enable_true_2x2_footprint, dtype=jnp.bool_).astype(jnp.int32) << 3)
    ], dtype=jnp.int32)

    kfn = _move_mask_kernel_factory(
        h=h,
        w=w,
        n_u=n_u,
        npad_out=npad_out,
        enable_door_types=bool(params.enable_door_types),
        enable_large_unit_footprint=bool(params.enable_large_unit_footprint),
        enable_diag_clip=bool(params.enable_diag_clip),
        enable_terrain_tu_costs=use_tu_cost,
        enable_free_walk_turn=bool(params.enable_free_walk_turn),
        enable_kneel_standup=bool(params.enable_kneel_standup),
        use_edges=use_edges,
    )
    kw = dict(
        out_shape=jax.ShapeDtypeStruct((npad_out,), jnp.bool_),
        interpret=_ENV_INTERPRET,
        name="jaxcom_move_mask",
    )
    if not _ENV_INTERPRET:
        kw["compiler_params"] = _tparams(2)
    out = pl.pallas_call(kfn, **kw)(tile_w, u_rec, rflags)
    return out[: n_u * 8].reshape(n_u, 8)
