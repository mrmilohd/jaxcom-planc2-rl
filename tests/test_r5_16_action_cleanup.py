"""Bit-exact tests for R5.16: single-replace consolidation, O(1) 3x3 pickup_live_grenade,
O(1) single-unit carried weight, and gated update_fire_and_smoke."""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.packed import pack_state
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams
from jaxcom.mechanics.equipment import compute_carried_weight, compute_unit_carried_weight, pickup_live_grenade
from jaxcom.mechanics.medikit import apply_medikit_mode
from jaxcom.mechanics.psionics import resolve_psi_attack
from jaxcom.mechanics.explosives import (
    resolve_smoke_grenade,
    resolve_electro_flare,
    resolve_proximity_mine_throw,
    update_fire_and_smoke,
)


_RULES = load_openxcom_rules()


def test_r5_16_unit_carried_weight_and_all_modified_ops():
    env = JaxComEnv(height=12, width=12, units_per_team=4, enable_fow=True)
    params = EnvParams(
        rules=_RULES,
        enable_fow=True,
        enable_grenades=True,
        enable_medikit=True,
        enable_exact_medikit=True,
        enable_psionics=True,
        enable_exact_mind_control=True,
        enable_exact_zombify_psi_and_blast=True,
        enable_encumbrance=True,
        enable_exact_xcom1_rules_and_cqc=True,
        enable_exact_accuracy=True,
        enable_body_part_wounds=True,
        enable_species_energy_rec=True,
        enable_grenade_throwback=True,
        enable_carry_and_unload=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_exact_fire_smoke=True,
        enable_fire=True,
        enable_oxce_vision_and_flammability=True,
        enable_mind_probe_and_c4=True,
        enable_motion_scanner=True,
        enable_melee=True,
        enable_unconscious_wakeup=True,
        enable_exact_unconscious=True,
        enable_proximity_mines=True,
    )
    B = 4
    _, st0 = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(jax.random.PRNGKey(13), B), params)

    # 1) O(1) compute_unit_carried_weight matches compute_carried_weight for EVERY unit
    w_all = jax.vmap(lambda s: compute_carried_weight(s, params))(st0)
    for u in range(8):
        wu = jax.vmap(lambda s: compute_unit_carried_weight(s, params, jnp.int32(u)))(st0)
        assert np.array_equal(np.asarray(wu), np.asarray(w_all[:, u]))

    # 2) O(1) 3x3 pickup_live_grenade on edges/corners/ties/C4
    gt = np.full((B, 12, 12), -1, dtype=np.int8)
    go = np.full((B, 12, 12), -1, dtype=np.int8)
    pos = np.asarray(st0.unit_pos).copy()
    terr = np.zeros((B, 12, 12), dtype=np.uint8)
    pos[0, 0] = [0, 0]; gt[0, 0, 1] = 1; go[0, 0, 1] = 0; gt[0, 1, 0] = 1; go[0, 1, 0] = 0
    pos[1, 0] = [5, 5]; gt[1, 5, 5] = 2; go[1, 5, 5] = 1; gt[1, 5, 6] = 0; go[1, 5, 6] = 0
    pos[2, 0] = [11, 11]; gt[2, 10, 11] = 0; go[2, 10, 11] = 2  # C4 (owner >= 2) -> cannot pick!
    st_pg = st0.replace(
        unit_pos=jnp.asarray(pos), terrain=jnp.asarray(terr),
        ground_grenade_timer=jnp.asarray(gt), ground_grenade_owner=jnp.asarray(go),
    )
    out_pg, ok_pg = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), r[1]))(pickup_live_grenade(pack_state(s), params, jnp.int32(0)))))(st_pg)
    assert list(np.asarray(ok_pg)) == [True, True, False, False]
    assert int(out_pg.ground_grenade_timer[0, 0, 1]) == -1  # row-major tie-break picks (0, 1) before (1, 0)
    assert int(out_pg.ground_grenade_timer[1, 5, 5]) == -1  # center tile preferred over adjacent

    # 3) Medikit / Psi / Smoke / Flare / Prox / Fire+Smoke all execute cleanly on vmapped PackedState
    st_m = jax.jit(jax.vmap(lambda s: apply_medikit_mode(pack_state(s), params, jnp.int32(0), jnp.int32(1), jnp.int32(0)).unpack()))(st0)
    assert st_m.unit_hp.shape == st0.unit_hp.shape
    st_p, _, _ = jax.jit(jax.vmap(lambda s: (lambda r: (r[0].unpack(), r[1], r[2]))(resolve_psi_attack(pack_state(s), params, jnp.int32(0), jnp.int32(4)))))(st0)
    assert st_p.unit_team.shape == st0.unit_team.shape
    tgt = jnp.broadcast_to(jnp.array([5, 5], dtype=jnp.int32), (B, 2))
    st_sm = jax.jit(jax.vmap(lambda s, t: resolve_smoke_grenade(pack_state(s), params, jnp.int32(0), t).unpack()))(st0, tgt)
    st_fl = jax.jit(jax.vmap(lambda s, t: resolve_electro_flare(pack_state(s), params, jnp.int32(0), t).unpack()))(st0, tgt)
    st_pm = jax.jit(jax.vmap(lambda s, t: resolve_proximity_mine_throw(pack_state(s), params, jnp.int32(0), t).unpack()))(st0, tgt)
    assert st_sm.smoke.shape == st0.smoke.shape and st_fl.light_map.shape == st0.light_map.shape and st_pm.prox_mine.shape == st0.prox_mine.shape

    # 4) update_fire_and_smoke gated idle & active
    fire_a = np.zeros((B, 12, 12), dtype=np.uint8); fire_a[1, 5, 5] = 3
    smoke_a = np.zeros((B, 12, 12), dtype=np.uint8); smoke_a[2, 4, 4] = 6
    st_fs = st0.replace(fire=jnp.asarray(fire_a), smoke=jnp.asarray(smoke_a))
    nr = jnp.array([False, True, True, True], dtype=jnp.bool_)
    _, nf, ns = jax.jit(jax.vmap(lambda s, r: update_fire_and_smoke(s, params, is_new_round=r)))(st_fs, nr)
    assert int(nf[1, 5, 5]) == 2 and int(ns[2, 4, 4]) == 5
