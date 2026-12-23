"""Bit-exact CPU tests for R5.7: gating rare post-step / post-kill mechanics."""

from __future__ import annotations

import os
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.packed import pack_state
from jaxcom.rules import load_openxcom_rules, SPECIES_ZOMBIE, WEAPON_BLASTER_LAUNCHER
from jaxcom.state import EnvParams
from jaxcom.mechanics.combat import hatch_dead_zombies, clear_blasted_ground_items
from jaxcom.mechanics.equipment import (
    drop_dead_unit_weapons,
    sync_carried_body_positions,
    drop_dead_man_primed_grenades,
    apply_killer_reveal,
)


_RULES = load_openxcom_rules()


def _assert_trees_bitexact(a, b, label=""):
    la = jax.tree_util.tree_flatten_with_path(a)[0]
    lb = jax.tree_util.tree_flatten_with_path(b)[0]
    assert len(la) == len(lb), f"{label}: tree length mismatch {len(la)} vs {len(lb)}"
    for (ka, va), (kb, vb) in zip(la, lb):
        assert ka == kb, f"{label}: key mismatch {ka} vs {kb}"
        na, nb = np.asarray(va), np.asarray(vb)
        assert na.shape == nb.shape and na.dtype == nb.dtype
        assert np.array_equal(
            np.ascontiguousarray(na).reshape(-1).view(np.uint8),
            np.ascontiguousarray(nb).reshape(-1).view(np.uint8),
        ), f"{label} {jax.tree_util.keystr(ka)}: mismatch"


def _run_both_modes(fn, *args):
    os.environ["JAXCOM_GATE_RARE_POST"] = "0"
    ref = jax.jit(fn)(*args)
    os.environ["JAXCOM_GATE_RARE_POST"] = "1"
    got = jax.jit(fn)(*args)
    return ref, got


def test_all_six_rare_mechanics_bitexact_vmapped_and_packed():
    env = JaxComEnv(height=12, width=12, units_per_team=4, enable_fow=True)
    params = EnvParams(
        rules=_RULES,
        enable_fow=True,
        enable_ground_loot=True,
        enable_carry_and_unload=True,
        enable_grenade_throwback=True,
        enable_exact_unconscious=True,
        enable_exact_throw_facing_and_blast_cleanup=True,
        enable_exact_zombification=True,
        enable_exact_zombify_psi_and_blast=True,
        enable_oxce_rf_threshold_and_killer_reveal=True,
        enable_exact_spotting_memory=True,
        enable_exact_accuracy=True,
        enable_under_armor=True,
        enable_body_part_wounds=True,
    )
    B = 4
    _, st0 = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(jax.random.PRNGKey(3), B), params)

    # 1) All-inactive batch (every gate skipped)
    no_kill = jnp.zeros_like(st0.unit_alive)
    zero_mask = jnp.zeros(st0.terrain.shape, dtype=jnp.bool_)
    zero_pow = jnp.zeros(st0.terrain.shape, dtype=jnp.float32)
    killers = jnp.full((B,), 0, dtype=jnp.int32)

    for name, fn, args in [
        ("hatch_idle", jax.vmap(lambda s, m: hatch_dead_zombies(pack_state(s), params, m).unpack()), (st0, no_kill)),
        ("clear_exact_idle", jax.vmap(lambda s, m, p: clear_blasted_ground_items(pack_state(s), params, m, eff_power_map=p).unpack()), (st0, zero_mask, zero_pow)),
        ("clear_mask_idle", jax.vmap(lambda s, m: clear_blasted_ground_items(pack_state(s), params.replace(enable_exact_zombify_psi_and_blast=False), m).unpack()), (st0, zero_mask)),
        ("drop_wpn_idle", jax.vmap(lambda s, pa: drop_dead_unit_weapons(pack_state(s), pa, params).unpack()), (st0, st0.unit_alive)),
        ("sync_cb_idle", jax.vmap(lambda s: sync_carried_body_positions(pack_state(s), params).unpack()), (st0,)),
        ("drop_pg_idle", jax.vmap(lambda s, pa: drop_dead_man_primed_grenades(pack_state(s), pa, params).unpack()), (st0, st0.unit_alive)),
        ("killer_rev_idle", jax.vmap(lambda s, pa, k: apply_killer_reveal(pack_state(s), params, pa, k).unpack()), (st0, st0.unit_alive, killers)),
    ]:
        ref, got = _run_both_modes(fn, *args)
        _assert_trees_bitexact(got, ref, name)

    # 2) Mixed active/inactive batch (lanes 1 & 3 trigger, lanes 0 & 2 do not!)
    prev_alive = st0.unit_alive
    unit_alive = np.asarray(st0.unit_alive).copy()
    unit_unconc = np.asarray(st0.unit_unconscious).copy()
    unit_species = np.asarray(st0.unit_species).copy()
    unit_cb = np.asarray(st0.unit_carrying_body).copy()
    unit_pg = np.asarray(st0.unit_primed_grenade).copy()
    unit_off = np.asarray(st0.unit_offhand_occupied).copy()

    # Lane 1: unit 4 (team 1 alien) dies (also a zombie -> hatches), unit 1 KO'd holding primed grenade, unit 0 carries unit 2 (KO'd)
    unit_alive[1, 4] = False
    unit_species[1, 4] = SPECIES_ZOMBIE
    unit_alive[1, 1] = False
    unit_unconc[1, 1] = True
    unit_pg[1, 1] = 2
    unit_off[1, 1] = True
    unit_alive[1, 2] = False
    unit_unconc[1, 2] = True
    unit_cb[1, 0] = 2
    unit_off[1, 0] = True
    # Lane 3: carrier dead -> drops body, alien 5 dies (non-zombie)
    unit_alive[3, 5] = False
    unit_alive[3, 0] = False
    unit_cb[3, 0] = 3
    unit_off[3, 0] = True

    # Ground items on lanes 1 & 3 (flares, mines, grenades, weapons incl. Blaster Launcher)
    lm = np.asarray(st0.light_map).copy()
    pm = np.asarray(st0.prox_mine).copy()
    gt = np.asarray(st0.ground_grenade_timer).copy()
    go = np.asarray(st0.ground_grenade_owner).copy()
    gw = np.asarray(st0.ground_weapon_id).copy()
    ga = np.asarray(st0.ground_weapon_ammo).copy()
    lm[1, 3, 3] = 12
    pm[1, 3, 4] = 0
    gt[3, 4, 4] = 1
    go[3, 4, 4] = 1
    gw[1, 3, 5] = WEAPON_BLASTER_LAUNCHER
    ga[1, 3, 5] = 2
    gw[3, 4, 5] = 0
    ga[3, 4, 5] = 10

    st_mix = st0.replace(
        unit_alive=jnp.asarray(unit_alive),
        unit_unconscious=jnp.asarray(unit_unconc),
        unit_species=jnp.asarray(unit_species),
        unit_carrying_body=jnp.asarray(unit_cb),
        unit_primed_grenade=jnp.asarray(unit_pg),
        unit_offhand_occupied=jnp.asarray(unit_off),
        light_map=jnp.asarray(lm),
        prox_mine=jnp.asarray(pm),
        ground_grenade_timer=jnp.asarray(gt),
        ground_grenade_owner=jnp.asarray(go),
        ground_weapon_id=jnp.asarray(gw),
        ground_weapon_ammo=jnp.asarray(ga),
    )

    lethal = prev_alive & (~st_mix.unit_alive) & (~st_mix.unit_unconscious)
    eff_pow = np.zeros((B, 12, 12), dtype=np.float32)
    eff_pow[1, 3, 3:6] = [15.0, 25.0, 35.0]  # destroys flare(8), mine(20), NOT blaster(40)!
    eff_pow[3, 4, 4:6] = [25.0, 35.0]        # destroys grenade(20) and normal weapon(30)!
    dest_m = jnp.asarray(eff_pow > 20.0)
    eff_pow_j = jnp.asarray(eff_pow)

    for name, fn, args in [
        ("hatch_mix", jax.vmap(lambda s, m: hatch_dead_zombies(pack_state(s), params, m).unpack()), (st_mix, lethal)),
        ("clear_exact_mix", jax.vmap(lambda s, m, p: clear_blasted_ground_items(pack_state(s), params, m, eff_power_map=p).unpack()), (st_mix, dest_m, eff_pow_j)),
        ("clear_mask_mix", jax.vmap(lambda s, m: clear_blasted_ground_items(pack_state(s), params.replace(enable_exact_zombify_psi_and_blast=False), m).unpack()), (st_mix, dest_m)),
        ("drop_wpn_mix", jax.vmap(lambda s, pa: drop_dead_unit_weapons(pack_state(s), pa, params).unpack()), (st_mix, prev_alive)),
        ("drop_wpn_unc_mix", jax.vmap(lambda s, pa: drop_dead_unit_weapons(pack_state(s), pa, params.replace(enable_exact_throw_facing_and_blast_cleanup=False)).unpack()), (st_mix, prev_alive)),
        ("sync_cb_mix", jax.vmap(lambda s: sync_carried_body_positions(pack_state(s), params).unpack()), (st_mix,)),
        ("drop_pg_mix", jax.vmap(lambda s, pa: drop_dead_man_primed_grenades(pack_state(s), pa, params).unpack()), (st_mix, prev_alive)),
        ("killer_rev_mix", jax.vmap(lambda s, pa, k: apply_killer_reveal(pack_state(s), params, pa, k).unpack()), (st_mix, prev_alive, killers)),
    ]:
        ref, got = _run_both_modes(fn, *args)
        _assert_trees_bitexact(got, ref, name)
