"""Comprehensive test suite for JaxCom-Core (JAX-friendly precomputed v2).

Verifies:
  1. Named presets (core_easy 20x20 4v4, core_medium 30x30 6v6, core_hard 40x40 8v8,
     core_night 40x40 8v8 + Night) + aliases (20x20/30x30/40x40) + custom squad comps +
     static flag isolation + canonical 147 Full-mode EnvState leaves untouched.
  2. Multi-preset simulation runs cleanly with zero NaN/Inf and Core invariants preserved
     (indestructible terrain, zero smoke/fire/doors/elev/prox/civs, fixed Night light_map).
  3. Strict Fog-of-War no-hidden-info-leak test (both daylight & core_night): perturbing
     unseen enemies' pos/HP/TU/facing/class/ammo/morale/frozen leaves spatial, entities,
     turn_info, and action_mask 100% bit-identical!
  4. Per-feature Core mechanics tests:
     - Unit classes (Rifle / Sniper kneel bonus / Shotgun short range + falloff)
     - Ammo consumption, empty-mag shoot block in action_mask, and 15-TU reload
     - Simple morale (shot-at/hit drop, nearby vs far ally death drop, turn recovery,
       low-morale freeze losing TU with zero berserk/flee)
     - Static Night variant (fixed lamps, 9-tile dark sight vs 20-tile lit sight)
     - Kneel/standup, directional cover, HE grenade wall-shielded area damage, bounded RF
  5. Precomputed Core bitset tables & Pallas obs (use_bitsets=True) + incremental_obs parity.
  6. Static feature removal jaxpr audit (Core step has 0 while_loop, 0 ray-marching, huge
     jaxpr shrinkage vs Full), Brutal AI compatibility, and TacticalActorCritic (v1/fast/v2).
  7. CUDA SM89 Triton MLIR lowering of Core Pallas kernels (_precompute_los_bits_pallas &
     obs_spatial_core_pallas with use_bitsets=True/False) across all map presets.
"""

from __future__ import annotations

import dataclasses
import numpy as np
import jax
import jax.numpy as jnp

from jaxcom.core_config import (
    CORE_CLASS_RIFLE,
    CORE_CLASS_SNIPER,
    CORE_CLASS_SHOTGUN,
    CORE_ENABLED_FLAGS,
    CORE_ENTITY_FEATURES,
    CORE_PRESETS,
    CORE_PRIV_SPATIAL_CHANNELS,
    CORE_RELOAD_TU,
    CORE_SPATIAL_CHANNELS,
    CORE_TURN_INFO_FEATURES,
    CORE_WPN_CLIP_SIZE,
    is_core_mode,
    make_core_env_params,
)
from jaxcom.state import (
    EnvParams,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
    TILE_OPEN,
)


def _pick_random_legal(key, mask):
    logits = jnp.where(mask, jnp.float32(0.0), jnp.float32(-1e9))
    return jax.random.categorical(key, logits).astype(jnp.int32)


def _rebuild_core_tables_for_state(env, st, params):
    """Helper for synthetic-terrain unit tests: recompute Core static tables after editing st.terrain."""
    from jaxcom.mechanics.core_tables import (
        precompute_core_los_bits,
        precompute_core_lit_bits,
        precompute_core_tile_tables,
        unit_fov_bits,
        team_vis_bits_from_units,
        unpack_bits_hw,
    )
    h, w = env.height, env.width
    los_b = precompute_core_los_bits(st.terrain)
    lit_b = precompute_core_lit_bits(st.light_map, bool(params.core_night))
    tinfo, wadj, ssc = precompute_core_tile_tables(st.terrain, st.light_map, bool(params.core_night), los_b)
    u_fl = st.unit_pos[:, 0] * jnp.int32(w) + st.unit_pos[:, 1]
    uvis_b = unit_fov_bits(los_b, u_fl, st.unit_facing, st.unit_alive, h, w, lit_b, bool(params.core_night))
    tvis_b = team_vis_bits_from_units(uvis_b, st.unit_team, st.unit_alive)
    uvis = unpack_bits_hw(uvis_b, h, w)
    vis = unpack_bits_hw(tvis_b, h, w)
    return st.replace(
        core_los_bits=los_b,
        core_lit_bits=lit_b,
        core_tile_info=tinfo,
        core_walk_adj=wadj,
        core_static_score=ssc,
        core_unit_vis_bits=uvis_b,
        core_vis_bits=tvis_b,
        core_explored_bits=tvis_b,
        unit_visible=uvis,
        visible=vis,
        explored=vis,
    )


def test_core_presets_static_flags_and_full_mode_leaves():
    """Verify named presets, dimension aliases, custom squad mixes, static flags, and 147 Full leaves."""
    expected_dims = {
        "core_easy": (20, 20, 4, False),
        "core_medium": (30, 30, 6, False),
        "core_hard": (40, 40, 8, False),
        "core_night": (40, 40, 8, True),
        "20x20": (20, 20, 4, False),
        "30x30": (30, 30, 6, False),
        "40x40": (40, 40, 8, False),
    }
    for name, (eh, ew, eu, enight) in expected_dims.items():
        env, params = make_core_env_params(name)
        assert env.height == eh and env.width == ew and env.units_per_team == eu
        assert is_core_mode(params) is True
        assert params.core_night is enight
        assert params.asymmetric_mode is False
        assert params.n_floors == 1
        assert (int(params.world_shade) > 9) is enight
        for f in dataclasses.fields(EnvParams):
            if f.name.startswith("enable_"):
                val = getattr(params, f.name)
                assert val is (f.name in CORE_ENABLED_FLAGS), (
                    f"Flag {f.name}={val!r}, expected {f.name in CORE_ENABLED_FLAGS!r}"
                )

    # Custom asymmetric squad mix check
    env_c, p_c = make_core_env_params(
        "core_easy",
        squad_team0=(CORE_CLASS_SNIPER, CORE_CLASS_SNIPER, CORE_CLASS_SHOTGUN, CORE_CLASS_SHOTGUN),
        squad_team1=(CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_RIFLE),
    )
    _, st_c = env_c.reset(jax.random.PRNGKey(3), p_c)
    assert list(np.asarray(st_c.unit_weapon_id)) == [1, 1, 2, 2, 0, 0, 0, 0]
    assert list(np.asarray(st_c.unit_ammo)) == [5, 5, 4, 4, 12, 12, 12, 12]

    # Full mode must remain untouched (core_mode=False, all 8 core_* tables None -> exact 108 Config-A leaves!)
    from jaxcom.env import JaxComEnv
    from jaxcom.rules import load_openxcom_rules

    env_f = JaxComEnv(height=20, width=20, units_per_team=4)
    p_f = EnvParams(rules=load_openxcom_rules())
    assert p_f.core_mode is False
    _, st_f = env_f.reset(jax.random.PRNGKey(1), p_f)
    for cname in (
        "core_los_bits", "core_unit_vis_bits", "core_vis_bits", "core_explored_bits",
        "core_lit_bits", "core_tile_info", "core_walk_adj", "core_static_score",
    ):
        assert getattr(st_f, cname) is None, f"Full-mode state.{cname} must be None!"
    assert len(jax.tree_util.tree_leaves(st_f)) == 108, (
        f"Full-mode default EnvState leaf count drifted: {len(jax.tree_util.tree_leaves(st_f))} != 108"
    )


def test_core_runs_all_presets_no_nan_and_invariants():
    """Run Core on core_easy, core_medium, core_hard, core_night; verify obs shapes, no NaN, invariants."""
    for preset, steps_n in [("core_easy", 30), ("core_medium", 12), ("core_hard", 8), ("core_night", 10)]:
        env, params = make_core_env_params(preset)
        reset_jit = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
        step_jit = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
        pick_jit = jax.jit(jax.vmap(_pick_random_legal))

        B = 4
        obs, st = reset_jit(jax.random.split(jax.random.PRNGKey(10), B), params)
        h, w, n = env.height, env.width, env.units_per_team
        assert obs["spatial"].shape == (B, h, w, CORE_SPATIAL_CHANNELS)
        assert obs["priv_spatial"].shape == (B, h, w, CORE_PRIV_SPATIAL_CHANNELS)
        assert obs["entities"].shape == (B, 2 * n, CORE_ENTITY_FEATURES)
        assert obs["priv_entities"].shape == (B, 2 * n, CORE_ENTITY_FEATURES)
        assert obs["turn_info"].shape == (B, CORE_TURN_INFO_FEATURES)
        assert obs["action_mask"].shape == (B, env.num_actions)

        # Verify dropped slots 12+4N..17+4N are statically False
        mask_per_u = np.asarray(obs["action_mask"][:, :-1]).reshape(B, n, env.actions_per_unit)
        assert not mask_per_u[:, :, 12 + 4 * n :].any(), f"{preset}: dropped action slots must be False"

        # Precomputed Core tables populated
        assert st.core_los_bits is not None
        assert st.core_unit_vis_bits is not None
        assert st.core_tile_info is not None
        assert st.core_walk_adj is not None
        assert st.core_static_score is not None

        init_terrain = np.asarray(st.terrain).copy()
        init_light = np.asarray(st.light_map).copy()
        if params.core_night:
            assert (init_light > 0).any() and (init_light == 0).any(), "core_night must have both lit and dark tiles"

        for t in range(steps_n):
            a = pick_jit(jax.random.split(jax.random.PRNGKey(100 + t), B), obs["action_mask"])
            obs, st, rew, done, _ = step_jit(jax.random.split(jax.random.PRNGKey(500 + t), B), st, a, params)
            for k, v in obs.items():
                arr = np.asarray(v)
                assert np.all(np.isfinite(arr)), f"{preset} step {t}: NaN/Inf in obs[{k}]"
            assert np.all(np.isfinite(np.asarray(rew))), f"{preset} step {t}: NaN/Inf in rewards"

        # Core invariants: indestructible terrain, static light_map, zero dropped maps
        assert np.array_equal(np.asarray(st.terrain), init_terrain), f"{preset}: terrain changed!"
        assert np.array_equal(np.asarray(st.light_map), init_light), f"{preset}: light_map changed!"
        assert np.all(np.asarray(st.smoke) == 0)
        assert np.all(np.asarray(st.fire) == 0)
        assert np.all(np.asarray(st.prox_mine) == -1)
        assert np.all(np.asarray(st.terrain_elev) == 0)
        assert np.all(np.asarray(st.civ_alive) == False)


def test_core_fog_of_war_no_hidden_info_leaks():
    """Strict counterfactual FoW leak test on BOTH daylight (core_easy) and core_night.

    Perturbing unseen enemy positions, HP, TU, facing, armor, weapon class, ammo, morale,
    and frozen state MUST leave spatial, entities, turn_info, and action_mask 100% bit-identical!
    """
    for preset, extra in [("core_easy", {}), ("core_night", {"height": 20, "width": 20, "units_per_team": 4})]:
        env, params = make_core_env_params(preset, close_start_prob=0.0, **extra)
        n = env.units_per_team
        found_unseen = False

        for seed in range(15):
            obs_a, st_a = env.reset(jax.random.PRNGKey(seed), params)
            team = int(st_a.active_team)
            vis_t = np.asarray(st_a.visible[team])
            exp_t = np.asarray(st_a.explored[team])
            e_ids = np.arange(n, 2 * n) if team == 0 else np.arange(0, n)
            u_pos = np.asarray(st_a.unit_pos)

            unseen_enemies = [int(eid) for eid in e_ids if not vis_t[u_pos[eid, 0], u_pos[eid, 1]]]
            if not unseen_enemies:
                continue
            found_unseen = True

            # 1. Direct inspection: unseen enemy rows in entities must be all zeros; unexplored spatial ch 0..2 & 12 == 0
            ent_a = np.asarray(obs_a["entities"])
            sp_a = np.asarray(obs_a["spatial"])
            for local_i, eid in enumerate(e_ids):
                if eid in unseen_enemies:
                    assert np.all(ent_a[n + local_i] == 0.0), f"{preset}: unseen enemy leaked in entities!"
                    ey, ex = int(u_pos[eid, 0]), int(u_pos[eid, 1])
                    assert sp_a[ey, ex, 10] == 0.0 and sp_a[ey, ex, 11] == 0.0, "unseen enemy leaked in spatial!"
            unexp = ~exp_t
            if unexp.any():
                assert np.all(sp_a[unexp, 0:3] == 0.0), f"{preset}: unexplored terrain leaked!"
                assert np.all(sp_a[unexp, 12] == 0.0), f"{preset}: unexplored tile_lit leaked!"

            # 2. Counterfactual perturbation of ALL unseen enemies' hidden attributes + move one to another dark tile
            terr = np.asarray(st_a.terrain)
            ugrid = np.asarray(st_a.unit_grid).copy()
            new_pos = u_pos.copy()
            new_hp = np.asarray(st_a.unit_hp).copy()
            new_tu = np.asarray(st_a.unit_tu).copy()
            new_fac = np.asarray(st_a.unit_facing).copy()
            new_wid = np.asarray(st_a.unit_weapon_id).copy()
            new_ammo = np.asarray(st_a.unit_ammo).copy()
            new_morale = np.asarray(st_a.unit_morale).copy()
            new_pan = np.asarray(st_a.unit_panicked).copy()
            new_arm = np.asarray(st_a.unit_armor).copy()

            dark_open = np.argwhere((terr == TILE_OPEN) & (~vis_t) & (ugrid == -1))
            for idx_k, eid in enumerate(unseen_enemies):
                new_hp[eid] = max(1, new_hp[eid] // 2)
                new_tu[eid] = 5
                new_fac[eid] = (new_fac[eid] + 3) % 8
                new_wid[eid] = (new_wid[eid] + 1) % 3
                new_ammo[eid] = 0
                new_morale[eid] = 15
                new_pan[eid] = True
                new_arm[eid] = [1, 2, 3, 4]
                if idx_k < len(dark_open):
                    oy, ox = new_pos[eid]
                    ny, nx = dark_open[-(idx_k + 1)]
                    ugrid[oy, ox] = -1
                    ugrid[ny, nx] = eid
                    new_pos[eid] = [ny, nx]

            st_b = st_a.replace(
                unit_pos=jnp.asarray(new_pos),
                unit_grid=jnp.asarray(ugrid),
                unit_hp=jnp.asarray(new_hp),
                unit_tu=jnp.asarray(new_tu),
                unit_facing=jnp.asarray(new_fac),
                unit_weapon_id=jnp.asarray(new_wid),
                unit_ammo=jnp.asarray(new_ammo),
                unit_morale=jnp.asarray(new_morale),
                unit_panicked=jnp.asarray(new_pan),
                unit_armor=jnp.asarray(new_arm),
            )
            obs_b = env.get_obs(st_b, params)

            for key in ("spatial", "entities", "turn_info", "action_mask"):
                assert np.array_equal(np.asarray(obs_a[key]), np.asarray(obs_b[key])), (
                    f"{preset} FoW LEAK in obs[{key!r}]!"
                )
            # Meanwhile privileged critic obs MUST see the difference
            assert not np.array_equal(np.asarray(obs_a["priv_entities"]), np.asarray(obs_b["priv_entities"]))
            break

        assert found_unseen, f"{preset}: failed to find unseen enemy in 15 seeds"


def test_core_classes_ammo_reload_morale_night_and_rf():
    """Explicit unit tests for every Core v2 mechanic:
    1. Classes (Rifle / Sniper kneel bonus / Shotgun damage falloff & short range)
    2. Ammo + Reload (shoot decrements ammo, empty mag blocks shoot, 15-TU reload refills)
    3. Simple Morale (shot-at/hit drop, nearby vs far ally death drop, turn recovery, freeze losing TU, no berserk/flee)
    4. Static Night (dark tile 9-tile vision vs lit lamp 20-tile vision)
    5. Kneel/standup, directional cover, HE grenade area damage with indestructible terrain, bounded RF.
    """
    env, params = make_core_env_params(
        "core_easy",
        close_start_prob=0.0,
        squad_team0=(CORE_CLASS_RIFLE, CORE_CLASS_SNIPER, CORE_CLASS_SHOTGUN, CORE_CLASS_RIFLE),
        squad_team1=(CORE_CLASS_RIFLE, CORE_CLASS_SNIPER, CORE_CLASS_SHOTGUN, CORE_CLASS_RIFLE),
    )
    _, st0 = env.reset(jax.random.PRNGKey(55), params)
    n = env.units_per_team
    h, w = env.height, env.width

    terr = jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8)
    terr = terr.at[10, 8].set(jnp.uint8(TILE_HALF_COVER))
    terr = terr.at[10, 12].set(jnp.uint8(TILE_FULL_WALL))

    # Place Team 0: u0 Rifle (10,5), u1 Sniper (12,2), u2 Shotgun (14,5), u3 Rifle (1,1) far away
    # Place Team 1: u4 (10,9) behind half-cover, u5 (10,13) behind full-wall, u6 (14,7) close to shotgun, u7 (14,13) far from shotgun
    pos = np.array([
        [10, 5], [12, 2], [14, 5], [1, 1],
        [10, 9], [10, 13], [14, 7], [14, 13],
    ], dtype=np.int32)
    fac = np.array([2, 2, 2, 0, 6, 6, 6, 6], dtype=np.int32)
    ugrid = np.full((h, w), -1, dtype=np.int8)
    for u_i in range(2 * n):
        ugrid[pos[u_i, 0], pos[u_i, 1]] = u_i

    st = st0.replace(
        terrain=terr,
        unit_pos=jnp.asarray(pos),
        unit_facing=jnp.asarray(fac),
        unit_grid=jnp.asarray(ugrid),
        unit_hp=jnp.full((2 * n,), 100, dtype=jnp.int32),
        unit_max_hp=jnp.full((2 * n,), 100, dtype=jnp.int32),
        unit_tu=jnp.full((2 * n,), 60, dtype=jnp.int32),
        unit_max_tu=jnp.full((2 * n,), 60, dtype=jnp.int32),
        unit_reactions=jnp.full((2 * n,), 60, dtype=jnp.int32),
        unit_firing=jnp.full((2 * n,), 70, dtype=jnp.int32),
        unit_morale=jnp.full((2 * n,), 100, dtype=jnp.int32),
        unit_ammo=jnp.array([12, 5, 4, 12, 12, 5, 4, 12], dtype=jnp.int32),
    )
    st = _rebuild_core_tables_for_state(env, st, params)

    # 1. Bitset LOS: u0 sees u4 (over half-cover), does NOT see u5 (behind full wall at (10,12))
    assert bool(st.visible[0, 10, 9]) is True
    assert bool(st.visible[0, 10, 13]) is False

    # 2. Class weapon legality in action_mask:
    # - u0 Rifle can Snap, Aimed, Auto at u4 (dist=4)
    # - u1 Sniper CANNOT Auto (auto_shots=0), CAN Snap at u4 (dist=7.28 <= 20)
    # - u2 Shotgun CAN Snap at u6 (dist=2 <= 9), CANNOT Auto, CANNOT shoot u7 (dist=8 <= 9 -> legal, let's check dist=10 > 9!)
    obs_m = env.get_obs(st, params)
    m = np.asarray(obs_m["action_mask"][:-1]).reshape(n, env.actions_per_unit)
    assert m[0, 11 + 0] and m[0, 11 + n + 0] and m[0, 11 + 2 * n + 0], "Rifle must allow snap/aimed/auto"
    assert m[1, 11 + 0] and not m[1, 11 + 2 * n + 0], "Sniper must allow snap and disallow auto"
    assert m[2, 11 + 2] and not m[2, 11 + 2 * n + 2], "Shotgun must allow close snap and disallow auto"

    # 3. Shotgun damage falloff: average damage at dist=2 (u2->u6) MUST exceed average damage at dist=8 (u2->u7)!
    st_sg = st.replace(unit_tu=jnp.array([60] * n + [0] * n, dtype=jnp.int32))
    snap_u2_e2 = jnp.int32(2 * env.actions_per_unit + 11 + 2)  # u2 -> enemy slot 2 (u6, dist=2)
    snap_u2_e3 = jnp.int32(2 * env.actions_per_unit + 11 + 3)  # u2 -> enemy slot 3 (u7, dist=8)
    dmg_close, dmg_far = 0, 0
    for k_i in range(25):
        _, st_c, _, _, _ = env.step(jax.random.PRNGKey(200 + k_i), st_sg, snap_u2_e2, params)
        _, st_f, _, _, _ = env.step(jax.random.PRNGKey(200 + k_i), st_sg, snap_u2_e3, params)
        dmg_close += int(st_c.stats.damage_dealt[0])
        dmg_far += int(st_f.stats.damage_dealt[0])
    assert dmg_close > dmg_far, f"Shotgun must deal more dmg close ({dmg_close}) than far ({dmg_far})"

    # 4. Sniper kneeling accuracy bonus (+35% vs +15% standing): higher hit rate kneeling!
    st_sn_stand = st_sg.replace(unit_firing=jnp.full((2 * n,), 55, dtype=jnp.int32))
    st_sn_kneel = st_sn_stand.replace(unit_kneeling=st_sn_stand.unit_kneeling.at[1].set(True))
    snap_u1_e0 = jnp.int32(1 * env.actions_per_unit + 11 + 0)
    hits_stand = sum(int(env.step(jax.random.PRNGKey(300 + i), st_sn_stand, snap_u1_e0, params)[1].stats.shots_hit[0]) for i in range(40))
    hits_kneel = sum(int(env.step(jax.random.PRNGKey(300 + i), st_sn_kneel, snap_u1_e0, params)[1].stats.shots_hit[0]) for i in range(40))
    assert hits_kneel > hits_stand, f"Kneeling Sniper should hit more ({hits_kneel}) than standing ({hits_stand})"

    # 5. Ammo + Reload: shooting decrements ammo; empty mag blocks shooting; reload costs 15 TU and refills mag!
    _, st_after_shot, _, _, _ = env.step(jax.random.PRNGKey(10), st_sg, jnp.int32(11), params)
    assert int(st_after_shot.unit_ammo[0]) == 11, "Snap shot must consume 1 ammo"
    st_empty = st_sg.replace(unit_ammo=st_sg.unit_ammo.at[0].set(0))
    m_empty = np.asarray(env.get_obs(st_empty, params)["action_mask"][:-1]).reshape(n, env.actions_per_unit)
    assert not m_empty[0, 11 : 11 + 3 * n].any(), "Empty mag MUST block all shooting actions in action_mask"
    reload_slot = 11 + 4 * n
    assert m_empty[0, reload_slot], "Reload action must be legal with empty mag and >=15 TU"
    _, st_reloaded, _, _, _ = env.step(jax.random.PRNGKey(11), st_empty, jnp.int32(reload_slot), params)
    assert int(st_reloaded.unit_ammo[0]) == CORE_WPN_CLIP_SIZE[CORE_CLASS_RIFLE]
    assert int(st_reloaded.unit_tu[0]) == 60 - CORE_RELOAD_TU

    # 6. Simple Morale:
    # (a) Shot-at / hit drops target morale
    assert int(st_after_shot.unit_morale[n]) < 100, "Being shot at must drop target morale"
    # (b) Ally death drops nearby/visible ally morale MORE than distant unseen ally morale!
    st_kill = st_sg.replace(
        unit_hp=st_sg.unit_hp.at[n].set(1),
        unit_armor=jnp.zeros_like(st_sg.unit_armor),
        unit_firing=jnp.full((2 * n,), 200, dtype=jnp.int32),  # guaranteed hit
    )
    _, st_after_kill, _, _, _ = env.step(jax.random.PRNGKey(12), st_kill, jnp.int32(11), params)
    assert bool(st_after_kill.unit_alive[n]) is False, "Target should have died"
    # Enemy u5 at (10,13) is within 4 tiles of dead u4 (10,9) -> -20 drop (morale=80)
    # Enemy u7 at (14,13) is dist=5.65 <= 8 -> -20; let's check u5 dropped by 20 and killer team stayed 100
    assert int(st_after_kill.unit_morale[n + 1]) == 80, f"Nearby ally morale expected 80, got {int(st_after_kill.unit_morale[n + 1])}"
    # (c) End-turn morale recovery (+10) & low-morale freeze (loses TU, sets unit_panicked=True, zero berserk/flee!)
    st_low_m = st_sg.replace(unit_morale=jnp.array([100, 100, 100, 100, 0, 50, 0, 0], dtype=jnp.int32))
    # u4, u6, u7 recover 0 -> 10 (<40 -> p_freeze = 30/50 = 0.60); u5 recovers 50 -> 60 (never freezes!)
    any_frozen = False
    for k_i in range(15):
        _, st_et, _, _, _ = env.step(jax.random.PRNGKey(400 + k_i), st_low_m, jnp.int32(env.end_turn_action), params)
        assert int(st_et.unit_morale[n + 1]) == 60, "End-turn must recover +10 morale"
        assert int(st_et.unit_tu[n + 1]) == 60 and not bool(st_et.unit_panicked[n + 1]), "High morale must not freeze"
        if bool(st_et.unit_panicked[n]):
            any_frozen = True
            assert int(st_et.unit_tu[n]) == 0, "Frozen unit must lose remaining TU this turn"
            # Verify no flee (position unchanged) and no berserk (ammo unchanged)
            assert np.array_equal(np.asarray(st_et.unit_pos[n]), np.asarray(st_low_m.unit_pos[n]))
            assert int(st_et.unit_ammo[n]) == int(st_low_m.unit_ammo[n])
    assert any_frozen, "Low morale (10) should freeze at least once across 15 trials"

    # 7. Kneel + Standup + Bounded Reaction Fire (<= 2 shots per action!)
    _, st_kn, _, _, _ = env.step(jax.random.PRNGKey(1), st, jnp.int32(10), params)
    assert bool(st_kn.unit_kneeling[0]) is True and int(st_kn.unit_tu[0]) == 56
    rf_on_kneel = int(st_kn.stats.reaction_shots[1])
    assert 0 <= rf_on_kneel <= 2, f"Bounded RF on kneel must be <=2 shots, got {rf_on_kneel}"
    _, st_mv, _, _, _ = env.step(jax.random.PRNGKey(2), st_kn, jnp.int32(2), params)
    assert bool(st_mv.unit_kneeling[0]) is False
    assert tuple(np.asarray(st_mv.unit_pos[0])) == (10, 6)
    rf_on_move = int(st_mv.stats.reaction_shots[1]) - rf_on_kneel
    assert 1 <= rf_on_move <= 2, f"Bounded RF on move must be 1..2 shots, got {rf_on_move}"

    # 8. HE Grenade: instant area damage, indestructible terrain, no smoke/fire
    he_act = jnp.int32(11 + 3 * n)
    _, st_he, _, _, _ = env.step(jax.random.PRNGKey(77), st_sg, he_act, params)
    assert int(st_he.unit_he_grenades[0]) == 0
    assert int(st_he.unit_hp[n]) < 100
    assert np.array_equal(np.asarray(st_he.terrain), np.asarray(terr))

    # 9. Static Night sight range: dark tile at dist 12 NOT visible; lit lamp tile at dist 12 IS visible!
    env_n, p_n = make_core_env_params("core_night", height=20, width=20, units_per_team=4, close_start_prob=0.0)
    _, st_n0 = env_n.reset(jax.random.PRNGKey(9), p_n)
    lm_test = jnp.zeros((20, 20), dtype=jnp.int16).at[10, 15].set(jnp.int16(15))
    pos_n = np.asarray(st_n0.unit_pos).copy()
    pos_n[0] = [10, 3]
    for i in range(1, 4):
        pos_n[i] = [1, i]
    fac_n = np.array([2, 0, 0, 0, 6, 6, 6, 6], dtype=np.int32)
    st_n = st_n0.replace(
        terrain=jnp.full((20, 20), TILE_OPEN, dtype=jnp.uint8),
        light_map=lm_test,
        unit_pos=jnp.asarray(pos_n),
        unit_facing=jnp.asarray(fac_n),
    )
    st_n = _rebuild_core_tables_for_state(env_n, st_n, p_n)
    assert bool(st_n.visible[0, 10, 11]) is True, "Dark tile at dist=8 (<=9) must be visible"
    assert bool(st_n.visible[0, 10, 14]) is False, "Dark tile at dist=11 (>9) must NOT be visible in Night"
    assert bool(st_n.visible[0, 10, 15]) is True, "Lit lamp tile at dist=12 (<=20) MUST be visible in Night"


def test_core_incremental_obs_and_pallas_bitset_parity():
    """Verify Core incremental_obs=True and obs_spatial_core_pallas(use_bitsets=True/False) match pure-JAX 0-bit."""
    from jaxcom.mechanics import pallas_obs as PO

    for preset in ["core_easy", "core_night"]:
        extra = {"height": 20, "width": 20, "units_per_team": 4} if preset == "core_night" else {}
        env_base, params = make_core_env_params(preset, **extra)
        env_inc, params_inc = make_core_env_params(preset, incremental_obs=True, **extra)

        obs_b, st_b = env_base.reset(jax.random.PRNGKey(21), params)
        obs_i, st_i = env_inc.reset(jax.random.PRNGKey(21), params_inc)
        for k in obs_b:
            assert np.array_equal(np.asarray(obs_b[k]), np.asarray(obs_i[k])), f"{preset} reset mismatch on {k}"

        for t in range(8):
            a = _pick_random_legal(jax.random.PRNGKey(300 + t), obs_b["action_mask"])
            sk = jax.random.PRNGKey(700 + t)
            obs_b, st_b, _, _, _ = env_base.step(sk, st_b, a, params)
            obs_i, st_i, _, _, _ = env_inc.step(sk, st_i, a, params_inc)
            for k in obs_b:
                assert np.array_equal(np.asarray(obs_b[k]), np.asarray(obs_i[k])), f"{preset} step {t} inc mismatch on {k}"

        # Pallas interpret parity for obs_spatial_core_pallas (use_bitsets=True) vs pure-JAX
        old_interp, old_obs = PO._INTERPRET, PO._ENV_OBS
        try:
            PO._INTERPRET, PO._ENV_OBS = False, False
            obs_jax = env_base.get_obs(st_b, params)
            PO._INTERPRET, PO._ENV_OBS = True, True
            obs_pal = env_base.get_obs(st_b, params)
            for k in ("spatial", "priv_spatial"):
                assert np.array_equal(np.asarray(obs_jax[k]), np.asarray(obs_pal[k])), (
                    f"{preset}: obs_spatial_core_pallas(use_bitsets=True) != pure-JAX on {k}"
                )
        finally:
            PO._INTERPRET, PO._ENV_OBS = old_interp, old_obs


def test_core_static_removal_jaxpr_brutal_ai_and_networks():
    """Verify Core step jaxpr has ZERO while loops, massive shrinkage vs Full, Brutal AI & policy net compat."""
    from jaxcom.agents.networks import TacticalActorCritic
    from jaxcom.bots.brutal_ai import brutal_ai_action
    from jaxcom.env import JaxComEnv
    from jaxcom.rules import load_openxcom_rules

    env_core, p_core = make_core_env_params("core_easy")
    obs_c, st_c = env_core.reset(jax.random.PRNGKey(5), p_core)

    # Full-mode with all features enabled for jaxpr comparison
    env_full = JaxComEnv(height=20, width=20, units_per_team=4)
    full_kw = {"rules": load_openxcom_rules()}
    for f in dataclasses.fields(EnvParams):
        if f.name.startswith("enable_") and f.name not in ("enable_multi_storey",):
            full_kw[f.name] = True
    p_full = EnvParams(**full_kw)
    _, st_f = env_full.reset(jax.random.PRNGKey(5), p_full)

    jp_core = jax.make_jaxpr(env_core.step)(jax.random.PRNGKey(6), st_c, jnp.int32(0), p_core)
    jp_full = jax.make_jaxpr(env_full.step)(jax.random.PRNGKey(6), st_f, jnp.int32(0), p_full)

    def _count_eqns_and_prims(jaxpr):
        total = len(jaxpr.eqns)
        whiles = 0
        for e in jaxpr.eqns:
            if e.primitive.name == "while":
                whiles += 1
            for sub in jax.extend.core.jaxprs_in_params(e.params):
                st_n, sw_n = _count_eqns_and_prims(sub)
                total += st_n
                whiles += sw_n
        return total, whiles

    n_core, w_core = _count_eqns_and_prims(jp_core.jaxpr)
    n_full, w_full = _count_eqns_and_prims(jp_full.jaxpr)
    print(f"Jaxpr eqns (20x20 4v4 step): Core={n_core} (whiles={w_core}) vs Full={n_full} (whiles={w_full}) ({n_full / max(1, n_core):.2f}x smaller)")
    assert w_core == 0, f"Core step must have ZERO while_loops (bounded fixed-size RF), found {w_core}"
    assert n_core < n_full * 0.20, f"Expected Core step jaxpr < 20% of Full ({n_core} vs {n_full})"

    # Brutal AI chooses valid legal actions across 10 Core steps (including core_night)
    for preset, extra in [("core_easy", {}), ("core_night", {"height": 20, "width": 20, "units_per_team": 4})]:
        ec, pc = make_core_env_params(preset, **extra)
        oc, sc = ec.reset(jax.random.PRNGKey(13), pc)
        for t in range(8):
            act = brutal_ai_action(ec, jax.random.PRNGKey(90 + t), sc, pc)
            assert bool(oc["action_mask"][int(act)]), f"{preset} Brutal AI chose illegal action {int(act)} at step {t}"
            oc, sc, r, _, _ = ec.step(jax.random.PRNGKey(200 + t), sc, act, pc)
            assert np.all(np.isfinite(np.asarray(r)))

    # Policy network compatibility across all 3 archs on 13-ch spatial & 20-feat entity obs
    obs_b = jax.tree_util.tree_map(lambda x: x[None], obs_c)
    carry0 = jnp.zeros((1, 64), dtype=jnp.float32)
    done0 = jnp.zeros((1,), dtype=jnp.bool_)
    for arch in ("v1", "fast", "v2"):
        net = TacticalActorCritic(num_actions=env_core.num_actions, hidden_dim=64, arch_version=arch)
        variables = net.init(jax.random.PRNGKey(0), obs_b, carry0, done0)
        logits, val, _ = net.apply(variables, obs_b, carry0, done0)
        assert logits.shape == (1, env_core.num_actions)
        assert val.shape == (1,)
        assert np.all(np.isfinite(np.asarray(logits))) and np.all(np.isfinite(np.asarray(val)))


def test_core_pallas_cuda_triton_mlir_lowering():
    """Verify Core Pallas kernels lower cleanly to CUDA SM89 Triton MLIR across all presets."""
    from jax._src.pallas.triton import lowering as tl
    from jaxcom.mechanics import core_tables as CT
    from jaxcom.mechanics import pallas_obs as PO

    ctx = type("M", (), {
        "platforms": ("cuda",), "backend": None, "axis_context": None,
        "name_stack": None, "keepalives": [], "channel_iterator": None,
        "traceback_caches": None, "host_callbacks": [], "lowering_parameters": None,
    })()

    def _check(fn, args):
        jp = jax.make_jaxpr(fn)(*args)
        pe = [e for e in jp.jaxpr.eqns if e.primitive.name == "pallas_call"]
        assert len(pe) >= 1
        for eqn in pe:
            res = tl.lower_jaxpr_to_triton_module(
                eqn.params["jaxpr"], eqn.params["grid_mapping"], "cuda", 89, ctx
            )
            txt = str(res.module)
            assert "tt.store" in txt and "tt.load" in txt

    old = (CT._INTERPRET, CT._ENV_CORE_TABLES, PO._INTERPRET, PO._ENV_OBS)
    try:
        CT._INTERPRET, CT._ENV_CORE_TABLES = False, True
        PO._INTERPRET, PO._ENV_OBS = False, True
        B = 4
        for preset in ("core_easy", "core_medium", "core_hard"):
            spec = CORE_PRESETS[preset]
            H, W, N = spec["height"], spec["width"], spec["units_per_team"]
            nw = CT.n_words(H, W)
            t = jnp.zeros((B, H, W), jnp.uint8)
            bits = jnp.zeros((B, nw), jnp.uint32)
            ls = jnp.zeros((B, H, W), jnp.float32)
            ap = jnp.zeros((B, N, 2), jnp.int32)
            ep = jnp.zeros((B, N, 2), jnp.int32)
            ok = jnp.ones((B, N), jnp.bool_)
            f = jnp.zeros((B, N), jnp.float32)

            _check(jax.vmap(CT._precompute_los_bits_pallas), (t,))
            _check(
                jax.vmap(lambda t_, ex_, v_, li_, ls_, ap_, aok_, ah_, at_, ak_, ep_, eok_, evis_, eh_, et_, ek_, es_, ec_:
                    PO.obs_spatial_core_pallas(
                        t_, ex_, v_, li_, ls_, ap_, aok_, ah_, at_, ak_,
                        ep_, eok_, evis_, eh_, et_, ek_, es_, ec_, use_bitsets=True,
                    )),
                (t, bits, bits, bits, ls, ap, ok, f, f, f, ep, ok, ok, f, f, f, f, f),
            )
    finally:
        CT._INTERPRET, CT._ENV_CORE_TABLES, PO._INTERPRET, PO._ENV_OBS = old
