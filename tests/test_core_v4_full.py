"""Tests for Core v4 Full Preset (`core_v4_full` / `core_v4_full_fair`) and cross-feature compositions."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.bots.core_brutal_ai import core_brutal_ai_action
from jaxcom.core_config import make_core_env, make_core_env_params, make_core_params
from jaxcom.env import JaxComEnv
from jaxcom.mechanics.core_doors import (
    has_los_core_doors,
    init_core_doors_state,
    mask_fov_bits_by_doors,
)
from jaxcom.mechanics.core_medikit import step_medikit
from jaxcom.mechanics.core_rf import pick_core_reactor_exact
from jaxcom.mechanics.core_stun import apply_turn_stun
from jaxcom.mechanics.core_tables import (
    precompute_core_los_bits,
    precompute_core_tile_tables,
    test_bit as _test_bit,
    unit_fov_bits,
    unpack_bits_hw,
)
from jaxcom.mechanics.core_terrain import refresh_tables
from jaxcom.mechanics.core_weapons import XCOM1_WPN_LASER_RIFLE, CORE_WEAPON_SET_XCOM1
from jaxcom.state import TILE_DOOR_CLOSED, TILE_FULL_WALL, TILE_OPEN


def test_core_v4_full_presets_and_default_off():
    _, p_hard = make_core_env_params("core_hard")
    assert not p_hard.enable_core_doors
    assert not p_hard.enable_core_species
    assert p_hard.core_weapon_set == "classic"
    assert not p_hard.core_stamina
    assert not p_hard.core_wounds
    assert not p_hard.core_medikit
    assert not p_hard.core_exact_rf
    assert not p_hard.core_stun
    assert not p_hard.core_destruct
    assert not p_hard.core_melee
    assert int(p_hard.max_steps_per_turn) == 48

    for name, mirrored, mgen, spm in [
        ("core_v4_full", False, "blocks_v2", "craft_ufo"),
        ("core_v4_full_fair", True, "blocks_v2_fair", "fair"),
    ]:
        _, p = make_core_env_params(name)
        assert p.enable_doors and p.enable_core_doors
        assert p.enable_core_species
        assert p.core_species_mirrored == mirrored
        assert p.core_weapon_set == CORE_WEAPON_SET_XCOM1
        assert p.core_stamina
        assert p.core_wounds
        assert p.core_medikit and p.enable_medikit and p.enable_exact_medikit
        assert p.core_exact_rf
        assert p.core_stun
        assert not p.core_destruct  # 3.4x step time: only in core_v4_destruct
        assert p.core_melee
        assert p.core_exact_he
        assert p.core_prox
        assert p.core_ballistics_v4 and p.core_brutal_v4
        assert p.core_lighting_v4 and p.core_enable_flares and p.enable_personal_light
        assert p.core_map_gen == mgen
        assert p.core_spawn_mode == spm
        assert int(p.max_steps_per_turn) == 160


def test_core_rf_laser_rifle_infinite_ammo():
    """`core_exact_rf` + `core_weapon_set='xcom1'`: Laser Rifle (clip=-1, ammo=0) MUST be able to RF."""
    env, params = make_core_env(
        "core_v4_full_fair",
        height=12,
        width=12,
        units_per_team=2,
        map_gen="empty",
        core_spawn_mode="legacy",
        core_lighting_v4=False,
    )
    _, state = env.reset(jax.random.PRNGKey(1), params)

    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    los = precompute_core_los_bits(terrain)
    door_orig, los_open, los_closed, d_pos, d_closed, adj = init_core_doors_state(
        terrain, los, state.core_walk_adj
    )
    pos = jnp.array([[6, 2], [1, 1], [6, 7], [10, 10]], dtype=jnp.int32)
    facing = jnp.array([2, 2, 6, 6], dtype=jnp.int32)  # unit 2 faces West toward unit 0
    alive = jnp.array([True, False, True, False], dtype=jnp.bool_)
    wids = jnp.array([XCOM1_WPN_LASER_RIFLE] * 4, dtype=jnp.int32)
    ammo = jnp.zeros((4,), dtype=jnp.int32)  # 0 ammo, infinite clip (-1)
    tu = jnp.array([20, 0, 50, 0], dtype=jnp.int32)
    max_tu = jnp.array([60, 60, 60, 60], dtype=jnp.int32)
    react = jnp.array([30, 30, 80, 30], dtype=jnp.int32)

    flats = pos[:, 0] * 12 + pos[:, 1]
    uvis_b = unit_fov_bits(los_open, flats, facing, alive, 12, 12)
    st = state.replace(
        terrain=terrain,
        door_orig_mask=door_orig,
        core_los_bits=los_open,
        core_los_bits_closed=los_closed,
        core_door_pos=d_pos,
        core_door_closed=d_closed,
        core_walk_adj=adj,
        unit_pos=pos,
        unit_facing=facing,
        unit_alive=alive,
        unit_weapon_id=wids,
        unit_ammo=ammo,
        unit_tu=tu,
        unit_max_tu=max_tu,
        unit_reactions=react,
        core_unit_vis_bits=uvis_b,
    )
    best_idx, should_fire = pick_core_reactor_exact(st, params, jnp.int32(0), jnp.bool_(True))
    assert bool(should_fire), "Laser Rifle with clip=-1 and ammo=0 must be eligible for exact RF"
    assert int(best_idx) == 2


def test_core_rf_retaliation_blocked_by_closed_door():
    """`core_exact_rf` + `enable_core_doors`: hit unit cannot retaliate through a closed door."""
    env, params = make_core_env(
        "core_v4_full_fair",
        height=12,
        width=12,
        units_per_team=2,
        map_gen="empty",
        core_spawn_mode="legacy",
        core_lighting_v4=False,
    )
    _, state = env.reset(jax.random.PRNGKey(2), params)

    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    terrain = terrain.at[:, 5].set(TILE_FULL_WALL)
    terrain = terrain.at[6, 5].set(TILE_DOOR_CLOSED)

    los_raw = precompute_core_los_bits(terrain)
    door_orig, los_open, los_closed, d_pos, d_closed, adj = init_core_doors_state(
        terrain, los_raw, state.core_walk_adj
    )
    pos = jnp.array([[6, 2], [1, 1], [6, 8], [10, 10]], dtype=jnp.int32)
    facing = jnp.array([2, 2, 2, 2], dtype=jnp.int32)  # unit 2 faces away (East), relies on retal_los
    alive = jnp.array([True, False, True, False], dtype=jnp.bool_)
    got_hit = jnp.array([False, False, True, False], dtype=jnp.bool_)
    flats = pos[:, 0] * 12 + pos[:, 1]
    uvis_b = mask_fov_bits_by_doors(
        unit_fov_bits(los_open, flats, facing, alive, 12, 12), d_pos, d_closed, flats, 12, 12
    )
    st = state.replace(
        terrain=terrain,
        door_orig_mask=door_orig,
        core_los_bits=los_open,
        core_los_bits_closed=los_closed,
        core_door_pos=d_pos,
        core_door_closed=d_closed,
        core_walk_adj=adj,
        unit_pos=pos,
        unit_facing=facing,
        unit_alive=alive,
        unit_got_hit=got_hit,
        unit_tu=jnp.array([20, 0, 50, 0], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_reactions=jnp.array([30, 30, 80, 30], dtype=jnp.int32),
        unit_ammo=jnp.full((4,), 10, dtype=jnp.int32),
        core_unit_vis_bits=uvis_b,
    )
    _, sh_closed = pick_core_reactor_exact(st, params, jnp.int32(0), jnp.bool_(True))
    assert not bool(sh_closed), "Retaliation RF must NOT fire through a closed door"

    # Open the door -> retaliation RF MUST now succeed
    st_open = st.replace(
        terrain=terrain.at[6, 5].set(TILE_OPEN),
        core_door_closed=jnp.zeros_like(d_closed),
    )
    best_open, sh_open = pick_core_reactor_exact(st_open, params, jnp.int32(0), jnp.bool_(True))
    assert bool(sh_open) and int(best_open) == 2, "Retaliation RF must fire once the door is open"


def test_stun_and_medikit_revive_respect_closed_doors():
    """Waking up (stun) or being revived (medikit) must NOT see through closed doors."""
    env, params = make_core_env(
        "core_v4_full_fair",
        height=12,
        width=12,
        units_per_team=2,
        map_gen="empty",
        core_spawn_mode="legacy",
        core_lighting_v4=False,
    )
    _, state = env.reset(jax.random.PRNGKey(3), params)

    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    terrain = terrain.at[:, 5].set(TILE_FULL_WALL)
    terrain = terrain.at[6, 5].set(TILE_DOOR_CLOSED)
    los_raw = precompute_core_los_bits(terrain)
    door_orig, los_open, los_closed, d_pos, d_closed, adj = init_core_doors_state(
        terrain, los_raw, state.core_walk_adj
    )

    # Unit 0 (medic) at (6, 2), Unit 1 (unconscious ally) at (6, 3) facing East toward closed door (6, 5)
    pos = jnp.array([[6, 2], [6, 3], [10, 10], [10, 9]], dtype=jnp.int32)
    facing = jnp.array([2, 2, 6, 6], dtype=jnp.int32)
    alive = jnp.array([True, False, True, True], dtype=jnp.bool_)
    uncon = jnp.array([False, True, False, False], dtype=jnp.bool_)
    hp = jnp.array([40, 30, 40, 40], dtype=jnp.int32)
    stun = jnp.array([0, 30, 0, 0], dtype=jnp.int32)  # 1 turn recovery -> 29 < 30 -> wakes up!
    grid = jnp.full((12, 12), -1, dtype=jnp.int8)
    grid = grid.at[6, 2].set(0).at[10, 10].set(2).at[10, 9].set(3)

    st = state.replace(
        terrain=terrain,
        door_orig_mask=door_orig,
        core_los_bits=los_open,
        core_los_bits_closed=los_closed,
        core_door_pos=d_pos,
        core_door_closed=d_closed,
        core_walk_adj=adj,
        unit_pos=pos,
        unit_facing=facing,
        unit_alive=alive,
        unit_unconscious=uncon,
        unit_hp=hp,
        unit_stun=stun,
        unit_grid=grid,
    )

    # 1) Stun wake-up at end-turn
    st_woke = apply_turn_stun(st, params, next_team=jnp.int32(0))
    assert bool(st_woke.unit_alive[1]) and not bool(st_woke.unit_unconscious[1])
    behind_door_flat = jnp.int32(6 * 12 + 7)
    in_front_flat = jnp.int32(6 * 12 + 4)
    assert bool(_test_bit(st_woke.core_unit_vis_bits[1], in_front_flat))
    assert not bool(_test_bit(st_woke.core_unit_vis_bits[1], behind_door_flat)), (
        "Waking unconscious unit must NOT see behind a closed door"
    )

    # 2) Medikit stimulant revival (unit 0 revives adjacent unconscious unit 1)
    med_slot = 14 + 4 * 2  # static medikit slot for units_per_team=2
    st_med = step_medikit(
        st, st, params, uid=jnp.int32(0), ally_ids=jnp.array([0, 1], dtype=jnp.int32),
        local_a=jnp.int32(med_slot), n=2, do_act=jnp.bool_(True),
    )
    assert bool(st_med.unit_alive[1]) and not bool(st_med.unit_unconscious[1])
    assert bool(_test_bit(st_med.core_unit_vis_bits[1], in_front_flat))
    assert not bool(_test_bit(st_med.core_unit_vis_bits[1], behind_door_flat)), (
        "Medikit-revived unit must NOT see behind a closed door"
    )


def test_terrain_destruction_preserves_closed_doors():
    """`core_destruct` + `enable_core_doors`: breaking a wall keeps remaining closed doors blocking LOS & diag-clip."""
    env, params = make_core_env(
        "core_v4_full_fair",
        height=12,
        width=12,
        units_per_team=2,
        map_gen="empty",
        core_spawn_mode="legacy",
        core_lighting_v4=False,
    )
    _, state = env.reset(jax.random.PRNGKey(4), params)

    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    terrain = terrain.at[:, 5].set(TILE_FULL_WALL)
    terrain = terrain.at[6, 5].set(TILE_DOOR_CLOSED)  # closed door at (6, 5)
    los_raw = precompute_core_los_bits(terrain)
    door_orig, los_open, los_closed, d_pos, d_closed, adj = init_core_doors_state(
        terrain, los_raw, state.core_walk_adj
    )
    pos = jnp.array([[6, 2], [2, 2], [6, 8], [2, 8]], dtype=jnp.int32)
    facing = jnp.array([2, 2, 6, 6], dtype=jnp.int32)
    alive = jnp.array([True, True, True, True], dtype=jnp.bool_)

    # Break wall at (2, 5) -> TILE_OPEN, while door at (6, 5) stays TILE_DOOR_CLOSED
    terrain_broken = terrain.at[2, 5].set(TILE_OPEN)
    st = state.replace(
        terrain=terrain_broken,
        door_orig_mask=door_orig,
        core_los_bits=los_open,
        core_los_bits_closed=los_closed,
        core_door_pos=d_pos,
        core_door_closed=d_closed,
        core_walk_adj=adj,
        unit_pos=pos,
        unit_facing=facing,
        unit_alive=alive,
    )
    st_ref = refresh_tables(st, params, changed=jnp.bool_(True), wall_changed=jnp.bool_(True))

    # Unit 1 at (2,2) CAN see (2,8) through broken wall (2,5), even in los_closed
    u1_flat = jnp.int32(2 * 12 + 2)
    t1_flat = jnp.int32(2 * 12 + 8)
    assert bool(
        has_los_core_doors(
            st_ref.core_los_bits, st_ref.core_los_bits_closed,
            st_ref.core_door_pos, st_ref.core_door_closed, u1_flat, t1_flat, 12,
        )
    )
    # Unit 0 at (6,2) MUST NOT see (6,8) through closed door (6,5)
    u0_flat = jnp.int32(6 * 12 + 2)
    t0_flat = jnp.int32(6 * 12 + 8)
    assert not bool(
        has_los_core_doors(
            st_ref.core_los_bits, st_ref.core_los_bits_closed,
            st_ref.core_door_pos, st_ref.core_door_closed, u0_flat, t0_flat, 12,
        )
    )
    assert not bool(_test_bit(st_ref.core_unit_vis_bits[0], t0_flat))
    # Closed door at (6,5) must still block diagonal corner-clipping from (5,4) SE (dir=3) to (6,5)
    # and from (5,4) -> (6,5) is non-walkable, while (5,5) is wall; check (7,4) -> NE (dir=1) to (6,5) blocked
    # and (6,4) -> NE (dir=1) to (5,5) blocked, plus (5,4) -> SE (dir=3) blocked.
    # More specifically, with (7,5) open: from (7,4) NE (dir=1) to (6,5) blocked, and from (7,5) NW (dir=7)
    # to (6,4) has corner (6,5)=TILE_DOOR_CLOSED so bit 7 at (7,5) must be 0 if (7,5) were open.
    terrain_corner = terrain_broken.at[7, 5].set(TILE_OPEN)
    st_c = st.replace(terrain=terrain_corner)
    st_c_ref = refresh_tables(st_c, params, changed=jnp.bool_(True), wall_changed=jnp.bool_(True))
    assert (int(st_c_ref.core_walk_adj[7, 5]) & (1 << 7)) == 0, (
        "Closed door at (6,5) must still block diagonal NW corner-clip from (7,5) to (6,4)"
    )


def test_core_v4_full_fow_no_leak_and_brutal_smoke():
    """FoW leak check + Brutal-vs-Brutal CPU smoke on `core_v4_full` and `core_v4_full_fair`."""
    for preset in ("core_v4_full", "core_v4_full_fair"):
        env, params = make_core_env(preset)
        obs, state = env.reset(jax.random.PRNGKey(101), params)

        # FoW leak check: perturb unseen enemy stats (HP, TU, energy, wounds, stun, medikit)
        vis_t0 = state.visible[0]
        unseen_e = (state.unit_team == 1) & state.unit_alive & (~vis_t0[state.unit_pos[:, 0], state.unit_pos[:, 1]])
        assert bool(jnp.any(unseen_e)), f"Expected unseen enemies at reset in {preset}"

        st_mod = state.replace(
            unit_hp=jnp.where(unseen_e, jnp.int32(1), state.unit_hp),
            unit_tu=jnp.where(unseen_e, jnp.int32(3), state.unit_tu),
            unit_energy=jnp.where(unseen_e, jnp.int32(5), state.unit_energy),
            unit_wounds=jnp.where(unseen_e, jnp.int32(4), state.unit_wounds),
            unit_stun=jnp.where(unseen_e, jnp.int32(10), state.unit_stun),
            unit_medikit_charges=jnp.where(unseen_e[:, None], jnp.int32(1), state.unit_medikit_charges),
        )
        obs_mod = env.get_obs(st_mod, params)
        assert float(jnp.max(jnp.abs(obs["spatial"] - obs_mod["spatial"]))) == 0.0
        assert float(jnp.max(jnp.abs(obs["entities"] - obs_mod["entities"]))) == 0.0
        assert bool(jnp.array_equal(obs["action_mask"], obs_mod["action_mask"]))

        # Brutal-vs-Brutal 40-step CPU smoke
        step_fn = jax.jit(lambda k, s, a: env.step(k, s, a, params))
        ai_fn = jax.jit(lambda k, s, m: core_brutal_ai_action(env, k, s, params, action_mask=m))
        rng = jax.random.PRNGKey(202)
        cur_s, cur_o = state, obs
        for _ in range(40):
            rng, k_ai, k_st = jax.random.split(rng, 3)
            act = ai_fn(k_ai, cur_s, cur_o["action_mask"])
            prev_pos = cur_s.unit_pos
            cur_o, cur_s, rew, done, _ = step_fn(k_st, cur_s, act)
            assert not bool(jnp.any(jnp.isnan(cur_o["spatial"])))
            assert not bool(jnp.any(jnp.isnan(cur_o["entities"])))
            assert not bool(jnp.any(jnp.isnan(rew)))
            assert int(jnp.min(cur_s.unit_tu)) >= 0
            # No unit teleports > 1 tile Chebyshev in a single step
            d_cheb = jnp.max(jnp.abs(cur_s.unit_pos - prev_pos), axis=-1)
            assert int(jnp.max(jnp.where(cur_s.unit_alive, d_cheb, 0))) <= 1
            if bool(done):
                break
