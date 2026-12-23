"""C++ Brutal-OXCE actions: STAY (RL action, core_cpp_rules only) and the Brutal-only HE throw at a tile
(brutalGrenadeAction -> env.step(..., throw_tile=...)), which is not part of the RL action space."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.core_brutal_full import _plan_single_unit, full_brutal_action, init_mem
from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_tables import (
    precompute_core_los_bits,
    precompute_core_tile_tables,
    team_vis_bits_from_units,
    unit_fov_bits,
)
from jaxcom.state import TILE_FULL_WALL, TILE_OPEN


_BASE_CACHE: dict[tuple[int, int, int], tuple] = {}


def _make_custom_v4(
    h: int,
    w: int,
    n: int,
    terrain_np: np.ndarray,
    t0_specs: list[dict],
    t1_specs: list[dict],
    **param_kw,
):
    key_c = (h, w, n, tuple(sorted(param_kw.items())))
    if key_c not in _BASE_CACHE:
        env, params = make_core_env_params(
            "core_v4_full_fair",
            height=h,
            width=w,
            units_per_team=n,
            apply_difficulty_stats=False,
            core_brutal_full=True,
            enable_reaction_fire=False,
            **param_kw,
        )
        _, st0 = jax.jit(lambda k: env.reset(k, params))(jax.random.PRNGKey(0))
        step_jit = jax.jit(lambda k, s, a, tt=None: env.step(k, s, a, params, throw_tile=tt))
        mask_jit = jax.jit(lambda s: env.get_action_mask(s, params))
        plan_jit = jax.jit(lambda s, m, u: _plan_single_unit(env, s, params, m, jnp.int32(0), u, env.get_action_mask(s, params), *env._get_slot_maps(s, params, jnp.int32(0))))
        _BASE_CACHE[key_c] = (env, params, st0, step_jit, mask_jit, plan_jit)
    env, params, st, step_jit, mask_jit, plan_jit = _BASE_CACHE[key_c]
    terrain = jnp.asarray(terrain_np, dtype=jnp.uint8)
    los_bits = precompute_core_los_bits(terrain, cpp_los=True)
    tile_info, walk_adj, static_sc = precompute_core_tile_tables(terrain, None, False, los_bits)

    unit_pos = np.zeros((2 * n, 2), dtype=np.int32)
    unit_alive = np.zeros((2 * n,), dtype=bool)
    unit_facing = np.full((2 * n,), 2, dtype=np.int32)
    unit_kneeling = np.zeros((2 * n,), dtype=bool)
    unit_tu = np.full((2 * n,), 60, dtype=np.int32)
    unit_max_tu = np.full((2 * n,), 60, dtype=np.int32)
    unit_energy = np.full((2 * n,), 80, dtype=np.int32)
    unit_hp = np.full((2 * n,), 40, dtype=np.int32)
    unit_ammo = np.full((2 * n,), 12, dtype=np.int32)
    unit_he = np.zeros((2 * n,), dtype=np.int32)
    unit_grid = np.full((h, w), -1, dtype=np.int8)

    for i, sp in enumerate(t0_specs):
        y, x = sp["pos"]
        unit_pos[i] = (y, x)
        unit_alive[i] = True
        unit_facing[i] = sp.get("facing", 2)
        unit_kneeling[i] = sp.get("kneel", False)
        unit_tu[i] = sp.get("tu", 60)
        unit_max_tu[i] = sp.get("max_tu", 60)
        unit_energy[i] = sp.get("energy", 80)
        unit_hp[i] = sp.get("hp", 40)
        unit_ammo[i] = sp.get("ammo", 12)
        unit_he[i] = sp.get("he", 1)
        unit_grid[y, x] = i

    for i, sp in enumerate(t1_specs):
        uid = n + i
        y, x = sp["pos"]
        unit_pos[uid] = (y, x)
        unit_alive[uid] = True
        unit_facing[uid] = sp.get("facing", 6)
        unit_kneeling[uid] = sp.get("kneel", False)
        unit_tu[uid] = sp.get("tu", 60)
        unit_max_tu[uid] = sp.get("max_tu", 60)
        unit_energy[uid] = sp.get("energy", 80)
        unit_hp[uid] = sp.get("hp", 40)
        unit_ammo[uid] = sp.get("ammo", 12)
        unit_he[uid] = sp.get("he", 0)
        unit_grid[y, x] = uid

    st = st.replace(
        terrain=terrain,
        core_los_bits=los_bits,
        core_los_bits_closed=los_bits,
        core_walk_adj=walk_adj,
        core_tile_info=tile_info,
        core_static_score=static_sc,
        unit_pos=jnp.asarray(unit_pos),
        unit_alive=jnp.asarray(unit_alive),
        unit_facing=jnp.asarray(unit_facing),
        unit_kneeling=jnp.asarray(unit_kneeling),
        unit_tu=jnp.asarray(unit_tu),
        unit_max_tu=jnp.asarray(unit_max_tu),
        unit_energy=jnp.asarray(unit_energy),
        unit_hp=jnp.asarray(unit_hp),
        unit_max_hp=jnp.asarray(unit_hp),
        unit_ammo=jnp.asarray(unit_ammo),
        unit_he_grenades=jnp.asarray(unit_he),
        unit_grid=jnp.asarray(unit_grid),
        unit_morale=jnp.full((2 * n,), 100, dtype=st.unit_morale.dtype),
        unit_unconscious=jnp.zeros((2 * n,), dtype=jnp.bool_),
        active_team=jnp.int32(0),
        turn_count=jnp.int32(0),
    )
    u_flats = st.unit_pos[:, 0] * jnp.int32(w) + st.unit_pos[:, 1]
    u_vis_bits = unit_fov_bits(los_bits, u_flats, st.unit_facing, st.unit_alive, h, w, st.core_lit_bits, False)
    vis_bits = team_vis_bits_from_units(u_vis_bits, st.unit_team, st.unit_alive)
    vis_hw = jnp.ones((2, h, w), dtype=jnp.bool_)
    st = st.replace(
        core_unit_vis_bits=u_vis_bits,
        core_vis_bits=vis_bits,
        core_explored_bits=vis_bits,
        visible=vis_hw,
    )
    st = st.replace(core_ai_mem=init_mem(env, params, st))
    return env, params, st, step_jit, mask_jit, plan_jit



def test_action_layout_gating():
    """core_v3 / non-cpp presets: 50 per unit (unchanged); core_cpp_rules presets: 50 + STAY = 51 per unit."""
    env_v3, p_v3 = make_core_env_params("core_hard")
    assert p_v3.core_cpp_rules is False and env_v3.enable_cpp_actions is False
    assert env_v3.actions_per_unit == 18 + 4 * 8 == 50
    assert env_v3.end_turn_action == 8 * 50 and env_v3.num_actions == 401
    env_v4, p_v4 = make_core_env_params("core_v4_full_fair")
    assert p_v4.core_cpp_rules is True and env_v4.enable_cpp_actions is True
    assert env_v4.cpp_stay_slot == 50 and env_v4.actions_per_unit == 51
    assert env_v4.end_turn_action == 8 * 51 and env_v4.num_actions == 8 * 51 + 1


def test_stay_mask_and_step_preserves_tu_and_state():
    """STAY is legal iff alive & tu>=1, spends 0 TU/energy, keeps facing/kneel/pos, and does not end the team turn."""
    ter = np.zeros((20, 20), dtype=np.uint8)
    env, params, st, step_jit, mask_jit, _ = _make_custom_v4(
        20, 20, 2, ter,
        [{"pos": (10, 5), "tu": 7, "kneel": True, "facing": 3, "energy": 42, "he": 0}],
        [{"pos": (10, 15), "tu": 60}],
    )
    stay_act = env.cpp_stay_slot
    assert bool(mask_jit(st)[stay_act]) is True
    assert bool(mask_jit(st.replace(unit_tu=st.unit_tu.at[0].set(0)))[stay_act]) is False
    _, st1, _, done, _ = step_jit(jax.random.PRNGKey(1), st, jnp.int32(stay_act))
    assert not bool(done)
    assert int(st1.active_team) == 0
    assert int(st1.team_step_count) == int(st.team_step_count) + 1
    assert tuple(int(v) for v in st1.unit_pos[0]) == (10, 5)
    assert int(st1.unit_tu[0]) == 7 and int(st1.unit_energy[0]) == 42
    assert int(st1.unit_facing[0]) == 3 and bool(st1.unit_kneeling[0]) is True
    assert int(st1.unit_ammo[0]) == int(st.unit_ammo[0])


def test_brutal_ai_emits_stay_when_kneeling_cannot_walk_to_cover():
    """Kneeling unit with 6 TU wanting cover 1 tile away emits STAY, keeps TU, and post_step marks unit_done."""
    ter = np.zeros((20, 20), dtype=np.uint8)
    ter[9, 6] = TILE_FULL_WALL
    ter[10, 6] = TILE_FULL_WALL
    env, params, st, step_jit, _, plan_jit = _make_custom_v4(
        20, 20, 2, ter,
        [
            {"pos": (10, 5), "tu": 6, "max_tu": 60, "kneel": True, "facing": 0, "he": 0, "ammo": 12},
            {"pos": (15, 2), "tu": 0, "max_tu": 60, "kneel": False, "facing": 2, "he": 0},
        ],
        [{"pos": (10, 14), "facing": 6}],
    )
    mem = st.core_ai_mem.replace(allowed_attack=st.core_ai_mem.allowed_attack.at[0, 0].set(False))
    act, m_out, u_done = plan_jit(st, mem, jnp.int8(0))
    assert int(act) == env.cpp_stay_slot
    assert bool(u_done) is False and bool(m_out.plan_end_after) is True
    _, st_after, _, _, _ = step_jit(jax.random.PRNGKey(2), st.replace(core_ai_mem=m_out), act)
    assert int(st_after.unit_tu[0]) == 6
    assert bool(st_after.core_ai_mem.unit_done[0, 0]) is True


def test_throw_tile_step_override_and_legality():
    """env.step(throw_tile=...) throws the HE-slot grenade at the tile; illegal tiles are rejected (-> end turn);
    without throw_tile the same action throws at the slot's enemy."""
    ter = np.zeros((20, 20), dtype=np.uint8)
    ter[10, 13] = TILE_FULL_WALL
    env, params, st, step_jit, _, _ = _make_custom_v4(
        20, 20, 2, ter,
        [{"pos": (10, 5), "tu": 60, "max_tu": 60, "facing": 2, "he": 2}],
        [{"pos": (10, 12), "hp": 60, "facing": 6}],
    )
    n, w = 2, 20
    he0 = 11 + 3 * n  # unit 0 throws at enemy slot 0
    # tile (10, 11) next to the enemy: thrown, grenade spent, enemy hurt
    _, st1, _, _, _ = step_jit(jax.random.PRNGKey(7), st, jnp.int32(he0), jnp.int32(10 * w + 11))
    assert int(st1.unit_he_grenades[0]) == 1 and int(st1.stats.he_grenades_thrown[0]) == 1
    assert int(st1.unit_tu[0]) < 60 and int(st1.active_team) == 0
    if st1.core_gren_fuse is not None:
        # fuse-0 port (core_cpp_rules): the primed grenade lands and waits for endTurn (BattlescapeGame.cpp:585-641)
        assert int(st1.unit_hp[2]) == 60 and int(jnp.sum(st1.core_gren_fuse == 0)) == 1
        _, st1, _, _, _ = step_jit(jax.random.PRNGKey(8), st1, jnp.int32(env.end_turn_action))
        assert int(jnp.sum(st1.core_gren_fuse == 0)) == 0
    assert int(st1.unit_hp[2]) < 60
    # the wall tile (10, 13) and an off-map index are illegal: the step falls back to END_TURN, nothing thrown
    for bad in (10 * w + 13, 20 * 20 + 5):
        _, stb, _, _, _ = step_jit(jax.random.PRNGKey(7), st, jnp.int32(he0), jnp.int32(bad))
        if bad >= 400:  # out of range index = no override: plain throw at the enemy
            assert int(stb.stats.he_grenades_thrown[0]) == 1
        else:
            assert int(stb.stats.he_grenades_thrown[0]) == 0 and int(stb.active_team) == 1
    # throw_tile = -1 and no argument are the same plain throw at the enemy
    _, sa, _, _, _ = step_jit(jax.random.PRNGKey(7), st, jnp.int32(he0), jnp.int32(-1))
    _, sb, _, _, _ = step_jit(jax.random.PRNGKey(7), st, jnp.int32(he0))
    assert all(bool(jnp.array_equal(x, y)) for x, y in zip(jax.tree_util.tree_leaves(sa), jax.tree_util.tree_leaves(sb)))


def test_brutal_grenade_action_tile_throw_and_tie_order():
    """brutalGrenadeAction throws at an off-enemy tile when the direct throw is blocked; ties go to the first (x, y)."""
    ter = np.zeros((20, 20), dtype=np.uint8)
    ter[10, 9] = TILE_FULL_WALL
    env, params, st, step_jit, _, plan_jit = _make_custom_v4(
        20, 20, 2, ter,
        [
            {"pos": (10, 5), "tu": 60, "max_tu": 60, "facing": 2, "he": 1, "ammo": 12},
            {"pos": (10, 18), "tu": 0, "max_tu": 60, "facing": 6, "he": 0},
        ],
        [{"pos": (10, 13), "facing": 6}],
    )
    st = st.replace(core_spotted_turn=st.core_spotted_turn.at[1].set(jnp.uint32(1 << 2)))
    mem = st.core_ai_mem.replace(turns_since_seen=st.core_ai_mem.turns_since_seen.at[0, 0].set(jnp.int16(0)))
    act, m_out, u_done = plan_jit(st, mem, jnp.int8(0))
    assert bool(u_done) is False
    n, w = 2, 20
    assert int(act) % env.actions_per_unit == 11 + 3 * n + 0, int(act)  # enemy 0's HE slot
    tile = int(m_out.plan_throw_tile)
    # (8, 13) and (12, 13) tie; C++ scans x then y ascending, so y = 8 wins
    assert (tile // w, tile % w) == (8, 13)
    # executing it through the Brutal-only path lands the throw at that tile
    _, st1, _, _, _ = step_jit(jax.random.PRNGKey(3), st.replace(core_ai_mem=m_out), act, jnp.int32(tile))
    assert int(st1.stats.he_grenades_thrown[0]) == 1
