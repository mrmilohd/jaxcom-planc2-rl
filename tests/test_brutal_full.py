"""Hand-built behavioral scenario tests for `jaxcom/core_brutal_full.py` (Xilmi `brutalThink`).

Every test builds a deterministic tactical geometry whose expected behavior follows directly
from `Xilmi_OpenXcom/src/Battlescape/AIModule.cpp` (`trainspeed/BRUTAL_SPEC.md`):
  1. Good cover 6 tiles away (beyond the old 7x7 / radius-3 window!).
  2. Firing spot around a corner (unit steps out around a wall to gain LOF and shoot).
  3. Enemy that just left sight (unit tracks last-seen tile and re-guesses after checking it).
  4. Shoot and then retreat (peek-fire-retreat with TU reservation).
  5. Low TU (dismisses exposed attack when lacking TU to shoot+retreat, or takes cover instead).
  6. Strict Fog-of-War legality (moving/mutating an unseen enemy produces bit-identical actions & mem).
  7. Unit ordering (unit with more reachable tiles activates before a boxed-in unit).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.core_brutal_full import full_brutal_action, init_mem
from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_tables import (
    precompute_core_los_bits,
    precompute_core_tile_tables,
    team_vis_bits_from_units,
    unit_fov_bits,
)
from jaxcom.state import TILE_FULL_WALL, TILE_OPEN


def _build_scenario(
    h: int,
    w: int,
    terrain_np: np.ndarray,
    t0_pos: list[tuple[int, int]],
    t1_pos: list[tuple[int, int]],
    *,
    t0_facing: list[int] | None = None,
    t1_facing: list[int] | None = None,
    t0_tu: list[int] | None = None,
    t1_tu: list[int] | None = None,
    t0_max_tu: int = 60,
    t1_max_tu: int = 60,
    t0_hp: int = 40,
    t1_hp: int = 40,
):
    """Build a consistent Core v4 `core_brutal_full` (env, params, state) from a custom map."""
    n = max(len(t0_pos), len(t1_pos))
    env, params = make_core_env_params(
        "core_v4_brutal_full",
        height=h,
        width=w,
        units_per_team=n,
        apply_difficulty_stats=False,
        # scenario geometry was tuned on the pre-approx hit formula; core_acc_v4 (730e8dc) shifts the
        # attack-vs-cover scores so these hand-built maps would test accuracy, not the search
        core_acc_v4=False,
    )
    _, st = env.reset(jax.random.PRNGKey(0), params)

    terrain = jnp.asarray(terrain_np, dtype=jnp.uint8)
    los_bits = precompute_core_los_bits(terrain)
    tile_info, walk_adj, static_sc = precompute_core_tile_tables(terrain, None, False, los_bits)

    unit_pos = np.zeros((2 * n, 2), dtype=np.int32)
    unit_alive = np.zeros((2 * n,), dtype=bool)
    unit_facing = np.full((2 * n,), 2, dtype=np.int32)
    unit_tu = np.full((2 * n,), t0_max_tu, dtype=np.int32)
    unit_max_tu = np.full((2 * n,), t0_max_tu, dtype=np.int32)
    unit_hp = np.full((2 * n,), t0_hp, dtype=np.int32)
    unit_grid = np.full((h, w), -1, dtype=np.int8)

    for i, (y, x) in enumerate(t0_pos):
        unit_pos[i] = (y, x)
        unit_alive[i] = True
        unit_facing[i] = t0_facing[i] if t0_facing is not None else 2
        unit_tu[i] = t0_tu[i] if t0_tu is not None else t0_max_tu
        unit_max_tu[i] = t0_max_tu
        unit_hp[i] = t0_hp
        unit_grid[y, x] = i

    for i, (y, x) in enumerate(t1_pos):
        uid = n + i
        unit_pos[uid] = (y, x)
        unit_alive[uid] = True
        unit_facing[uid] = t1_facing[i] if t1_facing is not None else 6
        unit_tu[uid] = t1_tu[i] if t1_tu is not None else t1_max_tu
        unit_max_tu[uid] = t1_max_tu
        unit_hp[uid] = t1_hp
        unit_grid[y, x] = uid

    st = st.replace(
        terrain=terrain,
        core_los_bits=los_bits,
        core_walk_adj=walk_adj,
        core_tile_info=tile_info,
        unit_pos=jnp.asarray(unit_pos),
        unit_alive=jnp.asarray(unit_alive),
        unit_facing=jnp.asarray(unit_facing),
        unit_tu=jnp.asarray(unit_tu),
        unit_max_tu=jnp.asarray(unit_max_tu),
        unit_hp=jnp.asarray(unit_hp),
        unit_max_hp=jnp.asarray(unit_hp),
        unit_grid=jnp.asarray(unit_grid),
        unit_kneeling=jnp.zeros((2 * n,), dtype=jnp.bool_),
        unit_he_grenades=jnp.zeros((2 * n,), dtype=jnp.int32),
        unit_ammo=jnp.full((2 * n,), 12, dtype=jnp.int32),
        active_team=jnp.int32(0),
        turn_count=jnp.int32(0),
    )
    # Recompute exact Core visibility bitsets (unit + team)
    u_flats = st.unit_pos[:, 0] * jnp.int32(w) + st.unit_pos[:, 1]
    u_vis_bits = unit_fov_bits(los_bits, u_flats, st.unit_facing, st.unit_alive, h, w, st.core_lit_bits, False)
    vis_bits = team_vis_bits_from_units(u_vis_bits, st.unit_team, st.unit_alive)
    st = st.replace(
        core_static_score=static_sc,
        core_unit_vis_bits=u_vis_bits,
        core_vis_bits=vis_bits,
        core_explored_bits=vis_bits,
    )
    # Re-init BrutalMem for this exact scenario
    st = st.replace(core_ai_mem=init_mem(env, params, st))
    return env, params, st


def _run_team0_turn(env, params, st, max_steps: int = 30):
    """Execute team 0's turn with `full_brutal_action`, returning (final_state, actions, positions)."""
    key = jax.random.PRNGKey(42)
    step_jit = jax.jit(lambda k, s: (
        lambda a: (a, env.step(k, s, a, params)[1])
    )(full_brutal_action(env, s, params)))
    actions = []
    positions = [tuple(int(v) for v in st.unit_pos[0])]
    for _ in range(max_steps):
        if int(st.active_team) != 0 or bool(st.done):
            break
        key, k1 = jax.random.split(key)
        act, st = step_jit(k1, st)
        actions.append(int(act))
        positions.append(tuple(int(v) for v in st.unit_pos[0]))
    return st, actions, positions


def test_good_cover_6_tiles_away():
    """Scenario 1: Unit exposed in open with solid cover (wall) 6 tiles away (beyond old 7x7 window).

    Unit has Shotgun (max_range=8) vs enemy 13 tiles away with 28 TU: cannot close into firing range
    with TU left to shoot (3 tiles -> dist 10 > 8), so it must walk 6 tiles north (24 TU) to
    `greatCover` behind the vertical wall at x=8, y=2..6.
    """
    h, w = 20, 20
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    # Vertical wall at x=8, y=2..6: tile (4, 6) is 6 tiles north of (10, 6) (cost 24 TU <= 28 TU)
    # and completely hidden from enemy at (10, 19) (and all tiles reachable by enemy with 12 TU).
    terr[2:7, 8] = TILE_FULL_WALL
    terr[2, 5:9] = TILE_FULL_WALL
    env, params, st = _build_scenario(
        h, w, terr,
        t0_pos=[(10, 6)],
        t1_pos=[(10, 19)],
        t0_facing=[2],
        t1_facing=[6],
        t0_tu=[28],
        t1_tu=[12],
        t0_max_tu=60,
        t1_max_tu=12,
    )
    # Make unit 0 a Shotgun (weapon_id=2, max_range=8) so it cannot attack from 13 tiles away and must take cover
    st = st.replace(unit_weapon_id=st.unit_weapon_id.at[0].set(2))
    st_end, acts, pos_hist = _run_team0_turn(env, params, st, max_steps=20)
    final_y, final_x = int(st_end.unit_pos[0, 0]), int(st_end.unit_pos[0, 1])

    # Xilmi AIModule.cpp 3986-3987 + 4106-4110: greatCoverScore = 100 / (myMaxTU + tuDistFromTarget) for
    # tiles with discoverThreat == 0, so the hidden tile NEAREST the enemy wins. With the enemy's real 12 TU
    # (3 tiles of reach) that is (6,7), behind the south end of the wall at x=8.
    assert (final_y, final_x) == (6, 7), f"Expected greatCover tile (6,7), got {(final_y, final_x)}, hist={pos_hist}"
    e_flat = 10 * w + 19
    my_flat = final_y * w + final_x
    los_word = int(st.core_los_bits[my_flat, e_flat >> 5])
    has_los = bool((los_word >> (e_flat & 31)) & 1)
    assert not has_los, f"Expected unit at {(final_y, final_x)} to break LOS to enemy (10, 19)"


def test_firing_spot_around_corner():
    """Scenario 2: Unit behind a wall corner with an enemy visible to an ally around the corner.

    C++ `brutalThink` (`AIModule.cpp:3969-3988, 4408-4412`) finds `bestAttackPosition` around
    the corner with enough TU left to fire, walks there, and fires!
    """
    h, w = 20, 20
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    # Vertical wall at x=8, y=4..12; corner is at y=3, x=8 (open!)
    terr[4:13, 8] = TILE_FULL_WALL
    # Unit 0 behind wall at (6, 6) (no LOS to enemy at (6, 13))
    # Ally 1 at (2, 10) spotting enemy at (6, 13) so enemy is visible to team 0 (no FoW cheat!)
    env, params, st = _build_scenario(
        h, w, terr,
        t0_pos=[(6, 6), (2, 10)],
        t1_pos=[(6, 13)],
        t0_facing=[2, 4],
        t1_facing=[6],
        t0_tu=[60, 0],  # Ally 1 has 0 TU (pure spotter), Unit 0 has 60 TU
        t1_tu=[40],
        t0_max_tu=60,
        t1_max_tu=60,
    )
    st_end, acts, pos_hist = _run_team0_turn(env, params, st, max_steps=25)
    k = env.actions_per_unit
    n = env.units_per_team
    # Check that Unit 0 moved around the corner (y <= 4) AND fired at least one shot (action in [11, 11+3N))
    shot_acts = [a for a in acts if (a // k) == 0 and 11 <= (a % k) < 11 + 3 * n]
    assert len(shot_acts) >= 1, f"Expected unit 0 to walk around corner and fire, acts={acts}, pos_hist={pos_hist}"
    assert any(y <= 4 for y, x in pos_hist), f"Expected unit 0 to round corner (y<=4), pos_hist={pos_hist}"


def test_enemy_that_just_left_sight():
    """Scenario 3: Enemy is seen on turn 0, then moves out of sight behind a wall.

    `BrutalMem` must:
      1. Record the enemy's last-seen tile when visible.
      2. Keep tracking that tile when the enemy leaves sight (without cheating to its new hidden position).
      3. Advance toward the last-seen tile and re-guess (`getNewTileIDToLookForEnemy`) if the tile is
         checked this turn and found empty.
    """
    h, w = 20, 20
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    terr[8:13, 14] = TILE_FULL_WALL  # wall enemy can hide behind
    env, params, st = _build_scenario(
        h, w, terr,
        t0_pos=[(10, 6)],
        t1_pos=[(10, 12)],  # initially visible to unit 0 at (10, 6)
        t0_facing=[2],
        t1_facing=[6],
        t0_tu=[60],
        t1_tu=[60],
    )
    # Verify turn-0 tracking recorded (10, 12)
    expected_ls = 10 * w + 12
    assert int(st.core_ai_mem.last_seen_flat[0, 0]) == expected_ls

    # Now enemy moves behind the wall to (10, 16) (out of sight of unit 0 at (10, 6)!)
    st2 = st.replace(
        unit_pos=st.unit_pos.at[1].set(jnp.array([10, 16], dtype=jnp.int32)),
        unit_grid=st.unit_grid.at[10, 12].set(jnp.int8(-1)).at[10, 16].set(jnp.int8(1)),
        turn_count=jnp.int32(1),
    )
    # Unit 0 is still looking at (10, 12), which IS visible and now EMPTY!
    # When post_step / tracking runs, it must NOT jump to (10, 16) via cheating,
    # and because (10, 12) is currently visible & empty, it must re-guess a nearby unexplored tile!
    from jaxcom.core_brutal_full import _update_tracking
    mem_after = _update_tracking(env, st2, params, st2.core_ai_mem, jnp.int32(0), jnp.bool_(True))
    new_guess = int(mem_after.last_seen_flat[0, 0])
    assert new_guess != expected_ls, "Expected re-guess after checking empty last-seen tile (10, 12)"
    assert new_guess >= 0, "Expected valid Fog-legal re-guess tile"
    # Verify NO Fog leak: moving the hidden enemy from (10, 16) to (10, 18) gives the EXACT SAME guess!
    st2_alt = st2.replace(
        unit_pos=st2.unit_pos.at[1].set(jnp.array([10, 18], dtype=jnp.int32)),
        unit_grid=st2.unit_grid.at[10, 16].set(jnp.int8(-1)).at[10, 18].set(jnp.int8(1)),
    )
    mem_alt = _update_tracking(env, st2_alt, params, st2_alt.core_ai_mem, jnp.int32(0), jnp.bool_(True))
    assert int(mem_alt.last_seen_flat[0, 0]) == new_guess, "FoW leak detected in enemy re-guess!"


def test_shoot_and_then_retreat():
    """Scenario 4: Peek, fire, and retreat to cover (`AIModule.cpp:3985-3986, 4328-4349, 4651-4663`).

    Unit starts 1 step behind a wall corner with enough TU to:
      step out (4 TU) + fire snap shot (15 TU) + step back behind wall (4 TU) = 23 TU,
    with total TU = 32 (enough for 1 shot + retreat, NOT enough for 2 shots + retreat).
    Expected: unit steps out, fires ONCE, and retreats back behind the wall so it ends out of LOS!
    """
    h, w = 20, 20
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    terr[6:14, 8] = TILE_FULL_WALL  # vertical wall; corner at (5, 8)
    # Unit 0 at (6, 7) (hidden behind wall), stepping north to (5, 7) gives clear LOS to enemy at (5, 13)!
    # Ally 1 at (2, 10) spots enemy at (5, 13) with 0 TU.
    env, params, st = _build_scenario(
        h, w, terr,
        t0_pos=[(6, 7), (2, 10)],
        t1_pos=[(5, 13)],
        t0_facing=[0, 4],
        t1_facing=[6],
        t0_tu=[32, 0],  # 32 TU: step out (4) -> 28 TU -> snap shot (15) -> 13 TU (< 15+4 so stops shooting!) -> step back (4) -> 9 TU!
        t1_tu=[40],
        t0_max_tu=60,
        t1_max_tu=60,
    )
    st_end, acts, pos_hist = _run_team0_turn(env, params, st, max_steps=20)
    k = env.actions_per_unit
    n = env.units_per_team
    shot_acts = [a for a in acts if (a // k) == 0 and 11 <= (a % k) < 11 + 3 * n]
    final_y, final_x = int(st_end.unit_pos[0, 0]), int(st_end.unit_pos[0, 1])

    assert len(shot_acts) >= 1, f"Expected unit 0 to peek and shoot, acts={acts}, pos_hist={pos_hist}"
    # Check unit retreated back out of LOS to enemy (5, 13) (unless enemy died on the shot!)
    if bool(st_end.unit_alive[n]):
        e_flat = 5 * w + 13
        my_flat = final_y * w + final_x
        los_word = int(st.core_los_bits[my_flat, e_flat >> 5])
        has_los = bool((los_word >> (e_flat & 31)) & 1)
        assert not has_los, f"Expected unit to retreat out of LOS after shooting, ended at {(final_y, final_x)}, pos_hist={pos_hist}"


def test_low_tu_dismisses_exposed_attack_and_takes_cover():
    """Scenario 5: Low TU (`AIModule.cpp:4338-4343`).

    Unit starts behind wall at (6, 7) with only 20 TU:
      - Peeking out to (5, 7) costs 4 TU (leaves 16 TU), snap shot costs 15 TU (leaves 1 TU),
      - NOT enough TU to retreat (needs 4 + 15 + 4 = 23 TU > 20 TU),
      - AND current tile (6, 7) is `greatCover` (discoverThreat == 0)!
    C++ `brutalThink` (`AIModule.cpp:4338-4343`) MUST dismiss the attack and stay in cover!
    """
    h, w = 20, 20
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    terr[6:14, 8] = TILE_FULL_WALL
    # Give enemy low max_tu=16 so (6, 7) behind wall has discoverThreat == 0 (greatCover!)
    env, params, st = _build_scenario(
        h, w, terr,
        t0_pos=[(6, 7), (2, 10)],
        t1_pos=[(5, 15)],
        t0_facing=[0, 4],
        t1_facing=[6],
        t0_tu=[20, 0],  # 20 TU < 4 (peek) + 15 (snap) + 4 (hide) = 23 TU!
        t1_tu=[16],
        t0_max_tu=60,
        t1_max_tu=16,
    )
    st_end, acts, pos_hist = _run_team0_turn(env, params, st, max_steps=15)
    k = env.actions_per_unit
    n = env.units_per_team
    shot_acts = [a for a in acts if (a // k) == 0 and 11 <= (a % k) < 11 + 3 * n]
    final_y, final_x = int(st_end.unit_pos[0, 0]), int(st_end.unit_pos[0, 1])
    e_flat = 5 * w + 15
    my_flat = final_y * w + final_x
    has_los = bool((int(st.core_los_bits[my_flat, e_flat >> 5]) >> (e_flat & 31)) & 1)

    assert len(shot_acts) == 0, f"Expected low-TU unit to dismiss exposed peek-shot, got shots={shot_acts}, pos_hist={pos_hist}"
    assert not has_los, f"Expected low-TU unit to stay in cover out of LOS, ended at {(final_y, final_x)}"


def test_fow_zero_leak():
    """Scenario 6: Strict Fog-of-War legality — moving/mutating an unseen enemy changes NOTHING."""
    h, w = 20, 20
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    terr[:, 10] = TILE_FULL_WALL  # complete dividing wall -> enemy is unseen
    terr[2, 10] = TILE_OPEN       # small doorway far north
    env, params, st1 = _build_scenario(
        h, w, terr,
        t0_pos=[(15, 4), (16, 4)],
        t1_pos=[(15, 15), (16, 15)],
        t0_facing=[2, 2],
        t1_facing=[6, 6],
    )
    # Move unseen enemies to completely different unseen positions & change their HP/TU
    env2, params2, st2 = _build_scenario(
        h, w, terr,
        t0_pos=[(15, 4), (16, 4)],
        t1_pos=[(12, 18), (18, 12)],
        t0_facing=[2, 2],
        t1_facing=[4, 0],
        t1_tu=[10, 5],
        t1_hp=10,
    )
    act1 = int(full_brutal_action(env, st1, params))
    act2 = int(full_brutal_action(env2, st2, params2))
    assert act1 == act2, f"FoW leak: action differed ({act1} vs {act2}) when only unseen enemies changed!"


def test_unit_order_more_reachable_moves_first():
    """Scenario 7: Unit ordering (`AIModule.cpp:3290-3303`).

    Unit 0 is in a small 2-tile alcove (very few reachable tiles), while Unit 1 is in open space
    (many reachable tiles). Unit 1 must activate before Unit 0!
    """
    h, w = 16, 16
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    # Box in unit 0 at (2, 2) with walls leaving only 2 reachable tiles
    terr[1, 1:5] = TILE_FULL_WALL
    terr[3, 1:5] = TILE_FULL_WALL
    terr[2, 1] = TILE_FULL_WALL
    terr[2, 4] = TILE_FULL_WALL
    env, params, st = _build_scenario(
        h, w, terr,
        t0_pos=[(2, 2), (10, 4)],
        t1_pos=[(10, 14)],
        t0_facing=[2, 2],
        t1_facing=[6],
        t0_tu=[60, 60],
    )
    act = int(full_brutal_action(env, st, params))
    chosen_u = act // env.actions_per_unit
    assert chosen_u == 1, f"Expected open-space unit 1 (more reachable tiles) to move first, got unit {chosen_u} (act={act})"


def test_indirect_peek_only_on_path_to_target():
    """Bug 1 (AIModule.cpp:3738, 4010-4029): an indirect peek (peekPreserve) tile must be my own tile or lie on
    getPositionsOnPathTo(targetPosition). With no contact, the unit's turn must never end farther (in TU) from the
    guessed enemy than it started: it never peeks sideways and comes back."""
    from jaxcom.core_brutal_full import _tu_reach_map
    h, w = 20, 20
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    terr[3:17, 10] = TILE_FULL_WALL  # long wall: the enemy is unseen behind it
    terr[6, 4:9] = TILE_FULL_WALL    # side pocket offering sideways peek tiles
    terr[13, 4:9] = TILE_FULL_WALL
    env, params, st = _build_scenario(h, w, terr, t0_pos=[(10, 5)], t1_pos=[(10, 15)], t0_facing=[2], t1_facing=[6])
    m = st.core_ai_mem  # team 0 last saw the enemy at (10, 15) one turn ago: targetPosition = (10, 15)
    st = st.replace(core_ai_mem=m.replace(last_seen_flat=m.last_seen_flat.at[0, 0].set(10 * w + 15),
                                          turns_since_seen=m.turns_since_seen.at[0, 0].set(1)))
    tgt = jnp.array([10, 15], dtype=jnp.int32)
    dist_m, _, _ = _tu_reach_map(tgt, jnp.int32(0), jnp.bool_(False), st.core_walk_adj, st.terrain, st.unit_grid,
                                 iters=h * w, ignore_units=True, free_walk_turn=True, kneel_standup=False,
                                 need_parent=False)
    d0 = int(dist_m[10, 5])
    _, acts, pos_hist = _run_team0_turn(env, params, st, max_steps=30)
    y, x = pos_hist[-1]
    assert int(dist_m[y, x]) <= d0, f"unit ended farther from target: {pos_hist}"


def test_no_throw_through_wall():
    """Bug 3 (AIModule.cpp:5354-5362 validateArcingShot): never choose a throw whose arc the env stops at a wall
    (clamp_throw_to_wall, applied by resolve_core_he_grenade), even when the enemy is in LOS."""
    from jaxcom.mechanics.explosives import clamp_throw_to_wall
    h, w = 20, 20
    # Found by scanning single-wall maps: LOS (core_los_bits) from (10,10) to (7,11) is clear, but the throw arc
    # (clamp_throw_to_wall) hits the wall at (8,10) and lands at (9,10), next to the thrower.
    terr = np.full((h, w), TILE_OPEN, dtype=np.uint8)
    terr[8, 10] = TILE_FULL_WALL
    los = precompute_core_los_bits(jnp.asarray(terr))
    f_e = 7 * w + 11
    assert bool((int(los[10 * w + 10, f_e >> 5]) >> (f_e & 31)) & 1)
    land = clamp_throw_to_wall(jnp.asarray(terr), jnp.array([10, 10]), jnp.array([7, 11]))
    assert tuple(int(v) for v in land) != (7, 11)
    found = (terr, (7, 11))
    terr, epos = found
    env, params, st = _build_scenario(h, w, terr, t0_pos=[(10, 10)], t1_pos=[epos], t1_hp=10)
    st = st.replace(unit_he_grenades=st.unit_he_grenades.at[0].set(3))
    from jaxcom.core_brutal_full import init_mem as _im
    st = st.replace(core_ai_mem=_im(env, params, st))
    k, n = env.actions_per_unit, env.units_per_team
    a = int(jax.jit(lambda s: full_brutal_action(env, s, params))(st))
    assert not ((a // k) == 0 and 11 + 3 * n <= (a % k) < 11 + 4 * n), f"threw through a wall: act={a} target={epos}"
