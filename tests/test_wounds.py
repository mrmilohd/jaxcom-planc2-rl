"""Unit, OpenXcom-oracle, FoW, and CPU smoke tests for JaxCom-Core v4 Fatal Wounds (`core_v4_wounds`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.core_config import make_core_env_params
from jaxcom.mechanics.core_wounds import (
    accuracy_wounds,
    apply_blast_wounds,
    apply_bullet_wounds,
    apply_turn_wounds,
    get_wounded_firing_accuracy,
)
from jaxcom.state import (
    BODYPART_HEAD,
    BODYPART_LEFTARM,
    BODYPART_LEFTLEG,
    BODYPART_RIGHTARM,
    BODYPART_RIGHTLEG,
    BODYPART_TORSO,
    SIDE_FRONT,
)


def _oxc_acc_mod(hp: int, max_hp: int, head_w: int, rarm_w: int, larm_w: int) -> int:
    """Pure-Python OpenXcom oracle (SupSuper_OpenXcom BattleUnit.cpp:1548-1571)."""
    w = head_w + rarm_w + larm_w
    return max(10, (25 * hp) // max(max_hp, 1) + 75 - 10 * w)


def _oxc_tu_after_leg_wounds(max_tu: int, rleg_w: int, lleg_w: int) -> int:
    """Pure-Python OpenXcom oracle (SupSuper_OpenXcom BattleUnit.cpp:3131-3133)."""
    pen = (max_tu * ((rleg_w + lleg_w) * 10)) // 100
    return max(0, max_tu - pen)


def test_default_flag_off_and_preset():
    env_h, p_hard = make_core_env_params("core_hard", height=20, width=20, units_per_team=4, map_gen="buildings")
    env_w, p_w = make_core_env_params("core_v4_wounds", height=20, width=20, units_per_team=4, map_gen="buildings")
    assert p_hard.core_wounds is False
    assert p_w.core_wounds is True

    obs_h, st_h = env_h.reset(jax.random.PRNGKey(0), p_hard)
    obs_w, st_w = env_w.reset(jax.random.PRNGKey(0), p_w)
    assert st_h.unit_body_wounds is None
    assert obs_h["entities"].shape == (8, 20)
    assert st_w.unit_body_wounds is not None and st_w.unit_body_wounds.shape == (8, 6)
    assert obs_w["entities"].shape == (8, 21)


def test_bullet_wound_infliction_oracle():
    env, params = make_core_env_params("core_v4_wounds", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(1), params)

    # Zero damage or miss -> 0 wounds
    st0 = apply_bullet_wounds(state, params, jnp.int32(4), jnp.int32(SIDE_FRONT), jnp.int32(0), jnp.bool_(True))
    assert int(st0.unit_wounds[4]) == 0
    st_miss = apply_bullet_wounds(state, params, jnp.int32(4), jnp.int32(SIDE_FRONT), jnp.int32(20), jnp.bool_(False))
    assert int(st_miss.unit_wounds[4]) == 0

    # Penetrating hit with net_dmg=15 (>10) MUST inflict 1..3 wounds and drop morale by -new_bp_w
    st1 = apply_bullet_wounds(state, params, jnp.int32(4), jnp.int32(SIDE_FRONT), jnp.int32(15), jnp.bool_(True))
    w_inf = int(st1.unit_wounds[4])
    assert 1 <= w_inf <= 3
    assert int(jnp.sum(st1.unit_body_wounds[4])) == w_inf
    assert int(st1.unit_morale[4]) == int(state.unit_morale[4]) - w_inf

    # Monte Carlo check for net_dmg=5: P(RNG(0,10) < 5) = 5/11 ~= 0.4545
    hits = 0
    n_trials = 400
    cur = state
    for i in range(n_trials):
        cur = cur.replace(rng=jax.random.PRNGKey(1000 + i), unit_wounds=jnp.zeros_like(state.unit_wounds), unit_body_wounds=jnp.zeros_like(state.unit_body_wounds))
        out = apply_bullet_wounds(cur, params, jnp.int32(4), jnp.int32(SIDE_FRONT), jnp.int32(5), jnp.bool_(True))
        if int(out.unit_wounds[4]) > 0:
            hits += 1
    rate = hits / n_trials
    assert 0.35 <= rate <= 0.56, f"Expected wound rate ~5/11=0.455, got {rate:.3f}"


def test_blast_wound_infliction_torso():
    env, params = make_core_env_params("core_v4_wounds", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(2), params)
    net_dmg = jnp.array([0, 15, 0, 0, 12, 0, 0, 0], dtype=jnp.int32)
    in_b = net_dmg > 0
    st_b = apply_blast_wounds(state, params, net_dmg, in_b)
    for u in (1, 4):
        w_u = int(st_b.unit_wounds[u])
        assert 1 <= w_u <= 3
        assert int(st_b.unit_body_wounds[u, BODYPART_TORSO]) == w_u
    assert int(st_b.unit_wounds[0]) == 0


def test_turn_bleeding_and_leg_tu_penalty_oracle():
    env, params = make_core_env_params("core_v4_wounds", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(3), params)

    # Setup Team 0:
    # u=0: 2 leg wounds (RLEG=1, LLEG=1), hp=30 -> bleeds 2 HP to 28, TU reduced by 20%
    # u=1: 5 torso wounds, hp=3 -> bleeds 5 HP to 0 -> DIES (alive=False, tu=0, cleared from grid)
    # u=2: unconscious with 2 torso wounds, hp=10 -> bleeds 2 HP to 8 (BattleUnit.cpp:1686)
    # u=3: 0 wounds -> untouched
    bw = jnp.zeros((8, 6), dtype=jnp.int32)
    bw = bw.at[0, BODYPART_RIGHTLEG].set(1).at[0, BODYPART_LEFTLEG].set(1)
    bw = bw.at[1, BODYPART_TORSO].set(5)
    bw = bw.at[2, BODYPART_TORSO].set(2)
    w_tot = jnp.sum(bw, axis=-1)
    hp = state.unit_hp.at[0].set(30).at[1].set(3).at[2].set(10)
    unc = state.unit_unconscious.at[2].set(True)
    alive = state.unit_alive.at[2].set(False)
    st = state.replace(
        unit_body_wounds=bw,
        unit_wounds=w_tot,
        unit_hp=hp,
        unit_tu=state.unit_max_tu,
        unit_unconscious=unc,
        unit_alive=alive,
    )

    st_t = apply_turn_wounds(st, params, jnp.int32(0))
    # u=0
    assert int(st_t.unit_hp[0]) == 28
    assert bool(st_t.unit_alive[0]) is True
    assert int(st_t.unit_tu[0]) == _oxc_tu_after_leg_wounds(int(st.unit_max_tu[0]), 1, 1)
    # u=1 bled out
    assert int(st_t.unit_hp[1]) == 0
    assert bool(st_t.unit_alive[1]) is False
    assert int(st_t.unit_tu[1]) == 0
    p1 = st.unit_pos[1]
    assert int(st_t.unit_grid[p1[0], p1[1]]) == -1
    # u=2 unconscious bled
    assert int(st_t.unit_hp[2]) == 8
    assert bool(st_t.unit_unconscious[2]) is True
    # u=3 untouched
    assert int(st_t.unit_hp[3]) == int(st.unit_hp[3])
    assert int(st_t.unit_tu[3]) == int(st.unit_max_tu[3])


def test_head_arm_accuracy_penalty_oracle():
    env, params = make_core_env_params("core_v4_wounds", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(4), params)

    # Torso & leg wounds must NOT affect firing accuracy (BattleUnit.cpp:1548-1571)
    bw_tl = jnp.zeros((8, 6), dtype=jnp.int32).at[0, BODYPART_TORSO].set(3).at[0, BODYPART_LEFTLEG].set(2)
    st_tl = state.replace(unit_body_wounds=bw_tl, unit_wounds=jnp.sum(bw_tl, axis=-1))
    assert int(accuracy_wounds(st_tl, jnp.int32(0))) == 0
    acc_base = int(get_wounded_firing_accuracy(state, jnp.int32(0), jnp.int32(60)))
    assert int(get_wounded_firing_accuracy(st_tl, jnp.int32(0), jnp.int32(60))) == acc_base

    # HEAD=1, RARM=1, LARM=1 -> 3 accuracy wounds -> -30% modifier
    bw_ha = jnp.zeros((8, 6), dtype=jnp.int32).at[0, BODYPART_HEAD].set(1).at[0, BODYPART_RIGHTARM].set(1).at[0, BODYPART_LEFTARM].set(1)
    st_ha = state.replace(unit_body_wounds=bw_ha, unit_wounds=jnp.sum(bw_ha, axis=-1))
    assert int(accuracy_wounds(st_ha, jnp.int32(0))) == 3
    acc_w = int(get_wounded_firing_accuracy(st_ha, jnp.int32(0), jnp.int32(60)))
    assert acc_w < acc_base


def test_obs_fow_and_cpu_smoke():
    env, params = make_core_env_params("core_v4_wounds", height=20, width=20, units_per_team=4, map_gen="buildings")
    _, state = env.reset(jax.random.PRNGKey(5), params)
    # Give enemy unit 4 wounds, verify hidden enemy has 0 obs
    st = state.replace(
        visible=jnp.zeros_like(state.visible),
        unit_wounds=state.unit_wounds.at[4].set(3),
    )
    obs = env.get_obs(st, params)
    assert float(jnp.max(jnp.abs(obs["entities"][4:]))) == 0.0

    # CPU smoke rollout B=4, 40 steps
    B = 4
    reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    obs, st = reset(jax.random.split(jax.random.PRNGKey(42), B), params)
    for t in range(40):
        ks = jax.random.split(jax.random.PRNGKey(200 + t), B)
        acts = jax.vmap(lambda k, m: jax.random.categorical(k, jnp.where(m, 0.0, -1e9)).astype(jnp.int32))(ks, obs["action_mask"])
        obs, st, rew, _, _ = step(ks, st, acts, params)
        assert not bool(jnp.any(jnp.isnan(rew)))
        assert bool(jnp.all(st.unit_wounds == jnp.sum(st.unit_body_wounds, axis=-1)))
        assert bool(jnp.all(st.unit_hp >= 0))
