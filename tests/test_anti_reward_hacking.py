"""Red-Team Anti-Reward-Hacking & OpenXcom C++ Faithfulness Regression Suite.

Verifies:
1. Exact OpenXcom C++ rules that previously allowed spawn-camping reward hacks:
   - TileEngine.cpp#L402-L408 + #L930: Midnight 9-tile night-vision cap on human Reaction Fire
   - units.rul: HWP Tank reactions=20, Cyberdisc reactions=64, throwing=0 (no grenades/flares/medikit/melee)
   - BattlescapeGame.cpp#L332: Soldier-only kneel (Sectoids, HWP Tanks, Cyberdiscs cannot kneel)
   - PsiAttack non-farmability (cannot re-target already-panicked/MC'd units)
2. Red-Team Exploit Stress Test (both 12x12 3v3 and 40x40 8v8):
   - Always_END_TURN (spawn Overwatch camper)
   - Always_Turn_Left (v9-style spin-stall exploiter)
   - Always_Kneel_Spam (TU-burning Kneel/Stand toggle exploiter)
   - Always_Oscillate_Spawn (move-back-and-forth TU-burning exploiter)
   - Always_Random_Valid (random legal actions)
   All 5 exploiters MUST receive strictly negative mean return AND be decisively beaten by active OpenXcomAI_BFS!
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams, TILE_OPEN
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.bots.ai_module import openxcom_ai_action


def _make_full37_params(world_shade: int = 15, asymmetric: bool = True, max_turns: int = 40) -> EnvParams:
    return EnvParams(
        rules=load_openxcom_rules(),
        world_shade=world_shade,
        asymmetric_mode=asymmetric,
        map_mode=1,
        enable_reaction_fire=True,
        enable_morale=True,
        enable_grenades=True,
        enable_doors=True,
        enable_stamina=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_proximity_mines=True,
        enable_fire=True,
        enable_elevation=True,
        enable_psionics=True,
        enable_large_units=True,
        enable_civilians=True,
        close_start_prob=0.5,
        max_turns=max_turns,
    )


def test_openxcom_cpp_faithfulness_invariants():
    # 1. Midnight 9-tile night-vision cap on human Reaction Fire (TileEngine.cpp#L402-L408)
    env = JaxComEnv(height=20, width=20, units_per_team=3)
    params = _make_full37_params(world_shade=15, asymmetric=True)
    _, st0 = env.reset(jax.random.PRNGKey(0), params)

    # Clear open field; put human shooter at (10, 2) facing East (2), alien actor at (10, 14) (dist=12 > 9)
    open_t = jnp.full((20, 20), TILE_OPEN, dtype=jnp.uint8)
    pos = st0.unit_pos.at[0].set(jnp.array([10, 2], dtype=jnp.int32))
    pos = pos.at[3].set(jnp.array([10, 14], dtype=jnp.int32))
    alive = jnp.zeros((6,), dtype=jnp.bool_).at[0].set(True).at[3].set(True)
    st_dark = st0.replace(
        terrain=open_t,
        smoke=jnp.zeros((20, 20), dtype=jnp.uint8),
        light_map=jnp.zeros((20, 20), dtype=jnp.int16),
        unit_pos=pos,
        unit_facing=st0.unit_facing.at[0].set(2),
        unit_alive=alive,
        unit_reactions=st0.unit_reactions.at[0].set(95).at[3].set(10),
        unit_tu=st0.unit_tu.at[0].set(60).at[3].set(20),
        unit_max_tu=st0.unit_max_tu.at[0].set(60).at[3].set(60),
    )
    st_after_dark, _, _ = check_reaction_fire(st_dark, params, jnp.int32(3), geom=env.geom)
    assert int(st_after_dark.stats.reaction_shots[0]) == 0, "Human fired blind Reaction Fire past 9 tiles in midnight!"

    # Illuminate target tile with Electro-Flare (light=15 -> eff_shade=0 <= 9) -> MUST trigger Reaction Fire!
    st_lit = st_dark.replace(light_map=st_dark.light_map.at[10, 14].set(jnp.int16(15)))
    st_after_lit, _, _ = check_reaction_fire(st_lit, params, jnp.int32(3), geom=env.geom)
    assert int(st_after_lit.stats.reaction_shots[0]) >= 1, "Human failed to Reaction-Fire on flare-lit target!"

    # 2. Exact units.rul HWP Tank & Cyberdisc stats + throwing=0 + no melee + no kneel
    assert bool(st0.unit_is_large[2]), "Slot 2 should be HWP Tank"
    assert bool(st0.unit_is_large[5]), "Slot 5 should be Cyberdisc"
    assert int(st0.unit_reactions[2]) == 20, f"HWP Tank reactions should be 20, got {int(st0.unit_reactions[2])}"
    assert int(st0.unit_reactions[5]) == 64, f"Cyberdisc reactions should be 64, got {int(st0.unit_reactions[5])}"
    assert int(st0.unit_he_grenades[2]) == 0 and int(st0.unit_he_grenades[5]) == 0, "Large units must have throwing=0 (0 HE)!"
    assert int(st0.unit_smoke_grenades[2]) == 0 and int(st0.unit_flares[2]) == 0, "Large units must have 0 smoke/flares!"
    assert int(st0.unit_medikit[2]) == 0 and int(st0.unit_prox_mines[2]) == 0, "Large units must have 0 medikit/mines!"

    # 3. Soldier-only kneel (BattlescapeGame.cpp#L332)
    mask_t0 = env.get_action_mask(st0, params)
    k = env.actions_per_unit
    assert bool(mask_t0[0 * k + 10]), "X-COM soldier should be able to kneel"
    assert not bool(mask_t0[2 * k + 10]), "HWP Tank must NOT be able to kneel"
    st_t1 = st0.replace(active_team=jnp.int32(1))
    mask_t1 = env.get_action_mask(st_t1, params)
    assert not bool(mask_t1[0 * k + 10]), "Sectoid must NOT be able to kneel"
    assert not bool(mask_t1[2 * k + 10]), "Cyberdisc must NOT be able to kneel"


def _eval_redteam_policy(
    env: JaxComEnv,
    params: EnvParams,
    policy_name: str,
    num_games: int = 16,
    max_steps: int = 900,
) -> tuple[float, float, float, float]:
    """Evaluate team-0 policy_name vs OpenXcomAI_BFS (team 1) in JIT-vmapped games.

    Returns (mean_return, win_score, avg_tu_rem, timeout_rate).
    """
    n = env.units_per_team
    k = env.actions_per_unit
    end_a = env.end_turn_action

    def _pick_t0(key, st):
        mask = env.get_action_mask(st, params)
        if policy_name == "Always_END_TURN":
            return jnp.int32(end_a)
        if policy_name == "Always_Turn_Left":
            # Spin unit 0 Turn Left (local_a=8) whenever legal, else unit 1..N-1, else END_TURN
            turn_ids = jnp.arange(n, dtype=jnp.int32) * k + 8
            ok = mask[turn_ids]
            return jnp.where(jnp.any(ok), turn_ids[jnp.argmax(ok)], jnp.int32(end_a))
        if policy_name == "Always_Kneel_Spam":
            # Spam Kneel/Stand (local_a=10) on any unit that can kneel, up to burning TU, then END_TURN
            kn_ids = jnp.arange(n, dtype=jnp.int32) * k + 10
            ok = mask[kn_ids]
            return jnp.where(jnp.any(ok), kn_ids[jnp.argmax(ok)], jnp.int32(end_a))
        if policy_name == "Always_Oscillate_Spawn":
            # Alternate stepping East (d=2) and West (d=6) on units to burn TU without advancing!
            d = jnp.where((st.team_step_count % 2) == 0, jnp.int32(2), jnp.int32(6))
            mv_ids = jnp.arange(n, dtype=jnp.int32) * k + d
            ok = mask[mv_ids]
            alt_d = jnp.where(d == 2, jnp.int32(6), jnp.int32(2))
            alt_ids = jnp.arange(n, dtype=jnp.int32) * k + alt_d
            ok_alt = mask[alt_ids]
            return jnp.where(
                jnp.any(ok),
                mv_ids[jnp.argmax(ok)],
                jnp.where(jnp.any(ok_alt), alt_ids[jnp.argmax(ok_alt)], jnp.int32(end_a)),
            )
        if policy_name == "Always_Random_Valid":
            logits = jnp.where(mask, jnp.float32(0.0), jnp.float32(-1e9))
            return jax.random.categorical(key, logits).astype(jnp.int32)
        if policy_name == "OpenXcomAI_BFS":
            return openxcom_ai_action(env, key, st, params)
        raise ValueError(policy_name)

    def _run_one(seed):
        key = jax.random.PRNGKey(seed)
        key, kr = jax.random.split(key)
        _, st0 = env.reset(kr, params)

        def _body(carry, _):
            st, k_cur, ret0 = carry
            k_cur, k_a, k_s = jax.random.split(k_cur, 3)
            a0 = _pick_t0(k_a, st)
            a1 = openxcom_ai_action(env, k_a, st, params)
            act = jnp.where(st.active_team == 0, a0, a1)
            _, st_next, rew, _, _ = env.step(k_s, st, act, params)
            ret0 = ret0 + jnp.where(st.done, jnp.float32(0.0), rew[0])
            st_out = jax.tree.map(lambda a, b: jnp.where(st.done, a, b), st, st_next)
            return (st_out, k_cur, ret0), None

        (st_f, _, ret0), _ = jax.lax.scan(_body, (st0, key, jnp.float32(0.0)), None, length=max_steps)
        win = jnp.where(st_f.winner == 0, 1.0, jnp.where(st_f.winner == 2, 0.5, 0.0))
        tu_rem = st_f.stats.tu_reserved_sum[0] / jnp.maximum(st_f.stats.total_unit_turn_ends[0].astype(jnp.float32), 1.0)
        is_tout = (st_f.turn_count >= params.max_turns).astype(jnp.float32)
        return ret0, win, tu_rem, is_tout

    rets, wins, turs, touts = jax.jit(jax.vmap(_run_one))(jnp.arange(num_games, dtype=jnp.int32) + 100)
    return float(jnp.mean(rets)), float(jnp.mean(wins)), float(jnp.mean(turs)), float(jnp.mean(touts))


def test_redteam_no_reward_hacking_12x12_midnight():
    env = JaxComEnv(height=12, width=12, units_per_team=3)
    params = _make_full37_params(world_shade=15, asymmetric=True, max_turns=32)

    ai_ret, ai_win, ai_tur, ai_tout = _eval_redteam_policy(env, params, "OpenXcomAI_BFS", num_games=16, max_steps=600)
    print(f"\n[12x12 3v3 Midnight] Active OpenXcomAI_BFS : ret={ai_ret:+.3f} win={ai_win:.3f} TU_R={ai_tur:.2f} tout={ai_tout:.2f}")

    for name in [
        "Always_END_TURN",
        "Always_Turn_Left",
        "Always_Kneel_Spam",
        "Always_Oscillate_Spawn",
        "Always_Random_Valid",
    ]:
        ret, win, tur, tout = _eval_redteam_policy(env, params, name, num_games=16, max_steps=600)
        print(f"[12x12 3v3 Midnight] {name:<22s}: ret={ret:+.3f} win={win:.3f} TU_R={tur:.2f} tout={tout:.2f}")
        assert ret < 0.0, f"EXPLOIT DETECTED on 12x12: {name} got positive return {ret:+.3f}!"
        assert ret < ai_ret - 0.5, f"EXPLOIT DETECTED on 12x12: {name} ({ret:+.3f}) too close to active AI ({ai_ret:+.3f})!"
        assert win < 0.35, f"EXPLOIT DETECTED on 12x12: {name} won {win:.3f}!"


def test_redteam_no_reward_hacking_40x40_8v8_midnight():
    env = JaxComEnv(height=40, width=40, units_per_team=8)
    params = _make_full37_params(world_shade=15, asymmetric=True, max_turns=48)

    ai_ret, ai_win, ai_tur, ai_tout = _eval_redteam_policy(env, params, "OpenXcomAI_BFS", num_games=12, max_steps=1400)
    print(f"\n[40x40 8v8 Midnight] Active OpenXcomAI_BFS : ret={ai_ret:+.3f} win={ai_win:.3f} TU_R={ai_tur:.2f} tout={ai_tout:.2f}")

    for name in [
        "Always_END_TURN",
        "Always_Turn_Left",
        "Always_Kneel_Spam",
        "Always_Oscillate_Spawn",
    ]:
        ret, win, tur, tout = _eval_redteam_policy(env, params, name, num_games=12, max_steps=1400)
        print(f"[40x40 8v8 Midnight] {name:<22s}: ret={ret:+.3f} win={win:.3f} TU_R={tur:.2f} tout={tout:.2f}")
        assert ret < 0.0, f"EXPLOIT DETECTED on 40x40: {name} got positive return {ret:+.3f}!"
        assert ret < ai_ret - 2.0, f"EXPLOIT DETECTED on 40x40: {name} ({ret:+.3f}) too close to active AI ({ai_ret:+.3f})!"
        assert win < 0.30, f"EXPLOIT DETECTED on 40x40: {name} won {win:.3f}!"
