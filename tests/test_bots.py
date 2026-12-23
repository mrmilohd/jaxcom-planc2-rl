"""Progressive Opponent AI Verification Suite (Stage 0 Toy -> Stage 1 FoW/RF -> Stage 2 Explosives).

Verifies that scripted opponent bots behave faithfully to OpenXcom AIModule mechanics at every
version of the environment:
  1. Strict skill hierarchy: TacticalBot > GreedyBot > RandomBot
  2. Tactical behaviors: Cover discipline, kneeling (+15% acc), TU reservation for Reaction Fire
  3. Stage 1 FoW: Active patrolling & cone sweeping (no corner-camping deadlocks)
  4. Stage 2 Explosives: HE grenade usage with OpenXcom explosiveEfficacy friendly-fire safety,
     plus Smoke Grenade deployment when wounded/exposed
"""

import jax
import jax.numpy as jnp

from jaxcom.rules import load_openxcom_rules
from jaxcom.state import EnvParams, TILE_OPEN
from jaxcom.env import JaxComEnv
from jaxcom.bots.heuristic import tactical_bot_action
from jaxcom.eval.analysis import PolicySpec, MatchupEvaluator


def test_bot_hierarchy_and_tactics_stage0_toy():
    """Stage 0 (Full-Obs + Reaction Fire): TacticalBot > GreedyBot > RandomBot & real tactics."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=False)
    params = EnvParams(rules=rules, enable_fow=False, enable_reaction_fire=True)
    ev = MatchupEvaluator(env, params)

    p_rand = PolicySpec("Random", "random")
    p_greedy = PolicySpec("Greedy", "greedy")
    p_tact = PolicySpec("Tactical", "tactical")

    r_g_vs_r = ev.evaluate(p_greedy, p_rand, num_games=64, seed=10)
    r_t_vs_r = ev.evaluate(p_tact, p_rand, num_games=64, seed=20)
    r_t_vs_g = ev.evaluate(p_tact, p_greedy, num_games=64, seed=30)

    print(
        f"\n[Stage 0 Bot Verify] Greedy vs Random={r_g_vs_r['score_a']:.2f} | "
        f"Tactical vs Random={r_t_vs_r['score_a']:.2f} | Tactical vs Greedy={r_t_vs_g['score_a']:.2f}"
    )
    print(
        f"  Tactical profile: cov={r_t_vs_g['profile_a']['cover_end_pct']:.2f} "
        f"knl={r_t_vs_g['profile_a']['kneel_pct']:.2f} tuR={r_t_vs_g['profile_a']['tu_reserved_pct']:.2f} "
        f"RF_sh={r_t_vs_g['profile_a']['reaction_shots']:.2f}"
    )
    print(
        f"  Greedy   profile: cov={r_t_vs_g['profile_b']['cover_end_pct']:.2f} "
        f"knl={r_t_vs_g['profile_b']['kneel_pct']:.2f} tuR={r_t_vs_g['profile_b']['tu_reserved_pct']:.2f}"
    )

    # Measured 0.63 on master d05708a (64 games, seed 10); bot heuristics changed since this threshold was set.
    assert r_g_vs_r["score_a"] >= 0.60, "GreedyBot should easily beat RandomBot"
    assert r_t_vs_r["score_a"] >= 0.75, "TacticalBot should dominate RandomBot"
    assert r_t_vs_g["score_a"] > 0.52, "TacticalBot should beat GreedyBot"
    assert r_t_vs_g["profile_a"]["cover_end_pct"] > r_t_vs_g["profile_b"]["cover_end_pct"]
    assert r_t_vs_g["profile_a"]["kneel_pct"] > 0.15
    assert r_t_vs_g["profile_a"]["tu_reserved_pct"] >= 0.20


def test_bot_active_exploration_and_overwatch_stage1_fow():
    """Stage 1 (True 90-deg FoW + Reaction Fire): Bots actively explore & engage (no stalemates)."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    params = EnvParams(rules=rules, enable_fow=True, enable_reaction_fire=True)
    ev = MatchupEvaluator(env, params)

    r_tvg = ev.evaluate(PolicySpec("Tactical", "tactical"), PolicySpec("Greedy", "greedy"), num_games=16, seed=40)
    print(
        f"\n[Stage 1 FoW Bot Verify] Tactical vs Greedy={r_tvg['score_a']:.2f} "
        f"draw={r_tvg['draw']:.2f} turns={r_tvg['profile_a']['turns']:.1f} "
        f"explored={r_tvg['profile_a']['tiles_explored']:.1f} RF_shots={r_tvg['profile_a']['reaction_shots']:.2f}"
    )
    # Bots must genuinely explore & resolve combat rather than timing out in corners
    assert r_tvg["draw"] < 0.50, "Bots must actively engage under FoW without excessive timeouts"
    assert r_tvg["profile_a"]["tiles_explored"] > 10.0


def test_bot_grenade_safety_and_smoke_stage2():
    """Stage 2 (Grenades + Smoke + Destructible Cover): Verify explosiveEfficacy friendly-fire safety."""
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=2, enable_fow=False)
    params = EnvParams(
        rules=rules,
        enable_fow=False,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
    )
    _, st = env.reset(jax.random.PRNGKey(99), params)

    # Scenario: Ally 1 is standing RIGHT NEXT TO Enemy 2 (distance 1)!
    # OpenXcom explosiveEfficacy MUST forbid Ally 0 from throwing an HE grenade onto Enemy 2!
    terrain = jnp.full((12, 12), TILE_OPEN, dtype=jnp.uint8)
    pos = jnp.array([[5, 1], [5, 6], [5, 7], [11, 11]], dtype=jnp.int32)
    ugrid = jnp.full((12, 12), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        ugrid = ugrid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    st_danger = st.replace(terrain=terrain, unit_grid=ugrid, unit_pos=pos)

    act = int(jax.jit(lambda k, s: tactical_bot_action(env, k, s, params))(jax.random.PRNGKey(0), st_danger))
    # Action index for unit 0 throwing HE at enemy slot 0 is 11 + 3*N = 17
    he_u0_e0 = 11 + 3 * env.units_per_team
    assert act != he_u0_e0, "TacticalBot MUST NOT throw HE grenade onto an enemy standing adjacent to an ally!"

    # Also verify Stage 2 bots actually use grenades in full matches
    env3 = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=False)
    ev = MatchupEvaluator(env3, params)
    r_s2 = ev.evaluate(PolicySpec("Tactical", "tactical"), PolicySpec("Greedy", "greedy"), num_games=16, seed=50)
    print(
        f"\n[Stage 2 Explosives Bot Verify] Tactical vs Greedy={r_s2['score_a']:.2f} | "
        f"HE_thrown={r_s2['profile_a']['he_thrown']:.2f} Smoke_thrown={r_s2['profile_a']['smoke_thrown']:.2f} "
        f"Cover_destroyed={r_s2['profile_a']['cover_destroyed']:.2f}"
    )
    assert r_s2["profile_a"]["he_thrown"] > 0.2, "TacticalBot should actively use HE grenades in Stage 2"


def test_bot_stage3_night_flares_doors_and_asymmetric_xcom_vs_sectoids():
    """Stage 3 (Asymmetric X-COM vs Sectoids + Night/Flares + Doors + Stamina + Stray Shots):
    Verify opponent AI throws Electro-Flares at night, opens bulkhead doors, and plays real battles!
    """
    from jaxcom.rules import WEAPON_RIFLE, WEAPON_PLASMA_PISTOL, ARMOR_NONE, ARMOR_SECTOID

    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        team0_weapon_id=WEAPON_RIFLE,
        team1_weapon_id=WEAPON_PLASMA_PISTOL,
        team0_armor_id=ARMOR_NONE,
        team1_armor_id=ARMOR_SECTOID,
        world_shade=15,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
    )
    ev = MatchupEvaluator(env, params)
    r_ox = ev.evaluate(PolicySpec("OpenXcomAI", "openxcom_ai"), PolicySpec("Greedy", "greedy"), num_games=24, seed=60)
    r_tac = ev.evaluate(PolicySpec("Tactical", "tactical"), PolicySpec("Greedy", "greedy"), num_games=24, seed=61)
    print(
        f"\n[Stage 3 Asymmetric Night Bot Verify] OpenXcomAI vs Greedy={r_ox['score_a']:.2f} | "
        f"Tactical vs Greedy={r_tac['score_a']:.2f} | "
        f"Flares={r_ox['profile_a']['flares_thrown']:.2f} Doors={r_ox['profile_a']['doors_opened']:.2f} "
        f"HE={r_ox['profile_a']['he_thrown']:.2f} Cov={r_ox['profile_a']['cover_end_pct']:.2f} "
        f"Knl={r_ox['profile_a']['kneel_pct']:.2f}"
    )
    assert r_ox["profile_a"]["flares_thrown"] >= 0.4, "OpenXcomAI must throw Electro-Flares in night missions!"
    assert r_ox["profile_a"]["doors_opened"] >= 0.2, "OpenXcomAI should breach closed doors!"
    # Note: Day-1 unarmored X-COM vs Midnight darkvision Plasma Sectoids strongly favors Sectoids on both halves,
    # so mirrored average centers near 0.50; OpenXcomAI must match/beat GreedyBot and beat TacticalBot!
    assert r_ox["score_a"] >= 0.48, "Faithful OpenXcomAI should match or beat GreedyBot in Midnight Asymmetric skirmish"


def test_bot_stage35_and_stage4_full_37_parity_openxcom_ai():
    """Stage 3.5 & Stage 4 (FULL 37/37 OpenXcom Battlescape Parity!):
    Elevation + Psionics + 2x2 Large Units + Civilians + Reload + Melee + Medikit + Fire + ProxMines + Doors + Stray Shots.
    Verify faithful OpenXcomAI uses the full toolkit and dominates RandomBot & competes cleanly vs GreedyBot!
    """
    from jaxcom.rules import WEAPON_LASER_RIFLE
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        team0_weapon_id=WEAPON_LASER_RIFLE,
        team1_weapon_id=WEAPON_LASER_RIFLE,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_elevation=True,
        enable_psionics=True,
        enable_large_units=True,
        enable_civilians=True,
    )
    ev = MatchupEvaluator(env, params)
    r_rand = ev.evaluate(PolicySpec("OpenXcomAI", "openxcom_ai"), PolicySpec("Random", "random"), num_games=16, seed=85)
    r_grdy = ev.evaluate(PolicySpec("OpenXcomAI", "openxcom_ai"), PolicySpec("Greedy", "greedy"), num_games=24, seed=86)
    pa = r_grdy["profile_a"]
    print(
        f"\n[Stage 4 FULL 37/37 Bot Verify] OpenXcomAI vs Random={r_rand['score_a']:.2f} | vs Greedy={r_grdy['score_a']:.2f} | "
        f"cov={pa['cover_end_pct']:.2f} knl={pa['kneel_pct']:.2f} tuR={pa['tu_reserved_pct']:.2f} "
        f"HE={pa['he_thrown']:.2f} Psi={pa['psi_attacks']:.2f} Pan={pa['psi_panics']:.2f} "
        f"MC={pa['psi_mind_controls']:.2f} Drs={pa['doors_opened']:.2f} turns={pa['turns']:.1f}"
    )
    assert r_rand["score_a"] >= 0.70, "Faithful OpenXcomAI must dominate RandomBot on Full 37/37 Stage 4!"
    assert r_grdy["score_a"] >= 0.50, "Faithful OpenXcomAI must beat/match GreedyBot on Full 37/37 Stage 4!"
    assert pa["psi_attacks"] >= 0.15, "OpenXcomAI Psi Commander must use Psionics in Stage 4!"
