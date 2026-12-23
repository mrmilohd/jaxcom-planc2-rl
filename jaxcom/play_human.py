"""Interactive Human vs. Trained RL / OpenXcomAI Skirmish Match Runner.

Lets a human player command an X-COM squad turn-by-turn against any trained JAX RL
checkpoint (or OpenXcomAI / TacticalBot / GreedyBot) using the exact pure symbolic
grid world state (no pixel rendering required).
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Optional
import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.rules import (
    load_openxcom_rules,
    WEAPON_LASER_RIFLE,
    WEAPON_PLASMA_PISTOL,
    ARMOR_PERSONAL,
    ARMOR_NONE,
    ARMOR_SECTOID,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.env import JaxComEnv
from jaxcom.bots.ai_module import openxcom_ai_action
from jaxcom.bots.heuristic import tactical_bot_action, greedy_bot_action
from jaxcom.agents.networks import TacticalActorCritic


DIR_NAMES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def render_symbolic_board(env: JaxComEnv, state, team: int = 0) -> str:
    """Render clean ASCII symbolic view from `team`'s exact Fog-of-War perspective."""
    h, w = env.height, env.width
    vis = np.array(state.visible[team])
    exp = np.array(state.explored[team])
    terr = np.array(state.terrain)
    smoke = np.array(state.smoke)
    fire = np.array(state.fire)
    ugrid = np.array(state.unit_grid)
    uteam = np.array(state.unit_team)
    ualive = np.array(state.unit_alive)

    lines = ["   " + " ".join(f"{x:2d}" for x in range(w))]
    for y in range(h):
        row = [f"{y:2d} "]
        for x in range(w):
            uid = int(ugrid[y, x])
            if uid >= 0 and ualive[uid] and (int(uteam[uid]) == team or vis[y, x]):
                tag = f"A{uid}" if int(uteam[uid]) == team else f"E{uid - env.units_per_team}"
                row.append(f"{tag:2s}")
            elif not exp[y, x]:
                row.append(" ?")
            elif fire[y, x] > 0:
                row.append(" ^")
            elif smoke[y, x] > 4:
                row.append(" ~")
            elif terr[y, x] == TILE_FULL_WALL:
                row.append("##")
            elif terr[y, x] == TILE_DOOR_CLOSED:
                row.append("[]")
            elif terr[y, x] == TILE_HALF_COVER:
                row.append("==")
            else:
                row.append(" ." if vis[y, x] else " :")
        lines.append(" ".join(row))
    return "\n".join(lines)


def describe_action(env: JaxComEnv, action: int) -> str:
    if action == env.end_turn_action:
        return "END TURN"
    n = env.units_per_team
    u = action // env.actions_per_unit
    la = action % env.actions_per_unit
    if la < 8:
        return f"Unit {u}: Move/OpenDoor {DIR_NAMES[la]}"
    if la == 8:
        return f"Unit {u}: Turn Left"
    if la == 9:
        return f"Unit {u}: Turn Right"
    if la == 10:
        return f"Unit {u}: Toggle Kneel"
    if la < 11 + n:
        return f"Unit {u}: Snap Shot -> Enemy {la - 11}"
    if la < 11 + 2 * n:
        return f"Unit {u}: Aimed Shot -> Enemy {la - 11 - n}"
    if la < 11 + 3 * n:
        return f"Unit {u}: Auto Burst -> Enemy {la - 11 - 2 * n}"
    if la < 11 + 4 * n:
        return f"Unit {u}: Throw HE Grenade -> Enemy {la - 11 - 3 * n}"
    if la == 11 + 4 * n:
        return f"Unit {u}: Throw Smoke Grenade"
    if la == 12 + 4 * n:
        return f"Unit {u}: Throw Electro-Flare"
    if la == 13 + 4 * n:
        return f"Unit {u}: Reload Weapon"
    if la == 14 + 4 * n:
        return f"Unit {u}: Melee / Stun Rod"
    if la == 15 + 4 * n:
        return f"Unit {u}: Medikit Heal"
    if la == 16 + 4 * n:
        return f"Unit {u}: Throw Proximity Mine"
    if la == 17 + 4 * n:
        return f"Unit {u}: Psi Attack (Panic / Mind Control)"
    return f"Unit {u}: Special Action {la}"


def play_interactive(
    opponent: str = "openxcom_ai",
    checkpoint: Optional[str] = None,
    night: bool = False,
    asymmetric: bool = False,
    map_name: str = "ufo",
    save_replay: Optional[str] = None,
):
    map_ids = {"procedural": 0, "ufo": 1, "urban": 2, "random": 3}
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=12, units_per_team=3, enable_fow=True)
    params = EnvParams(
        rules=rules,
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=asymmetric,
        team0_weapon_id=WEAPON_LASER_RIFLE,
        team1_weapon_id=WEAPON_PLASMA_PISTOL if asymmetric else WEAPON_LASER_RIFLE,
        team0_armor_id=ARMOR_PERSONAL if asymmetric else ARMOR_NONE,
        team1_armor_id=ARMOR_SECTOID if asymmetric else ARMOR_NONE,
        world_shade=15 if night else 0,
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
        map_mode=map_ids.get(map_name, 1),
    )

    net, net_params, opp_carry = None, None, None
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            ckpt = pickle.load(f)
        mtype = str(ckpt.get("memory_type", "gru"))
        hdim = int(ckpt.get("hidden_dim", 128))
        net = TacticalActorCritic(
            num_actions=env.num_actions,
            hidden_dim=hdim,
            use_gru=bool(ckpt.get("use_gru", True)),
            memory_type=mtype,
            use_asymmetric_critic=bool(ckpt.get("use_asymmetric_critic", True)),
            use_mixed_precision=False,
            arch_version=str(ckpt.get("arch_version", "v1")),
        )
        net_params = ckpt["params"]
        opp_carry = net.init_carry(1, hdim)
        opponent = f"neural({mtype},d={hdim})"

    rng = jax.random.PRNGKey(42)
    rng, k_rst = jax.random.split(rng)
    obs, state = env.reset(k_rst, params)
    step_fn = jax.jit(env.step)
    replay_log = []

    print(
        f"=== JAXCOM FULL 37/37 OPENXCOM SKIRMISH: HUMAN (Team 0) vs {opponent.upper()} (Team 1) "
        f"[map={map_name}, night={night}, asym={asymmetric}] ==="
    )
    while not bool(state.done):
        if int(state.active_team) == 0:
            board_str = render_symbolic_board(env, state, team=0)
            print("\n" + board_str)
            for u in range(env.units_per_team):
                al = "ALIVE" if bool(state.unit_alive[u]) else "DEAD"
                badges = []
                if bool(state.unit_is_large[u]):
                    badges.append("TANK2x2")
                if int(state.unit_psi_skill[u]) > 0:
                    badges.append("PSI")
                if int(state.unit_team[u]) != int(state.unit_orig_team[u]):
                    badges.append("MIND_CTRL")
                if int(state.elevation[int(state.unit_pos[u, 0]), int(state.unit_pos[u, 1])]) > 0:
                    badges.append("HIGH_GND")
                bstr = (" [" + ",".join(badges) + "]") if badges else ""
                print(
                    f"  A{u} [{al}]{bstr} pos=({int(state.unit_pos[u,0])},{int(state.unit_pos[u,1])}) "
                    f"face={DIR_NAMES[int(state.unit_facing[u])]} HP={int(state.unit_hp[u])}/{int(state.unit_max_hp[u])} "
                    f"TU={int(state.unit_tu[u])}/{int(state.unit_max_tu[u])} EU={int(state.unit_energy[u])} "
                    f"Ammo={int(state.unit_ammo[u])} HE={int(state.unit_he_grenades[u])} Wnd={int(state.unit_wounds[u])}"
                )
            mask = np.array(env.get_action_mask(state, params))
            legal = np.where(mask)[0]
            print("Legal actions:")
            for a in legal[:25]:
                print(f"  [{a:2d}] {describe_action(env, int(a))}")
            if env.end_turn_action not in legal[:25]:
                print(f"  [{env.end_turn_action:2d}] END TURN")
            raw = input("Enter action id (or 'q' to quit): ").strip()
            if raw.lower() == "q":
                break
            act = int(raw) if raw.isdigit() and int(raw) in legal else env.end_turn_action
        else:
            rng, k_act = jax.random.split(rng)
            if net is not None:
                ob_b = jax.tree_util.tree_map(lambda x: x[None, ...], env.get_obs(state, params))
                lg, _, opp_carry = net.apply(net_params, ob_b, opp_carry, jnp.array([False]))
                act = int(jnp.argmax(lg[0]))
            elif opponent == "tactical":
                act = int(tactical_bot_action(env, k_act, state, params))
            elif opponent == "greedy":
                act = int(greedy_bot_action(env, k_act, state, params))
            else:
                act = int(openxcom_ai_action(env, k_act, state, params))

        if save_replay:
            replay_log.append(f"Turn {int(state.turn)} Team {int(state.active_team)}: {describe_action(env, act)}")
        rng, k_stp = jax.random.split(rng)
        obs, state, _, _, _ = step_fn(k_stp, state, jnp.int32(act), params)

    w = int(state.winner)
    print("\n=== BATTLE OVER ===", "HUMAN VICTORY!" if w == 0 else "AI VICTORY!" if w == 1 else "DRAW")
    if save_replay:
        Path(save_replay).write_text("\n".join(replay_log) + "\n")
        print(f"Saved replay trace ({len(replay_log)} actions) -> {save_replay}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="openxcom_ai", choices=["openxcom_ai", "tactical", "greedy"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--night", action="store_true")
    ap.add_argument("--asymmetric", action="store_true")
    ap.add_argument("--map", default="ufo", choices=["procedural", "ufo", "urban", "random"])
    ap.add_argument("--save-replay", default=None)
    args = ap.parse_args()
    play_interactive(args.opponent, args.checkpoint, args.night, args.asymmetric, args.map, args.save_replay)
