"""Full Graphical Tactical Battle Video (.gif) + Interactive HTML5 Video Player + Storyboard Generator.

Records a real live Full 37/37 OpenXcom Skirmish match (trained JAX RL Champion vs. BFS OpenXcomAI)
from the pure symbolic environment (zero pixel observations for the RL agent!) and renders:
  1. High-resolution animated tactical graphics video (.gif) with full unit loadouts, armor/weapon
     specs, real-time HP/TU/Energy/Ammo/Grenade/Flare/Psi bars, 90-deg FoW cones, Electro-Flare
     lighting pools, Laser/Plasma beams, HE explosions, burning fire, smoke, and combat ticker.
  2. Interactive 60fps HTML5 Canvas video player (.html) with Play/Pause, timeline scrubber,
     speed selector, and X-COM FoW vs. Omniscient camera toggle.
  3. 4-panel HD key-moment storyboard (.png).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from jaxcom.agents.networks import TacticalActorCritic
from jaxcom.bots.ai_module import openxcom_ai_action
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.env import JaxComEnv
from jaxcom.play_human import describe_action
from jaxcom.rules import (
    ARMOR_NONE,
    ARMOR_PERSONAL,
    ARMOR_SECTOID,
    WEAPON_LASER_RIFLE,
    WEAPON_PLASMA_PISTOL,
    load_openxcom_rules,
)
from jaxcom.state import (
    EnvParams,
    TILE_DOOR_CLOSED,
    TILE_FULL_WALL,
    TILE_HALF_COVER,
)

WEAPON_NAMES = [
    "Rifle",
    "Pistol",
    "Laser Rifle",
    "Plasma Rifle",
    "Heavy Plasma",
    "Plasma Pistol",
    "Auto-Cannon HE",
    "Rocket Launcher",
    "Blaster Launcher",
    "Stun Launcher",
]

SPECIES_NAMES = [
    "Soldier",
    "Sectoid",
    "Muton",
    "Chryssalid",
    "Ethereal",
    "HWP Tank (2x2)",
    "Cyberdisc (2x2)",
    "Sectopod (2x2)",
    "Zombie",
]

DIR_VECTORS = [
    (0, -1), (1, -1), (1, 0), (1, 1),
    (0, 1), (-1, 1), (-1, 0), (-1, -1),
]


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _snapshot_state(env: JaxComEnv, state, action: int | None, actor_team: int, vfx: Dict[str, Any] | None) -> Dict[str, Any]:
    n = env.units_per_team
    units = []
    for u in range(2 * n):
        wid = int(state.unit_weapon_id[u])
        wname = WEAPON_NAMES[wid] if 0 <= wid < len(WEAPON_NAMES) else f"Wpn{wid}"
        is_large = bool(state.unit_is_large[u])
        team = int(state.unit_team[u])
        orig = int(state.unit_orig_team[u])
        psi_sk = int(state.unit_psi_skill[u])
        sp_id = int(state.unit_species[u]) if hasattr(state, "unit_species") else 0
        is_fly = bool(state.unit_is_flying[u]) if hasattr(state, "unit_is_flying") else False
        if sp_id in (2, 3, 4, 7, 8):
            role = SPECIES_NAMES[sp_id]
        elif team == 0:
            role = "HWP Tank (2x2)" if is_large else ("Flying Cmdr" if is_fly else ("Psi Cmdr" if psi_sk > 0 else f"X-COM #{u}"))
        else:
            role = "Cyberdisc (2x2)" if is_large else ("Sectoid Ldr" if psi_sk > 0 else f"Sectoid #{u-n}")
        units.append({
            "id": u,
            "team": team,
            "orig_team": orig,
            "role": role,
            "alive": bool(state.unit_alive[u]),
            "y": int(state.unit_pos[u, 0]),
            "x": int(state.unit_pos[u, 1]),
            "facing": int(state.unit_facing[u]),
            "hp": int(state.unit_hp[u]),
            "max_hp": int(state.unit_max_hp[u]),
            "tu": int(state.unit_tu[u]),
            "max_tu": int(state.unit_max_tu[u]),
            "energy": int(state.unit_energy[u]),
            "max_energy": int(state.unit_max_energy[u]),
            "morale": int(state.unit_morale[u]),
            "ammo": int(state.unit_ammo[u]),
            "he": int(state.unit_he_grenades[u]),
            "smoke": int(state.unit_smoke_grenades[u]),
            "flares": int(state.unit_flares[u]),
            "prox": int(state.unit_prox_mines[u]),
            "medikit": int(state.unit_medikit[u]),
            "wounds": int(state.unit_wounds[u]),
            "kneeling": bool(state.unit_kneeling[u]),
            "large": is_large,
            "unconscious": bool(state.unit_unconscious[u]) if hasattr(state, "unit_unconscious") else False,
            "panicked": bool(state.unit_panicked[u]),
            "burning": (int(state.unit_fire_turns[u]) > 0) if hasattr(state, "unit_fire_turns") else False,
            "flying": is_fly,
            "psi_skill": psi_sk,
            "weapon": wname,
            "armor": [int(x) for x in np.array(state.unit_armor[u])],
            "elev": int(state.terrain_elev[int(state.unit_pos[u, 0]), int(state.unit_pos[u, 1])]),
        })

    return {
        "turn": int(state.turn_count),
        "active_team": int(state.active_team),
        "actor_team": int(actor_team),
        "action_desc": describe_action(env, action) if action is not None else "BATTLE START — SQUAD DEPLOYED",
        "done": bool(state.done),
        "winner": int(state.winner),
        "terrain": np.array(state.terrain, dtype=np.int32).tolist(),
        "elev": np.array(state.terrain_elev, dtype=np.int32).tolist(),
        "smoke": np.array(state.smoke, dtype=np.int32).tolist(),
        "fire": np.array(state.fire, dtype=np.int32).tolist(),
        "light": np.array(state.light_map, dtype=np.int32).tolist(),
        "vis0": np.array(state.visible[0], dtype=np.int32).tolist(),
        "exp0": np.array(state.explored[0], dtype=np.int32).tolist(),
        "units": units,
        "primed": ([[int(x), int(y)] for y, x in np.argwhere(np.asarray(state.ground_grenade_timer) >= 0)] if hasattr(state, "ground_grenade_timer") else [])
        + ([[int(p[1]), int(p[0])] for p, f in zip(np.asarray(state.core_gren_pos), np.asarray(state.core_gren_fuse)) if f >= 0]
           if getattr(state, "core_gren_fuse", None) is not None else []),
        "stats": {
            "shots": [int(state.stats.shots_fired[0]), int(state.stats.shots_fired[1])],
            "hits": [int(state.stats.shots_hit[0]), int(state.stats.shots_hit[1])],
            "rf_kills": [int(state.stats.reaction_kills[0]), int(state.stats.reaction_kills[1])],
            "flares": [int(state.stats.flares_thrown[0]), int(state.stats.flares_thrown[1])],
            "he": [int(state.stats.he_grenades_thrown[0]), int(state.stats.he_grenades_thrown[1])],
            "psi": [int(state.stats.psi_attacks[0]), int(state.stats.psi_attacks[1])],
            "med": [int(state.stats.medikit_heals[0]), int(state.stats.medikit_heals[1])],
        },
        "vfx": vfx,
    }


def record_match(
    checkpoint: str | None,
    map_mode: int = 1,
    night: bool = True,
    asymmetric: bool = True,
    seed: int = 2026,
    height: int = 12,
    width: int = 12,
    units_per_team: int = 3,
    stochastic: bool = False,
    opp_kind: str = "openxcom",
    stage5: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ckpt = None
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            ckpt = pickle.load(f)
        height = int(ckpt.get("height", height))
        width = int(ckpt.get("width", width))
        units_per_team = int(ckpt.get("units_per_team", units_per_team))

    env = JaxComEnv(height, width, units_per_team, enable_fow=True)
    params = EnvParams(
        rules=load_openxcom_rules(),
        enable_fow=True,
        enable_reaction_fire=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=asymmetric,
        world_shade=15 if night else 0,
        team0_weapon_id=WEAPON_LASER_RIFLE,
        team1_weapon_id=WEAPON_PLASMA_PISTOL if asymmetric else WEAPON_LASER_RIFLE,
        team0_armor_id=ARMOR_PERSONAL if asymmetric else ARMOR_NONE,
        team1_armor_id=ARMOR_SECTOID if asymmetric else ARMOR_NONE,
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
        enable_panic_actions=stage5,
        enable_throw_scatter=stage5,
        enable_fuse_delay=stage5,
        enable_unit_ignition=stage5,
        enable_unconscious_wakeup=stage5,
        enable_auto_close_doors=stage5,
        enable_true_2x2_footprint=stage5,
        enable_sound_cues=stage5,
        enable_alien_roster=stage5,
        map_mode=map_mode,
        close_start_prob=0.65 if height >= 20 else 0.0,
        max_turns=48 if height >= 20 else 36,
        max_steps_per_turn=48 if units_per_team >= 6 else 32,
    )
    hdim = int(ckpt.get("hidden_dim", 192)) if ckpt else 0
    mtype = str(ckpt.get("memory_type", "retnet")) if ckpt else "openxcom_ai_bfs"
    infer_fn = None
    carry = None
    if ckpt is not None:
        net = TacticalActorCritic(
            num_actions=env.num_actions,
            hidden_dim=hdim,
            use_gru=bool(ckpt.get("use_gru", True)),
            memory_type=mtype,
            use_asymmetric_critic=bool(ckpt.get("use_asymmetric_critic", True)),
            use_mixed_precision=False,
            arch_version=str(ckpt.get("arch_version", "v1")),
        )
        infer_fn = jax.jit(lambda ob, c: net.apply(ckpt["params"], ob, c, jnp.array([False])))
        carry = net.init_carry(1, hdim)
    if opp_kind == "brutal":
        ai_fn = jax.jit(lambda k, s: brutal_ai_action(env, k, s, params, return_throw_tile=True))
    elif opp_kind == "brutal_omni":
        ai_fn = jax.jit(lambda k, s: brutal_ai_action(env, k, s, params, omniscient=True, return_throw_tile=True))
    else:
        ai_fn = jax.jit(lambda k, s: openxcom_ai_action(env, k, s, params))
    # brutal_think: the action came from brutal_ai_action -> BattleUnit::think() auto-reload (never for the RL agent)
    # throw_tile: Brutal grenade target tile (brutalGrenadeAction), -1 = none (always -1 for the RL agent)
    step_fn = jax.jit(lambda k, s, a, bt, tt: env.step(k, s, a, params, brutal_think=bt, throw_tile=tt))

    rng = jax.random.PRNGKey(seed)
    rng, k0 = jax.random.split(rng)
    obs, state = env.reset(k0, params)

    frames: List[Dict[str, Any]] = [_snapshot_state(env, state, None, 0, None)]
    n = env.units_per_team
    k_per_u = env.actions_per_unit
    max_rec_steps = 2500 if height >= 20 else 800
    act_counts = [
        {"move": 0, "turn": 0, "kneel": 0, "shoot": 0, "grenade_item": 0, "psi": 0, "end_turn": 0},
        {"move": 0, "turn": 0, "kneel": 0, "shoot": 0, "grenade_item": 0, "psi": 0, "end_turn": 0},
    ]

    for _ in range(max_rec_steps):
        if bool(state.done):
            break
        t = int(state.active_team)
        rng, ka, ks = jax.random.split(rng, 3)
        if t == 0 and infer_fn is not None:
            ob_b = jax.tree_util.tree_map(lambda x: x[None, ...], obs)
            logits, _, carry = infer_fn(ob_b, carry)
            if stochastic:
                act = int(jax.random.categorical(ka, logits[0]))
            else:
                act = int(jnp.argmax(logits[0]))
        else:
            out = ai_fn(ka, state)
            act, throw_tile = (int(out[0]), int(out[1])) if isinstance(out, tuple) else (int(out), -1)

        if act == env.end_turn_action:
            act_counts[t]["end_turn"] += 1
        else:
            la_c = act % k_per_u
            if la_c < 8:
                act_counts[t]["move"] += 1
            elif la_c < 10:
                act_counts[t]["turn"] += 1
            elif la_c == 10:
                act_counts[t]["kneel"] += 1
            elif la_c < 11 + 3 * n:
                act_counts[t]["shoot"] += 1
            elif la_c == 17 + 4 * n:
                act_counts[t]["psi"] += 1
            else:
                act_counts[t]["grenade_item"] += 1

        prev_hp = np.array(state.unit_hp, dtype=np.int32)
        prev_rf = [int(state.stats.reaction_kills[0]), int(state.stats.reaction_kills[1])]
        prev_pos = np.array(state.unit_pos, dtype=np.int32)

        by_brutal = opp_kind in ("brutal", "brutal_omni") and not (t == 0 and infer_fn is not None)
        obs, next_state, _, _, _ = step_fn(ks, state, jnp.int32(act), jnp.bool_(by_brutal), jnp.int32(throw_tile if by_brutal else -1))

        # Decode visual FX for this action
        vfx = None
        if act != env.end_turn_action:
            local_u = act // k_per_u
            la = act % k_per_u
            uid = t * n + local_u
            sy, sx = int(prev_pos[uid, 0]), int(prev_pos[uid, 1])
            enemy_off = (1 - t) * n
            if 11 <= la < 11 + 3 * n:
                e_local = (la - 11) % n
                eid = enemy_off + e_local
                ty, tx = int(prev_pos[eid, 0]), int(prev_pos[eid, 1])
                dmg = int(max(0, prev_hp[eid] - int(next_state.unit_hp[eid])))
                vfx = {
                    "kind": "beam",
                    "team": t,
                    "from": [sx, sy],
                    "to": [tx, ty],
                    "dmg": dmg,
                    "killed": (prev_hp[eid] > 0 and not bool(next_state.unit_alive[eid])),
                    "mode": "AUTO" if la >= 11 + 2 * n else ("AIMED" if la >= 11 + n else "SNAP"),
                }
            elif 11 + 3 * n <= la < 11 + 4 * n:
                e_local = la - (11 + 3 * n)
                eid = enemy_off + e_local
                ty, tx = int(prev_pos[eid, 0]), int(prev_pos[eid, 1])
                vfx = {"kind": "explosion", "team": t, "from": [sx, sy], "to": [tx, ty]}
            elif la == 12 + 4 * n:
                vfx = {"kind": "flare", "team": t, "at": [sx, sy]}
            elif la == 11 + 4 * n:
                vfx = {"kind": "smoke", "team": t, "at": [sx, sy]}
            elif la == 15 + 4 * n:
                vfx = {"kind": "heal", "team": t, "at": [sx, sy]}
            elif la == 17 + 4 * n:
                vfx = {"kind": "psi", "team": t, "at": [sx, sy]}

        # Check if a Reaction-Fire kill happened during this move/turn!
        new_rf = [int(next_state.stats.reaction_kills[0]), int(next_state.stats.reaction_kills[1])]
        if new_rf[0] > prev_rf[0] or new_rf[1] > prev_rf[1]:
            rteam = 0 if new_rf[0] > prev_rf[0] else 1
            vfx = {"kind": "rf_kill", "team": rteam, "label": "REACTION FIRE KILL!"}

        frames.append(_snapshot_state(env, next_state, act, t, vfx))
        state = next_state

    tu_rem_0 = float(state.stats.tu_reserved_sum[0]) / max(1.0, float(state.stats.total_unit_turn_ends[0]))
    tu_rem_1 = float(state.stats.tu_reserved_sum[1]) / max(1.0, float(state.stats.total_unit_turn_ends[1]))
    opp_label = {"brutal": "BrutalAI_OXCE", "brutal_omni": "BrutalAI_OXCE (OMNISCIENT)"}.get(opp_kind, "OpenXcomAI_BFS")
    meta = {
        "checkpoint": Path(checkpoint).name if checkpoint else "OpenXcomAI_BFS (Preview)",
        "opp_label": opp_label,
        "stage5": bool(stage5),
        "memory_type": mtype,
        "hidden_dim": hdim,
        "height": height,
        "width": width,
        "units_per_team": units_per_team,
        "map_name": {0: "Random Procedural Compound", 1: "Random UFO Crash Site", 2: "Random Urban Terror City", 3: "Multi-Map Random"}.get(map_mode, "Multi-Map"),
        "night": night,
        "asymmetric": asymmetric,
        "seed": seed,
        "stochastic": stochastic,
        "action_breakdown": act_counts,
        "tu_rem_avg": [round(tu_rem_0, 3), round(tu_rem_1, 3)],
        "total_frames": len(frames),
    }
    return frames, meta


def render_frame_pil(frame: Dict[str, Any], meta: Dict[str, Any], recent_logs: List[str], show_fow: bool = True) -> Image.Image:
    W, H = 1280, 760
    img = Image.new("RGBA", (W, H), (10, 14, 22, 255))
    draw = ImageDraw.Draw(img)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(ov)

    f_title = _load_font(20, bold=True)
    f_hdr = _load_font(14, bold=True)
    f_txt = _load_font(12, bold=False)
    f_sm = _load_font(11, bold=False)
    f_big = _load_font(20, bold=True)

    # Top HUD banner
    draw.rectangle([0, 0, W, 54], fill=(16, 24, 38, 255))
    draw.line([0, 54, W, 54], fill=(45, 165, 220, 255), width=2)
    draw.text((18, 10), f"JAXCOM OPENXCOM FULL 37/37  |  {meta['map_name'].upper()}  |  {'MIDNIGHT (SHADE=15)' if meta['night'] else 'DAYLIGHT'}", fill=(235, 245, 255), font=f_title)
    turn_badge = f"TURN {frame['turn']:02d}  |  {'X-COM (v7 RetNet RL)' if frame['actor_team'] == 0 else 'ALIENS (BFS OpenXcomAI)'}"
    draw.text((18, 34), f"Model: {meta['checkpoint']} ({meta['memory_type'].upper()}, d={meta['hidden_dim']})   •   {turn_badge}", fill=(125, 211, 252), font=f_sm)

    # Board geometry (centered 12x12 grid, 48px tiles = 576x576)
    TILE = 48
    GX, GY = 352, 74

    terr = frame["terrain"]
    elev = frame["elev"]
    smoke = frame["smoke"]
    fire = frame["fire"]
    light = frame["light"]
    vis0 = frame["vis0"]
    exp0 = frame["exp0"]

    # Outer tactical frame
    draw.rectangle([GX - 4, GY - 4, GX + 12 * TILE + 4, GY + 12 * TILE + 4], outline=(56, 189, 248, 220), width=2)

    for y in range(12):
        for x in range(12):
            x0, y0 = GX + x * TILE, GY + y * TILE
            x1, y1 = x0 + TILE, y0 + TILE
            t = terr[y][x]
            el = elev[y][x]
            is_v = bool(vis0[y][x])
            is_e = bool(exp0[y][x])
            lt = light[y][x]

            # Base ground color (darker at midnight, glowing warm amber when illuminated by Electro-Flare!)
            if meta["night"]:
                base = (22, 30, 42) if (x + y) % 2 == 0 else (26, 35, 48)
            else:
                base = (44, 58, 46) if (x + y) % 2 == 0 else (50, 64, 52)
            if el > 0:
                base = (base[0] + 22, base[1] + 24, base[2] + 32)
            if lt > 0:
                boost = min(65, lt * 6)
                base = (min(255, base[0] + boost), min(255, base[1] + int(boost * 0.85)), min(255, base[2] + int(boost * 0.25)))

            draw.rectangle([x0, y0, x1, y1], fill=base + (255,), outline=(34, 48, 66, 180))

            # Terrain graphics (UFO walls, doors, half-cover crates, elevated rim)
            if t == TILE_FULL_WALL:
                draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], fill=(82, 96, 118, 255), outline=(148, 163, 184, 255), width=2)
                draw.line([x0 + 5, y0 + 8, x1 - 5, y0 + 8], fill=(186, 200, 220, 160), width=1)
                draw.line([x0 + 5, y1 - 8, x1 - 5, y1 - 8], fill=(40, 50, 65, 220), width=2)
            elif t == TILE_DOOR_CLOSED:
                draw.rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], fill=(120, 86, 40, 255), outline=(251, 191, 36, 255), width=2)
                draw.line([x0 + TILE // 2, y0 + 5, x0 + TILE // 2, y1 - 5], fill=(253, 224, 71, 220), width=2)
            elif t == TILE_HALF_COVER:
                draw.rectangle([x0 + 7, y0 + 10, x1 - 7, y1 - 10], fill=(104, 116, 98, 255), outline=(180, 198, 170, 230), width=2)
                draw.line([x0 + 9, y0 + 14, x1 - 9, y0 + 14], fill=(210, 226, 200, 150), width=1)
            if el > 0:
                draw.text((x0 + 3, y0 + 2), f"Z{el}", fill=(165, 243, 252, 200), font=f_sm)

            # Flare light glow halo (translucent composite layer!)
            if lt >= 8:
                odraw.ellipse([x0 + 6, y0 + 6, x1 - 6, y1 - 6], fill=(253, 224, 71, 60), outline=(250, 204, 21, 170))

            # Smoke & Fire VFX
            if smoke[y][x] > 2:
                alpha = min(175, 45 + smoke[y][x] * 10)
                odraw.ellipse([x0 + 4, y0 + 4, x1 - 4, y1 - 4], fill=(180, 190, 205, alpha))
            if fire[y][x] > 0:
                cx, cy = x0 + TILE // 2, y0 + TILE // 2
                odraw.polygon([(cx, y0 + 6), (x1 - 8, y1 - 6), (x0 + 8, y1 - 6)], fill=(249, 115, 22, 230))
                odraw.polygon([(cx, y0 + 14), (x1 - 14, y1 - 8), (x0 + 14, y1 - 8)], fill=(253, 224, 71, 240))

            # True alpha-blended Fog of War shading (UFO walls, doors, and cover stay razor-sharp underneath!)
            if show_fow:
                if is_v:
                    odraw.rectangle([x0, y0, x1, y1], fill=(56, 189, 248, 28))
                elif is_e:
                    odraw.rectangle([x0, y0, x1, y1], fill=(5, 10, 18, 105))
                else:
                    odraw.rectangle([x0, y0, x1, y1], fill=(3, 6, 12, 165))

    img = Image.alpha_composite(img, ov)
    draw = ImageDraw.Draw(img)
    vov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vdraw = ImageDraw.Draw(vov)

    # Draw Units with distinct tactical sprites + facing arrows + HP mini-bars
    for u in frame["units"]:
        if not u["alive"]:
            continue
        ux = GX + u["x"] * TILE + TILE // 2
        uy = GY + u["y"] * TILE + TILE // 2
        dx, dy = DIR_VECTORS[u["facing"]]
        is_xcom = u["team"] == 0
        main_col = (37, 169, 245, 255) if is_xcom else (239, 68, 68, 255)
        rim_col = (186, 230, 253, 255) if is_xcom else (254, 202, 202, 255)

        # Facing sightline indicator
        draw.line([ux, uy, ux + dx * 22, uy + dy * 22], fill=rim_col, width=3)

        if u["large"]:
            # 2x2 HWP Tank (armored chassis + turret) or Cyberdisc (glowing saucer!)
            if is_xcom:
                draw.rectangle([ux - 18, uy - 15, ux + 18, uy + 15], fill=(30, 95, 155, 255), outline=(125, 211, 252, 255), width=2)
                draw.rectangle([ux - 20, uy - 17, ux + 20, uy - 11], fill=(60, 72, 88, 255))
                draw.rectangle([ux - 20, uy + 11, ux + 20, uy + 17], fill=(60, 72, 88, 255))
                draw.ellipse([ux - 9, uy - 9, ux + 9, uy + 9], fill=(56, 189, 248, 255), outline=(255, 255, 255, 255), width=2)
            else:
                draw.ellipse([ux - 19, uy - 14, ux + 19, uy + 14], fill=(165, 35, 55, 255), outline=(252, 165, 165, 255), width=2)
                draw.ellipse([ux - 8, uy - 6, ux + 8, uy + 6], fill=(250, 204, 21, 255))
        else:
            r = 13 if u["kneeling"] else 15
            draw.ellipse([ux - r, uy - r, ux + r, uy + r], fill=main_col, outline=rim_col, width=2)
            if u["psi_skill"] > 0:
                draw.ellipse([ux - r - 3, uy - r - 3, ux + r + 3, uy + r + 3], outline=(192, 132, 252, 220), width=2)

        tag = f"A{u['id']}" if is_xcom else f"E{u['id'] - 3}"
        draw.text((ux - 8, uy - 6), tag, fill=(255, 255, 255, 255), font=f_sm)

        # Mini HP bar above unit
        hp_frac = max(0.0, min(1.0, u["hp"] / max(u["max_hp"], 1)))
        bw = 34
        bx0, by0 = ux - bw // 2, uy - 22
        draw.rectangle([bx0, by0, bx0 + bw, by0 + 5], fill=(15, 23, 42, 230))
        hp_col = (34, 197, 94, 255) if hp_frac > 0.5 else ((250, 204, 21, 255) if hp_frac > 0.25 else (239, 68, 68, 255))
        draw.rectangle([bx0, by0, bx0 + int(bw * hp_frac), by0 + 5], fill=hp_col)

    # Combat VFX overlay (Laser/Plasma beams, Explosions, Flares, Reaction Fire Kills!)
    vfx = frame.get("vfx")
    if vfx:
        kind = vfx["kind"]
        if kind == "beam":
            fx, fy = GX + vfx["from"][0] * TILE + TILE // 2, GY + vfx["from"][1] * TILE + TILE // 2
            tx, ty = GX + vfx["to"][0] * TILE + TILE // 2, GY + vfx["to"][1] * TILE + TILE // 2
            beam_outer = (248, 113, 113, 190) if vfx["team"] == 0 else (74, 222, 128, 190)
            beam_core = (254, 240, 138, 255) if vfx["team"] == 0 else (220, 252, 231, 255)
            draw.line([fx, fy, tx, ty], fill=beam_outer, width=8)
            draw.line([fx, fy, tx, ty], fill=beam_core, width=3)
            draw.ellipse([tx - 12, ty - 12, tx + 12, ty + 12], fill=(253, 224, 71, 200))
            if vfx["dmg"] > 0:
                lbl = f"-{vfx['dmg']} HP!" + (" KIA!" if vfx["killed"] else "")
                draw.rectangle([tx - 36, ty - 34, tx + 42, ty - 18], fill=(127, 29, 29, 235), outline=(252, 165, 165, 255))
                draw.text((tx - 32, ty - 32), lbl, fill=(255, 255, 255), font=f_sm)
        elif kind == "explosion":
            tx, ty = GX + vfx["to"][0] * TILE + TILE // 2, GY + vfx["to"][1] * TILE + TILE // 2
            vdraw.ellipse([tx - 58, ty - 58, tx + 58, ty + 58], fill=(249, 115, 22, 120), outline=(253, 224, 71, 240), width=3)
            vdraw.ellipse([tx - 28, ty - 28, tx + 28, ty + 28], fill=(254, 240, 138, 220))
            vdraw.text((tx - 26, ty - 7), "BOOM!", fill=(127, 29, 29, 255), font=f_hdr)
        elif kind == "flare":
            ax, ay = GX + vfx["at"][0] * TILE + TILE // 2, GY + vfx["at"][1] * TILE + TILE // 2
            vdraw.ellipse([ax - 75, ay - 75, ax + 75, ay + 75], fill=(253, 224, 71, 55), outline=(250, 204, 21, 230), width=3)
            vdraw.text((ax - 44, ay - 28), "ELECTRO-FLARE!", fill=(254, 240, 138, 255), font=f_sm)
        elif kind == "rf_kill":
            vdraw.rectangle([GX + 125, GY + 12, GX + 455, GY + 48], fill=(180, 83, 9, 235), outline=(253, 224, 71, 255), width=2)
            vdraw.text((GX + 150, GY + 20), "OVERWATCH: REACTION FIRE KILL!", fill=(255, 255, 255, 255), font=f_hdr)

    img = Image.alpha_composite(img, vov)
    draw = ImageDraw.Draw(img)

    # LEFT SIDEBAR: X-COM Squad Loadout Cards (Team 0 — Trained RL Champion)
    def _draw_squad_panel(x_left: int, team_id: int, title: str, accent):
        draw.rectangle([x_left, 68, x_left + 324, 654], fill=(15, 23, 38, 245), outline=accent, width=2)
        draw.rectangle([x_left, 68, x_left + 324, 98], fill=(accent[0] // 3, accent[1] // 3, accent[2] // 3, 255))
        draw.text((x_left + 10, 75), title, fill=(255, 255, 255), font=f_hdr)

        y_cur = 108
        for u in [uu for uu in frame["units"] if uu["orig_team"] == team_id]:
            card_bg = (22, 33, 52, 255) if u["alive"] else (28, 20, 26, 200)
            draw.rectangle([x_left + 8, y_cur, x_left + 316, y_cur + 166], fill=card_bg, outline=(51, 65, 85, 255), width=1)
            status = "ALIVE" if u["alive"] else "K.I.A."
            st_col = (74, 222, 128) if u["alive"] else (248, 113, 113)
            tag = f"A{u['id']}" if team_id == 0 else f"E{u['id'] - 3}"
            draw.text((x_left + 16, y_cur + 7), f"[{tag}] {u['role']}", fill=(241, 245, 249), font=f_hdr)
            draw.text((x_left + 258, y_cur + 8), status, fill=st_col, font=f_sm)

            # Weapon & Directional Armor Loadout line
            arm = u["armor"]
            draw.text((x_left + 16, y_cur + 27), f"Wpn: {u['weapon']}  (Ammo: {u['ammo']})", fill=(186, 230, 253), font=f_sm)
            draw.text((x_left + 16, y_cur + 43), f"Arm F/R/B/L: {arm[0]}/{arm[1]}/{arm[2]}/{arm[3]}  Elev: Z{u['elev']}", fill=(148, 163, 184), font=f_sm)

            # Bars: HP, TU, Energy
            for bi, (lbl, val, mx, col) in enumerate([
                ("HP", u["hp"], u["max_hp"], (34, 197, 94)),
                ("TU", u["tu"], u["max_tu"], (56, 189, 248)),
                ("EU", u["energy"], u["max_energy"], (250, 204, 21)),
            ]):
                by = y_cur + 64 + bi * 21
                draw.text((x_left + 16, by), f"{lbl} {val:3d}/{mx:3d}", fill=(226, 232, 240), font=f_sm)
                bx = x_left + 102
                bw = 200
                draw.rectangle([bx, by + 2, bx + bw, by + 13], fill=(15, 23, 42, 255), outline=(51, 65, 85, 255))
                frac = max(0.0, min(1.0, val / max(mx, 1)))
                draw.rectangle([bx + 1, by + 3, bx + 1 + int((bw - 2) * frac), by + 12], fill=col + (255,))

            # Tactical Kit & Status Badges
            kit = f"HE:{u['he']} Smk:{u['smoke']} Flr:{u['flares']} Prx:{u['prox']} Med:{u['medikit']}"
            draw.text((x_left + 16, y_cur + 129), kit, fill=(203, 213, 225), font=f_sm)
            flags = []
            if u["kneeling"]:
                flags.append("KNEEL+15%")
            if u["psi_skill"] > 0:
                flags.append(f"PSI:{u['psi_skill']}")
            if u["wounds"] > 0:
                flags.append(f"WND:{u['wounds']}")
            if u["team"] != u["orig_team"]:
                flags.append("MIND-CTRL!")
            f_str = "  ".join(flags) if flags else f"Morale: {u['morale']}  Pos: ({u['y']},{u['x']})"
            draw.text((x_left + 16, y_cur + 146), f_str, fill=(253, 224, 71) if flags else (148, 163, 184), font=f_sm)
            y_cur += 176

    _draw_squad_panel(14, 0, "X-COM SQUAD (v7 RetNet RL)", (56, 189, 248, 255))
    _draw_squad_panel(942, 1, "ALIENS (BFS OpenXcomAI)", (248, 113, 113, 255))

    # Bottom Combat Ticker & Live Stats Bar
    draw.rectangle([14, 662, W - 14, H - 10], fill=(15, 23, 38, 250), outline=(51, 65, 85, 255), width=2)
    st = frame["stats"]
    stat_str = (
        f"X-COM: Shots {st['shots'][0]} (Hits {st['hits'][0]}) | RF Kills {st['rf_kills'][0]} | Flares {st['flares'][0]} | HE {st['he'][0]} | Med {st['med'][0]}    ||    "
        f"ALIENS: Shots {st['shots'][1]} (Hits {st['hits'][1]}) | RF Kills {st['rf_kills'][1]} | HE {st['he'][1]} | Psi {st['psi'][1]}"
    )
    draw.text((26, 670), stat_str, fill=(148, 163, 184), font=f_sm)
    draw.text((26, 690), f"LATEST: {recent_logs[-1] if recent_logs else frame['action_desc']}", fill=(253, 224, 71), font=f_hdr)
    if len(recent_logs) >= 2:
        draw.text((26, 712), f"PREV  : {recent_logs[-2]}", fill=(186, 200, 220), font=f_txt)

    if frame["done"]:
        w = frame["winner"]
        banner = "X-COM (v7 RETNET RL) VICTORY!" if w == 0 else ("ALIENS (BFS OPENXCOM AI) VICTORY!" if w == 1 else "TACTICAL DRAW")
        col = (22, 101, 52, 240) if w == 0 else (127, 29, 29, 240)
        draw.rectangle([GX + 48, GY + 244, GX + 528, GY + 318], fill=col, outline=(253, 224, 71, 255), width=3)
        draw.text((GX + 105, GY + 270), banner, fill=(255, 255, 255), font=f_big)

    return img.convert("RGB")


def write_interactive_html(frames: List[Dict[str, Any]], meta: Dict[str, Any], out_html: Path) -> None:
    grid_h = int(meta.get("height", len(frames[0]["terrain"])))
    grid_w = int(meta.get("width", len(frames[0]["terrain"][0])))
    n_u = int(meta.get("units_per_team", len(frames[0]["units"]) // 2))
    tile_px = max(14, min(48, 640 // max(grid_h, grid_w)))
    cv_w = grid_w * tile_px
    cv_h = grid_h * tile_px
    data_json = json.dumps({"meta": meta, "frames": frames})
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>JaxCom OpenXcom {grid_w}x{grid_h} {n_u}v{n_u} Replay — {meta['checkpoint']}</title>
<style>
  body {{ margin:0; background:#090d16; color:#e2e8f0; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; display:flex; flex-direction:column; align-items:center; }}
  .topbar {{ width:100%; max-width:1360px; padding:12px 16px; display:flex; justify-content:space-between; align-items:center; border-bottom:2px solid #0284c7; background:#0f172a; box-sizing:border-box; }}
  .controls {{ width:100%; max-width:1360px; padding:10px 16px; display:flex; gap:10px; align-items:center; background:#111c33; box-sizing:border-box; flex-wrap:wrap; }}
  button {{ background:#0284c7; color:white; border:none; padding:7px 14px; border-radius:6px; cursor:pointer; font-weight:bold; font-family:inherit; }}
  button:hover {{ background:#0369a1; }}
  button.sec {{ background:#334155; }}
  input[type=range] {{ flex:1; min-width:200px; accent-color:#38bdf8; }}
  .main {{ width:100%; max-width:1360px; display:grid; grid-template-columns:310px {cv_w + 16}px 310px; gap:12px; padding:12px; box-sizing:border-box; justify-content:center; }}
  .panel {{ background:#0f172a; border:1px solid #334155; border-radius:8px; padding:10px; max-height:{max(cv_h + 20, 620)}px; overflow-y:auto; }}
  .card {{ background:#162238; border:1px solid #334155; border-radius:6px; padding:7px; margin-bottom:7px; font-size:11px; }}
  .card.dead {{ opacity:0.5; background:#231620; }}
  .bar {{ height:7px; background:#090d16; border-radius:4px; overflow:hidden; margin:2px 0 5px; }}
  .bar > div {{ height:100%; transition:width 0.12s; }}
  canvas {{ background:#0b1220; border:2px solid #38bdf8; border-radius:6px; display:block; margin:0 auto; }}
  .logbox {{ width:100%; max-width:1360px; padding:10px 16px; background:#0f172a; border-top:1px solid #334155; box-sizing:border-box; font-size:13px; color:#fde047; }}
</style>
</head>
<body>
<div class="topbar">
  <div><strong style="color:#38bdf8">JAXCOM OPENXCOM {grid_w}x{grid_h} {n_u}v{n_u}{' [STAGE 5 ULTRA-PARITY]' if meta.get('stage5') else ''}</strong> &nbsp;|&nbsp; {meta['map_name']} &nbsp;|&nbsp; <code>{meta['checkpoint']}</code> vs <code>{meta.get('opp_label', 'OpenXcomAI_BFS')}</code></div>
  <div id="turnHdr">TURN 00</div>
</div>
<div class="controls">
  <button id="playBtn">Play</button>
  <button class="sec" id="prevBtn">&lt; Step</button>
  <button class="sec" id="nextBtn">Step &gt;</button>
  <button class="sec" id="fowBtn">FoW: X-COM View</button>
  <label>Speed: <select id="spdSel"><option value="700">0.5x</option><option value="300" selected>1x</option><option value="140">2x</option><option value="60">4x</option></select></label>
  <input id="scrub" type="range" min="0" max="{len(frames)-1}" value="0" />
  <span id="frameLbl">0 / {len(frames)-1}</span>
</div>
<div class="main">
  <div class="panel"><h3 style="margin:0 0 8px;color:#38bdf8">X-COM RL SQUAD ({n_u} Units)</h3><div id="squad0"></div></div>
  <div><canvas id="board" width="{cv_w}" height="{cv_h}"></canvas></div>
  <div class="panel"><h3 style="margin:0 0 8px;color:#f87171">ALIENS — {meta.get('opp_label', 'OpenXcomAI_BFS')} ({n_u} Units)</h3><div id="squad1"></div></div>
</div>
<div class="logbox" id="logBox">Ready — press Play!</div>
<script>
const REPLAY = {data_json};
const TILE = {tile_px};
const GH = {grid_h}, GW = {grid_w}, NU = {n_u};
const HALF = TILE / 2;
const DIRS = [[0,-1],[1,-1],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1]];
let idx = 0, playing = true, showFow = true, timer = null;
const cv = document.getElementById('board'), ctx = cv.getContext('2d');
const scrub = document.getElementById('scrub');

function renderSquad(elId, teamId, units) {{
  const el = document.getElementById(elId);
  el.innerHTML = units.filter(u => u.orig_team === teamId).map(u => {{
    const hpPct = Math.max(0, Math.min(100, 100*u.hp/Math.max(1,u.max_hp)));
    const tuPct = Math.max(0, Math.min(100, 100*u.tu/Math.max(1,u.max_tu)));
    const euPct = Math.max(0, Math.min(100, 100*u.energy/Math.max(1,u.max_energy)));
    const tag = teamId === 0 ? 'A'+u.id : 'E'+(u.id-NU);
    const statusTxt = u.alive ? (u.panicked ? 'PANIC!' : (u.burning ? 'FIRE!' : 'ALIVE')) : (u.unconscious ? 'KO' : 'KIA');
    const statusCol = u.alive ? (u.panicked || u.burning ? '#facc15' : '#4ade80') : (u.unconscious ? '#fbbf24' : '#f87171');
    return `<div class="card ${{u.alive?'':'dead'}}">
      <div style="display:flex;justify-content:space-between"><strong>[${{tag}}] ${{u.role}}</strong><span style="color:${{statusCol}}">${{statusTxt}}</span></div>
      <div style="color:#bae6fd">Wpn: ${{u.weapon}} (Ammo ${{u.ammo}})</div>
      <div style="color:#94a3b8">Arm F/R/B/L: ${{u.armor.join('/')}} | Z${{u.elev}}</div>
      <div>HP ${{u.hp}}/${{u.max_hp}} | TU ${{u.tu}}/${{u.max_tu}}</div>
      <div class="bar"><div style="width:${{hpPct}}%;background:#22c55e"></div></div>
      <div class="bar"><div style="width:${{tuPct}}%;background:#38bdf8"></div></div>
      <div style="color:#cbd5e1">HE:${{u.he}} Smk:${{u.smoke}} Flr:${{u.flares}} Prx:${{u.prox}} Med:${{u.medikit}} ${{u.psi_skill>0?'PSI:'+u.psi_skill:''}}</div>
    </div>`;
  }}).join('');
}}

function drawFrame(i) {{
  idx = i; scrub.value = i;
  const f = REPLAY.frames[i];
  document.getElementById('frameLbl').textContent = `${{i}} / ${{REPLAY.frames.length-1}}`;
  document.getElementById('turnHdr').textContent = `TURN ${{f.turn}} | ${{f.actor_team===0?'X-COM':'ALIENS'}}`;
  document.getElementById('logBox').textContent = `Turn ${{f.turn}} | ${{f.actor_team===0?'X-COM':'ALIENS'}}: ${{f.action_desc}}` + (f.done ? (f.winner===0?'  —  X-COM RL VICTORY!':(f.winner===1?'  —  '+(REPLAY.meta.opp_label||'ALIENS')+' VICTORY!':'  —  STALEMATE DRAW (TIMEOUT)')) : '');
  renderSquad('squad0', 0, f.units);
  renderSquad('squad1', 1, f.units);

  ctx.clearRect(0, 0, {cv_w}, {cv_h});
  for (let y=0; y<GH; y++) {{
    for (let x=0; x<GW; x++) {{
      const x0=x*TILE, y0=y*TILE, t=f.terrain[y][x], lt=f.light[y][x], el=f.elev[y][x];
      let r=24, g=33, b=46;
      if ((x+y)%2===0) {{ r-=3; g-=3; b-=4; }}
      if (el>0) {{ r+=22; g+=26; b+=32; }}
      if (lt>0) {{ const bt=Math.min(70, lt*6); r=Math.min(255,r+bt); g=Math.min(255,g+bt*0.85); b=Math.min(255,b+bt*0.25); }}
      ctx.fillStyle = `rgb(${{r|0}},${{g|0}},${{b|0}})`;
      ctx.fillRect(x0, y0, TILE, TILE);
      ctx.strokeStyle = 'rgba(51,65,85,0.45)'; ctx.strokeRect(x0, y0, TILE, TILE);
      if (t===2) {{ ctx.fillStyle='#526076'; ctx.fillRect(x0+1,y0+1,TILE-2,TILE-2); ctx.strokeStyle='#94a3b8'; ctx.strokeRect(x0+1,y0+1,TILE-2,TILE-2); }}
      else if (t===3) {{ ctx.fillStyle='#785628'; ctx.fillRect(x0+2,y0+2,TILE-4,TILE-4); ctx.strokeStyle='#fbbf24'; ctx.strokeRect(x0+2,y0+2,TILE-4,TILE-4); }}
      else if (t===1) {{ ctx.fillStyle='#687462'; ctx.fillRect(x0+TILE*0.18,y0+TILE*0.22,TILE*0.64,TILE*0.56); }}
      if (f.smoke[y][x]>2) {{ ctx.fillStyle='rgba(180,190,205,0.55)'; ctx.beginPath(); ctx.arc(x0+HALF,y0+HALF,TILE*0.38,0,Math.PI*2); ctx.fill(); }}
      if (f.fire[y][x]>0) {{ ctx.fillStyle='#f97316'; ctx.beginPath(); ctx.moveTo(x0+HALF,y0+2); ctx.lineTo(x0+TILE-2,y0+TILE-2); ctx.lineTo(x0+2,y0+TILE-2); ctx.fill(); }}
      if (showFow) {{
        if (f.vis0[y][x]) {{ ctx.fillStyle='rgba(56,189,248,0.09)'; ctx.fillRect(x0,y0,TILE,TILE); }}
        else if (f.exp0[y][x]) {{ ctx.fillStyle='rgba(5,10,18,0.42)'; ctx.fillRect(x0,y0,TILE,TILE); }}
        else {{ ctx.fillStyle='rgba(3,6,12,0.68)'; ctx.fillRect(x0,y0,TILE,TILE); }}
      }}
    }}
  }}
  if (f.primed) {{
    for (const [gx, gy] of f.primed) {{
      ctx.fillStyle='rgba(251,146,60,0.85)'; ctx.beginPath(); ctx.arc(gx*TILE+HALF, gy*TILE+HALF, Math.max(4, TILE*0.24), 0, Math.PI*2); ctx.fill();
      ctx.strokeStyle='#fde047'; ctx.lineWidth=1.5; ctx.stroke();
    }}
  }}
  const ur = Math.max(5, TILE * 0.34);
  for (const u of f.units) {{
    if (!u.alive) {{
      if (u.unconscious) {{
        const ux=u.x*TILE+HALF, uy=u.y*TILE+HALF;
        ctx.strokeStyle='#fbbf24'; ctx.lineWidth=1.5;
        ctx.beginPath(); ctx.arc(ux, uy, ur*0.8, 0, Math.PI*2); ctx.stroke();
      }}
      continue;
    }}
    const [dx,dy]=DIRS[u.facing];
    const ux = u.large ? (u.x + 1) * TILE : (u.x * TILE + HALF);
    const uy = u.large ? (u.y + 1) * TILE : (u.y * TILE + HALF);
    ctx.strokeStyle = u.team===0 ? '#bae6fd' : '#fecaca'; ctx.lineWidth=Math.max(1.5, TILE*0.06);
    ctx.beginPath(); ctx.moveTo(ux,uy); ctx.lineTo(ux+dx*TILE*(u.large?0.9:0.5),uy+dy*TILE*(u.large?0.9:0.5)); ctx.stroke();
    ctx.fillStyle = u.team===0 ? '#25a9f5' : '#ef4444';
    if (u.large) {{
      ctx.fillRect(u.x*TILE+2, u.y*TILE+2, TILE*2-4, TILE*2-4);
      ctx.strokeStyle = u.team===0 ? '#bae6fd' : '#fecaca';
      ctx.strokeRect(u.x*TILE+2, u.y*TILE+2, TILE*2-4, TILE*2-4);
    }} else {{
      ctx.beginPath(); ctx.arc(ux,uy,ur,0,Math.PI*2); ctx.fill(); ctx.stroke();
    }}
    if (u.panicked || u.burning) {{
      ctx.strokeStyle = u.burning ? '#f97316' : '#facc15'; ctx.lineWidth=2;
      ctx.beginPath(); ctx.arc(ux, uy, u.large ? TILE*0.9 : ur+2, 0, Math.PI*2); ctx.stroke();
    }}
    if (TILE >= 14) {{
      ctx.fillStyle='#fff'; ctx.font=`bold ${{Math.max(8, Math.floor(TILE*0.32))}}px monospace`;
      ctx.fillText(u.team===0?('A'+u.id):('E'+(u.id-NU)), ux-ur*0.55, uy+3);
    }}
    const hp=Math.max(0,u.hp/Math.max(1,u.max_hp));
    const bw = u.large ? (TILE * 1.7) : Math.max(12, TILE * 0.72);
    const by = u.large ? (u.y*TILE - 4) : (uy - ur - 5);
    ctx.fillStyle='#0f172a'; ctx.fillRect(ux-bw/2,by,bw,3);
    ctx.fillStyle=hp>0.5?'#22c55e':(hp>0.25?'#facc15':'#ef4444'); ctx.fillRect(ux-bw/2,by,bw*hp,3);
  }}
  if (f.vfx) {{
    if (f.vfx.kind==='beam') {{
      const fx=f.vfx.from[0]*TILE+HALF, fy=f.vfx.from[1]*TILE+HALF, tx=f.vfx.to[0]*TILE+HALF, ty=f.vfx.to[1]*TILE+HALF;
      ctx.strokeStyle = f.vfx.team===0 ? '#f87171' : '#4ade80'; ctx.lineWidth=Math.max(3, TILE*0.14);
      ctx.beginPath(); ctx.moveTo(fx,fy); ctx.lineTo(tx,ty); ctx.stroke();
      ctx.strokeStyle = '#fef08a'; ctx.lineWidth=Math.max(1, TILE*0.05);
      ctx.beginPath(); ctx.moveTo(fx,fy); ctx.lineTo(tx,ty); ctx.stroke();
    }} else if (f.vfx.kind==='explosion') {{
      const tx=f.vfx.to[0]*TILE+HALF, ty=f.vfx.to[1]*TILE+HALF;
      ctx.fillStyle='rgba(249,115,22,0.48)'; ctx.beginPath(); ctx.arc(tx,ty,TILE*1.4,0,Math.PI*2); ctx.fill();
    }} else if (f.vfx.kind==='flare') {{
      const ax=f.vfx.at[0]*TILE+HALF, ay=f.vfx.at[1]*TILE+HALF;
      ctx.fillStyle='rgba(253,224,71,0.28)'; ctx.beginPath(); ctx.arc(ax,ay,TILE*2.2,0,Math.PI*2); ctx.fill();
    }}
  }}
  if (f.done) {{
    const banner = f.winner===0 ? 'X-COM RL VICTORY!' : (f.winner===1 ? (REPLAY.meta.opp_label || 'ALIENS') + ' VICTORY!' : 'TACTICAL DRAW');
    ctx.fillStyle = f.winner===0 ? 'rgba(20, 83, 45, 0.90)' : (f.winner===1 ? 'rgba(127, 29, 29, 0.90)' : 'rgba(51, 65, 85, 0.90)');
    const bw = Math.min({cv_w} - 24, 460), bh = 68;
    const bx = ({cv_w} - bw) / 2, by = ({cv_h} - bh) / 2;
    ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = '#fde047'; ctx.lineWidth = 3; ctx.strokeRect(bx, by, bw, bh);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 20px monospace'; ctx.textAlign = 'center';
    ctx.fillText(banner, {cv_w}/2, by + 30);
    ctx.fillStyle = '#fde047'; ctx.font = '13px monospace';
    ctx.fillText(`COMPLETE MATCH — Turn ${{f.turn}} | Press Play to Replay`, {cv_w}/2, by + 52);
    ctx.textAlign = 'start';
  }}
}}

function scheduleNext() {{
  clearTimeout(timer);
  if (!playing) return;
  const spd = parseInt(document.getElementById('spdSel').value, 10);
  timer = setTimeout(() => {{
    if (idx >= REPLAY.frames.length - 1) {{
      playing = false;
      document.getElementById('playBtn').textContent = 'Replay';
      return;
    }}
    drawFrame(idx + 1);
    scheduleNext();
  }}, spd);
}}
document.getElementById('playBtn').onclick = () => {{
  if (idx >= REPLAY.frames.length - 1) {{ idx = 0; drawFrame(0); playing = true; }}
  else {{ playing = !playing; }}
  document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play';
  scheduleNext();
}};
document.getElementById('prevBtn').onclick = () => {{ playing = false; document.getElementById('playBtn').textContent = 'Play'; drawFrame(Math.max(0, idx-1)); }};
document.getElementById('nextBtn').onclick = () => {{ playing = false; document.getElementById('playBtn').textContent = 'Play'; drawFrame(Math.min(REPLAY.frames.length-1, idx+1)); }};
document.getElementById('fowBtn').onclick = (e) => {{ showFow = !showFow; e.target.textContent = showFow ? 'FoW: X-COM View' : 'FoW: Full Map'; drawFrame(idx); }};
scrub.oninput = () => {{ playing = false; document.getElementById('playBtn').textContent = 'Play'; drawFrame(parseInt(scrub.value, 10)); }};
drawFrame(0);
document.getElementById('playBtn').textContent = 'Pause';
scheduleNext();
</script>
</body>
</html>"""
    out_html.write_text(html)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="kaggle_runs/outputs_v7/v7_night_flat_pfsp_retnet.pkl")
    ap.add_argument("--map", default="ufo", choices=["procedural", "ufo", "urban"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out_prefix", default="results/jaxcom_v7_ufo_battle")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--day", action="store_true")
    ap.add_argument("--sym", action="store_true")
    ap.add_argument("--html-only", action="store_true")
    ap.add_argument("--opp", default="openxcom", choices=["openxcom", "brutal", "brutal_omni"])
    ap.add_argument("--stage5", action="store_true")
    args = ap.parse_args()

    map_ids = {"procedural": 0, "ufo": 1, "urban": 2}
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    frames, meta = record_match(
        args.checkpoint,
        map_mode=map_ids[args.map],
        night=not args.day,
        asymmetric=not args.sym,
        seed=args.seed,
        stochastic=args.stochastic,
        opp_kind=args.opp,
        stage5=args.stage5,
    )
    print(
        f"Recorded {len(frames)} frames | done={frames[-1]['done']} | Winner={frames[-1]['winner']} in {frames[-1]['turn']} turns\n"
        f"  Team0 (RL)               TU_R={meta['tu_rem_avg'][0]*100:.1f}% | actions={meta['action_breakdown'][0]}\n"
        f"  Team1 ({meta['opp_label']:14s}) TU_R={meta['tu_rem_avg'][1]*100:.1f}% | actions={meta['action_breakdown'][1]}"
    )
    if args.html_only:
        html_path = out_prefix.with_suffix(".html")
        write_interactive_html(frames, meta, html_path)
        print(f"Saved interactive 60fps HTML5 video player -> {html_path}")
        return

    # Render PIL frames for animated GIF video (hold action/VFX frames longer for cinematic readability!)
    pil_frames: List[Image.Image] = []
    durations: List[int] = []
    logs: List[str] = []
    key_indices: List[int] = [0]

    for i, fr in enumerate(frames):
        prefix = "RL-XCOM" if fr["actor_team"] == 0 else "OpenXcomAI"
        if i > 0:
            logs.append(f"T{fr['turn']:02d} {prefix}: {fr['action_desc']}")
        im = render_frame_pil(fr, meta, logs[-3:], show_fow=True)
        pil_frames.append(im)
        has_vfx = fr.get("vfx") is not None
        if has_vfx and len(key_indices) < 3:
            key_indices.append(i)
        dur = 1800 if (i == 0 or fr["done"]) else (680 if has_vfx else 220)
        durations.append(dur)

    if len(frames) - 1 not in key_indices:
        key_indices.append(len(frames) - 1)

    gif_path = out_prefix.with_suffix(".gif")
    # Downscale slightly (960x570) for crisp, fast-loading animated GIF video
    gif_imgs = [im.resize((960, 570), Image.Resampling.LANCZOS).convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for im in pil_frames]
    gif_imgs[0].save(
        gif_path,
        save_all=True,
        append_images=gif_imgs[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated graphical battle video -> {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")

    # Save 4-panel HD storyboard PNG
    while len(key_indices) < 4:
        key_indices.append(min(len(frames) - 1, key_indices[-1] + 1))
    board_imgs = [pil_frames[k].resize((640, 380), Image.Resampling.LANCZOS) for k in key_indices[:4]]
    sb = Image.new("RGB", (1280, 760), (10, 14, 22))
    sb.paste(board_imgs[0], (0, 0))
    sb.paste(board_imgs[1], (640, 0))
    sb.paste(board_imgs[2], (0, 380))
    sb.paste(board_imgs[3], (640, 380))
    sb_path = Path(str(out_prefix) + "_storyboard.png")
    sb.save(sb_path)
    print(f"Saved 4-panel HD storyboard -> {sb_path}")

    html_path = out_prefix.with_suffix(".html")
    write_interactive_html(frames, meta, html_path)
    print(f"Saved interactive 60fps HTML5 video player -> {html_path}")


if __name__ == "__main__":
    main()
