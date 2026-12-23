"""ASCII & Matplotlib visualizers for OpenXcom Skirmish replays and cross-policy research plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jaxcom.state import EnvState, TILE_HALF_COVER, TILE_FULL_WALL

_DIR_ARROWS = ["^", "/", ">", "\\", "v", "/", "<", "\\"]


def render_ascii(state: EnvState, team_view: int = -1) -> str:
    """Render current tactical board to readable ASCII (team_view=-1 shows full map)."""
    terrain = np.asarray(state.terrain)
    h, w = terrain.shape
    vis = np.asarray(state.visible[team_view]) if team_view in (0, 1) else np.ones((h, w), dtype=bool)
    exp = np.asarray(state.explored[team_view]) if team_view in (0, 1) else np.ones((h, w), dtype=bool)
    ugrid = np.asarray(state.unit_grid)
    u_team = np.asarray(state.unit_team)
    u_alive = np.asarray(state.unit_alive)
    u_face = np.asarray(state.unit_facing)

    lines = [f"Turn={int(state.turn_count)} Active=T{int(state.active_team)} Step={int(state.total_steps)}"]
    for y in range(h):
        row = []
        for x in range(w):
            uid = int(ugrid[y, x])
            if uid >= 0 and u_alive[uid] and (vis[y, x] or u_team[uid] == team_view or team_view == -1):
                tag = "X" if u_team[uid] == 0 else "A"
                row.append(f"{tag}{_DIR_ARROWS[int(u_face[uid])]}")
            elif not exp[y, x]:
                row.append("??")
            else:
                t = int(terrain[y, x])
                if t == TILE_FULL_WALL:
                    row.append("##")
                elif t == TILE_HALF_COVER:
                    row.append("==")
                else:
                    row.append(".." if vis[y, x] else "  ")
        lines.append(" ".join(row))
    return "\n".join(lines)


def plot_training_curves(
    histories: Dict[str, List[Dict[str, float]]],
    save_path: str | Path,
    title: str = "OpenXcom-JAX Emergent Tactical Behavior Curves",
) -> None:
    """Plot win rate + emergent tactical curves across training updates for multiple regimes."""
    metrics = [
        ("win", "Win Rate"),
        ("cover_end_pct", "Cover Usage at Turn End"),
        ("kneel_pct", "Kneel Shot % (+15% Acc)"),
        ("flank_pct", "Flank Shot % (Side/Rear)"),
        ("tu_reserved_pct", "TU Reserved at Turn End (Overwatch)"),
        ("reaction_kills", "Reaction Fire Kills / Ep"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for ax, (key, label) in zip(axes.flat, metrics):
        for name, hist in histories.items():
            xs = [h["env_steps"] / 1e6 for h in hist]
            ys = [h.get(key, 0.0) for h in hist]
            ax.plot(xs, ys, label=name, linewidth=2.0)
        ax.set_title(label)
        ax.set_xlabel("Env Steps (M)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cross_play_summary(
    cross_play: Dict[str, Any],
    save_path: str | Path,
    title: str = "OpenXcom-JAX Cross-Play Payoff Matrix & Behavioral Fingerprint",
) -> None:
    """Plot MxM payoff heatmap alongside Elo/Nash/alpha-Rank and tactical fingerprint bars."""
    names = cross_play["names"]
    payoff = cross_play["payoff"]
    elo = cross_play["elo"]
    nash = cross_play["nash"]
    arank = cross_play["alpha_rank"]
    profiles = cross_play["profiles"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # 1. Payoff Matrix Heatmap
    ax = axes[0]
    im = ax.imshow(payoff, cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_title("Row vs Col Score (Win + 0.5 Draw)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{payoff[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 2. Game-Theoretic Rankings (Nash & alpha-Rank + Elo annotations)
    ax = axes[1]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, nash, width=w, label="Nash Support")
    ax.bar(x + w / 2, arank, width=w, label="alpha-Rank")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(Elo {e:.0f})" for n, e in zip(names, elo)], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Game-Theoretic Equilibrium Mass")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # 3. Emergent Tactical Behavior Comparison
    ax = axes[2]
    beh_keys = ["cover_end_pct", "kneel_pct", "flank_pct", "tu_reserved_pct"]
    beh_labels = ["Cover%", "Kneel%", "Flank%", "TU_Res%"]
    bx = np.arange(len(beh_keys))
    bw = 0.8 / max(len(names), 1)
    for idx, n in enumerate(names):
        vals = [profiles[n].get(k, 0.0) for k in beh_keys]
        ax.bar(bx + (idx - len(names) / 2 + 0.5) * bw, vals, width=bw, label=n)
    ax.set_xticks(bx)
    ax.set_xticklabels(beh_labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Tactical Playstyle Fingerprint")
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
