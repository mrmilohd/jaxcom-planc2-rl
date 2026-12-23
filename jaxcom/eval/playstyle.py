"""Playstyle Clustering, Trajectory Diversity (TrajeDi), and Strategy Archetype Discovery.

Implements behavioral space analysis from:
- Xu & Dang (Scientific Reports, 2025): clustering behavioral trajectories into tactical archetypes
- Lupu et al. (ICML 2021, TrajeDi) & Parker-Holder et al. (NeurIPS 2020, DvD): diversity metrics
- Cilan & Ozgovde (IEEE Trans. Games, 2026, UBCL): interpretable N-D playstyle coordinates
"""

from __future__ import annotations

from typing import Dict, Any, List
import numpy as np


PLAYSTYLE_FEATURES = [
    "cover_end_pct",
    "kneel_pct",
    "flank_pct",
    "tu_reserved_pct",
    "reaction_shots",
    "snap_pct",
    "aimed_pct",
    "auto_pct",
    "he_thrown",
    "smoke_thrown",
    "focus_fire",
    "tiles_moved",
]


def extract_playstyle_matrix(profiles: Dict[str, Dict[str, float]]) -> tuple[List[str], np.ndarray]:
    """Convert policy behavioral profiles dict into standardized (M, D) playstyle matrix."""
    names = list(profiles.keys())
    raw = np.array(
        [[float(profiles[n].get(k, 0.0)) for k in PLAYSTYLE_FEATURES] for n in names],
        dtype=np.float64,
    )
    mean = np.mean(raw, axis=0, keepdims=True)
    std = np.std(raw, axis=0, keepdims=True) + 1e-8
    normed = (raw - mean) / std
    return names, normed


def compute_behavioral_diversity(profiles: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Compute pairwise Euclidean playstyle distance matrix, DvD-style log-det diversity,
    and 2D PCA coordinates + archetype labels for every evaluated policy."""
    names, z = extract_playstyle_matrix(profiles)
    m = len(names)
    if m < 2:
        return {"names": names, "dist_matrix": np.zeros((m, m)), "dvd_score": 0.0, "pca_2d": np.zeros((m, 2)), "archetypes": {}}

    # Pairwise behavioral distances
    diff = z[:, None, :] - z[None, :, :]
    dist_mat = np.sqrt(np.sum(diff ** 2, axis=-1))

    # Effective Diversity (Parker-Holder et al., NeurIPS 2020): log det(K) with RBF kernel
    kernel = np.exp(-0.5 * (dist_mat ** 2) / max(z.shape[1], 1))
    sign, logdet = np.linalg.slogdet(kernel + 1e-4 * np.eye(m))
    dvd_score = float(logdet if sign > 0 else 0.0)

    # 2D PCA projection via SVD for playstyle map visualization
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    pca_2d = u[:, :2] * s[:2] if z.shape[1] >= 2 else np.pad(u[:, :1] * s[:1], ((0, 0), (0, 1)))

    # Automatic human-readable tactical archetype tagging based on dominant behavior axes
    archetypes = {}
    for n in names:
        p = profiles[n]
        tags = []
        if p.get("tu_reserved_pct", 0.0) >= 0.25 and p.get("reaction_shots", 0.0) >= 1.5:
            tags.append("Overwatch/Ambush")
        if p.get("cover_end_pct", 0.0) >= 0.65:
            tags.append("Cover-Disciplined")
        if p.get("kneel_pct", 0.0) >= 0.30:
            tags.append("Marksman/Kneeling")
        if p.get("flank_pct", 0.0) >= 0.45:
            tags.append("Flanker")
        if p.get("he_thrown", 0.0) >= 0.8 or p.get("cover_destroyed", 0.0) >= 0.5:
            tags.append("Breacher/Grenadier")
        if p.get("smoke_thrown", 0.0) >= 0.5:
            tags.append("Smoke-Tactician")
        if p.get("auto_pct", 0.0) >= 0.45 and p.get("cover_end_pct", 0.0) < 0.5:
            tags.append("Aggressive-Rusher")
        archetypes[n] = " + ".join(tags) if tags else "Balanced/Generalist"

    return {
        "names": names,
        "dist_matrix": dist_mat,
        "mean_pairwise_dist": float(np.sum(dist_mat) / max(m * (m - 1), 1)),
        "dvd_score": dvd_score,
        "pca_2d": pca_2d,
        "archetypes": archetypes,
    }
