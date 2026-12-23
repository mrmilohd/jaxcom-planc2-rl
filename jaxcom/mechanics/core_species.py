"""Core v4 Alien Species Roster (stats-only, OpenXcom xcom1 rules).

OpenXcom C++ & rules references (~/autoresearch/jxaudit/SupSuper_OpenXcom):
  - `BattleUnit.cpp:177-180, 230-250` (`BattleUnit::BattleUnit(Unit*, ...)`):
    Alien units initialize their base stats directly from `units.rul`
    (`_stats = *unit->getStats()`) and their 4-side + under armor directly from
    `armors.rul` (`_maxArmor[SIDE_FRONT/LEFT/RIGHT/REAR/UNDER]`), followed by
    difficulty adjustment (`adjustStats(*adjustment)` at `BattleUnit.cpp:236-239`).
  - `bin/standard/xcom1/units.rul`:
      * `STR_SECTOID_SOLDIER`  (lines 151-166): TU=54, HP=30, React=63, Firing=52, Bravery=80, Stamina=90, Throw=58
      * `STR_FLOATER_SOLDIER`  (lines 311-326): TU=50, HP=35, React=50, Firing=50, Bravery=80, Stamina=90, Throw=58
      * `STR_SNAKEMAN_SOLDIER` (lines 479-494): TU=40, HP=45, React=45, Firing=58, Bravery=80, Stamina=80, Throw=65
      * `STR_MUTON_SOLDIER`    (lines 619-634): TU=56, HP=125, React=60, Firing=54, Bravery=80, Stamina=90, Throw=62
  - `bin/standard/xcom1/armors.rul`:
      * `STR_NONE_UC`      (lines 12-15):   front=12, side=8,  rear=5,  under=2
      * `SECTOID_ARMOR0`   (lines 105-108): front=4,  side=3,  rear=2,  under=2
      * `FLOATER_ARMOR0`   (lines 125-128): front=8,  side=6,  rear=4,  under=12
      * `SNAKEMAN_ARMOR0`  (lines 370-373): front=20, side=18, rear=16, under=12
      * `MUTON_ARMOR0`     (lines 436-439): front=20, side=20, rear=20, under=10

Scope:
  - Stats only (TU, HP, reactions, firing accuracy, directional armor, bravery,
    stamina, throwing); NO special abilities (no flight, no psi, no 2x2 footprint,
    no zombification, no death blasts).
  - Supports both asymmetric X-COM vs Aliens (`core_v4_species`) and mirrored
    fair-play squads (`core_v4_species_fair` / `core_species_mirrored=True`).
  - Applied once at `reset()` -> 0 added jaxpr equations in `step()` (0.0% per-step overhead).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

# Species IDs for Core v4 (0 = X-COM Soldier keeping standard random soldier rolls; 1..4 = OpenXcom alien soldiers)
CORE_SPECIES_SOLDIER = 0
CORE_SPECIES_SECTOID = 1
CORE_SPECIES_FLOATER = 2
CORE_SPECIES_SNAKEMAN = 3
CORE_SPECIES_MUTON = 4

CORE_SPECIES_NAMES: tuple[str, ...] = (
    "soldier",
    "sectoid",
    "floater",
    "snakeman",
    "muton",
)

# Exact OpenXcom xcom1/units.rul stats indexed by CORE_SPECIES_* (index 0 is placeholder; soldiers use rolled stats)
#                                        (Soldier, Sectoid, Floater, Snakeman, Muton)
CORE_SPECIES_TU: tuple[int, ...] =       (55,      54,      50,      40,       56)
CORE_SPECIES_HP: tuple[int, ...] =       (35,      30,      35,      45,       125)
CORE_SPECIES_REACT: tuple[int, ...] =    (45,      63,      50,      45,       60)
CORE_SPECIES_FIRING: tuple[int, ...] =   (55,      52,      50,      58,       54)
CORE_SPECIES_BRAVERY: tuple[int, ...] =  (60,      80,      80,      80,       80)
CORE_SPECIES_STAMINA: tuple[int, ...] =  (60,      90,      90,      80,       90)
CORE_SPECIES_THROWING: tuple[int, ...] = (65,      58,      58,      65,       62)

# Exact OpenXcom xcom1/armors.rul directional armor (front, right, rear, left)
CORE_SPECIES_ARMOR: tuple[tuple[int, int, int, int], ...] = (
    (12, 8, 5, 8),     # STR_NONE_UC    (armors.rul:12-15)
    (4, 3, 2, 3),      # SECTOID_ARMOR0 (armors.rul:105-108)
    (8, 6, 4, 6),      # FLOATER_ARMOR0 (armors.rul:125-128)
    (20, 18, 16, 18),  # SNAKEMAN_ARMOR0 (armors.rul:370-373)
    (20, 20, 20, 20),  # MUTON_ARMOR0   (armors.rul:436-439)
)

# Balanced mixed alien squad compositions by team size
DEFAULT_ALIEN_ROSTER_BY_SIZE: dict[int, tuple[int, ...]] = {
    4: (CORE_SPECIES_SECTOID, CORE_SPECIES_FLOATER, CORE_SPECIES_SNAKEMAN, CORE_SPECIES_MUTON),
    6: (
        CORE_SPECIES_SECTOID, CORE_SPECIES_SECTOID,
        CORE_SPECIES_FLOATER, CORE_SPECIES_FLOATER,
        CORE_SPECIES_SNAKEMAN, CORE_SPECIES_MUTON,
    ),
    8: (
        CORE_SPECIES_SECTOID, CORE_SPECIES_SECTOID,
        CORE_SPECIES_FLOATER, CORE_SPECIES_FLOATER,
        CORE_SPECIES_SNAKEMAN, CORE_SPECIES_SNAKEMAN,
        CORE_SPECIES_MUTON, CORE_SPECIES_MUTON,
    ),
}


def default_alien_roster(units_per_team: int) -> tuple[int, ...]:
    """Return balanced 4-species alien roster of length `units_per_team`."""
    if units_per_team in DEFAULT_ALIEN_ROSTER_BY_SIZE:
        return DEFAULT_ALIEN_ROSTER_BY_SIZE[units_per_team]
    pat = (CORE_SPECIES_SECTOID, CORE_SPECIES_FLOATER, CORE_SPECIES_SNAKEMAN, CORE_SPECIES_MUTON)
    return tuple(pat[i % len(pat)] for i in range(units_per_team))


def register_core_species_presets(
    core_presets: dict[str, dict[str, Any]],
    core_preset_aliases: dict[str, str],
    default_squad_by_size: dict[int, tuple[int, ...]],
) -> None:
    """Append-only registration of Core v4 alien species presets."""
    core_presets["core_v4_species"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "extra_flags": frozenset({"enable_core_species"}),
        "core_species_mirrored": False,
    }
    core_presets["core_v4_species_fair"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "extra_flags": frozenset({"enable_core_species"}),
        "core_species_mirrored": True,
    }
    core_preset_aliases["v4_species"] = "core_v4_species"
    core_preset_aliases["v4_species_fair"] = "core_v4_species_fair"


def apply_core_species_preset_kw(kw: dict[str, Any], spec: dict[str, Any]) -> None:
    """Populate `core_species_*` preset defaults in `make_core_params`."""
    if "core_species_mirrored" in spec:
        kw["core_species_mirrored"] = bool(spec["core_species_mirrored"])
    if "core_species_team0" in spec:
        kw["core_species_team0"] = tuple(int(s) for s in spec["core_species_team0"])
    if "core_species_team1" in spec:
        kw["core_species_team1"] = tuple(int(s) for s in spec["core_species_team1"])


def _norm_roster(roster: tuple[int, ...], n: int, fallback: tuple[int, ...]) -> tuple[int, ...]:
    if len(roster) == n:
        return roster
    if len(roster) > 0:
        return tuple(roster[i % len(roster)] for i in range(n))
    return fallback


def apply_core_species_stats(
    n: int,
    params,
    unit_max_hp: jnp.ndarray,
    unit_max_tu: jnp.ndarray,
    unit_reactions: jnp.ndarray,
    unit_firing: jnp.ndarray,
    unit_armor: jnp.ndarray,
    hp_mult_u: jnp.ndarray,
    stat_mult_u: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Apply OpenXcom alien species stats at `reset()` when `params.enable_core_species` is True.

    Returns:
      (unit_max_hp, unit_max_tu, unit_reactions, unit_firing, unit_armor,
       unit_species, unit_bravery, unit_max_energy, unit_throwing)
    """
    alien_def = default_alien_roster(n)
    human_def = tuple(CORE_SPECIES_SOLDIER for _ in range(n))

    sp1 = _norm_roster(params.core_species_team1, n, alien_def)
    if params.core_species_mirrored:
        sp0 = _norm_roster(params.core_species_team0, n, sp1)
    else:
        sp0 = _norm_roster(params.core_species_team0, n, human_def)

    sp_ids = jnp.array(list(sp0) + list(sp1), dtype=jnp.int32)
    is_alien = sp_ids > 0

    tu_tbl = jnp.array(CORE_SPECIES_TU, dtype=jnp.int32)
    hp_tbl = jnp.array(CORE_SPECIES_HP, dtype=jnp.int32)
    react_tbl = jnp.array(CORE_SPECIES_REACT, dtype=jnp.int32)
    fire_tbl = jnp.array(CORE_SPECIES_FIRING, dtype=jnp.int32)
    brav_tbl = jnp.array(CORE_SPECIES_BRAVERY, dtype=jnp.int32)
    stam_tbl = jnp.array(CORE_SPECIES_STAMINA, dtype=jnp.int32)
    throw_tbl = jnp.array(CORE_SPECIES_THROWING, dtype=jnp.int32)
    armor_tbl = jnp.array(CORE_SPECIES_ARMOR, dtype=jnp.int32)

    # Apply OpenXcom difficulty stat scaling (BattleUnit.cpp:236-239)
    sp_hp = jnp.maximum(jnp.int32(10), jnp.round(hp_tbl[sp_ids].astype(jnp.float32) * hp_mult_u).astype(jnp.int32))
    sp_tu = jnp.maximum(jnp.int32(25), jnp.round(tu_tbl[sp_ids].astype(jnp.float32) * stat_mult_u).astype(jnp.int32))
    sp_react = jnp.maximum(jnp.int32(15), jnp.round(react_tbl[sp_ids].astype(jnp.float32) * stat_mult_u).astype(jnp.int32))
    sp_fire = jnp.maximum(jnp.int32(25), jnp.round(fire_tbl[sp_ids].astype(jnp.float32) * stat_mult_u).astype(jnp.int32))

    out_hp = jnp.where(is_alien, sp_hp, unit_max_hp)
    out_tu = jnp.where(is_alien, sp_tu, unit_max_tu)
    out_react = jnp.where(is_alien, sp_react, unit_reactions)
    out_fire = jnp.where(is_alien, sp_fire, unit_firing)
    out_armor = jnp.where(is_alien[:, None], armor_tbl[sp_ids], unit_armor)
    out_brav = jnp.where(is_alien, brav_tbl[sp_ids], jnp.int32(60))
    out_energy = jnp.where(is_alien, stam_tbl[sp_ids], jnp.int32(60))
    out_throw = jnp.where(is_alien, throw_tbl[sp_ids], jnp.int32(65))
    return out_hp, out_tu, out_react, out_fire, out_armor, sp_ids.astype(jnp.int8), out_brav, out_energy, out_throw
