"""Core v4 X-COM Armor Tiers & Damage-Type Multipliers (OpenXcom xcom1 rules).

OpenXcom C++ & rules references (~/autoresearch/jxaudit/SupSuper_OpenXcom):
  - `bin/standard/xcom1/armors.rul`:
      * `STR_NONE_UC`           (lines 2-27):   front=12,  side=8,  rear=5,  under=2
        damageModifier: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 1.0]
      * `STR_PERSONAL_ARMOR_UC` (lines 28-53):  front=50,  side=40, rear=30, under=30
        damageModifier: [1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 0.9, 1.0, 1.1, 1.0]
      * `STR_POWER_SUIT_UC`     (lines 54-76):  front=100, side=80, rear=70, under=60
        damageModifier: [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0]
      * `STR_FLYING_SUIT_UC`    (lines 77-99):  front=110, side=90, rear=80, under=70
        damageModifier: [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0]
        (stats only; Core stays flat so no flight movementType)
      * `SECTOID_ARMOR0`        (lines 101-120): front=4,  side=3,  rear=2,  under=2
        damageModifier: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 0.0]
      * `FLOATER_ARMOR0`        (lines 121-142): front=8,  side=6,  rear=4,  under=12
        damageModifier: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 0.0]
      * `SNAKEMAN_ARMOR0`       (lines 366-387): front=20, side=18, rear=16, under=12
        damageModifier: [1.0, 1.0, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
      * `MUTON_ARMOR0`          (lines 432-452): front=20, side=20, rear=20, under=10
        damageModifier: [1.0, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
  - `src/Savegame/BattleUnit.cpp`:
      * `BattleUnit::BattleUnit` (lines 177-180): initialize `_maxArmor[SIDE_*]`
        directly from `armors.rul`.
      * `BattleUnit::damage` (line 1106):
        `power = (int)floor(power * _armor->getDamageModifier(type));`
      * `BattleUnit::damage` (line 1178): `power -= getArmor(side);`
      * `BattleUnit::damage` (line 1213):
        `if (power > 0 && type != DT_IN) setArmor(getArmor(side) - (power/10) - 1, side);`

Scope:
  - Per-unit selectable X-COM armor tiers (`none`, `personal`, `power`, `flying`,
    `mixed`, or explicit `core_armor_team0` / `core_armor_team1` tuples) with
    mirrored fair-play default.
  - Composes cleanly with `core_species`: alien units (`unit_species > 0`) keep
    their species directional armor and receive their exact `ARMOR_*` ID so
    species `damageModifier` rows (e.g. Muton `DT_AP = 0.6`) apply accurately.
  - Applies exact OpenXcom `damageModifier` scaling on Core bullet hits.
  - Zero new `EnvState` leaves; negligible per-step jaxpr overhead (~1 table lookup).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from jaxcom.rules import (
    ARMOR_NONE,
    ARMOR_PERSONAL,
    ARMOR_POWER_SUIT,
    ARMOR_SECTOID,
    ARMOR_FLYING_SUIT,
    ARMOR_MUTON,
    ARMOR_FLOATER,
    ARMOR_SNAKEMAN,
    DT_IN,
)

# Number of armor slots matching jaxcom.rules.NUM_ARMORS
CORE_NUM_ARMORS = 18
CORE_NUM_DMG_TYPES = 10  # [NONE, AP, IN, HE, LASER, PLASMA, STUN, MELEE, ACID, SMOKE]

# Exact OpenXcom xcom1/armors.rul directional armor (front, right, rear, left)
_ARMOR_SIDES_BY_ID: dict[int, tuple[int, int, int, int]] = {
    ARMOR_NONE: (12, 8, 5, 8),          # STR_NONE_UC           (armors.rul:12-15)
    ARMOR_PERSONAL: (50, 40, 30, 40),   # STR_PERSONAL_ARMOR_UC (armors.rul:38-41)
    ARMOR_POWER_SUIT: (100, 80, 70, 80),  # STR_POWER_SUIT_UC   (armors.rul:60-63)
    ARMOR_SECTOID: (4, 3, 2, 3),        # SECTOID_ARMOR0        (armors.rul:105-108)
    ARMOR_FLYING_SUIT: (110, 90, 80, 90),  # STR_FLYING_SUIT_UC (armors.rul:83-86)
    ARMOR_MUTON: (20, 20, 20, 20),      # MUTON_ARMOR0          (armors.rul:436-439)
    ARMOR_FLOATER: (8, 6, 4, 6),        # FLOATER_ARMOR0        (armors.rul:125-128)
    ARMOR_SNAKEMAN: (20, 18, 16, 18),   # SNAKEMAN_ARMOR0       (armors.rul:370-373)
}

# Exact OpenXcom xcom1/armors.rul underArmor values
_ARMOR_UNDER_BY_ID: dict[int, int] = {
    ARMOR_NONE: 2,
    ARMOR_PERSONAL: 30,
    ARMOR_POWER_SUIT: 60,
    ARMOR_SECTOID: 2,
    ARMOR_FLYING_SUIT: 70,
    ARMOR_MUTON: 10,
    ARMOR_FLOATER: 12,
    ARMOR_SNAKEMAN: 12,
}

# Exact OpenXcom xcom1/armors.rul damageModifier[0..9]
# Order: [DT_NONE, DT_AP, DT_IN, DT_HE, DT_LASER, DT_PLASMA, DT_STUN, DT_MELEE, DT_ACID, DT_SMOKE]
_ARMOR_DMG_MOD_BY_ID: dict[int, tuple[float, ...]] = {
    ARMOR_NONE:        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 1.0),  # armors.rul:16-26
    ARMOR_PERSONAL:    (1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 0.9, 1.0, 1.1, 1.0),  # armors.rul:42-52
    ARMOR_POWER_SUIT:  (1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0),  # armors.rul:64-74
    ARMOR_SECTOID:     (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 0.0),  # armors.rul:109-119
    ARMOR_FLYING_SUIT: (1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0),  # armors.rul:88-98
    ARMOR_MUTON:       (1.0, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0),  # armors.rul:441-451
    ARMOR_FLOATER:     (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 0.0),  # armors.rul:131-141
    ARMOR_SNAKEMAN:    (1.0, 1.0, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0),  # armors.rul:376-386
}

# Mapping from core_species.py species IDs (0=Soldier, 1=Sectoid, 2=Floater, 3=Snakeman, 4=Muton) -> ARMOR_* ID
SPECIES_TO_ARMOR_ID: tuple[int, ...] = (
    ARMOR_NONE,
    ARMOR_SECTOID,
    ARMOR_FLOATER,
    ARMOR_SNAKEMAN,
    ARMOR_MUTON,
)


def _build_sides_table() -> np.ndarray:
    arr = np.tile(np.array([12, 8, 5, 8], dtype=np.int32), (CORE_NUM_ARMORS, 1))
    for aid, sides in _ARMOR_SIDES_BY_ID.items():
        arr[aid] = sides
    return arr


def _build_under_table() -> np.ndarray:
    arr = np.full((CORE_NUM_ARMORS,), 2, dtype=np.int32)
    for aid, uval in _ARMOR_UNDER_BY_ID.items():
        arr[aid] = uval
    return arr


def _build_dmg_mod_table() -> np.ndarray:
    arr = np.ones((CORE_NUM_ARMORS, CORE_NUM_DMG_TYPES), dtype=np.float32)
    for aid, row in _ARMOR_DMG_MOD_BY_ID.items():
        arr[aid] = row
    return arr


CORE_ARMOR_SIDES_NP: np.ndarray = _build_sides_table()
CORE_ARMOR_UNDER_NP: np.ndarray = _build_under_table()
CORE_ARMOR_DMG_MOD_NP: np.ndarray = _build_dmg_mod_table()

# Named tier loadouts for squad size n
TIER_NAME_TO_ID: dict[str, int] = {
    "none": ARMOR_NONE,
    "personal": ARMOR_PERSONAL,
    "power": ARMOR_POWER_SUIT,
    "flying": ARMOR_FLYING_SUIT,
}

MIXED_ARMOR_BY_SIZE: dict[int, tuple[int, ...]] = {
    4: (ARMOR_NONE, ARMOR_PERSONAL, ARMOR_PERSONAL, ARMOR_POWER_SUIT),
    6: (
        ARMOR_NONE, ARMOR_NONE,
        ARMOR_PERSONAL, ARMOR_PERSONAL,
        ARMOR_POWER_SUIT, ARMOR_FLYING_SUIT,
    ),
    8: (
        ARMOR_NONE, ARMOR_NONE,
        ARMOR_PERSONAL, ARMOR_PERSONAL, ARMOR_PERSONAL,
        ARMOR_POWER_SUIT, ARMOR_POWER_SUIT,
        ARMOR_FLYING_SUIT,
    ),
}


def default_armor_loadout(units_per_team: int, tier: str = "mixed") -> tuple[int, ...]:
    """Return an armor ID tuple of length `units_per_team` for the requested tier."""
    key = str(tier).lower()
    if key in TIER_NAME_TO_ID:
        aid = TIER_NAME_TO_ID[key]
        return tuple(aid for _ in range(units_per_team))
    if units_per_team in MIXED_ARMOR_BY_SIZE:
        return MIXED_ARMOR_BY_SIZE[units_per_team]
    pat = (ARMOR_NONE, ARMOR_PERSONAL, ARMOR_POWER_SUIT, ARMOR_FLYING_SUIT)
    return tuple(pat[i % len(pat)] for i in range(units_per_team))


def _norm_armor_tuple(loadout: tuple[int, ...], n: int, fallback: tuple[int, ...]) -> tuple[int, ...]:
    if len(loadout) == n:
        return loadout
    if len(loadout) > 0:
        return tuple(int(loadout[i % len(loadout)]) for i in range(n))
    return fallback


def register_core_armor_presets(
    core_presets: dict[str, dict[str, Any]],
    core_preset_aliases: dict[str, str],
    default_squad_by_size: dict[int, tuple[int, ...]],
) -> None:
    """Append-only registration of Core v4 armor tier presets."""
    core_presets["core_v4_armor"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "extra_flags": frozenset({"enable_core_armor"}),
        "core_armor_tier": "mixed",
    }
    core_presets["core_v4_armor_personal"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "extra_flags": frozenset({"enable_core_armor"}),
        "core_armor_tier": "personal",
    }
    core_presets["core_v4_armor_power"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": default_squad_by_size[8],
        "extra_flags": frozenset({"enable_core_armor"}),
        "core_armor_tier": "power",
    }
    core_preset_aliases["v4_armor"] = "core_v4_armor"
    core_preset_aliases["v4_armor_personal"] = "core_v4_armor_personal"
    core_preset_aliases["v4_armor_power"] = "core_v4_armor_power"


def apply_core_armor_preset_kw(kw: dict[str, Any], spec: dict[str, Any]) -> None:
    """Populate `core_armor_*` preset defaults in `make_core_params`."""
    if "core_armor_tier" in spec:
        kw["core_armor_tier"] = str(spec["core_armor_tier"])
    if "core_armor_team0" in spec:
        kw["core_armor_team0"] = tuple(int(a) for a in spec["core_armor_team0"])
    if "core_armor_team1" in spec:
        kw["core_armor_team1"] = tuple(int(a) for a in spec["core_armor_team1"])


def apply_core_armor_reset(
    n: int,
    params: Any,
    unit_armor: jnp.ndarray,
    unit_armor_id: jnp.ndarray,
    unit_species: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Assign X-COM armor tiers & species armor IDs at `reset()` when `enable_core_armor` is True.

    - Human units (`unit_species == 0`): receive configured X-COM armor tier
      (`unit_armor` 4-side values from `armors.rul` + `unit_armor_id`).
    - Alien units (`unit_species > 0`, when `enable_core_species=True`): keep
      their species directional `unit_armor` and receive their exact `ARMOR_*`
      ID (`SECTOID`/`FLOATER`/`SNAKEMAN`/`MUTON`) so species `damageModifier`
      rows (e.g. Muton `DT_AP = 0.6`) apply cleanly on hits.
    """
    tier_def = default_armor_loadout(n, getattr(params, "core_armor_tier", "mixed"))
    a0 = _norm_armor_tuple(getattr(params, "core_armor_team0", ()), n, tier_def)
    a1 = _norm_armor_tuple(getattr(params, "core_armor_team1", ()), n, a0)

    human_aids = jnp.array(list(a0) + list(a1), dtype=jnp.int32)
    sides_tbl = jnp.asarray(CORE_ARMOR_SIDES_NP, dtype=jnp.int32)
    sp_to_aid = jnp.asarray(SPECIES_TO_ARMOR_ID, dtype=jnp.int32)

    sp_i32 = jnp.clip(unit_species.astype(jnp.int32), 0, len(SPECIES_TO_ARMOR_ID) - 1)
    is_alien = sp_i32 > 0
    alien_aids = sp_to_aid[sp_i32]

    out_aid = jnp.where(is_alien, alien_aids, human_aids)
    out_armor = jnp.where(is_alien[:, None], unit_armor, sides_tbl[jnp.clip(human_aids, 0, CORE_NUM_ARMORS - 1)])
    return out_armor.astype(unit_armor.dtype), out_aid.astype(unit_armor_id.dtype)


def apply_core_armor_dmg_mod(
    raw_dmg: jnp.ndarray,
    target_armor_id: jnp.ndarray,
    shooter_weapon_id: jnp.ndarray,
    rules: Any,
) -> jnp.ndarray:
    """Apply OpenXcom `BattleUnit::damage` damage-type modifier (`BattleUnit.cpp:1106`).

    C++ reference (`BattleUnit.cpp:1106`):
        `power = (int)floor(power * _armor->getDamageModifier(type));`
    """
    dmg_tbl = jnp.asarray(CORE_ARMOR_DMG_MOD_NP, dtype=jnp.float32)
    aid = jnp.clip(target_armor_id.astype(jnp.int32), 0, CORE_NUM_ARMORS - 1)
    wid = jnp.clip(shooter_weapon_id.astype(jnp.int32), 0, rules.weapon_damage_type.shape[0] - 1)
    dtype = jnp.clip(rules.weapon_damage_type[wid].astype(jnp.int32), 0, CORE_NUM_DMG_TYPES - 1)
    mod = dmg_tbl[aid, dtype]
    return jnp.floor(raw_dmg.astype(jnp.float32) * mod).astype(jnp.int32)


def compute_core_armor_hit_np(
    raw_dmg: int,
    armor_id: int,
    dmg_type: int,
    armor_side_val: int,
) -> tuple[int, int, int, int]:
    """Pure-NumPy oracle for OpenXcom `BattleUnit::damage` (`BattleUnit.cpp:1106,1178,1213`).

    Returns `(mod_dmg, net_dmg, armor_wear, new_armor_val)`.
    """
    aid = int(np.clip(armor_id, 0, CORE_NUM_ARMORS - 1))
    dt = int(np.clip(dmg_type, 0, CORE_NUM_DMG_TYPES - 1))
    mod = float(CORE_ARMOR_DMG_MOD_NP[aid, dt])
    mod_dmg = int(np.floor(np.float32(raw_dmg) * np.float32(mod)))
    net_dmg = max(0, mod_dmg - int(armor_side_val))
    if net_dmg > 0 and dt != DT_IN:
        # Xilmi OXCE RuleDamageType.cpp:35,234,263: (int)std::round(net_dmg * 0.1f)
        armor_wear = (net_dmg + 5) // 10
    else:
        armor_wear = 0
    new_armor_val = max(0, int(armor_side_val) - armor_wear)
    return mod_dmg, net_dmg, armor_wear, new_armor_val
