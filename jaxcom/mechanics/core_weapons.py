"""Core v4 Real OpenXcom Weapon Set (xcom1/items.rul).

OpenXcom C++ & rules references (~/autoresearch/jxaudit/SupSuper_OpenXcom):
  - `bin/standard/xcom1/items.rul`:
      * Slot 0: `STR_PISTOL` + `STR_PISTOL_CLIP` (lines 200-232)
          power=26, damageType=1 (AP), clipSize=12, accSnap=60, accAimed=78,
          accAuto=0, tuSnap=18, tuAimed=30, tuAuto=0
      * Slot 1: `STR_RIFLE` + `STR_RIFLE_CLIP` (lines 233-267)
          power=30, damageType=1 (AP), clipSize=20, accSnap=60, accAimed=110,
          accAuto=35, tuSnap=25, tuAimed=80, tuAuto=35, autoShots=3
      * Slot 2: `STR_HEAVY_CANNON` + `STR_HC_AP_AMMO` (lines 268-304)
          power=56, damageType=1 (AP), clipSize=6, accSnap=60, accAimed=90,
          accAuto=0, tuSnap=33, tuAimed=80, tuAuto=0
      * Slot 3: `STR_AUTO_CANNON` + `STR_AC_AP_AMMO` (lines 335-373)
          power=42, damageType=1 (AP), clipSize=14, accSnap=56, accAimed=82,
          accAuto=32, tuSnap=33, tuAimed=80, tuAuto=40, autoShots=3
      * Slot 4: `STR_LASER_RIFLE` (lines 494-517)
          power=60, damageType=4 (Laser), clipSize=-1 (infinite), accSnap=65,
          accAimed=100, accAuto=46, tuSnap=25, tuAimed=50, tuAuto=34, autoShots=3
      * Slot 5: `STR_PLASMA_RIFLE` + `STR_PLASMA_RIFLE_CLIP` (lines 722-761)
          power=80, damageType=5 (Plasma), clipSize=28, accSnap=86, accAimed=100,
          accAuto=55, tuSnap=30, tuAimed=60, tuAuto=36, autoShots=3
      * Slot 6: `STR_HEAVY_PLASMA` + `STR_HEAVY_PLASMA_CLIP` (lines 682-721)
          power=115, damageType=5 (Plasma), clipSize=35, accSnap=75, accAimed=110,
          accAuto=50, tuSnap=30, tuAimed=60, tuAuto=35, autoShots=3
  - `src/Mod/RuleItem.cpp:74`: default `autoShots = 3` for all auto-capable weapons.
  - `src/Savegame/BattleUnit.cpp:1141`: kneeling gives a flat `+15%` (`* 115 / 100`)
    firing accuracy bonus for all standard X-COM weapons (no class-specific 135% bonus).
  - `src/Battlescape/Projectile.cpp`: X-COM ballistic/laser/plasma weapons have no
    artificial distance damage falloff (full `power` within sight/max range 20).

Default behavior:
  - `core_weapon_set = "classic"` keeps the original Core Rifle/Sniper/Shotgun set
    100% untouched and bit-exact.
  - Setting `core_weapon_set = "xcom1"` (or preset `core_v4_weapons`) loads the real
    OpenXcom weapon stats into `RulesTable` slots 0..6.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from jaxcom.rules import RulesTable

CORE_WEAPON_SET_CLASSIC = "classic"
CORE_WEAPON_SET_XCOM1 = "xcom1"

# Slot indices in the `"xcom1"` weapon set
XCOM1_WPN_PISTOL = 0
XCOM1_WPN_RIFLE = 1
XCOM1_WPN_HEAVY_CANNON = 2
XCOM1_WPN_AUTO_CANNON = 3
XCOM1_WPN_LASER_RIFLE = 4
XCOM1_WPN_PLASMA_RIFLE = 5
XCOM1_WPN_HEAVY_PLASMA = 6

XCOM1_WPN_NAMES: tuple[str, ...] = (
    "pistol",
    "rifle",
    "heavy_cannon",
    "auto_cannon",
    "laser_rifle",
    "plasma_rifle",
    "heavy_plasma",
)
XCOM1_NUM_WEAPONS = len(XCOM1_WPN_NAMES)

# Exact OpenXcom xcom1/items.rul tables (slots 0..6):
#                            (Pistol, Rifle, HeavyC, AutoC, LaserR, PlasmaR, HeavyP)
XCOM1_WPN_POWER: tuple[int, ...] =      (26,  30,  56,  42,  60,  80, 115)
XCOM1_WPN_DMG_TYPE: tuple[int, ...] =   ( 1,   1,   1,   1,   4,   5,   5)
XCOM1_WPN_ACC_SNAP: tuple[int, ...] =   (60,  60,  60,  56,  65,  86,  75)
XCOM1_WPN_ACC_AIMED: tuple[int, ...] =  (78, 110,  90,  82, 100, 100, 110)
XCOM1_WPN_ACC_AUTO: tuple[int, ...] =   ( 0,  35,   0,  32,  46,  55,  50)
XCOM1_WPN_TU_SNAP: tuple[int, ...] =    (18,  25,  33,  33,  25,  30,  30)
XCOM1_WPN_TU_AIMED: tuple[int, ...] =   (30,  80,  80,  80,  50,  60,  60)
XCOM1_WPN_TU_AUTO: tuple[int, ...] =    ( 0,  35,   0,  40,  34,  36,  35)
XCOM1_WPN_AUTO_SHOTS: tuple[int, ...] = ( 0,   3,   0,   3,   3,   3,   3)
XCOM1_WPN_MAX_RANGE: tuple[int, ...] =  (20,  20,  20,  20,  20,  20,  20)
# Mod/RuleItem.cpp:179,2297: OpenXcom firearm default _maxRange = 200 (squadsight beyond 20 tiles)
XCOM1_CPP_WPN_MAX_RANGE: int = 200
XCOM1_WPN_CLIP_SIZE: tuple[int, ...] =  (12,  20,   6,  14,  -1,  28,  35)

# Balanced X-COM 1 starting ballistic squad compositions by team size
DEFAULT_XCOM1_SQUAD_BY_SIZE: dict[int, tuple[int, ...]] = {
    4: (XCOM1_WPN_RIFLE, XCOM1_WPN_RIFLE, XCOM1_WPN_AUTO_CANNON, XCOM1_WPN_HEAVY_CANNON),
    6: (
        XCOM1_WPN_RIFLE, XCOM1_WPN_RIFLE, XCOM1_WPN_RIFLE,
        XCOM1_WPN_AUTO_CANNON, XCOM1_WPN_HEAVY_CANNON, XCOM1_WPN_PISTOL,
    ),
    8: (
        XCOM1_WPN_RIFLE, XCOM1_WPN_RIFLE, XCOM1_WPN_RIFLE, XCOM1_WPN_RIFLE,
        XCOM1_WPN_AUTO_CANNON, XCOM1_WPN_AUTO_CANNON,
        XCOM1_WPN_HEAVY_CANNON, XCOM1_WPN_PISTOL,
    ),
}


def load_xcom1_core_rules(base_rules: RulesTable, cpp_rules: bool = False) -> RulesTable:
    """Patch `RulesTable` slots 0..6 with exact OpenXcom `xcom1/items.rul` weapon stats."""
    idx = jnp.arange(XCOM1_NUM_WEAPONS, dtype=jnp.int32)
    max_ranges = (XCOM1_CPP_WPN_MAX_RANGE,) * XCOM1_NUM_WEAPONS if cpp_rules else XCOM1_WPN_MAX_RANGE
    return base_rules.replace(
        weapon_power=base_rules.weapon_power.at[idx].set(jnp.array(XCOM1_WPN_POWER, dtype=jnp.int32)),
        weapon_power_exact=base_rules.weapon_power_exact.at[idx].set(jnp.array(XCOM1_WPN_POWER, dtype=jnp.int32)),
        weapon_damage_type=base_rules.weapon_damage_type.at[idx].set(jnp.array(XCOM1_WPN_DMG_TYPE, dtype=jnp.int32)),
        weapon_acc_snap=base_rules.weapon_acc_snap.at[idx].set(jnp.array(XCOM1_WPN_ACC_SNAP, dtype=jnp.int32)),
        weapon_acc_snap_exact=base_rules.weapon_acc_snap_exact.at[idx].set(jnp.array(XCOM1_WPN_ACC_SNAP, dtype=jnp.int32)),
        weapon_acc_aimed=base_rules.weapon_acc_aimed.at[idx].set(jnp.array(XCOM1_WPN_ACC_AIMED, dtype=jnp.int32)),
        weapon_acc_aimed_exact=base_rules.weapon_acc_aimed_exact.at[idx].set(jnp.array(XCOM1_WPN_ACC_AIMED, dtype=jnp.int32)),
        weapon_acc_auto=base_rules.weapon_acc_auto.at[idx].set(jnp.array(XCOM1_WPN_ACC_AUTO, dtype=jnp.int32)),
        weapon_tu_snap=base_rules.weapon_tu_snap.at[idx].set(jnp.array(XCOM1_WPN_TU_SNAP, dtype=jnp.int32)),
        weapon_tu_snap_exact=base_rules.weapon_tu_snap_exact.at[idx].set(jnp.array(XCOM1_WPN_TU_SNAP, dtype=jnp.int32)),
        weapon_tu_aimed=base_rules.weapon_tu_aimed.at[idx].set(jnp.array(XCOM1_WPN_TU_AIMED, dtype=jnp.int32)),
        weapon_tu_aimed_exact=base_rules.weapon_tu_aimed_exact.at[idx].set(jnp.array(XCOM1_WPN_TU_AIMED, dtype=jnp.int32)),
        weapon_tu_auto=base_rules.weapon_tu_auto.at[idx].set(jnp.array(XCOM1_WPN_TU_AUTO, dtype=jnp.int32)),
        weapon_auto_shots=base_rules.weapon_auto_shots.at[idx].set(jnp.array(XCOM1_WPN_AUTO_SHOTS, dtype=jnp.int32)),
        weapon_max_range=base_rules.weapon_max_range.at[idx].set(jnp.array(max_ranges, dtype=jnp.int32)),
        weapon_clip_size=base_rules.weapon_clip_size.at[idx].set(jnp.array(XCOM1_WPN_CLIP_SIZE, dtype=jnp.int32)),
    )


def register_core_weapons_presets(
    core_presets: dict[str, dict[str, Any]],
    core_preset_aliases: dict[str, str],
) -> None:
    """Append-only registration of Core v4 real X-COM weapon set presets."""
    core_presets["core_v4_weapons"] = {
        "height": 40,
        "width": 40,
        "units_per_team": 8,
        "core_night": False,
        "world_shade": 0,
        "squad": DEFAULT_XCOM1_SQUAD_BY_SIZE[8],
        "core_weapon_set": CORE_WEAPON_SET_XCOM1,
    }
    core_preset_aliases["v4_weapons"] = "core_v4_weapons"


def apply_core_weapons_preset_kw(kw: dict[str, Any], spec: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Apply `core_weapon_set` rules table selection in `make_core_params`."""
    wset = str(overrides.get("core_weapon_set", spec.get("core_weapon_set", CORE_WEAPON_SET_CLASSIC))).strip().lower()
    if wset not in (CORE_WEAPON_SET_CLASSIC, CORE_WEAPON_SET_XCOM1):
        raise ValueError(
            f"Unknown core_weapon_set {wset!r}. Choose from {(CORE_WEAPON_SET_CLASSIC, CORE_WEAPON_SET_XCOM1)}."
        )
    kw["core_weapon_set"] = wset
    if wset == CORE_WEAPON_SET_XCOM1:
        kw["rules"] = load_xcom1_core_rules(kw["rules"])
