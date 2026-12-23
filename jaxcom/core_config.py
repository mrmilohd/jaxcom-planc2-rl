"""JaxCom-Core: streamlined, JAX-friendly tactics-core benchmark configuration.

JaxCom-Core keeps the core X-COM tactical USP:
  - 40x40 map (plus 30x30 / 20x20 presets) & 8v8 mirrored squads (6v6 / 4v4 for smaller presets)
  - 3 unit classes / weapons with configurable per-side squad mix:
      0 = Rifle   (all-round: 16 range, 30 dmg, 12-rd mag, snap/aimed/auto)
      1 = Sniper  (long range: 20 range, 42 dmg, 5-rd mag, high TU shot, +35% kneel acc bonus)
      2 = Shotgun (close range: 9 range, 52 dmg with distance falloff past 4 tiles, 4-rd mag)
  - Magazine ammo + TU-cost reload (empty mag blocks shooting in action mask)
  - Simple morale (one int per unit: drops on ally death—more if nearby/visible—and when shot at/hit;
    recovers each turn; low morale gives chance to freeze and lose remaining TU; NO berserk/flee/psi)
  - Line-of-sight fog of war via precomputed static per-episode visibility bitsets
  - Static Night variant (`core_night`): per-episode static light sources fixed at reset, reduced
    sight range in dark tiles precomputed into visibility bitsets (NO flares)
  - Directional cover (full/half walls, precomputed into O(1) lookup table)
  - Per-unit Time Units with sequential activation
  - Bounded fixed-size reaction fire / overwatch (zero while_loop)
  - Stochastic hit chance + 4-side directional armor/wear
  - One grenade type (instant HE area damage with wall blast attenuation, indestructible terrain)
  - Full-map observations minus fog (with dropped Full-mode channels removed)
  - Brutal-OXCE AI compatibility

Everything dropped from Full mode is removed STATICALLY (Python-level, never traced by XLA),
while Full mode (`params.core_mode == False`) remains 100% byte-identical vs 6d298ba.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp

from jaxcom.rules import (
    ARMOR_NONE,
    RulesTable,
    load_openxcom_rules,
)
from jaxcom.state import EnvParams


# ---------------------------------------------------------------------------
# Unit Classes / Weapons (indices 0, 1, 2 in Core RulesTable)
# ---------------------------------------------------------------------------
CORE_CLASS_RIFLE = 0
CORE_CLASS_SNIPER = 1
CORE_CLASS_SHOTGUN = 2
CORE_CLASS_NAMES: tuple[str, ...] = ("rifle", "sniper", "shotgun")

# Exact per-class weapon stat tables (indexed by class_id 0..2):
#                  (Rifle, Sniper, Shotgun)
CORE_WPN_POWER: tuple[int, int, int] = (30, 42, 52)
CORE_WPN_ACC_SNAP: tuple[int, int, int] = (60, 75, 70)
CORE_WPN_ACC_AIMED: tuple[int, int, int] = (110, 130, 95)
CORE_WPN_ACC_AUTO: tuple[int, int, int] = (35, 0, 0)
CORE_WPN_TU_SNAP: tuple[int, int, int] = (25, 45, 25)
CORE_WPN_TU_AIMED: tuple[int, int, int] = (60, 75, 45)
CORE_WPN_TU_AUTO: tuple[int, int, int] = (35, 0, 0)
CORE_WPN_AUTO_SHOTS: tuple[int, int, int] = (3, 0, 0)
CORE_WPN_MAX_RANGE: tuple[int, int, int] = (16, 20, 9)
CORE_WPN_CLIP_SIZE: tuple[int, int, int] = (12, 5, 4)

# Extra Core-specific weapon traits (per-class scalars, zero dynamic branching)
# Kneel accuracy multiplier in percent: 115 = +15% (Rifle/Shotgun), 135 = +35% (Sniper!)
CORE_WPN_KNEEL_PCT: tuple[int, int, int] = (115, 135, 115)
# Distance damage falloff: starts after falloff_start tiles, loses falloff_per_tile dmg/tile down to min_power
CORE_WPN_FALLOFF_START: tuple[int, int, int] = (16, 20, 4)
CORE_WPN_FALLOFF_PER_TILE: tuple[int, int, int] = (0, 0, 5)
CORE_WPN_MIN_POWER: tuple[int, int, int] = (30, 42, 16)

# Ammo / Reload constants
CORE_RELOAD_TU = 15

# Simple Morale constants (NO berserk, NO flee, NO psi)
CORE_MORALE_INIT = 100
CORE_MORALE_SHOT_AT_DROP = 3
CORE_MORALE_HIT_DROP = 8
CORE_MORALE_HE_HIT_DROP = 12
CORE_MORALE_ALLY_DEATH_BASE = 10
CORE_MORALE_ALLY_DEATH_NEAR = 10   # Extra drop if dead ally was within 8 tiles or visible -> -20 total
CORE_MORALE_KILL_BOOST = 5
CORE_MORALE_TURN_RECOVERY = 10
CORE_MORALE_FREEZE_THRESH = 40     # Below 40 morale: chance to freeze & lose remaining TU this turn
CORE_MORALE_FREEZE_MAX_PROB = 0.75

# Bounded fixed-size reaction fire pass count (no while_loop in Core!)
CORE_MAX_RF_SHOTS = 2

# Default squad compositions per team size
DEFAULT_SQUAD_BY_SIZE: dict[int, tuple[int, ...]] = {
    4: (CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_SNIPER, CORE_CLASS_SHOTGUN),
    6: (CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_SNIPER, CORE_CLASS_SNIPER, CORE_CLASS_SHOTGUN),
    8: (
        CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_RIFLE,
        CORE_CLASS_SNIPER, CORE_CLASS_SNIPER,
        CORE_CLASS_SHOTGUN, CORE_CLASS_SHOTGUN,
    ),
}


def default_core_squad(units_per_team: int) -> tuple[int, ...]:
    """Return balanced mirrored default squad composition of length units_per_team."""
    if units_per_team in DEFAULT_SQUAD_BY_SIZE:
        return DEFAULT_SQUAD_BY_SIZE[units_per_team]
    pat = (CORE_CLASS_RIFLE, CORE_CLASS_RIFLE, CORE_CLASS_SNIPER, CORE_CLASS_SHOTGUN)
    return tuple(pat[i % len(pat)] for i in range(units_per_team))


# ---------------------------------------------------------------------------
# Named Benchmark Presets (+ dimension aliases for backward compatibility)
# ---------------------------------------------------------------------------
CORE_PRESETS: dict[str, dict[str, Any]] = {
    "core_easy": {
        "height": 20, "width": 20, "units_per_team": 4,
        "core_night": False, "world_shade": 0,
        "squad": DEFAULT_SQUAD_BY_SIZE[4],
    },
    "core_medium": {
        "height": 30, "width": 30, "units_per_team": 6,
        "core_night": False, "world_shade": 0,
        "squad": DEFAULT_SQUAD_BY_SIZE[6],
    },
    "core_hard": {
        "height": 40, "width": 40, "units_per_team": 8,
        "core_night": False, "world_shade": 0,
        "squad": DEFAULT_SQUAD_BY_SIZE[8],
    },
    "core_night": {
        "height": 40, "width": 40, "units_per_team": 8,
        "core_night": True, "world_shade": 12,
        "squad": DEFAULT_SQUAD_BY_SIZE[8],
    },
}

CORE_PRESET_ALIASES: dict[str, str] = {
    "20x20": "core_easy",
    "30x30": "core_medium",
    "40x40": "core_hard",
    "easy": "core_easy",
    "medium": "core_medium",
    "hard": "core_hard",
    "night": "core_night",
    "60x60": "core_large",
    "large": "core_large",
}

# core_exact (exact1 agent): core_hard + the cheap exact OpenXcom switches that Core's static
# 6-branch step already routes through (explosives.resolve_he_grenade, equipment damage, combat KO).
# Movement exactness (free_walk_turn/kneel_standup/diag_clip), exact_rf_triggers, spot_stop and
# wall_blast_block/throw_arc_block are already in CORE_ENABLED_FLAGS for every preset.
CORE_EXACT_EXTRA_FLAGS: frozenset[str] = frozenset({
    "enable_grenade_prime_tu",    # BattleUnit.cpp:1333-1365 prime 50% + throw 25% TU
    "enable_exact_damage_types",  # armors.rul damageModifier tables
    "enable_under_armor",         # TileEngine.cpp:1305-1345 SIDE_UNDER for ground blasts
    "enable_exact_unconscious",   # UnitDieBState.cpp:220-223 / BattleUnit.cpp:2535 stun & KO rules
})
CORE_PRESETS["core_exact"] = {
    "height": 40, "width": 40, "units_per_team": 8,
    "core_night": False, "world_shade": 0,
    "squad": DEFAULT_SQUAD_BY_SIZE[8],
    "extra_flags": CORE_EXACT_EXTRA_FLAGS,
}

CORE_PRESETS["core_large"] = {
    "height": 60, "width": 60, "units_per_team": 8,
    "core_night": False, "world_shade": 0,
    "squad": DEFAULT_SQUAD_BY_SIZE[8],
}

# --- V4 HOOK spawns begin ---
from jaxcom.mechanics.core_spawns import register_core_spawn_presets as _register_core_spawn_presets
_register_core_spawn_presets(CORE_PRESETS, CORE_PRESET_ALIASES, DEFAULT_SQUAD_BY_SIZE)
# --- V4 HOOK spawns end ---
# --- V4 HOOK weapons begin ---
from jaxcom.mechanics.core_weapons import register_core_weapons_presets as _register_core_weapons_presets
_register_core_weapons_presets(CORE_PRESETS, CORE_PRESET_ALIASES)
# --- V4 HOOK weapons end ---
# --- V4 HOOK species begin ---
from jaxcom.mechanics.core_species import register_core_species_presets as _register_core_species_presets
_register_core_species_presets(CORE_PRESETS, CORE_PRESET_ALIASES, DEFAULT_SQUAD_BY_SIZE)
# --- V4 HOOK species end ---
# --- V4 HOOK armor begin ---
from jaxcom.mechanics.core_armor import register_core_armor_presets as _register_core_armor_presets
_register_core_armor_presets(CORE_PRESETS, CORE_PRESET_ALIASES, DEFAULT_SQUAD_BY_SIZE)
# --- V4 HOOK armor end ---
# --- V4 HOOK lighting begin ---
CORE_PRESETS["core_v4_day"] = {
    "height": 40, "width": 40, "units_per_team": 8,
    "core_night": False, "world_shade": 0,
    "squad": DEFAULT_SQUAD_BY_SIZE[8],
    "extra_flags": frozenset({"enable_personal_light"}),
    "core_lighting_v4": True, "core_enable_flares": True,
}
CORE_PRESETS["core_v4_dusk"] = {
    "height": 40, "width": 40, "units_per_team": 8,
    "core_night": False, "world_shade": 7,
    "squad": DEFAULT_SQUAD_BY_SIZE[8],
    "extra_flags": frozenset({"enable_personal_light"}),
    "core_lighting_v4": True, "core_enable_flares": True,
}
CORE_PRESETS["core_v4_night"] = {
    "height": 40, "width": 40, "units_per_team": 8,
    "core_night": True, "world_shade": 12,
    "squad": DEFAULT_SQUAD_BY_SIZE[8],
    "extra_flags": frozenset({"enable_personal_light"}),
    "core_lighting_v4": True, "core_enable_flares": True,
}
CORE_PRESET_ALIASES.update({"v4_day": "core_v4_day", "v4_dusk": "core_v4_dusk", "v4_night": "core_v4_night"})
# --- V4 HOOK lighting end ---

# --- V4 HOOK mapblocks begin ---
CORE_PRESETS["core_v4_blocks"] = {
    "height": 40, "width": 40, "units_per_team": 8,
    "core_night": False, "world_shade": 0,
    "squad": DEFAULT_SQUAD_BY_SIZE[8],
    "map_gen": "blocks_v2",
}
CORE_PRESETS["core_v4_blocks_fair"] = {
    "height": 40, "width": 40, "units_per_team": 8,
    "core_night": False, "world_shade": 0,
    "squad": DEFAULT_SQUAD_BY_SIZE[8],
    "map_gen": "blocks_v2_fair",
}
# --- V4 HOOK mapblocks end ---
# --- V4 HOOK terrain begin ---
from jaxcom.mechanics.core_terrain import V4_TERRAIN_PRESETS as _V4_TER
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_TER.items()})
# --- V4 HOOK terrain end ---
# --- V4 HOOK melee begin ---
from jaxcom.mechanics.core_melee import V4_MELEE_PRESETS as _V4_MEL
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_MEL.items()})
# --- V4 HOOK melee end ---
# --- V4 HOOK objectives begin ---
from jaxcom.core_objectives import V4_OBJECTIVE_PRESETS as _V4_OBJ
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_OBJ.items()})
# --- V4 HOOK objectives end ---

# --- V4 HOOK stamina begin ---
from jaxcom.mechanics.core_stamina import V4_STAMINA_PRESETS as _V4_STAMINA_PRESETS
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_STAMINA_PRESETS.items()})
# --- V4 HOOK stamina end ---

# --- V4 HOOK wounds begin ---
from jaxcom.mechanics.core_wounds import V4_WOUNDS_PRESETS as _V4_WOUNDS_PRESETS
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_WOUNDS_PRESETS.items()})
# --- V4 HOOK wounds end ---
# --- V4 HOOK doors begin ---
from jaxcom.mechanics.core_doors import register_core_doors_presets as _register_core_doors_presets
_register_core_doors_presets(CORE_PRESETS, CORE_PRESET_ALIASES, DEFAULT_SQUAD_BY_SIZE)
# --- V4 HOOK doors end ---

# --- V4 HOOK medikit begin ---
from jaxcom.mechanics.core_medikit import V4_MEDIKIT_PRESETS as _V4_MEDIKIT_PRESETS
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_MEDIKIT_PRESETS.items()})
# --- V4 HOOK medikit end ---
# --- V4 HOOK rf begin ---
from jaxcom.mechanics.core_rf import register_core_rf_presets as _register_core_rf_presets
_register_core_rf_presets(CORE_PRESETS, CORE_PRESET_ALIASES, DEFAULT_SQUAD_BY_SIZE)
# --- V4 HOOK rf end ---
# --- V4 HOOK stun begin ---
from jaxcom.mechanics.core_stun import V4_STUN_PRESETS as _V4_STUN_PRESETS
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_STUN_PRESETS.items()})
# --- V4 HOOK stun end ---
# --- V4 HOOK he begin ---
from jaxcom.mechanics.core_he import V4_HE_PRESETS as _V4_HE_PRESETS
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_HE_PRESETS.items()})
# --- V4 HOOK he end ---

# --- V4 HOOK brutal begin ---
# core_hard with OpenXcom shot geometry, Xilmi fire-mode scoring and no binding action cap.
CORE_PRESETS["core_v4_brutal"] = {**CORE_PRESETS["core_hard"]}
# --- V4 HOOK brutal end ---
# --- V4 HOOK prox begin ---
from jaxcom.mechanics.core_prox import V4_PROX_PRESETS as _V4_PROX_PRESETS
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_PROX_PRESETS.items()})
# --- V4 HOOK prox end ---
# --- V4 HOOK core_v4_full begin ---
from jaxcom.mechanics.core_v4_full import register_core_v4_full_presets as _register_core_v4_full_presets
_register_core_v4_full_presets(CORE_PRESETS, CORE_PRESET_ALIASES)
# --- V4 HOOK core_v4_full end ---
# --- V4 HOOK faithful begin ---
# PENDING, not yet faithful: the AI is still the simplified Brutal (7x7 window) until core_v4_brutal_full is merged
# and tested, and terrain destruction is off (cost). Same rules as core_v4_full today.
CORE_PRESETS["core_v4_faithful"] = {**CORE_PRESETS["core_v4_full"]}
# --- V4 HOOK brutal_full begin ---
CORE_PRESETS["core_v4_brutal_full"] = {**CORE_PRESETS["core_v4_brutal"], "v4_overrides": {"core_brutal_full": True}}
# --- V4 HOOK brutal_full end ---
# --- V4 HOOK faithful end ---
# --- V4 HOOK morale begin ---
from jaxcom.mechanics.core_morale import V4_MORALE_PRESETS as _V4_MOR
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_MOR.items()})
# --- V4 HOOK morale end ---
# --- V4 HOOK rf_sight begin ---
from jaxcom.mechanics.core_sight import V4_SIGHT_PRESETS as _V4_SIGHT
CORE_PRESETS.update({k: dict(CORE_PRESETS["core_hard"], v4_overrides=v) for k, v in _V4_SIGHT.items()})
# --- V4 HOOK rf_sight end ---
# --- V5 HOOK oxc_real begin ---
from jaxcom.mechanics.mapgen_oxc_real import register_oxc_real_presets as _register_oxc_real_presets
_register_oxc_real_presets(CORE_PRESETS, CORE_PRESET_ALIASES, DEFAULT_SQUAD_BY_SIZE)
# --- V5 HOOK oxc_real end ---

# ---------------------------------------------------------------------------
# Brutal AI Difficulty Levels (Normal / Veteran / Superhuman)
# ---------------------------------------------------------------------------
CORE_DIFFICULTY_NORMAL = "normal"
CORE_DIFFICULTY_VETERAN = "veteran"
CORE_DIFFICULTY_SUPERHUMAN = "superhuman"

CORE_DIFFICULTIES: dict[str, dict[str, Any]] = {
    "normal": {
        "id": 0,
        "stat_mult": 0.85,
        "hp_mult": 0.90,
        "acc_scale": 0.85,
        "rf_weight": 0.25,
        "cover_weight": 0.40,
        "focus_weight": 0.30,
        "noise_std": 65.0,
    },
    "veteran": {
        "id": 1,
        "stat_mult": 1.00,
        "hp_mult": 1.00,
        "acc_scale": 1.00,
        "rf_weight": 1.00,
        "cover_weight": 1.00,
        "focus_weight": 1.00,
        "noise_std": 0.0,
    },
    "superhuman": {
        "id": 2,
        "stat_mult": 1.20,
        "hp_mult": 1.15,
        "acc_scale": 1.15,
        "rf_weight": 1.35,
        "cover_weight": 1.30,
        "focus_weight": 1.50,
        "noise_std": 0.0,
    },
}


def resolve_difficulty_name(difficulty: str) -> str:
    """Resolve canonical Brutal AI difficulty name ('normal', 'veteran', 'superhuman')."""
    key = str(difficulty).strip().lower()
    if key not in CORE_DIFFICULTIES:
        raise ValueError(
            f"Unknown JaxCom-Core difficulty {difficulty!r}. "
            f"Choose from {tuple(CORE_DIFFICULTIES.keys())}."
        )
    return key


# ---------------------------------------------------------------------------
# Core Observation Channel Specifications
# ---------------------------------------------------------------------------
CORE_SPATIAL_CHANNELS = 13
CORE_PRIV_SPATIAL_CHANNELS = 8
CORE_ENTITY_FEATURES = 20
CORE_TURN_INFO_FEATURES = 5

CORE_SPATIAL_CHANNEL_NAMES: tuple[str, ...] = (
    "open",
    "half_cover",
    "full_wall",
    "explored",
    "visible",
    "last_seen_enemy",
    "ally_present",
    "ally_hp",
    "ally_tu",
    "ally_kneel",
    "enemy_present",
    "enemy_hp",
    "tile_lit",
)

CORE_PRIV_SPATIAL_CHANNEL_NAMES: tuple[str, ...] = (
    "open",
    "half_cover",
    "full_wall",
    "enemy_present",
    "enemy_hp",
    "enemy_tu",
    "enemy_facing_sin",
    "enemy_facing_cos",
)

CORE_ENTITY_FEATURE_NAMES: tuple[str, ...] = (
    "present",
    "is_ally",
    "pos_y_norm",
    "pos_x_norm",
    "hp_frac",
    "tu_frac",
    "facing_sin",
    "facing_cos",
    "kneeling",
    "armor_front",
    "armor_right",
    "armor_rear",
    "armor_left",
    "he_grenades_norm",
    "firing_acc_norm",
    "reactions_norm",
    "ammo_frac",
    "morale_frac",
    "is_frozen",
    "class_id_norm",
)

CORE_TURN_INFO_FEATURE_NAMES: tuple[str, ...] = (
    "turn_frac",
    "step_frac",
    "ally_alive_frac",
    "enemy_alive_frac",
    "active_team_flag",
)


# ---------------------------------------------------------------------------
# Static EnvParams Enable Flag Set for Core
# ---------------------------------------------------------------------------
# Every other `enable_*` flag on EnvParams is statically False so XLA never traces it.
CORE_ENABLED_FLAGS: frozenset[str] = frozenset({
    "enable_fow",
    "enable_reaction_fire",
    "enable_directional_armor",
    "enable_grenades",
    "enable_morale",
    "enable_reload",
    "enable_diag_clip",
    "enable_free_walk_turn",
    "enable_kneel_standup",
    "enable_spot_stop_before_rf",
    "enable_exact_rf_triggers",
    "enable_wall_blast_block",
    "enable_throw_arc_block",
    "enable_brutal_ai_v11",
    "enable_physical_ballistics",  # FIDELITY1: OXCE applyAccuracy ray (walls/cover/strays)
    "enable_panic_actions",
    "enable_exact_morale_panic",  # FIDELITY1: +15 recovery, 33/67 split
})


def is_core_mode(params: EnvParams) -> bool:
    """Static Python-level predicate: True iff params selects JaxCom-Core."""
    return bool(getattr(params, "core_mode", False))


def load_core_rules(base_rules: RulesTable | None = None) -> RulesTable:
    """Return a RulesTable patched with Core's 3 weapon classes at slots 0, 1, 2.

    Full mode (`load_openxcom_rules()`) is completely untouched.
    Because slots 0=Rifle, 1=Sniper, 2=Shotgun live directly in RulesTable, both
    Core env mechanics AND Brutal-OXCE AI read exact class weapon stats seamlessly.
    """
    r = load_openxcom_rules() if base_rules is None else base_rules
    idx = jnp.array([0, 1, 2], dtype=jnp.int32)
    return r.replace(
        weapon_power=r.weapon_power.at[idx].set(jnp.array(CORE_WPN_POWER, dtype=jnp.int32)),
        weapon_power_exact=r.weapon_power_exact.at[idx].set(jnp.array(CORE_WPN_POWER, dtype=jnp.int32)),
        weapon_acc_snap=r.weapon_acc_snap.at[idx].set(jnp.array(CORE_WPN_ACC_SNAP, dtype=jnp.int32)),
        weapon_acc_snap_exact=r.weapon_acc_snap_exact.at[idx].set(jnp.array(CORE_WPN_ACC_SNAP, dtype=jnp.int32)),
        weapon_acc_aimed=r.weapon_acc_aimed.at[idx].set(jnp.array(CORE_WPN_ACC_AIMED, dtype=jnp.int32)),
        weapon_acc_aimed_exact=r.weapon_acc_aimed_exact.at[idx].set(jnp.array(CORE_WPN_ACC_AIMED, dtype=jnp.int32)),
        weapon_acc_auto=r.weapon_acc_auto.at[idx].set(jnp.array(CORE_WPN_ACC_AUTO, dtype=jnp.int32)),
        weapon_tu_snap=r.weapon_tu_snap.at[idx].set(jnp.array(CORE_WPN_TU_SNAP, dtype=jnp.int32)),
        weapon_tu_snap_exact=r.weapon_tu_snap_exact.at[idx].set(jnp.array(CORE_WPN_TU_SNAP, dtype=jnp.int32)),
        weapon_tu_aimed=r.weapon_tu_aimed.at[idx].set(jnp.array(CORE_WPN_TU_AIMED, dtype=jnp.int32)),
        weapon_tu_aimed_exact=r.weapon_tu_aimed_exact.at[idx].set(jnp.array(CORE_WPN_TU_AIMED, dtype=jnp.int32)),
        weapon_tu_auto=r.weapon_tu_auto.at[idx].set(jnp.array(CORE_WPN_TU_AUTO, dtype=jnp.int32)),
        weapon_auto_shots=r.weapon_auto_shots.at[idx].set(jnp.array(CORE_WPN_AUTO_SHOTS, dtype=jnp.int32)),
        weapon_max_range=r.weapon_max_range.at[idx].set(jnp.array(CORE_WPN_MAX_RANGE, dtype=jnp.int32)),
        weapon_clip_size=r.weapon_clip_size.at[idx].set(jnp.array(CORE_WPN_CLIP_SIZE, dtype=jnp.int32)),
    )


def resolve_preset_name(preset: str) -> str:
    """Resolve canonical preset name (accepts core_easy/core_medium/core_hard/core_night and 20x20/30x30/40x40)."""
    key = CORE_PRESET_ALIASES.get(preset, preset)
    if key not in CORE_PRESETS:
        raise ValueError(
            f"Unknown JaxCom-Core preset {preset!r}. "
            f"Choose from {sorted(CORE_PRESETS.keys())} (or aliases {sorted(CORE_PRESET_ALIASES.keys())})."
        )
    return key


def make_core_params(
    rules: RulesTable | None = None,
    *,
    preset: str = "core_hard",
    squad_team0: tuple[int, ...] | list[int] | None = None,
    squad_team1: tuple[int, ...] | list[int] | None = None,
    difficulty: str = CORE_DIFFICULTY_VETERAN,
    apply_difficulty_stats: bool = True,
    map_gen: str = "blocks_fair",
    **overrides: Any,
) -> EnvParams:
    """Construct static EnvParams for JaxCom-Core.

    Every dropped Full-mode `enable_*` flag is explicitly forced to Python `False`
    (unless explicitly overridden for testing).
    """
    canon = resolve_preset_name(preset)
    diff_name = resolve_difficulty_name(difficulty)
    diff_spec = CORE_DIFFICULTIES[diff_name]
    spec = CORE_PRESETS[canon]
    core_rules = load_core_rules(rules)

    kw: dict[str, Any] = {}
    for f in dataclasses.fields(EnvParams):
        if f.name.startswith("enable_"):
            kw[f.name] = f.name in CORE_ENABLED_FLAGS or f.name in spec.get("extra_flags", ())

    default_sq = tuple(spec["squad"])
    sq0 = tuple(int(c) for c in squad_team0) if squad_team0 is not None else default_sq
    sq1 = tuple(int(c) for c in squad_team1) if squad_team1 is not None else (
        tuple(int(c) for c in squad_team0) if squad_team0 is not None else default_sq
    )

    kw.update({
        "rules": core_rules,
        "core_mode": True,
        "core_night": bool(spec["core_night"]),
        "core_use_tables": True,
        "core_squad_team0": sq0,
        "core_squad_team1": sq1,
        "core_ai_difficulty": diff_name,
        "core_map_gen": str(map_gen),
        # --- V4 HOOK lighting begin ---
        "core_lighting_v4": bool(spec.get("core_lighting_v4", False)),
        "core_enable_flares": bool(spec.get("core_enable_flares", False)),
        # --- V4 HOOK lighting end ---
        # Mirrored human squads (classes override per-unit weapon_id at reset)
        "asymmetric_mode": False,
        "world_shade": int(spec["world_shade"]),
        "team0_weapon_id": CORE_CLASS_RIFLE,
        "team1_weapon_id": CORE_CLASS_RIFLE,
        "team0_armor_id": ARMOR_NONE,
        "team1_armor_id": ARMOR_NONE,
        "n_floors": 1,
        "map_mode": 0,
        "close_start_prob": 0.5,
        "max_turns": 64,
        "max_steps_per_turn": 48,
        "win_reward": 20.0,
        "draw_penalty_mult": 1.25,
    })
    if apply_difficulty_stats and diff_name != CORE_DIFFICULTY_VETERAN:
        kw["team1_stat_mult"] = float(diff_spec["stat_mult"])
        kw["team1_hp_mult"] = float(diff_spec["hp_mult"])
    # --- V4 HOOK spawns begin ---
    from jaxcom.mechanics.core_spawns import apply_core_spawn_preset_kw as _apply_core_spawn_preset_kw
    _apply_core_spawn_preset_kw(kw, spec, map_gen)
    # --- V4 HOOK spawns end ---
    # --- V4 HOOK weapons begin ---
    from jaxcom.mechanics.core_weapons import apply_core_weapons_preset_kw as _apply_core_weapons_preset_kw
    _apply_core_weapons_preset_kw(kw, spec, overrides)
    # --- V4 HOOK weapons end ---
    # --- V4 HOOK presets begin ---
    kw.update(spec.get("v4_overrides", {}))
    # --- V4 HOOK presets end ---
    # --- V4 HOOK rf begin ---
    from jaxcom.mechanics.core_rf import apply_core_rf_preset_kw as _apply_core_rf_preset_kw
    _apply_core_rf_preset_kw(kw, spec)
    # --- V4 HOOK rf end ---
    # --- V4 HOOK species begin ---
    from jaxcom.mechanics.core_species import apply_core_species_preset_kw as _apply_core_species_preset_kw
    _apply_core_species_preset_kw(kw, spec)
    # --- V4 HOOK species end ---
    # --- V4 HOOK armor begin ---
    from jaxcom.mechanics.core_armor import apply_core_armor_preset_kw as _apply_core_armor_preset_kw
    _apply_core_armor_preset_kw(kw, spec)
    # --- V4 HOOK armor end ---
    # --- V4 HOOK brutal begin ---
    if canon.startswith("core_v4"):  # every v4 preset gets the OpenXcom fire and Brutal rules
        # OpenXcom has no per-turn action cap: 160 one-tile steps let 8 units spend their TU (v3 presets stop at 48).
        kw.update(core_ballistics_v4=True, core_brutal_v4=True, core_exact_rf=True, max_steps_per_turn=160)
    # --- V4 HOOK brutal end ---
    # --- V4 HOOK morale begin ---
    from jaxcom.mechanics.core_morale import apply_v4_morale as _apply_v4_morale
    _apply_v4_morale(kw, canon)
    # --- V4 HOOK morale end ---
    # --- V4 HOOK rf_sight begin ---
    from jaxcom.mechanics.core_sight import apply_v4_sight as _apply_v4_sight
    _apply_v4_sight(kw, canon)
    # --- V4 HOOK rf_sight end ---
    # --- V4 HOOK acc begin ---
    from jaxcom.mechanics.core_acc_v4 import apply_v4_acc as _apply_v4_acc
    _apply_v4_acc(kw, canon)
    # --- V4 HOOK acc end ---
    # --- V4 HOOK brutal_feat begin ---
    from jaxcom.bots.core_brutal_feat import apply_feat_preset_kw as _apply_feat_preset_kw
    _apply_feat_preset_kw(kw, canon)
    # --- V4 HOOK brutal_feat end ---
    kw.update(overrides)
    if kw.get("core_cpp_rules", False) and kw.get("core_weapon_set", "classic") == "xcom1":
        from jaxcom.mechanics.core_weapons import load_xcom1_core_rules as _load_xcom1_core_rules
        kw["rules"] = _load_xcom1_core_rules(kw["rules"], cpp_rules=True)
    # Keep world_shade coherent if core_night was explicitly overridden
    if kw.get("core_night", False) and int(kw.get("world_shade", 0)) == 0:
        kw["world_shade"] = 12
    return EnvParams(**kw)


def make_core_env_params(
    preset: str = "core_hard",
    *,
    height: int | None = None,
    width: int | None = None,
    units_per_team: int | None = None,
    rules: RulesTable | None = None,
    squad_team0: tuple[int, ...] | list[int] | None = None,
    squad_team1: tuple[int, ...] | list[int] | None = None,
    difficulty: str = CORE_DIFFICULTY_VETERAN,
    apply_difficulty_stats: bool = True,
    map_gen: str | None = None,
    **param_overrides: Any,
):
    """Build `(JaxComEnv, EnvParams)` for a JaxCom-Core preset.

    Named presets:
      - `"core_easy"`   (alias `"20x20"`): 20x20 map, 4v4 squads, daylight
      - `"core_medium"` (alias `"30x30"`): 30x30 map, 6v6 squads, daylight
      - `"core_hard"`   (alias `"40x40"`): 40x40 map, 8v8 squads, daylight
      - `"core_night"`:                    40x40 map, 8v8 squads, static Night lamps
      - `"core_large"`  (alias `"60x60"`): 60x60 map, 8v8 squads, daylight (smoke benchmark)
    """
    from jaxcom.env import JaxComEnv

    canon = resolve_preset_name(preset)
    spec = CORE_PRESETS[canon]
    h = int(spec["height"] if height is None else height)
    w = int(spec["width"] if width is None else width)
    # Default map: blocks_fair; block maps need >= 30x30, so smaller maps (core_easy 20x20) default to buildings.
    if map_gen is None:
        # --- V4 HOOK mapblocks begin ---
        if "map_gen" in spec:
            map_gen = str(spec["map_gen"])
        else:
        # --- V4 HOOK mapblocks end ---
            map_gen = "blocks_fair" if min(h, w) >= 30 else "buildings"
    u = int(spec["units_per_team"] if units_per_team is None else units_per_team)

    if squad_team0 is None and u != spec["units_per_team"]:
        squad_team0 = default_core_squad(u)
    if squad_team1 is None and u != spec["units_per_team"]:
        squad_team1 = default_core_squad(u)

    params = make_core_params(
        rules=rules,
        preset=canon,
        squad_team0=squad_team0,
        squad_team1=squad_team1,
        difficulty=difficulty,
        apply_difficulty_stats=apply_difficulty_stats,
        map_gen=map_gen,
        **param_overrides,
    )
    # core_cpp_rules: + STAY per unit (51 for N=8); other presets keep the 50-per-unit layout
    env = JaxComEnv(height=h, width=w, units_per_team=u, enable_cpp_actions=bool(params.core_cpp_rules))
    return env, params


# Friendly alias
make_core_env = make_core_env_params
