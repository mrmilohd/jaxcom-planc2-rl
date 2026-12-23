"""OpenXcom X-COM 1 YAML ruleset loader compiled into static JAX lookup tables.

Parses real files from OpenXcom/bin/standard/xcom1/ when available, with an
exact embedded fallback snapshot of the same X-COM 1 constants for portable
remote execution (e.g. Kaggle GPU kernels).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import yaml
import jax.numpy as jnp
from flax import struct


# Weapon IDs
WEAPON_RIFLE = 0
WEAPON_PISTOL = 1
WEAPON_LASER_RIFLE = 2
WEAPON_PLASMA_RIFLE = 3
WEAPON_HEAVY_PLASMA = 4
WEAPON_PLASMA_PISTOL = 5
WEAPON_AUTO_CANNON_HE = 6
WEAPON_ROCKET_LAUNCHER = 7
WEAPON_BLASTER_LAUNCHER = 8
WEAPON_STUN_LAUNCHER = 9
WEAPON_CYBERDISC_PLASMA = 10   # CYBERDISC_WEAPON (items.rul:1209): power=130 DT_PLASMA, infinite ammo, no auto
WEAPON_SECTOPOD_LASER = 11     # SECTOPOD_WEAPON  (items.rul:1304): power=100 DT_LASER, infinite ammo, 3-round auto
WEAPON_LASER_PISTOL = 12       # STR_LASER_PISTOL (items.rul:471): power=46 DT_LASER, 1-handed infinite clip
WEAPON_HEAVY_LASER = 13        # STR_HEAVY_LASER  (items.rul:518): power=85 DT_LASER, 2-handed infinite clip
WEAPON_HEAVY_CANNON = 14       # STR_HEAVY_CANNON + STR_HC_AP_AMMO (items.rul:268): power=56 DT_AP, clip=6
WEAPON_INCENDIARY_ROCKET = 15  # STR_ROCKET_LAUNCHER + STR_INCENDIARY_ROCKET (items.rul:456): power=90 DT_IN AOE
WEAPON_CELATID_ACID = 16       # CELATID_WEAPON (items.rul:1265): power=140 DT_ACID, arcingShot=True, infinite clip
WEAPON_HWP_LASER = 17          # STR_TANK_LASER_CANNON (items.rul:120-143): power=110 DT_LASER, infinite clip
WEAPON_HWP_ROCKET = 18         # STR_TANK_ROCKET_LAUNCHER + STR_HWP_ROCKETS (items.rul:82-119): power=85 DT_HE, clip=8
WEAPON_HWP_PLASMA = 19         # STR_HOVERTANK_PLASMA (items.rul:144-167): power=110 DT_PLASMA, infinite clip
WEAPON_HWP_FUSION = 20         # STR_HOVERTANK_LAUNCHER + STR_HWP_FUSION_BOMB (items.rul:168-199): power=140 DT_HE guided, clip=8
WEAPON_AC_AP = 21              # STR_AUTO_CANNON + STR_AC_AP_AMMO (items.rul:359-374): power=42 DT_AP, clip=14
WEAPON_AC_INCENDIARY = 22      # STR_AUTO_CANNON + STR_AC_I_AMMO (items.rul:389-403): power=48 DT_IN AOE, clip=14
WEAPON_HC_HE = 23              # STR_HEAVY_CANNON + STR_HC_HE_AMMO (items.rul:305-319): power=52 DT_HE AOE, clip=6
WEAPON_HC_INCENDIARY = 24      # STR_HEAVY_CANNON + STR_HC_I_AMMO (items.rul:320-334): power=60 DT_IN AOE, clip=6

# Armor IDs
ARMOR_NONE = 0
ARMOR_PERSONAL = 1
ARMOR_POWER_SUIT = 2
ARMOR_SECTOID = 3
ARMOR_FLYING_SUIT = 4
ARMOR_MUTON = 5
ARMOR_CHRYSSALID = 6
ARMOR_ETHEREAL = 7
ARMOR_SECTOPOD = 8
ARMOR_HWP = 9
ARMOR_CYBERDISC = 10
ARMOR_ZOMBIE = 11
ARMOR_FLOATER = 12             # FLOATER_ARMOR0  (armors.rul:121)
ARMOR_SNAKEMAN = 13            # SNAKEMAN_ARMOR0 (armors.rul:366)
ARMOR_REAPER = 14              # REAPER_ARMOR    (armors.rul:216): 2x2, under=4, DT_IN=1.7!
ARMOR_SILACOID = 15            # SILACOID_ARMOR  (armors.rul:606): 50/50/50, DT_IN=0.0, DT_HE=1.3!
ARMOR_CELATID = 16             # CELATID_ARMOR   (armors.rul:630): 20/20/20, DT_ACID=1.6
ARMOR_HOVERTANK = 17           # HOVERTANK_ARMOR (armors.rul:296-321): 130/130/130, under=100, flying 2x2!

# Alien & X-COM Species IDs (exact units.rul — all 11 vanilla alien races + Soldier/HWP/Zombie)
SPECIES_SOLDIER = 0
SPECIES_SECTOID = 1
SPECIES_MUTON = 2
SPECIES_CHRYSSALID = 3
SPECIES_ETHEREAL = 4
SPECIES_HWP = 5
SPECIES_CYBERDISC = 6
SPECIES_SECTOPOD = 7
SPECIES_ZOMBIE = 8
SPECIES_SILACOID = 9           # STR_SILACOID_TERRORIST (units.rul:688): SPECAB_BURNFLOOR fire trail!
SPECIES_FLOATER = 10           # STR_FLOATER_SOLDIER    (units.rul:311): flying shooter
SPECIES_SNAKEMAN = 11          # STR_SNAKEMAN_SOLDIER   (units.rul:479): armored terror shooter
SPECIES_REAPER = 12            # STR_REAPER_TERRORIST   (units.rul:455): 2x2 148-HP melee beast (15 TU, DT_IN=1.7!)
SPECIES_CELATID = 13           # STR_CELATID_TERRORIST  (units.rul:714): arcing 140-power DT_ACID spit!
SPECIES_HOVERTANK = 14         # STR_HOVERTANK_PLASMA/LAUNCHER (units.rul:65-105): 100 TU, 90 HP, 30 react, flying 2x2!

# Damage types matching OpenXcom ItemDamageType (RuleItem.h:27)
DT_NONE = 0
DT_AP = 1
DT_IN = 2
DT_HE = 3
DT_LASER = 4
DT_PLASMA = 5
DT_STUN = 6
DT_MELEE = 7
DT_ACID = 8
DT_SMOKE = 9


@struct.dataclass
class RulesTable:
    """Immutable JAX arrays holding exact OpenXcom weapon/armor/unit stats."""
    # Weapons: shape (NUM_WEAPONS,)
    weapon_power: jnp.ndarray          # int32
    weapon_power_exact: jnp.ndarray    # int32 (exact xcom1/items.rul power: AC-HE=44 vs 52, Cyberdisc=130, Sectopod=100)
    weapon_damage_type: jnp.ndarray    # int32
    weapon_acc_snap: jnp.ndarray       # int32 (percent)
    weapon_acc_auto: jnp.ndarray       # int32 (percent, 0 if unsupported)
    weapon_acc_aimed: jnp.ndarray      # int32 (percent)
    weapon_tu_snap: jnp.ndarray        # int32 (% of max_tu)
    weapon_tu_auto: jnp.ndarray        # int32 (% of max_tu, 0 if unsupported)
    weapon_tu_aimed: jnp.ndarray       # int32 (% of max_tu)
    # Exact xcom1/items.rul snap/aimed tables (enable_exact_xcom1_rules_and_cqc: Blaster tuSnap=0/tuAimed=66/accAimed=120, Tank Rocket accAimed=115)
    weapon_acc_snap_exact: jnp.ndarray   # int32 (percent)
    weapon_acc_aimed_exact: jnp.ndarray  # int32 (percent)
    weapon_tu_snap_exact: jnp.ndarray    # int32 (% of max_tu)
    weapon_tu_aimed_exact: jnp.ndarray   # int32 (% of max_tu)
    weapon_clip_size: jnp.ndarray      # int32 (-1 = infinite)
    weapon_auto_shots: jnp.ndarray     # int32 (typically 3)
    weapon_max_range: jnp.ndarray      # int32 (tiles)
    weapon_two_handed: jnp.ndarray     # bool  (items.rul twoHanded)
    weapon_weight: jnp.ndarray         # int32 (items.rul weight for encumbrance)
    weapon_arcing: jnp.ndarray         # bool  (items.rul arcingShot, e.g. CELATID_WEAPON)
    weapon_blast_radius: jnp.ndarray   # float32 (AOE direct-fire blast radius: 0=point, 2.5=AC-HE, 3.5=Rocket, 4.0=Blaster, 3.0=Stun/Incendiary)

    # Armors: shape (NUM_ARMORS, 4) -> [FRONT, RIGHT, REAR, LEFT]
    armor_sides: jnp.ndarray           # int32 (NUM_ARMORS, 4)
    # Exact OpenXcom armors.rul underArmor (SIDE_UNDER) for ground blasts (12 armors incl. ZOMBIE)
    armor_under: jnp.ndarray           # int32 (12,)
    # Exact OpenXcom armors.rul damageModifier per [DT_NONE, DT_AP, DT_IN, DT_HE, DT_LASER, DT_PLASMA, DT_STUN]
    armor_dmg_mod: jnp.ndarray         # float32 (NUM_ARMORS, 7)
    # Exact 12-armor x 4-side and 12-armor x 10-damage-type tables from xcom1/armors.rul (enable_exact_damage_types)
    armor_sides_exact: jnp.ndarray     # int32 (12, 4)
    armor_dmg_mod_exact: jnp.ndarray   # float32 (12, 10) [NONE, AP, IN, HE, LASER, PLASMA, STUN, MELEE, ACID, SMOKE]

    # Soldier stat ranges from soldiers.rul: [min, max]
    soldier_tu_range: jnp.ndarray      # int32 (2,)
    soldier_hp_range: jnp.ndarray      # int32 (2,)
    soldier_stamina_range: jnp.ndarray # int32 (2,)
    soldier_react_range: jnp.ndarray   # int32 (2,)
    soldier_firing_range: jnp.ndarray  # int32 (2,)
    soldier_bravery_range: jnp.ndarray # int32 (2,)

    # Sectoid soldier stats from units.rul: [tu, hp, stamina, react, firing, bravery, energy_rec]
    sectoid_stats: jnp.ndarray         # int32 (7,)
    # Full species table (15, 9): [tu, hp, stamina, react, firing, throwing, bravery, psi_skill, psi_str]
    species_stats: jnp.ndarray         # int32 (15, 9)
    # Exact xcom1/units.rul species stats (enable_exact_xcom1_rules_and_cqc: fixes Sectopod/Silacoid/Ethereal/Zombie/Chryssalid)
    species_stats_exact: jnp.ndarray   # int32 (15, 9)
    # Exact xcom1/units.rul energyRecovery per species (0 = soldier -> tu // 3; Unit.cpp default = 30)
    species_energy_rec: jnp.ndarray    # int32 (15,)
    # Exact xcom1/units.rul health per species (fixes Sectopod 96 vs 210, Chryssalid 96 vs 95, Zombie 84 vs 80)
    species_hp_exact: jnp.ndarray      # int32 (15,)
    # Exact xcom1/units.rul melee skill, strength & spotting intelligence per species [SOLDIER..HOVERTANK]
    species_melee: jnp.ndarray         # int32 (15,)
    species_strength: jnp.ndarray      # int32 (15,)
    species_intelligence: jnp.ndarray  # int32 (15,) units.rul intelligence (legacy snapshot)
    species_intelligence_exact: jnp.ndarray  # int32 (15,) exact xcom1/units.rul intelligence (enable_exact_xcom1_rules_and_cqc)

    # Global OpenXcom combat constants from difficulty.rul & items.rul (static compile-time constants: 0 H2D)
    damage_range: int = struct.field(pytree_node=False, default=100)            # 0% to 200% of weapon power
    explosive_damage_range: int = struct.field(pytree_node=False, default=50)   # 50% to 150% of HE power
    he_grenade_power: int = struct.field(pytree_node=False, default=50)         # STR_GRENADE
    alien_grenade_power: int = struct.field(pytree_node=False, default=90)      # STR_ALIEN_GRENADE
    flare_power: int = struct.field(pytree_node=False, default=15)              # STR_ELECTRO_FLARE
    prox_grenade_power: int = struct.field(pytree_node=False, default=70)       # STR_PROXIMITY_GRENADE
    stun_rod_power: int = struct.field(pytree_node=False, default=65)           # STR_STUN_ROD (DT_STUN)
    stun_rod_tu_pct: int = struct.field(pytree_node=False, default=30)          # STR_STUN_ROD tuMelee=30%
    medikit_tu: int = struct.field(pytree_node=False, default=10)               # STR_MEDI_KIT flat tuUse=10
    medikit_hp_rec: int = struct.field(pytree_node=False, default=3)            # STR_MEDI_KIT healthRecovery=3
    medikit_stun_rec: int = struct.field(pytree_node=False, default=4)          # STR_MEDI_KIT stunRecovery=4
    medikit_energy_rec: int = struct.field(pytree_node=False, default=10)       # STR_MEDI_KIT energyRecovery=10
    reload_tu: int = struct.field(pytree_node=False, default=15)                # Exact OpenXcom clip reload cost (15 TU)


# Exact snapshot extracted directly from OpenXcom/bin/standard/xcom1/*.rul
_DEFAULT_SNAPSHOT: Dict[str, Any] = {
    "weapons": [
        # STR_RIFLE + STR_RIFLE_CLIP
        dict(power=30, damageType=DT_AP, accSnap=60, accAuto=35, accAimed=110, tuSnap=25, tuAuto=35, tuAimed=80, clip=20, autoShots=3, maxRange=20, twoHanded=True),
        # STR_PISTOL + STR_PISTOL_CLIP
        dict(power=26, damageType=DT_AP, accSnap=60, accAuto=0, accAimed=78, tuSnap=18, tuAuto=0, tuAimed=30, clip=12, autoShots=0, maxRange=18, twoHanded=False),
        # STR_LASER_RIFLE
        dict(power=60, damageType=DT_LASER, accSnap=65, accAuto=46, accAimed=100, tuSnap=25, tuAuto=34, tuAimed=50, clip=-1, autoShots=3, maxRange=20, twoHanded=True),
        # STR_PLASMA_RIFLE + STR_PLASMA_RIFLE_CLIP
        dict(power=80, damageType=DT_PLASMA, accSnap=86, accAuto=55, accAimed=100, tuSnap=30, tuAuto=36, tuAimed=60, clip=28, autoShots=3, maxRange=20, twoHanded=True),
        # STR_HEAVY_PLASMA + STR_HEAVY_PLASMA_CLIP
        dict(power=115, damageType=DT_PLASMA, accSnap=75, accAuto=50, accAimed=110, tuSnap=30, tuAuto=35, tuAimed=60, clip=35, autoShots=3, maxRange=20, twoHanded=True),
        # STR_PLASMA_PISTOL + STR_PLASMA_PISTOL_CLIP (classic Sectoid sidearm)
        dict(power=52, damageType=DT_PLASMA, accSnap=65, accAuto=50, accAimed=85, tuSnap=30, tuAuto=30, tuAimed=60, clip=26, autoShots=3, maxRange=20, twoHanded=False),
        # STR_AUTO_CANNON + STR_AC_HE_AMMO (Stage 5 explosive splash rounds!)
        dict(power=52, damageType=DT_HE, accSnap=56, accAuto=32, accAimed=82, tuSnap=33, tuAuto=40, tuAimed=80, clip=14, autoShots=3, maxRange=20, twoHanded=True),
        # STR_ROCKET_LAUNCHER + STR_LARGE_ROCKET (Stage 5 heavy HE rocket!)
        dict(power=100, damageType=DT_HE, accSnap=55, accAuto=0, accAimed=115, tuSnap=45, tuAuto=0, tuAimed=75, clip=1, autoShots=0, maxRange=20, twoHanded=True),
        # STR_BLASTER_LAUNCHER + STR_BLASTER_BOMB (Stage 5 guided indirect mega-blast!)
        dict(power=200, damageType=DT_HE, accSnap=100, accAuto=0, accAimed=100, tuSnap=80, tuAuto=0, tuAimed=80, clip=1, autoShots=0, maxRange=25, twoHanded=True),
        # STR_SMALL_LAUNCHER + STR_STUN_BOMB (Stage 5 AoE stun bomb!)
        dict(power=90, damageType=DT_STUN, accSnap=65, accAuto=0, accAimed=110, tuSnap=40, tuAuto=0, tuAimed=75, clip=1, autoShots=0, maxRange=20, twoHanded=True),
        # CYBERDISC_WEAPON (items.rul:1209-1227: power=130 DT_PLASMA, infinite clip, no auto!)
        dict(power=130, damageType=DT_PLASMA, accSnap=75, accAuto=0, accAimed=110, tuSnap=30, tuAuto=0, tuAimed=60, clip=-1, autoShots=0, maxRange=20, twoHanded=False),
        # SECTOPOD_WEAPON (items.rul:1304-1322: power=100 DT_LASER, infinite clip, 3-shot auto!)
        dict(power=100, damageType=DT_LASER, accSnap=75, accAuto=50, accAimed=110, tuSnap=30, tuAuto=35, tuAimed=60, clip=-1, autoShots=3, maxRange=20, twoHanded=False),
        # STR_LASER_PISTOL (items.rul:471-493)
        dict(power=46, damageType=DT_LASER, accSnap=40, accAuto=28, accAimed=68, tuSnap=20, tuAuto=25, tuAimed=55, clip=-1, autoShots=3, maxRange=20, twoHanded=False),
        # STR_HEAVY_LASER (items.rul:518-539)
        dict(power=85, damageType=DT_LASER, accSnap=50, accAuto=0, accAimed=84, tuSnap=33, tuAuto=0, tuAimed=75, clip=-1, autoShots=0, maxRange=20, twoHanded=True),
        # STR_HEAVY_CANNON + STR_HC_AP_AMMO (items.rul:268-304)
        dict(power=56, damageType=DT_AP, accSnap=60, accAuto=0, accAimed=90, tuSnap=33, tuAuto=0, tuAimed=80, clip=6, autoShots=0, maxRange=20, twoHanded=True),
        # STR_ROCKET_LAUNCHER + STR_INCENDIARY_ROCKET (items.rul:456-470)
        dict(power=90, damageType=DT_IN, accSnap=55, accAuto=0, accAimed=115, tuSnap=45, tuAuto=0, tuAimed=75, clip=1, autoShots=0, maxRange=20, twoHanded=True),
        # CELATID_WEAPON (items.rul:1265-1286: power=140 DT_ACID, arcingShot=True!)
        dict(power=140, damageType=DT_ACID, accSnap=75, accAuto=0, accAimed=110, tuSnap=30, tuAuto=0, tuAimed=60, clip=-1, autoShots=0, maxRange=20, twoHanded=False),
        # STR_TANK_LASER_CANNON (items.rul:120-143)
        dict(power=110, damageType=DT_LASER, accSnap=50, accAuto=0, accAimed=85, tuSnap=33, tuAuto=0, tuAimed=75, clip=-1, autoShots=0, maxRange=20, twoHanded=False),
        # STR_TANK_ROCKET_LAUNCHER + STR_HWP_ROCKETS (items.rul:82-119)
        dict(power=85, damageType=DT_HE, accSnap=55, accAuto=0, accAimed=80, tuSnap=45, tuAuto=0, tuAimed=75, clip=8, autoShots=0, maxRange=20, twoHanded=False),
        # STR_HOVERTANK_PLASMA (items.rul:144-167)
        dict(power=110, damageType=DT_PLASMA, accSnap=85, accAuto=0, accAimed=100, tuSnap=30, tuAuto=0, tuAimed=60, clip=-1, autoShots=0, maxRange=20, twoHanded=False),
        # STR_HOVERTANK_LAUNCHER + STR_HWP_FUSION_BOMB (items.rul:168-199)
        dict(power=140, damageType=DT_HE, accSnap=0, accAuto=0, accAimed=100, tuSnap=0, tuAuto=0, tuAimed=66, clip=8, autoShots=0, maxRange=25, twoHanded=False),
        # STR_AUTO_CANNON + STR_AC_AP_AMMO (items.rul:359-374)
        dict(power=42, damageType=DT_AP, accSnap=56, accAuto=32, accAimed=82, tuSnap=33, tuAuto=40, tuAimed=80, clip=14, autoShots=3, maxRange=20, twoHanded=True),
        # STR_AUTO_CANNON + STR_AC_I_AMMO (items.rul:389-403)
        dict(power=48, damageType=DT_IN, accSnap=56, accAuto=32, accAimed=82, tuSnap=33, tuAuto=40, tuAimed=80, clip=14, autoShots=3, maxRange=20, twoHanded=True),
        # STR_HEAVY_CANNON + STR_HC_HE_AMMO (items.rul:305-319)
        dict(power=52, damageType=DT_HE, accSnap=60, accAuto=0, accAimed=90, tuSnap=33, tuAuto=0, tuAimed=80, clip=6, autoShots=0, maxRange=20, twoHanded=True),
        # STR_HEAVY_CANNON + STR_HC_I_AMMO (items.rul:320-334)
        dict(power=60, damageType=DT_IN, accSnap=60, accAuto=0, accAimed=90, tuSnap=33, tuAuto=0, tuAimed=80, clip=6, autoShots=0, maxRange=20, twoHanded=True),
    ],
    # Exact xcom1/items.rul weapon power (fixes STR_AC_HE_AMMO=44 vs base 52)
    "weapon_power_exact": [30, 26, 60, 80, 115, 52, 44, 100, 200, 90, 130, 100, 46, 85, 56, 90, 140, 110, 85, 110, 140, 42, 48, 52, 60],
    # Exact xcom1/items.rul snap/aimed accuracy & TU overrides (Blaster L814: tuSnap=0, accSnap=0, tuAimed=66, accAimed=120; Tank Rocket L100: accAimed=115)
    "weapon_acc_snap_exact": [60, 60, 65, 86, 75, 65, 56, 55, 0, 65, 75, 75, 40, 50, 60, 55, 75, 50, 55, 85, 0, 56, 56, 60, 60],
    "weapon_acc_aimed_exact": [110, 78, 100, 100, 110, 85, 82, 115, 120, 110, 110, 110, 68, 84, 90, 115, 110, 85, 115, 100, 100, 82, 82, 90, 90],
    "weapon_tu_snap_exact": [25, 18, 25, 30, 30, 30, 33, 45, 0, 40, 30, 30, 20, 33, 33, 45, 30, 33, 45, 30, 0, 33, 33, 33, 33],
    "weapon_tu_aimed_exact": [80, 30, 50, 60, 60, 60, 80, 75, 66, 75, 60, 60, 55, 75, 80, 75, 60, 75, 75, 60, 66, 80, 80, 80, 80],
    # Exact xcom1/items.rul weapon weight
    "weapon_weight": [8, 5, 8, 5, 8, 3, 19, 10, 16, 10, 3, 3, 7, 18, 18, 10, 3, 1, 1, 1, 1, 19, 19, 18, 18],
    # Exact xcom1/items.rul arcingShot flags (True only for CELATID_WEAPON)
    "weapon_arcing": [False] * 16 + [True] + [False] * 8,
    # Direct-fire AOE blast radius (0.0=point, 2.5=AC-HE/HC-HE/HC-I, 2.0=AC-I, 3.5=Rocket/HWP-Rocket, 4.0=Blaster/Fusion, 3.0=Stun/Incendiary)
    "weapon_blast_radius": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 3.5, 4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 3.5, 0.0, 4.0, 0.0, 2.0, 2.5, 2.5],
    "armors": [
        # 0: STR_NONE_UC: front=12, side=8, rear=5
        [12, 8, 5, 8],
        # 1: STR_PERSONAL_ARMOR_UC: front=50, side=40, rear=30
        [50, 40, 30, 40],
        # 2: STR_POWER_SUIT_UC: front=100, side=80, rear=70
        [100, 80, 70, 80],
        # 3: SECTOID_ARMOR0: front=4, side=3, rear=2
        [4, 3, 2, 3],
        # 4: STR_FLYING_SUIT_UC: front=115, side=90, rear=80 (3D Flight!)
        [115, 90, 80, 90],
        # 5: MUTON_ARMOR0: front=20, side=20, rear=20
        [20, 20, 20, 20],
        # 6: CHRYSSALID_ARMOR0: front=17, side=17, rear=17
        [17, 17, 17, 17],
        # 7: ETHEREAL_ARMOR0: front=35, side=35, rear=35 (3D Flight + Psi!)
        [35, 35, 35, 35],
        # 8: SECTOPOD_ARMOR0: front=145, side=130, rear=100 (2x2 Laser-weak!)
        [145, 130, 100, 130],
        # 9: TANK_ARMOR: front=90, side=75, rear=60
        [90, 75, 60, 75],
        # 10: CYBERDISC_ARMOR0: front=34, side=34, rear=34 (2x2 Flight + Death-Blast!)
        [34, 34, 34, 34],
    ],
    # Exact OpenXcom xcom1/armors.rul underArmor for SIDE_UNDER [NONE..ZOMBIE, FLOATER..CELATID, HOVERTANK]
    "armor_under": [2, 30, 60, 2, 70, 10, 34, 35, 90, 60, 34, 4, 12, 12, 4, 10, 20, 100],
    # Exact OpenXcom xcom1/armors.rul 4-side armor [NONE..ZOMBIE, FLOATER..CELATID, HOVERTANK] (enable_exact_damage_types)
    "armor_sides_exact": [
        [12, 8, 5, 8],      # 0: STR_NONE_UC
        [50, 40, 30, 40],   # 1: STR_PERSONAL_ARMOR_UC
        [100, 80, 70, 80],  # 2: STR_POWER_SUIT_UC
        [4, 3, 2, 3],       # 3: SECTOID_ARMOR0
        [110, 90, 80, 90],  # 4: STR_FLYING_SUIT_UC (exact front=110!)
        [20, 20, 20, 20],   # 5: MUTON_ARMOR0
        [34, 34, 34, 34],   # 6: CHRYSSALID_ARMOR (exact 34!)
        [35, 35, 35, 35],   # 7: ETHEREAL_ARMOR0
        [145, 130, 100, 130], # 8: SECTOPOD_ARMOR
        [90, 75, 60, 75],   # 9: TANK_ARMOR
        [34, 34, 34, 34],   # 10: CYBERDISC_ARMOR
        [4, 4, 4, 4],       # 11: ZOMBIE_ARMOR
        [8, 6, 4, 6],       # 12: FLOATER_ARMOR0
        [20, 18, 16, 18],   # 13: SNAKEMAN_ARMOR0
        [28, 28, 28, 28],   # 14: REAPER_ARMOR (2x2, under=4, DT_IN=1.7!)
        [50, 50, 50, 50],   # 15: SILACOID_ARMOR (DT_IN=0.0, DT_HE=1.3!)
        [20, 20, 20, 20],   # 16: CELATID_ARMOR
        [130, 130, 130, 130], # 17: HOVERTANK_ARMOR (armors.rul:296-307)
    ],
    # Exact OpenXcom xcom1/armors.rul 10-column damageModifier [NONE, AP, IN, HE, LASER, PLASMA, STUN, MELEE, ACID, SMOKE]
    "armor_dmg_mod_exact": [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 1.0],  # 0: STR_NONE_UC
        [1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 0.9, 1.0, 1.1, 1.0],  # 1: STR_PERSONAL_ARMOR_UC
        [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0],  # 2: STR_POWER_SUIT_UC (Fire/Smoke immune!)
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 0.0],  # 3: SECTOID_ARMOR0
        [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0],  # 4: STR_FLYING_SUIT_UC (Fire/Smoke immune!)
        [1.0, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],  # 5: MUTON_ARMOR0 (AP 0.6!)
        [1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 0.0],  # 6: CHRYSSALID_ARMOR
        [1.0, 1.0, 0.7, 1.0, 1.0, 1.0, 0.8, 1.0, 1.0, 0.0],  # 7: ETHEREAL_ARMOR0
        [1.0, 1.0, 1.0, 0.8, 1.5, 0.8, 1.0, 1.0, 1.0, 0.0],  # 8: SECTOPOD_ARMOR (Laser 1.5, Stun 1.0!)
        [1.0, 1.0, 0.4, 0.75, 1.0, 1.0, 0.0, 0.9, 0.4, 0.0], # 9: TANK_ARMOR
        [1.0, 0.8, 1.0, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],  # 10: CYBERDISC_ARMOR (AP 0.8, HE 0.6, Stun 1.0!)
        [1.0, 0.6, 1.0, 0.8, 0.7, 0.7, 0.0, 1.0, 1.0, 0.0],  # 11: ZOMBIE_ARMOR
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 0.0],  # 12: FLOATER_ARMOR0
        [1.0, 1.0, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],  # 13: SNAKEMAN_ARMOR0
        [1.0, 1.0, 1.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],  # 14: REAPER_ARMOR (DT_IN=1.7!)
        [1.0, 1.0, 0.0, 1.3, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],  # 15: SILACOID_ARMOR (DT_IN=0.0, DT_HE=1.3!)
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.6, 0.0],  # 16: CELATID_ARMOR
        [1.0, 1.0, 0.4, 0.75, 1.0, 1.0, 0.0, 0.9, 0.4, 0.0], # 17: HOVERTANK_ARMOR (armors.rul:312-321)
    ],
    # Exact OpenXcom xcom1/units.rul health per species [SOLDIER..SILACOID, FLOATER..CELATID, HOVERTANK]
    "species_hp_exact": [35, 30, 125, 96, 55, 90, 120, 96, 84, 114, 35, 45, 148, 68, 90],
    # Exact OpenXcom armors.rul damageModifier [NONE, AP, IN, HE, LASER, PLASMA, STUN]
    "armor_dmg_mod": [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 0: NONE
        [1.0, 1.0, 0.9, 1.0, 0.9, 1.0, 1.0],  # 1: PERSONAL
        [1.0, 1.0, 0.7, 0.9, 0.8, 1.0, 0.8],  # 2: POWER_SUIT
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 3: SECTOID
        [1.0, 1.0, 0.7, 0.9, 0.8, 1.0, 0.8],  # 4: FLYING_SUIT
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 5: MUTON
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 6: CHRYSSALID
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 7: ETHEREAL
        [1.0, 0.8, 0.8, 0.8, 1.5, 0.8, 0.0],  # 8: SECTOPOD (150% Laser weakness, immune to Stun!)
        [1.0, 1.0, 0.8, 0.8, 1.0, 1.0, 0.0],  # 9: HWP TANK (immune to Stun!)
        [1.0, 1.0, 0.6, 1.0, 1.0, 1.0, 0.0],  # 10: CYBERDISC (immune to Stun!)
    ],
    # Exact units.rul species table: [tu, hp, stamina, react, firing, throwing, bravery, psi_skill, psi_str]
    "species_stats": [
        [55, 35, 55, 45, 55, 65, 40,  0, 50],  # 0: SOLDIER (baseline; randomized per soldier)
        [54, 30, 90, 63, 52, 58, 80,  0, 40],  # 1: SECTOID_SOLDIER
        [56, 125, 90, 60, 54, 62, 80,  0, 25], # 2: MUTON_SOLDIER (high HP, weak PsiStr=25!)
        [110, 95, 140, 70, 0,  0, 100, 0, 50], # 3: CHRYSSALID (110 TU melee zombifier!)
        [68, 55, 96, 75, 75, 80, 80, 45, 50],  # 4: ETHEREAL (flying + Psi!)
        [70, 90, 100, 20, 60,  0, 110, 0, 100],# 5: HWP TANK (reactions=20, throwing=0)
        [62, 120, 90, 64, 60,  0, 110, 0, 100],# 6: CYBERDISC (reactions=64, flying, explodes on death)
        [56, 210, 100, 60, 72, 0, 110, 0, 100],# 7: SECTOPOD (2x2 juggernaut, 150% Laser weakness!)
        [40, 80, 80, 40,  0,  0, 110,  0, 80], # 8: ZOMBIE (hatches Chryssalid on death!)
        [40, 114, 90, 40, 0,  0, 110,  0, 70], # 9: SILACOID (SPECAB_BURNFLOOR!)
        [50, 35, 90, 50, 50, 58, 80,   0, 35], # 10: FLOATER_SOLDIER (flying shooter!)
        [40, 45, 80, 45, 58, 65, 80,   0, 40], # 11: SNAKEMAN_SOLDIER
        [62, 148, 90, 64, 0,  0, 90,   0, 35], # 12: REAPER_TERRORIST (2x2 melee beast!)
        [70, 68, 90, 40, 100, 0, 90,   0, 80], # 13: CELATID_TERRORIST (arcing DT_ACID!)
        [100, 90, 100, 30, 60, 0, 110, 0, 100],# 14: HOVERTANK (units.rul:65-105, flying 2x2!)
    ],
    # Exact xcom1/units.rul species table (enable_exact_xcom1_rules_and_cqc):
    # Fixes Sectopod [62,96,90,64,60], Silacoid [40,114,80,40,0,0,100,0,80], Ethereal [68,55,96,75,74,80,80,40,50],
    # Zombie [40,84,110,40,0,0,110,0,80], Chryssalid [110,96,140,70,0,0,100,0,50]!
    "species_stats_exact": [
        [55, 35, 55, 45, 55, 65, 40,  0, 50],   # 0: SOLDIER
        [54, 30, 90, 63, 52, 58, 80,  0, 40],   # 1: STR_SECTOID_SOLDIER
        [56, 125, 90, 60, 54, 62, 80,  0, 25],  # 2: STR_MUTON_SOLDIER
        [110, 96, 140, 70, 0,  0, 100, 0, 50],  # 3: STR_CHRYSSALID_TERRORIST
        [68, 55, 96, 75, 74, 80, 80, 40, 50],   # 4: STR_ETHEREAL_SOLDIER
        [70, 90, 100, 20, 60,  0, 110, 0, 100], # 5: STR_TANK_LASER_CANNON
        [62, 120, 90, 64, 60,  0, 110, 0, 100], # 6: STR_CYBERDISC_TERRORIST
        [62, 96, 90, 64, 60,  0, 110, 0, 100],  # 7: STR_SECTOPOD_TERRORIST
        [40, 84, 110, 40,  0,  0, 110, 0, 80],  # 8: STR_ZOMBIE
        [40, 114, 80, 40,  0,  0, 100, 0, 80],  # 9: STR_SILACOID_TERRORIST
        [50, 35, 90, 50, 50, 58, 80,  0, 35],   # 10: STR_FLOATER_SOLDIER
        [40, 45, 80, 45, 58, 65, 80,  0, 40],   # 11: STR_SNAKEMAN_SOLDIER
        [62, 148, 90, 64,  0,  0, 90,  0, 35],  # 12: STR_REAPER_TERRORIST
        [70, 68, 90, 40, 100,  0, 90,  0, 80],  # 13: STR_CELATID_TERRORIST
        [100, 90, 100, 30, 60, 0, 110, 0, 100], # 14: STR_HOVERTANK_PLASMA
    ],
    # Exact xcom1/units.rul energyRecovery [SOLDIER..CELATID, HOVERTANK]
    "species_energy_rec": [0, 30, 40, 40, 40, 50, 50, 50, 20, 40, 30, 30, 34, 40, 50],
    # Exact xcom1/units.rul melee skill [SOLDIER..CELATID, HOVERTANK]
    "species_melee": [50, 76, 76, 80, 85, 0, 0, 80, 80, 80, 70, 76, 80, 80, 70],
    # Exact xcom1/units.rul strength [SOLDIER..CELATID, HOVERTANK]
    "species_strength": [30, 30, 70, 110, 48, 90, 90, 90, 84, 70, 40, 47, 90, 70, 60],
    # Legacy snapshot intelligence [SOLDIER..HOVERTANK]
    "species_intelligence": [4, 2, 2, 2, 7, 4, 6, 8, 2, 3, 4, 2, 2, 3, 2],
    # Exact xcom1/units.rul intelligence (turns enemy position remembered) [SOLDIER..HOVERTANK]
    "species_intelligence_exact": [4, 3, 2, 4, 6, 2, 5, 4, 3, 3, 4, 2, 2, 3, 2],
    "soldier_min": dict(tu=50, health=25, stamina=40, reactions=30, firing=40, bravery=10),
    "soldier_max": dict(tu=60, health=40, stamina=70, reactions=60, firing=70, bravery=60),
    "sectoid": dict(tu=54, health=30, stamina=90, reactions=63, firing=52, bravery=80, energyRecovery=30),
    "damage_range": 100,
    "explosive_damage_range": 50,
    "he_grenade_power": 50,
    "alien_grenade_power": 90,
    "flare_power": 15,
    "prox_grenade_power": 70,
    "stun_rod_power": 65,
    "stun_rod_tu_pct": 30,
    "medikit_tu": 10,
    "medikit_hp_rec": 3,
    "medikit_stun_rec": 4,
    "medikit_energy_rec": 10,
    "reload_tu": 15,
}


def _load_yaml_list(path: Path, key: str) -> Dict[str, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    out: Dict[str, Dict[str, Any]] = {}
    for entry in data.get(key, []):
        if "type" in entry:
            out[entry["type"]] = entry
    return out


def load_openxcom_rules(xcom1_dir: str | Path | None = None) -> RulesTable:
    """Load exact OpenXcom X-COM 1 rules from YAML if present, else embedded snapshot."""
    if xcom1_dir is None:
        candidate = Path(__file__).resolve().parent.parent / "OpenXcom" / "bin" / "standard" / "xcom1"
        if candidate.is_dir():
            xcom1_dir = candidate

    snap = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v) for k, v in _DEFAULT_SNAPSHOT.items()}

    if xcom1_dir is not None:
        base = Path(xcom1_dir)
        items_path = base / "items.rul"
        armors_path = base / "armors.rul"
        soldiers_path = base / "soldiers.rul"
        units_path = base / "units.rul"
        diff_path = base / "difficulty.rul"

        if items_path.exists():
            items = _load_yaml_list(items_path, "items")
            weapon_specs = [
                ("STR_RIFLE", "STR_RIFLE_CLIP"),
                ("STR_PISTOL", "STR_PISTOL_CLIP"),
                ("STR_LASER_RIFLE", None),
                ("STR_PLASMA_RIFLE", "STR_PLASMA_RIFLE_CLIP"),
                ("STR_HEAVY_PLASMA", "STR_HEAVY_PLASMA_CLIP"),
                ("STR_PLASMA_PISTOL", "STR_PLASMA_PISTOL_CLIP"),
                ("STR_AUTO_CANNON", "STR_AC_HE_AMMO"),
                ("STR_ROCKET_LAUNCHER", "STR_LARGE_ROCKET"),
                ("STR_BLASTER_LAUNCHER", "STR_BLASTER_BOMB"),
                ("STR_SMALL_LAUNCHER", "STR_STUN_BOMB"),
                ("CYBERDISC_WEAPON", None),
                ("SECTOPOD_WEAPON", None),
                ("STR_LASER_PISTOL", None),
                ("STR_HEAVY_LASER", None),
                ("STR_HEAVY_CANNON", "STR_HC_AP_AMMO"),
                ("STR_ROCKET_LAUNCHER", "STR_INCENDIARY_ROCKET"),
                ("CELATID_WEAPON", None),
                ("STR_TANK_LASER_CANNON", None),
                ("STR_TANK_ROCKET_LAUNCHER", "STR_HWP_ROCKETS"),
                ("STR_HOVERTANK_PLASMA", None),
                ("STR_HOVERTANK_LAUNCHER", "STR_HWP_FUSION_BOMB"),
                ("STR_AUTO_CANNON", "STR_AC_AP_AMMO"),
                ("STR_AUTO_CANNON", "STR_AC_I_AMMO"),
                ("STR_HEAVY_CANNON", "STR_HC_HE_AMMO"),
                ("STR_HEAVY_CANNON", "STR_HC_I_AMMO"),
            ]
            weapons = []
            for idx, (w_name, a_name) in enumerate(weapon_specs):
                w = items.get(w_name, {})
                a = items.get(a_name, {}) if a_name else w
                fb = _DEFAULT_SNAPSHOT["weapons"][idx]
                acc_auto = int(w.get("accuracyAuto", fb["accAuto"]))
                tu_auto = int(w.get("tuAuto", fb["tuAuto"]))
                weapons.append(dict(
                    power=int(a.get("power", fb["power"])),
                    damageType=int(a.get("damageType", fb["damageType"])),
                    accSnap=int(w.get("accuracySnap", fb["accSnap"])),
                    accAuto=acc_auto,
                    accAimed=int(w.get("accuracyAimed", fb["accAimed"])),
                    tuSnap=int(w.get("tuSnap", fb["tuSnap"])),
                    tuAuto=tu_auto,
                    tuAimed=int(w.get("tuAimed", fb["tuAimed"])),
                    clip=int(a.get("clipSize", w.get("clipSize", fb["clip"]))),
                    autoShots=3 if tu_auto > 0 else 0,
                    maxRange=int(w.get("maxRange", fb["maxRange"])),
                    twoHanded=bool(w.get("twoHanded", fb["twoHanded"])),
                ))
            snap["weapons"] = weapons
            if "STR_GRENADE" in items:
                snap["he_grenade_power"] = int(items["STR_GRENADE"].get("power", 50))
            if "STR_ALIEN_GRENADE" in items:
                snap["alien_grenade_power"] = int(items["STR_ALIEN_GRENADE"].get("power", 90))
            if "STR_ELECTRO_FLARE" in items:
                snap["flare_power"] = int(items["STR_ELECTRO_FLARE"].get("power", 15))
            if "STR_PROXIMITY_GRENADE" in items:
                snap["prox_grenade_power"] = int(items["STR_PROXIMITY_GRENADE"].get("power", 70))
            if "STR_STUN_ROD" in items:
                snap["stun_rod_power"] = int(items["STR_STUN_ROD"].get("power", 65))
                snap["stun_rod_tu_pct"] = int(items["STR_STUN_ROD"].get("tuMelee", 30))
            if "STR_MEDI_KIT" in items:
                mk = items["STR_MEDI_KIT"]
                snap["medikit_tu"] = int(mk.get("tuUse", 10))
                snap["medikit_hp_rec"] = int(mk.get("healthRecovery", 3))
                snap["medikit_stun_rec"] = int(mk.get("stunRecovery", 4))
                snap["medikit_energy_rec"] = int(mk.get("energyRecovery", 10))

        if armors_path.exists():
            armors = _load_yaml_list(armors_path, "armors")
            armor_names = [
                "STR_NONE_UC", "STR_PERSONAL_ARMOR_UC", "STR_POWER_SUIT_UC", "SECTOID_ARMOR0",
                "STR_FLYING_SUIT_UC", "MUTON_ARMOR0", "CHRYSSALID_ARMOR0", "ETHEREAL_ARMOR0",
                "SECTOPOD_ARMOR0", "TANK_ARMOR", "CYBERDISC_ARMOR0",
            ]
            parsed_armors = []
            parsed_mods = []
            for idx, name in enumerate(armor_names):
                a = armors.get(name, {})
                fb = _DEFAULT_SNAPSHOT["armors"][idx]
                front = int(a.get("frontArmor", fb[0]))
                side = int(a.get("sideArmor", fb[1]))
                rear = int(a.get("rearArmor", fb[2]))
                parsed_armors.append([front, side, rear, side])
                fb_m = _DEFAULT_SNAPSHOT["armor_dmg_mod"][idx]
                dm = a.get("damageModifier", fb_m)
                if isinstance(dm, list) and len(dm) >= 7:
                    parsed_mods.append([float(dm[k]) for k in range(7)])
                else:
                    parsed_mods.append(list(fb_m))
            snap["armors"] = parsed_armors
            snap["armor_dmg_mod"] = parsed_mods
            # Exact xcom1/armors.rul names (fixing missing-0 names for underArmor)
            exact_armor_names = [
                "STR_NONE_UC", "STR_PERSONAL_ARMOR_UC", "STR_POWER_SUIT_UC", "SECTOID_ARMOR0",
                "STR_FLYING_SUIT_UC", "MUTON_ARMOR0", "CHRYSSALID_ARMOR", "ETHEREAL_ARMOR0",
                "SECTOPOD_ARMOR", "TANK_ARMOR", "CYBERDISC_ARMOR", "ZOMBIE_ARMOR",
                "FLOATER_ARMOR0", "SNAKEMAN_ARMOR0", "REAPER_ARMOR", "SILACOID_ARMOR", "CELATID_ARMOR",
                "HOVERTANK_ARMOR",
            ]
            parsed_under = []
            parsed_sides_exact = []
            parsed_mods_exact = []
            for idx, name in enumerate(exact_armor_names):
                a = armors.get(name, {})
                fb_u = _DEFAULT_SNAPSHOT["armor_under"][idx]
                parsed_under.append(int(a.get("underArmor", fb_u)))
                fb_se = _DEFAULT_SNAPSHOT["armor_sides_exact"][idx]
                parsed_sides_exact.append([
                    int(a.get("frontArmor", fb_se[0])),
                    int(a.get("sideArmor", fb_se[1])),
                    int(a.get("rearArmor", fb_se[2])),
                    int(a.get("sideArmor", fb_se[3])),
                ])
                fb_me = _DEFAULT_SNAPSHOT["armor_dmg_mod_exact"][idx]
                dme = a.get("damageModifier", fb_me)
                if isinstance(dme, list) and len(dme) >= 10:
                    parsed_mods_exact.append([float(dme[k]) for k in range(10)])
                else:
                    parsed_mods_exact.append(list(fb_me))
            snap["armor_under"] = parsed_under
            snap["armor_sides_exact"] = parsed_sides_exact
            snap["armor_dmg_mod_exact"] = parsed_mods_exact

        if soldiers_path.exists():
            soldiers = _load_yaml_list(soldiers_path, "soldiers")
            s = soldiers.get("STR_SOLDIER", {})
            if "minStats" in s and "maxStats" in s:
                snap["soldier_min"] = s["minStats"]
                snap["soldier_max"] = s["maxStats"]

        if units_path.exists():
            units = _load_yaml_list(units_path, "units")
            sec_entry = units.get("STR_SECTOID_SOLDIER", {})
            sec = sec_entry.get("stats", {})
            if sec:
                sec_copy = dict(sec)
                sec_copy["energyRecovery"] = int(sec_entry.get("energyRecovery", 30))
                snap["sectoid"] = sec_copy
            spec_unit_names = [
                None,
                "STR_SECTOID_SOLDIER",
                "STR_MUTON_SOLDIER",
                "STR_CHRYSSALID_TERRORIST",
                "STR_ETHEREAL_SOLDIER",
                "STR_TANK_LASER_CANNON",
                "STR_CYBERDISC_TERRORIST",
                "STR_SECTOPOD_TERRORIST",
                "STR_ZOMBIE",
                "STR_SILACOID_TERRORIST",
                "STR_FLOATER_SOLDIER",
                "STR_SNAKEMAN_SOLDIER",
                "STR_REAPER_TERRORIST",
                "STR_CELATID_TERRORIST",
                "STR_HOVERTANK_PLASMA",
            ]
            en_rec = [0]
            hp_ex = [35]
            mel_ex = [50]
            str_ex = [30]
            int_ex = [4]
            for idx in range(1, len(spec_unit_names)):
                u_entry = units.get(spec_unit_names[idx], {})
                fb_er = _DEFAULT_SNAPSHOT["species_energy_rec"][idx]
                en_rec.append(int(u_entry.get("energyRecovery", fb_er)))
                fb_hp = _DEFAULT_SNAPSHOT["species_hp_exact"][idx]
                hp_ex.append(int(u_entry.get("stats", {}).get("health", fb_hp)))
                fb_ml = _DEFAULT_SNAPSHOT["species_melee"][idx]
                mel_ex.append(int(u_entry.get("stats", {}).get("melee", fb_ml)))
                fb_st = _DEFAULT_SNAPSHOT["species_strength"][idx]
                str_ex.append(int(u_entry.get("stats", {}).get("strength", fb_st)))
                fb_in = _DEFAULT_SNAPSHOT["species_intelligence"][idx]
                int_ex.append(int(u_entry.get("intelligence", fb_in)))
            snap["species_energy_rec"] = en_rec
            snap["species_hp_exact"] = hp_ex
            snap["species_melee"] = mel_ex
            snap["species_strength"] = str_ex
            snap["species_intelligence"] = int_ex

        if diff_path.exists():
            with diff_path.open("r", encoding="utf-8") as f:
                diff = yaml.safe_load(f) or {}
            for c in diff.get("constants", []):
                if "damageRange" in c:
                    snap["damage_range"] = int(c["damageRange"])
                if "explosiveDamageRange" in c:
                    snap["explosive_damage_range"] = int(c["explosiveDamageRange"])

    w_list = snap["weapons"]
    s_min = snap["soldier_min"]
    s_max = snap["soldier_max"]
    sec = snap["sectoid"]

    return RulesTable(
        weapon_power=jnp.array([w["power"] for w in w_list], dtype=jnp.int32),
        weapon_power_exact=jnp.array(snap["weapon_power_exact"], dtype=jnp.int32),
        weapon_damage_type=jnp.array([w["damageType"] for w in w_list], dtype=jnp.int32),
        weapon_acc_snap=jnp.array([w["accSnap"] for w in w_list], dtype=jnp.int32),
        weapon_acc_auto=jnp.array([w["accAuto"] for w in w_list], dtype=jnp.int32),
        weapon_acc_aimed=jnp.array([w["accAimed"] for w in w_list], dtype=jnp.int32),
        weapon_tu_snap=jnp.array([w["tuSnap"] for w in w_list], dtype=jnp.int32),
        weapon_tu_auto=jnp.array([w["tuAuto"] for w in w_list], dtype=jnp.int32),
        weapon_tu_aimed=jnp.array([w["tuAimed"] for w in w_list], dtype=jnp.int32),
        weapon_acc_snap_exact=jnp.array(snap["weapon_acc_snap_exact"], dtype=jnp.int32),
        weapon_acc_aimed_exact=jnp.array(snap["weapon_acc_aimed_exact"], dtype=jnp.int32),
        weapon_tu_snap_exact=jnp.array(snap["weapon_tu_snap_exact"], dtype=jnp.int32),
        weapon_tu_aimed_exact=jnp.array(snap["weapon_tu_aimed_exact"], dtype=jnp.int32),
        weapon_clip_size=jnp.array([w["clip"] for w in w_list], dtype=jnp.int32),
        weapon_auto_shots=jnp.array([w["autoShots"] for w in w_list], dtype=jnp.int32),
        weapon_max_range=jnp.array([w["maxRange"] for w in w_list], dtype=jnp.int32),
        weapon_two_handed=jnp.array([w["twoHanded"] for w in w_list], dtype=jnp.bool_),
        weapon_weight=jnp.array(snap["weapon_weight"], dtype=jnp.int32),
        weapon_arcing=jnp.array(snap["weapon_arcing"], dtype=jnp.bool_),
        weapon_blast_radius=jnp.array(snap["weapon_blast_radius"], dtype=jnp.float32),
        armor_sides=jnp.array(snap["armors"], dtype=jnp.int32),
        armor_under=jnp.array(snap["armor_under"], dtype=jnp.int32),
        armor_dmg_mod=jnp.array(snap["armor_dmg_mod"], dtype=jnp.float32),
        armor_sides_exact=jnp.array(snap["armor_sides_exact"], dtype=jnp.int32),
        armor_dmg_mod_exact=jnp.array(snap["armor_dmg_mod_exact"], dtype=jnp.float32),
        soldier_tu_range=jnp.array([int(s_min["tu"]), int(s_max["tu"])], dtype=jnp.int32),
        soldier_hp_range=jnp.array([int(s_min["health"]), int(s_max["health"])], dtype=jnp.int32),
        soldier_stamina_range=jnp.array([int(s_min.get("stamina", 40)), int(s_max.get("stamina", 70))], dtype=jnp.int32),
        soldier_react_range=jnp.array([int(s_min["reactions"]), int(s_max["reactions"])], dtype=jnp.int32),
        soldier_firing_range=jnp.array([int(s_min["firing"]), int(s_max["firing"])], dtype=jnp.int32),
        soldier_bravery_range=jnp.array([int(s_min["bravery"]), int(s_max["bravery"])], dtype=jnp.int32),
        sectoid_stats=jnp.array([
            int(sec["tu"]), int(sec["health"]), int(sec.get("stamina", 90)),
            int(sec["reactions"]), int(sec["firing"]), int(sec["bravery"]),
            int(sec.get("energyRecovery", 30)),
        ], dtype=jnp.int32),
        species_stats=jnp.array(snap["species_stats"], dtype=jnp.int32),
        species_stats_exact=jnp.array(snap["species_stats_exact"], dtype=jnp.int32),
        species_energy_rec=jnp.array(snap["species_energy_rec"], dtype=jnp.int32),
        species_hp_exact=jnp.array(snap["species_hp_exact"], dtype=jnp.int32),
        species_melee=jnp.array(snap["species_melee"], dtype=jnp.int32),
        species_strength=jnp.array(snap["species_strength"], dtype=jnp.int32),
        species_intelligence=jnp.array(snap["species_intelligence"], dtype=jnp.int32),
        species_intelligence_exact=jnp.array(snap["species_intelligence_exact"], dtype=jnp.int32),
        damage_range=int(snap["damage_range"]),
        explosive_damage_range=int(snap["explosive_damage_range"]),
        he_grenade_power=int(snap["he_grenade_power"]),
        alien_grenade_power=int(snap["alien_grenade_power"]),
        flare_power=int(snap["flare_power"]),
        prox_grenade_power=int(snap["prox_grenade_power"]),
        stun_rod_power=int(snap["stun_rod_power"]),
        stun_rod_tu_pct=int(snap["stun_rod_tu_pct"]),
        medikit_tu=int(snap["medikit_tu"]),
        medikit_hp_rec=int(snap["medikit_hp_rec"]),
        medikit_stun_rec=int(snap["medikit_stun_rec"]),
        medikit_energy_rec=int(snap["medikit_energy_rec"]),
        reload_tu=int(snap["reload_tu"]),
    )
