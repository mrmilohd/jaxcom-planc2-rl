"""Immutable JAX PyTree definitions for OpenXcom Skirmish state and behavioral telemetry."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct
from jaxcom.rules import RulesTable, WEAPON_RIFLE, ARMOR_NONE

# Terrain tile types
TILE_OPEN = 0
TILE_HALF_COVER = 1
TILE_FULL_WALL = 2
TILE_DOOR_CLOSED = 3
# Multi-storey 3D tile types (enable_multi_storey)
TILE_STAIRS_UP = 4
TILE_GRAV_LIFT = 5
TILE_AIR = 6

# 4-part edge-tile bitmask flags for edge_walls_3d (OpenXcom Tile.h O_WESTWALL / O_NORTHWALL)
EDGE_WEST_WALL = 1
EDGE_NORTH_WALL = 2
EDGE_WEST_WINDOW = 4
EDGE_NORTH_WINDOW = 8
EDGE_WEST_DOOR = 16
EDGE_NORTH_DOOR = 32

# Directional armor indices (matching OpenXcom UnitSide)
SIDE_FRONT = 0
SIDE_RIGHT = 1
SIDE_REAR = 2
SIDE_LEFT = 3
SIDE_UNDER = 4

# Body parts matching OpenXcom UnitBodyPart (BattleUnit.h)
BODYPART_HEAD = 0
BODYPART_TORSO = 1
BODYPART_RIGHTARM = 2
BODYPART_LEFTARM = 3
BODYPART_RIGHTLEG = 4
BODYPART_LEFTLEG = 5

# Fire modes
MODE_SNAP = 0
MODE_AIMED = 1
MODE_AUTO = 2


_ENV_DYNAMIC_INT_FIELDS = (
    "world_shade",
    "map_mode",
    "team0_weapon_id",
    "team1_weapon_id",
    "team0_armor_id",
    "team1_armor_id",
    "max_turns",
    "max_steps_per_turn",
    "enemy_aggression",
)

_ENV_DYNAMIC_FLOAT_FIELDS = (
    "wall_density",
    "cover_density",
    "close_start_prob",
    "team0_hp_mult",
    "team1_hp_mult",
    "team0_stat_mult",
    "team1_stat_mult",
    "alpha_shaping",
    "win_reward",
    "draw_penalty_mult",
    "dmg_weight",
    "kill_weight",
    "death_weight",
    "spot_weight",
    "turn_penalty",
)


@struct.dataclass
class EnvParams:
    """Static / configurable Skirmish environment parameters."""
    rules: RulesTable
    # Mechanic toggles (pytree_node=False: static compile-time constants -> 0 H2D DevicePut & enables DCE)
    enable_fow: bool = struct.field(pytree_node=False, default=False)
    enable_reaction_fire: bool = struct.field(pytree_node=False, default=True)
    enable_directional_armor: bool = struct.field(pytree_node=False, default=True)
    enable_morale: bool = struct.field(pytree_node=False, default=True)
    enable_grenades: bool = struct.field(pytree_node=False, default=False)        # Stage 2: HE grenades + Smoke grenades + destructible cover
    enable_destructible_cover: bool = struct.field(pytree_node=False, default=False)
    asymmetric_mode: bool = struct.field(pytree_node=False, default=False)        # Stage 3: True -> X-COM Soldiers vs Sectoids (units.rul + darkvision)
    world_shade: int = 0                 # Stage 3: 0 (day) .. 15 (midnight); >9 restricts human vision to 9 tiles
    enable_stamina: bool = struct.field(pytree_node=False, default=False)         # Stage 3: Energy/stamina pool (eu = tu // 2, recovery = tu // 3)
    enable_doors: bool = struct.field(pytree_node=False, default=False)           # Stage 3: Interactive LoS-blocking bulkhead doors (open via move)
    enable_stray_shots: bool = struct.field(pytree_node=False, default=False)     # Stage 3: Exact Projectile::applyAccuracy voxel stray-shot dispersion
    enable_reload: bool = struct.field(pytree_node=False, default=False)          # Stage 3.5: Spare clips & 15-TU reloading
    enable_melee: bool = struct.field(pytree_node=False, default=False)           # Stage 3.5: Stun Rod / CQC melee + melee reaction priority
    enable_medikit: bool = struct.field(pytree_node=False, default=False)         # Stage 3.5: STR_MEDI_KIT (heal fatal wounds, HP, stun, energy)
    enable_fire: bool = struct.field(pytree_node=False, default=False)            # Stage 3.5: DT_IN burning tiles, fire spread, smoke generation
    enable_proximity_mines: bool = struct.field(pytree_node=False, default=False) # Stage 3.5: STR_PROXIMITY_GRENADE armed mines (3x3 movement trigger)
    enable_elevation: bool = struct.field(pytree_node=False, default=False)       # Stage 4: Multi-level 3D elevation (Z=0..2 rooftops, +10% high ground, bypass cover)
    enable_psionics: bool = struct.field(pytree_node=False, default=False)        # Stage 4: Exact PsiAttackBState.cpp Panic & 1-turn Mind Control
    enable_large_units: bool = struct.field(pytree_node=False, default=False)     # Stage 4: 2x2 HWP Tank / Cyberdisc heavy units (psi/kneel/wound immune)
    enable_civilians: bool = struct.field(pytree_node=False, default=False)       # Stage 4: Roaming Terror-Site civilians (rescue bonus / casualty penalty)
    # Stage 5: Hardcore OpenXcom Ultra-Parity Mechanics (all exact C++ OpenXcom rules!)
    enable_panic_actions: bool = struct.field(pytree_node=False, default=False)        # Berserk wild friendly-fire shots & Flee running into RF
    enable_throw_scatter: bool = struct.field(pytree_node=False, default=False)        # Exact Projectile.cpp#L386 throwing accuracy scatter on grenades/flares
    enable_fuse_delay: bool = struct.field(pytree_node=False, default=False)           # Exact BattlescapeGame.cpp#L381 end-of-turn primed HE grenade fuses
    enable_unit_ignition: bool = struct.field(pytree_node=False, default=False)        # Exact TileEngine.cpp#L1384 unit fire burn turns + smoke inhalation stun
    enable_unconscious_wakeup: bool = struct.field(pytree_node=False, default=False)   # Exact BattleUnit.cpp#L1680 unconscious stun recovery & Medikit wake-up
    enable_auto_close_doors: bool = struct.field(pytree_node=False, default=False)     # Exact BattlescapeGame.cpp#L367 unoccupied UFO doors auto-close end-of-turn
    enable_true_2x2_footprint: bool = struct.field(pytree_node=False, default=False)   # 2x2 vehicles blocked by 1-tile doors/corridors + Cyberdisc death-blast!
    enable_sound_cues: bool = struct.field(pytree_node=False, default=False)           # Off-screen gunfire/explosions/doors emit noisy FoW acoustic pings
    enable_alien_roster: bool = struct.field(pytree_node=False, default=False)         # Full species & tech: Mutons, Chryssalids (zombify!), Ethereals, Sectopods, Power/Flying Suit, Auto-Cannon/Rocket/Blaster + damage-type armor multipliers!
    # Ported OpenXcom fidelity toggles (all default False -> 100% parity-exact with base when OFF)
    enable_kneel_standup: bool = struct.field(pytree_node=False, default=False)  # UnitWalkBState.cpp:85-101 forced 8-TU stand-up on move
    enable_diag_clip: bool = struct.field(pytree_node=False, default=False)      # Pathfinding.cpp:766-807 diagonal corner wall-clipping check
    enable_free_walk_turn: bool = struct.field(pytree_node=False, default=False) # UnitWalkBState.cpp:340-348 free turn on walk; UnitTurnBState.cpp:100 1-TU standalone turn
    enable_large_unit_footprint: bool = struct.field(pytree_node=False, default=False)  # SavedBattleGame.cpp:1584-1638, TileEngine.cpp:312-337,1279-1345 full 2x2 occupancy/LOS/mines/4x blasts
    enable_door_types: bool = struct.field(pytree_node=False, default=False)            # Tile.cpp:342-383, TileEngine.cpp:2104-2150 hinged vs UFO sliding doors, no RF on door open
    enable_under_armor: bool = struct.field(pytree_node=False, default=False)           # TileEngine.cpp:1305-1345, BattleUnit.cpp:1112-1115 SIDE_UNDER ground-blast armor & wear
    enable_grenade_prime_tu: bool = struct.field(pytree_node=False, default=False)      # BattleUnit.cpp:1333-1365, ActionMenuState.cpp:75-79 prime 50% + throw 25% TU for grenades/mines (flare stays 25%)
    enable_exact_medikit: bool = struct.field(pytree_node=False, default=False)         # ActionMenuState.cpp:237-274, MedikitState.cpp:216-334, BattleUnit.cpp:2350-2394 no self-heal, separate Heal/Stim/Painkiller
    enable_species_energy_rec: bool = struct.field(pytree_node=False, default=False)    # BattleUnit.cpp:3138-3149 & xcom1/units.rul per-species energyRecovery (20/30/40/50)
    enable_exact_accuracy: bool = struct.field(pytree_node=False, default=False)        # BattleUnit.cpp:1506-1571,1154-1176,3132,3148 body-part wounds, 2H off-hand -20% penalty, no fake +10% high-ground acc
    enable_exact_damage_types: bool = struct.field(pytree_node=False, default=False)    # RuleItem.h:27, armors.rul, units.rul: 10 damage types (incl. MELEE/ACID/SMOKE), exact armor/HP/multipliers
    enable_exact_fire_smoke: bool = struct.field(pytree_node=False, default=False)      # Tile.cpp:550-619,813-858, BattleUnit.cpp:1213: fire armor bypass, smoke immunity/spread/decay/extinguish
    enable_exact_mind_control: bool = struct.field(pytree_node=False, default=False)    # PsiAttackBState.cpp:131-218, BattleUnit.cpp:1657-1669: 2N slot mapping, MC duration/TU recovery, exact Psi Panic
    enable_exact_zombification: bool = struct.field(pytree_node=False, default=False)   # MeleeAttackBState.cpp:236-246, UnitDieBState.cpp:228-236: Zombie control/targeting & Chryssalid hatching on death
    enable_personal_light: bool = struct.field(pytree_node=False, default=False)        # TileEngine.cpp:163-188: conscious X-COM soldiers emit personalLightPower=15
    enable_fire_light: bool = struct.field(pytree_node=False, default=False)            # TileEngine.cpp:116-188: burning tiles & burning units emit fireLightPower=15
    enable_roof_shade: bool = struct.field(pytree_node=False, default=False)            # TileEngine.cpp:88-111: roof overhead reduces sun light by -2 (+2 shade) when world_shade<=4
    enable_ballistic_lof: bool = struct.field(pytree_node=False, default=False)         # ProjectileFlyBState.cpp:191-275, Projectile.cpp:334-415: intervening units block shots, HE explodes on miss
    enable_free_fire: bool = struct.field(pytree_node=False, default=False)             # TileEngine.cpp:643-804: free-fire at walls/doors/ground HE & blind-fire into smoke/darkness
    enable_multi_storey: bool = struct.field(pytree_node=False, default=False)          # Tile.h, Pathfinding.cpp, UnitFallBState.cpp: true 3D multi-floor maps (Z=0..n_floors-1) + 4-part edge tiles
    n_floors: int = struct.field(pytree_node=False, default=1)                          # Curriculum floor count: 1 (single-floor) .. 4 (full 4-storey UFO/urban)
    enable_exact_rf_triggers: bool = struct.field(pytree_node=False, default=False)     # TileEngine.cpp:828-1094: RF only on Walk/Fall/Shoot/Throw/Kneel, panicked can react, melee RF facing, 6-shot cap
    enable_wall_blast_block: bool = struct.field(pytree_node=False, default=False)      # TileEngine.cpp:1422-1437: walls/doors attenuate explosion rays (-2*HEBlock); brutal_ai checks wall shielding
    enable_exact_morale_panic: bool = struct.field(pytree_node=False, default=False)    # BattlescapeGame.cpp:672-729, BattleUnit.cpp:1710-1725: kill morale boost (+20/+10), non-bullet drops, 34/66 berserk/flee, +15 morale recovery
    enable_motion_scanner: bool = struct.field(pytree_node=False, default=False)        # BattleUnit.cpp:710-723, ScannerView.cpp:57-76: motionPoints (+3/+4/+30) & 19x19 all-Z motion scanner (25% TU)
    enable_blaster_waypoints: bool = struct.field(pytree_node=False, default=False)     # ProjectileFlyBState.cpp:535-562, AIModule.cpp:2382: guided Blaster Launcher indirect waypoint bomb (200 pow)
    enable_ground_loot: bool = struct.field(pytree_node=False, default=False)           # UnitDieBState.cpp:256-334, Inventory.cpp, AIModule.cpp:4135: dead/KO units drop weapons; units pick up & swap (8 TU)
    enable_exact_melee: bool = struct.field(pytree_node=False, default=False)           # MeleeAttackBState.cpp:139-277, BattleUnit.cpp:1514-1521, TileEngine.cpp:2875: melee hit roll, strength power, wall corner block, 15 TU Chryssalid/Zombie
    enable_throw_arc_block: bool = struct.field(pytree_node=False, default=False)       # TileEngine.cpp:2989-3067, ProjectileFlyBState.cpp:660-714: solid walls/doors block throw arcs & strength/weight throw range
    enable_exact_unconscious: bool = struct.field(pytree_node=False, default=False)     # UnitDieBState.cpp:220-223, SavedBattleGame.cpp:1524-1558, TileEngine.cpp:1349-1355, BattleUnit.cpp:2535: HE kills unconscious bodies, adjacent-tile wakeup, woken TU recovery, non-capturable insta-kill, vanilla alienBleeding=false
    enable_exact_terrain_armor: bool = struct.field(pytree_node=False, default=False)   # TileEngine.cpp:1118-1131, 1491-1574, 1612-1622: single-hit bullet/blast terrain armor threshold (no pistol chipping) + chained UFO power source explosions
    enable_exact_species_abilities: bool = struct.field(pytree_node=False, default=False)  # TileEngine.cpp:1173-1180, UnitWalkBState.cpp:181-186, items.rul: Cyberdisc 120-pow r=6 death blast (AP/Laser/Plasma/Acid only), Cyberdisc/Sectopod fixed weapons, AC-HE pow=44, Silacoid SPECAB_BURNFLOOR
    enable_exact_alien_ai_rules: bool = struct.field(pytree_node=False, default=False)     # SavedBattleGame.cpp:879-882, AIModule.cpp:556,2019, difficulty.rul:1-21: Turn-20/<=2 alien omniscience, Turn-3 grenade/blaster delay, exact per-stat difficulty scaling
    difficulty_level: int = struct.field(pytree_node=False, default=1)                     # difficulty.rul: 0=Beginner (0.5x aim/armor), 1=Experienced, 2=Veteran, 3=Genius, 4=Superhuman
    enable_encumbrance: bool = struct.field(pytree_node=False, default=False)              # BattleUnit.cpp:2744-2754, 3125-3130: carried weight vs strength TU recovery penalty & AI pickup weight check
    enable_exact_civilians: bool = struct.field(pytree_node=False, default=False)          # BattlescapeGame.cpp:689-699, AIModule.cpp:1358,5430: civilian escape AI, fire/alien vulnerability, morale penalty/boost & X-COM HE civ safety
    enable_terrain_tu_costs: bool = struct.field(pytree_node=False, default=False)         # Pathfinding.cpp:258-559: per-tile TUWalk costs (rubble/rough=6 orth / 9 diag; flying units pay flat 4/6 TUFly)
    enable_exact_aoe_weapons: bool = struct.field(pytree_node=False, default=False)        # ProjectileFlyBState.cpp:566-573, TileEngine.cpp:1211-1483: direct-fire AOE DT_STUN/DT_IN/DT_HE blasts + terrain destruction, full 3-round auto bursts, arcingShot
    enable_full_xcom1_roster: bool = struct.field(pytree_node=False, default=False)        # xcom1/units.rul, armors.rul, items.rul: Floater, Snakeman, Reaper, Silacoid, Celatid + Laser Pistol, Heavy Laser, Heavy Cannon, Incendiary Rocket, Celatid Acid Spit
    enable_officer_morale_and_full_panic: bool = struct.field(pytree_node=False, default=False)  # SavedBattleGame.cpp:1742-1783, BattlescapeGame.cpp:672-729, 1267-1335, UnitPanicBState.cpp:64-131: officer rank morale, panic drop+flee/freeze, halved-acc auto berserk
    enable_exact_spotting_memory: bool = struct.field(pytree_node=False, default=False)   # xcom1/units.rul intelligence, AIModule.cpp:273-579, 1499: per-unit intelligence spotting memory & no fake acoustic pings
    enable_secondary_inventory: bool = struct.field(pytree_node=False, default=False)     # Inventory.cpp, xcom1/inventories.rul: secondary/sidearm weapon slot, 4-TU hand swap & AI selectBestWeapon
    enable_hwp_turret: bool = struct.field(pytree_node=False, default=False)              # BattleUnit.cpp:569, 803-877, UnitTurnBState.cpp:68, TileEngine.cpp:2599: independent HWP turret facing & NO_LINE_OF_FIRE adjacent-unit check
    enable_physical_ballistics: bool = struct.field(pytree_node=False, default=False)     # SupSuper Projectile.cpp:334-415 & OXCE Projectile.cpp:365-453: true perturbed voxel raycast with uniform circular spread & AIModule::projectileMayHarmFriends
    enable_oxce_rf_overhaul: bool = struct.field(pytree_node=False, default=False)        # OXCE TileEngine.cpp:2492-2892 & AIModule.cpp:1522: >= TU check, floating-point virtual score decrement, 10-shot cap, gun-butt melee RF & explosive RF safety
    enable_strafe_and_run: bool = struct.field(pytree_node=False, default=False)          # Pathfinding.cpp:507-526, UnitWalkBState.cpp:296-305 & AIModule.cpp:6767: Ctrl-strafe (+1 TU, keeps facing within +-90 deg) & Running (0.75x TU, 1.5x EU)
    enable_oxce_vision_and_flammability: bool = struct.field(pytree_node=False, default=False)  # OXCE TileEngine.cpp:1722-1860 (burning units cancel darkness, near-observer smoke halving) & SupSuper Tile.cpp:550-619 (tile flammability/fuel burn-down)
    enable_mission_objectives: bool = struct.field(pytree_node=False, default=False)            # SupSuper BattlescapeGame.cpp:2056-2110 & AbortMissionState.cpp: MUST_DESTROY objectives & Skyranger abort/evac zone
    enable_mind_probe_and_c4: bool = struct.field(pytree_node=False, default=False)             # xcom1/items.rul:469-489, 594-605 & Xilmi AIModule.cpp:3189: Mind Probe (50% TU, hidden stats until probed), High Explosive C4 (110 pow, variable fuse), AI tactical prox mines & death-zone danger map
    enable_oxce_accuracy_dropoff: bool = struct.field(pytree_node=False, default=False)         # OXCE Projectile.cpp:342-358, RuleItem.cpp:203-205,2386-2410 & ProjectileFlyBState.cpp:328-341: per-mode range dropoff (auto=7, snap=15, aim=200, dropoff=2%/tile) & off-centre shoulder LOF shooting
    enable_hwp_variants_and_ammo: bool = struct.field(pytree_node=False, default=False)         # xcom1/units.rul, armors.rul, items.rul: Hovertank/Plasma/Launcher, Tank/Laser/Rocket, AC-AP/I, HC-HE/I & Alien Leader/Commander ranks
    enable_deep_brutal_ai: bool = struct.field(pytree_node=False, default=False)                # Xilmi AIModule.cpp:214,3189,5874,6075,6306,6315,6605,6724: smoke fear/concealment, active medic pursuit, unarmed loot seeking, live-grenade escape override, exact melee threat reach & free-fire/C4/MindProbe helpers
    enable_spot_stop_before_rf: bool = struct.field(pytree_node=False, default=False)           # UnitWalkBState.cpp:209-229: walking step that spots a newly visible enemy pauses before checkReactionFire!
    enable_carry_and_unload: bool = struct.field(pytree_node=False, default=False)              # Inventory.cpp:323-336,766-849, UnitDieBState.cpp:278-295: carry unconscious bodies (+25 weight, evac extraction), 8-TU weapon unload, & dead-man's-switch primed grenade drop!
    enable_brutal_ai_v3: bool = struct.field(pytree_node=False, default=False)                  # Xilmi AIModule.cpp:3189-3318,4602-4680,5747-5849,6767-6778 & OXCE AIModule.cpp:2678: squad turn-order priority (flare/doorway/finisher), no double-nading, sniper-spotter hold, exact wantToRun ratio, OXCE proxy offset & ground-tile grenade centroid finder!
    enable_psi_modes_and_grenade_fuse: bool = struct.field(pytree_node=False, default=False)    # OpenXcom PsiAttackBState.cpp:140-179 (separate BA_PANIC vs BA_MINDCONTROL) & TileEngine.cpp:2989 / PrimeGrenadeState.cpp:54 (unrestricted tile HE/Smoke/Flare/Prox throws with 0..23 fuse)
    enable_brutal_ai_v4: bool = struct.field(pytree_node=False, default=False)                  # Xilmi AIModule.cpp:3270-3318,4881-5065,6795,6917: exact brutalPsiAction (MC vs Panic), armor-aware mine survival (isPathToPositionSave), enemy weapon threat (getUnitPower), flanking crossfire spacing & free-tile throw planner!
    enable_grenade_throwback: bool = struct.field(pytree_node=False, default=False)             # OpenXcom Inventory.cpp & Xilmi AIModule.cpp:6330-6343 (tryToPickUpGrenade): scoop live primed ground grenade (8 TU) & throw it back (25% TU)!
    enable_brutal_ai_v5: bool = struct.field(pytree_node=False, default=False)                  # Xilmi AIModule.cpp:4164-4220,5589-5742,6800: MC tactical sabotage (seek hazard, leave evac, unload disarm), corpse sightline avoidance (getCorpseTiles) & exact brutalBlaster waypoint reachability/centroid planner!
    enable_static_lamps_and_oxce_hand_detonation: bool = struct.field(pytree_node=False, default=False)  # OpenXcom TileEngine.cpp:128-140 (static street lamps / UFO interior lights, destructible), OXCE BattlescapeGame.cpp:546-563 (explodeInventory in-hand fuse==0 grenade detonation), OXCE BattlescapeGame.cpp:311 (AI stun wakeup 0-TU pause) & OXCE TileEngine.cpp:1722 (smoke scales night vision)
    enable_brutal_ai_v6: bool = struct.field(pytree_node=False, default=False)                  # Xilmi AIModule.cpp:4225-4236 (friendly body half-cover), L4328-4349 (exact peek-and-hide return-TU budget), L4360-4407,6894 (peekPreserveScore FoW scouting), L6383-6431 (IsEnemyExposedEnough smoke patience) & L6442 (isNextToDoor zero-cover)!
    enable_oxce_sneak_and_rf_threshold: bool = struct.field(pytree_node=False, default=False)   # OXCE Pathfinding.cpp:741,807 (BAM_SNEAK forcing MT_WALK for flying units), BattlescapeGame.cpp:1956 (Shift+Click ignore-spotted), TileEngine.cpp:2567 (armed civilian RF vs aliens), BattleUnit.cpp:1506 & RuleItem.cpp:2386 (exact throwing acc + range dropoff)!
    enable_brutal_ai_v7: bool = struct.field(pytree_node=False, default=False)                  # Xilmi AIModule.cpp:6917-7200 (damagePotential kill-efficiency & leftover-TU scoring), L6292-6305 (inRangeOfAnyFriend mutual-support cohesion), L5874-5970 (blindFire planner w/ grenade deprioritization & FF safety) & L3201,5568 (doorway overwatch facing)!
    enable_oxce_rf_threshold_and_killer_reveal: bool = struct.field(pytree_node=False, default=False)  # OXCE TileEngine.cpp:2617-2645 (oxceReactionFireThreshold >=25% snap acc w/ dropoff), SupSuper BattlescapeGame.cpp:717-720 (alien death reveals killer tile), xcom1/inventories.rul:22,54 (2-TU intentional weapon drop & 4-TU belt grenade draw)!
    enable_brutal_ai_v8: bool = struct.field(pytree_node=False, default=False)                  # Xilmi AIModule.cpp:3289-3317 (frontline distance turn priority), L3600-3612 (turn toward spotter/aggressor), L3679-3702 (safe-distance pre-priming helper), L3906-3931 (specialDoorCase doorway breach), L4206-4216 (inDoors overhead roof cover bonus)!
    enable_exact_throw_facing_and_blast_cleanup: bool = struct.field(pytree_node=False, default=False)  # SupSuper BattleUnit.cpp:1514-1580 (exact 25*hp/max_hp+75 melee/throw acc mod), UnitDieBState.cpp:256/Inventory.cpp:323 (true unarmed wid=-1 on drop/KO/panic preventing laser dup), TileEngine.cpp:1346 (HE blasts clear flares/mines/primed grenades), BattlescapeGame.cpp:270,666-699 (throw/blaster facing, lethal-only casualty morale, murderer-only civ morale) & UnitWalkBState.cpp:202 (per-unit spot-stop)!
    enable_brutal_ai_v9: bool = struct.field(pytree_node=False, default=False)                  # Xilmi AIModule.cpp:3465,4089 (enemy_reach_tu discoverThreat 8-ray corner safety), L4651,5302,5326 (exposed hide-TU mode downsizing, armorPreDamage & already-naded 0.5x discount), L4566,707 (BFS-gradient corridor overwatch facing & half-cover ambush kneel), L3379,4422 (ghost-clearing & distributed patrol), L3292 (congestion turn order), L278,322 (emergency bleedout/stamina medic triage) + P0/P1 prox-mine 3x3/FoW, 13+4N priority, exact TU & 2x2 Reaper/FF fixes!
    enable_exact_xcom1_rules_and_cqc: bool = struct.field(pytree_node=False, default=False)     # xcom1/items.rul:801-822,100 (Blaster tuSnap=0/tuAimed=66/accAimed=120, Tank Rocket accAimed=115), units.rul (exact Sectopod/Silacoid/Ethereal/Zombie stats & intelligence), difficulty.rul:11,14 (alien str+2%/melee+4%), MeleeAttackBState.cpp:139,249 (Silacoid melee ignition, ranged-alien DT_STUN gun-butt), TileEngine.cpp:1314,1366 (Stun AOE on unconscious bodies, Smoke RNG(7,15)), SavedBattleGame.cpp:1531 (carried body wakeup), UnitTurnBState.cpp:68/BattleUnit.cpp:829 (HWP hull+turret turn), BattlescapeGame.cpp:717 (exact RF killer reveal), PsiAttackBState.cpp:193 (MC preserves kneeling), & utility item weights!
    enable_exact_hit_memory_and_berserk: bool = struct.field(pytree_node=False, default=False)  # SupSuper TileEngine.cpp:923 (per-attacker unit_was_hit_by aggressor memory so 180-deg RF spin only triggers against actual attacker), OXCE TileEngine.cpp:2535,2716 (remove +0.5 double-penalty in OXCE RF score), SupSuper TileEngine.cpp:1168/BattleUnit.cpp:1209 (leader_mod hit morale & cumulative body-part wound morale), & UnitPanicBState.cpp:64-121 (berserk triggers RF & shoots random tile +-6 when no enemy visible)!
    enable_brutal_ai_v10: bool = struct.field(pytree_node=False, default=False)                 # Xilmi AIModule.cpp:4089-4158,4328-4349 (7x7 3-step Bellman-Ford multi-step cover lookahead when 1-step neighbors stay exposed), L6800-6813 (all-corpse kill-zone sightline avoidance), L5209-5212 (CQC shouldAvoidMeleeRange gun-fire guard vs OXCE gun-butt RF), & unified pure-JAX brutal_ai_extended_action / step_brutal_ai_extended dispatcher!
    enable_exact_zombify_psi_and_blast: bool = struct.field(pytree_node=False, default=False)   # SupSuper SavedBattleGame.cpp:1124-1168 (hit-only zombify, FACTION_HOSTILE, 0-TU spawn, inventory drop/clear), AIModule.cpp:1901-1914 (alien 1-psi/turn & spotted req, counter-MC, allowPsionicCapture=false), TileEngine.cpp:1222,1349,1422 (exact linear -10/tile blast decay, r=5/10, per-item armor, direct DT_HE 50-150%), UnitWalkBState (no walk fire dmg), BattlescapeGame.cpp:311,2134 (ground-level flying prox mines, OXCE wakeup retains RF TU), ActionMenuState.cpp:244 (same-tile unconscious medikit), & OXCE noLOSAccuracyPenalty/night smoke!
    enable_brutal_ai_v11: bool = struct.field(pytree_node=False, default=False)                 # Xilmi AIModule.cpp:3750-3989 (7x7 multi-step offensive firing-point & peek-shoot-hide search), L4089-4158,4429 (strict lexicographic greatCover > goodCover tiers), L4770-4800 (stop-before-LoS encirclement staging), L3374-3386 (bestFriendReachable squad FoW scouting), L3810-3817 (LoS-gated cuddleAvoidModifier r<5), L4916-4924 (wall-shielded prox mine check), L5005 (neutralized-target psi skip), L5468 (per-enemy already-naded splash exclusion) & squad-wide extended action scan!
    # FINISH1D (branch finish1d_rest): remaining single-floor OpenXcom mechanics (all default OFF -> exact old behaviour)
    enable_arcing_shots: bool = struct.field(pytree_node=False, default=False)        # Projectile.cpp:216-322 (calculateThrow), 334-415 (applyAccuracy keepRange), TileEngine.cpp:2989-3067 (validateThrow), ProjectileFlyBState.cpp:343-380, items.rul:1286 (CELATID_WEAPON arcingShot): lobbed spit over units/low cover, lands near target, no shot without a clear arc
    enable_difficulty_scaling: bool = struct.field(pytree_node=False, default=False)  # difficulty.rul:1-14, Mod.cpp:1386,1560-1581 (StatAdjustment), BattleUnit.cpp:236-239,2894-2914 (adjustStats on FACTION_HOSTILE), SavedBattleGame.cpp:1146 (converted units too), AIModule.cpp:1561 / Xilmi 2201 (explosiveEfficacy += diff/2): per-stat alien growth x difficulty_level & Beginner 0.5x firing/armor, standalone of enable_exact_alien_ai_rules
    enable_body_part_wounds: bool = struct.field(pytree_node=False, default=False)    # BattleUnit.cpp:1096-1215 (damage: side+height -> HEAD/TORSO/ARMS/LEGS, RNG(0,10)<power -> +RNG(1,3)), 1548-1571 (HEAD+ARM wounds -> accuracy), 1686 (bleed incl. unconscious), 2350-2368 (heal one part), 2535-2538 (isWoundable: SOLDIER or alienBleeding), 3132 (leg wounds -> TU), 3148 (torso -> energy); standalone of enable_exact_accuracy
    alien_bleeding: bool = struct.field(pytree_node=False, default=False)             # Options.cpp:207 alienBleeding (vanilla default false): only used by enable_body_part_wounds
    enable_ai_blaster_waypoint_limit: bool = struct.field(pytree_node=False, default=False)  # Xilmi AIModule.cpp:2419-2462 (wayPointAction): AI Blaster path needs <= 6 + 2*difficulty_level waypoints (LOS-break placement), else BA_RETHINK
    enable_oxce_melee_dodge: bool = struct.field(pytree_node=False, default=False)  # OXCE TileEngine.cpp:4837-4870 + BattleItem.cpp:1735-1745 (melee_attack_success = acc - RNG(0,99) - dodge + backPenalty part); Armor meleeDodge per armor id (armor_melee_dodge), 0 for every xcom1 armor
    armor_melee_dodge: tuple = struct.field(pytree_node=False, default=())  # per unit_armor_id meleeDodge (Armor.cpp default 0)
    armor_melee_dodge_back_penalty: tuple = struct.field(pytree_node=False, default=())  # per armor id meleeDodgeBackPenalty x100 (Armor.cpp default 0)
    inventory_ai_teams: tuple = struct.field(pytree_node=False, default=(1,))  # enable_full_inventory: teams that pay the OpenXcom AI flat 4 TU draw (AIModule.cpp:347) instead of section costs
    enable_full_inventory: bool = struct.field(pytree_node=False, default=False)      # xcom1/inventories.rul (9 sections + per-pair move TU), Inventory.cpp:587-721,833 (move / 15-TU load / 8-TU unload), BattlescapeGenerator.cpp:1426-1520 (auto-placement), AIModule.cpp:347 / Xilmi 358 (AI pays to get items in hand): grenades/flares/mines/medikit drawn from their section into the left hand, slot-cost weapon switch, unload-before-reload, pickup drops the held weapon; action space unchanged
    enable_edge_walls: bool = struct.field(pytree_node=False, default=False)                    # Tile.h 4-part tiles (2D): thin O_WESTWALL/O_NORTHWALL walls, windows, fences, hinged & UFO edge doors; Pathfinding.cpp:405-435,747-817 (wall TU, isBlocked corner rules), TileEngine.cpp:1691-1858 (horizontalBlockage LOS/HE), 1491-1610 (detonate), 1106-1131 (hit), 2003-2210 (unitOpensDoor/checkAdjacentDoors/closeUfoDoors) + edge mapgen/obs/Brutal AI
    map_mode: int = 0                    # 0=procedural, 1=UFO Scout Crash, 2=Urban Terror Street, 3=random mix of all 3!
    # Default equipment IDs
    team0_weapon_id: int = WEAPON_RIFLE
    team1_weapon_id: int = WEAPON_RIFLE
    team0_armor_id: int = ARMOR_NONE
    team1_armor_id: int = ARMOR_NONE
    # Episode limits
    max_turns: int = 36                  # total team turns (18 rounds per side)
    max_steps_per_turn: int = 32         # safety cap on micro-actions within 1 team turn
    # Map generation density
    wall_density: float = 0.14
    cover_density: float = 0.14
    close_start_prob: float = 0.0        # DAGS (2026): prob of closer tactical contact spawns
    # Dynamic difficulty / curriculum stat multipliers (OpenXcom Beginner -> Superhuman; zero XLA recompile!)
    team0_hp_mult: float = 1.0
    team1_hp_mult: float = 1.0
    team0_stat_mult: float = 1.0
    team1_stat_mult: float = 1.0
    enemy_aggression: int = 1            # OpenXcom AIModule aggression: 0=cautious, 1=balanced, 2=aggressive
    # Reward shaping (dense shaping annealed by alpha_shaping in trainer)
    alpha_shaping: float = 1.0
    win_reward: float = 10.0
    draw_penalty_mult: float = 0.5       # timeout draw penalty = -draw_penalty_mult * win_reward (>1.0 kills draw-stalling!)
    dmg_weight: float = 0.05
    kill_weight: float = 1.5
    death_weight: float = 1.6            # slightly higher than kill to discourage suicide rushes
    spot_weight: float = 0.15
    turn_penalty: float = 0.01
    # Opt-in incremental observation cache in EnvState (R3.2). Kept False by default and intentionally
    # NOT prefixed with enable_ so kcfg/fullref/parity keep the exact canonical 147 EnvState leaves.
    incremental_obs: bool = struct.field(pytree_node=False, default=False)
    # Static JaxCom-Core tactics-core mode toggle (pytree_node=False, NOT prefixed with enable_ so Full mode
    # configs / kcfg / fullref / parity remain 100% unchanged and byte-identical).
    core_mode: bool = struct.field(pytree_node=False, default=False)
    core_night: bool = struct.field(pytree_node=False, default=False)
    core_use_tables: bool = struct.field(pytree_node=False, default=True)
    core_squad_team0: tuple[int, ...] = struct.field(pytree_node=False, default=())
    core_squad_team1: tuple[int, ...] = struct.field(pytree_node=False, default=())
    core_ai_difficulty: str = struct.field(pytree_node=False, default="veteran")
    core_map_gen: str = struct.field(pytree_node=False, default="buildings")
    # --- V4 HOOK spawns begin ---
    core_spawn_mode: str = struct.field(pytree_node=False, default="legacy")
    core_ufo_interior_frac: float = struct.field(pytree_node=False, default=0.5)
    # --- V4 HOOK spawns end ---
    # --- V4 HOOK species begin ---
    enable_core_species: bool = struct.field(pytree_node=False, default=False)
    core_species_team0: tuple[int, ...] = struct.field(pytree_node=False, default=())
    core_species_team1: tuple[int, ...] = struct.field(pytree_node=False, default=())
    core_species_mirrored: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK species end ---
    # --- V4 HOOK lighting begin ---
    core_lighting_v4: bool = struct.field(pytree_node=False, default=False)
    core_enable_flares: bool = struct.field(pytree_node=False, default=False)
    core_starting_flares: int = struct.field(pytree_node=False, default=2)
    # --- V4 HOOK lighting end ---
    # --- V4 HOOK terrain begin ---
    core_destruct: bool = struct.field(pytree_node=False, default=False)  # HE breaks walls/trees/cover (core_terrain.py)
    core_wall_armor: int = struct.field(pytree_node=False, default=20)
    core_cover_armor: int = struct.field(pytree_node=False, default=10)
    # --- V4 HOOK terrain end ---
    # --- V4 HOOK melee begin ---
    core_melee: bool = struct.field(pytree_node=False, default=False)   # stun-rod melee in Core's static melee slot (core_melee.py)
    # --- V4 HOOK melee end ---
    # --- V4 HOOK objectives begin ---
    core_objective: int = struct.field(pytree_node=False, default=0)    # 0 eliminate, 1 extract, 2 defend, 3 capture (core_objectives.py)
    core_obj_n: int = struct.field(pytree_node=False, default=2)        # extract: units needed in zone
    core_obj_turns: int = struct.field(pytree_node=False, default=4)    # defend: consecutive held rounds
    core_obj_radius: int = struct.field(pytree_node=False, default=1)   # zone Chebyshev radius
    # --- V4 HOOK objectives end ---
    # --- V4 HOOK stamina begin ---
    core_stamina: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK stamina end ---
    # --- V4 HOOK wounds begin ---
    core_wounds: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK wounds end ---
    # --- V4 HOOK medikit begin ---
    core_medikit: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK medikit end ---
    # --- V4 HOOK rf begin ---
    core_exact_rf: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK rf end ---
    # --- V4 HOOK weapons begin ---
    core_weapon_set: str = struct.field(pytree_node=False, default="classic")
    # --- V4 HOOK weapons end ---
    # --- V4 HOOK stun begin ---
    core_stun: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK stun end ---
    # --- V4 HOOK morale begin ---
    core_exact_morale: bool = struct.field(pytree_node=False, default=False)  # core_morale.py
    # --- V4 HOOK morale end ---
    # --- V4 HOOK rf_sight begin ---
    core_exact_sight: bool = struct.field(pytree_node=False, default=False)  # core_sight.py
    # --- V4 HOOK rf_sight end ---
    # --- V4 HOOK doors begin ---
    enable_core_doors: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK doors end ---
    # --- V4 HOOK brutal begin ---
    core_ballistics_v4: bool = struct.field(pytree_node=False, default=False)
    core_brutal_v4: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK brutal end ---
    # --- V4 HOOK he begin ---
    core_exact_he: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK he end ---
    # --- V4 HOOK prox begin ---
    core_prox: bool = struct.field(pytree_node=False, default=False)
    core_starting_prox: int = struct.field(pytree_node=False, default=1)
    # --- V4 HOOK prox end ---
    # --- V4 HOOK armor begin ---
    enable_core_armor: bool = struct.field(pytree_node=False, default=False)
    core_armor_tier: str = struct.field(pytree_node=False, default="none")
    core_armor_team0: tuple[int, ...] = struct.field(pytree_node=False, default=())
    core_armor_team1: tuple[int, ...] = struct.field(pytree_node=False, default=())
    # --- V4 HOOK armor end ---
    # --- V4 HOOK acc begin ---
    core_acc_v4: bool = struct.field(pytree_node=False, default=False)
    core_trunc_v4: bool = struct.field(pytree_node=False, default=False)
    # --- V4 HOOK acc end ---
    # --- V4 HOOK brutal_full begin ---
    core_brutal_full: bool = struct.field(pytree_node=False, default=False)
    core_brutal_full_teams: int = struct.field(pytree_node=False, default=3)  # bit t: plan for team t
    # --- V4 HOOK brutal_full end ---

    # --- V4 HOOK brutal_feat begin ---
    core_brutal_feat: bool = struct.field(pytree_node=False, default=False)  # core_brutal_feat.py
    core_cpp_rules: bool = struct.field(pytree_node=False, default=False)  # game-rule fixes found by the compiled C++ (nightdiff), on only in core_v4*/core_v5*
    core_brutal_cpp_info: bool = struct.field(pytree_node=False, default=False)  # Brutal reads hidden state exactly where the C++ does
    # --- V4 HOOK brutal_feat end ---
    # --- Brutal-Fast switches (all default False -> 100% bit-exact Brutal) ---
    core_brutal_fast: bool = struct.field(pytree_node=False, default=False)         # umbrella: turns on all 4 brutal_fast_* switches
    brutal_fast_visc: bool = struct.field(pytree_node=False, default=False)         # FAST-1: drop C++ _visibilityCache side-effect (AIModule.cpp:6642-6648)
    brutal_fast_ties: bool = struct.field(pytree_node=False, default=False)         # FAST-2: (cost, flat) node order + GPU-parallel Bellman-Ford (Pathfinding.cpp:1556-1609)
    brutal_fast_2d: bool = struct.field(pytree_node=False, default=False)           # FAST-3: 2D sight in Phase-2 reasoning + enemy-tile-only grenades (env.step stays 3D)
    brutal_fast_scout_topk: bool = struct.field(pytree_node=False, default=False)   # FAST-4: binary popcount exploration + top-K=32 candidate scoring in Phase-2
    def __post_init__(self):
        # Stage dynamic scalar leaves onto device once at construction/replace so repeated
        # jit(step)(..., params) calls emit 0 per-step Host-to-Device DevicePut / MemcpyH2D
        # transfers while preserving zero-recompile curriculum updates via params.replace(...).
        for name in _ENV_DYNAMIC_INT_FIELDS:
            v = getattr(self, name)
            if type(v) is int:
                object.__setattr__(self, name, jnp.int32(v))
        for name in _ENV_DYNAMIC_FLOAT_FIELDS:
            v = getattr(self, name)
            if type(v) is float or type(v) is int:
                object.__setattr__(self, name, jnp.float32(v))


@struct.dataclass
class TacticalStats:
    """Per-team emergent tactical behavior counters tracked natively inside jit."""
    shots_fired: jnp.ndarray             # int32 (2,)
    shots_hit: jnp.ndarray               # int32 (2,)
    snap_shots: jnp.ndarray              # int32 (2,)
    aimed_shots: jnp.ndarray             # int32 (2,)
    auto_shots: jnp.ndarray              # int32 (2,)
    flank_shots: jnp.ndarray             # int32 (2,) hits/shots targeting SIDE_LEFT/RIGHT/REAR
    rear_shots: jnp.ndarray              # int32 (2,) shots targeting SIDE_REAR
    kneel_shots: jnp.ndarray             # int32 (2,) shots fired while kneeling
    cover_shots_taken: jnp.ndarray       # int32 (2,) shots fired while adjacent to cover
    reaction_shots: jnp.ndarray          # int32 (2,) reaction fire shots triggered by team
    reaction_kills: jnp.ndarray          # int32 (2,) kills scored via reaction fire
    cover_turn_ends: jnp.ndarray         # int32 (2,) alive unit turn-ends adjacent to cover
    total_unit_turn_ends: jnp.ndarray    # int32 (2,) total alive unit turn-ends
    tu_reserved_sum: jnp.ndarray         # float32 (2,) sum of (tu / max_tu) at turn end
    damage_dealt: jnp.ndarray            # int32 (2,)
    kills: jnp.ndarray                   # int32 (2,)
    tiles_moved: jnp.ndarray             # int32 (2,)
    tiles_explored: jnp.ndarray          # int32 (2,)
    turns_taken: jnp.ndarray             # int32 (2,)
    focus_fire_events: jnp.ndarray       # int32 (2,) shots targeting same enemy hit earlier this turn
    he_grenades_thrown: jnp.ndarray      # int32 (2,)
    smoke_grenades_thrown: jnp.ndarray   # int32 (2,)
    grenade_kills: jnp.ndarray           # int32 (2,)
    cover_destroyed: jnp.ndarray         # int32 (2,)
    flares_thrown: jnp.ndarray           # int32 (2,) Stage 3 night electro-flares
    doors_opened: jnp.ndarray            # int32 (2,) Stage 3 bulkhead doors opened
    stray_hits: jnp.ndarray              # int32 (2,) Stage 3 stray-shot unintended enemy hits
    friendly_fire_hits: jnp.ndarray      # int32 (2,) Stage 3 stray-shot friendly fire hits
    reloads: jnp.ndarray                 # int32 (2,) Stage 3.5 weapon reloads
    melee_attacks: jnp.ndarray           # int32 (2,) Stage 3.5 melee / stun-rod strikes
    melee_kills: jnp.ndarray             # int32 (2,) Stage 3.5 melee knockouts/kills
    medikit_heals: jnp.ndarray           # int32 (2,) Stage 3.5 medikit wound/HP treatments
    prox_mines_placed: jnp.ndarray       # int32 (2,) Stage 3.5 proximity mines deployed
    prox_mine_triggers: jnp.ndarray      # int32 (2,) Stage 3.5 proximity mine detonations
    fire_damage_dealt: jnp.ndarray       # int32 (2,) Stage 3.5 burning tile damage
    psi_attacks: jnp.ndarray             # int32 (2,) Stage 4 psionic attempts
    psi_panics: jnp.ndarray              # int32 (2,) Stage 4 successful psi panics
    psi_mind_controls: jnp.ndarray       # int32 (2,) Stage 4 successful mind controls
    civilians_killed: jnp.ndarray        # int32 (2,) Stage 4 civilian collateral casualties
    berserk_shots: jnp.ndarray           # int32 (2,) Stage 5 wild berserk shots fired
    unconscious_wakeups: jnp.ndarray     # int32 (2,) Stage 5 knocked-out units revived/woken up
    zombifications: jnp.ndarray          # int32 (2,) Stage 5 Chryssalid melee infections
    death_explosions: jnp.ndarray        # int32 (2,) Stage 5 Cyberdisc death-blasts triggered


def init_tactical_stats() -> TacticalStats:
    z_i = jnp.zeros((2,), dtype=jnp.int32)
    z_f = jnp.zeros((2,), dtype=jnp.float32)
    return TacticalStats(
        shots_fired=z_i,
        shots_hit=z_i,
        snap_shots=z_i,
        aimed_shots=z_i,
        auto_shots=z_i,
        flank_shots=z_i,
        rear_shots=z_i,
        kneel_shots=z_i,
        cover_shots_taken=z_i,
        reaction_shots=z_i,
        reaction_kills=z_i,
        cover_turn_ends=z_i,
        total_unit_turn_ends=z_i,
        tu_reserved_sum=z_f,
        damage_dealt=z_i,
        kills=z_i,
        tiles_moved=z_i,
        tiles_explored=z_i,
        turns_taken=z_i,
        focus_fire_events=z_i,
        he_grenades_thrown=z_i,
        smoke_grenades_thrown=z_i,
        grenade_kills=z_i,
        cover_destroyed=z_i,
        flares_thrown=z_i,
        doors_opened=z_i,
        stray_hits=z_i,
        friendly_fire_hits=z_i,
        reloads=z_i,
        melee_attacks=z_i,
        melee_kills=z_i,
        medikit_heals=z_i,
        prox_mines_placed=z_i,
        prox_mine_triggers=z_i,
        fire_damage_dealt=z_i,
        psi_attacks=z_i,
        psi_panics=z_i,
        psi_mind_controls=z_i,
        civilians_killed=z_i,
        berserk_shots=z_i,
        unconscious_wakeups=z_i,
        zombifications=z_i,
        death_explosions=z_i,
    )


@struct.dataclass
class EnvState:
    """Complete immutable OpenXcom Skirmish state PyTree."""
    # Spatial grid: (H, W)
    terrain: jnp.ndarray                 # uint8 (H, W)
    terrain_hp: jnp.ndarray              # int16 (H, W)
    terrain_elev: jnp.ndarray            # int8  (H, W) Stage 4 3D elevation level (0=ground, 1=2nd floor, 2=roof)
    smoke: jnp.ndarray                   # uint8 (H, W)
    fire: jnp.ndarray                    # uint8 (H, W) Stage 3.5 burning tile turns remaining (0..6)
    prox_mine: jnp.ndarray               # int8  (H, W) Stage 3.5 armed proximity mine owner team (-1 none, 0/1)
    door_orig_mask: jnp.ndarray          # bool  (H, W) Stage 5 tiles that started as UFO sliding doors (auto-close!)
    ground_grenade_timer: jnp.ndarray    # int8  (H, W) Stage 5 primed HE grenade fuse (-1 none, 0 detonates end-of-turn)
    ground_grenade_owner: jnp.ndarray    # int8  (H, W) Stage 5 owner team of primed ground grenade (-1 none, 0/1)
    light_map: jnp.ndarray               # int16 (H, W) dynamic illumination from Electro-Flares
    unit_grid: jnp.ndarray               # int8  (H, W) -> unit idx or -1

    # Fog of War per team: (2, H, W) + per-unit visibility cache (MAX_UNITS, H, W)
    explored: jnp.ndarray                # bool    (2, H, W)
    visible: jnp.ndarray                 # bool    (2, H, W)
    unit_visible: jnp.ndarray            # bool    (MAX_UNITS, H, W)
    last_seen_enemy: jnp.ndarray         # float32 (2, H, W) decayed recency in [0, 1]

    # Entities: MAX_UNITS = 2 * units_per_team
    unit_pos: jnp.ndarray                # int32 (MAX_UNITS, 2) -> (y, x)
    unit_facing: jnp.ndarray             # int32 (MAX_UNITS,)   -> 0..7
    unit_team: jnp.ndarray               # int32 (MAX_UNITS,)   -> 0 or 1 (may flip temporarily under Mind Control)
    unit_orig_team: jnp.ndarray          # int32 (MAX_UNITS,)   -> original faction (BattleUnit::prepareNewTurn revert)
    unit_alive: jnp.ndarray              # bool  (MAX_UNITS,)
    unit_kneeling: jnp.ndarray           # bool  (MAX_UNITS,)
    unit_hp: jnp.ndarray                 # int32 (MAX_UNITS,)
    unit_max_hp: jnp.ndarray             # int32 (MAX_UNITS,)
    unit_tu: jnp.ndarray                 # int32 (MAX_UNITS,)
    unit_max_tu: jnp.ndarray             # int32 (MAX_UNITS,)
    unit_energy: jnp.ndarray             # int32 (MAX_UNITS,) Stage 3 stamina/energy pool
    unit_max_energy: jnp.ndarray         # int32 (MAX_UNITS,) Stage 3 max stamina
    unit_reactions: jnp.ndarray          # int32 (MAX_UNITS,)
    unit_firing: jnp.ndarray             # int32 (MAX_UNITS,)
    unit_bravery: jnp.ndarray            # int32 (MAX_UNITS,)
    unit_morale: jnp.ndarray             # int32 (MAX_UNITS,)
    unit_stun: jnp.ndarray               # int32 (MAX_UNITS,)
    unit_wounds: jnp.ndarray             # int32 (MAX_UNITS,)
    unit_panicked: jnp.ndarray           # bool  (MAX_UNITS,)
    unit_armor: jnp.ndarray              # int32 (MAX_UNITS, 4) -> [FRONT, RIGHT, REAR, LEFT]
    unit_weapon_id: jnp.ndarray          # int32 (MAX_UNITS,)
    unit_ammo: jnp.ndarray               # int32 (MAX_UNITS,)
    unit_he_grenades: jnp.ndarray        # int32 (MAX_UNITS,)
    unit_smoke_grenades: jnp.ndarray     # int32 (MAX_UNITS,)
    unit_flares: jnp.ndarray             # int32 (MAX_UNITS,) Stage 3 Electro-Flares
    unit_spare_clips: jnp.ndarray        # int32 (MAX_UNITS,) Stage 3.5 spare ammo clips
    unit_medikit: jnp.ndarray            # int32 (MAX_UNITS,) Stage 3.5 medikit heal charges
    unit_prox_mines: jnp.ndarray         # int32 (MAX_UNITS,) Stage 3.5 proximity grenades
    unit_psi_skill: jnp.ndarray          # int32 (MAX_UNITS,) Stage 4 psionic skill (0 = non-psi)
    unit_psi_strength: jnp.ndarray       # int32 (MAX_UNITS,) Stage 4 psionic resistance/power
    unit_mind_controlled: jnp.ndarray    # bool  (MAX_UNITS,) Stage 4 currently mind-controlled
    unit_is_large: jnp.ndarray           # bool  (MAX_UNITS,) Stage 4 2x2 HWP Tank / Cyberdisc / Sectopod
    unit_throwing: jnp.ndarray           # int32 (MAX_UNITS,) Stage 5 exact OpenXcom throwing accuracy (0 for vehicles)
    unit_fire_turns: jnp.ndarray         # int8  (MAX_UNITS,) Stage 5 remaining turns unit is actively on fire (0..5)
    unit_unconscious: jnp.ndarray        # bool  (MAX_UNITS,) Stage 5 stunned/unconscious on ground (can wake up!)
    unit_species: jnp.ndarray            # int8  (MAX_UNITS,) Stage 5 species ID (Soldier/Sectoid/Muton/Chryssalid/Ethereal/HWP/Cyberdisc/Sectopod/Zombie)
    unit_armor_id: jnp.ndarray           # int8  (MAX_UNITS,) Stage 5 armor ID for exact armors.rul damageModifier!
    unit_is_flying: jnp.ndarray          # bool  (MAX_UNITS,) Stage 5 flying units (Flying Suit/Ethereal/Cyberdisc)
    civ_pos: jnp.ndarray                 # int32 (3, 2)       Stage 4 roaming Terror-Site civilians
    civ_alive: jnp.ndarray               # bool  (3,)         Stage 4 civilian alive flags
    unit_got_hit: jnp.ndarray            # bool  (MAX_UNITS,) exact OpenXcom hitState flag
    unit_damaged_this_turn: jnp.ndarray  # bool  (MAX_UNITS,) for focus-fire tracking
    unit_spotted_ever: jnp.ndarray       # bool  (2, MAX_UNITS) for spotting shaping

    # Turn & episode state
    active_team: jnp.ndarray             # int32 () -> 0 or 1
    turn_count: jnp.ndarray              # int32 ()
    team_step_count: jnp.ndarray         # int32 ()
    total_steps: jnp.ndarray             # int32 ()
    done: jnp.ndarray                    # bool  ()
    winner: jnp.ndarray                  # int32 () -> -1 ongoing, 0 team0, 1 team1, 2 draw
    rng: jnp.ndarray                     # PRNGKey

    # Emergent tactical telemetry
    stats: TacticalStats
    # Optional ported mechanic fields (None when corresponding flag is OFF -> 0 extra PyTree leaves!)
    unit_under_armor: jnp.ndarray | None = None      # int32 (MAX_UNITS,) SIDE_UNDER armor (enable_under_armor)
    unit_medikit_charges: jnp.ndarray | None = None  # int32 (MAX_UNITS, 3) [heal, stim, painkiller] (enable_exact_medikit)
    unit_morale_restored: jnp.ndarray | None = None  # int32 (MAX_UNITS,) painkiller morale tracker (enable_exact_medikit)
    unit_body_wounds: jnp.ndarray | None = None      # int32 (MAX_UNITS, 6) [HEAD, TORSO, RARM, LARM, RLEG, LLEG] (enable_exact_accuracy)
    unit_offhand_occupied: jnp.ndarray | None = None # bool  (MAX_UNITS,) off-hand item held -> -20% 2H acc (enable_exact_accuracy)
    roof_mask: jnp.ndarray | None = None             # bool  (H, W) overhead roof/ceiling mask (enable_roof_shade)
    # Multi-storey 3D fields (ALL None when enable_multi_storey=False -> 0 extra PyTree leaves!)
    terrain_3d: jnp.ndarray | None = None            # uint8 (Z, H, W)
    terrain_hp_3d: jnp.ndarray | None = None         # int16 (Z, H, W)
    floor_mask_3d: jnp.ndarray | None = None         # bool  (Z, H, W) O_FLOOR solidity
    edge_walls_3d: jnp.ndarray | None = None         # uint8 (Z, H, W) 4-part edge bitmask (WEST/NORTH wall/window/door)
    unit_grid_3d: jnp.ndarray | None = None          # int8  (Z, H, W) 3D occupancy
    smoke_3d: jnp.ndarray | None = None              # uint8 (Z, H, W)
    fire_3d: jnp.ndarray | None = None               # uint8 (Z, H, W)
    visible_3d: jnp.ndarray | None = None            # bool  (2, Z, H, W)
    explored_3d: jnp.ndarray | None = None           # bool  (2, Z, H, W)
    unit_visible_3d: jnp.ndarray | None = None       # bool  (MAX_UNITS, Z, H, W)
    unit_z: jnp.ndarray | None = None                # int32 (MAX_UNITS,) current floor 0..Z-1
    # Optional Motion Scanner state (None when enable_motion_scanner=False -> 0 extra PyTree leaves!)
    unit_motion_points: jnp.ndarray | None = None    # int16 (MAX_UNITS,) BattleUnit::_motionPoints (+3/+4/+30 per step)
    scanner_ping_map: jnp.ndarray | None = None      # uint8 (2, H, W) latest 19x19 motion scanner blips per team
    # Optional Ground Loot / Dropped Weapons state (None when enable_ground_loot=False -> 0 extra PyTree leaves!)
    ground_weapon_id: jnp.ndarray | None = None      # int8  (H, W) -1 = none, >=0 = dropped weapon_id
    ground_weapon_ammo: jnp.ndarray | None = None    # int16 (H, W) remaining ammo in dropped weapon
    # Optional Chained Explosive Terrain Props (UFO Power Source / fuel tanks; None when enable_exact_terrain_armor=False)
    explosive_terrain: jnp.ndarray | None = None     # uint8 (H, W) 0=normal, >0=secondary explosion power (e.g. 120)
    # Optional Per-Tile Terrain TUWalk Cost (rubble/rough=6 orth / 9 diag; None when enable_terrain_tu_costs=False)
    terrain_tu_cost: jnp.ndarray | None = None       # uint8 (H, W) 0=default 4 TU, >0=explicit TUWalk cost
    # Optional Officer Rank (0=Rookie..5=Commander; None when enable_officer_morale_and_full_panic=False -> 0 leaves)
    unit_rank: jnp.ndarray | None = None             # int8 (MAX_UNITS,) SavedBattleGame::getMoraleModifier
    # Optional Per-Unit Spotting Memory (None when enable_exact_spotting_memory=False -> 0 extra PyTree leaves!)
    unit_known_enemy_pos: jnp.ndarray | None = None  # int16 (MAX_UNITS, 2) last enemy (y, x) spotted by unit u
    unit_known_enemy_turns: jnp.ndarray | None = None # int8 (MAX_UNITS,) remaining memory turns (units.rul intelligence)
    # Optional Secondary/Sidearm Weapon Inventory Slot (None when enable_secondary_inventory=False -> 0 leaves!)
    unit_sec_weapon_id: jnp.ndarray | None = None    # int8 (MAX_UNITS,) -1=none, >=0=secondary weapon_id
    unit_sec_ammo: jnp.ndarray | None = None         # int16 (MAX_UNITS,) ammo in secondary weapon
    # Optional HWP/Tank Independent Turret Facing (None when enable_hwp_turret=False -> 0 extra PyTree leaves!)
    unit_turret_facing: jnp.ndarray | None = None    # int8 (MAX_UNITS,) BattleUnit::_directionTurret (0..7)
    # Optional Per-Tile Flammability & Fuel (None when enable_oxce_vision_and_flammability=False -> 0 leaves!)
    tile_flammability: jnp.ndarray | None = None     # uint8 (H, W) Tile::getFlammability (255=fireproof, lower=more flammable)
    tile_fuel: jnp.ndarray | None = None             # uint8 (H, W) Tile::getFuel (rounds to burn; 0=unburnable)
    # Optional Mission Objectives & Skyranger Evac Zone (None when enable_mission_objectives=False -> 0 leaves!)
    objective_mask: jnp.ndarray | None = None        # bool (H, W) MUST_DESTROY objective tiles (e.g. Alien Brain / Console)
    evac_zone_mask: jnp.ndarray | None = None        # bool (H, W) Skyranger extraction/abort ramp zone for Team 0
    # Optional Mind Probe, C4 & AI Death-Zone Danger Memory (None when enable_mind_probe_and_c4=False -> 0 leaves!)
    unit_probed: jnp.ndarray | None = None           # bool (MAX_UNITS,) BT_MINDPROBE revealed internal stats
    unit_c4_count: jnp.ndarray | None = None         # int8 (MAX_UNITS,) STR_HIGH_EXPLOSIVE (C4, power=110) charges
    ai_danger_map: jnp.ndarray | None = None         # float32 (2, H, W) TYPE_DANGEROUS death-zone hazard memory
    # Optional Body Carry & Held Primed Grenade state (None when enable_carry_and_unload=False -> 0 extra PyTree leaves!)
    unit_carrying_body: jnp.ndarray | None = None    # int8 (MAX_UNITS,) -1=none, >=0=carried unconscious unit idx
    unit_primed_grenade: jnp.ndarray | None = None   # int8 (MAX_UNITS,) -1=none, 0..23=primed grenade fuse held in hand
    # Optional Static Terrain Light Sources (Street Lamps / UFO interior lights; None when enable_static_lamps_and_oxce_hand_detonation=False -> 0 leaves!)
    static_light_map: jnp.ndarray | None = None      # uint8 (H, W) TileEngine.cpp:128-140 (0=dark, >0=lamp light source power)
    # Optional Per-Attacker Aggressor Hit Memory (None when enable_exact_hit_memory_and_berserk=False -> 0 extra PyTree leaves!)
    unit_was_hit_by: jnp.ndarray | None = None       # bool (MAX_UNITS, MAX_UNITS) TileEngine.cpp:923 (victim, attacker)
    # Optional Per-Turn Psi Limit & OXCE Wakeup Pause (None when enable_exact_zombify_psi_and_blast=False -> 0 extra leaves!)
    unit_did_psi: jnp.ndarray | None = None          # bool (MAX_UNITS,) AIModule.cpp:1901 (max 1 psi attack per turn per alien)
    unit_just_woke: jnp.ndarray | None = None        # bool (MAX_UNITS,) OXCE BattlescapeGame.cpp:311 (woken AI skips active turn, keeps RF TU)
    # Optional 9-slot inventory (None when enable_full_inventory=False -> 0 extra PyTree leaves!)
    unit_inv_slot: jnp.ndarray | None = None         # int8 (MAX_UNITS, MAX_ITEMS) section of each item record (mechanics/inventory.py)
    unit_item_kind: jnp.ndarray | None = None        # int8 (MAX_UNITS, MAX_ITEMS) item kind K_* (-1 = empty record)
    unit_item_cell: jnp.ndarray | None = None        # int8 (MAX_UNITS, MAX_ITEMS) anchor cell inside the section
    unit_item_ammo: jnp.ndarray | None = None        # int16 (MAX_UNITS, MAX_ITEMS) clip rounds (partial clips kept) / stored id / charges
    unit_item_gpos: jnp.ndarray | None = None        # int16 (MAX_UNITS, MAX_ITEMS) flat tile of a dropped item (-1 = carried)
    unit_lhand: jnp.ndarray | None = None            # int8 (MAX_UNITS,) index of the item record in the left hand (-1 = empty)
    # Optional 2D edge walls (None when enable_edge_walls=False -> 0 extra PyTree leaves!)
    edge_w: jnp.ndarray | None = None                # uint8 (H, W) O_WESTWALL part id (mechanics/edge_walls.py PART table)
    edge_n: jnp.ndarray | None = None                # uint8 (H, W) O_NORTHWALL part id
    # Optional incremental observation buffers (R3.2; None when incremental_obs=False -> 0 extra PyTree leaves!)
    obs_buf_spatial: jnp.ndarray | None = None       # float32 (H, W, C_s) cached spatial obs for obs_buf_team
    obs_buf_priv_spatial: jnp.ndarray | None = None  # float32 (H, W, C_p) cached priv_spatial obs for obs_buf_team
    obs_buf_team: jnp.ndarray | None = None          # int32 () team for which obs_buf_* was computed
    # Optional JaxCom-Core static precomputed episode tables & bitsets (None in Full mode -> 0 extra PyTree leaves!)
    core_los_bits: jnp.ndarray | None = None         # uint32 (H*W, W_words) tile-to-tile unobstructed LOS (R<=20)
    core_unit_vis_bits: jnp.ndarray | None = None    # uint32 (2N, W_words) per-unit directional FoW bitset
    core_vis_bits: jnp.ndarray | None = None         # uint32 (2, W_words) team FoW bitset
    core_explored_bits: jnp.ndarray | None = None    # uint32 (2, W_words) team explored bitset
    core_lit_bits: jnp.ndarray | None = None         # uint32 (W_words,) static lighting bitset (Night lamps)
    core_tile_info: jnp.ndarray | None = None        # uint16 (H, W) packed directional cover, adj_cover, walkable, cover_cnt, is_lit
    core_walk_adj: jnp.ndarray | None = None         # uint8  (H, W) 8-bit valid move mask (bounds + open + diag-clip)
    core_static_score: jnp.ndarray | None = None     # float16 (H, W) precomputed Brutal AI static tile quality score
    # --- V4 HOOK lighting begin ---
    core_dusk_bits: jnp.ndarray | None = None        # uint32 (W_words,) dusk-lit bitset (eff_shade <= 9)
    # --- V4 HOOK lighting end ---
    # --- V4 HOOK objectives begin ---
    core_obj_zone: jnp.ndarray | None = None         # bool (H, W) objective zone (None unless core_objective)
    core_obj_ctr: jnp.ndarray | None = None          # int32 (2,) [held_rounds, last_turn]
    # --- V4 HOOK objectives end ---
    # --- V4 HOOK doors begin ---
    core_los_bits_closed: jnp.ndarray | None = None  # uint32 (H*W, W_words) precomputed LOS with all doors closed
    core_door_pos: jnp.ndarray | None = None         # int16 (CORE_MAX_DOORS, 2) door coordinates (-1 if unused)
    core_door_closed: jnp.ndarray | None = None      # bool (CORE_MAX_DOORS,) True if door is currently closed
    core_door_west: jnp.ndarray | None = None        # bool (H, W) closed O_WESTWALL edge door (core_cpp_rules)
    core_door_north: jnp.ndarray | None = None       # bool (H, W) closed O_NORTHWALL edge door (core_cpp_rules)
    # --- V4 HOOK doors end ---
    # --- V4 HOOK morale begin ---
    core_panic_kind: jnp.ndarray | None = None       # int32 (2N,) pending 1 flee / 2 berserk
    core_panic_ctl: jnp.ndarray | None = None        # int32 (9,) running forced step (core_morale.py)
    core_panic_path: jnp.ndarray | None = None       # int32 (16,) flee path directions
    # --- V4 HOOK morale end ---
    # --- HOOK fuse0 begin (core_cpp_rules: primed fuse-0 grenades on the ground until endTurn) ---
    core_gren_pos: jnp.ndarray | None = None         # int32 (K, 2) landing tile (y, x)
    core_gren_fuse: jnp.ndarray | None = None        # int32 (K,) -1 empty slot, 0 explodes at the next endTurn
    core_gren_team: jnp.ndarray | None = None        # int32 (K,) throwing team (stats / reward attribution)
    core_gren_unit: jnp.ndarray | None = None        # int32 (K,) thrower unit (blast attacker via previousOwner)
    # --- HOOK fuse0 end ---
    # --- V4 HOOK rf_sight begin ---
    core_spotted_turn: jnp.ndarray | None = None     # uint32 (2N,) enemies each unit has seen this turn (bit = slot)
    # --- V4 HOOK rf_sight end ---
    # --- V4 HOOK brutal_full begin ---
    core_ai_mem: object | None = None                # core_brutal_full.BrutalMem
    # --- V4 HOOK brutal_full end ---
