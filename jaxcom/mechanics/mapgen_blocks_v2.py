"""Block-based OpenXcom-style map generator (map_mode 4..7 in Full, core_map_gen="blocks*" in Core).

Generation LOGIC follows OpenXcom / OXCE (BattlescapeGenerator::generateMap + MapScript):
  - the map is a grid of 10x10 MapBlocks (RuleTerrain/MapBlock):
    20x20 = 2x2, 30x30 = 3x3, 40x40 = 4x4, 50x50 = 5x5, 60x60 = 6x6;
  - per-episode script, like OXCE ufo/terror scripts: addCraft (player landing block, col 0),
    addUFO (small 1x1 or medium 2x2 block in the far half), optional addLine roads (row / column of road blocks,
    crossing where they meet), then fillArea with random blocks of the episode's terrain theme (random rotation).
The block CONTENT is our own design (no original X-COM map data): see the ASCII art below.
  - 4 terrain themes (farm, forest, urban, desert) with 10 blocks each (>= 8)
  - 8 craft landing-zone blocks (10x10)
  - 8 small UFO blocks (10x10)
  - 8 medium UFO blocks (20x20, split into 4 x 10x10 quarters)
  - 2 horizontal road blocks + 2 intersection blocks

Tile codes are the engine's:
  - 0 ('.', ',', 'S'): open ground / floor / road / spawn
  - 1 ('+'): low half cover (crates, hay bales, low rocks, sandbags, rubble; does NOT block LOS)
  - 2 ('#', 'T', 'H', 'F'): full LOS-blocking obstacles:
      '#' walls, buildings, UFO hull, boulders, vehicles
      'T' trees (block LOS)
      'H' hedges / dense thickets (block LOS)
      'F' tall wooden/stone fences (block LOS)
  - 3 ('D'): closed door (blocks LOS when closed; open doorway when doors are disabled)

Fixed shapes, block library = constant (NB, 4 rotations, 10, 10) table, randomness from a counter hash
(lowbias32) of a uint32 seed so the numpy reference (generate_block_map_np) and the JAX version
(generate_block_map) produce bit-identical maps (tests/test_mapgen_blocks.py).

Seeds: training seeds are < 2**31 (env masks the key bits); held-out eval seeds are EVAL_SEED_BASE + i, i < 1024.
How to add a block (for theme writers):
  1. Append a 10x10 ASCII string to FARM / FOREST / URBAN / DESERT (legend in _CH: . open, , crops (open),
     + half cover, # full/LOS-blocking, D door). Keep the outer ring mostly open so neighbours connect, every room
     needs a door or gap, aim for ~25-30 non-open tiles of which ~2/3 full.
  2. Keep K_PER_THEME blocks per theme (raise K_PER_THEME and give every theme that many blocks; _build asserts).
     A new theme = a new list in _build plus THEMES and the `% 4` theme draw in _script.
  3. New special blocks (craft, UFO) need 'S' spawn markers (>= MAX_SPAWNS) and an id in _build.
  4. Run tests/test_mapgen_blocks.py (parity, density 22-35%, spawns open, connectivity) and
     scripts/mapgen_report.py. Block ids change, so maps for a given seed change: re-cut held-out eval numbers.
Modes: fair=False -> player at the craft, enemy in/around the UFO (scenario a);
       fair=True  -> point-symmetric map (right half = left half rotated 180 deg), two mirrored crafts, mirrored
       spawns (scenario b).
"""
from __future__ import annotations

import numpy as np

BS = 10                      # block size (OpenXcom MapBlock = 10x10)
EVAL_SEED_BASE = 0x80000000  # held-out evaluation seeds: EVAL_SEED_BASE + i, i in [0, N_EVAL_SEEDS)
N_EVAL_SEEDS = 1024
MAX_SPAWNS = 12
THEMES = ("farm", "forest", "urban", "desert")
K_PER_THEME = 10

# Tile character mapping: trees (T), hedges (H), and fences (F) all map to TILE_FULL_WALL (2) so they block LOS.
_CH = {
    ".": 0,
    ",": 0,
    "S": 0,
    "+": 1,
    "#": 2,
    "T": 2,
    "H": 2,
    "F": 2,
    "D": 3,
}

# ---------------------------------------------------------------------------------------------------------------
# FARM theme (10 blocks): fenced fields, hedgerows, orchards, barns, farmhouses, silos, hay yards
# ---------------------------------------------------------------------------------------------------------------
FARM = [
    # 0: Fenced crop field with wide east/west gates, hay bales, and corner shed
    """..........
.FFFFFFFF.
.F,,++,,F.
.,,,,,,...
.F,,++,,F.
.F,,,,,,F.
.FFF..FFF.
..+....+..
.##..T..+.
.##.......""",
    # 1: Main timber barn with twin doors, hay bales, and exterior hedgerow
    """..........
.########.
.#..++..#.
.#......#.
.D..++..D.
.#.++...#.
.#......#.
.########.
..+....+..
.HHH..+..T""",
    # 2: Hedgerow-bordered pasture with tree line and stacked hay bales
    """..........
.,,,,,,,.H
.,,++,,,.H
.,,,,,,,..
.,,++,,,.H
.,,,,,,,.H
.HHH..HHH.
..+....+..
.+..++..T.
.+........""",
    # 3: Two-room farmhouse with garden fence, crates, and outbuilding
    """..........
.###D####.
.#...#..#.
.#.+.D..#.
.#.++#.+#.
.###.##D#.
..+....+..
.FF....##.
.F.++..##.
..........""",
    # 4: Apple orchard (LOS-blocking trees T) with low crates/bales (+)
    """..........
.T..T..T..
..++..++..
...T..T...
.T..++....
....T..T..
.T.++..++.
...T..T...
..++....+.
.T..T...T.""",
    # 5: Hay-bale yard with stone fence corner and shed
    """..........
.++..++...
.++..++.F.
........F.
..T..+..F.
..T..HHH..
..+....H..
.##..+....
.##..++..T
..........""",
    # 6: Grain silo + fenced paddock with wide gate and feed troughs
    """..........
..####....
.##..##.+.
.#....#.F.
.##.+.#.F.
..##D#..F.
..+.....F.
.FFF..FFF.
..+..++...
.T..+...T.""",
    # 7: Fenced livestock pen with central water trough, hay bales, and trees
    """..........
.FFF..FFF.
.F..++..F.
.F..##..F.
.F..##....
.F..++..F.
.FFF..FFF.
..+..+..+.
.T..++..T.
..........""",
    # 8: Double hedgerow lane dividing two fields with tree windbreak and bales
    """..........
.,,++,,,..
.,,,,,,,..
.HHH..HHH.
.,,,,T,,,.
.,,++,,,..
.HHH..HHH.
.++..+..T.
..+.....T.
..##...T..""",
    # 9: Tractor shed + fenced lumber stack and roadside hedge
    """..........
.######...
.#.++.#.H.
.#....#.H.
.#.+..D...
.######.H.
..+....+..
.F.++.+##.
.F.+...##.
.FF.......""",
]

# ---------------------------------------------------------------------------------------------------------------
# FOREST theme (10 blocks): dense trees (T), thickets/hedges (H), forest clearings, ranger cabins, boulder groves
# ---------------------------------------------------------------------------------------------------------------
FOREST = [
    # 0: Mixed pine woods with undergrowth thickets and fallen logs
    """..........
.T..TH..T.
.+...T..+.
..T.HT....
.+..++..T.
...T.+....
.HT....T+.
..T..TH...
.+.+....T.
..T....+..""",
    # 1: Forest clearing encircled by trees, hedges, and mossy boulders
    """..........
.T.T..T.T.
.+.+..+...
.T......T.
..+....+..
.H..++..T.
.T......H.
..+T..T+..
.TH....TH.
..........""",
    # 2: Dense timber stand with winding game trails and fallen logs
    """..........
.T.TH...T.
..T..+..H.
.T..T.+...
.H..+.HT..
..T.++....
.T....T.H.
.+T.TH..+.
..+T..+...
.T....H.T.""",
    # 3: Bracken & hedgerow thickets with boulder outcrops and stumps
    """..........
.H..+T..T.
..+HHH.+..
.+.....T..
...#..+...
.H...HHH..
.+..T..+..
..T..+.+..
.HHH..T...
....+..T..""",
    # 4: Woodland trail fork with mossy rocks and canopy clusters
    """..........
.##.+..T..
.H....+...
..+....T..
.T..+TH...
....++....
.T....+...
..+T..H.T.
....++..H.
..TH..+...""",
    # 5: Woodcutter's cabin in a grove with stacked woodpile and thicket
    """..........
.T..++..T.
..##D##...
..#...#.+.
..D.+.#.T.
..#.+.#...
..#####.+.
.+..++..H.
.T..H...T.
..........""",
    # 6: Boulder field & pine thicket with scree cover
    """..........
..++...T..
.T#H..+...
..#...+.H.
..+...++..
.T..#.....
.H..+...T.
..++.TH+..
.T....#H..
...+....T.""",
    # 7: Ravine ridge with staggered trees, scrub hedges, and fallen timber
    """..........
.T.H.T..T.
.+T..+..H.
.H....T.+.
..+.T..T..
.H..+T....
.T.++..T..
..H..T.+..
.T..++.T..
..T....+..""",
    # 8: Edge of deep forest opening onto a rocky meadow
    """..........
.T.H.T.T..
..+.H..T..
..T.T.H.+.
.+...T..H.
.+..+...T.
..+..+..T.
..++..+...
.+....+##.
.......##.""",
    # 9: Fallen-log barricade and twin hedgerow blinds
    """..........
..++..T...
.H....+T..
.T.T..+...
..+HHH..+.
.T....+..T
.+..T.T...
..+....+..
.+.HHH..T.
...T..+...""",
]

# ---------------------------------------------------------------------------------------------------------------
# URBAN theme (10 blocks): shops, offices, warehouses, walled yards, parks, parking lots, fenced alleys
# ---------------------------------------------------------------------------------------------------------------
URBAN = [
    # 0: Corner office block with fenced courtyard and planters
    """..........
.####D###.
.#..#...#.
.#.+D..+#.
.#..#...#.
.##D#####.
..........
.FF.++.FF.
.F..++..F.
..........""",
    # 1: Department store with display counters and street planters
    """..........
.########.
.#..+...#.
.#..++..#.
.D......D.
.#..+...#.
.#..++..#.
.####D###.
..........
.H.+..+.H.""",
    # 2: Twin rowhouses + rear warehouse across an alley with dumpsters
    """..........
.####.###.
.#..#.#.#.
.#.+D.D.#.
.####.###.
..+....+..
.###D###..
.#.+...#..
.#..+..#..
.#######..""",
    # 3: Four-corner plaza with parked vans, planters, and central kiosk
    """..........
.##.++.##.
.##....##.
..........
.H.+##+.H.
....##....
..........
.##....##.
.##.++.##.
..........""",
    # 4: Police/security station with partitioned rooms and street barricades
    """..........
.########.
.#..#...#.
.#.+D..+#.
.##D###D#.
.#..+...#.
.#.+..+.D.
.########.
..........
.FF.++.FF.""",
    # 5: City park with ornamental hedges, trees, and stone benches
    """..........
.H..T..H..
.H......H.
..++..++..
.T..+...T.
.T...+..T.
..++..++..
.H......H.
.H..T..H..
..........""",
    # 6: Parking lot with cars/trucks, perimeter fence, and bollards
    """..........
.##..##.F.
.+......F.
.....##.##
.F..++....
.##....+..
.F..+.....
.##..##...
.+....+...
..+.+.+...""",
    # 7: L-shaped corner clinic/depot with courtyard gate and crates
    """..........
.######...
.#.+..#.F.
.#....D.F.
.#....###.
.#.+..+.D.
.D..+...#.
.########.
..........
..++..++..""",
    # 8: Gas station forecourt with fenced pump islands and kiosk
    """..........
..##..##..
..++..++..
..........
.####D###.
.#..+...#.
.#..++..#.
.########.
..........
.FF.++.FF.""",
    # 9: Apartment block with twin entries and hedged front lawn
    """..........
.##D###D##
.#...#...#
.#.+.D.+.#
.#...#...#
.##D###D##
..........
.H..++..H.
..+....+..
..........""",
]

# ---------------------------------------------------------------------------------------------------------------
# DESERT theme (10 blocks): mesas, rocky outcrops, desert ruins, cactus groves, scrub hedges, sandbag outposts
# ---------------------------------------------------------------------------------------------------------------
DESERT = [
    # 0: Twin sandstone mesas with scree cover
    """..........
..##...H..
.####..+..
..###..++.
..+#...H..
.++....##.
....++.###
..+..##.#.
..+.###.+.
.+.......+""",
    # 1: Canyon rocks and desert scrub clusters
    """..........
.+..++..#.
..+...###.
..+..####.
..+..+##..
.##...H...
.###..+..#
.#..+..+##
..+.+..H..
..##...+..""",
    # 2: Large flat-topped butte with flanking boulders and scree
    """..........
..####..H.
.######.+.
.#####..+.
..###..+..
.++...+.H.
..+....#..
..++..###.
..+..+##..
.+..+.....""",
    # 3: Cactus & boulder wash
    """..........
..T..+..T.
..+....++.
.+..##....
.H.###..+.
..+.#....T
...++.+.##
..T....+..
.##..++...
.+....##..""",
    # 4: Stepped rocky ridge with low dunes/rocks
    """..........
.##.+..H..
..###..++.
..+.###...
.++...##..
..++...#..
...H.++...
.+...+.##.
..##...##.
..+#..+...""",
    # 5: Ruined adobe walls with courtyard rubble
    """..........
.#.##..++.
.#.++...#.
.#......#.
.+.##.#.+.
.++....+..
.##.++#.#.
..#..+..#.
.H.+.##+..
..........""",
    # 6: Dry arroyo with twin rock pillars and scrub
    """..........
.++....H..
..+....++.
...#...#..
..###.###.
.++#...++.
.+..##....
..+..++...
.##..+#.+.
..#....H..""",
    # 7: Wind-carved rock arches / hoodoos
    """..........
.H..++...H
..+#...#..
..###.###.
..+#...#..
.++..+..++
...#...#..
..##..###.
..+#...#..
.+..++....""",
    # 8: Desert bunker outpost with perimeter fence, sandbags, and boulders
    """..........
..#####...
..#.+.#.F.
..#.+.D...
..#####.F.
..+....+..
.++....##.
..+...###.
..+F...#..
.##.++....""",
    # 9: Oasis boulder cluster with palm trees (T), dunes (+), and scrub (H)
    """..........
.###..+T..
.##..++...
..+....##.
..++..###.
.H..+..#..
.##....+T.
.###..++..
..#.+.###.
...H..+...""",
]

# ---------------------------------------------------------------------------------------------------------------
# ROAD blocks (2 horizontal variants, 2 intersection variants)
# ---------------------------------------------------------------------------------------------------------------
ROADS_H = [
    # 0: Suburban road with parked cars, hedges, and roadside bollards
    """..........
.H.++..+H.
..........
.##..+....
...##..##.
......+...
..+...##..
.F........
.F.++..+H.
..........""",
    # 1: Rural/highway road with barricades, wrecked car, and roadside trees/fences
    """..........
.F.+F..T..
..........
..+.###...
..........
.##...++..
.....+....
..+##..+..
.T.++..FF.
..........""",
]

ROADS_X = [
    # 0: Four-way crossroads with corner planters, trees, and stalled vehicle
    """..........
.T+....+T.
.+......+.
..........
....+##...
.....+....
..........
.+......+.
.T+....+T.
..........""",
    # 1: Urban intersection with corner barricades, hedges, and central traffic island
    """..........
.H+....+H.
.H......H.
....++....
....##....
....++....
..........
.+......+.
.##....##.
..........""",
]

# ---------------------------------------------------------------------------------------------------------------
# CRAFT landing-zone blocks (8 distinct 10x10 X-COM dropship / LZ layouts, >= 12 'S' spawns each)
# ---------------------------------------------------------------------------------------------------------------
CRAFTS = [
    # 0: Skyranger-style rear-ramp transport (classic east-facing wide ramp)
    """..+....+..
..######..
.##SSSS##.
.#SSSSSS#.
.#SSSSSS..
.#SSSSSS..
.#SSSSSS#.
.##SSSS##.
..######..
..+....+..""",
    # 1: Lightning-style sleek angled scout craft with wide east & side exits
    """....++....
...####...
..##SS##..
.##SSSS#..
.#SSSSSS.+
.#SSSSSS.+
.##SSSS#..
..##SS##..
...####...
....++....""",
    # 2: Avenger-style heavy assault lander (twin rear hatches + armored nose)
    """...+..+...
.#######..
.##SSSS##.
.#SSSSSS..
.#SSSSSS#+
.#SSSSSS#+
.#SSSSSS..
.##SSSS##.
.#######..
...+..+...""",
    # 3: Twin-bay assault shuttle with central bulkhead and open side bays
    """...+..+...
..##..##..
.##SSSS##.
.#SSSSSS..
.#SS##SS.+
.#SS##SS.+
.#SSSSSS..
.##SSSS##.
..##..##..
...+..+...""",
    # 4: Fortified LZ pad with craft hull and perimeter sandbag cover (+)
    """...+..+...
..######..
.##SSSS#..
.#SSSSSS..
.#SSSSSS.+
.#SSSSSS.+
.#SSSSSS..
.##SSSS#..
..######..
...+..+...""",
    # 5: Dual-ramp troop carrier (north & east ramps, armored south flank)
    """..........
..##..##..
.##SSSS##.
.#SSSSSS#.
.#SSSSSS.+
.#SSSSSS.+
.#SSSSSS#.
.########.
..++..++..
..........""",
    # 6: Wide-hull tactical VTOL with twin wing pods and rear ramp
    """..##..##..
..######.+
.#SSSSSS#.
.#SSSSSS..
.#SSSSSS.+
.#SSSSSS..
.#SSSSSS#.
..######.+
..##..##..
...+..+...""",
    # 7: Breached field-drop lander with exterior cargo crates and double exit
    """..+....+..
..######..
.#SSSSSS#.
.#SSSSSS..
..SSSSSS.+
.#SSSSSS..
.#SSSSSS#.
..###..#..
..++..++..
..........""",
]

# ---------------------------------------------------------------------------------------------------------------
# SMALL UFO blocks (8 distinct 10x10 layouts, >= 12 'S' spawns each, all interior/exterior spawns reachable)
# ---------------------------------------------------------------------------------------------------------------
UFO_SMALLS = [
    # 0: Classic octagonal Small Scout (twin opposite doors + interior consoles)
    """..+....+..
...####...
..##..##..
.##.SS.##.
.D.SSSS.#.
.#.SSSS.D.
.##.SS.##.
..##..##..
...####...
..+....+..""",
    # 1: 4-door Recon Saucer with central power-core pillar and exterior cover
    """..........
...#DD#...
..##SS##..
.##SSSS##.
.D.S##S.D.
.D.S##S.D.
.##SSSS##.
..##SS##..
...#DD#...
..+....+..""",
    # 2: Compact twin-chamber Lander Pod with north/south doors & exterior cover
    """.+......+.
..######..
..#SSSS#..
..#SSSS#..
..#.##D#..
..#SSSS#..
..#SSSS#..
..##DD##..
.++....++.
..........""",
    # 3: Crashed Small Scout (west hull breach + east door + exterior debris)
    """..+....+..
...####...
..##..##..
.##SSSS##.
...SSSS.D.
.+..SSS.#.
.##SSSS##.
..##..##..
.+.#..#.+.
..........""",
    # 4: Wedge-shaped Dart Craft with wide rear double-door and flanking cover
    """..........
....##....
...####...
..##SS##..
.##SSSS##.
.#SSSSSS#.
.#SSSSSS#.
.##D##D##.
.++....++.
....++....""",
    # 5: Twin-wing Interceptor (H-frame hull, central cockpit + engine pods)
    """..+....+..
.##....##.
.######.##
.#.SSSS.#.
.D.SSSS.D.
.#.SSSS.#.
.######.##
.##....##.
..++..++..
..........""",
    # 6: Diamond Probe Carrier with 4 framed airlocks and interior consoles
    """.+......+.
...####...
..#SSSS#..
.#.SSSS.#.
.D.S++S.D.
.#.SSSS.#.
..#SSSS#..
...#DD#...
.+..++..+.
..........""",
    # 7: Armored Research Pod with inner baffle cover and exterior containment crates
    """..+....+..
..######..
.##SSSS##.
.#.S++S.#.
.D.SSSS.#.
.#.SSSS.D.
.#.S++S.#.
.##SSSS##.
..######..
.+..++..+.""",
]

# ---------------------------------------------------------------------------------------------------------------
# MEDIUM UFO blocks (8 distinct 20x20 layouts, split into 4 x 10x10 quarters, >= 12 'S' spawns each)
# ---------------------------------------------------------------------------------------------------------------
UFO_MEDIUMS = [
    # 0: Classic Octagonal Medium Scout (2 outer doors, central command core)
    """....................
.....##########.....
...###..+..+..###...
..##..SS....SS..##..
.##..SSS.##.SSS..##.
.#...SS..##..SS...#.
.#..+...####...+..#.
.D.....##..##.....D.
.#..+..#.SS.#..+..#.
.#.....D.SS.D.....#.
.#.....#.SS.#.....#.
.#..+..##..##..+..#.
.#..+...####...+..#.
.#...SS..##..SS...#.
.##..SSS.##.SSS..##.
..##..SS....SS..##..
...###..+..+..###...
.....##########.....
....+..........+....
....................""",
    # 1: Harvester (wide twin specimen bays, central spine corridor, 3 outer doors + rear ramp)
    """....................
...##############...
..##...#....#...##..
.##.SS.#.SS.#.SS.##.
.#..SS.D....D.SS..#.
.#..+..#....#..+..#.
.#.###D#....#D###.#.
.D......+..+......D.
.#..++..####..++..#.
.#......#SS#......#.
.#......DSSD......#.
.#..++..####..++..#.
.D......+..+......#.
.#.###D#....#D###.#.
.#..+..#....#..+..#.
.#..SS.D....D.SS..#.
.##.SS.#.SS.#.SS.##.
..##...#....#...##..
...######DD######...
......+......+......""",
    # 2: Abductor (cross-shaped 4-wing vessel, 4 outer doors, central bridge)
    """....................
......########......
......#..SS..#......
......#.SSSS.#......
......#.+..+.#......
..#######DD#######..
..#...#......#...#..
..#.S.D..++..D.S.#..
..#.S.#.####.#.S.#..
..D...#.#SS#.#...D..
..D...#.DSSD.#...D..
..#.S.#.####.#.S.#..
..#.S.D..++..D.S.#..
..#...#......#...#..
..#######DD#######..
......#.+..+.#......
......#.SSSS.#......
......#..SS..#......
......###DD###......
....................""",
    # 3: Assault Cruiser (armored hexagonal hull, baffled CQB bulkheads, 4 doors)
    """....................
....############....
...##..+....+..##...
..##..###..###..##..
.##.S.#.SSSS.#.S.##.
.#..S.D......D.S..#.
.#....###DD###....#.
.D..+..........+..D.
.#....##....##....#.
.#.SS.##.++.##.SS.#.
.#.SS.##.++.##.SS.#.
.#....##....##....#.
.D..+..........+..D.
.#....###DD###....#.
.#..S.D......D.S..#.
.##.S.#.SSSS.#.S.##.
..##..###..###..##..
...##..+....+..##...
....############....
....................""",
    # 4: Crashed Medium Saucer (breached west & south hull, scattered debris, intact core)
    """....................
.....##########.....
...###..+..+..###...
..##..SS....SS..##..
.##..SSS.##.SSS..##.
.#...SS..##..SS...#.
.....+..####..+...#.
....+..##..##.....D.
....+..#.SS.#..+..#.
.......D.SS.D.....#.
.#.....#.SS.#.....#.
.#..+..##..##..+..#.
.#..+...####..+...#.
.#...SS..##..SS...#.
.##..SSS.##.SSS..##.
..##..SS....SS..##..
...###..+..+..###...
.....###....###.....
......+......+......
....................""",
    # 5: Supply Ship (rectangular cargo hull, wide loading bay with crates, rear ramp)
    """....................
..################..
..#..++......++..#..
..#.SS..+##+..SS.#..
..#.SS..+##+..SS.#..
..#..............#..
..###D###DD###D###..
..#....#....#....#..
..#.SS.D....D.SS.#..
..D..+.#.##.#.+..D..
..D..+.#.##.#.+..D..
..#.SS.D....D.SS.#..
..#....#....#....#..
..###D###DD###D###..
..#..............#..
..#.SS..+##+..SS.#..
..#.SS..+##+..SS.#..
..#..++......++..#..
..#######DD#######..
.......+....+.......""",
    # 6: Research Vessel (ring hull with inner containment rooms & central power core)
    """....................
.....##########.....
...###..####..###...
..##.+..#SS#..+.##..
.##.SS..DSSD..SS.##.
.#..SS..####..SS..#.
.#..+..........+..#.
.D...###....###...D.
.#...#.S.##.S.#...#.
.#...D...##...D...#.
.#...D...##...D...#.
.#...#.S.##.S.#...#.
.D...###....###...D.
.#..+..........+..#.
.#..SS..####..SS..#.
.##.SS..DSSD..SS.##.
..##.+..#SS#..+.##..
...###..####..###...
.....##########.....
....................""",
    # 7: Command Frigate (twin-hull catamaran with central bridge and 4 airlocks)
    """....................
..######....######..
..#....#....#....#..
..#.SS.#....#.SS.#..
..#.SS.######.SS.#..
..#....D....D....#..
..#.++.#.SS.#.++.#..
..D....#.SS.#....D..
..#....#.##.#....#..
..#.##.D....D.##.#..
..#.##.D....D.##.#..
..#....#.##.#....#..
..D....#.SS.#....D..
..#.++.#.SS.#.++.#..
..#....D....D....#..
..#.SS.######.SS.#..
..#.SS.#....#.SS.#..
..#....#....#....#..
..######....######..
....................""",
]

# Backward-compatible aliases for single-block callers
ROAD_H = ROADS_H[0]
ROAD_X = ROADS_X[0]
CRAFT = CRAFTS[0]
UFO_S = UFO_SMALLS[0]
UFO_M = UFO_MEDIUMS[0]

K_ROAD_H = len(ROADS_H)
K_ROAD_X = len(ROADS_X)
K_CRAFT = len(CRAFTS)
K_UFO_S = len(UFO_SMALLS)
K_UFO_M = len(UFO_MEDIUMS)


def _parse(s):
    rows = s.split("\n")
    assert all(len(r) == len(rows[0]) for r in rows) and len(rows) == len(rows[0]), s
    return np.array([[_CH[c] for c in r] for r in rows], np.uint8), [
        (y, x) for y, r in enumerate(rows) for x, c in enumerate(r) if c == "S"
    ]


def _spawn_list(cells):
    assert len(cells) >= MAX_SPAWNS, f"need >= {MAX_SPAWNS} spawns, got {len(cells)}"
    idx = np.linspace(0, len(cells) - 1, MAX_SPAWNS).round().astype(int)
    assert len(set(idx.tolist())) == MAX_SPAWNS
    return np.array([cells[i] for i in idx], np.int32)


def _quarters(a):
    return [a[:BS, :BS], a[:BS, BS:], a[BS:, :BS], a[BS:, BS:]]


def _build():
    blocks = []
    for th in (FARM, FOREST, URBAN, DESERT):
        assert len(th) == K_PER_THEME
        blocks += [_parse(b)[0] for b in th]
    ids = {}
    ids["road_h"] = len(blocks)
    blocks += [_parse(s)[0] for s in ROADS_H]
    ids["road_x"] = len(blocks)
    blocks += [_parse(s)[0] for s in ROADS_X]

    ids["craft"] = len(blocks)
    sp_craft = []
    for s in CRAFTS:
        arr, cells = _parse(s)
        blocks.append(arr)
        sp_craft.append(_spawn_list(cells))

    ids["ufo_s"] = len(blocks)
    sp_ufo_s = []
    for s in UFO_SMALLS:
        arr, cells = _parse(s)
        blocks.append(arr)
        sp_ufo_s.append(_spawn_list(cells))

    ids["ufo_m"] = len(blocks)
    sp_ufo_m = []
    for s in UFO_MEDIUMS:
        arr, cells = _parse(s)
        blocks += _quarters(arr)
        sp_ufo_m.append(_spawn_list(cells))

    tab = np.stack([np.stack([np.rot90(b, -r) for r in range(4)]) for b in blocks]).astype(np.uint8)  # (NB,4,10,10)
    sp = {
        "craft": np.stack(sp_craft, axis=0),      # (K_CRAFT, MAX_SPAWNS, 2)
        "ufo_s": np.stack(sp_ufo_s, axis=0),      # (K_UFO_S, MAX_SPAWNS, 2)
        "ufo_m": np.stack(sp_ufo_m, axis=0),      # (K_UFO_M, MAX_SPAWNS, 2)
    }
    return tab, ids, sp


BLOCK_TABLE, BLOCK_IDS, SPAWN_TABLE = _build()
ROAD_H_ID, ROAD_X_ID, CRAFT_ID, UFO_S_ID, UFO_M_ID = (
    BLOCK_IDS[k] for k in ("road_h", "road_x", "craft", "ufo_s", "ufo_m")
)
N_DRAWS = 16 + 2 * 6 * 6


# ---------------------------------------------------------------------------------------------------------------
# Shared script (xp = numpy or jax.numpy). Everything is element-wise / gather, so both backends agree bit-exactly.
# ---------------------------------------------------------------------------------------------------------------
def _hash(xp, seed, n):
    x = (xp.asarray(seed, dtype=xp.uint32) ^ (xp.arange(n, dtype=xp.uint32) * xp.uint32(0x9E3779B9))).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16)); x = (x * xp.uint32(0x7FEB352D)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(15)); x = (x * xp.uint32(0x846CA68B)).astype(xp.uint32)
    x = x ^ (x >> xp.uint32(16))
    x = x ^ (xp.uint32(0x5BD1E995) * (x >> xp.uint32(24))).astype(xp.uint32)  # extra avalanche of low bits
    return x


def _mod(xp, d, m):
    return (d % xp.uint32(m)).astype(xp.int32)


def _script(xp, seed, h, w, n, theme, fair, table, sp_craft, sp_ufo_s, sp_ufo_m):
    assert h == w and h % BS == 0 and 2 <= h // BS <= 6, (h, w)
    assert n <= MAX_SPAWNS
    G = h // BS
    d = _hash(xp, seed, N_DRAWS)
    th = _mod(xp, d[0], 4) if theme < 0 else xp.asarray(theme, dtype=xp.int32)
    gi = xp.arange(G, dtype=xp.int32)[:, None] * xp.ones((1, G), dtype=xp.int32)   # cell row
    gj = xp.ones((G, 1), dtype=xp.int32) * xp.arange(G, dtype=xp.int32)[None, :]   # cell col
    k = gi * G + gj
    # fillArea: theme blocks, random rotation
    blk = th * K_PER_THEME + _mod(xp, d[16 + 2 * k], K_PER_THEME)
    rot = _mod(xp, d[17 + 2 * k], 4)
    # addLine roads (urban always; farm 50%, desert 30%; forest never) + a crossing column (urban 50%, G >= 3)
    road_on = (G >= 3) & ((th == 2) | ((th == 0) & (_mod(xp, d[5], 2) == 0)) | ((th == 3) & (_mod(xp, d[5], 10) < 3)))
    rr = _mod(xp, d[6], G)
    rc = 1 + _mod(xp, d[7], max(1, G - 2))
    vroad = (G >= 3) & (th == 2) & (_mod(xp, d[8], 2) == 0) & ~xp.asarray(fair)  # fair: mirroring would double it
    on_h = road_on & (gi == rr)
    on_v = vroad & (gj == rc)
    rh_id = ROAD_H_ID + _mod(xp, d[13], K_ROAD_H)
    rx_id = ROAD_X_ID + _mod(xp, d[14], K_ROAD_X)
    blk = xp.where(on_h | on_v, xp.where(on_h & on_v, rx_id, rh_id), blk)
    rot = xp.where(on_h | on_v, xp.where(on_v & ~on_h, 1, _mod(xp, d[9], 2) * 2), rot)
    # addCraft: column 0, random row, random craft variant
    cr = _mod(xp, d[1], G)
    craft_v = _mod(xp, d[10], K_CRAFT)
    is_craft = (gi == cr) & (gj == 0)
    blk = xp.where(is_craft, CRAFT_ID + craft_v, blk)
    rot = xp.where(is_craft, 0, rot)
    # addUFO (scenario a): small 1x1 or medium 2x2 (when G >= 3) in the far half, random variant
    med = (G >= 3) & (_mod(xp, d[2], 2) == 1)
    ufo_s_v = _mod(xp, d[11], K_UFO_S)
    ufo_m_v = _mod(xp, d[12], K_UFO_M)
    ur = xp.where(med, _mod(xp, d[3], max(1, G - 1)), _mod(xp, d[3], G))
    uc = G // 2 + xp.where(med, _mod(xp, d[4], max(1, G - G // 2 - 1)), _mod(xp, d[4], G - G // 2))
    in_m = med & (gi >= ur) & (gi <= ur + 1) & (gj >= uc) & (gj <= uc + 1)
    in_s = (~med) & (gi == ur) & (gj == uc)
    q = (gi - ur) * 2 + (gj - uc)
    blk_a = xp.where(in_m, UFO_M_ID + ufo_m_v * 4 + q, xp.where(in_s, UFO_S_ID + ufo_s_v, blk))
    rot_a = xp.where(in_m | in_s, 0, rot)
    # fair (scenario b): point-symmetric, cell k' = G*G-1-k takes cell k rotated 180 deg (incl. the craft)
    kc = gj * G + gi                                            # column-major: col 0 (craft) never mirrored
    mir = kc > (G * G - 1 - kc)
    blk_f = xp.where(mir, blk[::-1, ::-1], blk)
    rot_f = xp.where(mir, (rot[::-1, ::-1] + 2) % 4, rot)
    blk = xp.where(fair, blk_f, blk_a)
    rot = xp.where(fair, rot_f, rot_a)
    tiles = table[blk, rot]                                     # (G,G,10,10) gather
    terrain = tiles.transpose(0, 2, 1, 3).reshape(h, w)
    s0 = sp_craft[craft_v, :n] + xp.stack([cr * BS, xp.asarray(0, dtype=xp.int32)])
    s1a = xp.where(med, sp_ufo_m[ufo_m_v, :n], sp_ufo_s[ufo_s_v, :n]) + xp.stack([ur * BS, uc * BS])
    s1f = (h - 1) - s0
    s1 = xp.where(fair, s1f, s1a)
    return terrain.astype(xp.uint8), s0.astype(xp.int32), s1.astype(xp.int32), th


def generate_block_map_np(seed, h, w, n, theme=-1, fair=False):
    """Numpy reference. Returns terrain (h,w) uint8, spawns0 (n,2), spawns1 (n,2) [y,x], theme."""
    with np.errstate(over="ignore"):
        t, s0, s1, th = _script(
            np, np.uint32(seed), h, w, n, theme, np.bool_(fair),
            BLOCK_TABLE, SPAWN_TABLE["craft"], SPAWN_TABLE["ufo_s"], SPAWN_TABLE["ufo_m"],
        )
    return t, s0, s1, int(th)


def generate_block_map(seed, h, w, n, theme=-1, fair=False):
    """JAX version (jit/vmap friendly; seed uint32 scalar, fair may be traced). Same outputs as the numpy one."""
    import jax.numpy as jnp
    return _script(
        jnp, jnp.asarray(seed, dtype=jnp.uint32), h, w, n, theme, jnp.asarray(fair),
        jnp.asarray(BLOCK_TABLE),
        jnp.asarray(SPAWN_TABLE["craft"]),
        jnp.asarray(SPAWN_TABLE["ufo_s"]),
        jnp.asarray(SPAWN_TABLE["ufo_m"]),
    )


def seed_from_key(key, eval_mode=False):
    """Episode seed from a reset PRNG key: train seeds < 2**31, eval seeds EVAL_SEED_BASE + (bits % N_EVAL_SEEDS)."""
    import jax, jax.numpy as jnp
    b = jax.random.bits(key, (), jnp.uint32)
    return jnp.where(eval_mode, jnp.uint32(EVAL_SEED_BASE) + b % jnp.uint32(N_EVAL_SEEDS), b & jnp.uint32(0x7FFFFFFF))


# ---------------------------------------------------------------------------------------------------------------
# Metrics / debug
# ---------------------------------------------------------------------------------------------------------------
_DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def map_stats(t, cap=40):
    """density (tiles != open), full-block share, mean free sight distance over open tiles x 8 dirs
    (march until a full wall/door or the map edge, capped), share of rays broken (by an object) within 12."""
    h, w = t.shape
    block = (t == 2) | (t == 3)
    dist, broke = [], []
    ys, xs = np.nonzero(t == 0)
    for dy, dx in _DIRS:
        for y, x in zip(ys, xs):
            s = 0; yy, xx = y, x; hit = False
            while s < cap:
                yy += dy; xx += dx
                if not (0 <= yy < h and 0 <= xx < w):
                    break
                if block[yy, xx]:
                    hit = True; break
                s += 1
            dist.append(s); broke.append(hit and s <= 12)
    return dict(density=float((t != 0).mean()), full=float(block.mean()), half=float((t == 1).mean()),
                free_sight=float(np.mean(dist)), broken12=float(np.mean(broke)))


def reachable_share(t, start):
    """Share of open/half/door tiles 8-connected (no corner cutting) to `start`."""
    h, w = t.shape
    ok = t != 2
    seen = np.zeros_like(ok); st = [tuple(start)]; seen[tuple(start)] = True
    while st:
        y, x = st.pop()
        for dy, dx in _DIRS:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and ok[yy, xx] and not seen[yy, xx] and ok[y, xx] and ok[yy, x]:
                seen[yy, xx] = True; st.append((yy, xx))
    return float(seen.sum() / ok.sum())


def ascii_map(t, s0=None, s1=None):
    ch = np.array([".", "+", "#", "D"])[t]
    for s, c in ((s0, "A"), (s1, "E")):
        if s is not None:
            for y, x in np.asarray(s):
                ch[y, x] = c
    return "\n".join("".join(r) for r in ch)
