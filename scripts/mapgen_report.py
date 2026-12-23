"""scripts/mapgen_report.py [out_samples] : density / free sight of block maps (map_mode 4) vs map_mode 3 mix
(and Core 'buildings' if available), 40x40 8v8, 64 maps each; writes 4 ASCII sample maps (one per theme)."""
import sys, numpy as np, jax, jax.numpy as jnp
from jaxcom.mechanics import mapgen_blocks as M
from jaxcom.mechanics.mapgen import generate_skirmish_map, generate_random_ufo_map, generate_random_urban_map

H = W = 40; N = 8; K = 64


def agg(maps):
    S = [M.map_stats(np.asarray(t)) for t in maps]
    return {k: round(float(np.mean([s[k] for s in S])), 3) for k in S[0]}


def mode3(i):
    k = jax.random.PRNGKey(i); m = i % 3
    if m == 0:
        return generate_skirmish_map(k, H, W, N, wall_density=0.14, cover_density=0.16)[0]
    if m == 1:
        return generate_random_ufo_map(k, H, W)[0]
    return generate_random_urban_map(k, H, W)[0]


rows = [("mode3 mix (pre edge-wall)", agg([mode3(i) for i in range(K)]))]
try:
    from jaxcom.mechanics.core_mapgen import generate_core_procedural_map
    rows.append(("core_ai buildings", agg([generate_core_procedural_map(jax.random.PRNGKey(i), H, W, N)[0] for i in range(K)])))
except ImportError:
    pass
rows.append(("blocks all (mode 4)", agg([M.generate_block_map_np(s, H, W, N)[0] for s in range(K)])))
rows.append(("blocks fair (mode 5)", agg([M.generate_block_map_np(s, H, W, N, fair=True)[0] for s in range(K)])))
for th, name in enumerate(M.THEMES):
    rows.append(("blocks " + name, agg([M.generate_block_map_np(s, H, W, N, theme=th)[0] for s in range(K)])))
for sz in (50, 60):
    rows.append(("blocks %dx%d" % (sz, sz), agg([M.generate_block_map_np(s, sz, sz, N)[0] for s in range(K // 2)])))
for r in rows:
    print("%-28s %s" % r)
if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as f:
        f.write("JaxCom block maps (mapgen_blocks.py), 40x40 8v8. Legend: . open  + half cover (no LOS block)  "
                "# full wall/tree/rock (blocks LOS)  D door  A player spawn  E enemy spawn\n\n")
        for th, name in enumerate(M.THEMES):
            seed = 1000 + th
            t, a, b, _ = M.generate_block_map_np(seed, H, W, N, theme=th, fair=(th == 3))
            st = M.map_stats(t)
            f.write("== %s  seed %d  %s  density %.3f  free sight %.2f\n" % (name, seed, "fair/mirrored" if th == 3 else "craft vs UFO", st["density"], st["free_sight"]))
            f.write(M.ascii_map(t, a, b) + "\n\n")
