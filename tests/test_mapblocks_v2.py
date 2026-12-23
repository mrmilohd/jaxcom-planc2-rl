"""Block map generator & content tests: counts, LOS-blocking T/H/F, 25-35% density, np/JAX parity, Core env smoke."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from jaxcom.mechanics import mapgen_blocks_v2 as M
from jaxcom.state import TILE_OPEN, TILE_HALF_COVER, TILE_FULL_WALL


def _seeds(k):
    s = (np.arange(k, dtype=np.uint64) * 2654435761 % (2**31)).astype(np.uint32)
    s[1::4] = M.EVAL_SEED_BASE + np.arange(len(s[1::4]), dtype=np.uint32)
    return s


def test_block_library_counts_and_uniqueness():
    for name, arr in (
        ("FARM", M.FARM),
        ("FOREST", M.FOREST),
        ("URBAN", M.URBAN),
        ("DESERT", M.DESERT),
        ("CRAFTS", M.CRAFTS),
        ("UFO_SMALLS", M.UFO_SMALLS),
        ("UFO_MEDIUMS", M.UFO_MEDIUMS),
    ):
        assert len(arr) >= 8, f"{name} has only {len(arr)} blocks (need >= 8)"
        parsed = [M._parse(b)[0].tobytes() for b in arr]
        assert len(set(parsed)) == len(arr), f"{name} contains duplicate blocks"
    assert M.K_CRAFT >= 8 and M.K_UFO_S >= 8 and M.K_UFO_M >= 8


def test_trees_hedges_fences_block_los():
    from jaxcom.mechanics.core_tables import precompute_core_los_bits, has_los_bitset

    for ch in ("T", "H", "F"):
        assert M._CH[ch] == TILE_FULL_WALL, f"{ch} must map to TILE_FULL_WALL"

    all_theme_src = "\n".join(M.FARM + M.FOREST + M.URBAN + M.DESERT)
    for ch in ("T", "H", "F"):
        assert ch in all_theme_src, f"expected {ch} to appear in theme blocks"

    # Oracle check via Core's precomputed LOS bitset table: T/H/F block LOS, '+' does not.
    h = w = 10
    for ch, expect_los in (("T", False), ("H", False), ("F", False), ("#", False), ("+", True), (".", True)):
        grid = np.zeros((h, w), dtype=np.uint8)
        grid[5, 5] = M._CH[ch]
        los_bits = precompute_core_los_bits(jnp.asarray(grid))
        got = bool(has_los_bitset(los_bits, jnp.int32(5 * w + 3), jnp.int32(5 * w + 7)))
        assert got is expect_los, f"char {ch!r} (tile {M._CH[ch]}): expected LOS={expect_los}, got {got}"


def test_per_block_reachability():
    for name, arr in (
        ("FARM", M.FARM),
        ("FOREST", M.FOREST),
        ("URBAN", M.URBAN),
        ("DESERT", M.DESERT),
        ("CRAFTS", M.CRAFTS),
        ("UFO_SMALLS", M.UFO_SMALLS),
        ("UFO_MEDIUMS", M.UFO_MEDIUMS),
    ):
        for i, s in enumerate(arr):
            t, cells = M._parse(s)
            h, w = t.shape
            pad = np.zeros((h + 2, w + 2), dtype=np.uint8)
            pad[1:-1, 1:-1] = t
            ok = pad != TILE_FULL_WALL
            seen = np.zeros_like(ok)
            st = [(0, 0)]
            seen[0, 0] = True
            while st:
                y, x = st.pop()
                for dy, dx in M._DIRS:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h + 2 and 0 <= xx < w + 2 and ok[yy, xx] and not seen[yy, xx] and ok[y, xx] and ok[yy, x]:
                        seen[yy, xx] = True
                        st.append((yy, xx))
            unreach_s = [(y, x) for y, x in cells if not seen[y + 1, x + 1]]
            unreach_open = int(((pad == TILE_OPEN) & (~seen)).sum())
            assert not unreach_s, f"{name}[{i}] has unreachable spawns: {unreach_s}"
            assert unreach_open == 0, f"{name}[{i}] has {unreach_open} sealed open tiles"


@pytest.mark.parametrize("size", [20, 30, 40, 50, 60])
def test_parity_np_jax(size):
    n = 4 if size == 20 else 8
    seeds = _seeds(64)
    fair = np.arange(64) % 3 == 0
    f = jax.jit(jax.vmap(lambda s, fr: M.generate_block_map(s, size, size, n, fair=fr)))
    t, a, b, th = (np.asarray(x) for x in f(jnp.asarray(seeds), jnp.asarray(fair)))
    for i, s in enumerate(seeds):
        rt, ra, rb, rth = M.generate_block_map_np(s, size, size, n, fair=bool(fair[i]))
        assert np.array_equal(rt, t[i]) and np.array_equal(ra, a[i]) and np.array_equal(rb, b[i]) and int(rth) == int(th[i]), (size, s)


def test_density_target_25_to_35_per_theme_and_size():
    # Per-theme at 40x40
    for th, name in enumerate(M.THEMES):
        ds = [float((M.generate_block_map_np(s, 40, 40, 8, theme=th)[0] != 0).mean()) for s in range(64)]
        mean_d = float(np.mean(ds))
        assert 0.25 <= mean_d <= 0.35, f"theme {name} mean density {mean_d:.3f} outside [0.25, 0.35]"

    # Across sizes (asym & fair)
    for sz in (20, 30, 40, 50, 60):
        n = 4 if sz == 20 else 8
        for fair in (False, True):
            ds = [float((M.generate_block_map_np(s, sz, sz, n, fair=fair)[0] != 0).mean()) for s in range(64)]
            mean_d = float(np.mean(ds))
            assert 0.25 <= mean_d <= 0.35, f"size {sz} fair={fair} mean density {mean_d:.3f} outside [0.25, 0.35]"


def test_spawns_connectivity_symmetry_and_variant_coverage():
    craft_seen, ufo_s_seen, ufo_m_seen = set(), set(), set()
    for i, s in enumerate(_seeds(160)):
        fair = i % 2 == 1
        t, a, b, _ = M.generate_block_map_np(s, 40, 40, 8, fair=fair)
        assert (t[a[:, 0], a[:, 1]] == TILE_OPEN).all() and (t[b[:, 0], b[:, 1]] == TILE_OPEN).all()
        assert len({tuple(x) for x in np.concatenate([a, b]).tolist()}) == 16
        assert M.reachable_share(t, a[0]) > 0.90
        # Enemy spawn reachable from player spawn (doors passable)
        tt = t.copy()
        tt[b[0, 0], b[0, 1]] = TILE_OPEN
        n_all = M.reachable_share(tt, a[0]) * (tt != TILE_FULL_WALL).sum()
        tt2 = tt.copy()
        tt2[b[0, 0], b[0, 1]] = TILE_FULL_WALL
        assert M.reachable_share(tt2, a[0]) * (tt2 != TILE_FULL_WALL).sum() < n_all, s
        if fair:
            assert np.array_equal(b, 39 - a)
            assert np.array_equal(t, t[::-1, ::-1])
        # Track variant coverage via hash draws
        with np.errstate(over="ignore"):
            d = M._hash(np, np.uint32(s), M.N_DRAWS)
            craft_seen.add(int(d[10] % M.K_CRAFT))
            if not fair:
                if int(d[2] % 2) == 1:
                    ufo_m_seen.add(int(d[12] % M.K_UFO_M))
                else:
                    ufo_s_seen.add(int(d[11] % M.K_UFO_S))

    assert len(craft_seen) == M.K_CRAFT
    assert len(ufo_s_seen) == M.K_UFO_S
    assert len(ufo_m_seen) == M.K_UFO_M


@pytest.mark.parametrize("preset,map_gen", [
    ("core_easy", "blocks_v2"),
    ("core_easy", "blocks_v2_fair"),
    ("core_medium", "blocks_v2_eval"),
    ("core_hard", "blocks_v2"),
    ("core_hard", "blocks_v2_fair_eval"),
])
def test_core_env_blocks_cpu_smoke(preset, map_gen):
    from jaxcom.core_config import make_core_env_params

    env, params = make_core_env_params(preset, map_gen=map_gen)
    obs, state = env.reset(jax.random.PRNGKey(42), params)
    t = np.asarray(state.terrain)
    dens = float((t != TILE_OPEN).mean())
    assert 0.18 <= dens <= 0.42, (preset, map_gen, dens)
    pos = np.asarray(state.unit_pos)
    alive = np.asarray(state.unit_alive)
    assert (t[pos[alive, 0], pos[alive, 1]] == TILE_OPEN).all()
    assert np.all(np.isfinite(np.asarray(obs["spatial"])))

    # Take 4 legal steps on CPU to verify Core step + LOS tables work cleanly
    k = jax.random.PRNGKey(99)
    for _ in range(4):
        k, ks = jax.random.split(k)
        mask = np.asarray(obs["action_mask"])
        legal = np.flatnonzero(mask)
        assert len(legal) > 0
        obs, state, reward, done, _ = env.step(ks, state, jnp.int32(legal[0]), params)
        assert np.all(np.isfinite(np.asarray(reward)))
        assert np.all(np.isfinite(np.asarray(obs["spatial"])))


def test_all_doors_strictly_framed_and_passable():
    """Every door ('D') across all blocks must connect open/half tiles on one axis and be wall-framed on the other."""
    bad = []
    for name, arr in (
        ("FARM", M.FARM),
        ("FOREST", M.FOREST),
        ("URBAN", M.URBAN),
        ("DESERT", M.DESERT),
        ("ROADS_H", M.ROADS_H),
        ("ROADS_X", M.ROADS_X),
        ("CRAFTS", M.CRAFTS),
        ("UFO_SMALLS", M.UFO_SMALLS),
        ("UFO_MEDIUMS", M.UFO_MEDIUMS),
    ):
        for i, s in enumerate(arr):
            t, _ = M._parse(s)
            h, w = t.shape
            for y in range(h):
                for x in range(w):
                    if t[y, x] != 3:
                        continue
                    def _open(yy, xx):
                        return True if not (0 <= yy < h and 0 <= xx < w) else int(t[yy, xx]) in (TILE_OPEN, TILE_HALF_COVER)
                    def _frame(yy, xx):
                        return False if not (0 <= yy < h and 0 <= xx < w) else int(t[yy, xx]) in (TILE_FULL_WALL, 3)
                    def _wall(yy, xx):
                        return False if not (0 <= yy < h and 0 <= xx < w) else int(t[yy, xx]) == TILE_FULL_WALL
                    ns_pass = _open(y - 1, x) and _open(y + 1, x)
                    ew_pass = _open(y, x - 1) and _open(y, x + 1)
                    ns_frame = _frame(y - 1, x) and _frame(y + 1, x) and (_wall(y - 1, x) or _wall(y + 1, x))
                    ew_frame = _frame(y, x - 1) and _frame(y, x + 1) and (_wall(y, x - 1) or _wall(y, x + 1))
                    if not ((ns_pass and ew_frame) or (ew_pass and ns_frame)):
                        bad.append((name, i, y, x))
    assert not bad, f"Found {len(bad)} broken/unframed/dead-end doors: {bad}"


def test_outer_ring_wall_limits():
    """Theme blocks keep their outer perimeter mostly open so adjacent rotated blocks do not seal corridors."""
    for name, arr in (("FARM", M.FARM), ("FOREST", M.FOREST), ("URBAN", M.URBAN), ("DESERT", M.DESERT)):
        outers = []
        for i, s in enumerate(arr):
            t, _ = M._parse(s)
            ring = np.zeros_like(t, dtype=bool)
            ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
            frac = float((t[ring] == TILE_FULL_WALL).mean())
            assert frac <= 0.35, f"{name}[{i}] outer-ring full wall fraction {frac:.3f} > 0.35"
            outers.append(frac)
        assert float(np.mean(outers)) <= 0.15, f"{name} mean outer-ring full wall {np.mean(outers):.3f} > 0.15"


def test_cover_balance_full_vs_half_and_sightlines():
    """40x40 maps across every theme hit ~2:1 tactical full:half balance and healthy OpenXcom sightlines."""
    for th, name in enumerate(M.THEMES):
        stats = [M.map_stats(M.generate_block_map_np(s, 40, 40, 8, theme=th)[0]) for s in range(32)]
        mean_d = float(np.mean([x["density"] for x in stats]))
        mean_f = float(np.mean([x["full"] for x in stats]))
        mean_h = float(np.mean([x["half"] for x in stats]))
        mean_fs = float(np.mean([x["free_sight"] for x in stats]))
        mean_b12 = float(np.mean([x["broken12"] for x in stats]))
        assert 0.25 <= mean_d <= 0.35, (name, mean_d)
        assert 0.17 <= mean_f <= 0.26, (name, mean_f)
        assert 0.065 <= mean_h <= 0.13, (name, mean_h)
        assert 3.5 <= mean_fs <= 6.5, (name, mean_fs)
        assert 0.60 <= mean_b12 <= 0.85, (name, mean_b12)


def test_spawn_safety_and_high_reachability():
    """All spawns across all themes are open, distinct, mutually reachable, and map reachability stays >= 95%."""
    for th, name in enumerate(M.THEMES):
        for s in range(32):
            t, a, b, _ = M.generate_block_map_np(s, 40, 40, 8, theme=th)
            assert M.reachable_share(t, a[0]) >= 0.95, (name, s)
            # Verify every single spawn (all 8 player + all 8 enemy) is open and connected to a[0]
            h, w = t.shape
            ok = t != TILE_FULL_WALL
            seen = np.zeros_like(ok)
            st = [tuple(int(v) for v in a[0])]
            seen[st[0]] = True
            while st:
                y, x = st.pop()
                for dy, dx in M._DIRS:
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and ok[yy, xx] and not seen[yy, xx] and ok[y, xx] and ok[yy, x]:
                        seen[yy, xx] = True
                        st.append((yy, xx))
            for team_name, sp in (("player", a), ("enemy", b)):
                for k_idx, (sy, sx) in enumerate(sp):
                    assert int(t[sy, sx]) == TILE_OPEN, (name, s, team_name, k_idx)
                    assert bool(seen[sy, sx]), (name, s, team_name, k_idx)


@pytest.mark.parametrize("preset", ["core_v4_blocks", "core_v4_blocks_fair"])
def test_core_v4_blocks_presets_smoke(preset):
    from jaxcom.core_config import make_core_env_params

    env, params = make_core_env_params(preset)
    assert str(params.core_map_gen).startswith("blocks_v2")
    obs, state = env.reset(jax.random.PRNGKey(7), params)
    t = np.asarray(state.terrain)
    dens = float((t != TILE_OPEN).mean())
    assert 0.20 <= dens <= 0.40, (preset, dens)
    assert np.all(np.isfinite(np.asarray(obs["spatial"])))
