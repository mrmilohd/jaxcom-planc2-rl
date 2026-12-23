"""OpenXcom battle inventory with individually tracked items (enable_full_inventory).

OpenXcom refs (SupSuper):
- xcom1/inventories.rul: sections STR_GROUND, STR_RIGHT_HAND, STR_LEFT_HAND (1 cell, any size), STR_BELT (cells
  [0,0] [1,0] [2,0] [3,0] [0,1] [3,1]), STR_RIGHT_LEG / STR_LEFT_LEG ([0,0] [1,0]), STR_RIGHT_SHOULDER /
  STR_LEFT_SHOULDER ([0,0] [1,0]), STR_BACK_PACK (3x3), and the per-pair move cost table `costs:` spent by
  Inventory.cpp:587,637,654,721,967 (RuleInventory::getCost) / BattleUnit::fitItemToInventory.
- Inventory.cpp:689: loading a clip into a weapon costs 15 TU (the clip goes straight from its section into the
  weapon); Inventory.cpp:805-849,833: unloading costs 8 TU and the removed clip keeps its remaining rounds
  (BattleItem::setAmmoQuantity is not reset) -> it is an ordinary, partly filled clip item afterwards.
- BattlescapeGenerator.cpp:1426-1520 (_addItem): weapon -> right hand; every other item into the first free cell of
  the first INV_SLOT section it fits (belt, right leg, left leg, right shoulder, left shoulder, backpack), else ground.
  Item sizes (items.rul invWidth/invHeight): pistol and medikit 1x2, grenades / clips / flares / mines 1x1.
- AIModule.cpp:347 (vanilla) / Xilmi AIModule.cpp:358: the AI moves the grenade / medikit straight into its hand and
  pays a flat 4 TU for it (no section cost, no stowing). BattleUnit::reloadAmmo / Xilmi: AI reloads with the first
  compatible clip in inventory order.

State (all None when the flag is OFF -> 0 extra PyTree leaves). Per unit, MAX_ITEMS item records:
- unit_inv_slot   int8  (M, I): section of the item (SLOT_*; -1 = no item in this record)
- unit_item_kind  int8  (M, I): K_* kind (-1 = none)
- unit_item_cell  int8  (M, I): anchor cell inside the section
- unit_item_ammo  int16 (M, I): rounds left (clips); weapon id (sidearm on the ground); charges (medikit on the ground)
- unit_item_gpos  int16 (M, I): flat tile of an item lying on the ground (-1 when carried)
- unit_lhand      int8  (M,):   index of the item held in the left hand (-1 = empty). The primary weapon is the
  right-hand item (unit_weapon_id / unit_ammo).
The per-kind count fields (unit_he_grenades, unit_spare_clips, ...) stay authoritative for the rest of the env and
always equal the number of carried (non-ground) items of that kind; sync_inventory() reconciles records after any
code path that changes a count (loot, unload, consumption).
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

from jaxcom.mechanics.batching import set_at
from jaxcom.state import EnvParams, EnvState
from jaxcom.mechanics.batching import set_at

_SYNC_INV_FAST = os.environ.get("JAXCOM_SYNC_INV_FAST", "1") != "0"  # premerge: unused; merged sync_inventory is already loop/sort-free (kept over R5.5 variant)

# Sections (ids into INV_COST)
SLOT_RH, SLOT_LH, SLOT_BELT, SLOT_BACKPACK, SLOT_RLEG, SLOT_LLEG, SLOT_RSH, SLOT_LSH, SLOT_GROUND = range(9)

# xcom1/inventories.rul `costs` (row = from, column = to). 0 on the diagonal.
#              RH  LH BELT BACK RLEG LLEG RSH LSH GROUND
INV_COST = jnp.array([
    [0, 4, 8, 14, 8, 10, 10, 10, 2],      # STR_RIGHT_HAND
    [4, 0, 8, 14, 10, 8, 10, 10, 2],      # STR_LEFT_HAND
    [4, 4, 0, 16, 10, 10, 12, 12, 6],     # STR_BELT
    [8, 8, 12, 0, 16, 16, 14, 14, 10],    # STR_BACK_PACK
    [4, 6, 10, 18, 0, 10, 10, 10, 6],     # STR_RIGHT_LEG
    [6, 4, 10, 18, 10, 0, 10, 10, 6],     # STR_LEFT_LEG
    [3, 3, 10, 16, 12, 12, 0, 8, 4],      # STR_RIGHT_SHOULDER
    [3, 3, 10, 16, 12, 12, 8, 0, 4],      # STR_LEFT_SHOULDER
    [8, 8, 12, 20, 10, 10, 12, 12, 0],    # STR_GROUND
], dtype=jnp.int32)

K_SEC, K_CLIP, K_HE, K_PROX, K_SMOKE, K_FLARE, K_MEDIKIT = range(7)
N_KINDS = 7
MAX_ITEMS = 16
_TALL_NP = np.array([True, False, False, False, False, False, True])  # items.rul invHeight 2: pistol, medikit
_PLACE_ORDER = (SLOT_BELT, SLOT_RLEG, SLOT_LLEG, SLOT_RSH, SLOT_LSH, SLOT_BACKPACK)
_MAX_PER_KIND = 6

# --- cell geometry (inventories.rul `slots`) -> one global bit per cell ---------------------------------------------
_SEC_CELLS = {
    SLOT_BELT: [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (3, 1)],
    SLOT_RLEG: [(0, 0), (1, 0)],
    SLOT_LLEG: [(0, 0), (1, 0)],
    SLOT_RSH: [(0, 0), (1, 0)],
    SLOT_LSH: [(0, 0), (1, 0)],
    SLOT_BACKPACK: [(x, y) for y in range(3) for x in range(3)],
}
_N_ANCH = 9
_small = np.zeros((9, _N_ANCH), np.int64)
_tall = np.zeros((9, _N_ANCH), np.int64)
_vsmall = np.zeros((9, _N_ANCH), bool)
_vtall = np.zeros((9, _N_ANCH), bool)
_bit = 0
for _s in (SLOT_BELT, SLOT_RLEG, SLOT_LLEG, SLOT_RSH, SLOT_LSH, SLOT_BACKPACK):
    _cells = _SEC_CELLS[_s]
    _ids = {c: _bit + i for i, c in enumerate(_cells)}
    _bit += len(_cells)
    for a, (x, y) in enumerate(_cells):
        _small[_s, a] = 1 << _ids[(x, y)]
        _vsmall[_s, a] = True
        if (x, y + 1) in _ids:
            _tall[_s, a] = (1 << _ids[(x, y)]) | (1 << _ids[(x, y + 1)])
            _vtall[_s, a] = True
for _s, _b in ((SLOT_RH, 23), (SLOT_LH, 24)):  # hands: one cell holding any item size
    _small[_s, 0] = _tall[_s, 0] = 1 << _b
    _vsmall[_s, 0] = _vtall[_s, 0] = True
_vsmall[SLOT_GROUND, 0] = _vtall[SLOT_GROUND, 0] = True  # ground: unlimited, no cell bits
ANCH_SMALL = jnp.asarray(_small, jnp.int32)
ANCH_TALL = jnp.asarray(_tall, jnp.int32)
VALID_SMALL = jnp.asarray(_vsmall)
VALID_TALL = jnp.asarray(_vtall)
TALL = jnp.asarray(_TALL_NP)

# Precomputed placement tables in exact (_PLACE_ORDER, ascending anchor cell) order for O(1) first-fit.
_ps_s, _ps_c = [], []
_pt_s, _pt_c, _pt_m = [], [], []
for _s in _PLACE_ORDER:
    for _a in range(len(_SEC_CELLS[_s])):
        _ps_s.append(_s)
        _ps_c.append(_a)
    for _a in range(_N_ANCH):
        if _vtall[_s, _a]:
            _pt_s.append(_s)
            _pt_c.append(_a)
            _pt_m.append(int(_tall[_s, _a]))
assert all(_small[_ps_s[_i], _ps_c[_i]] == (1 << _i) for _i in range(len(_ps_s)))
_PLACE_SMALL_SEC = jnp.asarray(_ps_s, jnp.int32)
_PLACE_SMALL_CELL = jnp.asarray(_ps_c, jnp.int32)
_SMALL_BITS_MASK = jnp.int32((1 << len(_ps_s)) - 1)
_PLACE_TALL_SEC = jnp.asarray(_pt_s, jnp.int32)
_PLACE_TALL_CELL = jnp.asarray(_pt_c, jnp.int32)
_PLACE_TALL_MASK = jnp.asarray(_pt_m, jnp.int32)
_BIT16 = jnp.int32(1) << jnp.arange(MAX_ITEMS, dtype=jnp.int32)
_HI_MASK16 = ((jnp.int32(1) << MAX_ITEMS) - jnp.int32(1)) ^ ((_BIT16 << 1) - jnp.int32(1))
# R5.5: flat (54,) tables over (_PLACE_ORDER x _N_ANCH) in exact placement priority order (init_inventory first-fit).
_PLACE_ANCH_SMALL = jnp.asarray(np.concatenate([_small[s] for s in _PLACE_ORDER]), jnp.int32)
_PLACE_ANCH_TALL = jnp.asarray(np.concatenate([_tall[s] for s in _PLACE_ORDER]), jnp.int32)
_PLACE_VALID_SMALL = jnp.asarray(np.concatenate([_vsmall[s] for s in _PLACE_ORDER]))
_PLACE_VALID_TALL = jnp.asarray(np.concatenate([_vtall[s] for s in _PLACE_ORDER]))
_PLACE_SEC54 = jnp.asarray(np.repeat(_PLACE_ORDER, _N_ANCH), jnp.int32)
_PLACE_CELL54 = jnp.asarray(np.tile(np.arange(_N_ANCH), len(_PLACE_ORDER)), jnp.int32)

# Inventory-move action targets (per item): the right hand is the weapon hand (managed by swap / pickup actions).
MOVE_TARGETS = (SLOT_LH, SLOT_BELT, SLOT_BACKPACK, SLOT_RLEG, SLOT_LLEG, SLOT_RSH, SLOT_LSH, SLOT_GROUND)
N_MOVE_TARGETS = len(MOVE_TARGETS)
N_INV_ACTIONS = MAX_ITEMS * N_MOVE_TARGETS
_MOVE_T = jnp.asarray(MOVE_TARGETS, jnp.int32)
_MOVE_ANCH_SMALL = ANCH_SMALL[_MOVE_T]
_MOVE_ANCH_TALL = ANCH_TALL[_MOVE_T]
_MOVE_VALID_SMALL = VALID_SMALL[_MOVE_T]
_MOVE_VALID_TALL = VALID_TALL[_MOVE_T]
AI_DRAW_TU = 4  # AIModule.cpp:347 / Xilmi AIModule.cpp:358

# Precomputed O(1) first-fit tables across _PLACE_ORDER (exact same order as scanning _PLACE_ORDER x anchors).
# Small items occupy bits 0..22 in exact _PLACE_ORDER anchor order, so ctz(~occ & 0x7FFFFF) finds the first free cell in O(1).
_small_sec_lut = []
_small_cell_lut = []
_small_mask_lut = []
_tall_sec_lut = []
_tall_cell_lut = []
_tall_mask_lut = []
for _s in _PLACE_ORDER:
    for _a in range(_N_ANCH):
        if _vsmall[_s, _a]:
            _small_sec_lut.append(_s)
            _small_cell_lut.append(_a)
            _small_mask_lut.append(int(_small[_s, _a]))
        if _vtall[_s, _a]:
            _tall_sec_lut.append(_s)
            _tall_cell_lut.append(_a)
            _tall_mask_lut.append(int(_tall[_s, _a]))
_N_SMALL_CELLS = len(_small_sec_lut)  # 23
_SMALL_BITS_MASK = (1 << _N_SMALL_CELLS) - 1
_SMALL_SEC_LUT = jnp.asarray(_small_sec_lut + [SLOT_GROUND], jnp.int32)
_SMALL_CELL_LUT = jnp.asarray(_small_cell_lut + [0], jnp.int32)
_SMALL_MASK_LUT = jnp.asarray(_small_mask_lut + [0], jnp.int32)
_N_TALL_ANCH = len(_tall_sec_lut)  # 8
_TALL_MASK_VEC = jnp.asarray(_tall_mask_lut, jnp.int32)
_TALL_SEC_LUT = jnp.asarray(_tall_sec_lut + [SLOT_GROUND], jnp.int32)
_TALL_CELL_LUT = jnp.asarray(_tall_cell_lut + [0], jnp.int32)
_TALL_MASK_LUT = jnp.asarray(_tall_mask_lut + [0], jnp.int32)
_INIT_SMALL_K = jnp.asarray([k for k in range(1, K_MEDIKIT) for _ in range(_MAX_PER_KIND)], jnp.int32)
_INIT_SMALL_I = jnp.asarray([i for _ in range(1, K_MEDIKIT) for i in range(_MAX_PER_KIND)], jnp.int32)
_COUNT_INT_SPECS = (
    (K_CLIP, "unit_spare_clips"),
    (K_HE, "unit_he_grenades"),
    (K_PROX, "unit_prox_mines"),
    (K_SMOKE, "unit_smoke_grenades"),
    (K_FLARE, "unit_flares"),
)


def _unit_mask_1d(m: int, uid) -> jnp.ndarray:
    u = jnp.asarray(uid, jnp.int32)
    u_norm = jnp.where(u < 0, u + m, u)
    return jnp.arange(m, dtype=jnp.int32) == u_norm


def _item_mask_2d(m_u: jnp.ndarray, j) -> jnp.ndarray:
    jv = jnp.asarray(j, jnp.int32)
    j_norm = jnp.where(jv < 0, jv + MAX_ITEMS, jv)
    return m_u[:, None] & (jnp.arange(MAX_ITEMS, dtype=jnp.int32)[None, :] == j_norm)


def inv_on(params: EnvParams, state: EnvState) -> bool:
    return bool(params.enable_full_inventory) and state.unit_inv_slot is not None


def _item_mask(sec, cell, tall):
    s = jnp.clip(sec, 0, 8)
    c = jnp.clip(cell, 0, _N_ANCH - 1)
    return jnp.where(tall, ANCH_TALL[s, c], ANCH_SMALL[s, c]) * (sec >= 0)


def _carried(state, uid):
    sec = state.unit_inv_slot[uid].astype(jnp.int32)
    return (state.unit_item_kind[uid] >= 0) & (sec >= 0) & (sec != SLOT_GROUND)


def _occ(state, uid, exclude=None):
    """int32 bitmask of occupied cells of unit uid (optionally without item `exclude`)."""
    sec = state.unit_inv_slot[uid].astype(jnp.int32)
    kind = state.unit_item_kind[uid].astype(jnp.int32)
    tall = TALL[jnp.clip(kind, 0, N_KINDS - 1)]
    m = _item_mask(sec, state.unit_item_cell[uid].astype(jnp.int32), tall)
    keep = _carried(state, uid)
    if exclude is not None:
        keep = keep & (jnp.arange(MAX_ITEMS) != exclude)
    m = jnp.where(keep, m, 0)
    return jax.lax.reduce(m, jnp.int32(0), jax.lax.bitwise_or, (0,))


def first_fit(occ, sec, tall):
    """First anchor of section `sec` where an item of the given size fits. Returns (ok, cell)."""
    s = jnp.clip(sec, 0, 8)
    masks = jnp.where(tall, ANCH_TALL[s], ANCH_SMALL[s])
    valid = jnp.where(tall, VALID_TALL[s], VALID_SMALL[s])
    fits = valid & ((masks & occ) == 0)
    return jnp.any(fits), jnp.argmax(fits).astype(jnp.int32)


def _first_fit_any(occ, tall, fallback_sec=SLOT_BACKPACK):
    """First (section, cell) in _PLACE_ORDER where an item of size `tall` fits. Returns (ok, sec, cell)."""
    masks = jnp.where(tall, _PLACE_ANCH_TALL, _PLACE_ANCH_SMALL)
    valid = jnp.where(tall, _PLACE_VALID_TALL, _PLACE_VALID_SMALL)
    fits = valid & ((masks & occ) == 0)
    ok = jnp.any(fits)
    idx = jnp.argmax(fits).astype(jnp.int32)
    return ok, jnp.where(ok, _PLACE_SEC54[idx], jnp.int32(fallback_sec)), jnp.where(ok, _PLACE_CELL54[idx], jnp.int32(0))


_COUNT_FIELDS = ("unit_sec_weapon_id", "unit_spare_clips", "unit_he_grenades", "unit_prox_mines",
                 "unit_smoke_grenades", "unit_flares", "unit_medikit")


def _counts(state):
    m = state.unit_alive.shape[0]
    has_sec = (state.unit_sec_weapon_id >= 0).astype(jnp.int32) if state.unit_sec_weapon_id is not None else jnp.zeros((m,), jnp.int32)
    return jnp.stack([
        has_sec,
        jnp.minimum(state.unit_spare_clips.astype(jnp.int32), _MAX_PER_KIND),
        jnp.minimum(state.unit_he_grenades.astype(jnp.int32), _MAX_PER_KIND),
        jnp.minimum(state.unit_prox_mines.astype(jnp.int32), _MAX_PER_KIND),
        jnp.minimum(state.unit_smoke_grenades.astype(jnp.int32), _MAX_PER_KIND),
        jnp.minimum(state.unit_flares.astype(jnp.int32), _MAX_PER_KIND),
        (state.unit_medikit > 0).astype(jnp.int32),
    ], axis=-1)  # (M, N_KINDS)


def _counts_unit(state, uid):
    """Per-kind authoritative counts (N_KINDS,) int32 for a single unit `uid`."""
    has_sec = (state.unit_sec_weapon_id[uid] >= 0).astype(jnp.int32) if state.unit_sec_weapon_id is not None else jnp.int32(0)
    return jnp.stack([
        has_sec,
        jnp.minimum(state.unit_spare_clips[uid].astype(jnp.int32), jnp.int32(_MAX_PER_KIND)),
        jnp.minimum(state.unit_he_grenades[uid].astype(jnp.int32), jnp.int32(_MAX_PER_KIND)),
        jnp.minimum(state.unit_prox_mines[uid].astype(jnp.int32), jnp.int32(_MAX_PER_KIND)),
        jnp.minimum(state.unit_smoke_grenades[uid].astype(jnp.int32), jnp.int32(_MAX_PER_KIND)),
        jnp.minimum(state.unit_flares[uid].astype(jnp.int32), jnp.int32(_MAX_PER_KIND)),
        (state.unit_medikit[uid] > 0).astype(jnp.int32),
    ])  # (N_KINDS,)


def inventory_needs_sync(state: EnvState, uid) -> jnp.ndarray:
    """Scalar bool: True iff unit `uid`'s carried item counts differ from its authoritative count fields."""
    u = jnp.asarray(uid, jnp.int32)
    sec = state.unit_inv_slot[u].astype(jnp.int32)
    kind = state.unit_item_kind[u].astype(jnp.int32)
    car = (kind >= 0) & (sec >= 0) & (sec != SLOT_GROUND)
    have_u = jnp.sum(car[:, None] & (kind[:, None] == jnp.arange(N_KINDS, dtype=jnp.int32)[None, :]), axis=0)
    cnt_u = _counts_unit(state, u)
    return jnp.any(have_u != cnt_u)


def _clip_size(state, params, uid):
    wid = jnp.maximum(0, state.unit_weapon_id[uid])
    return jnp.maximum(params.rules.weapon_clip_size[wid], 0)


def _place_tall_batch(occ, want):
    fits = (occ[:, None] & _TALL_MASK_VEC[None, :]) == 0
    has_free = jnp.any(fits, axis=-1)
    idx = jnp.where(has_free, jnp.argmax(fits, axis=-1).astype(jnp.int32), jnp.int32(_N_TALL_ANCH))
    placed = want & has_free
    s_sel = jnp.where(want, _TALL_SEC_LUT[idx], jnp.int32(SLOT_GROUND))
    c_sel = jnp.where(want, _TALL_CELL_LUT[idx], jnp.int32(0))
    msk = jnp.where(placed, _TALL_MASK_LUT[idx], jnp.int32(0))
    return s_sel, c_sel, msk


def _place_small_batch(occ, want):
    free_bits = (~occ) & jnp.int32(_SMALL_BITS_MASK)
    has_free = free_bits != 0
    lowbit = free_bits & (-free_bits)
    idx = jnp.where(has_free, jnp.int32(31) - jax.lax.clz(lowbit), jnp.int32(_N_SMALL_CELLS))
    placed = want & has_free
    s_sel = jnp.where(want, _SMALL_SEC_LUT[idx], jnp.int32(SLOT_GROUND))
    c_sel = jnp.where(want, _SMALL_CELL_LUT[idx], jnp.int32(0))
    msk = jnp.where(placed, _SMALL_MASK_LUT[idx], jnp.int32(0))
    return s_sel, c_sel, msk


def init_inventory(state: EnvState, params: EnvParams) -> dict:
    """BattlescapeGenerator.cpp:1499-1517 first-fit auto-placement of every carried item, one record per item."""
    m = state.unit_alive.shape[0]
    counts = _counts(state)
    sec = jnp.full((m, MAX_ITEMS), -1, jnp.int32)
    kind = jnp.full((m, MAX_ITEMS), -1, jnp.int32)
    cell = jnp.zeros((m, MAX_ITEMS), jnp.int32)
    ammo = jnp.zeros((m, MAX_ITEMS), jnp.int32)
    occ = jnp.zeros((m,), jnp.int32)
    nxt = jnp.zeros((m,), jnp.int32)
    wid_all = jnp.maximum(jnp.int32(0), state.unit_weapon_id.astype(jnp.int32))
    clip_full = jnp.maximum(params.rules.weapon_clip_size[wid_all], jnp.int32(0))
    item_idx = jnp.arange(MAX_ITEMS, dtype=jnp.int32)[None, :]

    # Step 0: K_SEC (tall, max 1 per unit)
    want0 = (counts[:, K_SEC] > 0) & (nxt < MAX_ITEMS)
    s0, c0, m0 = _place_tall_batch(occ, want0)
    occ = occ | m0
    w0 = want0[:, None] & (item_idx == nxt[:, None])
    sec = jnp.where(w0, s0[:, None], sec)
    kind = jnp.where(w0, jnp.int32(K_SEC), kind)
    cell = jnp.where(w0, c0[:, None], cell)
    nxt = nxt + want0.astype(jnp.int32)

    # Steps 1..30: K_CLIP..K_FLARE (all small, 6 slots each) via static fori_loop + O(1) ctz first-fit
    def _small_step(step_i, carry):
        sec_c, kind_c, cell_c, ammo_c, occ_c, nxt_c = carry
        k = _INIT_SMALL_K[step_i]
        i = _INIT_SMALL_I[step_i]
        want = (counts[:, k] > i) & (nxt_c < MAX_ITEMS)
        s_sel, c_sel, msk = _place_small_batch(occ_c, want)
        occ_c = occ_c | msk
        w = want[:, None] & (item_idx == nxt_c[:, None])
        sec_c = jnp.where(w, s_sel[:, None], sec_c)
        kind_c = jnp.where(w, k, kind_c)
        cell_c = jnp.where(w, c_sel[:, None], cell_c)
        ammo_c = jnp.where(w & (k == K_CLIP), clip_full[:, None], ammo_c)
        nxt_c = nxt_c + want.astype(jnp.int32)
        return (sec_c, kind_c, cell_c, ammo_c, occ_c, nxt_c)

    sec, kind, cell, ammo, occ, nxt = jax.lax.fori_loop(
        0, _INIT_SMALL_K.shape[0], _small_step, (sec, kind, cell, ammo, occ, nxt)
    )

    # Step 31: K_MEDIKIT (tall, max 1 per unit)
    want_m = (counts[:, K_MEDIKIT] > 0) & (nxt < MAX_ITEMS)
    sm, cm, mm = _place_tall_batch(occ, want_m)
    wm = want_m[:, None] & (item_idx == nxt[:, None])
    sec = jnp.where(wm, sm[:, None], sec)
    kind = jnp.where(wm, jnp.int32(K_MEDIKIT), kind)
    cell = jnp.where(wm, cm[:, None], cell)

    gpos = jnp.full((m, MAX_ITEMS), -1, jnp.int16)
    return dict(
        unit_inv_slot=sec.astype(jnp.int8),
        unit_item_kind=kind.astype(jnp.int8),
        unit_item_cell=cell.astype(jnp.int8),
        unit_item_ammo=ammo.astype(jnp.int16),
        unit_item_gpos=gpos,
        unit_lhand=jnp.full((m,), -1, jnp.int8),
    )


def init_inventory_slots(state: EnvState, params: EnvParams) -> EnvState:
    inv = init_inventory(state, params)
    # an unplaceable item (no room anywhere) lies on the ground at the unit's feet and is not carried
    w = state.terrain.shape[1]
    tile = (state.unit_pos[:, 0] * w + state.unit_pos[:, 1]).astype(jnp.int16)
    on_g = inv["unit_inv_slot"] == SLOT_GROUND
    inv["unit_item_gpos"] = jnp.where(on_g, tile[:, None], inv["unit_item_gpos"])
    kinds = inv["unit_item_kind"].astype(jnp.int32)
    dec = jnp.sum(on_g[:, :, None] & (kinds[:, :, None] == jnp.arange(N_KINDS, dtype=jnp.int32)[None, None, :]), axis=1)
    if state.unit_sec_weapon_id is not None:
        inv["unit_sec_weapon_id"] = jnp.where(
            dec[:, K_SEC] > 0, jnp.int8(-1), state.unit_sec_weapon_id
        ).astype(state.unit_sec_weapon_id.dtype)
    for k, f in _COUNT_INT_SPECS:
        v = getattr(state, f)
        inv[f] = jnp.maximum(0, v.astype(jnp.int32) - dec[:, k]).astype(v.dtype)
    inv["unit_medikit"] = jnp.where(
        dec[:, K_MEDIKIT] > 0, 0, state.unit_medikit
    ).astype(state.unit_medikit.dtype)
    return state.replace(**inv)


def _drop_counts_for_ground(state, on_g):
    kinds = state.unit_item_kind.astype(jnp.int32)
    dec = jnp.stack([jnp.sum(on_g & (kinds == k), axis=1) for k in range(N_KINDS)], axis=-1)
    return _add_counts(state, -dec)


def _add_counts(state, delta):
    """delta int32 (M, N_KINDS) added to the authoritative count fields."""
    rep = {}
    if state.unit_sec_weapon_id is not None:
        rep["unit_sec_weapon_id"] = jnp.where(delta[:, K_SEC] < 0, jnp.int8(-1), state.unit_sec_weapon_id).astype(state.unit_sec_weapon_id.dtype)
    for k, f in ((K_CLIP, "unit_spare_clips"), (K_HE, "unit_he_grenades"), (K_PROX, "unit_prox_mines"),
                 (K_SMOKE, "unit_smoke_grenades"), (K_FLARE, "unit_flares")):
        v = getattr(state, f)
        rep[f] = jnp.maximum(0, v.astype(jnp.int32) + delta[:, k]).astype(v.dtype)
    rep["unit_medikit"] = jnp.where(delta[:, K_MEDIKIT] < 0, 0, state.unit_medikit).astype(state.unit_medikit.dtype)
    return state.replace(**rep)


def _is_ai(state, uid, ai_teams):
    if not ai_teams:
        return jnp.bool_(False)
    t = state.unit_team[uid]
    return jnp.any(jnp.asarray(ai_teams, jnp.int32) == t)


def pick_item(state: EnvState, uid, kind: int):
    """Item used by an action needing `kind` in hand: the left-hand item if it is of that kind, else the carried item
    of that kind that is cheapest to bring to the left hand (first in inventory order on ties = AI order)."""
    kinds = state.unit_item_kind[uid].astype(jnp.int32)
    sec = state.unit_inv_slot[uid].astype(jnp.int32)
    ok = _carried(state, uid) & (kinds == kind)
    cost = jnp.where(ok, INV_COST[jnp.clip(sec, 0, 8), SLOT_LH], 999)
    j = jnp.argmin(cost).astype(jnp.int32)
    lh = state.unit_lhand[uid].astype(jnp.int32)
    lh_ok = (lh >= 0) & (kinds[jnp.maximum(lh, 0)] == kind)
    return jnp.where(lh_ok, lh, j), jnp.any(ok)


def _stow_target(state, uid, drawn):
    """Cheapest section that fits the current left-hand item once `drawn` has left its cells (ground if none).
    INV_COST[SLOT_LH, SLOT_GROUND] == 2 while every section in _PLACE_ORDER has INV_COST[SLOT_LH, s] >= 8 > 2,
    so the ground drop is always strictly cheapest (O(1) bit-exact to scanning _PLACE_ORDER)."""
    return jnp.int32(SLOT_GROUND), jnp.int32(0), jnp.int32(2)


def draw_extra_tu(state: EnvState, uid, kind: int, belt_draw_included: bool = False, ai_teams: tuple = ()) -> jnp.ndarray:
    """Extra TU to get an item of `kind` into the left hand: section -> LEFT_HAND plus stowing what the left hand holds
    (to the cheapest section it fits, ground otherwise). 0 if already in hand. AI teams pay a flat 4 TU
    (AIModule.cpp:347). belt_draw_included: the base action already contains the OXCE +4 belt->hand draw."""
    j, _ = pick_item(state, uid, kind)
    lh = state.unit_lhand[uid].astype(jnp.int32)
    sec_j = jnp.clip(state.unit_inv_slot[uid, j].astype(jnp.int32), 0, 8)
    extra = INV_COST[sec_j, SLOT_LH] + jnp.where(lh >= 0, jnp.int32(2), jnp.int32(0))
    extra = jnp.where(_is_ai(state, uid, ai_teams), jnp.int32(AI_DRAW_TU), extra)
    if belt_draw_included:
        extra = jnp.maximum(0, extra - 4)
    return jnp.where(lh == j, jnp.int32(0), extra)


def _set_item(state, uid, j, sec=None, cell=None, kind=None, ammo=None, gpos=None):
    m_uj = _item_mask_2d(_unit_mask_1d(state.unit_alive.shape[0], uid), j)
    rep = {}
    for f, v in (("unit_inv_slot", sec), ("unit_item_cell", cell), ("unit_item_kind", kind),
                 ("unit_item_ammo", ammo), ("unit_item_gpos", gpos)):
        if v is not None:
            a = getattr(state, f)
            rep[f] = jnp.where(m_uj, jnp.asarray(v).astype(a.dtype), a)
    return state.replace(**rep)


def _draw_apply_updates(state: EnvState, uid, kind: int, do):
    """Compute all field updates for draw_apply into a single replace dict (0 scatters, 1 PackedState.replace)."""
    m = state.unit_alive.shape[0]
    m_u = _unit_mask_1d(m, uid)
    j, has = pick_item(state, uid, kind)
    lh = state.unit_lhand[uid].astype(jnp.int32)
    need = do & has & (lh != j)
    lhc = jnp.maximum(lh, jnp.int32(0))
    stow = need & (lh >= 0)
    w = state.terrain.shape[1]
    tile = state.unit_pos[uid, 0] * w + state.unit_pos[uid, 1]

    m_lhc = _item_mask_2d(m_u, lhc)
    m_j = _item_mask_2d(m_u, j)
    # Whenever stow is True, lh >= 0 so lhc == lh != j (since need requires lh != j); m_lhc & stow and m_j & need are disjoint.
    sec_new = jnp.where(m_j & need, jnp.int8(SLOT_LH), jnp.where(m_lhc & stow, jnp.int8(SLOT_GROUND), state.unit_inv_slot))
    cell_new = jnp.where((m_j & need) | (m_lhc & stow), jnp.int8(0), state.unit_item_cell)
    gpos_new = jnp.where(m_lhc & stow, jnp.asarray(tile, state.unit_item_gpos.dtype), state.unit_item_gpos)

    dropped_k = jnp.where(stow, state.unit_item_kind[uid, lhc].astype(jnp.int32), jnp.int32(-1))
    store = (dropped_k == K_SEC) | (dropped_k == K_MEDIKIT)
    stored = jnp.where(
        dropped_k == K_SEC,
        state.unit_sec_weapon_id[uid].astype(jnp.int32) if state.unit_sec_weapon_id is not None else jnp.int32(-1),
        state.unit_medikit[uid].astype(jnp.int32),
    )
    ammo_new = jnp.where(m_lhc & store, stored.astype(state.unit_item_ammo.dtype), state.unit_item_ammo)

    rep = dict(
        unit_inv_slot=sec_new,
        unit_item_cell=cell_new,
        unit_item_gpos=gpos_new,
        unit_item_ammo=ammo_new,
        unit_lhand=jnp.where(m_u & do & has, j.astype(jnp.int8), state.unit_lhand),
    )
    if state.unit_sec_weapon_id is not None:
        rep["unit_sec_weapon_id"] = jnp.where(
            m_u & (dropped_k == K_SEC), jnp.int8(-1), state.unit_sec_weapon_id
        ).astype(state.unit_sec_weapon_id.dtype)
    for k, f in _COUNT_INT_SPECS:
        v = getattr(state, f)
        rep[f] = jnp.maximum(0, v.astype(jnp.int32) - (m_u & (dropped_k == k)).astype(jnp.int32)).astype(v.dtype)
    rep["unit_medikit"] = jnp.where(
        m_u & (dropped_k == K_MEDIKIT), 0, state.unit_medikit
    ).astype(state.unit_medikit.dtype)
    return rep, m_u


def draw_apply(state: EnvState, uid, kind: int, do) -> EnvState:
    """Perform the draw: stow the left-hand item (if another one), put item `kind` into the left hand."""
    rep, _ = _draw_apply_updates(state, uid, kind, do)
    return state.replace(**rep)


def _add_counts_unit(state, uid, kind, delta, item_ammo, j):
    """Add delta to the count of `kind` (no-op for kind < 0). Dropping a sidearm / medikit stores the weapon id /
    charges in the item record; picking it up restores them."""
    m = state.unit_alive.shape[0]
    m_u = _unit_mask_1d(m, uid)
    m_uj = _item_mask_2d(m_u, j)
    kv = jnp.asarray(kind, jnp.int32)
    dv = jnp.where(kv >= 0, jnp.asarray(delta, jnp.int32), jnp.int32(0))
    store = (delta < 0) & ((kv == K_SEC) | (kv == K_MEDIKIT))
    stored = jnp.where(
        kv == K_SEC,
        state.unit_sec_weapon_id[uid].astype(jnp.int32) if state.unit_sec_weapon_id is not None else jnp.int32(-1),
        state.unit_medikit[uid].astype(jnp.int32),
    )
    restore = (delta > 0) & ((kv == K_SEC) | (kv == K_MEDIKIT))
    rep = dict(
        unit_item_ammo=jnp.where(m_uj & store, stored.astype(state.unit_item_ammo.dtype), state.unit_item_ammo),
    )
    if state.unit_sec_weapon_id is not None:
        sec_w = jnp.where(m_u & (kv == K_SEC) & (dv < 0), jnp.int8(-1), state.unit_sec_weapon_id)
        sec_w = jnp.where(m_u & restore & (kv == K_SEC), jnp.asarray(item_ammo, sec_w.dtype), sec_w)
        rep["unit_sec_weapon_id"] = sec_w.astype(state.unit_sec_weapon_id.dtype)
    for k, f in _COUNT_INT_SPECS:
        v = getattr(state, f)
        rep[f] = jnp.maximum(0, v.astype(jnp.int32) + jnp.where(m_u & (kv == k), dv, jnp.int32(0))).astype(v.dtype)
    med = jnp.where(m_u & (kv == K_MEDIKIT) & (dv < 0), 0, state.unit_medikit)
    med = jnp.where(m_u & restore & (kv == K_MEDIKIT), jnp.asarray(item_ammo, med.dtype), med)
    rep["unit_medikit"] = med.astype(state.unit_medikit.dtype)
    return state.replace(**rep)


def sidearm_item(state, uid):
    kinds = state.unit_item_kind[uid].astype(jnp.int32)
    ok = _carried(state, uid) & (kinds == K_SEC)
    return jnp.argmax(ok).astype(jnp.int32), jnp.any(ok)


def swap_extra_tu(state: EnvState, uid, base_cost: int, ai_teams: tuple = ()) -> jnp.ndarray:
    """Weapon switch = primary RIGHT_HAND -> the sidearm's section, then sidearm section -> RIGHT_HAND (the two
    weapons trade places). AI teams: flat 4 TU draw (AIModule.cpp:347)."""
    j, _ = sidearm_item(state, uid)
    s = jnp.clip(state.unit_inv_slot[uid, j].astype(jnp.int32), 0, 8)
    ex = jnp.maximum(0, INV_COST[SLOT_RH, s] + INV_COST[s, SLOT_RH] - base_cost)
    return jnp.where(_is_ai(state, uid, ai_teams), jnp.maximum(0, AI_DRAW_TU - base_cost), ex)


def pickup_extra_tu(state: EnvState, uid) -> jnp.ndarray:
    """Ground weapon pickup (GROUND -> RIGHT_HAND = 8, the base cost) also drops the held weapon (RIGHT_HAND -> GROUND = 2)."""
    return jnp.where(state.unit_weapon_id[uid] >= 0, INV_COST[SLOT_RH, SLOT_GROUND], jnp.int32(0))


def reload_extra_tu(state: EnvState, uid) -> jnp.ndarray:
    """Inventory.cpp:686-689,833: a weapon that still holds a clip must be unloaded (8 TU) before loading (15 TU)."""
    return jnp.where(state.unit_ammo[uid] > 0, jnp.int32(8), jnp.int32(0))


def reload_clip(state: EnvState, uid):
    """Clip used for a reload: the clip held in the left hand, else the first carried clip in inventory order
    (BattleUnit::reloadAmmo / Xilmi AI order)."""
    kinds = state.unit_item_kind[uid].astype(jnp.int32)
    ok = _carried(state, uid) & (kinds == K_CLIP)
    lh = state.unit_lhand[uid].astype(jnp.int32)
    lh_ok = (lh >= 0) & (kinds[jnp.maximum(lh, 0)] == K_CLIP)
    return jnp.where(lh_ok, lh, jnp.argmax(ok).astype(jnp.int32)), jnp.any(ok)


def reload_apply(s_in: EnvState, s_out: EnvState, uid, did) -> EnvState:
    """Load the chosen clip (its own rounds, not a fresh full clip); the unloaded partial clip keeps its rounds and
    takes the loaded clip's place (Inventory.cpp:805-849 unload keeps BattleItem ammo quantity)."""
    m = s_out.unit_alive.shape[0]
    m_u = _unit_mask_1d(m, uid)
    j, _ = reload_clip(s_in, uid)
    m_uj = _item_mask_2d(m_u, j)
    old = s_in.unit_ammo[uid].astype(jnp.int32)
    clip_ammo = s_in.unit_item_ammo[uid, j].astype(jnp.int32)
    keep_partial = did & (old > 0)
    clear_item = did & (~keep_partial)
    lh = s_out.unit_lhand[uid].astype(jnp.int32)
    return s_out.replace(
        unit_ammo=jnp.where(m_u & did, clip_ammo.astype(s_out.unit_ammo.dtype), s_out.unit_ammo),
        unit_spare_clips=jnp.where(
            m_u & keep_partial,
            s_in.unit_spare_clips[uid].astype(s_out.unit_spare_clips.dtype),
            s_out.unit_spare_clips,
        ),
        unit_item_ammo=jnp.where(m_uj & keep_partial, old.astype(s_out.unit_item_ammo.dtype), s_out.unit_item_ammo),
        unit_item_kind=jnp.where(m_uj & clear_item, jnp.int8(-1), s_out.unit_item_kind),
        unit_inv_slot=jnp.where(m_uj & clear_item, jnp.int8(-1), s_out.unit_inv_slot),
        unit_lhand=jnp.where(m_u & clear_item & (lh == j), jnp.int8(-1), s_out.unit_lhand),
    )


_DRAW_KINDS = jnp.array([K_HE, K_SMOKE, K_FLARE, K_MEDIKIT, K_PROX], dtype=jnp.int32)
_DRAW_BELT_MASK = jnp.array([True, True, False, False, True], dtype=jnp.bool_)


def all_action_extra_tu(
    state: EnvState,
    uid,
    belt_in_bool,
    pre_primed_he,
    ai_teams: tuple = (),
    swap_base_cost: int = 4,
):
    """Vectorized per-unit extra TU for get_action_mask: loads sec, kind, lh, car, is_ai once and returns
    (ex_he, ex_smoke, ex_flare, ex_medikit, ex_prox, ex_swap, ex_rel, ex_pick)."""
    u = jnp.asarray(uid, jnp.int32)
    sec = state.unit_inv_slot[u].astype(jnp.int32)
    kind = state.unit_item_kind[u].astype(jnp.int32)
    lh = state.unit_lhand[u].astype(jnp.int32)
    car = (kind >= 0) & (sec >= 0) & (sec != SLOT_GROUND)
    is_ai = _is_ai(state, u, ai_teams)

    sec_cl = jnp.clip(sec, 0, 8)
    lh_cost = INV_COST[sec_cl, SLOT_LH]
    ok = car[None, :] & (kind[None, :] == _DRAW_KINDS[:, None])
    cost = jnp.where(ok, lh_cost[None, :], jnp.int32(999))
    j_min = jnp.argmin(cost, axis=-1).astype(jnp.int32)
    lh_kind = kind[jnp.maximum(lh, jnp.int32(0))]
    lh_ok = (lh >= 0) & (lh_kind == _DRAW_KINDS)
    j = jnp.where(lh_ok, lh, j_min)

    stow_add = jnp.where(lh >= 0, jnp.int32(2), jnp.int32(0))
    extra = lh_cost[j] + stow_add
    extra = jnp.where(is_ai, jnp.int32(AI_DRAW_TU), extra)
    belt_b = jnp.asarray(belt_in_bool, jnp.bool_)
    extra = jnp.where(_DRAW_BELT_MASK & belt_b, jnp.maximum(jnp.int32(0), extra - jnp.int32(4)), extra)
    extra = jnp.where(lh == j, jnp.int32(0), extra)

    ex_he = jnp.where(jnp.asarray(pre_primed_he, jnp.bool_), jnp.int32(0), extra[0])
    ex_smoke = extra[1]
    ex_flare = extra[2]
    ex_medikit = extra[3]
    ex_prox = extra[4]

    j_sec = jnp.argmax(car & (kind == K_SEC)).astype(jnp.int32)
    s_sec = sec_cl[j_sec]
    sb = jnp.int32(swap_base_cost)
    ex_swap_raw = jnp.maximum(jnp.int32(0), INV_COST[SLOT_RH, s_sec] + INV_COST[s_sec, SLOT_RH] - sb)
    ex_swap = jnp.where(is_ai, jnp.maximum(jnp.int32(0), jnp.int32(AI_DRAW_TU) - sb), ex_swap_raw)

    ex_rel = jnp.where(state.unit_ammo[u] > 0, jnp.int32(8), jnp.int32(0))
    ex_pick = jnp.where(state.unit_weapon_id[u] >= 0, INV_COST[SLOT_RH, SLOT_GROUND], jnp.int32(0))
    return ex_he, ex_smoke, ex_flare, ex_medikit, ex_prox, ex_swap, ex_rel, ex_pick


def after_use(s_in: EnvState, s_out: EnvState, uid, kind: int, extra: jnp.ndarray, keep_in_hand: bool) -> EnvState:
    """Charge the inventory TU and do the draw if the action happened (it always spends TU). A consumed item is
    removed by sync_inventory (it is the left-hand item, removed first)."""
    happened = s_out.unit_tu[uid] < s_in.unit_tu[uid]
    rep, m_u = _draw_apply_updates(s_out, uid, kind, happened)
    new_tu = jnp.where(happened, jnp.maximum(0, s_out.unit_tu[uid] - extra), s_out.unit_tu[uid])
    rep["unit_tu"] = jnp.where(m_u, new_tu.astype(s_out.unit_tu.dtype), s_out.unit_tu)
    if keep_in_hand and s_out.unit_offhand_occupied is not None:
        # an item held in the other hand -> two-handed weapon penalty (BattleUnit.cpp:1515-1518, enable_exact_accuracy)
        rep["unit_offhand_occupied"] = s_out.unit_offhand_occupied | (m_u & happened)
    return s_out.replace(**rep)


def after_use_fused(
    s_in: EnvState,
    s_out: EnvState,
    uid,
    kind,
    belt_in,
    zero_extra,
    keep_in_hand,
    ai_teams: tuple = (),
) -> EnvState:
    """Fused bit-exact replacement for draw_extra_tu(...) + after_use(...) across HE/SMOKE/FLARE/MEDIKIT/PROX.
    `kind`, `belt_in`, `zero_extra`, and `keep_in_hand` may all be traced JAX scalars."""
    u = jnp.asarray(uid, jnp.int32)
    k_use = jnp.asarray(kind, jnp.int32)
    belt_b = jnp.asarray(belt_in, jnp.bool_)
    zero_b = jnp.asarray(zero_extra, jnp.bool_)
    keep_b = jnp.asarray(keep_in_hand, jnp.bool_)

    j, has = pick_item(s_in, u, k_use)
    lh = s_in.unit_lhand[u].astype(jnp.int32)
    sec_j = jnp.clip(s_in.unit_inv_slot[u, j].astype(jnp.int32), 0, 8)
    extra = INV_COST[sec_j, SLOT_LH] + jnp.where(lh >= 0, jnp.int32(2), jnp.int32(0))
    extra = jnp.where(_is_ai(s_in, u, ai_teams), jnp.int32(AI_DRAW_TU), extra)
    extra = jnp.where(belt_b, jnp.maximum(jnp.int32(0), extra - jnp.int32(4)), extra)
    extra = jnp.where(zero_b, jnp.int32(0), jnp.where(lh == j, jnp.int32(0), extra))

    happened = s_out.unit_tu[u] < s_in.unit_tu[u]
    new_tu = jnp.where(happened, jnp.maximum(jnp.int32(0), s_out.unit_tu[u] - extra), s_out.unit_tu[u])

    need = happened & has & (lh != j)
    lhc = jnp.maximum(lh, jnp.int32(0))
    stow = need & (lh >= 0)
    w = s_out.terrain.shape[1]
    tile = s_out.unit_pos[u, 0] * w + s_out.unit_pos[u, 1]

    idx = jnp.arange(MAX_ITEMS, dtype=jnp.int32)
    slot_u = s_out.unit_inv_slot[u]
    slot_u = jnp.where(stow & (idx == lhc), jnp.asarray(SLOT_GROUND, slot_u.dtype), slot_u)
    slot_u = jnp.where(need & (idx == j), jnp.asarray(SLOT_LH, slot_u.dtype), slot_u)

    cell_u = s_out.unit_item_cell[u]
    cell_u = jnp.where(stow & (idx == lhc), jnp.asarray(0, cell_u.dtype), cell_u)
    cell_u = jnp.where(need & (idx == j), jnp.asarray(0, cell_u.dtype), cell_u)

    dropped_k = jnp.where(stow, s_out.unit_item_kind[u, lhc].astype(jnp.int32), jnp.int32(-1))
    store = (dropped_k == K_SEC) | (dropped_k == K_MEDIKIT)
    stored = jnp.where(
        dropped_k == K_SEC,
        s_out.unit_sec_weapon_id[u].astype(jnp.int32) if s_out.unit_sec_weapon_id is not None else jnp.int32(-1),
        s_out.unit_medikit[u].astype(jnp.int32),
    )

    upd = dict(
        unit_tu=set_at(s_out.unit_tu, u, new_tu),
        unit_inv_slot=set_at(s_out.unit_inv_slot, u, slot_u),
        unit_item_cell=set_at(s_out.unit_item_cell, u, cell_u),
        unit_item_gpos=set_at(s_out.unit_item_gpos, (u, lhc), jnp.where(stow, tile, s_out.unit_item_gpos[u, lhc])),
        unit_item_ammo=set_at(s_out.unit_item_ammo, (u, lhc), jnp.where(store, stored, s_out.unit_item_ammo[u, lhc])),
        unit_lhand=set_at(s_out.unit_lhand, u, jnp.where(happened & has, j, lh)),
        unit_medikit=set_at(
            s_out.unit_medikit,
            u,
            jnp.where(dropped_k == K_MEDIKIT, jnp.int32(0), s_out.unit_medikit[u].astype(jnp.int32)),
        ),
    )
    if s_out.unit_sec_weapon_id is not None:
        upd["unit_sec_weapon_id"] = set_at(
            s_out.unit_sec_weapon_id,
            u,
            jnp.where(dropped_k == K_SEC, jnp.int32(-1), s_out.unit_sec_weapon_id[u].astype(jnp.int32)),
        )
    for k, f in (
        (K_CLIP, "unit_spare_clips"),
        (K_HE, "unit_he_grenades"),
        (K_PROX, "unit_prox_mines"),
        (K_SMOKE, "unit_smoke_grenades"),
        (K_FLARE, "unit_flares"),
    ):
        v = getattr(s_out, f)
        v_u = v[u].astype(jnp.int32)
        upd[f] = set_at(v, u, jnp.where(dropped_k == k, jnp.maximum(jnp.int32(0), v_u - jnp.int32(1)), v_u))
    if s_out.unit_offhand_occupied is not None and keep_in_hand is not False:
        upd["unit_offhand_occupied"] = set_at(
            s_out.unit_offhand_occupied,
            u,
            s_out.unit_offhand_occupied[u] | (keep_b & happened),
        )
    return s_out.replace(**upd)


def charge_extra(s_in: EnvState, s_out: EnvState, uid, extra: jnp.ndarray) -> EnvState:
    happened = s_out.unit_tu[uid] < s_in.unit_tu[uid]
    m_u = _unit_mask_1d(s_out.unit_alive.shape[0], uid)
    new_tu = jnp.where(happened, jnp.maximum(0, s_out.unit_tu[uid] - extra), s_out.unit_tu[uid])
    return s_out.replace(unit_tu=jnp.where(m_u, new_tu.astype(s_out.unit_tu.dtype), s_out.unit_tu))


def _first_fit_place(occ: jnp.ndarray, tall: bool):
    """First-fit placement across `_PLACE_ORDER` in exact section & anchor order.
    Returns `(best_ok, best_s, best_c, best_mask)`."""
    if tall:
        fits = (_PLACE_TALL_MASK & occ) == 0
        best_ok = jnp.any(fits)
        bi = jnp.argmax(fits).astype(jnp.int32)
        return best_ok, _PLACE_TALL_SEC[bi], _PLACE_TALL_CELL[bi], _PLACE_TALL_MASK[bi]
    free_bits = (~occ) & _SMALL_BITS_MASK
    best_ok = free_bits != 0
    lsb = free_bits & (-free_bits)
    bi = jnp.where(best_ok, jnp.int32(31) - jax.lax.clz(lsb), jnp.int32(0))
    return best_ok, _PLACE_SMALL_SEC[bi], _PLACE_SMALL_CELL[bi], lsb


def sync_inventory(state: EnvState, params: EnvParams, uid=None) -> EnvState:
    """Make the carried item records match the count fields after any env path changed a count: surplus records are
    removed (left-hand item first, then the last record), missing ones are added first-fit (new clips are full)."""
    m = state.unit_alive.shape[0]
    counts = _counts(state)

    def _one(u, sec, kind, cell, ammo, lh, cnt, clip_full):
        idx = jnp.arange(MAX_ITEMS, dtype=jnp.int32)
        car = (kind >= 0) & (sec >= 0) & (sec != SLOT_GROUND)
        item_m = jnp.where(
            car,
            jnp.where(
                TALL[jnp.clip(kind, 0, N_KINDS - 1)],
                ANCH_TALL[jnp.clip(sec, 0, 8), jnp.clip(cell, 0, 8)],
                ANCH_SMALL[jnp.clip(sec, 0, 8), jnp.clip(cell, 0, 8)],
            ),
            jnp.int32(0),
        )
        # Unroll over the 7 item kinds (eliminates host kWhile thunk, argsort, and 84 first_fit calls).
        for k in range(N_KINDS):
            mine = car & (kind == k)
            mine_bits = jax.lax.reduce(jnp.where(mine, _BIT16, jnp.int32(0)), jnp.int32(0), jax.lax.bitwise_or, (0,))
            have = jax.lax.population_count(mine_bits)
            surplus = have - cnt[k]
            # Exact rank: left-hand item gets rank 0, remaining items of kind k ranked by descending index.
            lh_bit = jnp.where((lh >= 0) & (lh < MAX_ITEMS), jnp.int32(1) << jnp.clip(lh, 0, MAX_ITEMS - 1), jnp.int32(0))
            has_lh_mine = ((mine_bits & lh_bit) != 0).astype(jnp.int32)
            non_lh_bits = mine_bits & (~lh_bit)
            suffix_gt = jax.lax.population_count(non_lh_bits & _HI_MASK16)
            rank = jnp.where(idx == lh, jnp.int32(0), has_lh_mine + suffix_gt)
            rem = mine & (rank < surplus)
            sec = jnp.where(rem, jnp.int32(-1), sec)
            kind = jnp.where(rem, jnp.int32(-1), kind)
            lh = jnp.where((lh >= 0) & rem[jnp.maximum(lh, 0)], jnp.int32(-1), lh)
            car = car & (~rem)
            item_m = jnp.where(rem, jnp.int32(0), item_m)

            # Add missing items (1 max for binary kinds K_SEC/K_MEDIKIT whose cnt[k] <= 1; 2 max otherwise).
            tall = bool(_TALL_NP[k])
            occ = jax.lax.reduce(item_m, jnp.int32(0), jax.lax.bitwise_or, (0,))
            free_bits16 = jax.lax.reduce(jnp.where(kind < 0, _BIT16, jnp.int32(0)), jnp.int32(0), jax.lax.bitwise_or, (0,))
            n_add = 1 if k in (K_SEC, K_MEDIKIT) else 2
            cur_have = have
            for step in range(n_add):
                need = cur_have < cnt[k]
                best_ok, best_s, best_c, best_mask = _first_fit_place(occ, tall)
                has_free = free_bits16 != 0
                slot_bit = free_bits16 & (-free_bits16)
                put = need & best_ok & has_free
                sel = ((_BIT16 & slot_bit) != 0) & put
                sec = jnp.where(sel, best_s, sec)
                kind = jnp.where(sel, jnp.int32(k), kind)
                cell = jnp.where(sel, best_c, cell)
                if k == K_CLIP:
                    ammo = jnp.where(sel, clip_full, ammo)
                car = car | sel
                item_m = jnp.where(sel, best_mask, item_m)
                if step + 1 < n_add:
                    occ = jnp.where(put, occ | best_mask, occ)
                    free_bits16 = jnp.where(put, free_bits16 ^ slot_bit, free_bits16)
                    cur_have = cur_have + put.astype(jnp.int32)
        return sec, kind, cell, ammo, lh

    if uid is not None:
        # only the acting unit's counts change during its action (consumption, loot, unload)
        u = jnp.asarray(uid, jnp.int32)
        cnt_u = _counts_unit(state, u)
        sec, kind, cell, ammo, lh = _one(
            u, state.unit_inv_slot[u].astype(jnp.int32), state.unit_item_kind[u].astype(jnp.int32),
            state.unit_item_cell[u].astype(jnp.int32), state.unit_item_ammo[u].astype(jnp.int32),
            state.unit_lhand[u].astype(jnp.int32), cnt_u, _clip_size(state, params, u))
        return state.replace(
            unit_inv_slot=set_at(state.unit_inv_slot, u, sec),
            unit_item_kind=set_at(state.unit_item_kind, u, kind),
            unit_item_cell=set_at(state.unit_item_cell, u, cell),
            unit_item_ammo=set_at(state.unit_item_ammo, u, ammo),
            unit_lhand=set_at(state.unit_lhand, u, lh),
        )
    counts = _counts(state)
    clip_full = jax.vmap(lambda u: _clip_size(state, params, u))(jnp.arange(m))
    sec, kind, cell, ammo, lh = jax.vmap(_one)(
        jnp.arange(m), state.unit_inv_slot.astype(jnp.int32), state.unit_item_kind.astype(jnp.int32),
        state.unit_item_cell.astype(jnp.int32), state.unit_item_ammo.astype(jnp.int32),
        state.unit_lhand.astype(jnp.int32), counts, clip_full)
    return state.replace(
        unit_inv_slot=sec.astype(jnp.int8), unit_item_kind=kind.astype(jnp.int8), unit_item_cell=cell.astype(jnp.int8),
        unit_item_ammo=ammo.astype(jnp.int16), unit_lhand=lh.astype(jnp.int8),
    )


# --- free item moves / drops (extra actions, only with JaxComEnv(enable_inventory_actions=True)) ---------------------
def inv_move_mask(state: EnvState, uid, base_ok) -> jnp.ndarray:
    """bool (MAX_ITEMS * N_MOVE_TARGETS,) legal item moves of unit uid (index = item * N_MOVE_TARGETS + target).
    Legal: the item exists and is carried, or lies on the ground on the unit's tile; the target differs from its
    section and has room for the item (left hand must be empty); the unit has the section-to-section TU cost."""
    w = state.terrain.shape[1]
    tile = state.unit_pos[uid, 0] * w + state.unit_pos[uid, 1]
    sec = state.unit_inv_slot[uid].astype(jnp.int32)
    kind = state.unit_item_kind[uid].astype(jnp.int32)
    cell = state.unit_item_cell[uid].astype(jnp.int32)
    reach = (kind >= 0) & (sec >= 0) & ((sec != SLOT_GROUND) | (state.unit_item_gpos[uid].astype(jnp.int32) == tile))
    tu = state.unit_tu[uid]

    car = (kind >= 0) & (sec >= 0) & (sec != SLOT_GROUND)
    tall_all = TALL[jnp.clip(kind, 0, N_KINDS - 1)]
    m_all = jnp.where(car, _item_mask(sec, cell, tall_all), jnp.int32(0))
    eye_not = ~jnp.eye(MAX_ITEMS, dtype=jnp.bool_)
    occ_excl = jax.lax.reduce(jnp.where(eye_not, m_all[None, :], jnp.int32(0)), jnp.int32(0), jax.lax.bitwise_or, (1,))

    masks = jnp.where(tall_all[:, None, None], _MOVE_ANCH_TALL[None, :, :], _MOVE_ANCH_SMALL[None, :, :])
    valid = jnp.where(tall_all[:, None, None], _MOVE_VALID_TALL[None, :, :], _MOVE_VALID_SMALL[None, :, :])
    fits = jnp.any(valid & ((masks & occ_excl[:, None, None]) == 0), axis=-1)  # (MAX_ITEMS, N_MOVE_TARGETS)
    cost = INV_COST[jnp.clip(sec, 0, 8)][:, _MOVE_T]
    # picking a sidearm back up needs a free sidearm record (one secondary weapon per unit)
    sec_free = (state.unit_sec_weapon_id[uid] < 0) if state.unit_sec_weapon_id is not None else jnp.bool_(False)
    sec_ok = jnp.where((kind == K_SEC) & (sec == SLOT_GROUND), sec_free, jnp.bool_(True))
    res = reach[:, None] & (_MOVE_T[None, :] != sec[:, None]) & fits & (tu >= cost) & sec_ok[:, None]
    return (res & base_ok).reshape(-1)


def inv_move_apply(state: EnvState, uid, a_idx) -> EnvState:
    """Move item a_idx // N_MOVE_TARGETS to section MOVE_TARGETS[a_idx % N_MOVE_TARGETS] (first free cell), paying
    the inventories.rul cost. To the ground = drop (count -1); from the ground = pick up (count +1)."""
    u = jnp.asarray(uid, jnp.int32)
    a_i = jnp.asarray(a_idx, jnp.int32)
    j = a_i // N_MOVE_TARGETS
    t = _MOVE_T[a_i % N_MOVE_TARGETS]
    w = state.terrain.shape[1]
    tile = state.unit_pos[u, 0] * w + state.unit_pos[u, 1]
    sec_j = state.unit_inv_slot[u, j].astype(jnp.int32)
    kind_j = state.unit_item_kind[u, j].astype(jnp.int32)
    gpos_j = state.unit_item_gpos[u, j].astype(jnp.int32)
    occ = _occ(state, u, exclude=j)
    tall = TALL[jnp.clip(kind_j, 0, N_KINDS - 1)]
    fits, cell = first_fit(occ, t, tall)
    cost = INV_COST[jnp.clip(sec_j, 0, 8), t]
    reach_j = (kind_j >= 0) & (sec_j >= 0) & ((sec_j != SLOT_GROUND) | (gpos_j == tile))
    sec_ok = jnp.where(
        (kind_j == K_SEC) & (sec_j == SLOT_GROUND),
        (state.unit_sec_weapon_id[u] < 0) if state.unit_sec_weapon_id is not None else jnp.bool_(False),
        jnp.bool_(True),
    )
    legal = reach_j & (t != sec_j) & fits & (state.unit_tu[u] >= cost) & sec_ok

    drop = legal & (t == SLOT_GROUND)
    pick = legal & (sec_j == SLOT_GROUND)
    chg_k = jnp.where(drop | pick, kind_j, jnp.int32(-1))
    delta = jnp.where(drop, jnp.int32(-1), jnp.int32(1))
    item_ammo = state.unit_item_ammo[u, j].astype(jnp.int32)
    store = drop & ((kind_j == K_SEC) | (kind_j == K_MEDIKIT))
    stored = jnp.where(
        kind_j == K_SEC,
        state.unit_sec_weapon_id[u].astype(jnp.int32) if state.unit_sec_weapon_id is not None else jnp.int32(-1),
        state.unit_medikit[u].astype(jnp.int32),
    )

    lh = state.unit_lhand[u].astype(jnp.int32)
    lh_new = jnp.where(legal & (t == SLOT_LH), j, jnp.where(legal & (lh == j), jnp.int32(-1), lh))
    upd = dict(
        unit_inv_slot=set_at(state.unit_inv_slot, (u, j), jnp.where(legal, t, sec_j)),
        unit_item_cell=set_at(state.unit_item_cell, (u, j), jnp.where(legal, cell, state.unit_item_cell[u, j])),
        unit_item_gpos=set_at(
            state.unit_item_gpos,
            (u, j),
            jnp.where(legal, jnp.where(t == SLOT_GROUND, tile, jnp.int32(-1)), state.unit_item_gpos[u, j]),
        ),
        unit_item_ammo=set_at(state.unit_item_ammo, (u, j), jnp.where(store, stored, state.unit_item_ammo[u, j])),
        unit_lhand=set_at(state.unit_lhand, u, lh_new),
        unit_tu=set_at(
            state.unit_tu,
            u,
            jnp.where(legal, jnp.maximum(jnp.int32(0), state.unit_tu[u] - cost), state.unit_tu[u]),
        ),
        unit_medikit=set_at(
            state.unit_medikit,
            u,
            jnp.where(
                drop & (kind_j == K_MEDIKIT),
                jnp.int32(0),
                jnp.where(pick & (kind_j == K_MEDIKIT), item_ammo, state.unit_medikit[u].astype(jnp.int32)),
            ),
        ),
    )
    if state.unit_sec_weapon_id is not None:
        upd["unit_sec_weapon_id"] = set_at(
            state.unit_sec_weapon_id,
            u,
            jnp.where(
                drop & (kind_j == K_SEC),
                jnp.int32(-1),
                jnp.where(pick & (kind_j == K_SEC), item_ammo, state.unit_sec_weapon_id[u].astype(jnp.int32)),
            ),
        )
    for k, f in (
        (K_CLIP, "unit_spare_clips"),
        (K_HE, "unit_he_grenades"),
        (K_PROX, "unit_prox_mines"),
        (K_SMOKE, "unit_smoke_grenades"),
        (K_FLARE, "unit_flares"),
    ):
        v = getattr(state, f)
        v_u = v[u].astype(jnp.int32)
        upd[f] = set_at(v, u, jnp.where(chg_k == k, jnp.maximum(jnp.int32(0), v_u + delta), v_u))
    if state.unit_offhand_occupied is not None:
        carry = (state.unit_carrying_body[u] >= 0) if state.unit_carrying_body is not None else jnp.bool_(False)
        upd["unit_offhand_occupied"] = set_at(
            state.unit_offhand_occupied,
            u,
            jnp.where(legal, (lh_new >= 0) | carry, state.unit_offhand_occupied[u]),
        )
    return state.replace(**upd)
