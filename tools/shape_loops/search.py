"""Every short loop of a puzzle that changes shape, from the tables of its engine export; ``run.py`` plays them on the engine.

The export stops at a number of shapes; it holds every state in full. Here a shape is where the stickers are, 2 bytes each. What
is needed for that is when a turn is legal, and it is read off the shapes the exporter has expanded: a turn is legal when no
sticker is in a place that never is taken while it is legal, and, for a turn that stops where cuts line up, one is in a place that
always is empty while it is not. The slips of that rule on those shapes are counted, a turn of a sticker that the exporter has not
seen is not made, and the engine has the last word.

All shapes up to ``depth`` turns are kept, and two ways to the same shape one turn further are a loop too: every loop of up to
2 depth + 2 turns is found, but for products of shorter ones. ``choose`` says which are kept.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numba import njit, prange

from deeprubik.algebra.schreier import Chain, members
from deeprubik.io.engine import read_header


def load(folder: Path) -> tuple[dict, dict[str, np.ndarray]]:
    header, types = read_header(folder), {"i32": np.int32, "f64": np.float64, "u8": np.uint8}
    return header, {k: np.fromfile(folder / a["file"], types[a["dtype"]]).reshape(a["shape"])
                    for k, a in header["arrays"].items()}


def tracks(images: np.ndarray, parent: np.ndarray, move: np.ndarray, home: np.ndarray) -> np.ndarray:
    """Where every sticker is in every shape."""
    pos, depth = np.empty((len(parent), len(home)), np.int32), np.zeros(len(parent), np.int32)
    pos[0] = home
    for i in range(1, len(parent)):
        depth[i] = depth[parent[i]] + 1
    for d in range(1, depth.max() + 1):
        i = np.flatnonzero(depth == d)
        pos[i] = images[move[i][:, None], pos[parent[i]]]
    return pos


def fit(header: dict, a: dict[str, np.ndarray], log) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(M, N) places that block a turn, (M, N) places of which it needs one taken, (M,) turns that need one."""
    images, ptr = a["images"], a["edge_ptr"].astype(np.int64)
    m_count, n = images.shape
    pos = tracks(images, a["parent"], a["parent_move"], np.asarray(header["home"]["positions"]))
    source = np.repeat(np.arange(len(pos)), np.diff(ptr))
    s = int(source[a["edge_kind"] == 0].max())                       # shapes expanded; the last one perhaps in part
    known = np.zeros((m_count, n), bool)
    for m in range(m_count):
        known[m, np.unique(pos[source[a["edge_move"] == m]])] = True
    taken = np.zeros((s, n), bool)
    taken[np.arange(s)[:, None], pos[:s]] = True
    legal, e = np.zeros((s, m_count), bool), source < s
    legal[source[e], a["edge_move"][e]] = True
    blocks, needs, needy, slips = ~known, np.zeros((m_count, n), bool), np.zeros(m_count, bool), 0
    for m in range(m_count):
        free = ~taken[:, blocks[m]].any(axis=1)
        if (wrong := free & ~legal[:, m]).any():
            lines = ~taken[wrong].any(axis=0)
            both = free & taken[:, lines].any(axis=1)
            if (both != legal[:, m]).sum() < wrong.sum():
                needs[m], needy[m], free = lines, True, both
        slips += int((free != legal[:, m]).sum())
    log(f"{s:,} shapes expanded by the exporter; the rule read off them slips {slips} times in {s * m_count:,}; "
        f"{int(needy.sum())} of {m_count} turns need cuts to line up")
    return blocks, needs, needy


def _bits(table: np.ndarray) -> np.ndarray:
    """(M, N) of booleans -> (N, words) with a bit per move."""
    out = np.zeros((table.shape[1], (table.shape[0] + 63) // 64), np.uint64)
    for m, row in enumerate(table):
        out[row, m // 64] |= np.uint64(1 << (m % 64))
    return out


@njit(parallel=True, cache=True)
def _legal(pos, blocks, needs, needy, back, legal):
    for i in prange(len(pos)):
        for w in range(blocks.shape[1]):
            stop, line = np.uint64(0), np.uint64(0)
            for p in pos[i]:
                stop |= blocks[p, w]
                line |= needs[p, w]
            legal[i, w] = ~stop & (line | ~needy[w])
        if back[i] >= 0:
            legal[i, back[i] // 64] &= ~(np.uint64(1) << np.uint64(back[i] % 64))


@njit(parallel=True, cache=True)
def _children(pos, legal, start, keys, m_count, parent, move, key):
    for i in prange(len(pos)):
        k = start[i]
        for m in range(m_count):
            if (legal[i, m // 64] >> np.uint64(m % 64)) & np.uint64(1):
                x = np.uint64(0)
                for p in pos[i]:
                    x += keys[m, p]
                parent[k], move[k], key[k] = i, m, x
                k += 1


@njit(parallel=True, cache=True)
def _loops(pos_a, move_a, pos_b, move_b, images, mix, n, mark, moved):
    """For pairs (shape, turn) that lead to the same shape: a hash of the loop, and how many stickers it moves."""
    w = pos_a.shape[1]
    for i in prange(len(pos_a)):
        at = np.full(n, -1, np.int32)
        for j in range(w):
            p = pos_b[i, j]
            at[images[move_b[i], p] if move_b[i] >= 0 else p] = j
        x, c = np.uint64(0), 0
        for j in range(w):
            to = at[images[move_a[i], pos_a[i, j]]]
            if to != j:
                x += mix[j, to]
                c += 1
        mark[i], moved[i] = x, c


def choose(batches: Iterable[np.ndarray], moved: np.ndarray, most: int) -> tuple[list[int], float, int]:
    """Which loops to keep, the shortest first: ``most``, half for being short and half for moving few stickers,
    and every one for which the group grew. With the log10 of the group's order, and the last loop for which it grew."""
    chain, gens, grew, x = None, [], [], 0
    for rows in batches:
        left = np.arange(len(rows))
        while len(left := left[~members(chain, rows[left])] if chain else left):
            gens.append(rows[left[0]])
            grew.append(x + int(left[0]))
            chain = Chain(np.asarray(gens, np.int32))
        x += len(rows)
    keep = {*range(min(x, most // 2)), *grew}
    keep |= set(np.argsort(moved, kind="stable")[:max(0, most - len(keep))].tolist())
    return sorted(keep), math.log10(chain.order), grew[-1]


def thin(file: Path, export: Path, most: int, log) -> None:
    """Leave the loops of a loops.json that are worth being moves. What cannot be seen does not count as moved."""
    found, header = json.loads(file.read_text(encoding="utf-8")), read_header(export)
    loops = found["loops"]
    to = np.asarray([x["to"] for x in loops], np.int32)
    unseen = [i for i, c in enumerate(header["colours"]) if c == "hidden"]
    plain = ~np.isin(header["home"]["colours"], unseen)
    moved = ((to != np.arange(to.shape[1])) & plain).sum(axis=1)
    keep, order, last = choose((to[i:i + 20_000] for i in range(0, len(to), 20_000)), moved, most)
    log(f"{len(loops):,} loops generate a group of order 10^{order:.3f}; the last that was new has "
        f"{len(loops[last]['word'])} turns, number {last + 1:,}; {len(keep):,} kept")
    found.update(loops=[loops[i] for i in keep], budget=2 * len(keep), found=len(loops), longest=len(loops[-1]["word"]))
    file.write_text(json.dumps(found), encoding="utf-8")


def search(folder: Path, depth: int, most: int, log, max_children: int = 120_000_000) -> dict:
    """``words`` (tokens) and ``to`` (where the sticker of every home place goes) of the loops, with ``order`` of their group."""
    t0 = time.time()
    header, a = load(folder)
    images = a["images"]
    m_count, n = images.shape
    if n > 65_535:
        raise SystemExit("more places than 16 bits")
    blocks, needs, needy = fit(header, a, log)
    need = np.zeros((m_count + 63) // 64, np.uint64)
    for m in np.flatnonzero(needy):
        need[m // 64] |= np.uint64(1 << (int(m) % 64))
    blocks = np.concatenate([blocks, np.ones((-m_count % 64, n), bool)])          # no turns there
    blocks, needs = _bits(blocks), _bits(needs)
    inverse, tokens = np.asarray([m["inverse"] for m in header["moves"]]), [m["token"] for m in header["moves"]]
    rng = np.random.default_rng(1)
    place = rng.integers(0, 2 ** 64, n, dtype=np.uint64)
    keys = place[images]
    home = np.asarray(header["home"]["positions"]).astype(np.uint16)
    w = len(home)
    mix = rng.integers(0, 2 ** 64, (w, w), dtype=np.uint64)
    pos, parent, move = home[None], np.asarray([-1]), np.asarray([-1])
    known, key_order = np.asarray([place[home].sum()]), np.asarray([0])
    level, levels = np.zeros(1, np.int8), [0]
    best: dict[int, tuple[int, int, int, int, int, int]] = {}         # hash of the loop -> turns, stickers moved, ways there

    def path(i: int, m: int) -> list[int]:
        out = [] if m < 0 else [m]
        while parent[i] >= 0:
            out.append(int(move[i]))
            i = int(parent[i])
        return out[::-1]

    def offer(ia: np.ndarray, ma: np.ndarray, ib: np.ndarray, mb: np.ndarray) -> None:
        for x in range(0, len(ia), 2_000_000):
            s = slice(x, x + 2_000_000)
            mark, moved = np.empty(len(ia[s]), np.uint64), np.empty(len(ia[s]), np.int32)
            _loops(pos[ia[s]], ma[s], pos[ib[s]], mb[s], images, mix, n, mark, moved)
            turns = level[ia[s]].astype(int) + 1 + level[ib[s]] + (mb[s] >= 0)
            order = np.lexsort((turns, mark))
            order = order[np.r_[True, np.diff(mark[order]) != 0] & (moved[order] > 0)]
            for i in order[np.argsort(turns[order], kind="stable")]:
                old = best.get(int(mark[i]))
                if old is None or turns[i] < old[0]:
                    best[int(mark[i])] = (int(turns[i]), int(moved[i]), *(int(x[s][i]) for x in (ia, ma, ib, mb)))

    for d in range(depth + 1):
        first = levels[-1]
        now = pos[first:]
        legal = np.empty((len(now), blocks.shape[1]), np.uint64)
        back = np.where(move[first:] >= 0, inverse[move[first:]], -1)
        _legal(now, blocks, needs, need, back, legal)
        count = np.bitwise_count(legal).sum(axis=1).astype(np.int64)
        if count.sum() > max_children:
            log(f"{int(count.sum()):,} ways to go on after {d} turns, too many: stopped")
            break
        start = np.r_[0, np.cumsum(count)]
        cp, cm, ck = np.empty(start[-1], np.int32), np.empty(start[-1], np.int16), np.empty(start[-1], np.uint64)
        _children(now, legal, start[:-1], keys, m_count, cp, cm, ck)
        cp += first
        at = np.searchsorted(known, ck)
        hit = known[np.minimum(at, len(known) - 1)] == ck
        offer(cp[hit], cm[hit], key_order[at[hit]], np.full(int(hit.sum()), -1, np.int16))
        cp, cm, ck = cp[~hit], cm[~hit], ck[~hit]
        order = np.argsort(ck, kind="stable")
        cp, cm, ck = cp[order], cm[order], ck[order]
        new = np.r_[True, ck[1:] != ck[:-1]] if len(ck) else np.zeros(0, bool)
        one = np.maximum.accumulate(np.where(new, np.arange(len(ck)), 0))
        offer(cp[~new], cm[~new], cp[one[~new]], cm[one[~new]])
        log(f"{time.time() - t0:.0f} s: {d + 1} turns: {int(new.sum()):,} new shapes, "
            f"{len(best):,} loops of up to {2 * d + 2} turns")
        if d == depth or not new.any():
            break
        levels.append(len(pos))
        pos = np.concatenate([pos, images[cm[new][:, None], pos[cp[new]]].astype(np.uint16)])
        parent, move = np.r_[parent, cp[new]], np.r_[move, cm[new]]
        level = np.r_[level, np.full(int(new.sum()), d + 1, np.int8)]
        joined = np.r_[known, ck[new]]
        ids = np.r_[key_order, np.arange(levels[-1], len(pos))]
        order = np.argsort(joined)
        known, key_order = joined[order], ids[order]

    # -- which to keep ------------------------------------------------------------------------------------------------
    found = sorted(best.values())

    def table(rows: list[tuple]) -> np.ndarray:
        out = np.empty((len(rows), w), np.int32)
        for r, (_, _, ia, ma, ib, mb) in enumerate(rows):
            at = np.empty(n, np.int32)
            at[images[mb, pos[ib]] if mb >= 0 else pos[ib]] = np.arange(w)
            out[r] = at[images[ma, pos[ia]]]
        return out

    turns = np.asarray([x[0] for x in found])
    keep, order, last = choose((table(found[x:x + 20_000]) for x in range(0, len(found), 20_000)),
                               np.asarray([x[1] for x in found]), most)
    log(f"{len(found):,} loops generate a group of order 10^{order:.3f}; the last that was new has {turns[last]} turns, "
        f"number {last + 1:,}; {len(keep):,} kept ({time.time() - t0:.0f} s)")
    words = []
    for i in keep:
        _, _, ia, ma, ib, mb = found[i]
        words.append([tokens[m] for m in path(ia, ma)] + [tokens[inverse[m]] for m in reversed(path(ib, mb))])
    return {"words": words, "to": table([found[i] for i in keep]).tolist()}


def main(folder: Path, depth: int, most: int, out: Path) -> None:
    found = search(folder, depth, most, lambda x: print(x, flush=True))
    out.write_text(json.dumps({"loops": [{"word": w, "to": t} for w, t in zip(found["words"], found["to"])]}), encoding="utf-8")
