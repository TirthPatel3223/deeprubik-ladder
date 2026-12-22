"""The MF8 Skewby Copter Plus reduced to its home-shape puzzle, without a shape graph.

The same reduction as the Curvy Copter Plus (``deeprubik/puzzles/curvy/plus_home.py``, docs/bandaged.md section 2): the loops
at the home shape (words that leave the cube shape and come back to it) are legal from every cube-shape state
of the same twists, so they are total permutations of the cube shape's sticker positions and form a group. They come
from a *ball* of shapes, found by a breadth-first search with the batched oracle (``deeprubik/puzzles/skewby/oracle.py``); every
edge of the ball outside the search tree gives a loop ``path(u) · m · path(v)^-1``, played from home with every move
checked. The loops are sifted through a stabiliser chain, and the kept ones generate the group of every loop of the
ball. That this is the whole vertex group is tested (a deeper ball must add nothing), not proven.

The home puzzle is an ordinary ``GatherPuzzle`` on the 168 sticker positions of the cube shape (colours are the six
faces): the plain moves (single turns that keep the cube shape), the generators, and the cheapest further loops up to
``budget`` moves, each with its inverse and costing its word's length.

Nothing here is written by hand: the oracle supplies legality, and the loops, the moves and the group are found.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from deeprubik.algebra.groupoid import group_order
from deeprubik.puzzles.curvy.plus_home import _pack, sift, tree_path
from deeprubik.puzzles.skewby.oracle import SkewbyOracle, load_facts
from deeprubik.sim.gather import GatherPuzzle
from deeprubik.utils.paths import ROOT  # noqa: E402

OUT = ROOT / "data" / "partial" / "skewby_copter_plus"
FACES = ("U", "D", "F", "B", "R", "L")
FACE_NORMAL = {"U": (0, 1, 0), "D": (0, -1, 0), "F": (0, 0, 1), "B": (0, 0, -1), "R": (1, 0, 0), "L": (-1, 0, 0)}
VERSION = 1


class Stickers:
    """Where each piece's stickers are at the cube shape: position = (placement, cube face)."""

    def __init__(self, oracle: SkewbyOracle) -> None:
        h = oracle.facts.header
        rot = np.asarray([p["rotation"] for p in h["poses"]], dtype=np.float64).reshape(-1, 3, 3)   # (X, 3, 3)
        normals = np.asarray([FACE_NORMAL[f] for f in FACES], dtype=np.float64)
        n_st = max(len(k["stickers"]) for k in h["kinds"])
        kind_normals = np.zeros((len(h["kinds"]), n_st, 3))
        self.n_stickers = np.asarray([len(k["stickers"]) for k in h["kinds"]])
        for q, k in enumerate(h["kinds"]):
            for s, f in enumerate(k["stickers"]):
                kind_normals[q, s] = FACE_NORMAL[f]
        kinds = np.asarray([p["kind"] for p in h["poses"]])
        world = np.einsum("xij,xsj->xsi", rot, kind_normals[kinds])                          # (X, S, 3)
        match = np.abs(world[:, :, None, :] - normals[None, None]).max(axis=3) < 1e-6        # (X, S, 6)
        self.face = np.where(match.any(axis=2), match.argmax(axis=2), -1)                    # (X, S)
        self.pose_placement = np.asarray([p["placement"] for p in h["poses"]])
        self.piece_kind = np.asarray([p["kind"] for p in h["pieces"]])
        home = np.asarray([p["home_pose"] for p in h["pieces"]])
        self.home = home
        index: dict[tuple[int, int], int] = {}
        colour = []
        for i, x in enumerate(home):
            for s, c in enumerate(h["pieces"][i]["colours"]):
                f = int(self.face[x, s])
                if f < 0:
                    raise ValueError(f"piece {i}'s sticker {s} is not on a cube face at home")
                index[(int(self.pose_placement[x]), f)] = len(colour)
                colour.append(FACES.index(c))
        self.n = len(colour)
        self.goal = np.asarray(colour, dtype=np.uint8)
        self.pos = np.full((len(h["placements"]), 6), -1, dtype=np.int64)
        for (p, f), k in index.items():
            self.pos[p, f] = k
        self.valid = np.zeros((len(home), n_st), dtype=bool)
        for i in range(len(home)):
            self.valid[i, :self.n_stickers[self.piece_kind[i]]] = True
        self.home_pos = self.positions(home[None])[0]
        col = np.zeros((len(home), n_st), dtype=np.uint8)
        for i, p in enumerate(h["pieces"]):
            col[i, :len(p["colours"])] = [FACES.index(c) for c in p["colours"]]
        self.colour = col

    def positions(self, pieces: np.ndarray) -> np.ndarray:
        """(B, n_pieces) poses at the cube shape -> (B, n_pieces, S) sticker positions (-1: no sticker)."""
        pieces = np.asarray(pieces)
        pl = self.pose_placement[pieces]
        f = self.face[pieces]
        out = self.pos[pl[:, :, None], np.maximum(f, 0)]
        bad = self.valid[None] & ((f < 0) | (out < 0))
        if bad.any():
            raise ValueError("a state is not at the cube shape")
        return np.where(self.valid[None], out, -1)

    def colours(self, pieces: np.ndarray) -> np.ndarray:
        pos = self.positions(pieces)
        out = np.zeros((pos.shape[0], self.n), dtype=np.uint8)
        b, i, s = np.nonzero(pos >= 0)
        out[b, pos[b, i, s]] = self.colour[i, s]
        return out

    def permutation(self, pieces: np.ndarray) -> np.ndarray:
        """(B, n_pieces) poses reached from home at the cube shape -> (B, n) p with p[source] = destination."""
        pos = self.positions(pieces)
        out = np.full((pos.shape[0], self.n), -1, dtype=np.int32)
        b, i, s = np.nonzero(pos >= 0)
        out[b, self.home_pos[i, s]] = pos[b, i, s]
        return out


def search_ball(oracle: SkewbyOracle, depth: int, log: Callable[[str], None] | None = None, batch: int = 4096,
                close: bool = True) -> dict:
    """Breadth-first search over shapes (occupied placements) to ``depth`` moves, with one state per shape and the
    tree. Returns the states, parent shape and move, depth, and every edge (u, move, v) inside the ball. With ``close``
    the last layer is expanded too, keeping the edges that lead back into the ball (loops of up to 2 depth + 1 moves)."""
    dev = oracle.device
    home = oracle.home().cpu().numpy().astype(np.int16)
    states = [home]
    keys_sorted = _pack(oracle.shape(oracle.home()).cpu().numpy())
    key_ids = np.zeros(1, dtype=np.int64)
    parent, pmove, dep = [np.array([-1])], [np.array([-1])], [np.array([0])]
    eu, em, ekey = [], [], []
    frontier = np.array([0])
    n = 1
    all_states = home
    for d in range(1, depth + 1 + int(close)):
        grow = d <= depth
        t0 = time.time()
        new_keys, new_states, new_parent, new_move = [], [], [], []
        for a in range(0, len(frontier), batch):
            ids = frontier[a:a + batch]
            s = torch.as_tensor(all_states[ids], device=dev).long()
            turns, kids = oracle.expand(s)
            rows, toks = torch.nonzero(turns >= 0, as_tuple=True)
            mv = turns[rows, toks]
            kid = kids[rows, toks]
            k = _pack(oracle.shape(kid).cpu().numpy())
            eu.append(ids[rows.cpu().numpy()])
            em.append(mv.cpu().numpy())
            ekey.append(k)
            if grow:
                new_keys.append(k)
                new_states.append(kid.cpu().numpy().astype(np.int16))
                new_parent.append(ids[rows.cpu().numpy()])
                new_move.append(mv.cpu().numpy())
        if not grow:
            if log:
                log(f"  closing layer: edges of the last {len(frontier):,} shapes back into the ball ({time.time() - t0:.1f} s)")
            break
        k = np.concatenate(new_keys)
        st = np.concatenate(new_states)
        par = np.concatenate(new_parent)
        mvs = np.concatenate(new_move)
        uniq, first = np.unique(k, return_index=True)
        fresh = ~np.isin(uniq, keys_sorted)
        idx = first[fresh]
        ids_new = n + np.arange(len(idx))
        states.append(st[idx])
        parent.append(par[idx])
        pmove.append(mvs[idx])
        dep.append(np.full(len(idx), d))
        merged = np.concatenate([keys_sorted, uniq[fresh]])
        merged_ids = np.concatenate([key_ids, ids_new])
        order = np.argsort(merged, kind="stable")
        keys_sorted, key_ids = merged[order], merged_ids[order]
        frontier = ids_new
        n += len(idx)
        all_states = np.concatenate(states)
        if log:
            log(f"  ball depth {d}: {len(idx):,} new shapes, {n:,} in all ({time.time() - t0:.1f} s)")
    eu, em, ekey = np.concatenate(eu), np.concatenate(em), np.concatenate(ekey)
    pos = np.minimum(np.searchsorted(keys_sorted, ekey), len(keys_sorted) - 1)
    inside = keys_sorted[pos] == ekey
    ev = np.where(inside, key_ids[pos], -1)
    keep = ev >= 0
    return {"states": all_states, "parent": np.concatenate(parent), "move": np.concatenate(pmove),
            "depth": np.concatenate(dep), "edges": (eu[keep], em[keep], ev[keep]), "shapes": n}


def replay(oracle: SkewbyOracle, start: torch.Tensor, words: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Play each word from its start state (batched, steps in lockstep), every move checked: the move must be what
    some token resolves to, and must stay inside the tables. Returns the final states and which words were legal."""
    s = start.clone()
    ok = torch.ones(s.shape[0], dtype=torch.bool, device=s.device)
    L = max((len(w) for w in words), default=0)
    pad_np = np.full((len(words), L), -1, dtype=np.int64)
    for i, w in enumerate(words):
        pad_np[i, :len(w)] = w
    pad = torch.as_tensor(pad_np, device=s.device)
    for t in range(L):
        mv = pad[:, t]
        act = torch.nonzero((mv >= 0) & ok).flatten()
        if not act.numel():
            continue
        legal = (oracle.resolve(s[act]) == mv[act, None]).any(dim=1)
        nxt, known = oracle.try_apply(s[act], mv[act])
        good = legal & known
        ok[act[~good]] = False
        go = act[good]
        s[go] = nxt[good]
    return s, ok


def loops_of_ball(oracle: SkewbyOracle, ball: dict, stickers: Stickers, log=None, batch: int = 16384) -> dict:
    """Every non-tree edge's loop, checked legal from home; its sticker permutation and cost."""
    u, m, v = ball["edges"]
    tree = (ball["parent"][v] == u) & (ball["move"][v] == m)
    u, m, v = u[~tree], m[~tree], v[~tree]
    paths: dict[int, list[int]] = {}

    def path(x: int) -> list[int]:
        if x not in paths:
            paths[x] = tree_path(ball, x)
        return paths[x]

    inv = oracle.turn_inverse.cpu().numpy()
    perms, costs, words, illegal = [], [], [], 0
    dev = oracle.device
    for a in range(0, len(u), batch):
        uu, mm, vv = u[a:a + batch], m[a:a + batch], v[a:a + batch]
        start = torch.as_tensor(ball["states"][uu], device=dev).long()
        start, known = oracle.try_apply(start, torch.as_tensor(mm, device=dev))
        back = [[int(inv[x]) for x in reversed(path(int(y)))] for y in vv]
        end, ok = replay(oracle, start, back)
        good = (ok & known & oracle.is_home_shape(end)).cpu().numpy()
        illegal += int((~good).sum())
        if good.any():
            perms.append(stickers.permutation(end[torch.as_tensor(good, device=dev)].cpu().numpy()))
            for k in np.flatnonzero(good):
                w = path(int(uu[k])) + [int(mm[k])] + back[k]
                words.append(w)
                costs.append(len(w))
    perms_a = np.concatenate(perms) if perms else np.zeros((0, stickers.n), dtype=np.int32)
    if log:
        log(f"  loops: {len(u):,} non-tree edges, {illegal:,} blocked somewhere on the way back, "
            f"{len(words):,} legal loops")
    return {"perms": perms_a, "costs": np.asarray(costs), "words": words}


def total_on_cube_shapes(oracle: SkewbyOracle, words: list[list[int]], states: int = 4096, rounds: int = 40,
                         seed: int = 0) -> np.ndarray:
    """Replay every word from many cube-shape states (random words of the set applied from home, round after round, so
    twists and arrangements spread). Returns, per word, how many times it was blocked."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s = oracle.home(states)
    blocked = np.zeros(len(words), dtype=np.int64)
    for _ in range(rounds):
        pick = torch.randint(0, len(words), (states,), generator=gen).numpy()
        end, ok = replay(oracle, s, [words[i] for i in pick])
        np.add.at(blocked, pick[~ok.cpu().numpy()], 1)
        s = torch.where(ok[:, None], end, s)
        if not bool(oracle.is_home_shape(s).all()):
            raise RuntimeError("a loop left the cube shape")
    for i, w in enumerate(words):
        _, ok = replay(oracle, s, [w] * states)
        blocked[i] += int((~ok).sum())
    return blocked


def build(depth: int = 4, budget: int = 48, log: Callable[[str], None] | None = None, device: str | None = None,
          axes_off: tuple[str, ...] = (), out: Path | None = None) -> dict:
    say = log or (lambda m: print(m, flush=True))
    t0 = time.time()
    oracle = SkewbyOracle(load_facts(), device).restrict(axes_off)
    stickers = Stickers(oracle)
    say(f"Skewby Copter Plus home puzzle: {stickers.n} sticker positions; ball of depth {depth}")
    ball = search_ball(oracle, depth, log=say)
    loops = loops_of_ball(oracle, ball, stickers, log=say)
    group = sift(loops, stickers.n, log=say)
    say(f"  {len(loops['words']):,} loops sifted: {len(group['generators'])} generators of a group of order {group['order']:,}")
    d = stickers.n
    identity = np.arange(d, dtype=np.int32).tobytes()
    inv_turn = oracle.turn_inverse.cpu().numpy()
    chosen: dict[bytes, tuple[np.ndarray, tuple[int, ...], int]] = {}

    def add(perm: np.ndarray, word: tuple[int, ...]) -> None:
        inv_word = tuple(int(inv_turn[x]) for x in reversed(word))
        for p, w in ((perm, word), (np.argsort(perm).astype(np.int32), inv_word)):
            key = p.tobytes()
            if key == identity:
                return
            old = chosen.get(key)
            if old is None or (len(w), w) < (old[2], old[1]):
                chosen[key] = (p, w, len(w))

    P, W = group["perms"], group["words"]
    for i in group["cheapest"]:
        if len(W[i]) == 1:
            add(P[i], tuple(W[i]))
    for i in group["generators"]:
        add(P[i], tuple(W[i]))
    for i in group["cheapest"]:
        if len(chosen) >= budget:
            break
        add(P[i], tuple(W[i]))
    items = sorted(chosen.values(), key=lambda t: (t[2], t[1]))
    blocked = total_on_cube_shapes(oracle, [list(w) for _, w, _ in items])
    say(f"  totality: {len(items)} candidate moves replayed from 4,096 cube-shape states; blocked counts {blocked.tolist()}")
    total = [it for it, b in zip(items, blocked) if b == 0]
    keys = {p.tobytes() for p, _, _ in total}
    total = [it for it in total if np.argsort(it[0]).astype(np.int32).tobytes() in keys]
    order_total = group_order([p for p, _, _ in total], d)
    say(f"  {len(total)} moves are legal from every cube-shape state tried; they generate order {order_total:,} "
        f"(all loops: {group['order']:,})")
    if order_total != group["order"]:
        raise RuntimeError("the moves that survived the totality test generate a smaller group: add loops")
    perms = [p for p, _, _ in total]
    words = [w for _, w, _ in total]
    costs = np.array([c for _, _, c in total], dtype=np.int64)
    index = {p.tobytes(): i for i, p in enumerate(perms)}
    inverse = np.array([index[np.argsort(p).astype(np.int32).tobytes()] for p in perms], dtype=np.intp)
    names, k = [], 0
    for w in words:
        if len(w) == 1:
            names.append(oracle.turn_names[w[0]])
        else:
            k += 1
            names.append(f"J{k}")
    idx = np.stack([np.argsort(p) for p in perms]).astype(np.intp)
    report = {"version": VERSION, "depth": depth, "shapes_in_ball": int(ball["shapes"]), "loops": len(loops["words"]),
              "generators": len(group["generators"]), "group_order": str(group["order"]),
              "home_moves": len(perms), "plain_moves": int(sum(len(w) == 1 for w in words)),
              "loop_cost_max": int(costs.max()), "blocked_candidates": int((blocked > 0).sum()),
              "axes_off": list(axes_off), "seconds": round(time.time() - t0, 1)}
    out = Path(out or OUT)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "home_puzzle.npz", idx=idx, goal=stickers.goal, inverse=inverse, cost=costs,
             word_ptr=np.concatenate([[0], np.cumsum([len(w) for w in words])]).astype(np.int64),
             word_moves=np.concatenate([np.asarray(w, dtype=np.int64) for w in words]),
             meta=np.array(json.dumps({"names": names, "report": report,
                                       "facts_signature": oracle.facts.header["arrays"]["apply"]["sha256"]})))
    say(f"home puzzle written: {json.dumps(report)}")
    return report


def load_home_puzzle(path: str | Path = OUT / "home_puzzle.npz") -> tuple[GatherPuzzle, list[tuple[int, ...]], dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; build it with: python -m puzzles.skewby.home")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data["meta"]))
    idx = data["idx"].astype(np.intp)
    home = GatherPuzzle(name="skewby_copter_plus_home", move_names=tuple(meta["names"]), idx=idx,
                        add=np.zeros(idx.shape, dtype=np.int16), modulus=np.full(idx.shape[1], 256, dtype=np.int16),
                        goal=data["goal"].astype(np.uint8), inverse=data["inverse"].astype(np.intp), cost=data["cost"])
    ptr, moves = data["word_ptr"], data["word_moves"]
    words = [tuple(int(x) for x in moves[ptr[i]:ptr[i + 1]]) for i in range(len(ptr) - 1)]
    return home, words, meta


def cube_shape_pool(oracle: SkewbyOracle, n: int, rounds: int = 30, seed: int = 0, batch: int = 16384) -> torch.Tensor:
    """``n`` random cube-shape states: home, then ``rounds`` random home-puzzle moves each (their words, every move
    checked): the shape rung's goal set in its spread of twists and arrangements. Needs the home puzzle."""
    _home, words, _ = load_home_puzzle()
    gen = np.random.default_rng(seed)
    out = []
    for a in range(0, n, batch):
        s = oracle.home(min(batch, n - a))
        for _ in range(rounds):
            pick = gen.integers(0, len(words), s.shape[0])
            end, ok = replay(oracle, s, [list(words[i]) for i in pick])
            if not bool(ok.all()) or not bool(oracle.is_home_shape(end).all()):
                raise RuntimeError("a home-puzzle move was blocked or left the cube shape")
            s = end
        out.append(s)
    return torch.cat(out)


if __name__ == "__main__":
    import sys
    build(depth=int(sys.argv[1]) if len(sys.argv) > 1 else 4)
