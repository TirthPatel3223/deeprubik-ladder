"""Functions of the package that nothing used any more on 2026-12-21, kept as they were. They are not importable from here:
copy one back into the module named above it."""


# deeprubik/algebra/perm_model.py
def concat_reduce(a: Sequence[int], b: Sequence[int], inverse: np.ndarray) -> Word:
    """Concatenate two reduced words and cancel across the seam."""
    a = list(a)
    i = 0
    while a and i < len(b) and a[-1] == int(inverse[int(b[i])]):
        a.pop()
        i += 1
    return tuple(a) + tuple(int(x) for x in b[i:])


# deeprubik/algebra/perm_model.py
def reduce_word(word: Sequence[int], inverse: np.ndarray, orders: Sequence[int] | None = None) -> Word:
    """Cancel adjacent inverse pairs. With ``orders``, also drop a run of one move that
    reaches the move's order (e.g. eight identical quarter turns of an order-8 face)."""
    out: list[int] = []
    for m in word:
        m = int(m)
        if out and out[-1] == int(inverse[m]):
            out.pop()
            continue
        out.append(m)
        if orders is not None:
            k = orders[m]
            if len(out) >= k and all(x == m for x in out[-k:]):
                del out[-k:]
    return tuple(out)


# deeprubik/ladder/quotient.py
def symmetrise(model: PointModel, words: Sequence[Sequence[int]]) -> list[Word]:
    """Add the inverse of every word, and drop words that act identically (keeping the shortest)."""
    best: dict[bytes, Word] = {}
    for w in words:
        w = tuple(int(m) for m in w)
        for cand in (w, model.invert_word(w)):
            key = model.compile(cand).tobytes()
            if key not in best or len(cand) < len(best[key]):
                best[key] = cand
    ident = model.identity().tobytes()
    best.pop(ident, None)
    return sorted(best.values(), key=lambda w: (len(w), w))


# deeprubik/ladder/subgroup_chain.py
@dataclass
class ChainReport:
    lattice: Lattice
    sizes: dict = field(default_factory=dict)        # vec -> {"labelled", "visible", "bits", "how"}
    chains: list = field(default_factory=list)       # best chains, each a list of Step


# deeprubik/puzzles/curvy/oracle.py
def ball_counts(oracle: CurvyOracle, depth: int, batch: int | None = None, log=None) -> dict:
    """Breadth-first search from home with the oracle alone, over states (occupied poses). Returns the new states
    per depth and the new shapes (occupied placements) per depth: the latter must equal the engine's own shape
    search (shapes.gen.ts) wherever the twist never decided a move."""
    X, P = oracle.n_poses, oracle.n_placements
    batch = batch or (16384 if oracle.device.type == "cuda" else 2048)
    wx, wp = (X + 7) // 8, (P + 7) // 8

    def pack(m: torch.Tensor, w: int) -> np.ndarray:
        return np.ascontiguousarray(np.packbits(m.cpu().numpy(), axis=1)).view(np.dtype((np.void, w))).ravel()

    def unpack(keys: np.ndarray) -> torch.Tensor:
        raw = np.frombuffer(keys.tobytes(), dtype=np.uint8).reshape(len(keys), wx)
        return torch.as_tensor(np.unpackbits(raw, axis=1, count=X).astype(bool), device=oracle.device)

    def shapes_of(occ: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((occ.shape[0], P), dtype=torch.bool, device=oracle.device)
        rows, cols = torch.nonzero(occ, as_tuple=True)
        out[rows, oracle.pose_placement[cols]] = True
        return out

    home = oracle.occupancy(oracle.home())
    seen = pack(home, wx)
    seen_shapes = pack(shapes_of(home), wp)
    frontier = seen.copy()
    states, shapes = [1], [1]
    for d in range(1, depth + 1):
        t0 = time.perf_counter()
        found = []
        for a in range(0, len(frontier), batch):
            occ = unpack(frontier[a:a + batch])
            turns = oracle.resolve_occ(occ)
            rows, toks = torch.nonzero(turns >= 0, as_tuple=True)
            kids = oracle.apply_occ(occ[rows], turns[rows, toks])
            found.append(np.unique(pack(kids, wx)))
        cand = np.unique(np.concatenate(found))
        new = cand[~np.isin(cand, seen)]
        seen = np.union1d(seen, new)
        frontier = new
        new_shapes = np.unique(np.concatenate([np.unique(pack(shapes_of(unpack(new[a:a + batch])), wp))
                                               for a in range(0, len(new), batch)] or [seen_shapes[:0]]))
        new_shapes = new_shapes[~np.isin(new_shapes, seen_shapes)]
        seen_shapes = np.union1d(seen_shapes, new_shapes)
        states.append(len(new))
        shapes.append(len(new_shapes))
        if log:
            log(f"  depth {d}: {len(new)} new states, {len(new_shapes)} new shapes ({time.perf_counter() - t0:.1f} s)")
        if not len(new):
            break
    return {"states": states, "shapes": shapes}


# deeprubik/puzzles/maltese_gear/puzzle.py
def cardinality() -> np.ndarray:
    """Number of values each state coordinate can take (for one-hot encoding)."""
    return np.array([6] * md.N_FACE + [6] * md.N_GEAR + [4] * md.N_GEAR, dtype=np.int64)


# deeprubik/sim/partial.py
    def is_legal_word(self, state: np.ndarray, word: Sequence[int]) -> bool:
        try:
            self.apply_word(state, word)
        except IllegalMove:
            return False
        return True


# deeprubik/sim/torch_gather.py
    @torch.no_grad()
    def apply_all(self, states: torch.Tensor) -> torch.Tensor:
        """(N, D) -> (M, N, D): every state under every move."""
        return torch.stack([self.apply(states, m) for m in range(self.num_moves)])
