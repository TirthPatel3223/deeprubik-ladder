// The Curvy Copter Plus legality oracle for the browser: which turn each of the 36 move tokens makes in a state
// (or -1 where it is blocked), and the state after a turn. Same answers as deeprubik/puzzles/curvy/oracle.py, computed
// sparsely (a state occupies 68 of 696 poses) instead of by dense matrix products. Tables come from
// python -m deeprubik export oracle: curvy_oracle.json (header) and curvy_oracle.bin (large tables).
//
// A state is an Int16Array of n_pieces pose ids (piece i is at pose state[i]).

const BIG = 1 << 20;

function view(buf, blob) {
  const T = { int32: Int32Array, uint32: Uint32Array, int16: Int16Array }[blob.dtype];
  if (!T) throw new Error(`unknown dtype ${blob.dtype}`);
  return new T(buf.buffer, buf.byteOffset + blob.offset, blob.length);
}

export class CurvyOracle {
  constructor(header, bin) {
    if (header.format !== "curvy-oracle/1") throw new Error(`unknown format ${header.format}`);
    const buf = bin instanceof Uint8Array ? bin : new Uint8Array(bin);
    // the typed views need aligned offsets: copy to a fresh buffer (offsets in the file are 8-byte aligned)
    const own = new Uint8Array(buf.length);
    own.set(buf);
    Object.assign(this, {
      X: header.n_poses, P: header.n_pieces, T: header.n_turns, NAX: header.NAX, NTOK: header.NTOK,
      TA: header.TA, U: header.U, D: header.D, W: header.words,
    });
    const { NAX, TA, U, D, X } = this;
    this.unlockPtr = view(own, header.blobs.unlock_ptr);
    this.unlockCol = view(own, header.blobs.unlock_col);
    this.bits = view(own, header.blobs.collide_bits);
    this.dest = view(own, header.blobs.dest);
    this.turnOf = Int32Array.from(header.turn_of.flat());           // (NAX, TA)
    this.rank = Int32Array.from(header.rank.flat(2));               // (NAX, 2, TA)
    this.half = Int32Array.from(header.half);
    this.colTurn = Int32Array.from(header.col_turn.flat());         // (NAX, U)
    this.deep = Int32Array.from(header.deep_idx.flat());            // (NAX, D), X: none
    this.homePose = Uint8Array.from(header.home_pose);
    this.homePieces = Int16Array.from(header.home_pieces);
    this.turnInverse = Int32Array.from(header.turn_inverse);
    // scratch
    this.occ = new Uint32Array(this.W);
    this.cnt = new Uint8Array(NAX * 4 * U);
    this.unlTurn = new Uint8Array(NAX * TA);
    if (this.deep.length !== NAX * D || this.rank.length !== NAX * 2 * TA || X <= 0) throw new Error("bad header");
  }

  isHomeShape(state) {
    for (let i = 0; i < this.P; i++) if (!this.homePose[state[i]]) return false;
    return true;
  }

  // the state after turn ``turn`` (-1: no move); a piece that does not turn keeps its pose
  apply(state, turn, out = new Int16Array(this.P)) {
    if (turn < 0) { out.set(state); return out; }
    const T = this.T;
    for (let i = 0; i < this.P; i++) {
      const d = this.dest[state[i] * T + turn];
      if (d < 0) throw new Error("a turn takes a piece to a pose outside the tables");
      out[i] = d;
    }
    return out;
  }

  // does straddler-set column (a, s, tl, d) collide with an occupied pose, for any occupied deep straddler s?
  _hits(a, tl, d) {
    const { D, TA, W, X, occ, bits, deep } = this;
    for (let s = 0; s < D; s++) {
      const p = deep[a * D + s];
      if (p >= X || !((occ[p >>> 5] >>> (p & 31)) & 1)) continue;
      const base = ((((a * D + s) * TA + tl) * 2) + d) * W;
      for (let w = 0; w < W; w++) if (bits[base + w] & occ[w]) return true;
    }
    return false;
  }

  // out (Int16Array NTOK): the turn token a * 3 + j makes, -1 where it is blocked
  resolve(state, out = new Int16Array(this.NTOK)) {
    const { NAX, TA, U, P, occ, cnt, unlTurn, unlockPtr, unlockCol } = this;
    occ.fill(0);
    for (let i = 0; i < P; i++) { const p = state[i]; occ[p >>> 5] |= 1 << (p & 31); }
    cnt.fill(0);
    for (let i = 0; i < P; i++) {
      const p = state[i];
      for (let e = unlockPtr[p]; e < unlockPtr[p + 1]; e++) cnt[unlockCol[e]] = 1;
    }
    unlTurn.fill(0);
    for (let a = 0; a < NAX; a++) {
      const b = a * 4 * U;
      for (let u = 0; u < U; u++) {
        if (cnt[b + u] && !cnt[b + U + u] && (cnt[b + 2 * U + u] || cnt[b + 3 * U + u])) {
          const t = this.colTurn[a * U + u];
          if (t >= 0) unlTurn[a * TA + t] = 1;
        }
      }
    }
    for (let a = 0; a < NAX; a++) {
      for (let d = 0; d < 2; d++) {
        let best = BIG, tl = 0;
        for (let t = 0; t < TA; t++) {
          if (!unlTurn[a * TA + t]) continue;
          const r = this.rank[(a * 2 + d) * TA + t];
          if (r < best) { best = r; tl = t; }
        }
        out[a * 3 + d] = best < BIG && !this._hits(a, tl, d) ? this.turnOf[a * TA + tl] : -1;
      }
      const h = this.half[a];
      out[a * 3 + 2] = !this._hits(a, h, 0) || !this._hits(a, h, 1) ? this.turnOf[a * TA + h] : -1;
    }
    return out;
  }
}
