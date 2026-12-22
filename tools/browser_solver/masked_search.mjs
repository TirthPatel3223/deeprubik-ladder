// Masked Q* beam search for the Curvy Copter Plus shape stage (port of deeprubik/updaters/qv.py masked_q_beam).
//
// One network pass per beam state gives V and every token's Q; blocked tokens (oracle.resolve = -1) are skipped.
// The best width * rerank + width / 4 (state, token) pairs by Q make children; duplicates (an order-free hash of
// the occupied poses, so look-alike pieces in either order are one state) and states seen before are dropped; V
// re-ranks the rest and the best ``width`` stay. Every move costs 1, so the first child at the cube shape wins.
//
// session: an onnxruntime InferenceSession of shape(.int8).onnx (input "states" int32 (N, 68), output "qv"
// (N, 37): V, then Q per token). Returns { moves: turn ids, valued } or null.

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
}

export function makeHasher(nPoses) {
  const r = mulberry32(1234567);
  const h1 = new Uint32Array(nPoses), h2 = new Uint32Array(nPoses);
  for (let i = 0; i < nPoses; i++) { h1[i] = r(); h2[i] = r() & 0x1fffff; }
  return (state) => {
    let a = 0, b = 0;
    for (let i = 0; i < state.length; i++) { a = (a + h1[state[i]]) >>> 0; b = (b + h2[state[i]]) & 0x1fffff; }
    return b * 4294967296 + a;                                     // < 2^53: exact as a number
  };
}

// network rows per ONNX Runtime call: the input layer gathers one 512-vector per piece (68) before summing, and the
// runtime keeps memory for its largest call, so large beams go in chunks (2,048 rows: ~285 MB for that step)
export const NET_CHUNK = 2048;

async function runNet(ort, session, states, P, C) {
  const n = states.length;
  const out = new Float32Array(n * C);
  for (let s0 = 0; s0 < n; s0 += NET_CHUNK) {
    const m = Math.min(NET_CHUNK, n - s0);
    const x = new Int32Array(m * P);
    for (let i = 0; i < m; i++) x.set(states[s0 + i], i * P);
    const r = await session.run({ states: new ort.Tensor("int32", x, [m, P]) });
    out.set(r.qv.data, s0 * C);
  }
  return out;                                                      // Float32Array (n * (1 + NTOK))
}

// indices of the k smallest of vals (any order), by partial sort
function smallestK(vals, idx, k) {
  if (k >= idx.length) return idx;
  let lo = 0, hi = idx.length - 1;
  while (lo < hi) {
    const piv = vals[idx[(lo + hi) >>> 1]];
    let i = lo, j = hi;
    while (i <= j) {
      while (vals[idx[i]] < piv) i++;
      while (vals[idx[j]] > piv) j--;
      if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j--; }
    }
    if (k - 1 <= j) hi = j; else if (k - 1 >= i) lo = i; else break;
  }
  return idx.subarray(0, k);
}

export async function maskedSearch(ort, session, oracle, start, opts = {}) {
  const { width = 2000, rerank = 4, maxSteps = 40, deadline = Infinity, now = () => performance.now() } = opts;
  const P = oracle.P, NT = oracle.NTOK, C = 1 + NT;
  const hash = opts.hasher || makeHasher(oracle.X);
  start = Int16Array.from(start);
  if (oracle.isHomeShape(start)) return { moves: [], valued: 0 };
  let beam = [start];
  const visited = new Set([hash(start)]);
  const parents = [], made = [];
  let valued = 0;
  const path = (row, last) => {
    const out = [last];
    for (let s = parents.length - 1; s >= 0; s--) { out.push(made[s][row]); row = parents[s][row]; }
    return out.reverse();
  };
  const tok = new Int16Array(NT);
  for (let step = 0; step < maxSteps; step++) {
    if (now() > deadline) break;
    const n = beam.length;
    const moves = new Int16Array(n * NT);
    for (let i = 0; i < n; i++) moves.set(oracle.resolve(beam[i], tok), i * NT);
    const qv = await runNet(ort, session, beam, P, C);
    valued += n;
    // candidates (state, token) by Q - 1 (the step cost is the same for all of them)
    const f = new Float32Array(n * NT).fill(Infinity);
    let finite = 0;
    for (let i = 0; i < n; i++) {
      for (let t = 0; t < NT; t++) {
        if (moves[i * NT + t] < 0) continue;
        f[i * NT + t] = Math.max(qv[i * C + 1 + t], 1) - 1;
        finite++;
      }
    }
    const k = Math.min(finite, width * Math.max(1, rerank) + (width >>> 2));
    if (k === 0) break;
    let idx = new Int32Array(finite);
    for (let j = 0, c = 0; j < f.length; j++) if (f[j] !== Infinity) idx[c++] = j;
    idx = Int32Array.from(smallestK(f, idx, k)).sort((a, b) => f[a] - f[b] || a - b);
    const kids = [], rows = [], mv = [], fk = [];
    const seen = new Set();
    for (const j of idx) {
      const row = (j / NT) | 0, turn = moves[j];
      const child = oracle.apply(beam[row], turn);
      if (oracle.isHomeShape(child)) return { moves: path(row, turn), valued };
      const h = hash(child);
      if (visited.has(h) || seen.has(h)) continue;
      seen.add(h);
      kids.push(child); rows.push(row); mv.push(turn); fk.push(f[j]);
    }
    if (kids.length === 0) break;
    let keep;
    if (rerank > 1 && kids.length > width) {
      const out = await runNet(ort, session, kids, P, C);
      valued += kids.length;
      const v = new Float32Array(kids.length);
      for (let i = 0; i < kids.length; i++) v[i] = Math.max(out[i * C], 0);
      keep = Int32Array.from(smallestK(v, Int32Array.from(kids.keys()), width));
    } else if (kids.length > width) {
      keep = Int32Array.from(smallestK(Float32Array.from(fk), Int32Array.from(kids.keys()), width));
    } else {
      keep = Int32Array.from(kids.keys());
    }
    beam = Array.from(keep, (i) => kids[i]);
    parents.push(Int32Array.from(keep, (i) => rows[i]));
    made.push(Int32Array.from(keep, (i) => mv[i]));
    for (const s of beam) visited.add(hash(s));
  }
  return null;
}

// The shape stage as the browser runs it: the search at ``width``; if it fails, again from a few random legal
// restarts (1 to 3 random legal moves first, then the search at the same width), and last at ``wide``. Memory
// stays that of one width-``width`` search except for the last try. Returns { moves, width, restart, valued }.
export async function solveShape(ort, session, oracle, start, opts = {}) {
  const { width = 2000, rerank = 4, restarts = 3, wide = 25000, maxSteps = 40, seed = 1 } = opts;
  const hasher = opts.hasher || makeHasher(oracle.X);
  const rand = mulberry32(seed);
  start = Int16Array.from(start);
  let valued = 0;
  let res = await maskedSearch(ort, session, oracle, start, { width, rerank, maxSteps, hasher });
  if (res) return { ...res, width, restart: 0 };
  const tok = new Int16Array(oracle.NTOK);
  for (let r = 1; r <= restarts; r++) {
    let s = start;
    const pre = [];
    const len = 1 + (rand() % 3);
    for (let i = 0; i < len; i++) {
      const legal = Array.from(oracle.resolve(s, tok)).filter((t) => t >= 0);
      if (!legal.length) break;
      const m = legal[rand() % legal.length];
      pre.push(m);
      s = oracle.apply(s, m);
    }
    res = await maskedSearch(ort, session, oracle, s, { width, rerank, maxSteps, hasher });
    if (res) return { moves: pre.concat(res.moves), valued: valued + res.valued, width, restart: r };
  }
  res = await maskedSearch(ort, session, oracle, start, { width: wide, rerank, maxSteps, hasher });
  return res ? { ...res, width: wide, restart: -1 } : null;
}
