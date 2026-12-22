// Q* beam search for one ladder rung, in plain JavaScript for the browser (and Node, for tests).
//
// A port of deeprubik/heuristics/qv.py `q_beam_search`. It needs:
//   - the rung's tables, <stem>.rung.json from python -m deeprubik export rung;
//   - an ONNX Runtime session (onnxruntime-web in a browser, onnxruntime-node in tests) on <stem>.int8.onnx or
//     <stem>.onnx: input "states" int32 (N, S), output "qv" float32 (N, 1 + A), column 0 = V, column 1 + a = Q(s, a).
//
// Each step runs the network once on the beam (Q of every action), makes only the best width * rerank children,
// drops duplicates and states seen before, re-ranks them by V (one more network pass) and keeps `width`.
// A state is a Uint8Array of S feature classes.

export class Rung {
  constructor(meta) {
    this.name = meta.rung;
    this.S = meta.n_slots;
    this.C = meta.n_classes;
    this.A = meta.n_actions;
    this.goal = Uint8Array.from(meta.goal);
    this.costs = Float32Array.from(meta.costs);
    this.words = meta.words;
    this.src = Int32Array.from(meta.src.flat());                 // (A, S)
    this.lut = Uint8Array.from(meta.lut.flat(2));                // (A, S, C)
    this.minCost = Math.min(...this.costs);
  }

  // child[s] = lut[a][s][parent[src[a][s]]], written into out at offset o
  step(parent, po, a, out, o) {
    const S = this.S, C = this.C, src = this.src, lut = this.lut;
    const base = a * S;
    for (let s = 0; s < S; s++) out[o + s] = lut[(base + s) * C + parent[po + src[base + s]]];
  }

  isGoal(states, o) {
    const S = this.S, goal = this.goal;
    for (let s = 0; s < S; s++) if (states[o + s] !== goal[s]) return false;
    return true;
  }

  apply(state, actions) {
    let cur = Uint8Array.from(state);
    const next = new Uint8Array(this.S);
    for (const a of actions) { this.step(cur, 0, a, next, 0); cur.set(next); }
    return cur;
  }
}

// a string key per state (fine for a few thousand states per step)
function key(states, o, S) {
  let k = "";
  for (let s = 0; s < S; s++) k += String.fromCharCode(48 + states[o + s]);
  return k;
}

// indices of the k smallest values of f (Float32Array), in increasing order of f; Infinity never chosen
function smallestK(f, k) {
  const n = f.length;
  const idx = [];
  for (let i = 0; i < n; i++) if (f[i] !== Infinity) idx.push(i);
  if (idx.length <= k) return idx.sort((a, b) => f[a] - f[b]);
  // quickselect on a copy of the values to find the k-th smallest
  const vals = Float32Array.from(idx, (i) => f[i]);
  let lo = 0, hi = vals.length - 1;
  const target = k - 1;
  while (lo < hi) {
    const pivot = vals[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (vals[i] < pivot) i++;
      while (vals[j] > pivot) j--;
      if (i <= j) { const t = vals[i]; vals[i] = vals[j]; vals[j] = t; i++; j--; }
    }
    if (target <= j) hi = j; else if (target >= i) lo = i; else break;
  }
  const thr = vals[target];
  const below = idx.filter((i) => f[i] < thr);
  const at = idx.filter((i) => f[i] === thr).slice(0, k - below.length);
  return below.concat(at).sort((a, b) => f[a] - f[b]);
}

// network rows per ONNX Runtime call. The input layer gathers one vector per slot before summing them, so a call
// holds rows * S * 512 floats at once (and the runtime keeps memory for its largest call): 2,048 rows of 24 slots
// is ~100 MB. Unchunked, a rerank-16 search sent ~16k rows at once (0.8 GB) and a rerank-64 one 65k (several GB).
export const NET_CHUNK = 2048;

// network outputs for n states: Float32Array (n * (1 + A))
async function runNet(ort, session, states, n, S) {
  let out = null, C = 0;
  for (let s0 = 0; s0 < n; s0 += NET_CHUNK) {
    const m = Math.min(NET_CHUNK, n - s0);
    const x = new Int32Array(m * S);
    for (let i = 0; i < m * S; i++) x[i] = states[s0 * S + i];
    const r = (await session.run({ states: new ort.Tensor("int32", x, [m, S]) })).qv.data;
    if (!out) { C = r.length / m; out = new Float32Array(n * C); }
    out.set(r, s0 * C);
  }
  return out ?? new Float32Array(0);
}

/**
 * Search from `start` (Uint8Array of S classes) to the rung's goal.
 * Returns { actions, cost, valued, steps } or null when the beam runs out; throws "timeout" past `deadline`
 * (a performance.now() / Date.now() value, same clock as `now`) with no solution found.
 */
export async function qSearch(ort, session, rung, start, opts = {}) {
  const width = opts.width ?? 1024, rerank = opts.rerank ?? 4, weight = opts.weight ?? 0.3;
  const maxSteps = opts.maxSteps ?? 200, deadline = opts.deadline ?? Infinity, now = opts.now ?? (() => Date.now());
  const { S, A, costs } = rung;
  if (rung.isGoal(start, 0)) return { actions: [], cost: 0, valued: 0, steps: 0 };
  let beam = Uint8Array.from(start), g = new Float32Array([0]), b = 1;
  const visited = new Set([key(beam, 0, S)]);
  const parents = [], acts = [];
  let bestCost = Infinity, bestPath = null, valued = 0;
  for (let step = 0; step < maxSteps; step++) {
    if (now() > deadline) { if (bestPath) break; throw new Error("timeout"); }
    const out = await runNet(ort, session, beam, b, S);
    valued += b;
    const f = new Float32Array(b * A);
    for (let i = 0; i < b; i++) {
      for (let a = 0; a < A; a++) {
        const kg = g[i] + costs[a];
        if (kg >= bestCost) { f[i * A + a] = Infinity; continue; }
        const q = Math.max(out[i * (A + 1) + 1 + a], costs[a]);
        f[i * A + a] = weight * kg + Math.max(q - costs[a], 0);
      }
    }
    const sel = smallestK(f, width * Math.max(1, rerank) + (width >> 2));
    if (sel.length === 0) break;
    // make the chosen children, drop goal states (recorded), duplicates (keep the cheapest) and visited states
    const kids = new Uint8Array(sel.length * S);
    const kg = [], kp = [], ka = [], kf = [];
    const seen = new Map();
    let m = 0;
    for (const j of sel) {
      const p = Math.floor(j / A), a = j - p * A;
      rung.step(beam, p * S, a, kids, m * S);
      const c = g[p] + costs[a];
      if (rung.isGoal(kids, m * S)) {
        if (c < bestCost) { bestCost = c; bestPath = [step, p, a]; }
        continue;
      }
      const k = key(kids, m * S, S);
      if (visited.has(k)) continue;
      const prev = seen.get(k);
      if (prev !== undefined) {
        if (c < kg[prev]) { kg[prev] = c; kp[prev] = p; ka[prev] = a; kf[prev] = f[j]; }
        continue;
      }
      seen.set(k, m);
      kg.push(c); kp.push(p); ka.push(a); kf.push(f[j]);
      m++;
    }
    if (m === 0) break;
    let score = Float32Array.from(kf);
    if (rerank > 1 && m > width) {
      const vout = await runNet(ort, session, kids.subarray(0, m * S), m, S);
      valued += m;
      for (let i = 0; i < m; i++) {
        let v = Math.max(vout[i * (A + 1)], 0);
        score[i] = weight * kg[i] + v;
      }
    }
    const keep = m > width ? smallestK(score, width) : [...Array(m).keys()];
    b = keep.length;
    const nb = new Uint8Array(b * S), ng = new Float32Array(b), np = new Int32Array(b), na = new Int32Array(b);
    keep.forEach((i, r) => {
      nb.set(kids.subarray(i * S, i * S + S), r * S);
      ng[r] = kg[i]; np[r] = kp[i]; na[r] = ka[i];
      visited.add(key(kids, i * S, S));
    });
    beam = nb; g = ng; parents.push(np); acts.push(na);
    let gmin = Infinity;
    for (let i = 0; i < b; i++) gmin = Math.min(gmin, g[i]);
    if (bestPath && gmin + rung.minCost >= bestCost) break;
  }
  if (!bestPath) return null;
  let [step, idx, action] = bestPath;
  const path = [action];
  for (let t = step - 1; t >= 0; t--) { path.push(acts[t][idx]); idx = parents[t][idx]; }
  path.reverse();
  return { actions: path, cost: bestCost, valued, steps: path.length };
}

/**
 * A rung as the browser solves it: qSearch at `width`/`rerank`, and when the solution costs more than
 * `recheck` times the network's V(start), once more with a 4x longer shortlist (rerank), keeping the cheaper.
 * The rung's V underestimates (Maltese: the median cost is ~2.2-2.7x V), so `recheck` 3 fires on the worst ~20%.
 * Returns qSearch's result plus { v0, rechecked }.
 */
export async function solveRung(ort, session, rung, start, opts = {}) {
  const recheck = opts.recheck ?? null, rerank = opts.rerank ?? 4;
  const first = await qSearch(ort, session, rung, start, opts);
  if (!first || recheck == null || first.cost === 0) return first && { ...first, rechecked: false };
  const out = await runNet(ort, session, Uint8Array.from(start), 1, rung.S);
  const v0 = Math.max(out[0], 0);
  if (first.cost <= recheck * v0) return { ...first, v0, rechecked: false };
  let again = null;
  try { again = await qSearch(ort, session, rung, start, { ...opts, rerank: 4 * rerank }); } catch (e) { again = null; }
  const best = again && again.cost < first.cost ? again : first;
  return { ...best, valued: first.valued + (again ? again.valued : 0), v0, rechecked: true };
}
