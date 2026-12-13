/**
 * Measures every cuboid in Cube_Modeling's catalog with its own engine (read-only; nothing in that repo is changed).
 *
 * Per cuboid: pieces, stickers, slices and turn amounts; which moves are legal at home and which keep the home
 * shape; a breadth-first search over SHAPES (the set of occupied boxes; every rule's legality depends on the
 * boxes alone, so this graph is exact); and sticker permutations of loops at the home shape (home -> s -> m -> t
 * -> home along the BFS tree), from which Python computes the home group's order.
 *
 * Run from the Cube_Modeling folder (it supplies vitest and three), then analyse with the pipeline's group code:
 *   cd ../Cube_Modeling
 *   OUT=<out dir> npx vitest run --root <Cube_Solving_Pipeline>/tools/cuboid_measure --globals --testTimeout 7200000
 *   cd ../Cube_Solving_Pipeline && python tools/cuboid_measure/analyse.py <out dir>
 * Options: MAX_SHAPES (20000), MAX_MS per cuboid (30000), LOOPS_FIRST / LOOPS_RES (400 / 400 loops kept),
 * ONLY=id,id. Results of 2026-12-04: data/cuboids/measure_2026-12-04.json; write-up: docs/cuboids.md.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { CUBOID_CATALOG } from 'C:/Users/tirth/OneDrive/Desktop/Projects/Cube_Modeling/src/cuboids/catalog';
import { rotateBox, rotateFace } from 'C:/Users/tirth/OneDrive/Desktop/Projects/Cube_Modeling/src/cuboids/geometry';
import { boxKey, buildCuboidModel } from 'C:/Users/tirth/OneDrive/Desktop/Projects/Cube_Modeling/src/cuboids/model';
import { CuboidState, type TurnAmount } from 'C:/Users/tirth/OneDrive/Desktop/Projects/Cube_Modeling/src/cuboids/state';

const OUT = process.env.OUT ?? './out';
const MAX_SHAPES = Number(process.env.MAX_SHAPES ?? 20000);
const MAX_MS = Number(process.env.MAX_MS ?? 30000);
const LOOPS_FIRST = Number(process.env.LOOPS_FIRST ?? 400);
const LOOPS_RES = Number(process.env.LOOPS_RES ?? 400);
const ONLY = process.env.ONLY ? new Set(process.env.ONLY.split(',')) : null;

interface Mv { token: string; amount: TurnAmount }

function inv(m: Mv): Mv {
  return { token: m.token, amount: (m.amount === 2 ? 2 : -m.amount) as TurnAmount };
}

function shapeKey(st: CuboidState): string {
  return st.boxes.map(boxKey).sort().join('|');
}

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test('measure all cuboids', () => {
  mkdirSync(OUT, { recursive: true });
  const summary: unknown[] = [];
  for (const spec of CUBOID_CATALOG) {
    if (ONLY && !ONLY.has(spec.id)) continue;
    const t0 = performance.now();
    const model = buildCuboidModel(spec);
    const solved = CuboidState.solved(model);
    const cat = solved.catalog;

    // sticker slots of the home shape
    const slotIdx = new Map<string, number>();
    const stickerOf: [number, number][] = [];
    model.pieces.forEach((p, pi) => {
      p.stickers.forEach((s, si) => {
        slotIdx.set(`${boxKey(p.homeBox)}#${s.face}`, stickerOf.length);
        stickerOf.push([pi, si]);
      });
    });
    const perm = (st: CuboidState): number[] | null => {
      const out: number[] = new Array(stickerOf.length);
      for (let j = 0; j < stickerOf.length; j++) {
        const [pi, si] = stickerOf[j];
        const face = rotateFace(st.ori[pi], model.pieces[pi].stickers[si].face);
        const k = slotIdx.get(`${boxKey(st.boxes[pi])}#${face}`);
        if (k === undefined) return null;
        out[j] = k;
      }
      return out;
    };

    // whole-puzzle rotations that map the home slots onto themselves (for the goal-lock check)
    const rotPerms: number[][] = [];
    for (let g = 1; g < 24; g++) {
      const out: number[] = [];
      for (let j = 0; j < stickerOf.length; j++) {
        const [pi, si] = stickerOf[j];
        const p = model.pieces[pi];
        const k = slotIdx.get(`${boxKey(rotateBox(g, p.homeBox))}#${rotateFace(g, p.stickers[si].face)}`);
        if (k === undefined) break;
        out.push(k);
      }
      if (out.length === stickerOf.length) rotPerms.push(out);
    }

    const moves: Mv[] = [];
    for (const s of cat.primary) {
      for (const a of (s.quarterAllowed ? [1, -1, 2] : [2]) as TurnAmount[]) moves.push({ token: s.token, amount: a });
    }
    const homeKey = shapeKey(solved);
    const legalHome: string[] = [];
    const keepHome: string[] = [];
    for (const m of moves) {
      if (!solved.checkMove(m.token, m.amount).ok) continue;
      legalHome.push(`${m.token}${m.amount === 2 ? '2' : m.amount === -1 ? "'" : ''}`);
      const c = solved.clone().apply(m, false);
      if (shapeKey(c) === homeKey) keepHome.push(legalHome[legalHome.length - 1]);
    }

    // BFS over shapes
    const id = new Map<string, number>([[homeKey, 0]]);
    const parent: number[] = [-1];
    const pmove: number[] = [-1];
    const depthOf: number[] = [0];
    const cuboidShape: boolean[] = [true];
    let frontier: { sid: number; st: CuboidState }[] = [{ sid: 0, st: solved.clone() }];
    const depthCounts: number[] = [1];
    let capped = false;
    let edges = 0;
    let legalSum = 0;
    let expanded = 0;
    const loopsFirst: [number, number, number][] = [];
    const loopsRes: [number, number, number][] = [];
    let nonTree = 0;
    const r = rng(2026);
    outer: while (frontier.length > 0) {
      const next: { sid: number; st: CuboidState }[] = [];
      for (const { sid, st } of frontier) {
        if (id.size >= MAX_SHAPES || performance.now() - t0 > MAX_MS) { capped = true; break outer; }
        expanded++;
        for (let mi = 0; mi < moves.length; mi++) {
          const m = moves[mi];
          if (!st.checkMove(m.token, m.amount).ok) continue;
          legalSum++;
          edges++;
          const c = st.clone().apply(m, false);
          const k = shapeKey(c);
          let tid = id.get(k);
          if (tid === undefined) {
            tid = id.size;
            id.set(k, tid);
            parent.push(sid);
            pmove.push(mi);
            depthOf.push(depthOf[sid] + 1);
            cuboidShape.push(c.isCuboidShape());
            next.push({ sid: tid, st: c });
            continue;
          }
          // non-tree edge (includes shape-keeping moves, s == t): a loop at home
          nonTree++;
          const e: [number, number, number] = [sid, mi, tid];
          if (loopsFirst.length < LOOPS_FIRST) loopsFirst.push(e);
          else if (loopsRes.length < LOOPS_RES) loopsRes.push(e);
          else {
            const j = Math.floor(r() * (nonTree - LOOPS_FIRST));
            if (j < LOOPS_RES) loopsRes[j] = e;
          }
        }
      }
      if (next.length > 0) depthCounts.push(next.length);
      frontier = next;
    }

    const pathTo = (sid: number): Mv[] => {
      const p: Mv[] = [];
      while (sid > 0) { p.push(moves[pmove[sid]]); sid = parent[sid]; }
      return p.reverse();
    };
    const loopPerms: number[][] = [];
    const loopCosts: number[] = [];
    let badLoops = 0;
    for (const [s, mi, t] of [...loopsFirst, ...loopsRes]) {
      const st = solved.clone();
      const ps = pathTo(s);
      const pt = pathTo(t);
      try {
        st.applyAll(ps, true);
        st.apply(moves[mi], true);
        for (let i = pt.length - 1; i >= 0; i--) st.apply(inv(pt[i]), true);
      } catch {
        badLoops++;
        continue;
      }
      const pp = perm(st);
      if (pp === null) { badLoops++; continue; }
      loopPerms.push(pp);
      loopCosts.push(ps.length + 1 + pt.length);
    }

    const sizes = new Map<string, number>();
    for (const p of model.pieces) {
      const k = [...p.size].map((v) => v / 2).sort((a, b) => a - b).join('x');
      sizes.set(k, (sizes.get(k) ?? 0) + 1);
    }
    const rec = {
      id: spec.id, name: spec.name, family: spec.family, rule: spec.rule, widths: spec.widths,
      shiftY: spec.shiftY ?? 0, coreHalf: spec.coreHalf ?? null, capFaces: spec.capFaces ?? null,
      splitStyle: spec.splitStyle ?? null, designer: spec.designer,
      pieces: model.pieces.length, stickers: stickerOf.length, pieceSizes: Object.fromEntries(sizes),
      cuts: model.cuts, quarter: model.quarterAllowed,
      slices: cat.primary.map((s) => `${s.token}${s.quarterAllowed ? '' : '(2)'}`),
      nMoves: moves.length, legalHome, keepHome,
      shapes: id.size, capped, depthCounts, cuboidShapes: cuboidShape.filter(Boolean).length,
      maxDepth: depthOf[depthOf.length - 1], edges, meanLegal: legalSum / Math.max(1, expanded), expanded,
      nonTree, loopCosts, badLoops, ms: Math.round(performance.now() - t0),
    };
    writeFileSync(`${OUT}/${spec.id}.json`, JSON.stringify({ ...rec, loopPerms, rotPerms }));
    summary.push(rec);
    console.log(`${spec.id}: ${rec.pieces}p ${rec.stickers}s moves ${rec.nMoves} legal@home ${legalHome.length} keep ${keepHome.length} shapes ${rec.shapes}${capped ? '+' : ''} depth ${rec.maxDepth} loops ${loopPerms.length} bad ${badLoops} ${rec.ms}ms`);
  }
  writeFileSync(`${OUT}/_summary.json`, JSON.stringify(summary, null, 1));
});
