/**
 * Loops of the LanLan Sunflower Cube: words that leave the solved shape and come back to it.
 *
 *   python tools/sunflower_loops/run.py                 (about two minutes; writes loops.json beside the engine export)
 *
 * `loops.gen.ts` of Cube_Modeling tries random pairs of turns on the app's engine, too slow here to meet a loop. But the pieces of
 * the shapes near home stand in few poses (1,184 within five turns), so everything the engine works out per piece (which cuts it
 * straddles, which it is inside of, at which angles it lines up) is looked up in a table per pose. Then every shape within DEPTH
 * turns of the solved one can be listed, one for each 24 that are rotations of each other. Two ways to the same shape are a loop, so
 * these are all loops of up to 2 DEPTH - 1 turns and most of 2 DEPTH, one word per permutation and rotation.
 *
 * A turn is the app's own stop (SunflowerState.stops) that has a stop back. It is told by its angle, not by its place in the list of
 * stops as in the exporter's adapter: the same stop is second in one shape and third in another, and the adapter drops turns for it.
 * In the end every loop, as each of the 24 rotations shows it, is played on the app's own engine; one that does something else
 * stops the program.
 */
import { writeFileSync } from 'node:fs';
import { adapter } from '@cube/tools/export/engine/adapters/lanlan-sunflower-cube';
import { aligningTurn, rotation } from '@cube/src/curvy/orient';
import { type Mat3, type Vec3, dot, mat3Mul, mat3Vec } from '@cube/src/puzzle/vec';
import { STRADDLE_TOL } from '@cube/src/sunflower/config';
import { AXES, AXIS_COUNT, AXIS_NAMES, CUBE_ROTATIONS, CUT_SPHERES, NEIGHBOURS, exactAxis, sphereSd } from '@cube/src/sunflower/geometry';
import { PIECES, SHAPE_CUTS } from '@cube/src/sunflower/pieces';
import { SHAPE_SAMPLES } from '@cube/src/sunflower/samples';
import { SunflowerModel, SunflowerState } from '@cube/src/sunflower/state';

const [OUT, DEPTH, MAX_SHAPES] = [process.argv[2], Number(process.argv[3] ?? 5), Number(process.argv[4] ?? 3_000_000)];
const TAU = 2 * Math.PI;
const G = CUBE_ROTATIONS.length;
const [WING, EDGE, LEAF, CORNER] = [1, 2, 3, 4]; // indices of SHAPES

// -- angles, anticlockwise in (0, 2 pi), and turns: axis * 1000 + angle ------------------------------------------------------
const angles: number[] = [];
function angleId(x: number): number {
  const hit = angles.findIndex((y) => Math.abs(x - y) < 1e-5);
  return hit >= 0 ? hit : angles.push(x) - 1;
}
const opposite = (id: number): number => angleId(TAU - angles[id]);
const axisOf = (turn: number): number => Math.floor(turn / 1000);

// -- poses: a kind of piece in one position, with all the engine would work out about it ---------------------------------------
interface Pose {
  kind: number;
  m: Mat3;
  straddles: number; // bit per axis
  inside: number;
  lines: (number[] | null)[]; // per axis: the angles at which one of its cuts lines up with a neighbour of the axis
  turned: Map<number, number>;
  rotated: Int32Array | null;
  hash: [number, number];
}
const poses: Pose[] = [];
const poseAt = new Map<string, number>();
let seed = 12345;
function random32(): number {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return (t ^ (t >>> 14)) >>> 0;
}
function straddles(kind: number, m: Mat3, axis: number): boolean {
  const { pts } = SHAPE_SAMPLES[kind];
  const { center, radius } = CUT_SPHERES[axis];
  let [within, without] = [false, false];
  for (let i = 0; i < pts.length; i += 3) {
    const p = mat3Vec(m, [pts[i], pts[i + 1], pts[i + 2]]);
    const d = Math.hypot(p[0] - center[0], p[1] - center[1], p[2] - center[2]) - radius;
    if (d < -STRADDLE_TOL) within = true;
    else if (d > STRADDLE_TOL) without = true;
    if (within && without) return true;
  }
  return false;
}
// two points tell a pose; a corner wedge looks the same turned about its own axis, so a point on that axis does
const MARKS: Vec3[] = [[0.3, 0.9, 0.61], [0.71, -0.2, 0.44]];
const CORNER_MARKS: Vec3[] = [[0.74, 0.74, 0.74]];
function pose(kind: number, m: Mat3): number {
  const key = kind + ':' + (kind === CORNER ? CORNER_MARKS : MARKS).flatMap((v) => mat3Vec(m, v)).map((x) => Math.round(x * 1e5 + 0.137)).join();
  const hit = poseAt.get(key);
  if (hit !== undefined) return hit;
  const c = mat3Vec(m, SHAPE_SAMPLES[kind].center);
  let [over, inside] = [0, 0];
  for (let a = 0; a < AXIS_COUNT; a++) {
    if (straddles(kind, m, a)) over |= 1 << a;
    if (sphereSd(a, c[0], c[1], c[2]) < 0) inside |= 1 << a;
  }
  if (poses.length >= 65_536) throw new Error('more poses than 16 bits');
  poses.push({ kind, m, straddles: over, inside, lines: Array(AXIS_COUNT).fill(null), turned: new Map(), rotated: null, hash: [random32(), random32() & 0x1fffff] });
  poseAt.set(key, poses.length - 1);
  return poses.length - 1;
}
function lines(p: number, axis: number): number[] {
  const { kind, m, lines: known } = poses[p];
  if (known[axis]) return known[axis]!;
  const out = new Set<number>();
  for (const cut of SHAPE_CUTS[kind]) {
    const w = mat3Vec(m, cut);
    for (const j of NEIGHBOURS[axis]) {
      if (Math.abs(dot(w, AXES[axis]) - dot(AXES[j], AXES[axis])) > 1e-3) continue;
      const turn = aligningTurn(AXES[axis], w, AXES[j]);
      const x = turn ? ((turn.angle % TAU) + TAU) % TAU : 0;
      if (x > 1e-4 && x < TAU - 1e-4) out.add(angleId(x));
    }
  }
  return (known[axis] = [...out]);
}
function turned(p: number, turn: number): number {
  let to = poses[p].turned.get(turn);
  if (to === undefined) {
    const x = angles[turn % 1000];
    to = pose(poses[p].kind, mat3Mul(rotation(AXES[axisOf(turn)], Math.cos(x), Math.sin(x)), poses[p].m));
    poses[p].turned.set(turn, to);
  }
  return to;
}
const rotated = (p: number): Int32Array => (poses[p].rotated ??= Int32Array.from(CUBE_ROTATIONS, (g) => pose(poses[p].kind, mat3Mul(g, poses[p].m))));

// -- slots: the pieces; an edge is there twice, for each way round, so that a flipped one is a permutation too -------------------
const HALF_TURN: Mat3 = [-1, 0, 0, 0, 0, 1, 0, 1, 0]; // swaps the two axes of the edge UF
const home: number[] = [];
const slotKey: string[] = []; // the adapter's sticker that tells it
for (const [kind, way] of [[WING, 0], [EDGE, 0], [EDGE, 1], [LEAF, 0], [CORNER, 0]]) {
  PIECES.forEach((p, i) => {
    if (p.shape !== kind) return;
    home.push(pose(kind, way ? mat3Mul(p.orientation, HALF_TURN) : p.orientation));
    slotKey.push(`${i}:${way}`);
  });
}
const N = home.length;
const slotAt = new Map(home.map((p, i) => [p, i]));
if (slotAt.size !== N) throw new Error('two pieces share a pose');
const slotUnder = CUBE_ROTATIONS.map((_, g) => home.map((p) => slotAt.get(rotated(p)[g])!));
if (slotUnder.some((s) => s.includes(undefined as never))) throw new Error('a rotation does not keep the solved puzzle');
const axisUnder = CUBE_ROTATIONS.map((g) => AXES.map((a) => exactAxis(mat3Vec(g, a))));
const product = CUBE_ROTATIONS.map((a) => CUBE_ROTATIONS.map((b) => {
  const m = mat3Mul(a, b);
  return CUBE_ROTATIONS.findIndex((c) => c.every((x, i) => Math.abs(x - m[i]) < 1e-9));
}));
const unit = product.findIndex((row) => row.every((x, i) => x === i));
const inverse = product.map((row) => row.indexOf(unit));
const under = (g: number, word: number[]): number[] => word.map((t) => axisUnder[g][axisOf(t)] * 1000 + (t % 1000));

/** The turns that are possible: SunflowerState.stops, by table. A stop needs one neighbouring cut that no moving piece straddles. */
function turnsOf(s: Uint16Array): { turn: number; moving: number[] }[] {
  let blocked = 0;
  for (const p of s) blocked |= poses[p].straddles;
  const out: { turn: number; moving: number[] }[] = [];
  for (let axis = 0; axis < AXIS_COUNT; axis++) {
    if ((blocked >> axis) & 1) continue;
    const moving: number[] = [];
    for (let i = 0; i < N; i++) if ((poses[s[i]].inside >> axis) & 1) moving.push(i);
    const near = NEIGHBOURS[axis].reduce((bits, j) => bits | (1 << j), 0);
    const clear = (at: (i: number) => number): boolean => moving.reduce((bits, i) => bits & ~poses[at(i)].straddles, near) !== 0;
    if (!clear((i) => s[i])) continue; // no stop here for a turn back
    for (const id of new Set(moving.flatMap((i) => lines(s[i], axis)))) {
      const turn = axis * 1000 + id;
      if (clear((i) => turned(s[i], turn)) && moving.some((i) => lines(turned(s[i], turn), axis).includes(opposite(id)))) out.push({ turn, moving });
    }
  }
  return out;
}

// -- every shape within DEPTH turns, first found first ------------------------------------------------------------------------
const states = new Uint16Array(MAX_SHAPES * N);
const parent = new Int32Array(MAX_SHAPES).fill(-1);
const lastTurn = new Int32Array(MAX_SHAPES);
const seenAs = new Uint8Array(MAX_SHAPES); // the rotation that gives the shape's key
const shapes = new Map<number, number>();
const h0 = new Uint32Array(G); // a hash of the shape under every rotation; the least is the shape's key
const h1 = new Uint32Array(G);
function toggle(p: number): void {
  const to = rotated(p);
  for (let g = 0; g < G; g++) {
    h0[g] ^= poses[to[g]].hash[0];
    h1[g] ^= poses[to[g]].hash[1];
  }
}
function leastHash(): { key: number; by: number[] } {
  let [key, by]: [number, number[]] = [Infinity, []];
  for (let g = 0; g < G; g++) {
    const k = h1[g] * 2 ** 32 + h0[g];
    if (k < key) [key, by] = [k, [g]];
    else if (k === key) by.push(g);
  }
  return { key, by };
}
function wordTo(i: number): number[] {
  const out: number[] = [];
  for (; parent[i] >= 0; i = parent[i]) out.push(lastTurn[i]);
  return out.reverse();
}
const loops = new Map<string, { to: number[]; word: number[] }>();
function closes(t: Uint16Array, by: number[], v: number, word: () => number[]): void {
  const there = new Map<number, number>();
  for (let j = 0; j < N; j++) there.set(states[v * N + j], j);
  for (const g of by) {
    const h = product[inverse[seenAs[v]]][g]; // turns this state into the shape as it was found first
    const to = new Array<number>(N);
    for (let i = 0; i < N; i++) {
      const j = there.get(rotated(t[i])[h]);
      if (j === undefined) throw new Error('two shapes with one hash');
      to[slotUnder[h][i]] = j;
    }
    if (to.every((j, i) => j === i)) continue;
    const back = wordTo(v).reverse().map((x) => axisOf(x) * 1000 + opposite(x % 1000));
    const w = [...under(h, word()), ...back];
    const old = loops.get(to.join());
    if (!old || old.word.length > w.length) loops.set(to.join(), { to, word: w });
  }
}
states.set(home);
home.forEach(toggle);
const solved = leastHash();
shapes.set(solved.key, 0);
seenAs[0] = solved.by[0];
let [count, from] = [1, 0];
for (let depth = 1; depth <= DEPTH; depth++) {
  const end = count;
  for (let u = from; u < end; u++) {
    const s = states.slice(u * N, u * N + N);
    h0.fill(0);
    h1.fill(0);
    s.forEach(toggle);
    const [b0, b1] = [h0.slice(), h1.slice()];
    for (const { turn, moving } of turnsOf(s)) {
      const t = s.slice();
      h0.set(b0);
      h1.set(b1);
      for (const i of moving) {
        toggle(s[i]);
        toggle((t[i] = turned(s[i], turn)));
      }
      const { key, by } = leastHash();
      const v = shapes.get(key);
      if (v !== undefined) {
        closes(t, by, v, () => [...wordTo(u), turn]);
        continue;
      }
      if (count === MAX_SHAPES) throw new Error(`more than ${MAX_SHAPES} shapes`);
      states.set(t, count * N);
      parent[count] = u;
      lastTurn[count] = turn;
      seenAs[count] = by[0];
      shapes.set(key, count++);
    }
  }
  console.log(`${depth} turns: ${count} shapes, ${poses.length} poses, ${loops.size} loops`);
  from = end;
}

// -- all of them, under every rotation, on the app's own engine ------------------------------------------------------------------
const NAMES: [number, string][] = [[62.7994, ''], [148.6003, '2'], [85.801, '3'], [125.599, '4'], [23.001, '5']]; // degrees
function token(turn: number): string {
  const x = (angles[turn % 1000] * 360) / TAU;
  const name = NAMES.find(([y]) => Math.abs(Math.min(x, 360 - x) - y) < 2e-3);
  if (!name) throw new Error(`no name for a turn of ${x} degrees`);
  return AXIS_NAMES[axisOf(turn)] + name[1] + (x < 180 ? '-' : '+');
}
const SCALE = 10 ** (adapter.decimals ?? 4);
const frames = (s: SunflowerState): number[][] => adapter.stickers(s).map((t) => [...t.centre, ...t.normal, 0, 0, 0].map((x) => Math.round(x * SCALE) || 0));
const model = new SunflowerModel();
const places = frames(SunflowerState.solved(model));
const keys = adapter.stickers(SunflowerState.solved(model)).map((s) => s.key);
const stickerOf = slotKey.map((k) => keys.indexOf(k));
const played = new Map<string, { word: string[]; to: number[] }>();
for (const loop of [...loops.values()].sort((a, b) => a.word.length - b.word.length)) {
  for (let g = 0; g < G; g++) {
    const slots = new Array<number>(N);
    loop.to.forEach((j, i) => (slots[slotUnder[g][i]] = slotUnder[g][j]));
    if (played.has(slots.join())) continue;
    const state = SunflowerState.solved(model);
    const word = under(g, loop.word);
    for (const turn of word) {
      const x = angles[turn % 1000];
      const stop = state.stops(axisOf(turn), x < Math.PI ? 1 : -1).find((s) => Math.abs(s.angle - Math.min(x, TAU - x)) < 1e-4);
      if (!stop || !state.apply(stop.turn)) throw new Error(`the engine does not play ${word.map(token).join(' ')}`);
    }
    const to = frames(state).map((x) => places.findIndex((y) => y.every((v, k) => Math.abs(v - x[k]) <= 2)));
    if (!state.isCubeShape() || to.includes(-1) || stickerOf.some((s, i) => to[s] !== stickerOf[slots[i]])) {
      throw new Error(`the engine does something else on ${word.map(token).join(' ')}`);
    }
    played.set(slots.join(), { word: word.map(token), to });
  }
}
const all = [...played.values()].sort((a, b) => a.word.length - b.word.length || (a.word.join() < b.word.join() ? -1 : 1));
// budget: the importer is to make every loop a move, and with the inverses there are up to twice as many
writeFileSync(OUT, JSON.stringify({ keys, places: places.map((x) => x.join()), budget: 2 * all.length, depth: DEPTH, shapes: count, loops: all }));
console.log(`${all.length} loops, all played on the engine: ${OUT}`);
