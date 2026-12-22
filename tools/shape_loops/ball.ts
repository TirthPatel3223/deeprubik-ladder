/**
 * Loops of a puzzle that changes shape: words that leave the solved shape and come back to it.
 *
 *   python tools/shape_loops/run.py lanlan-sunflower-cube   (writes loops.json beside the puzzle's engine export)
 *
 * `loops.gen.ts` of Cube_Modeling tries random pairs of turns on the app's engine, which is slow and meets few loops. But the pieces of
 * the shapes near home stand in few poses, so everything the engine works out per piece (which cuts it straddles, which it is inside
 * of, at which angles it lines up) is looked up in a table per pose. Then every shape within DEPTH turns of the solved one can be
 * listed, one for each set that are rotations of each other. Two ways to the same shape are a loop, so these are all loops of up to
 * 2 DEPTH - 1 turns and most of 2 DEPTH, one word per permutation and rotation.
 *
 * A turn is a stop of the app's engine that has a stop back. It is told by its angle, not by its place in the list of stops as in the
 * exporter's adapter: the same stop is second in one shape and third in another, and the adapter drops turns for it. In the end
 * every loop, as each rotation shows it, is played on the app's own engine; one that does something else stops the program.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { aligningTurn, rotation } from '@cube/src/curvy/orient';
import { type Mat3, type Vec3, dot, mat3Mul, mat3Vec } from '@cube/src/puzzle/vec';
import type { EngineAdapter, StickerFrame } from '@cube/tools/export/engine/adapter';
import { puzzle as chosen } from '@puzzle';

export interface Puzzle<S> {
  readonly adapter: EngineAdapter<S>;
  readonly axes: readonly Vec3[];
  readonly axisNames: readonly string[];
  readonly neighbours: readonly (readonly number[])[];
  /** The rotations that keep the solved puzzle, the unit among them. */
  readonly rotations: readonly Mat3[];
  /** inside, cuts: axes of the spheres it is inside of, and of those that bound it. mark: a point that tells its pose, if not all of it is to be told.
   * ways: the rotations that leave it as it is, where the spheres do not tell them. */
  readonly shapes: readonly { inside: readonly number[]; cuts: readonly number[]; mark?: Vec3; ways?: readonly Mat3[] }[];
  readonly pieces: readonly { piece: number; shape: number; home: Mat3 }[];
  side(shape: number, m: Mat3, axis: number): 'in' | 'out' | 'cross';
  /** Does a stop need any neighbouring cut that no turned piece straddles, or one that they line up with? */
  readonly anyNeighbour: boolean;
  /** Axes that always turn by these angles (degrees) and no others. */
  readonly steps?: (axis: number) => readonly number[] | undefined;
  /** Is a cut of the one axis like a cut of the other? Default: all are alike. */
  readonly alike?: (a: number, b: number) => boolean;
  /** Names of the stops by their angle in degrees; the others are called by the angle. */
  readonly stopNames: readonly (readonly [number, string])[];
  readonly clockwise: string;
  readonly anticlockwise: string;
  solved(): S;
  /** The stickers by what tells their places, where the adapter tells more than can be known. */
  told?(state: S): StickerFrame[];
  /** Turn an axis on the app's engine by a stop's angle (anticlockwise, in (-pi, pi)); false if it has no such stop. */
  play(state: S, axis: number, angle: number): boolean;
}
type State = { clone(): State; matrix(piece: number): Mat3 };
const P = chosen as unknown as Puzzle<State>;
const [OUT, DEPTH, KNOWN] = [process.argv[2], Number(process.argv[3]), (process.argv[4] ?? '').split(',').filter(Boolean)];
/** "k/n": from every n-th of the last shapes, one turn more is tried, for the loops of 2 DEPTH + 1 turns. Shapes that are new there are
 * not kept, so it takes time but no memory, and n processes share it. The loops found are written as they are, to be KNOWN next time. */
const PART = process.argv[5]?.split('/').map(Number);
const TAU = 2 * Math.PI;
const G = P.rotations.length;
const AXES = P.axes;

// -- angles, anticlockwise in (0, 2 pi), and turns: axis * 1000 + angle ------------------------------------------------------
const angles: number[] = [];
function angleId(x: number): number {
  const hit = angles.findIndex((y) => Math.abs(x - y) < 1e-5);
  if (hit >= 0) return hit;
  if (angles.length === 1000) throw new Error('more than 1000 angles');
  return angles.push(x) - 1;
}
const opposites: number[] = [];
const opposite = (id: number): number => (opposites[id] ??= angleId(TAU - angles[id]));
const axisOf = (turn: number): number => Math.floor(turn / 1000);
const undo = (word: number[]): number[] => word.map((t) => axisOf(t) * 1000 + opposite(t % 1000)).reverse();

// -- poses: a shape in one position, with all the engine would work out about it ----------------------------------------------
interface Pose {
  shape: number;
  m: Mat3;
  straddles: number; // bit per axis
  inside: number;
  lines: (Map<number, number> | null)[]; // per axis: the angles at which its cuts line up with neighbours of the axis, a bit for each
  turned: Map<number, number>;
  rotated: Int32Array | null;
}
const poses: Pose[] = [];
const poseAt = new Map<string, number>();
const MAX_POSES = 65_536;
const hash0 = new Uint32Array(MAX_POSES);
const hash1 = new Uint32Array(MAX_POSES);
let seed = 12345;
function random32(): number {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return (t ^ (t >>> 14)) >>> 0;
}
const MARKS: Vec3[] = [[0.3, 0.9, 0.61], [0.71, -0.2, 0.44]]; // where two points go tells a rotation
function pose(shape: number, m: Mat3): number {
  const { mark } = P.shapes[shape];
  const key = shape + ':' + (mark ? [mark] : MARKS).flatMap((v) => mat3Vec(m, v)).map((x) => Math.round(x * 1e5 + 0.137)).join();
  const hit = poseAt.get(key);
  if (hit !== undefined) return hit;
  let [straddles, inside] = [0, 0];
  for (let a = 0; a < AXES.length; a++) {
    const side = P.side(shape, m, a);
    if (side === 'cross') straddles |= 1 << a;
    else if (side === 'in') inside |= 1 << a;
  }
  const id = poses.length;
  if (id === MAX_POSES) throw new Error('more poses than 16 bits');
  poses.push({ shape, m, straddles, inside, lines: Array(AXES.length).fill(null), turned: new Map(), rotated: null });
  hash0[id] = random32();
  hash1[id] = random32() & 0x1fffff;
  poseAt.set(key, id);
  return id;
}
function lines(p: number, axis: number): Map<number, number> {
  const { shape, m, lines: known } = poses[p];
  if (known[axis]) return known[axis]!;
  const out = new Map<number, number>();
  for (const cut of P.shapes[shape].cuts) {
    const w = mat3Vec(m, AXES[cut]);
    for (const j of P.neighbours[axis]) {
      if (P.alike && !P.alike(cut, j)) continue;
      if (Math.abs(dot(w, AXES[axis]) - dot(AXES[j], AXES[axis])) > (P.anyNeighbour ? 1e-3 : 1e-7)) continue;
      const turn = aligningTurn(AXES[axis], w, AXES[j]);
      const x = turn ? ((turn.angle % TAU) + TAU) % TAU : 0;
      if (x > 1e-4 && x < TAU - 1e-4) out.set(angleId(x), (out.get(angleId(x)) ?? 0) | (1 << j));
    }
  }
  return (known[axis] = out);
}
function turned(p: number, turn: number): number {
  let to = poses[p].turned.get(turn);
  if (to === undefined) {
    const x = angles[turn % 1000];
    to = pose(poses[p].shape, mat3Mul(rotation(AXES[axisOf(turn)], Math.cos(x), Math.sin(x)), poses[p].m));
    poses[p].turned.set(turn, to);
  }
  return to;
}
const rotated = (p: number): Int32Array => (poses[p].rotated ??= Int32Array.from(P.rotations, (g) => pose(poses[p].shape, mat3Mul(g, poses[p].m))));

// -- slots: the pieces; one that can stand in its place in several ways is there once for each, so that a loop is a permutation --------
const find = (m: Mat3): number => P.rotations.findIndex((c) => c.every((x, i) => Math.abs(x - m[i]) < 1e-9));
const near = (a: Vec3, b: Vec3): boolean => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-6;
const axisUnder = P.rotations.map((g) => AXES.map((a) => AXES.findIndex((b) => near(b, mat3Vec(g, a)))));
const ways = P.shapes.map(({ inside, mark, ways: told }) => told ?? P.rotations.filter((_, g) => {
  return inside.length > 0 && (mark ? find(P.rotations[g]) === find([1, 0, 0, 0, 1, 0, 0, 0, 1]) : inside.every((a) => inside.includes(axisUnder[g][a])));
}));
const slots = P.pieces.flatMap(({ piece, shape, home }) => ways[shape].map((way) => ({ piece, shape, way, home: pose(shape, mat3Mul(home, way)) })));
const home = slots.map((s) => s.home);
const N = home.length;
const slotAt = new Map(home.map((p, i) => [p, i]));
if (slotAt.size !== N) throw new Error('two pieces share a pose');
const slotUnder = P.rotations.map((_, g) => home.map((p) => slotAt.get(rotated(p)[g])!));
if (slotUnder.some((s) => s.includes(undefined as never))) throw new Error('a rotation does not keep the solved puzzle');
const product = P.rotations.map((a) => P.rotations.map((b) => find(mat3Mul(a, b))));
const unit = find([1, 0, 0, 0, 1, 0, 0, 0, 1]);
const inverse = product.map((row) => row.indexOf(unit));
const under = (g: number, word: number[]): number[] => word.map((t) => axisUnder[g][axisOf(t)] * 1000 + (t % 1000));

/** The turns that are possible: the engine's stops, by table, that have a stop back. */
function turnsOf(s: Uint16Array): { turn: number; moving: number[] }[] {
  let blocked = 0;
  for (const p of s) blocked |= poses[p].straddles;
  const out: { turn: number; moving: number[] }[] = [];
  for (let axis = 0; axis < AXES.length; axis++) {
    if ((blocked >> axis) & 1) continue;
    const moving: number[] = [];
    for (let i = 0; i < N; i++) if ((poses[s[i]].inside >> axis) & 1) moving.push(i);
    const all = P.neighbours[axis].reduce((bits, j) => bits | (1 << j), 0);
    const clear = (at: number[]): number => at.reduce((bits, p) => bits & ~poses[p].straddles, all);
    const now = moving.map((i) => s[i]);
    const steps = P.steps?.(axis);
    if (steps) {
      for (const x of steps) out.push({ turn: axis * 1000 + angleId((x * TAU) / 360), moving });
      continue;
    }
    const before = clear(now);
    if (!before) continue; // no stop here for a turn back
    const met = new Map<number, number>();
    for (const p of now) for (const [id, bits] of lines(p, axis)) met.set(id, (met.get(id) ?? 0) | bits);
    for (const [id, bits] of met) {
      const turn = axis * 1000 + id;
      const then = now.map((p) => turned(p, turn));
      if (!(clear(then) & (P.anyNeighbour ? all : bits))) continue;
      const back = then.reduce((b, p) => b | (lines(p, axis).get(opposite(id)) ?? 0), 0);
      if (P.anyNeighbour ? back : back & before) out.push({ turn, moving });
    }
  }
  return out;
}

// -- every shape within DEPTH turns, first found first. Of the last ones only the way there is kept -----------------------------------
let size = 1 << 20;
let [states, stateCount] = [new Uint16Array(N << 14), 0];
let [parent, lastTurn, seenAs] = [new Int32Array(size), new Int32Array(size), new Uint8Array(size)]; // seenAs: the rotation that gives the key
let [table, tableKey] = [new Int32Array(4 * size).fill(-1), new Float64Array(4 * size)];
let count = 0;
const slotOf = (key: number): number => {
  let at = (key % 4_294_967_291) % table.length;
  while (table[at] >= 0 && tableKey[at] !== key) at = at + 1 === table.length ? 0 : at + 1;
  return at;
};
function add(key: number, from: number, turn: number, by: number): void {
  if (count === size) {
    const grow = <A extends Int32Array | Uint8Array>(a: A): A => {
      const b = new (a.constructor as new (n: number) => A)(2 * size);
      b.set(a as never);
      return b;
    };
    [parent, lastTurn, seenAs] = [grow(parent), grow(lastTurn), grow(seenAs)];
    size *= 2;
    const [old, oldKey] = [table, tableKey];
    [table, tableKey] = [new Int32Array(4 * size).fill(-1), new Float64Array(4 * size)];
    old.forEach((v, i) => {
      if (v < 0) return;
      const at = slotOf(oldKey[i]);
      table[at] = v;
      tableKey[at] = oldKey[i];
    });
  }
  const at = slotOf(key);
  table[at] = count;
  tableKey[at] = key;
  parent[count] = from;
  lastTurn[count] = turn;
  seenAs[count++] = by;
}
function keep(s: Uint16Array): void {
  if ((stateCount + 1) * N > states.length) {
    const more = new Uint16Array(2 * states.length);
    more.set(states);
    states = more;
  }
  states.set(s, stateCount++ * N);
}
function stateOf(i: number): Uint16Array {
  if (i < stateCount) return states.subarray(i * N, i * N + N);
  const s = states.slice(parent[i] * N, parent[i] * N + N);
  for (let k = 0; k < N; k++) if ((poses[s[k]].inside >> axisOf(lastTurn[i])) & 1) s[k] = turned(s[k], lastTurn[i]);
  return s;
}
const h0 = new Uint32Array(G); // a hash of the shape under every rotation; the least is the shape's key
const h1 = new Uint32Array(G);
function toggle(p: number): void {
  const to = rotated(p);
  for (let g = 0; g < G; g++) {
    h0[g] ^= hash0[to[g]];
    h1[g] ^= hash1[to[g]];
  }
}
let by: number[] = [];
function leastHash(): number {
  let key = Infinity;
  for (let g = 0; g < G; g++) {
    const k = h1[g] * 2 ** 32 + h0[g];
    if (k < key) [key, by] = [k, [g]];
    else if (k === key) by.push(g);
  }
  return key;
}
function wordTo(i: number): number[] {
  const out: number[] = [];
  for (; i > 0; i = parent[i]) out.push(lastTurn[i]);
  return out.reverse();
}
const loops = new Map<string, { to: number[]; word: number[] }>();
function offer(to: number[], word: number[]): void {
  const old = loops.get(to.join());
  if (!old || old.word.length > word.length) loops.set(to.join(), { to, word });
}
const there = new Int32Array(MAX_POSES).fill(-1);
function closes(t: Uint16Array, v: number, word: () => number[]): void {
  const first = stateOf(v);
  first.forEach((p, j) => (there[p] = j));
  for (const g of by) {
    const h = product[inverse[seenAs[v]]][g]; // turns this state into the shape as it was found first
    const to = new Array<number>(N);
    let moved = false;
    for (let i = 0; i < N; i++) {
      const j = there[rotated(t[i])[h]];
      if (j < 0) throw new Error('two shapes with one hash');
      to[slotUnder[h][i]] = j;
      moved ||= slotUnder[h][i] !== j;
    }
    if (moved) offer(to, [...under(h, word()), ...undo(wordTo(v))]);
  }
  first.forEach((p) => (there[p] = -1));
}
const start = Date.now();
const said = (text: string): void => console.log(`${((Date.now() - start) / 1000).toFixed(0)} s: ${text}`);
home.forEach(toggle);
add(leastHash(), -1, 0, by[0]);
keep(Uint16Array.from(home));
let from = 0;
for (let depth = 1; depth <= DEPTH + (PART ? 1 : 0); depth++) {
  const end = count;
  for (let u = from; u < end; u++) {
    if (depth > DEPTH && u % PART![1] !== PART![0]) continue;
    const s = stateOf(u).slice();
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
      const key = leastHash();
      const v = table[slotOf(key)];
      if (v >= 0) closes(t, v, () => [...wordTo(u), turn]);
      else if (depth <= DEPTH) {
        add(key, u, turn, by[0]);
        if (depth < DEPTH) keep(t);
      }
    }
  }
  said(`${depth} turns: ${count} shapes, ${poses.length} poses, ${angles.length} angles, ${loops.size} loops`);
  from = end;
}

// -- loops known before ------------------------------------------------------------------------------------------------------------------
const engine = P.adapter;
const SCALE = 10 ** (engine.decimals ?? 4);
const keys = engine.stickers(P.solved()).map((s) => s.key);
const numbers = (stickers: StickerFrame[], scale = SCALE): number[][] => stickers.map((t) => [...t.centre, ...t.normal, ...(t.tangent ?? [0, 0, 0])].map((x) => Math.round(x * scale) || 0));
const frames = (s: State): number[][] => numbers(P.told ? P.told(s) : engine.stickers(s));
const places = frames(P.solved());
if (new Set(places.map(String)).size !== places.length) throw new Error('two stickers in one place');
/** Where every slot goes in a state of the solved shape; null if it is another shape. */
function slotsOf(state: State): number[] | null {
  const to = slots.map(({ piece, shape, way }) => slotAt.get(pose(shape, mat3Mul(state.matrix(piece), way))) ?? -1);
  return to.includes(-1) ? null : to;
}
if (slotsOf(P.solved())!.some((j, i) => j !== i)) throw new Error('the solved puzzle is not as told');
/** A word of the exporter's adapter, which tells a stop by its place in the list. */
function readAdapter(word: string[]): number[] {
  let state = P.solved();
  return word.map((t) => {
    const next: State | null = engine.apply(state, t);
    if (next === null) throw new Error(`the adapter does not play ${word.join(' ')}`);
    const axis = P.axisNames.findIndex((name) => t.startsWith(name));
    // a piece it turned tells the angle
    const { piece, shape, way } = slots.find(({ piece: i }) => state.matrix(i).some((x, k) => Math.abs(x - next.matrix(i)[k]) > 1e-6))!;
    const [a, b] = [state, next].map((s) => pose(shape, mat3Mul(s.matrix(piece), way)));
    const id = angles.findIndex((_, k) => turned(a, axis * 1000 + k) === b);
    if (id < 0) throw new Error(`an angle that was not met before, in ${word.join(' ')}`);
    state = next;
    return axis * 1000 + id;
  });
}
function finish(word: number[]): number[] {
  const at = home.slice();
  for (const turn of word) at.forEach((p, i) => (poses[p].inside >> axisOf(turn)) & 1 && (at[i] = turned(p, turn)));
  return at.map((p) => slotAt.get(p)!);
}
if (PART) {
  const found = [...loops.values()].sort((a, b) => a.word.length - b.word.length);
  writeFileSync(OUT, JSON.stringify({ depth: DEPTH, loops: found.map(({ word, to }) => ({ word: word.map(token), slots: to })), part: PART }));
  process.exit();
}
/** Offer a loop unless it is known in as few turns, seen from any side. */
function offerNew(word: number[]): void {
  const to = finish(word);
  if (!P.rotations.some((_, g) => (loops.get(conjugate(to, g).join())?.word.length ?? Infinity) <= word.length)) offer(to, word);
}
/** Which kinds of piece a loop moves, how many pieces, and the sign of what it does to each kind. */
function effect(word: number[]): { kinds: number; pieces: number; signs: string } {
  const goes = new Map<number, number>();
  finish(word).forEach((j, i) => slots[i].way === ways[slots[i].shape][0] && goes.set(slots[i].piece, slots[j].piece));
  const moved = new Set(finish(word).flatMap((j, i) => (i === j ? [] : [slots[i].piece])));
  const shapeOf = new Map(slots.map((x) => [x.piece, x.shape]));
  const signs = new Array<number>(P.shapes.length).fill(0);
  const seen = new Set<number>();
  for (const start of goes.keys()) {
    for (let i = start, n = 0; !seen.has(i); i = goes.get(i)!, n++) {
      seen.add(i);
      if (n) signs[shapeOf.get(i)!] ^= 1;
    }
  }
  return { kinds: new Set([...moved].map((i) => shapeOf.get(i))).size, pieces: moved.size, signs: signs.join('') };
}
const further: number[][] = [];
for (const known of KNOWN.filter((x) => existsSync(x))) {
  const found = loops.size;
  const file = JSON.parse(readFileSync(known, 'utf8')) as { depth?: number; part?: number[]; loops: { word: string[] }[] };
  const words = file.loops.map(({ word }) => (file.depth ? word.map(read) : readAdapter(word))); // depth: written by this program
  if (file.part) further.push(...words);
  else words.forEach(offerNew);
  said(`${loops.size - found} loops more from ${known}`);
}
// the loops one turn further are many, and a ladder needs those that leave most kinds alone, and a cheap one for every parity
const effects = further.map(effect);
const fewest = new Map<string, number>();
for (const { signs, pieces } of effects) fewest.set(signs, Math.min(fewest.get(signs) ?? Infinity, pieces));
further.forEach((word, i) => (effects[i].kinds <= 2 || effects[i].pieces === fewest.get(effects[i].signs)) && offerNew(word));
if (further.length) said(`${loops.size} loops with those of the parts`);
/** A turn as token() writes it. */
function read(text: string): number {
  const axis = P.axisNames.findIndex((name) => text.startsWith(name));
  const back = P.anticlockwise !== '' && text.endsWith(P.anticlockwise);
  const name = text.slice(P.axisNames[axis].length, text.length - (back ? P.anticlockwise : P.clockwise).length);
  const steps = P.steps?.(axis); // axes of two sorts can have stops of one name
  const y = P.stopNames.find(([x, n]) => n === name && (!steps || steps.some((z) => Math.abs(z - x) < 6e-3)))?.[0] ?? Number(name.slice(1));
  const id = angles.findIndex((x) => Math.abs((x * 360) / TAU - (back ? y : 360 - y)) < 6e-3);
  if (id < 0) throw new Error(`no such turn: ${text}`);
  return axis * 1000 + id;
}
function conjugate(to: number[], g: number): number[] {
  const out = new Array<number>(N);
  to.forEach((j, i) => (out[slotUnder[g][i]] = slotUnder[g][j]));
  return out;
}

// -- all of them, under every rotation, on the app's own engine ------------------------------------------------------------------
function token(turn: number): string {
  const x = (angles[turn % 1000] * 360) / TAU;
  const y = Math.min(x, 360 - x);
  const name = P.stopNames.find(([z]) => Math.abs(y - z) < 6e-3)?.[1] ?? '@' + y.toFixed(2);
  return P.axisNames[axisOf(turn)] + name + (x < 180 ? P.anticlockwise : P.clockwise);
}
const played = new Map<string, { word: string[]; to: number[]; slots: number[] }>();
for (const loop of [...loops.values()].sort((a, b) => a.word.length - b.word.length)) {
  for (let g = 0; g < G; g++) {
    const to = conjugate(loop.to, g);
    if (played.has(to.join())) continue;
    const state = P.solved();
    const word = under(g, loop.word);
    for (const turn of word) {
      const x = angles[turn % 1000];
      if (!P.play(state, axisOf(turn), x < Math.PI ? x : x - TAU)) throw new Error(`the engine does not play ${word.map(token).join(' ')}`);
    }
    const stickers = frames(state).map((x) => places.findIndex((y) => y.every((v, k) => Math.abs(v - x[k]) <= 2)));
    if (stickers.includes(-1) || slotsOf(state)?.join() !== to.join()) throw new Error(`the engine does something else on ${word.map(token).join(' ')}`);
    played.set(to.join(), { word: word.map(token), to: stickers, slots: to });
  }
}
// some differ only in how pieces stand that nobody can tell
const seen = new Set([places.map((_, i) => i).join()]);
const all = [...played.values()].sort((a, b) => a.word.length - b.word.length || (a.word.join() < b.word.join() ? -1 : 1))
  .filter(({ to }) => !seen.has(to.join()) && seen.add(to.join()));
const kinds = new Map<string, number>();
for (const { word, slots: to } of all) {
  const c = new Map<number, Set<number>>();
  to.forEach((j, i) => j !== i && c.set(slots[i].shape, (c.get(slots[i].shape) ?? new Set()).add(slots[i].piece)));
  const kind = `${word.length} turns: ` + [...c].map(([shape, pieces]) => `${pieces.size} of shape ${shape}`).join(', ');
  kinds.set(kind, (kinds.get(kind) ?? 0) + 1);
}
for (const [kind, n] of kinds) console.log(`  ${kind}: ${n}`);
// budget: the importer is to make every loop a move, and with the inverses there are up to twice as many
writeFileSync(OUT, JSON.stringify({ keys, places: numbers(engine.stickers(P.solved()), 1e4).map((x) => x.join()), budget: 2 * all.length, depth: DEPTH, shapes: count,
  loops: all.map(({ word, to }) => ({ word, to })) }));
said(`${all.length} loops, all played on the engine: ${OUT}`);
