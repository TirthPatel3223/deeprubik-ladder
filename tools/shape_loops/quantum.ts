/** The MF8 Quantum Cubes, as ball.ts wants a puzzle; PUZZLE_ID tells which. Six face axes turn by 45 degrees, twelve edge axes by 70.5, 90,
 * 109.5 and 180, whenever no piece is in the way. The exporter tells a hidden piece by a direction in it, so that one that stands in
 * its place another way round is another shape to it; here it is the same shape, for no turn can tell them apart. */
import { adapters } from '@cube/tools/export/engine/adapters/mf8-quantum-cubes';
import { type Mat3, type Vec3, cross, dot, length, mat3Mul, mat3Vec, normalize } from '@cube/src/puzzle/vec';
import { CUBE_ROTATIONS } from '@cube/src/sunflower/geometry';
import { CUT_D, EDGE_ORDER, FACE_ORDER, type QuantumVariant, STRADDLE_TOL } from '@cube/src/quantum4/config';
import { axisNormal } from '@cube/src/quantum4/geometry';
import { type QuantumPiece, getPieceSet } from '@cube/src/quantum4/pieces';
import { type QuantumMove, type QuantumState, moveAngleRad } from '@cube/src/quantum4/state';
import type { Puzzle } from './ball';

const ID = process.env.PUZZLE_ID!;
const engine = adapters.find((a) => a.id === ID)!;
const { pieces } = getPieceSet(ID.slice(-2) as QuantumVariant);
const AXES = [...EDGE_ORDER, ...FACE_ORDER]; // edges first: their names begin with those of faces
const near = (a: Vec3, b: Vec3): boolean => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-5;
const corners = (p: QuantumPiece): Vec3[] => [...p.samples, ...p.stickers.flatMap((s) => s.verts)];
const middle = (v: readonly Vec3[]): Vec3 => [0, 1, 2].map((k) => v.reduce((x, p) => x + p[k], 0) / v.length) as unknown as Vec3;
/** Is the one piece, rotated, the other one, stickers and all? */
function same(a: QuantumPiece, g: Mat3, b: QuantumPiece): boolean {
  if (a.stickers.length !== b.stickers.length || a.samples.length !== b.samples.length || !near(mat3Vec(g, a.centroid), b.centroid)) return false;
  const at = corners(b);
  return corners(a).every((v) => at.some((w) => near(mat3Vec(g, v), w)))
    && a.stickers.every((s) => b.stickers.some((t) => near(mat3Vec(g, middle(s.verts)), middle(t.verts))));
}
const rotations = CUBE_ROTATIONS.filter((g) => pieces.every((a) => pieces.some((b) => same(a, g, b))));
/** Every rotation that makes the one piece the other: told by where it takes two corners. */
function onto(a: QuantumPiece, b: QuantumPiece): Mat3[] {
  if (a.stickers.length !== b.stickers.length || a.samples.length !== b.samples.length || Math.abs(a.volume - b.volume) > 1e-5) return [];
  const [p, ...rest] = [...a.samples].sort((v, w) => length(w) - length(v));
  const q = rest.reduce((v, w) => (length(cross(p, w)) > length(cross(p, v)) + 1e-9 ? w : v));
  const out: Mat3[] = [];
  for (const u of b.samples) for (const v of b.samples) {
    if (Math.abs(length(u) - length(p)) > 1e-5 || Math.abs(length(v) - length(q)) > 1e-5 || Math.abs(dot(u, v) - dot(p, q)) > 1e-5) continue;
    const [x, y] = [frame(p, q), frame(u, v)];
    const g = [0, 1, 2].flatMap((i) => [0, 1, 2].map((k) => x.reduce((sum, _, n) => sum + y[n][i] * x[n][k], 0))) as unknown as Mat3;
    if (same(a, g, b) && !out.some((h) => h.every((z, n) => Math.abs(z - g[n]) < 1e-4))) out.push(g);
  }
  return out;
}
function frame(p: Vec3, q: Vec3): Vec3[] {
  const [e, n] = [normalize(p), normalize(cross(p, q))];
  return [e, n, cross(e, n)];
}
const kinds: QuantumPiece[] = [];
const placed = pieces.map((b, piece) => {
  for (let shape = 0; shape < kinds.length; shape++) {
    const [home] = onto(kinds[shape], b);
    if (home) return { piece, shape, home };
  }
  return { piece, shape: kinds.push(b) - 1, home: [1, 0, 0, 0, 1, 0, 0, 0, 1] as unknown as Mat3 };
});
const hidden = new Set(pieces.filter((p) => !p.surface).map((p) => `h:${p.id}`));
class Hand {
  constructor(public state: QuantumState) {}
  clone(): Hand {
    return new Hand(this.state);
  }
  matrix(piece: number): Mat3 {
    return mat3Mul(this.state.orientation(piece), placed[piece].home);
  }
}
const turns: QuantumMove[] = [
  ...FACE_ORDER.flatMap((axis) => [1, -1].map((steps): QuantumMove => ({ kind: 'face', axis, steps }))),
  ...EDGE_ORDER.flatMap((axis) => (['1+', '1-', 'q+', 'q-', '2+', '2-', '2'] as const).map((stop): QuantumMove => ({ kind: 'edge', axis, stop }))),
];
const TAU = 2 * Math.PI;
const apart = (x: number, y: number): number => Math.abs(((((x - y) % TAU) + 1.5 * TAU) % TAU) - TAU / 2);
const third = (Math.acos(1 / 3) * 360) / TAU;
const edge = [third, 90, 180 - third, 180, 180 + third, 270, 360 - third];
console.log(`${rotations.length} rotations keep it; ${pieces.length} pieces of ${kinds.length} shapes, ${pieces.filter((p) => !p.surface).length} hidden`);
export const puzzle: Puzzle<Hand> = {
  adapter: {
    ...engine,
    solved: () => new Hand(engine.solved() as QuantumState),
    apply: () => null, // not needed
    stickers: (hand: Hand) => engine.stickers(hand.state),
  } as unknown as Puzzle<Hand>['adapter'],
  axes: AXES.map(axisNormal),
  axisNames: AXES,
  neighbours: AXES.map(() => []),
  rotations,
  shapes: kinds.map((k) => ({ inside: [], cuts: [], ways: onto(k, k) })),
  pieces: placed,
  side(shape, m, axis) {
    const n = axisNormal(AXES[axis]);
    const heights = kinds[shape].samples.map((v) => mat3Vec(m, v)).map((v) => v[0] * n[0] + v[1] * n[1] + v[2] * n[2]);
    if (Math.min(...heights) > CUT_D - STRADDLE_TOL) return 'in';
    return Math.max(...heights) > CUT_D + STRADDLE_TOL ? 'cross' : 'out';
  },
  anyNeighbour: true,
  steps: (axis) => (axis < EDGE_ORDER.length ? edge : [45, 315]),
  stopNames: [[45, ''], [third, ''], [90, 'q'], [180 - third, '2'], [180, 'h']],
  clockwise: '+',
  anticlockwise: '-',
  solved: () => new Hand(engine.solved() as QuantumState),
  // a hidden piece is where its middle is
  told: (hand) => engine.stickers(hand.state).map((s) => ({ ...s, normal: hidden.has(s.key) ? [0, 0, 0] : s.normal, tangent: undefined })),
  play(hand, axis, angle) {
    const move = turns.find((t) => t.axis === AXES[axis] && apart(-moveAngleRad(t), angle) < 1e-5);
    if (!move || !hand.state.canTurn(move.axis)) return false;
    hand.state = hand.state.apply(move);
    return true;
  },
};
