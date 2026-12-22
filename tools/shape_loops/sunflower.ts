/** The LanLan Sunflower Cube, as ball.ts wants a puzzle. The corner wedges have no sticker, so how one is turned is not told. */
import { adapter } from '@cube/tools/export/engine/adapters/lanlan-sunflower-cube';
import { type Mat3, mat3Vec } from '@cube/src/puzzle/vec';
import { STRADDLE_TOL } from '@cube/src/sunflower/config';
import { AXES, AXIS_NAMES, CUBE_ROTATIONS, CUT_SPHERES, NEIGHBOURS, sphereSd } from '@cube/src/sunflower/geometry';
import { PIECES, SHAPES, SHAPE_CUTS } from '@cube/src/sunflower/pieces';
import { SHAPE_SAMPLES } from '@cube/src/sunflower/samples';
import { SunflowerModel, SunflowerState } from '@cube/src/sunflower/state';
import type { Puzzle } from './ball';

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
const model = new SunflowerModel();
export const puzzle: Puzzle<SunflowerState> = {
  adapter,
  axes: AXES,
  axisNames: AXIS_NAMES,
  neighbours: NEIGHBOURS,
  rotations: CUBE_ROTATIONS,
  shapes: SHAPES.map((s, i) => ({ inside: s.inside, cuts: SHAPE_CUTS[i], mark: s.name === 'corner-hidden' ? [0.74, 0.74, 0.74] : undefined })),
  pieces: PIECES.map((p, piece) => ({ piece, shape: p.shape, home: p.orientation })).filter((p) => p.shape !== 0), // not the core
  side(shape, m, axis) {
    if (straddles(shape, m, axis)) return 'cross';
    const c = mat3Vec(m, SHAPE_SAMPLES[shape].center);
    return sphereSd(axis, c[0], c[1], c[2]) < 0 ? 'in' : 'out';
  },
  anyNeighbour: true,
  stopNames: [[62.7994, ''], [148.6003, '2'], [85.801, '3'], [125.599, '4'], [23.001, '5']],
  clockwise: '+',
  anticlockwise: '-',
  solved: () => SunflowerState.solved(model),
  play(state, axis, angle) {
    const stop = state.stops(axis, angle > 0 ? 1 : -1).find((s) => Math.abs(s.angle - Math.abs(angle)) < 1e-4);
    return stop !== undefined && state.apply(stop.turn);
  },
};
