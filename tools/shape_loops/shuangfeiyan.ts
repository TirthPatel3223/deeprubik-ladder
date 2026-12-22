/** The DaYan ShuangFeiYan Cube, as ball.ts wants a puzzle: four axes through corners, always free to turn by 60 degrees, and twelve that stop
 * where cuts line up. The exported shape graph has no turn of the four: the engine turns their clockwise stops anticlockwise, so that no turn
 * of theirs undid another and the adapter left them all out. It has no fixed core, so turning the whole of it is among what its loops do. */
import { adapter } from '@cube/tools/export/engine/adapters/dayan-shuangfeiyan';
import { type Mat3, mat3Vec } from '@cube/src/puzzle/vec';
import { STRADDLE_TOL } from '@cube/src/shuangfeiyan/config';
import { AXES, AXIS_NAMES, CUT_SPHERES, NEIGHBOURS, TD_ROTATIONS, axisKind, sphereSd } from '@cube/src/shuangfeiyan/geometry';
import { PIECES, SHAPES } from '@cube/src/shuangfeiyan/pieces';
import { SHAPE_SAMPLES } from '@cube/src/shuangfeiyan/samples';
import { ShuangFeiYanModel, ShuangFeiYanState } from '@cube/src/shuangfeiyan/state';
import type { Puzzle } from './ball';

function straddles(shape: number, m: Mat3, axis: number): boolean {
  const { pts } = SHAPE_SAMPLES[shape];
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
const model = new ShuangFeiYanModel();
export const puzzle: Puzzle<ShuangFeiYanState> = {
  adapter,
  axes: AXES,
  axisNames: AXIS_NAMES,
  neighbours: NEIGHBOURS,
  rotations: TD_ROTATIONS,
  shapes: SHAPES.map((s) => ({ inside: s.inside, cuts: [...s.inside, ...s.outside] })),
  pieces: PIECES.map((p, piece) => ({ piece, shape: p.shape, home: p.orientation })),
  side(shape, m, axis) {
    if (straddles(shape, m, axis)) return 'cross';
    const c = mat3Vec(m, SHAPE_SAMPLES[shape].center);
    return sphereSd(axis, c[0], c[1], c[2]) < 0 ? 'in' : 'out';
  },
  anyNeighbour: true,
  steps: (axis) => (axisKind(axis) === 'H' ? [60, 300] : undefined),
  alike: (a, b) => axisKind(a) === axisKind(b),
  stopNames: [[60, ''], [67.1146, '1'], [79.3281, '2'], [134.2292, '3'], [146.4427, '4']],
  clockwise: '-', // the engine's positive direction, a + in the adapter, is anticlockwise
  anticlockwise: '+',
  solved: () => ShuangFeiYanState.solved(model),
  play(state, axis, angle) {
    // asked anticlockwise only: the engine's clockwise turns of the corner axes, by its label, go the other way
    const stop = state.stops(axis, 1).find((s) => Math.abs(s.angle - (angle > 0 ? angle : angle + 2 * Math.PI)) < 1e-4);
    return stop !== undefined && state.apply(stop.turn);
  },
};
