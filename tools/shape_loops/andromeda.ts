/** The LanLan Andromeda Cube, as ball.ts wants a puzzle. */
import { adapter } from '@cube/tools/export/engine/adapters/lanlan-andromeda-cube';
import { AXES, AXIS_NAMES, CUBE_ROTATIONS, NEIGHBOURS } from '@cube/src/andromeda/geometry';
import { PIECES, SHAPES } from '@cube/src/andromeda/pieces';
import { AndromedaModel, AndromedaState, sideOf } from '@cube/src/andromeda/state';
import type { Puzzle } from './ball';

const model = new AndromedaModel();
export const puzzle: Puzzle<AndromedaState> = {
  adapter,
  axes: AXES,
  axisNames: AXIS_NAMES,
  neighbours: NEIGHBOURS,
  rotations: CUBE_ROTATIONS,
  shapes: SHAPES.map((s) => ({ inside: s.inside, cuts: [...s.inside, ...s.outside].map((k) => AXES[k]) })),
  pieces: PIECES.map((p, piece) => ({ piece, shape: p.shape, home: CUBE_ROTATIONS[p.home] })),
  side: sideOf,
  anyNeighbour: false,
  stopNames: [[65.19, ''], [130.38, '2'], [164.44, '3'], [99.25, '*']],
  clockwise: '',
  anticlockwise: "'",
  solved: () => AndromedaState.solved(model),
  play(state, axis, angle) {
    const stop = state.stops(axis, angle > 0 ? -1 : 1).find((s) => Math.abs(s.angle - angle) < 1e-5);
    if (stop) state.apply(stop);
    return stop !== undefined;
  },
};
