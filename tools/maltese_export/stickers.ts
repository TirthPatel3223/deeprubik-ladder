/**
 * Export the Maltese Gear Cube's sticker outlines from its 3D model (the Cube_Modeling repo, read only) for
 * puzzles/maltese_gear/geometry.py, which turns them into the unit vectors to every sticker centroid.
 *
 * Written: the corner star and the gear cap as polygons (model units: 1 = the 30 mm from the centre to a face
 * plane), exactly as the simulator builds them (src/maltese/stickers.ts), and the piece dimensions that place the
 * centre and edge stickers (src/maltese/config.ts, DIM).
 *
 * Run from this repo's root (Cube_Modeling next to it, its node_modules installed):
 *   node ../Cube_Modeling/node_modules/esbuild/bin/esbuild tools/maltese_export/stickers.ts --bundle \
 *       --platform=node --format=esm --outfile=tools/maltese_export/out/stickers.mjs
 *   node tools/maltese_export/out/stickers.mjs > puzzles/maltese_gear/stickers.json
 */
import { DIM, EDGE_MM, MM } from '../../../Cube_Modeling/src/maltese/config';
import { GEAR_TILT } from '../../../Cube_Modeling/src/maltese/geometry';
import { PADDING_MM, STAR_MM, gearSticker, starSticker } from '../../../Cube_Modeling/src/maltese/stickers';

const out = {
  source: 'Cube_Modeling/src/maltese (stickers.ts, config.ts, geometry.ts)',
  units: 'model units: 1 = the distance from the centre to a face plane (30 mm)',
  star: starSticker(),
  gear: gearSticker(),
  star_mm: STAR_MM,
  padding_mm: PADDING_MM,
  edge_mm: EDGE_MM,
  mm: MM,
  gear_tilt: GEAR_TILT,
  dim: DIM,
};
console.log(JSON.stringify(out, null, 1));
