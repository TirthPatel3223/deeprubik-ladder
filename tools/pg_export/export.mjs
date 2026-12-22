// Export cubing.js PuzzleGeometry puzzles as `puzzle-geometry/1` JSON, which deeprubik/io/geometry.py compiles into move
// tables and verifies (docs/universal_network.md, the corpus). cubing.js is MPL-2.0 / GPL-3.0 and is used here as
// a library.
//
//   cd tools/pg_export && npm install
//   node export.mjs --named --out ../../data/corpus/pg             # the 72 named puzzles
//   node export.mjs --grid  --out ../../data/corpus/pg             # generated "solid + cuts" descriptions
//   node export.mjs --desc "c f 0.333333333333333" --name 3x3x3     # one description
//
// What is written, per puzzle:
// - The stickers of the solved puzzle, each a frame: its area centroid and outward normal. Its colour is the base
//   face it sits on, and its piece is PuzzleGeometry's cubie (orbit, ord).
// - Each piece's vertices: the corners of its stickers. They are enough for the compiler's "no move cuts a piece"
//   proof, because PuzzleGeometry's cuts never cut a piece.
// - The moves. Every cut plane of every axis gives one half-space move, a turn of 360/order degrees and its
//   inverse.
//
// **One reference piece never moves.** The half-space of each plane is taken on the side away from the reference
// cubie (the one farthest from the centre), so no move turns it. The frame is then fixed and the solved state is
// unique, the fix-a-reference-piece canonicalisation. Without it, a block move that turns a centre would make
// every reorientation of the goal a goal. The moves are block moves (everything beyond a cut), which generate the
// same group as slice moves.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { getPG3DNamedPuzzles, getPuzzleGeometryByDesc, Quat } from "cubing/puzzle-geometry";

const VERSION = "cubing@0.66.1";

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => Math.sqrt(dot(a, a));
const unit = (a) => scale(a, 1 / norm(a));

function points(coords) {
  const out = [];
  for (let i = 0; i < coords.length; i += 3) out.push([coords[i], coords[i + 1], coords[i + 2]]);
  return out;
}

// Area centroid and outward normal of a planar convex polygon.
function frame(poly) {
  let area = 0;
  let c = [0, 0, 0];
  let n = [0, 0, 0];
  for (let i = 1; i + 1 < poly.length; i++) {
    const cr = cross(sub(poly[i], poly[0]), sub(poly[i + 1], poly[0]));
    const a = norm(cr) / 2;
    area += a;
    c = add(c, scale(add(add(poly[0], poly[i]), poly[i + 1]), a / 3));
    n = add(n, cr);
  }
  c = scale(c, 1 / area);
  n = unit(n);
  if (dot(n, c) < 0) n = scale(n, -1);
  return { centre: c, normal: n };
}

// Rotation by `angle` about the unit axis `k` (rows of the matrix acting on column vectors).
function rotation(k, angle) {
  const [x, y, z] = k;
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  const r = [
    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
  ];
  return r.map((row) => row.map((v) => (Math.abs(v) < 1e-15 ? 0 : v)));
}

export function exportPuzzle(desc, name, title) {
  const pg = getPuzzleGeometryByDesc(desc, {});
  const d3 = pg.get3d();
  const stickers = d3.stickers.filter((s) => !s.isDup);
  // get3d() turns the puzzle to its display orientation (rot), then maps each point q to
  // (q.b, -q.c, q.d) / maxdist (cubing.js toCoords). The cut planes live in the frame before that, so each plane is
  // carried over the same way: its normal rotated by rot with y negated, its distance divided by maxdist.
  const rot = pg.getInitial3DRotation();
  const maxdist = 0.52 * pg.baseFaces[0].get(0).len();
  const toDisplay = (b, c, d) => {
    const r = new Quat(0, b, c, d).rotatepoint(rot);
    return [r.b, -r.c, r.d];
  };

  const cubieIndex = new Map();
  const pieces = [];
  const out = [];
  for (const s of stickers) {
    const key = `${s.orbit}/${s.ord}`;
    if (!cubieIndex.has(key)) {
      cubieIndex.set(key, pieces.length);
      pieces.push({ id: key, orbit: s.orbit, vertices: [] });
    }
    const piece = cubieIndex.get(key);
    const poly = points(s.coords);
    pieces[piece].vertices.push(...poly);
    const f = frame(poly);
    out.push({ piece, colour: s.face, centre: f.centre, normal: f.normal, polygon: poly, orbit: s.orbit, ori: s.ori });
  }
  for (const p of pieces) {
    p.centroid = scale(p.vertices.reduce((acc, v) => add(acc, v), [0, 0, 0]), 1 / p.vertices.length);
  }
  // the reference piece: farthest from the centre, ties broken by coordinates (deterministic)
  let ref = 0;
  for (let i = 1; i < pieces.length; i++) {
    const a = norm(pieces[i].centroid);
    const b = norm(pieces[ref].centroid);
    if (a > b + 1e-9 || (Math.abs(a - b) <= 1e-9 && pieces[i].centroid.join() > pieces[ref].centroid.join())) ref = i;
  }
  const refC = pieces[ref].centroid;

  const moves = [];
  const sets = pg.movePlaneSets || [];
  sets.forEach((planes, i) => {
    const order = pg.movesetorders[i];
    planes.forEach((q, j) => {
      let n = unit(toDisplay(q.b, q.c, q.d));
      let offset = q.a / (maxdist * Math.hypot(q.b, q.c, q.d));
      if (dot(refC, n) - offset > 0) {           // the reference piece is in this half-space: take the other one
        n = scale(n, -1);
        offset = -offset;
      }
      const inside = pieces.filter((p) => dot(p.centroid, n) > offset).length;
      if (inside === 0) return;                  // nothing to turn
      const base = `M${i}_${j}`;
      const region = { normal: n, offset };
      if (order === 2) {
        moves.push({ name: base, inverse: base, order, rotation: rotation(n, Math.PI), region });
      } else {
        moves.push({ name: base, inverse: `${base}'`, order, rotation: rotation(n, (2 * Math.PI) / order), region });
        moves.push({ name: `${base}'`, inverse: base, order, rotation: rotation(n, (-2 * Math.PI) / order), region });
      }
    });
  });

  return {
    format: "puzzle-geometry/1",
    name,
    title: title || name,
    source: { generator: "cubing.js PuzzleGeometry", version: VERSION, description: desc,
              reference_piece: pieces[ref].id, stickers_per_face: pg.stickersPerFace, display_scale: maxdist,
              move_set_orders: pg.movesetorders },
    colours: d3.faces.map((f) => ({ face: f.name })),
    pieces: pieces.map((p) => ({ id: p.id, orbit: p.orbit, centroid: p.centroid, vertices: p.vertices })),
    stickers: out,
    moves,
    checks: [],
  };
}

// A grid of "solid + cuts" descriptions: every solid and cut type, at depths that keep the cuts inside the solid,
// with one or two cut planes per axis.
function grid() {
  const depths = {
    f: [0, 0.2, 0.333333333333333, 0.5, 0.6, 0.7, 0.8],
    v: [0, 0.2, 0.4, 0.5, 0.6, 0.8],
    e: [0, 0.2, 0.4, 0.6, 0.8],
  };
  const out = [];
  for (const shape of ["c", "t", "o", "d", "i"]) {
    for (const cut of ["f", "v", "e"]) {
      for (const d of depths[cut]) out.push(`${shape} ${cut} ${d}`);
      for (const [a, b] of [[0.333333333333333, 0.8], [0.5, 0], [0.6, 0.2]]) out.push(`${shape} ${cut} ${b} ${cut} ${a}`);
    }
  }
  return out;
}

function slug(s) {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
}

function main() {
  const args = process.argv.slice(2);
  const get = (flag, dflt) => (args.includes(flag) ? args[args.indexOf(flag) + 1] : dflt);
  const outDir = get("--out", "../../data/corpus/pg");
  mkdirSync(outDir, { recursive: true });
  const jobs = [];
  if (args.includes("--named")) {
    for (const [name, desc] of Object.entries(getPG3DNamedPuzzles())) jobs.push([desc, `pg_${slug(name)}`, name]);
  }
  if (args.includes("--grid")) for (const desc of grid()) jobs.push([desc, `pgd_${slug(desc)}`, desc]);
  if (args.includes("--desc")) jobs.push([get("--desc"), `pgd_${slug(get("--name", get("--desc")))}`, get("--name", get("--desc"))]);
  const index = [];
  for (const [desc, name, title] of jobs) {
    try {
      const data = exportPuzzle(desc, name, title);
      writeFileSync(join(outDir, `${name}.json`), JSON.stringify(data));
      index.push({ name, title, description: desc, stickers: data.stickers.length, pieces: data.pieces.length,
                   moves: data.moves.length, file: `${name}.json` });
      console.log(`${name}: ${data.stickers.length} stickers, ${data.pieces.length} pieces, ${data.moves.length} moves`);
    } catch (err) {
      index.push({ name, title, description: desc, error: String(err && err.message ? err.message : err) });
      console.log(`${name}: FAILED ${err && err.message ? err.message : err}`);
    }
  }
  writeFileSync(join(outDir, "index.json"), JSON.stringify(index, null, 1));
}

main();
