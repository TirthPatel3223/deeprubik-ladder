// The ladders without a limit on the size of a rung, in the style of the project report.
// node unlimited_rungs.js <data.json from unlimited_rungs_data.py> <out.docx>
const fs = require("fs");
const lib = require("./lib");
const { d, P, H1, H2, B, TABLE } = lib;
const { Document, Packer, Footer, Paragraph, TextRun, PageNumber, AlignmentType, LevelFormat } = d;

const [data, out] = process.argv.slice(2);
const { rows, stats } = JSON.parse(fs.readFileSync(data, "utf8"));
const E = (x) => (x < 0.05 ? "1" : `10^${x.toFixed(1)}`);
const by = Object.fromEntries(rows.map((r) => [r.id, r]));
const n = stats.puzzles;
const [table, single, trained, b50, b100, more] = stats.bands;
const beyond = [b50, b100, more].reduce((a, b) => [a[0] + b[2], a[1] + b[3]], [0, 0]);
const all = rows.flatMap((r) => r.rungs.map((q, i) => ({ ...q, title: r.title, i: i + 1 }))).sort((a, b) => b.size - a.size);
const uncertified = rows.filter((r) => !r.certified).map((r) => r.title);
const peta = by.petaminx;

const SECTIONS = ["Standard cubes", "Dodecahedral puzzles", "Mixup cubes and Square-1", "Gear puzzles", "Skewbs, copters and other puzzles", "Cuboids"];
function catalogue(name) {
  const mine = rows.filter((r) => r.section === name).sort((a, b) => a.title.localeCompare(b.title, "en", { numeric: true }));
  const lines = mine.flatMap((r) => r.rungs.map((q, i) => [i ? "" : r.title, i ? "" : E(r.all), i ? "" : String(r.now), String(i + 1), q.pieces, E(q.size)]));
  return [H2(name), ...TABLE(`${name}: ${mine.length} puzzles.`,
    ["Puzzle", "All states", "Rungs now", "Rung", "Pieces it solves", "Size"], lines, [2.7, 0.95, 0.75, 0.6, 3.2, 0.95], { sup: 25, block: (r) => r[0] !== "" })];
}

const title = "Ladders Without a Limit on Rung Size";
const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 240, line: 300 }, children: [new TextRun({ text: title, size: 34 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: `Cube Solving Pipeline: rungs and their sizes for ${n} puzzles`, size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 480 }, children: [new TextRun({ text: "22 December 2026", size: 24 })] }),

  H1("1. Summary"),
  P(`If a rung could be of any size, no group of pieces would be split, and all groups of one type would be solved together. The ${n} ladders would then have **${stats.then} rungs instead of ${stats.now}**, and none would have more than ${stats.per[stats.per.length - 1][0]}. ${stats.fewer} puzzles would get a shorter list of rungs; for the other ${stats.same} the number stays the same.`),
  P(`The price is size. **${beyond[0]} rungs on ${beyond[1]} puzzles would be larger than 10^${stats.trained.toFixed(1)}**, the largest rung that has been trained so far in a solver that passed its test. The Petaminx shows both sides: it goes from ${peta.now} rungs to ${peta.rungs.length}, but its centres become one rung of ${E(Math.max(...peta.rungs.map((q) => q.size)))} states.`),
  ...TABLE("Rungs by size. The last column counts each puzzle once, by its largest rung.", ["Size of the rung", "What is known about that size", "Rungs", "Puzzles"], [
    [`up to 10^${table[1].toFixed(1)}`, "solved by an exact table, no network", table[2], table[3]],
    [`10^${single[0].toFixed(1)} to 10^${single[1].toFixed(1)}`, "under the limit for rungs on single moves (2^64)", single[2], single[3]],
    [`10^${trained[0].toFixed(1)} to 10^${trained[1].toFixed(1)}`, "some rungs of this size have been trained", trained[2], trained[3]],
    [`10^${b50[0].toFixed(1)} to 10^50`, "larger than any that has been trained", b50[2], b50[3]],
    ["10^50 to 10^100", "larger than any that has been trained", b100[2], b100[3]],
    ["over 10^100", "larger than any that has been trained", more[2], more[3]],
  ].map((r) => r.map(String)), [2.2, 4, 0.8, 0.9], { sup: 25 }),
  ...TABLE("The 20 largest rungs.", ["Puzzle", "Rung", "Pieces it solves", "Size"], all.slice(0, 20).map((q) => [q.title, String(q.i), q.pieces, E(q.size)]), [3.2, 0.6, 3.6, 1], { sup: 25 }),

  H1("2. How the rungs were made"),
  B("**Rules.** The rungs come from the designer of the shared ladders with its three size limits switched off: 2^64 states for the first rung, 2^66.5 for one group of pieces and 2^80 for a rung on macros. All other rules are as before. Each puzzle keeps the order of piece types of its present ladder."),
  B("**One rung per type of piece.** With no limit, groups of the same type share a rung. On the Petaminx, 12 groups of 60 centres are one rung. Pieces of different groups can never change places."),
  B("**Small rungs together.** Neighbouring rungs that fit one exact table together (10^7.1 states) are one rung, also if they are of two types."),
  B("**Size.** The size of a rung is the number of positions that look different and can still occur when the earlier rungs are solved. It is counted exactly from the puzzle's moves, so parities and gears that are tied to other pieces are taken into account. The sizes of a puzzle's rungs multiply to its number of states."),
  B(`**Check.** The product agrees with the separately certified number of states on ${n - uncertified.length} puzzles. ${uncertified.join(", ")} have no certificate to compare with.`),
  B("**One piece fewer.** Where the moves can turn the whole puzzle, one piece is held still, as on the Kilominx, which has 19 corners here and not 20."),
  B("**Puzzles that change shape.** The rungs are those of the solved shape, with the states that the known loops reach."),
  B("**What this is not.** These are plans. No macros were looked for, no solution lengths estimated and nothing was trained, so a rung listed here is not known to be practical."),
  ...TABLE("Names of the pieces.", ["Name", "Meaning"], [
    ["corners", "show on three faces or more, and can twist in place"],
    ["fixed corners", "show on three faces; the place decides how they are turned"],
    ["edges", "show on two faces, and can flip in place"],
    ["wings", "show on two faces; the place decides how they are turned"],
    ["centres", "show on one face, and several look alike"],
    ["face pieces", "show on one face, and all look different"],
    ["gears", "show on one face, all look different, and turn in place"],
    ["side blocks", "show on four faces or more, and do not turn in place"],
    ["turning pieces", "stay in one place and only turn"],
  ], [1.4, 5]),
  P("Pieces that cannot be solved apart, such as a gear and the piece it sits on, are listed under one name."),

  H1("3. Every puzzle"),
  P("*All states* is the number of positions of the puzzle, *Rungs now* the number of rungs of its present ladder. The rungs are listed in the order in which they are solved."),
  ...SECTIONS.flatMap(catalogue),
];

const F = lib.FONT;
const heading = (id, name, size, before, after, outline) => ({ id, name, basedOn: "Normal", next: "Normal", quickFormat: true,
  run: { font: F, size, bold: true, color: "000000" },
  paragraph: { spacing: { before, after, line: 240 }, keepNext: true, keepLines: true, outlineLevel: outline } });
const doc = new Document({
  creator: "Cube Solving Pipeline", title,
  styles: { default: { document: { run: { font: F, size: 22, color: "000000" } } },
            paragraphStyles: [heading("Heading1", "Heading 1", 29, 420, 200, 0), heading("Heading2", "Heading 2", 24, 300, 140, 1)] },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 560, hanging: 260 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1800, bottom: 1440, left: 1800, footer: 720 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 22 })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("wrote", out, b.length); });
