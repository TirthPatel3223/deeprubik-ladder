// Q networks for browser solving: four puzzles. Same look as the project report (LaTeX style, booktabs tables).
// NODE_PATH=<dir with docx> node q_networks.js <figdir> <data/qrung> <out.docx>
const fs = require("fs");
const path = require("path");
const lib = require("./lib");
const { d, P, H1, H2, B, FIG, TABLE } = lib;
const { Document, Packer, Footer, Paragraph, TextRun, PageNumber, AlignmentType, LevelFormat, FootnoteReferenceRun } = d;

const [figDir, qDir, out] = process.argv.slice(2);
lib.setFigDir(figDir);
const J = (f) => { const p = path.join(qDir, f); return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null; };

// ---- the four puzzles -------------------------------------------------------------------------------------------
// V: value-network parameters per learned rung, Q: Q-network parameters (counted from the checkpoints' weights).
const PUZ = [
  { key: "megaminx", name: "Megaminx", metric: "moves",
    ladder: "4 rungs: 1 table, 3 learned", rungs: ["h1_to_h2", "h2_to_h3", "h3_to_h4"], actions: [16, 10, 6],
    vShape: ["512×3", "512×3", "512×3"], qShape: "256×3",
    V: [2180104, 2512904, 3127304], Q: [700952, 865810, 1171982],
    fp32: [2777887, 3437317, 4662007], int8: [1592135, 2256176, 3483938],
    err: [[0.12, 0.66], [0.09, 0.39], [0.44, 1.49]],
    base: "beam 4,096", q: "beam 1,024, re-rank 4", n: "100", training: "30 min distillation + 20 min self fine-tuning per rung" },
  { key: "tangram", name: "Tangram Cube Extreme", metric: "steps",
    ladder: "3 rungs: 1 table (frame), 2 learned", rungs: ["large", "small"], actions: [163, 192],
    vShape: ["1000×4", "1000×4"], qShape: "512×4",
    V: [8364001, 8196001], Q: [2376365, 2305226],
    fp32: [9435009, 9150261], int8: [2900580, 2571288], err: [[0.07, 0.58], [0.10, 2.36]],
    base: "beam 4,096", q: "beam 2,048, re-rank 4", n: "50", training: "30 min distillation + self fine-tuning per rung" },
  { key: "maltese", name: "Maltese Gear Cube", metric: "quarter turns",
    ladder: "5 rungs: 3 tables, 2 learned", rungs: ["gear_col", "ring"], actions: [376, 72],
    vShape: ["1000×4", "1000×3"], qShape: "512×4",
    V: [8172001, 6994001], Q: [2387330, 2655314],
    fp32: [9478677, 10550562], int8: [2617082, 4155908], err: [null, [0.25, 1.41]],
    base: "beam 4,096", q: "beam 1,024, re-rank 16, re-check 3.0", n: "50", training: "distillation only (gear_col with 5× more gradient steps)" },
  { key: "curvy", name: "Curvy Copter Plus", metric: "moves",
    ladder: "shape rung (learned) + 5-rung home ladder (2 learned)", rungs: ["shape", "orbit14_full", "orbit13_full"], actions: ["≈10 legal", 473, 128],
    vShape: ["1000×4", "512×3", "512×3"], qShape: "512×4",
    V: [8742010, 1657857, 1657857], Q: [2495534, 2437091, 2260106],
    fp32: [9911842, 9677721, 8969781], int8: [3572484, 2667134, 2489112], err: [[0.17, 0.80], [0.14, 0.81], [0.63, 3.44]],
    base: "shape beam 2,000; home beam 4,096", q: "shape beam 1,000; home beam 1,024; re-rank 4", n: "20", training: "distillation only" },
];
for (const p of PUZ) {
  p.runs = { baseGpu: J(`mem/${p.key}_base_gpu.json`), qGpu: J(`mem/${p.key}_q_gpu.json`),
             baseCpu: J(`mem/${p.key}_base_cpu.json`), qCpu: J(`mem/${p.key}_q_cpu.json`) };
}

// ---- helpers ----------------------------------------------------------------------------------------------------
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const median = (a) => { const b = [...a].sort((x, y) => x - y), n = b.length; return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2; };
const sd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1)); };
const sum = (a) => a.reduce((s, x) => s + x, 0);
const f0 = (x) => Math.round(x).toLocaleString("en-US"), f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2);
const M = (n) => (n / 1e6).toFixed(2), MB = (b) => (b / 1e6).toFixed(2);
const sgn = (x, f = f1) => (x >= 0 ? "+" : "−") + f(Math.abs(x));
const lenOf = (r) => (r.length !== undefined ? r.length : r.moves);
const ok = (run) => run.rows.filter((r) => r.ok);
const L = (run) => ok(run).map(lenOf);
const S = (run) => run.rows.map((r) => r.seconds);
const meanS = (run) => mean(S(run));
const NA = "–";
function paired(a, b) {
  const n = Math.min(a.rows.length, b.rows.length);
  const dl = [];
  for (let i = 0; i < n; i++) if (a.rows[i].ok && b.rows[i].ok) dl.push(lenOf(b.rows[i]) - lenOf(a.rows[i]));
  return { n: dl.length, mean: mean(dl), se: sd(dl) / Math.sqrt(dl.length),
           shorter: dl.filter((x) => x < 0).length, equal: dl.filter((x) => x === 0).length, longer: dl.filter((x) => x > 0).length };
}
const ram = (run) => (run ? run.summary.ram_peak_mb : null);
const gb = (mb) => (mb / 1024).toFixed(2);
const solvedStr = (run) => `${ok(run).length}/${run.rows.length}`;
const cpuSpeed = (p) => {           // value CPU against Q CPU on the same scrambles (the value run covers the first few)
  const { baseCpu, qCpu } = p.runs;
  if (!baseCpu || !qCpu) return null;
  const n = baseCpu.rows.length;
  return mean(S(baseCpu)) / mean(qCpu.rows.slice(0, n).map((r) => r.seconds));
};

// ---- tables -----------------------------------------------------------------------------------------------------
const headline1 = PUZ.map((p) => {
  const pr = paired(p.runs.baseGpu, p.runs.qGpu);
  return [p.name, `${M(sum(p.V))} M → ${M(sum(p.Q))} M (${(sum(p.V) / sum(p.Q)).toFixed(1)}×)`,
          `${MB(4 * sum(p.V))} → ${MB(sum(p.int8))} MB`,
          `${f1(mean(L(p.runs.baseGpu)))} → ${f1(mean(L(p.runs.qGpu)))} (${sgn(100 * pr.mean / mean(L(p.runs.baseGpu)))}%)`];
});
const headline2 = PUZ.map((p) => {
  const r = p.runs, sp = cpuSpeed(p);
  return [p.name, `${f2(meanS(r.baseGpu))} → ${f2(meanS(r.qGpu))} s`,
          r.baseCpu ? `${f1(meanS(r.baseCpu))} → ${f2(meanS(r.qCpu))} s (${sp >= 10 ? Math.round(sp) : f1(sp)}×)` : `${NA} → ${f2(meanS(r.qCpu))} s`,
          r.baseCpu ? `${gb(ram(r.baseCpu))} → ${gb(ram(r.qCpu))} GB` : `${NA} → ${gb(ram(r.qCpu))} GB`];
});

const setupRows = PUZ.map((p) => [p.name, p.metric, p.ladder, p.vShape.join(", "), p.qShape, p.base, p.q, p.n]);

const sizeRows = [];
for (const p of PUZ) p.rungs.forEach((r, i) => sizeRows.push([
  i === 0 ? p.name : "", `${r} (${p.actions[i]})`, `${M(p.V[i])} M\n${p.vShape[i]}`, `${M(p.Q[i])} M\n${p.qShape}`,
  `${(p.V[i] / p.Q[i]).toFixed(1)}×`, `${MB(p.fp32[i])}`, `${MB(p.int8[i])}`, p.err[i] ? `${f2(p.err[i][0])} / ${f2(p.err[i][1])}` : NA]));

const speedRows = [];
for (const p of PUZ) {
  const r = p.runs;
  const row = (label, dev, run) => (run ? [label, dev, solvedStr(run), `${f1(mean(L(run)))} (${f1(sd(L(run)))})`,
    f2(meanS(run)), f2(median(S(run))), f2(Math.max(...S(run)))] : null);
  [[`${p.name}, value`, "GPU", r.baseGpu], ["Q", "GPU", r.qGpu], ["value", "CPU", r.baseCpu], ["Q", "CPU int8", r.qCpu]]
    .forEach(([a, b, c]) => { const x = row(a, b, c); if (x) speedRows.push(x); });
}

const memRows = [];
for (const p of PUZ) {
  const r = p.runs;
  [[`${p.name}, value`, "GPU", r.baseGpu], ["Q", "GPU", r.qGpu], ["value", "CPU", r.baseCpu], ["Q", "CPU int8", r.qCpu]]
    .forEach(([a, b, run]) => { if (!run) return; const s = run.summary;
      memRows.push([a, b, f0(s.ram_loaded_mb), f0(s.ram_peak_mb), f0(s.ram_peak_mb - s.ram_loaded_mb),
                    s.gpu_peak_allocated_mb !== undefined ? f0(s.gpu_peak_allocated_mb) : NA]); });
}

const lengthRows = PUZ.map((p) => {
  const g = paired(p.runs.baseGpu, p.runs.qGpu), c = paired(p.runs.baseGpu, p.runs.qCpu);
  const base = mean(L(p.runs.baseGpu));
  return [p.name, `${g.n}`, f1(base), `${sgn(g.mean)} ± ${f1(g.se)} (${sgn(100 * g.mean / base)}%)`, `${g.shorter} / ${g.equal} / ${g.longer}`,
          `${sgn(c.mean)} ± ${f1(c.se)}`];
});

const rungTestRows = [
  ["Megaminx", "h1_to_h2 (16)", "31.81", "33.63 → 33.00", "1.058 → 1.038", "fine-tuned"],
  ["", "h2_to_h3 (10)", "31.56", "32.75 → 31.63", "1.038 → 1.002", "fine-tuned"],
  ["", "h3_to_h4 (6)", "40.63", "41.81 → 40.44", "1.029 → 0.998", "fine-tuned"],
  ["Tangram Cube Extreme", "large (163)", "47.38", "50.13 → 48.75", "1.059 → 1.030", "fine-tuned"],
  ["", "small (192)", "40.63", "41.25 → 40.63", "1.016 → 1.000", "fine-tuned"],
  ["Maltese Gear Cube", "gear_col (376)", "93.88", "179.6 → 110.9", "1.99 → 1.19", "re-rank 4 → 16"],
  ["", "ring (72)", "246.75", "504.8 → 271.5", "2.05 → 1.12", "re-rank 4 → 16, retrained"],
  ["Curvy Copter Plus", "shape (≈10)", "15.19", "15.13", "1.008", "15/16 solved in the test"],
  ["", "orbit14_full (473)", "48.63", "50.13", "1.029", ""],
  ["", "orbit13_full (128)", "203.25", "204.00", "1.004", ""],
];

const mg = PUZ[0].runs;
const megaPerRung = [0, 1, 2, 3].map((k) => {
  const dl = mg.baseGpu.rows.map((x, i) => mg.qGpu.rows[i].per_rung[k] - x.per_rung[k]);
  return [k === 0 ? "0 (table)" : `${k}: ${PUZ[0].rungs[k - 1]}`, f2(mean(mg.baseGpu.rows.map((x) => x.per_rung[k]))),
          f2(mean(mg.qGpu.rows.map((x) => x.per_rung[k]))), k === 0 ? "0 (same table)" : `${sgn(mean(dl), f2)} ± ${f2(sd(dl) / Math.sqrt(dl.length))}`];
});

// ---- document ---------------------------------------------------------------------------------------------------
const nCpu = PUZ.map((p) => (p.runs.baseCpu ? `${p.runs.baseCpu.rows.length} (${p.name})` : null)).filter(Boolean).join(", ");
const totV = sum(PUZ.map((p) => sum(p.V))), totQ = sum(PUZ.map((p) => sum(p.Q)));
const curvy = PUZ[3].runs;

const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 240, line: 300 },
    children: [new TextRun({ text: "Q Networks for Browser Solving: Four Puzzles", size: 34 }), new FootnoteReferenceRun(1)] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Cube Solving Pipeline: results note", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 480 }, children: [new TextRun({ text: "21 December 2026", size: 24 })] }),

  H1("1. Summary"),
  ...TABLE("Size and solution length. Value = the ladder's own value networks; Q = the same ladder with each learned rung's value network replaced by a Q network. Arrows read value → Q. Length: mean over the same scrambles, GPU runs.",
    ["Puzzle", "Parameters (learned rungs)", "Weights: fp32 → int8", "Solution length"], headline1, [1.7, 2.2, 1.6, 2.0]),
  ...TABLE("Time per solve and peak RAM of the whole process. CPU: 4 threads, Q networks in int8 ONNX. The value ladder on the CPU was timed on the first few scrambles only (see Section 4); the speed-up compares the same scrambles.",
    ["Puzzle", "Seconds, GPU", "Seconds, CPU", "Peak RAM, CPU"], headline2, [1.7, 1.6, 2.3, 1.7]),
  P(`Across the four puzzles the learned rungs shrink from ${M(totV)} M to ${M(totQ)} M parameters (${(totV / totQ).toFixed(1)}×). Every Q ladder solves every test scramble. The Megaminx, Tangram and Curvy Copter Plus Q ladders are 0.4% to 2.1% longer than their value ladders; the Maltese is the exception, 14.5% longer (Section 6).`),

  H1("2. Setup"),
  B("**Value ladder (baseline):** each learned rung has a value network trained by DAVI. The search values every child of every beam state."),
  B("**Q ladder:** each learned rung has one network with a V output and a Q output per action. One forward pass per beam state scores all its children. The best κ × W children (κ = re-rank) are then re-valued by the same network's V head and cut to the beam width W. No value network is used at solve time; table rungs are unchanged."),
  B("**Training:** each Q network is distilled from its rung's value network; some are then fine-tuned on their own targets (value iteration and path labels). Table 7 gives each rung's result."),
  B("**CPU runs** use the CPU cores only (4 threads), never a GPU, integrated or not: ONNX Runtime with only its CPU execution provider for the Q networks, PyTorch with CUDA hidden for the value networks and the search. GPU runs use the NVIDIA laptop GPU through PyTorch."),
  B("**Test:** for each puzzle the same deep scrambles for every run (Megaminx: acceptance seed 42; Tangram and Maltese: seed 1; Curvy: the first 20 of its fixed scramble set)."),
  B("**Memory:** the peak working set of the whole Python process (Windows), which includes Python, PyTorch, ONNX Runtime, the table rungs and the search. \"Loaded\" is the RAM after the solver is loaded and before the first solve; \"added\" is peak minus loaded, the part the solving itself takes. GPU: the most PyTorch allocated on the GPU at once."),
  ...TABLE("Per-puzzle settings.", ["Puzzle", "Length in", "Ladder", "Value nets", "Q nets", "Value search", "Q search", "Scrambles"],
    setupRows, [1.3, 0.9, 1.6, 0.9, 0.6, 1.1, 1.3, 0.7]),

  H1("3. Network size"),
  ...TABLE("Network size per learned rung (actions in brackets). Parameters are counted from the saved weights. ONNX files are the ones a browser would load, in MB. The int8 error is the mean / max absolute difference of the outputs from fp32, in the puzzle's length unit.",
    ["Puzzle", "Rung (actions)", "Value net", "Q net", "Ratio", "ONNX fp32", "ONNX int8", "int8 error"],
    sizeRows, [1.4, 1.5, 0.9, 0.9, 0.6, 0.8, 0.8, 0.9]),
  P(`Megaminx, Tangram and Maltese Q networks are 2.6× to 3.6× smaller per rung. The Curvy Copter Plus home rungs are the exception: their value networks were already small (512×3, 1.66 M), and their Q networks (512×4) are larger, ${M(PUZ[3].Q[1])} M and ${M(PUZ[3].Q[2])} M. The Curvy total still shrinks because the shape rung goes from 8.74 M to 2.50 M. Weights in int8 are 2.5× to 3.6× smaller than in fp32, but only 1.3× to 1.7× for the Megaminx, whose small networks are dominated by the input embedding, which stays in full precision.`),

  H1("4. Speed"),
  ...TABLE(`Whole solver. Length: mean (standard deviation); time: seconds per solve. Value ladders on the CPU were timed on the first ${nCpu} scrambles, because each solve takes minutes.`,
    ["Puzzle, ladder", "Device", "Solved", "Length", "Mean s", "Median s", "Max s"], speedRows, [2.3, 0.9, 0.7, 1.2, 0.8, 0.8, 0.8], { split: true }),
  P(`The Q ladder makes far fewer network evaluations: one pass per beam state plus κ × W re-valued children per step, instead of every child of every beam state (16 to 473 actions per state). For the Megaminx, Tangram and Maltese on the CPU this turns half a minute to ten minutes per solve into one to ten seconds. The GPU gain is smaller, because a GPU values a large batch of children almost as fast as a small one.`),
  P(`The Curvy Copter Plus needs medians as well as means. On both solvers a few scrambles fail the shape search at its first width and are searched again 5 and 25 times wider, and on the CPU those few dominate the mean. Scramble 6 is the hardest for both: on the CPU it took the value solver ${f0(Math.max(...S(curvy.baseCpu)))} s and the Q solver ${f0(Math.max(...S(curvy.qCpu)))} s. On the same ${curvy.baseCpu.rows.length} scrambles the value solver took ${f1(meanS(curvy.baseCpu))} s per solve (median ${f1(median(S(curvy.baseCpu)))} s) and the Q solver ${f1(meanS(curvy.qCpu))} s (median ${f1(median(S(curvy.qCpu)))} s): ${f1(meanS(curvy.baseCpu) / meanS(curvy.qCpu))}× faster by mean, ${f1(median(S(curvy.baseCpu)) / median(S(curvy.qCpu)))}× by median. Most of the Q solver's CPU time is the shape-rung oracle (legal moves and turns), which is written for the GPU: the Q networks take ${f2(curvy.qCpu.summary.network_seconds_per_solve)} s of the ${f2(meanS(curvy.qCpu))} s. The browser uses a sparse JavaScript port of that oracle and starts the shape search at width 2,000 with random restarts before widening. Run with native ONNX Runtime in Node on the same laptop, that shape stage solves 50 of 50 scrambles in 14.56 moves and 1.44 s on average (47 on the first try, 2 after a restart, 1 at width 25,000 in 23.6 s; peak 1.67 GB). It has not yet been timed in a browser, where ONNX Runtime runs as WebAssembly.`),

  H1("5. Peak memory"),
  ...TABLE("RAM of the whole Python process in MB: after loading, at its peak, and added by solving (peak − loaded); GPU memory allocated by PyTorch at its peak.",
    ["Puzzle, ladder", "Device", "RAM loaded", "RAM peak", "Added by solving", "GPU peak"], memRows, [2.4, 1.0, 1.0, 1.0, 1.3, 1.0], { split: true }),
  P("On the CPU the Tangram and Maltese value ladders need about 4 GB at their peak, because they value every child of a 4,096-state beam in each network call; their Q ladders peak at 1.1 and 1.8 GB, since they value only κ × W children per step. The Curvy Copter Plus value solver peaks at 5.0 GB and its Q solver at 2.3 GB. For the Megaminx the difference is smaller (its rungs have 6 to 16 actions). On the GPU, the Q ladders need 5 to 20 times less GPU memory."),

  H1("6. Solution length"),
  ...TABLE("Length change of the Q ladder, paired by scramble against the value ladder on the GPU (± standard error). Shorter / equal / longer: number of scrambles.",
    ["Puzzle", "Pairs", "Value ladder", "Q − value, GPU", "Shorter / equal / longer", "Q (CPU int8) − value"], lengthRows, [1.6, 0.6, 1.0, 1.7, 1.5, 1.5]),
  ...TABLE("Rung tests: 16 held-out start states per rung. The teacher is the rung's value network at beam 4,096 (Curvy shape: 2,000); the Q network searches at its own setting. Arrows: after distillation → after fine-tuning, or the re-rank change shown in the last column.",
    ["Puzzle", "Rung (actions)", "Teacher", "Q network", "Q / teacher", "Note"], rungTestRows, [1.6, 1.4, 0.8, 1.3, 1.2, 1.7]),
  P("Fine-tuning on the network's own targets shortened every rung it was tried on. After it, three of the five fine-tuned rungs match a teacher searching two to four times wider (within 0.2%), and the other two are 3.0% and 3.8% longer. The Maltese gear rungs have the most actions (376 on gear_col), and there Q's ranking of moves is the weak part: at re-rank 4 the solutions are twice the teacher's length. Re-ranking 16 children per beam state and searching again when a rung's cost exceeds 3 × V(start) brings this to 1.19× and 1.12×. Longer training at re-rank 16 did not help gear_col further."),
  P(`Curvy Copter Plus: the shape stage takes ${f2(mean(curvy.qGpu.rows.map((r) => r.shape_moves)))} moves with Q against ${f2(mean(curvy.baseGpu.rows.map((r) => r.shape_moves)))} with the value network (equal on ${curvy.qGpu.rows.filter((r, i) => r.shape_moves === curvy.baseGpu.rows[i].shape_moves).length} of ${curvy.qGpu.rows.length} scrambles, never shorter); the home ladder takes ${f1(mean(curvy.qGpu.rows.map((r) => r.moves - r.shape_moves)))} against ${f1(mean(curvy.baseGpu.rows.map((r) => r.moves - r.shape_moves)))}.`),
  H2("6.1 Megaminx per rung"),
  ...TABLE("Megaminx: mean moves in each rung, same 100 scrambles, GPU. Difference = Q − value, paired, ± standard error.",
    ["Rung", "Value ladder", "Q ladder", "Difference"], megaPerRung, [1.8, 1.4, 1.4, 1.8]),
  ...FIG("q_networks_fig1", "(a) Parameters in the learned rungs. (b) Seconds per solve on the CPU, log scale (value ladders: mean of the first few scrambles). (c) Peak RAM of the whole process on the CPU. (d) Change in solution length, paired on the same scrambles (GPU), ± standard error."),

  H1("7. Status"),
  B("The int8 ONNX networks of all four puzzles are exported, one folder per puzzle: `data/qrung/<puzzle>/onnx/`."),
  B("The JavaScript Q search (`tools/browser_solver`) matches the Python search exactly and runs the Tangram and the Curvy shape stage. The Megaminx and Maltese networks are not yet wired into it. The CPU numbers above come from ONNX Runtime in Python, not from a browser."),
];

const F = lib.FONT;
const heading = (id, name, size, before, after, outline) => ({ id, name, basedOn: "Normal", next: "Normal", quickFormat: true,
  run: { font: F, size, bold: true, color: "000000" },
  paragraph: { spacing: { before, after, line: 240 }, keepNext: true, keepLines: true, outlineLevel: outline } });
const doc = new Document({
  creator: "Cube Solving Pipeline", title: "Q Networks for Browser Solving: Four Puzzles",
  styles: {
    default: { document: { run: { font: F, size: 22, color: "000000" } } },
    paragraphStyles: [
      heading("Heading1", "Heading 1", 29, 420, 200, 0),
      heading("Heading2", "Heading 2", 24, 300, 140, 1),
      { id: "FootnoteText", name: "footnote text", basedOn: "Normal", run: { font: F, size: 18 }, paragraph: { spacing: { after: 0 } } },
    ],
  },
  footnotes: { 1: { children: [new Paragraph({ alignment: AlignmentType.JUSTIFIED, children: [new TextRun({ size: 18,
    text: "All runs on one laptop: NVIDIA RTX 5070 Ti laptop GPU (12 GB), 32 GB RAM; PyTorch for GPU runs, ONNX Runtime for CPU runs (GPU hidden). Raw results: data/qrung/mem/*.json; training logs: data/qrung/<puzzle>/*.out." })] })] } },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 260 } } } } ] } ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1800, bottom: 1440, left: 1800, footer: 720 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 22 })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("wrote", out, b.length); });
