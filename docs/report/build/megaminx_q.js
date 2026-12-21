// Megaminx Q-network summary, in the style of the project report (LaTeX look, booktabs tables).
// node megaminx_q.js <figdir> <datadir> <out.docx>
const fs = require("fs");
const path = require("path");
const lib = require("./lib");
const { d, P, H1, H2, B, FIG, TABLE, NOTE, runs } = lib;
const { Document, Packer, Footer, Paragraph, TextRun, PageNumber, AlignmentType, LevelFormat, FootnoteReferenceRun } = d;

const [figDir, dataDir, out] = process.argv.slice(2);
lib.setFigDir(figDir);
const J = (f) => JSON.parse(fs.readFileSync(path.join(dataDir, f), "utf8"));
const baseGpu = J("ladder_baseline_gpu.json"), qGpu = J("ladder_q_gpu.json");
const baseCpu = J("ladder_baseline_cpu_n10.json"), qCpu = J("ladder_q_cpu_int8.json");
const exp = J("onnx/export.json");

// ---- statistics -------------------------------------------------------------------------------------------------
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const sd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1)); };
const lens = (r) => r.rows.map((x) => x.length);
const secs = (r) => r.rows.map((x) => x.seconds);
const f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2);
function paired(a, b) {               // b - a over the same scrambles
  const n = Math.min(a.rows.length, b.rows.length);
  const dl = [...Array(n).keys()].map((i) => b.rows[i].length - a.rows[i].length);
  return { n, mean: mean(dl), se: sd(dl) / Math.sqrt(n), shorter: dl.filter((x) => x < 0).length,
           equal: dl.filter((x) => x === 0).length, longer: dl.filter((x) => x > 0).length };
}
const pG = paired(baseGpu, qGpu), pC = paired(baseGpu, qCpu);
const n10 = baseCpu.rows.length;
const qCpu10 = { rows: qCpu.rows.slice(0, n10) };
const sameCount = baseCpu.rows.filter((r, i) => r.length === baseGpu.rows[i].length).length;
const speedGpu = mean(secs(baseGpu)) / mean(secs(qGpu));
const speedCpu = mean(secs(baseCpu)) / mean(secs(qCpu10));
const ladderRow = (name, dev, r) => {
  const L = lens(r), S = secs(r);
  return [name, dev, `${r.rows.filter((x) => x.ok).length}/${r.rows.length}`, `${f1(mean(L))} (${f1(sd(L))})`,
          `${Math.min(...L)}–${Math.max(...L)}`, `${f2(mean(S))} (${f2(Math.max(...S))})`];
};
const perRung = (r, k) => mean(r.rows.map((x) => x.per_rung[k]));
const perRungDiff = (k) => {
  const dl = baseGpu.rows.map((x, i) => qGpu.rows[i].per_rung[k] - x.per_rung[k]);
  return `${mean(dl) >= 0 ? "+" : "−"}${f2(Math.abs(mean(dl)))} ± ${f2(sd(dl) / Math.sqrt(dl.length))}`;
};

// sizes (parameters counted from the checkpoints' weights)
const V = [2180104, 2512904, 3127304], Q = [700952, 865810, 1171982];
const rungs = ["h1_to_h2", "h2_to_h3", "h3_to_h4"];
const M = (n) => (n / 1e6).toFixed(2);
const MB = (b) => (b / 1e6).toFixed(2);
const sum = (a) => a.reduce((s, x) => s + x, 0);
const onnx = rungs.map((r) => exp[r].bytes), onnx8 = rungs.map((r) => exp[r].bytes_int8);

// ---- document ---------------------------------------------------------------------------------------------------
const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 240, line: 300 },
    children: [new TextRun({ text: "Megaminx Q Networks: Size, Speed and Length", size: 34 }),
               new FootnoteReferenceRun(1)] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Cube Solving Pipeline: results note", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 480 }, children: [new TextRun({ text: "21 December 2026", size: 24 })] }),

  H1("1. Summary"),
  ...TABLE("Headline numbers. Value ladder = the ladder's own value networks; Q ladder = the same ladder with each learned rung's value network replaced by a small Q network.", ["Quantity", "Value ladder", "Q ladder", "Change"], [
    ["Parameters in the learned rungs", `${M(sum(V))} M`, `${M(sum(Q))} M`, `${(sum(V) / sum(Q)).toFixed(1)}× fewer`],
    ["Weights on disk", `${MB(4 * sum(V))} MB (fp32)`, `${MB(sum(onnx8))} MB (int8 ONNX)`, `${(4 * sum(V) / sum(onnx8)).toFixed(1)}× smaller`],
    ["Solved, 100 deep scrambles", "100/100", "100/100", "none lost"],
    ["Mean solution length (moves)", f1(mean(lens(baseGpu))), f1(mean(lens(qGpu))), `+${f1(pG.mean)} ± ${f1(pG.se)} (+${f1(100 * pG.mean / mean(lens(baseGpu)))}%)`],
    ["Time per solve, GPU", `${f2(mean(secs(baseGpu)))} s`, `${f2(mean(secs(qGpu)))} s`, `${f1(speedGpu)}× faster`],
    [`Time per solve, CPU (4 threads)`, `${f1(mean(secs(baseCpu)))} s`, `${f2(mean(secs(qCpu10)))} s (int8)`, `${Math.round(speedCpu)}× faster`],
  ], [2.6, 1.6, 1.8, 2.0]),
  P(`The value ladder searches at its standard beam width of 4,096. The Q ladder searches at 1,024, so part of the speed-up comes from the narrower beam, and the length change is measured against the wider search. The CPU row uses the first ${n10} of the 100 scrambles for both ladders, because the value ladder takes about half a minute per solve on the CPU. Every other row uses all 100. On those ${n10} scrambles the value ladder averaged ${f1(mean(lens(baseCpu)))} moves on the CPU and ${f1(mean(lens({ rows: baseGpu.rows.slice(0, n10) })))} on the GPU (same length on ${sameCount} of ${n10}; small numerical differences change ties). Over all 100 scrambles the CPU Q ladder takes ${f2(mean(secs(qCpu)))} s per solve (max ${f2(Math.max(...secs(qCpu)))} s).`),

  H1("2. Setup"),
  B("**Puzzle:** Megaminx, face turns only (24 fifth-turn moves; the WCA bulk moves R++, D++ are not used), 1.0067 × 10^68 states, exported from the 3D model."),
  B("**Ladder:** the 4-rung subgroup chain `subgroup_m12_45`. Rung 0 is an exact table (2^17.6 cosets, 24 actions). Rungs 1–3 are learned: 16, 10 and 6 actions (2^73.1, 2^63.6, 2^71.6 states)."),
  B("**Value ladder (baseline):** one 512-wide, 3-block residual value network per learned rung, trained by DAVI. The search values every child of every beam state, at beam width 4,096 (the pipeline's standard setting)."),
  B("**Q ladder:** one 256-wide, 3-block network per learned rung with a V output and a Q output per action. One forward pass per beam state scores all its children. The best 4 × W children are then re-valued by the same network's V head and cut to the beam width W = 1,024. No value network is used at solve time."),
  B("**Training per rung:** 30 min distillation from the rung's value network, then 20 min fine-tuning on the Q network's own targets (value iteration and path labels). 50 min per rung, 2.5 h for all three, on one laptop GPU."),
  B("**Test:** the same 100 deep scrambles (acceptance seed 42) for every run. Lengths are in moves (fifth turns)."),

  H1("3. How much smaller the networks are"),
  ...TABLE("Network size per learned rung. Parameters are counted from the saved weights. Value networks are stored in fp32 (4 bytes per weight; their checkpoints also hold an optimizer state, not counted). ONNX files are the ones the browser loads.", ["Rung (actions)", "Value net\n512×3", "Q net\n256×3", "Ratio", "Q ONNX fp32", "Q ONNX int8", "int8 output error\nmean / max (moves)"],
    rungs.map((r, i) => [`${i + 1}: ${r} (${[16, 10, 6][i]})`, `${M(V[i])} M`, `${M(Q[i])} M`, `${(V[i] / Q[i]).toFixed(1)}×`,
      `${MB(onnx[i])} MB`, `${MB(onnx8[i])} MB`, `${f2(exp[r].mean_err_onnx_int8)} / ${f2(exp[r].max_err_onnx_int8)}`])
    .concat([["Total", `${M(sum(V))} M\n${MB(4 * sum(V))} MB`, `${M(sum(Q))} M`, `${(sum(V) / sum(Q)).toFixed(1)}×`, `${MB(sum(onnx))} MB`, `${MB(sum(onnx8))} MB`, ""]]),
    [1.7, 1.0, 0.9, 0.6, 1.0, 1.0, 1.4]),
  P("The rung-0 table (2.73 MB) is the same in both ladders. With it, the Q ladder's browser download is about 10.1 MB (int8). The int8 file is only 1.5× smaller than the fp32 one because the input embedding (50 slots × the rung's colour classes) and the small layers stay in full precision. The int8 output error is a fraction of a move. It does not change the solution length: CPU int8 and GPU fp32 differ by " + `${f2(mean(lens(qCpu)) - mean(lens(qGpu)))} moves on average.`),

  ...FIG("megaminx_q_fig1", "(a) Parameters per learned rung. (b) Seconds per solve, log scale; the CPU value-ladder bar is the mean of the first 10 scrambles. (c) Moves per rung on the same 100 scrambles, with the paired difference (Q − value) ± standard error."),
  H1("4. Effect on speed"),
  ...TABLE("Whole ladder, 100 deep scrambles (CPU value ladder: first 10). Length and time: mean (standard deviation) and mean (max).", ["Ladder", "Device", "Solved", "Moves", "Range", "Seconds per solve"], [
    ladderRow("Value ladder", "GPU", baseGpu),
    ladderRow("Q ladder", "GPU", qGpu),
    ladderRow("Value ladder", "CPU, 4 threads, fp32", baseCpu),
    ladderRow("Q ladder", "CPU, 4 threads, int8", qCpu),
  ], [1.3, 1.8, 0.8, 1.2, 0.8, 1.4]),
  P(`The Q ladder makes fewer network evaluations, and each one is cheaper. At each search step the value ladder values every child of its 4,096 beam states: 4,096 × 16, × 10 or × 6 rows, depending on the rung. The Q ladder makes one pass per beam state (1,024 rows) and then re-values the 4 × 1,024 best children (4,096 rows): 5,120 rows per step on every rung. In the rung tests (16 states per rung) the value network valued about 5.5 million rows per three-rung solve. The Q networks evaluated ${Math.round(qCpu.summary.rows_per_solve / 1000)} thousand rows per solve in the ladder test, about 15 times fewer. Each row also costs about a third as much, because the network is half as wide. On the CPU the network takes ${f2(qCpu.summary.network_seconds_per_solve)} s of the ${f2(mean(secs(qCpu)))} s per solve. The other ${f2(mean(secs(qCpu)) - qCpu.summary.network_seconds_per_solve)} s is the search itself (applying moves, sorting the beam). The GPU gain is smaller (${f1(speedGpu)}×) because a GPU values a large batch of children almost as fast as a small one.`),

  H1("5. Effect on solution length"),
  ...TABLE("Mean moves spent in each rung, same 100 scrambles, GPU. Difference = Q − value, paired by scramble, ± standard error.", ["Rung", "Value ladder", "Q ladder", "Difference"], [
    ["0 (table)", f2(perRung(baseGpu, 0)), f2(perRung(qGpu, 0)), "0 (same table)"],
    ...[1, 2, 3].map((k) => [`${k}: ${rungs[k - 1]}`, f2(perRung(baseGpu, k)), f2(perRung(qGpu, k)), perRungDiff(k)]),
    ["Whole solve", f2(mean(lens(baseGpu))), f2(mean(lens(qGpu))), `+${f2(pG.mean)} ± ${f2(pG.se)}`],
  ], [1.8, 1.4, 1.4, 1.8]),
  P(`Over the whole solve the Q ladder is ${f1(pG.mean)} moves longer (${f1(100 * pG.mean / mean(lens(baseGpu)))}%). Per scramble it is shorter on ${pG.shorter}, equal on ${pG.equal} and longer on ${pG.longer} of 100. Most of the gap is in rung 1, the rung with the most actions (16). Rung 2 shows no difference. The worst Q solve is ${Math.max(...lens(qGpu))} moves, against ${Math.max(...lens(baseGpu))} for the value ladder.`),
  ...TABLE("Effect of the 20-minute fine-tuning, rung tests (16 held-out start states per rung). The teacher is the rung's value network at beam 4,096; the Q network searches at beam 1,024.", ["Rung", "Teacher\n(beam 4,096)", "Q, after distillation", "Q, after fine-tuning", "Q / teacher"], [
    ["1: h1_to_h2", "31.81", "33.63", "33.00", "1.058 → 1.038"],
    ["2: h2_to_h3", "31.56", "32.75", "31.63", "1.038 → 1.002"],
    ["3: h3_to_h4", "40.63", "41.81", "40.44", "1.029 → 0.998"],
  ], [1.4, 1.2, 1.4, 1.4, 1.4]),
  P("Fine-tuning shortened every rung. After it, rungs 2 and 3 match their teacher searching four times wider, and rung 1 stays 3.8% longer."),

  H1("6. Status"),
  B("The three int8 ONNX networks (7.33 MB) and their rung files are exported in `data/qrung/megaminx/onnx/`."),
  B("They are not yet wired into the browser solver (`tools/browser_solver`). The CPU numbers above come from ONNX Runtime in Python, not from a browser."),
];

const F = lib.FONT;
const heading = (id, name, size, before, after, outline) => ({ id, name, basedOn: "Normal", next: "Normal", quickFormat: true,
  run: { font: F, size, bold: true, color: "000000" },
  paragraph: { spacing: { before, after, line: 240 }, keepNext: true, keepLines: true, outlineLevel: outline } });
const numbered = (ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.RIGHT,
  style: { paragraph: { indent: { left: 560, hanging: 300 } } } }] });
const doc = new Document({
  creator: "Cube Solving Pipeline", title: "Megaminx Q Networks: Size, Speed and Length",
  styles: {
    default: { document: { run: { font: F, size: 22, color: "000000" } } },
    paragraphStyles: [
      heading("Heading1", "Heading 1", 29, 420, 200, 0),
      heading("Heading2", "Heading 2", 24, 300, 140, 1),
      { id: "FootnoteText", name: "footnote text", basedOn: "Normal", run: { font: F, size: 18 }, paragraph: { spacing: { after: 0 } } },
    ],
  },
  footnotes: { 1: { children: [new Paragraph({ alignment: AlignmentType.JUSTIFIED, children: [new TextRun({ size: 18,
    text: "All runs on one laptop: NVIDIA RTX 5070 Ti laptop GPU (12 GB), 32 GB RAM, PyTorch for GPU runs, ONNX Runtime for CPU runs. Raw results: data/qrung/megaminx/ladder_*.json and the training logs *.out in the same folder." })] })] } },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 260 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "\u2013", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 960, hanging: 260 } } } } ] },
    numbered("steps") ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1800, bottom: 1440, left: 1800, footer: 720 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 22 })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("wrote", out, b.length); });
