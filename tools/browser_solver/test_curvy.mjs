// Check the JavaScript Curvy oracle against the Python one, then run the shape stage (masked Q* search) on the
// acceptance scrambles with onnxruntime-node on the CPU, replaying every solution through the oracle.
//
//   python scripts/export_curvy_browser.py          (writes the oracle tables and test vectors)
//   node test_curvy.mjs <onnx dir> [int8|fp32] [threads] [width] [rerank] [n] [restarts]
//   e.g. node test_curvy.mjs ../../data/qrung/curvy_copter_plus/onnx int8 4 2000 4 50 3
import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as ort from "onnxruntime-node";
import { CurvyOracle } from "./curvy_oracle.mjs";
import { makeHasher, solveShape } from "./masked_search.mjs";

const [dir, kind = "int8", threads = "4", width = "2000", rerank = "4", nArg = "50", widen = "3"] =
  process.argv.slice(2);
const header = JSON.parse(readFileSync(join(dir, "curvy_oracle.json"), "utf8"));
const oracle = new CurvyOracle(header, readFileSync(join(dir, "curvy_oracle.bin")));
const tests = JSON.parse(readFileSync(join(dir, "curvy_oracle_tests.json"), "utf8"));

// 1. the oracle against the Python answers
let bad = 0;
const t0 = performance.now();
for (let i = 0; i < tests.states.length; i++) {
  const s = Int16Array.from(tests.states[i]);
  const r = oracle.resolve(s);
  for (let t = 0; t < oracle.NTOK; t++) if (r[t] !== tests.resolve[i][t]) { bad++; break; }
  if (Number(oracle.isHomeShape(s)) !== tests.home_shape[i]) bad++;
  for (let t = 0; t < oracle.NTOK; t++) {
    const c = oracle.apply(s, r[t]);
    let sum = 0;
    for (let p = 0; p < oracle.P; p++) sum += (c[p] + 1) * (p + 1);
    if (sum !== tests.children_sum[i][t]) { bad++; break; }
  }
}
console.log(`oracle: ${tests.states.length} states, ${bad} mismatches against Python`);
if (bad) process.exit(1);
// speed of resolve alone
{
  const s = Int16Array.from(tests.scrambles[0]);
  const out = new Int16Array(oracle.NTOK);
  const n = 20000, t1 = performance.now();
  for (let i = 0; i < n; i++) oracle.resolve(s, out);
  console.log(`resolve: ${((performance.now() - t1) * 1000 / n).toFixed(1)} us per state`);
}

// 2. the shape stage on the scrambles
const model = join(dir, kind === "int8" ? "shape.int8.onnx" : "shape.onnx");
const session = await ort.InferenceSession.create(model, {
  intraOpNumThreads: Number(threads), interOpNumThreads: 1, executionProviders: ["cpu"],
});
const hasher = makeHasher(oracle.X);
const n = Math.min(Number(nArg), tests.scrambles.length);
console.log(`shape stage: ${model}; ${threads} threads, width ${width} (then ${widen} random restarts, then width 25000), rerank ${rerank}`);
const rows = [];
// CURVY_ONLY=6,44 runs only those scrambles
const only = process.env.CURVY_ONLY ? process.env.CURVY_ONLY.split(",").map(Number) : null;
for (let i = 0; i < n; i++) {
  if (only && !only.includes(i)) continue;
  const start = Int16Array.from(tests.scrambles[i]);
  const ts = performance.now();
  const res = await solveShape(ort, session, oracle, start, { width: Number(width), rerank: Number(rerank),
    restarts: Number(widen), wide: 25000, hasher });
  const ms = performance.now() - ts;
  let ok = false;
  if (res) {
    let s = start, legal = true;
    for (const m of res.moves) {
      if (!Array.from(oracle.resolve(s)).includes(m)) { legal = false; break; }
      s = oracle.apply(s, m);
    }
    ok = legal && oracle.isHomeShape(s);
  }
  rows.push({ ok, moves: res ? res.moves.length : null, ms, width: res ? res.width : null, restart: res ? res.restart : null });
  console.log(`  ${String(i).padStart(3)}: ${ok ? "ok  " : "FAIL"} ${res ? res.moves.length : "-"} moves  width ${res ? res.width : "-"} restart ${res ? res.restart : "-"}  ` +
    `${(ms / 1000).toFixed(2)} s  valued ${res ? res.valued : 0}`);
}
const ok = rows.filter((r) => r.ok);
const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
console.log(JSON.stringify({ n: rows.length, solved: ok.length, mean_moves: mean(ok.map((r) => r.moves)),
  mean_seconds: mean(rows.map((r) => r.ms)) / 1000, max_seconds: Math.max(...rows.map((r) => r.ms)) / 1000,
  restarted: rows.filter((r) => r.restart > 0).length, widened: rows.filter((r) => r.restart === -1).length, width: Number(width),
  rerank: Number(rerank), kind, threads: Number(threads), oracle_check_ms: performance.now() - t0 }));
