// Run the JavaScript Q* search (qsearch.mjs) with onnxruntime-node on a rung's held-out start states.
//
//   cd tools/browser_solver && npm install
//   node test_qsearch.mjs <onnx dir> <stem> [int8|fp32] [threads] [width] [rerank] [recheck]
//   e.g. node test_qsearch.mjs ../../data/qrung/tangram_extreme/onnx large int8 4
//
// Every solution is replayed with the rung's tables and must end at the goal. Prints the cost and time per state.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as ort from "onnxruntime-node";
import { Rung, qSearch, solveRung } from "./qsearch.mjs";

const [dir, stem, kind = "int8", threads = "4", width = "1024", rerank = "4", recheck = ""] = process.argv.slice(2);
const rung = new Rung(JSON.parse(readFileSync(join(dir, `${stem}.rung.json`), "utf8")));
const starts = JSON.parse(readFileSync(join(dir, `${stem}.test_starts.json`), "utf8"));
const model = join(dir, kind === "int8" ? `${stem}.int8.onnx` : `${stem}.onnx`);
const session = await ort.InferenceSession.create(model, {
  intraOpNumThreads: Number(threads), interOpNumThreads: 1, executionProviders: ["cpu"],
});
console.log(`rung ${rung.name}: ${rung.S} slots, ${rung.A} actions; ${model}; ${threads} threads, width ${width}, rerank ${rerank}`);
const rows = [];
for (let i = 0; i < starts.length; i++) {
  const start = Uint8Array.from(starts[i]);
  const t0 = performance.now();
  let res = null;
  try {
    res = await (recheck ? solveRung : qSearch)(ort, session, rung, start, { width: Number(width), rerank: Number(rerank),
      recheck: recheck ? Number(recheck) : null,
      deadline: performance.now() + 60000, now: () => performance.now() });
  } catch (e) { res = null; }
  const ms = performance.now() - t0;
  let ok = false;
  if (res) {
    const end = rung.apply(start, res.actions);
    ok = rung.isGoal(end, 0);
    const c = res.actions.reduce((s, a) => s + rung.costs[a], 0);
    ok = ok && Math.abs(c - res.cost) < 1e-6;
  }
  rows.push({ ok, cost: res ? res.cost : null, ms, valued: res ? res.valued : 0 });
  console.log(`  ${String(i).padStart(3)}: ${ok ? "ok  " : "FAIL"} cost ${res ? res.cost : "-"}  ${(ms / 1000).toFixed(2)} s  valued ${res ? res.valued : 0}`);
}
const ok = rows.filter((r) => r.ok);
const mean = (xs) => xs.reduce((s, x) => s + x, 0) / Math.max(1, xs.length);
console.log(JSON.stringify({ solved: ok.length, n: rows.length, mean_cost: mean(ok.map((r) => r.cost)),
  mean_seconds: mean(rows.map((r) => r.ms)) / 1000, max_seconds: Math.max(...rows.map((r) => r.ms)) / 1000 }));
