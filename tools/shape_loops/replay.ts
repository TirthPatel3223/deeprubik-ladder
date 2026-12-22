/** Plays loops on the app's own engine, through its exporter's adapter, and writes those that do what search.py says to loops.json. A turn is
 * told by its token; words that the engine does not play, or that do something else, are counted and left out. */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import * as module from '@puzzle';
import type { EngineAdapter } from '@cube/tools/export/engine/adapter';

type Loop = { word: string[]; to: number[] };
const [, , ID, IN, OUT, KNOWN] = process.argv;
const { adapter: one, adapters: many } = module as { adapter?: EngineAdapter<unknown>; adapters?: EngineAdapter<unknown>[] };
const engine = [...(one ? [one] : []), ...(many ?? [])].find((a) => a.id === ID)!;
const SCALE = 10 ** 4;
const frames = (s: unknown): number[][] => engine.stickers(s).map((t) => [...t.centre, ...t.normal, ...(t.tangent ?? [0, 0, 0])].map((x) => Math.round(x * SCALE) || 0));
const home = engine.solved();
const keys = engine.stickers(home).map((s) => s.key);
const places = frames(home);
// a sticker's place, by its coordinates in tenths of a unit and then exactly
const near = new Map<string, number[]>();
const cell = (x: number[]): number[] => x.map((v) => Math.floor(v / 1000));
places.forEach((x, i) => {
  const k = cell(x).slice(0, 3).join();
  near.set(k, [...(near.get(k) ?? []), i]);
});
function placeOf(x: number[]): number {
  const [a, b, c] = cell(x);
  for (const i of [a, a - 1, a + 1]) for (const j of [b, b - 1, b + 1]) for (const k of [c, c - 1, c + 1]) {
    for (const p of near.get([i, j, k].join()) ?? []) if (places[p].every((v, q) => Math.abs(v - x[q]) <= 4)) return p;
  }
  return -1;
}
function play(word: string[]): number[] | null {
  let state: unknown | null = engine.solved();
  for (const t of word) if ((state = engine.apply(state, t)) === null) return null;
  const to = frames(state).map(placeOf);
  return to.includes(-1) ? null : to;
}
const { loops } = JSON.parse(readFileSync(IN, 'utf8')) as { loops: Loop[] };
const good = new Map<string, Loop>();
let [refused, other] = [0, 0];
const offer = (word: string[], to: number[]): void => {
  const old = good.get(to.join());
  if (!old || word.length < old.word.length) good.set(to.join(), { word, to });
};
for (const { word, to } of loops) {
  const got = play(word);
  if (got === null) refused++;
  else {
    if (got.join() !== to.join()) other++; // what the engine does counts
    offer(word, got);
  }
}
if (KNOWN && existsSync(KNOWN)) for (const { word } of (JSON.parse(readFileSync(KNOWN, 'utf8')) as { loops: Loop[] }).loops) {
  const got = play(word);
  if (got) offer(word, got);
}
const all = [...good.values()].sort((a, b) => a.word.length - b.word.length || (a.word.join() < b.word.join() ? -1 : 1));
writeFileSync(OUT, JSON.stringify({ keys, places: places.map((x) => x.join()), budget: 2 * all.length, loops: all }));
console.log(`${loops.length} loops played on the engine: ${refused} it does not play, ${other} do something else; ${all.length} written`);
