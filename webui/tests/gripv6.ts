// GRiP-v6 in the browser against its Python original, on AutoMorph M0 crops of public photos.
// The reference folder holds, per photo, the M0 crop (<stem>.m0.rgb) and the original's output with two seeds
// (<stem>.seed0.rgb, <stem>.seed1.rgb), raw 8-bit RGB, and meta.json ([{stem, width, height, size}]: size is the
// original's --size; without it, the crop's own size, as the browser runs it). The two seeds
// show how much the original itself moves (its RPCA starts from random numbers): the port passes when it is no
// further from seed 0 than seed 1 is, give or take a little: no more levels apart than seed 1 (at least one), in at
// most three times as many pixels or 0.2% of them. The original sums its means in float32: at 12 million pixels they
// move by about 1e-7, which turns the rounding of about 0.1% of the pixels by one level; the port sums in float64.
// Each photo runs twice, on one thread and on several (GRIP_THREADS, default up to 8, as the page uses); the two
// must be identical, byte for byte.
// Make the references with the original: `enhance.py <folder with one crop> <out> --device cpu --size <side> --seed 0` (and 1).
//   npx tsx tests/gripv6.ts <reference folder>
import { readFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { join } from 'node:path';
import { Worker } from 'node:worker_threads';
import { gripEnhance } from '../src/gripv6/enhance';
import { inline, pool, type Port } from '../src/gripv6/runner';

const dir = process.argv[2];
if (!dir) throw new Error('usage: npx tsx tests/gripv6.ts <reference folder>');
const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8')) as Array<{ stem: string; width: number; height: number; size?: number }>;
const read = (name: string) => new Uint8Array(readFileSync(join(dir, name)));

const threads = Number(process.env.GRIP_THREADS ?? Math.min(8, availableParallelism()));
const several = pool(() => {
  const w = new Worker(new URL('./gripv6.worker.ts', import.meta.url), { execArgv: ['--import', 'tsx'] });
  const port: Port = { postMessage: (m) => w.postMessage(m), onmessage: null, onerror: null, terminate: () => void w.terminate() };
  w.on('message', (data) => port.onmessage?.({ data }));
  w.on('error', (e) => port.onerror?.(e));
  return port;
}, threads);

function compare(a: Uint8Array, b: Uint8Array) {
  let max = 0, pixels = 0;
  for (let i = 0; i < a.length; i += 3) {
    const d = Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2]));
    if (d) pixels++;
    max = Math.max(max, d);
  }
  return { max, pixels };
}

let failed = 0;
for (const { stem, width, height, size } of meta) {
  const m0 = { width, height, data: read(`${stem}.m0.rgb`) };
  let t = performance.now();
  const out = await gripEnhance(m0, size, inline);
  const ms1 = performance.now() - t;
  t = performance.now();
  const par = await gripEnhance(m0, size, several);
  const msN = performance.now() - t;
  const seed0 = read(`${stem}.seed0.rgb`), seed1 = read(`${stem}.seed1.rgb`);
  const port = compare(out.data, seed0), noise = compare(seed1, seed0), threaded = compare(par.data, out.data);
  const ok = out.data.length === seed0.length && port.max <= Math.max(1, noise.max) && port.pixels <= Math.max(3 * noise.pixels, 0.002 * width * height, 100)
    && par.data.length === out.data.length && threaded.pixels === 0;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${stem.padEnd(30)} ${out.width}² · port: max ${port.max}, ${String(port.pixels).padStart(5)} px · original seed 1: max ${noise.max}, ${String(noise.pixels).padStart(5)} px`
    + ` · ${threads} threads: ${threaded.pixels ? `${threaded.pixels} px differ` : 'identical'} · ${Math.round(ms1)} ms, ${Math.round(msN)} ms`);
}
several.close();
process.exit(failed ? 1 : 0);
