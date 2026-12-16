// The TGen workflow in the browser: a folder of photos -> M0, M1 -> GRiP-v6 -> M0, M1 -> TGen's rescue results ->
// a results table and an AI report. Checks the table's TGen columns, that the AI report is told counts and no photo's
// name, a rescued photo in the inspector and in the large view, and downloads the report CSV and the zip.
// Use public photos only (never TGen's own):
//   RETIVASC_URL=http://127.0.0.1:8099/ TGEN_PHOTOS=<folder of public photos> TGEN_LIST=<csv> SHOTS=<folder> node tests/tgen.mjs
import { readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright-core';

const URL = process.env.RETIVASC_URL ?? 'http://127.0.0.1:8099/';
const PHOTOS = process.env.TGEN_PHOTOS;
const LIST = process.env.TGEN_LIST;
const SHOTS = process.env.SHOTS ?? tmpdir();
if (!PHOTOS) throw new Error('set TGEN_PHOTOS to a folder of public photos');
let failed = 0;
const ok = (cond, msg) => { console.log(`${cond ? 'ok  ' : 'FAIL'} ${msg}`); if (!cond) failed++; };
const node = (id) => `.react-flow__node[data-id="${id}"]`;

const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] });
const page = await (await browser.newContext({ viewport: { width: 1600, height: 1000 }, acceptDownloads: true })).newPage();
page.on('pageerror', (e) => ok(false, `page error: ${e.message}`));
// the first n pictures of the selection have loaded and are not empty
const loaded = (sel, n = 2) => page.waitForFunction(([s, k]) => {
  const im = [...document.querySelectorAll(s)].slice(0, k);
  return im.length === k && im.every((i) => i.complete && i.naturalWidth > 0);
}, [sel, n], { timeout: 60000 });

await page.goto(URL + '#studio');
await page.waitForSelector('.wf:has-text("TGen Rescue")');
await page.click('.wf:has-text("TGen Rescue")');
for (const id of ['folder', 'm0', 'm1', 'grip', 'm0e', 'm1e', 'check']) {
  ok(await page.waitForSelector(node(id), { timeout: 10000 }).then(() => true, () => false), `step ${id} is on the canvas`);
}
await page.setInputFiles(`${node('folder')} input[type=file]`, PHOTOS);
const folderName = PHOTOS.replace(/\/+$/, '').split('/').pop();
await page.waitForFunction(([sel, name]) => document.querySelector(sel)?.textContent?.includes(name), [`${node('folder')} .meta b`, folderName]);
await page.waitForTimeout(1500);  // the sample folder, still loading, must not replace it
ok((await page.textContent(`${node('folder')} .meta b`)) === folderName, `the chosen folder stays: ${folderName}`);
if (LIST) await page.setInputFiles(`${node('check')} input[accept=".csv"]`, LIST);
await page.screenshot({ path: join(SHOTS, 'tgen_canvas.png') });
const t = Date.now();
await page.click('.btn.primary');
await page.waitForSelector(`${node('check')} .ana`, { timeout: 1800000 });
ok(true, `ran in ${Math.round((Date.now() - t) / 1000)} s: ${await page.textContent(`${node('check')} .ana-grade`)}`);
await page.screenshot({ path: join(SHOTS, 'tgen_done.png') });

// the results table and the AI report after it: TGen's grade and the outcome per photo; counts and rates only
await page.waitForFunction(() => ['table', 'report'].every((id) => ['done', 'error'].includes(window.__studio.states()[id]?.status)), null, { timeout: 300000 });
const table = await page.evaluate(() => window.__studio.result('table'));
const t0 = table?.tables?.[0];
const rescueCol = t0?.columns.indexOf('Rescue') ?? -1;
ok(rescueCol > 0 && t0.columns.includes('TGen_grade') && t0.rows.filter((r) => r[rescueCol] === 'rescued').length === 3,
  `results table: ${t0?.rows.length} rows with TGen's grade and the rescue outcome`);
const report = await page.evaluate(() => window.__studio.result('report'));
const facts = JSON.stringify(report?.facts ?? []);
const names = (await import('node:fs')).readdirSync(PHOTOS).map((f) => f.replace(/\.[^.]+$/, ''));
ok(facts.includes('TGen rescue results') && !names.some((n) => facts.includes(n)), "the AI report is told the TGen results, and no photo's name");
ok(!!report?.text, `the AI report is written (${report?.text?.length ?? 0} characters)`);

await page.click(`${node('check')} .node-head`);
await page.waitForSelector('.inspector .tg-filters');
const cards = await page.$$('.inspector .tg-card');
ok(cards.length > 0, `${cards.length} photos to check`);
await loaded('.inspector .tg-card img');
await page.screenshot({ path: join(SHOTS, 'tgen_inspector.png') });
await page.click('.inspector .tg-card .tg-verdict .tg-ok');
await page.click('.inspector .tg-filters .chip:has-text("Real vessels")');
await page.waitForSelector('.inspector .tg-card .tg-ok.on');
ok((await page.textContent(`${node('check')} .tg-sum`)).includes('1 real'), 'the canvas step counts the check');
ok(await page.evaluate(() => Object.keys(localStorage).some((k) => k.startsWith('retivasc-tgen-checks:'))), 'the check is kept in this browser');

const [zipDl] = await Promise.all([page.waitForEvent('download'), page.click('.inspector .tg-files button:has-text("Photos checked as real")')]);
const zipBytes = readFileSync(await zipDl.path());
ok(zipBytes.readUInt32LE(0) === 0x04034b50 && zipBytes.includes(Buffer.from('.png')), `zip ${zipDl.suggestedFilename()} (${zipBytes.length} bytes) holds a PNG`);
const [csvDl] = await Promise.all([page.waitForEvent('download'), page.click('.inspector .tg-files button:has-text("Report")')]);
await csvDl.saveAs(join(SHOTS, csvDl.suggestedFilename()));
const csv = readFileSync(await csvDl.path(), 'utf8').trim().split('\n');
ok(csv[0].startsWith('mlab_id,image_id') && csv.some((r) => r.includes(',rescued,real vessels,')), `report ${csvDl.suggestedFilename()}: ${csv.length - 1} rows`);

await page.click('.inspector .tg-card figure');
await page.waitForSelector('.tg-light');
await loaded('.tg-light img');
await page.screenshot({ path: join(SHOTS, 'tgen_large.png') });
await page.keyboard.press('2');  // made-up
await page.keyboard.press('Escape');
ok(!(await page.isVisible('.tg-light')), 'Esc closes the large view');
await page.click('.inspector .tg-filters .chip:has-text("Made-up vessels")');
await page.waitForSelector('.inspector .tg-card .tg-bad.on');
ok(true, 'key 2 marks it made-up');

await page.click(`${node('grip')} .node-head`);
await page.waitForTimeout(500);
await page.screenshot({ path: join(SHOTS, 'tgen_grip.png') });
await browser.close();
process.exit(failed ? 1 : 0);
