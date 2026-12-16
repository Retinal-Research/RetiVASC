// The TGen check: for the photos the partner site TGen could not grade, which ones GRiP-v6 makes gradable.
// Everything runs in this browser; a person checks every rescued photo here, the checks are kept in this
// browser, and the downloads (the report, and a zip of the photos checked as real) are made here.

import type { QualityResult } from '../automorph/types';
import { hash } from './folder';
import type { FactGroup, Language } from './facts';
import type { Table, TgenPhoto, TgenValue } from './values';

/** A person's check of a rescued photo: the vessels are real, or the enhancement made them up. */
export type TgenVerdict = 'ok' | 'made_up';
export const VERDICT_LABEL: Record<TgenVerdict, string> = { ok: 'real vessels', made_up: 'made-up vessels' };

/** One row of TGen's monthly list (failed_samples_*.csv): image_id, quality, gradeability, status, and in
 *  some months mlab_id. Keyed by the lower-case file stem, so a photo matches whatever its extension (the lists
 *  say .png, the photos are .jpg). Only failed rows count: one month's list also holds the photos that passed. */
export interface Listed { imageId: string; mlabId: string; quality: string }

const stem = (name: string) => (name.split('/').pop() ?? name).replace(/\.[^.]*$/, '').toLowerCase();

function csvRows(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [], cell = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(cell); cell = ''; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(cell); cell = '';
      if (row.some((c) => c.trim())) rows.push(row);
      row = [];
    } else cell += ch;
  }
  row.push(cell);
  if (row.some((c) => c.trim())) rows.push(row);
  return rows;
}

export async function readList(file: File | undefined): Promise<Map<string, Listed>> {
  const out = new Map<string, Listed>();
  if (!file) return out;
  const [head, ...rows] = csvRows((await file.text()).replace(/^﻿/, ''));
  const col = (name: string) => (head ?? []).findIndex((h) => h.trim().toLowerCase() === name);
  const id = col('image_id'), mlab = col('mlab_id'), quality = col('quality'), status = col('status'), grade = col('gradeability');
  if (id < 0) throw new Error(`${file.name} has no image_id column`);
  const cell = (r: string[], c: number) => (c >= 0 ? (r[c] ?? '').trim().toLowerCase() : '');
  for (const r of rows) {
    const imageId = (r[id] ?? '').trim();
    if (cell(r, status) === 'passed' || cell(r, grade) === 'gradable') continue;  // TGen graded it gradable
    if (imageId) out.set(stem(imageId), { imageId, mlabId: mlab >= 0 ? (r[mlab] ?? '').trim() : '', quality: quality >= 0 ? (r[quality] ?? '').trim() : '' });
  }
  return out;
}

export interface TgenInput { path: string; before?: QualityResult; after?: QualityResult; files?: { enhanced: Blob; original: Blob } }

/** Each photo's outcome, matched to TGen's list. */
export function tgenValue(inputs: TgenInput[], listed: Map<string, Listed>, list?: string): TgenValue {
  const seen = new Set<string>();
  const photos: TgenPhoto[] = inputs.map(({ path, before, after, files }) => {
    const key = stem(path);
    const row = listed.get(key);
    if (row) seen.add(key);
    const status: TgenPhoto['status'] = !before || !files ? 'not_prepared' : before.gradable ? 'gradable_as_is' : after?.gradable ? 'rescued' : 'still_failed';
    return {
      path, imageId: row?.imageId ?? (path.split('/').pop() ?? path), mlabId: row?.mlabId ?? '', listedQuality: row?.quality ?? '',
      inList: !!row, before: before ?? null, after: after ?? null, status, files,
    };
  });
  const missing = [...listed].filter(([k]) => !seen.has(k)).map(([, r]) => ({ imageId: r.imageId, mlabId: r.mlabId, listedQuality: r.quality }));
  const counts = { rescued: 0, still_failed: 0, gradable_as_is: 0, not_prepared: 0, missing: missing.length };
  for (const p of photos) counts[p.status]++;
  return { kind: 'tgen', key: hash(inputs.map((p) => p.path).join('|')), photos, missing, counts, list };
}

// ---------------------------------------------------------------- for the Results table and the AI report

export const OUTCOME: Record<TgenPhoto['status'] | 'missing', string> = {
  rescued: 'rescued', still_failed: 'still not gradable', gradable_as_is: 'gradable as it is', not_prepared: 'could not prepare',
  missing: 'listed, not in the folder',
};

/** Two columns for the Results table, TGen's grade on its list and the outcome, added to a table whose first
 *  column names the photo; the listed photos missing from the folder come as rows of their own. */
export function withTgen(t: Table, values: TgenValue[]): Table {
  if (!values.length) return t;
  const byPath = new Map(values.flatMap((v) => v.photos.map((p) => [p.path, p] as const)));
  const blank = t.columns.map(() => '');
  const rows = t.rows.map((r) => { const p = byPath.get(r[0]); return [...r, p?.listedQuality ?? '', p ? OUTCOME[p.status] : '']; });
  for (const v of values) for (const m of v.missing) rows.push([m.imageId, ...blank.slice(1), m.listedQuality, OUTCOME.missing]);
  return { ...t, columns: [...t.columns, 'TGen_grade', 'Rescue'], rows };
}

const median = (xs: number[]) => {
  if (!xs.length) return undefined;
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** What the AI report is told about a TGen check: counts and rates only. Never a photo's name or ID: TGen's file
 *  names carry participant IDs, and the report is written by a language model outside this computer. */
export function tgenFacts(v: TgenValue, l: Language): FactGroup[] {
  const zh = l === 'zh';
  const of = (k: number, n: number) => (zh ? `${n} 张中 ${k} 张` : `${k} of ${n}`) + (n ? ` (${Math.round((100 * k) / n)}%)` : '');
  const p = (x: number | undefined) => (x === undefined ? '–' : x.toFixed(2));
  const n = v.photos.length, c = v.counts;
  const rows: Array<[string, string]> = [
    [zh ? '分析的照片' : 'Photos analysed', String(n)],
    [zh ? '救回（只有增强后才可分析）' : 'Rescued (gradable only after enhancement)', of(c.rescued, n)],
    [zh ? '增强后仍不可分析' : 'Still not gradable after enhancement', of(c.still_failed, n)],
    [zh ? '原图就可分析' : 'Gradable as taken', of(c.gradable_as_is, n)],
    [zh ? '无法预处理（找不到眼底或某步失败）' : 'Could not be prepared (no eye found, or a step failed)', of(c.not_prepared, n)],
  ];
  const listed = v.photos.filter((x) => x.inList);
  if (v.list) {
    rows.push([zh ? 'TGen 清单上的不合格照片（在文件夹中）' : "Photos on TGen's list of failed photos (in the folder)", of(listed.length, n)]);
    rows.push([zh ? 'TGen 清单上的照片中救回' : "Rescued among the photos on TGen's list", of(listed.filter((x) => x.status === 'rescued').length, listed.length)]);
    for (const q of [...new Set(listed.map((x) => x.listedQuality).filter(Boolean))].sort()) {
      const g = listed.filter((x) => x.listedQuality === q);
      rows.push([zh ? `TGen 评为 ${q} 的照片中救回` : `Rescued among those TGen graded ${q}`, of(g.filter((x) => x.status === 'rescued').length, g.length)]);
    }
    rows.push([zh ? 'TGen 清单上有、文件夹里没有' : "On TGen's list but not in the folder", String(c.missing)]);
  }
  const base = listed.length ? listed : v.photos;
  const before = median(base.flatMap((x) => (x.before ? [x.before.probs[2]] : []))), after = median(base.flatMap((x) => (x.after ? [x.after.probs[2]] : [])));
  rows.push([zh ? `拒绝概率中位数（${listed.length ? 'TGen 清单上的照片' : '全部照片'}）：原图 → 增强后` : `Median probability of Reject (${listed.length ? "photos on TGen's list" : 'all photos'}): original → enhanced`, `${p(before)} → ${p(after)}`]);
  const rescued = v.photos.filter((x) => x.status === 'rescued');
  rows.push([zh ? '救回的照片中增强后拒绝概率在 0.20–0.25（离门槛很近）' : 'Rescued photos still close to the threshold (probability of Reject 0.20–0.25 after enhancement)',
    of(rescued.filter((x) => (x.after?.probs[2] ?? 0) >= 0.2).length, rescued.length)]);
  rows.push([zh ? '原图可分析、增强后反而不可分析' : 'Gradable as taken but not after enhancement', String(v.photos.filter((x) => x.status === 'gradable_as_is' && x.after && !x.after.gradable).length)]);
  const checks = loadChecks(v.key);
  const real = rescued.filter((x) => checks[x.path] === 'ok').length, madeUp = rescued.filter((x) => checks[x.path] === 'made_up').length;
  rows.push([zh ? '救回照片的人工核对' : 'Rescued photos checked by a person',
    zh ? `血管真实 ${real}，有编造的血管 ${madeUp}，尚未核对 ${rescued.length - real - madeUp}` : `real vessels ${real}, made-up vessels ${madeUp}, not yet checked ${rescued.length - real - madeUp}`]);
  return [{
    title: zh ? 'TGen 救回结果' : 'TGen rescue results',
    note: zh
      ? '每张照片先按原图评级，再用 GRiP-v6（实验室的统计增强方法，没有神经网络）增强后重新评级。可分析：AutoMorph 评为 Good，或评为 Usable 且拒绝概率低于 0.25。救回的照片要由人逐张核对增强后有没有编造的血管，核对过的才交回 TGen。'
      : "Each photo is graded as taken, then enhanced with GRiP-v6 (the lab's statistical enhancement, no neural network) and graded again. Gradable: AutoMorph grades it Good, or Usable with a probability of Reject below 0.25. A person checks every rescued photo for vessels the enhancement may have made up; only checked photos go back to TGen.",
    rows,
  }];
}

// ---------------------------------------------------------------- the checks, kept in this browser

const STORE = 'retivasc-tgen-checks:';
export function loadChecks(key: string): Record<string, TgenVerdict> {
  try { return JSON.parse(localStorage.getItem(STORE + key) ?? '{}'); } catch { return {}; }
}
export function saveChecks(key: string, checks: Record<string, TgenVerdict>) {
  try { localStorage.setItem(STORE + key, JSON.stringify(checks)); } catch { /* kept for this page only */ }
}

// ---------------------------------------------------------------- downloads

const cell = (v: unknown) => {
  const s = v == null ? '' : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};
const grade = (q: QualityResult | null) => (q ? [q.prediction, q.probs[2], q.gradable] : ['', '', '']);

/** Every photo, and every listed photo the folder lacks, with both grades, the outcome and the check. */
export function reportCsv(v: TgenValue, checks: Record<string, TgenVerdict>): Blob {
  const rows = [['mlab_id', 'image_id', 'listed_quality', 'before_grade', 'before_p_reject', 'before_gradable',
    'after_grade', 'after_p_reject', 'after_gradable', 'status', 'check', 'file']];
  for (const p of v.photos) {
    const check = p.status === 'rescued' ? (checks[p.path] ? VERDICT_LABEL[checks[p.path]] : 'not checked') : '';
    rows.push([p.mlabId, p.imageId, p.listedQuality, ...grade(p.before), ...grade(p.after), p.status, check, p.path].map(String));
  }
  for (const m of v.missing) rows.push([m.mlabId, m.imageId, m.listedQuality, '', '', '', '', '', '', 'missing', '', '']);
  return new Blob([rows.map((r) => r.map(cell).join(',')).join('\n') + '\n'], { type: 'text/csv' });
}

/** The rescued photos checked as real: the enhanced photos, named by TGen's image_id, in a zip. */
export async function rescuedZip(v: TgenValue, checks: Record<string, TgenVerdict>): Promise<Blob> {
  const files: Array<{ name: string; data: Uint8Array }> = [];
  const names = new Set<string>();
  for (const p of v.photos) {
    if (p.status !== 'rescued' || checks[p.path] !== 'ok' || !p.files) continue;
    let name = `${(p.imageId.split('/').pop() ?? p.imageId).replace(/\.[^.]*$/, '')}.png`;
    if (names.has(name.toLowerCase())) name = `${p.path.replace(/[\\/]/g, '__').replace(/\.[^.]*$/, '')}.png`;
    names.add(name.toLowerCase());
    files.push({ name, data: new Uint8Array(await p.files.enhanced.arrayBuffer()) });
  }
  return zip(files);
}

const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(data: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) c = CRC[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** A zip of stored (uncompressed) files: PNGs are compressed already. */
export function zip(files: Array<{ name: string; data: Uint8Array }>): Blob {
  const enc = new TextEncoder();
  const parts: Uint8Array[] = [], central: Uint8Array[] = [];
  let offset = 0;
  for (const f of files) {
    const name = enc.encode(f.name), crc = crc32(f.data), size = f.data.length;
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true);  // UTF-8 names
    local.setUint32(14, crc, true); local.setUint32(18, size, true); local.setUint32(22, size, true); local.setUint16(26, name.length, true);
    parts.push(new Uint8Array(local.buffer), name, f.data);
    const dir = new DataView(new ArrayBuffer(46));
    dir.setUint32(0, 0x02014b50, true); dir.setUint16(4, 20, true); dir.setUint16(6, 20, true); dir.setUint16(8, 0x0800, true);
    dir.setUint32(16, crc, true); dir.setUint32(20, size, true); dir.setUint32(24, size, true); dir.setUint16(28, name.length, true);
    dir.setUint32(42, offset, true);
    central.push(new Uint8Array(dir.buffer), name);
    offset += 30 + name.length + size;
  }
  const dirSize = central.reduce((s, p) => s + p.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, dirSize, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, new Uint8Array(end.buffer)] as BlobPart[], { type: 'application/zip' });
}
