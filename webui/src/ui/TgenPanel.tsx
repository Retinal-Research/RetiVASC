// The TGen check: which photos GRiP-v6 made gradable, and a person's check of each one. Compare the enhanced
// photo with the original; only photos checked as real go into the zip for TGen. The checks are kept in
// this browser with the folder; the report and the zip are made here. Nothing leaves this computer.

import { useEffect, useState, type ReactNode } from 'react';
import type { QualityResult } from '../automorph/types';
import { loadChecks, reportCsv, rescuedZip, saveChecks, type TgenVerdict } from '../engine/tgen';
import type { TgenPhoto, TgenValue } from '../engine/values';

type Filter = 'to_check' | TgenVerdict | 'still_failed' | 'gradable_as_is' | 'not_prepared' | 'missing';
const FILTERS: Array<{ key: Filter; label: string; hint: string }> = [
  { key: 'to_check', label: 'To check', hint: 'Gradable only after enhancing; nobody has checked it yet' },
  { key: 'ok', label: 'Real vessels', hint: 'Checked: goes back to TGen' },
  { key: 'made_up', label: 'Made-up vessels', hint: 'Checked: the enhancement drew vessels that are not in the original; not sent' },
  { key: 'still_failed', label: 'Still not gradable', hint: 'Not gradable even after enhancing' },
  { key: 'gradable_as_is', label: 'Gradable as it is', hint: 'AutoMorph grades the original as gradable already' },
  { key: 'not_prepared', label: 'Could not prepare', hint: 'No eye found in the photo to crop, or a step failed' },
  { key: 'missing', label: 'Not in the folder', hint: "On TGen's list, but not in the folder" },
];
const PAGE = 40;

// the checks of each folder, shared by the canvas step and the inspector, kept in this browser
const cache = new Map<string, Record<string, TgenVerdict>>();
const listeners = new Set<() => void>();
function useChecks(key: string) {
  const [, redraw] = useState(0);
  useEffect(() => {
    const f = () => redraw((n) => n + 1);
    listeners.add(f);
    return () => { listeners.delete(f); };
  }, []);
  if (!cache.has(key)) cache.set(key, loadChecks(key));
  const checks = cache.get(key)!;
  const mark = (path: string, verdict: TgenVerdict | '') => {
    const next = { ...checks };
    if (verdict) next[path] = verdict; else delete next[path];
    cache.set(key, next);
    saveChecks(key, next);
    listeners.forEach((f) => f());
  };
  return { checks, mark };
}

// object URLs for the stored pictures, made once per picture
const urls = new WeakMap<Blob, string>();
const urlOf = (b?: Blob) => {
  if (!b) return undefined;
  if (!urls.has(b)) urls.set(b, URL.createObjectURL(b));
  return urls.get(b);
};

const pct = (x: number) => `${Math.round(x * 100)}%`;
const gradeText = (q: QualityResult | null) => (q ? `${q.prediction} · reject ${pct(q.probs[2])}${q.gradable ? ' · gradable' : ''}` : 'not graded');

function inFilter(p: TgenPhoto, f: Filter, checks: Record<string, TgenVerdict>): boolean {
  if (p.status !== 'rescued') return p.status === f;
  return f === 'to_check' ? !checks[p.path] : checks[p.path] === f;
}

function save(blob: Blob, name: string) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

export function TgenView({ value, full = false }: { value: TgenValue; full?: boolean }) {
  const { photos, missing, counts } = value;
  const { checks, mark } = useChecks(value.key);
  const [filter, setFilter] = useState<Filter>('to_check');
  const [shown, setShown] = useState(PAGE);
  const [light, setLight] = useState<{ paths: string[]; at: number } | null>(null);
  const rescued = photos.filter((p) => p.status === 'rescued');
  const ok = rescued.filter((p) => checks[p.path] === 'ok').length;
  const madeUp = rescued.filter((p) => checks[p.path] === 'made_up').length;
  const count = (f: Filter) => (f === 'missing' ? missing.length : photos.filter((p) => inFilter(p, f, checks)).length);
  const list = photos.filter((p) => inFilter(p, filter, checks));
  const base = (value.list?.replace(/\.[^.]*$/, '') || 'tgen').replace(/[^\w.-]+/g, '_');
  const day = new Date().toISOString().slice(0, 10);

  const summary = (
    <>
      <div className="ana-grade">
        <b>{counts.rescued}</b>
        <span>of {photos.length} photos are gradable only after enhancing</span>
      </div>
      <div className="sstack" title="Rescued · still not gradable · gradable as it is · could not prepare">
        {counts.rescued > 0 && <span className="tg-s-rescued" style={{ flexGrow: counts.rescued }} />}
        {counts.still_failed > 0 && <span className="tg-s-failed" style={{ flexGrow: counts.still_failed }} />}
        {counts.gradable_as_is > 0 && <span className="tg-s-asis" style={{ flexGrow: counts.gradable_as_is }} />}
        {counts.not_prepared > 0 && <span className="tg-s-none" style={{ flexGrow: counts.not_prepared }} />}
      </div>
      <div className="meta tg-sum">
        Checked {ok + madeUp} of {counts.rescued}: {ok} real, {madeUp} made-up · {counts.still_failed} still not gradable · {counts.gradable_as_is} gradable as it is
        {counts.not_prepared > 0 && ` · ${counts.not_prepared} could not prepare`}
        {missing.length > 0 && ` · ${missing.length} on TGen's list but not in the folder`}
      </div>
      <div className="tg-files">
        <button className="btn small" onClick={() => save(reportCsv(value, checks), `${base}_report_${day}.csv`)}>Report (CSV)</button>
        <button className="btn small" disabled={!ok} onClick={() => void rescuedZip(value, checks).then((z) => save(z, `${base}_rescued_${day}.zip`))}
                title="The enhanced photos checked as real, named by TGen's image_id">Photos checked as real ({ok}, zip)</button>
      </div>
    </>
  );
  if (!full) return <div className="ana">{summary}</div>;

  const open = (p: TgenPhoto) => setLight({ paths: list.map((x) => x.path), at: list.indexOf(p) });
  return (
    <div className="ana full">
      {summary}
      <p className="footnote">
        Check every photo under <b>To check</b>. Compare the enhanced picture with the original: mark <b>Real vessels</b> only
        if every vessel in the enhanced picture can also be seen, however faintly, in the original. If it shows vessels that
        are not there, mark <b>Made-up vessels</b>. Only photos marked real go into the zip for TGen. Click a picture to see
        both large (keys: ← → to move, 1 real, 2 made-up, Esc to close). Your checks stay in this browser.
      </p>
      <div className="tg-filters">
        {FILTERS.filter((f) => f.key === 'to_check' || count(f.key) > 0).map((f) => (
          <button key={f.key} className={`chip ${filter === f.key ? 'on' : ''}`} title={f.hint} onClick={() => { setFilter(f.key); setShown(PAGE); }}>
            {f.label} <span className="faint">{count(f.key)}</span>
          </button>
        ))}
      </div>
      {filter === 'missing' ? (
        <table className="stable tg-missing">
          <tbody>{missing.map((m) => <tr key={m.imageId}><td>{m.imageId}</td><td>{m.mlabId}</td><td>{m.listedQuality}</td></tr>)}</tbody>
        </table>
      ) : list.length === 0 ? (
        <div className="empty">{filter === 'to_check' ? 'Nothing left to check.' : 'No photos here.'}</div>
      ) : (
        <>
          {list.slice(0, shown).map((p) => (
            <div key={p.path} className="tg-card">
              <Head p={p} />
              <div className="ana-imgs">
                <Picture blob={p.files?.original} caption={`Original · ${gradeText(p.before)}`} onClick={() => open(p)} />
                <Picture blob={p.files?.enhanced} caption={`Enhanced · ${gradeText(p.after)}`} onClick={() => open(p)} />
              </div>
              {p.status === 'rescued' && <Verdict value={checks[p.path]} onPick={(v) => mark(p.path, v)} />}
            </div>
          ))}
          {list.length > shown && <button className="btn small" onClick={() => setShown(shown + PAGE)}>Show {Math.min(PAGE, list.length - shown)} more</button>}
        </>
      )}
      {light && (
        <Lightbox photos={light.paths.map((path) => photos.find((p) => p.path === path)!)} at={light.at} checks={checks}
                  onMove={(at) => setLight({ ...light, at })} onClose={() => setLight(null)} onCheck={mark} />
      )}
    </div>
  );
}

function Head({ p, extra }: { p: TgenPhoto; extra?: ReactNode }) {
  return (
    <div className="tg-head">
      <b>{p.imageId}</b>
      {p.mlabId && <span className="faint">{p.mlabId}</span>}
      {p.listedQuality && <span className="faint">TGen: {p.listedQuality}</span>}
      {!p.inList && <span className="tg-warn">not on TGen's list</span>}
      {extra}
    </div>
  );
}

function Picture({ blob, caption, onClick }: { blob?: Blob; caption: string; onClick?: () => void }) {
  return (
    <figure onClick={onClick}>
      {blob ? <img src={urlOf(blob)} alt={caption} loading="lazy" /> : <div className="tg-none">none</div>}
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

function Verdict({ value, onPick }: { value?: TgenVerdict; onPick: (v: TgenVerdict | '') => void }) {
  return (
    <div className="tg-verdict">
      <button className={`chip tg-ok ${value === 'ok' ? 'on' : ''}`} onClick={() => onPick(value === 'ok' ? '' : 'ok')}>Real vessels</button>
      <button className={`chip tg-bad ${value === 'made_up' ? 'on' : ''}`} onClick={() => onPick(value === 'made_up' ? '' : 'made_up')}>Made-up vessels</button>
    </div>
  );
}

/** Both pictures of one photo as large as the window allows, with the check buttons and keys. */
function Lightbox({ photos, at, checks, onMove, onClose, onCheck }: {
  photos: TgenPhoto[]; at: number; checks: Record<string, TgenVerdict>;
  onMove: (at: number) => void; onClose: () => void; onCheck: (path: string, v: TgenVerdict | '') => void;
}) {
  const p = photos[at];
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      else if (e.key === 'ArrowRight' && at < photos.length - 1) onMove(at + 1);
      else if (e.key === 'ArrowLeft' && at > 0) onMove(at - 1);
      else if (p?.status === 'rescued' && (e.key === '1' || e.key === '2')) {
        onCheck(p.path, e.key === '1' ? 'ok' : 'made_up');
        if (at < photos.length - 1) onMove(at + 1);
      } else return;
      e.preventDefault();
      e.stopPropagation();
    };
    window.addEventListener('keydown', key, true);
    return () => window.removeEventListener('keydown', key, true);
  }, [at, p, photos.length, onMove, onClose, onCheck]);
  if (!p) return null;
  return (
    <div className="tg-light" onClick={onClose}>
      <div className="tg-light-box" onClick={(e) => e.stopPropagation()}>
        <Head p={p} extra={<><span className="faint">{at + 1} / {photos.length}</span><button className="btn small tg-close" onClick={onClose}>Close</button></>} />
        <div className="tg-light-imgs">
          <Picture blob={p.files?.original} caption={`Original · ${gradeText(p.before)}`} />
          <Picture blob={p.files?.enhanced} caption={`Enhanced · ${gradeText(p.after)}`} />
        </div>
        <div className="tg-light-foot">
          <button className="btn small" disabled={at === 0} onClick={() => onMove(at - 1)}>← Previous</button>
          {p.status === 'rescued' && <Verdict value={checks[p.path]} onPick={(v) => onCheck(p.path, v)} />}
          <button className="btn small" disabled={at === photos.length - 1} onClick={() => onMove(at + 1)}>Next →</button>
        </div>
      </div>
    </div>
  );
}
