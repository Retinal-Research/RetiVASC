// The official VascX on the RetiVASC server: its own pictures and every biomarker of its feature set,
// under VascX's own names (the display name from its data dictionary, the column name under it).

import { useState } from 'react';
import { api } from '../server/api';
import type { VascxValue } from '../engine/values';

const IMAGE_LABEL: Record<string, string> = {
  overlay: 'VascX overlay', photo: 'Preprocessed', vessels: 'Vessels', artery_vein: 'Arteries / veins', disc: 'Optic disc',
};

const fmt = (v: number | null | undefined) => (v == null ? '—' : Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.001) ? v.toExponential(3) : String(Number(v.toPrecision(5))));

export function VascxView({ value, full = false }: { value: VascxValue; full?: boolean }) {
  const { photo, jobId, columns, names, featureSet } = value;
  const [big, setBig] = useState<string | null>(null);
  const [filter, setFilter] = useState('');
  const images = Object.entries(photo.images).filter(([k]) => full || k === 'overlay');
  const measured = columns.filter((c) => photo.biomarkers?.[c] != null).length;
  const shown = columns.filter((c) => !filter || `${c} ${names[c] ?? ''}`.toLowerCase().includes(filter.toLowerCase()));
  return (
    <div className={`ana${full ? ' full' : ''}`}>
      <div className="ana-grade">
        <b>{measured} / {columns.length}</b>
        <span>VascX biomarkers ({featureSet}) measured</span>
      </div>
      <div className="ana-imgs">
        {images.map(([k, path]) => (
          <figure key={k} onClick={() => full && setBig(big === k ? null : k)} className={big === k ? 'big' : ''}>
            <img src={api.imageUrl(jobId, path!, big === k ? 1600 : full ? 640 : 360)} alt={IMAGE_LABEL[k] ?? k} loading="lazy" />
            <figcaption>{IMAGE_LABEL[k] ?? k}</figcaption>
          </figure>
        ))}
      </div>
      {full && (
        <>
          <input className="filter" placeholder="Filter, e.g. tort or arteries" value={filter} onChange={(e) => setFilter(e.target.value)} />
          <table className="stable">
            <tbody>
              {shown.map((c) => (
                <tr key={c} title={c}>
                  <td>{names[c] ?? c}<div className="faint small">{c}</div></td>
                  <td>{fmt(photo.biomarkers?.[c])}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="footnote">Computed by the official VascX (retinalysis-vascx, Eyened) on the RetiVASC server: its models, then its {featureSet} biomarkers, unmodified. Empty values are biomarkers VascX could not measure on this photo. The Results table and its CSV have every column under VascX's own name.</p>
        </>
      )}
    </div>
  );
}
