import { VascxView } from './VascxPanel';
import { TgenView } from './TgenPanel';
import { useState, type ReactNode } from 'react';
import { QUALITY_CLASSES } from '../automorph/types';
import { GROUP_LABEL, SPECS } from '../engine/specs';
import { sourceName } from '../engine/sources';
import type { Bifurcation, NodeValue } from '../engine/values';
import type { Timing } from '../runtime/protocol';
import { DEFAULT_VIEW, useStudio } from './context';
import { firstOutput, fovShare, type StudioNode } from './FlowNode';
import { int, mb, ms, pct } from './format';
import { ImageView } from './ImageView';
import { BRANCH_LABEL, branchLegend, branchCanvas, countLabels, isLayer, LAYER_LABEL, layerCanvas, legend, type BranchKind, type LayerKind, type LayerValue } from './render';
import { AnalysisView } from './AnalysisPanel';
import { FolderInspector } from './FolderPanel';
import { FeaturesView } from './FeaturesPanel';
import { Markdown } from './Markdown';
import { useVesselColours } from './vesselColours';
import { TableView } from './TablePanel';
import { QuotaBar, ReportProgress, ReportView } from './ReportPanel';
import { ANALYSIS_STEPS, SheetProgress, SheetSummaryView } from './SheetPanel';

function Rows({ rows }: { rows: Array<[string, ReactNode]> }) {
  return (
    <dl className="rows">
      {rows.map(([k, v]) => (
        <div key={k} className="kv">
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="isec">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function timingRows(t: Timing, adapter: string): Array<[string, ReactNode]> {
  const rows: Array<[string, ReactNode]> = [];
  if (t.loadMs !== undefined) rows.push(['Load model (first use)', ms(t.loadMs)]);
  rows.push(['Resize + normalise', ms(t.preprocessMs)], ['Model', ms(t.inferenceMs)], ['Decode', ms(t.postprocessMs)]);
  rows.push(['Ran on', t.backend === 'webgpu' ? `GPU · ${adapter}` : 'CPU (WebAssembly)']);
  return rows;
}

/** "42 · mean 78.2° (24–119°)" */
export function angleSummary(points: Bifurcation[]): string {
  if (!points.length) return 'no branching points';
  const angles = points.map((p) => p.angle);
  const mean = angles.reduce((a, b) => a + b, 0) / angles.length;
  return `${points.length} · mean ${mean.toFixed(1)}° (${Math.min(...angles).toFixed(0)}–${Math.max(...angles).toFixed(0)}°)`;
}

export function Inspector({ node }: { node?: StudioNode }) {
  const studio = useStudio();
  const [opacity, setOpacity] = useState(DEFAULT_VIEW.opacity);
  const [hidden, setHidden] = useState<Partial<Record<LayerKind | BranchKind, boolean>>>({});
  const [before, setBefore] = useState(false);
  useVesselColours();  // drawn again when the vessel colours change

  if (!node) {
    return (
      <aside className="inspector">
        <div className="inspector-empty">
          <h2>Select a step</h2>
          <p>Click any box on the canvas to see its result at full size, the model it used and how long it took.</p>
          <p className="faint">Every step runs inside this browser. Images are stored and processed locally.</p>
        </div>
      </aside>
    );
  }

  const spec = SPECS[node.data.type];
  if (!spec) {
    return (
      <aside className="inspector">
        <div className="inspector-empty">
          <h2>Unknown step</h2>
          <p>“{node.data.type}” is not in this version of RetiVASC (it comes from an older saved workflow). Delete it, or press Reset.</p>
        </div>
      </aside>
    );
  }
  const outputs = studio.executor.outputs(node.id);
  const inputs = studio.executor.inputs(node.id);
  const out = firstOutput(outputs);
  const adapter = studio.engine?.adapter ?? '';
  const model = spec.model ? studio.engine?.manifest.models[spec.model] : undefined;

  let base: ImageBitmap | undefined;
  let layerValues: Array<[LayerKind, LayerValue]> = [];
  if (out?.kind === 'fundus' || out?.kind === 'm0') base = before && out.before ? out.before : out.preview;
  else if (out && 'base' in out) base = out.base.preview;
  if (isLayer(out)) layerValues = [[out.kind, out]];
  if (node.data.type === 'view.overlay' && inputs) {
    if (inputs.image?.kind === 'm0') base = inputs.image.preview;
    layerValues = (['vessel', 'av', 'disc', 'fovea'] as LayerKind[]).flatMap((k) => {
      const v: NodeValue | undefined = inputs[k];
      return isLayer(v) ? [[k, v] as [LayerKind, LayerValue]] : [];
    });
  }
  const branches = out?.kind === 'bifurcations' ? out : undefined;
  const branchKinds: BranchKind[] = branches ? ['artery', 'vein'] : [];
  const shown = [
    ...layerValues.filter(([k]) => !hidden[k]).map(([, v]) => layerCanvas(v)),
    ...branchKinds.filter((k) => !hidden[k]).map((k) => branchCanvas(branches!, k)),
  ];

  const details: Array<[string, ReactNode]> = [];
  let footnote: string | undefined;
  if (out?.kind === 'fundus' && out.made === 'grip') {
    details.push(['From', out.source], ['Size', `${out.width} × ${out.height} px`], ['Enhancement', 'GRiP-v6 (statistics only, no neural network)'],
      ['Time', ms(out.ms ?? 0)]);
    footnote = "GRiP-v6, the lab's statistical enhancement, on the photo's field of view as AutoMorph's M0 finds it, put back into the photo: the same size as the photo, black outside the field of view, so it can stand in for it. A low-rank background from the photo in polar coordinates, the vessel detail lifted, brightness and colour brought to the level of good photos, then tone and a light CLAHE. The same as its Python original run at that size: no further apart than two runs of the original are. Use “Before” to compare.";
  } else if (out?.kind === 'fundus') {
    const sample = studio.samples.find((s) => `sample:${s.file}` === node.data.params.source);
    details.push(['File', out.name], ['Size', `${out.width} × ${out.height} px`]);
    if (sample) {
      details.push(['Image', sample.label], ['Licence', sample.license], ['Credit', <a href={sample.source} target="_blank" rel="noreferrer">{sample.author}</a>]);
    } else {
      details.push(['Origin', 'Opened from this computer; not uploaded']);
    }
  } else if (out?.kind === 'm0' && out.made === 'enhanced') {
    details.push(['From', out.source], ['Square', `${int(out.side)} × ${int(out.side)} px, as before enhancement`],
      ['Enhancement', node.data.params.quick ? 'TPOT at 256 × 256, resized back' : 'TPOT at 256 × 256, then the fusion head at 2048 × 2048'], ['Time', ms(out.ms)]);
    footnote = 'TPOT (Retinal-Research; ISBI 2025) enhances at 256 × 256. TPOT-SR\'s fusion head then puts the detail of the photograph back at 2048 × 2048, in tiles, and the result is resized to the size of the input, so every later step sees the same field of view as without enhancement. Use “Before” to compare.';
  } else if (out?.kind === 'm0' && out.made === 'vascx') {
    const g = out.geometry;
    details.push(['From', out.source], ['Field centre (x, y)', `${g.centreCol.toFixed(1)}, ${g.centreRow.toFixed(1)} px`], ['Field radius', `${g.radius.toFixed(1)} px`],
      ['Output square', `${int(out.side)} × ${int(out.side)} px`], ['Time', ms(out.ms)]);
    footnote = 'Follows retinalysis-fundusprep 1.3.0: the field of view is found on the red channel at 256 × 256 (polar edge path and a RANSAC circle) and cropped to 1024 × 1024 with OpenCV\'s bilinear warp.';
  } else if (out?.kind === 'm0' && node.data.type !== 'automorph.m0') {
    details.push(['From', out.source], ['Square', `${int(out.side)} × ${int(out.side)} px`], ['Time', ms(out.ms)]);
  } else if (out?.kind === 'm0') {
    const g = out.geometry;
    details.push(
      ['From', out.source],
      ['Field centre (row, col)', `${g.centreRow.toFixed(1)}, ${g.centreCol.toFixed(1)}`],
      ['Field radius', `${int(g.radius)} px`],
      ['Crop box (top, left, h, w)', g.bbox.map(int).join(', ')],
      ['Output square', `${int(out.side)} × ${int(out.side)} px`],
      ['Time', ms(out.ms)],
    );
  } else if (out?.kind === 'quality') {
    const r = out.result;
    QUALITY_CLASSES.forEach((c, i) => details.push([`P(${c})`, pct(r.probs[i], 2)]));
    details.push(['Grade', r.prediction], ['AutoMorph keeps it?', r.gradable ? 'Yes' : 'No']);
    footnote = 'AutoMorph keeps a photo graded Good, or Usable with P(Reject) under 25%.';
  } else if (out?.kind === 'vessel') {
    const count = out.mask.reduce((a, b) => a + b, 0);
    details.push([`Vessel pixels (${out.size}²)`, int(count)], ['Share of the field', pct(fovShare(count, out.size, out.base))]);
  } else if (out?.kind === 'av') {
    const c = countLabels(out.map.labels, 4);
    const share = (n: number) => pct(fovShare(n, out.map.width, out.base));
    details.push(['Artery', share(c[1])], ['Vein', share(c[2])], ['Crossing', share(c[3])]);
  } else if (out?.kind === 'disc') {
    const c = countLabels(out.map.labels, 3), n = out.map.width;
    details.push([`Optic disc (${n}²)`, `${int(c[1] + c[2])} px`]);
    if (spec.group !== 'vascx') details.push([`Cup (${n}²)`, `${int(c[2])} px`]);
  } else if (out?.kind === 'fovea') {
    details.push(['Fovea (x, y)', `${out.x.toFixed(1)}, ${out.y.toFixed(1)} px of ${int(out.size)}`]);
  } else if (out?.kind === 'bifurcations') {
    if (out.failed) details.push(['Not measured', out.failed]);
    else details.push(['Arteries', angleSummary(out.artery.points)], ['Veins', angleSummary(out.vein.points)],
      ['Root (x, y)', `${out.root[1]}, ${out.root[0]} px of ${int(out.size)}`], ['Time', ms(out.ms)]);
    if (out.gradable === false) details.push(['Photo quality', 'not gradable by AutoMorph’s rule; measured anyway, read with care']);
    if (out.warning) details.push(['Check', out.warning]);
    footnote = 'RetiFlow (Retinal-Research, MIT licence), run in this browser on RRWNet’s probability maps. The artery and vein masks are completed in the probability field, each gets a probability-guided centreline, and the original RBAD traversal runs on it from the root (the densest part of the vessel tree, near the optic disc), then again after short gaps are bridged. A branching point counts when its two daughter vessels meet at 20° to 120°, measured 5 px or more from the point.';
  }
  if (spec.group === 'vascx' && spec.model) {
    footnote = (footnote ? `${footnote} ` : '') + 'VascX (Eyened Reading Center, Rotterdam), CC BY-NC 4.0: non-commercial research use. Run as retinalysis-inference does: the same windows, Gaussian blending and flips.';
  }
  if (spec.model === 'quality' || spec.model === 'vessel' || spec.model === 'artery_vein') {
    footnote = (footnote ? `${footnote} ` : '') + 'The browser runs one member of the AutoMorph ensemble; the official pipeline averages all of them, so results can differ slightly.';
  }

  const head = (
    <header className="ihead">
      <div className={`ikicker g-${spec.group}`}>{GROUP_LABEL[spec.group]}</div>
      <h2>{spec.title}</h2>
      <p>{spec.subtitle}</p>
    </header>
  );
  if (node.data.type === 'input.folder') {
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          <FolderInspector nodeId={node.id} params={node.data.params} />
        </div>
      </aside>
    );
  }
  if (node.data.type === 'ai.report') {
    const st = node.data.state;
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          {st.status === 'running' ? (
            <>
              <ReportProgress since={st.since} text={st.text} effort={String(node.data.params.effort ?? 'medium')} />
              {st.text && <Markdown text={st.text} />}
            </>
          ) : out?.kind === 'report' ? (
            <ReportView key={out.chat} value={out} workflow={studio.workflow} />
          ) : (
            <>
              <p className="footnote">
                Connect any steps to this one and press Run: the lab’s language model writes up their results, and you can then ask
                about them. After a Photo folder it writes one report on all the photos. Only the numbers are sent, through the RetiVASC
                server; never the photographs.
              </p>
              <QuotaBar />
            </>
          )}
          {st.status === 'error' && <p className="error">{st.message}</p>}
        </div>
      </aside>
    );
  }
  if (node.data.type === 'view.table') {
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          {out?.kind === 'table' ? <TableView value={out} workflow={studio.workflow} full /> : (
            <p className="footnote">Connect any steps with results to this one and press Run: it shows their numbers as a table, one row per
              photo, to download as CSV. After a Photo folder it has a row for every photo. Connect an AI report to it, and the report also
              writes a table of what it found, from the same numbers.</p>
          )}
          {node.data.state.status === 'error' && <p className="error">{node.data.state.message}</p>}
        </div>
      </aside>
    );
  }
  if (out?.kind === 'features') {
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          <FeaturesView value={out} full />
          <p className="footnote">AutoMorph v2 M3, run in this browser: the same steps and arithmetic as the Python module. On the official M2 maps it reproduces every one of the 72 values bit for bit, except the fractal dimension, which agrees to about 15 significant digits.</p>
        </div>
      </aside>
    );
  }
  if (out?.kind === 'analysis' || node.data.type === 'server.analyze') {
    const st = node.data.state;
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          {st.status === 'running' ? (
            <SheetProgress message={st.message} fraction={st.fraction} steps={ANALYSIS_STEPS} />
          ) : out?.kind === 'analysis' ? (
            <AnalysisView value={out} full />
          ) : (
            <p className="footnote">The photo is sent to the RetiVASC server, which runs the complete AutoMorph v2: every ensemble member and all 72 vascular features. The browser steps use one member each, for a quick preview.</p>
          )}
          {st.status === 'error' && <p className="error">{st.message}</p>}
        </div>
      </aside>
    );
  }
  if (out?.kind === 'vascx' || node.data.type === 'server.vascx') {
    const st = node.data.state;
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          {st.status === 'running' ? (
            <SheetProgress message={st.message} fraction={st.fraction} />
          ) : out?.kind === 'vascx' ? (
            <VascxView value={out} full />
          ) : (
            <p className="footnote">The photo is sent to the RetiVASC server, which runs the official VascX unmodified: its preprocessing and models, then all the biomarkers of its full_v3 set (101 columns), as the original gives them.</p>
          )}
          {st.status === 'error' && <p className="error">{st.message}</p>}
        </div>
      </aside>
    );
  }
  if (out?.kind === 'tgen' || node.data.type === 'tgen.check') {
    const st = node.data.state;
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          {out?.kind === 'tgen' ? (
            <TgenView value={out} full />
          ) : (
            <p className="footnote">
              For the photos TGen could not grade. AutoMorph v2 grades each original (M0, M1), GRiP-v6 enhances it, and AutoMorph
              v2 grades the enhanced photo. Enhancing can draw vessels that are not there, so after the last photo you check every
              photo the enhancement rescued, here; only the ones you mark real go into the zip for TGen. Everything stays on this computer.
            </p>
          )}
          {st.status === 'error' && <p className="error">{st.message}</p>}
        </div>
      </aside>
    );
  }
  if (out?.kind === 'sheet' || node.data.type === 'study.sheet') {
    const st = node.data.state;
    return (
      <aside className="inspector">
        {head}
        <div className="iscroll">
          {st.status === 'running' ? (
            <SheetProgress message={st.message} fraction={st.fraction} />
          ) : out?.kind === 'sheet' ? (
            <SheetSummaryView value={out} full />
          ) : (
            <p className="footnote">Choose the photos and the sheet template, then press Run. The server runs AutoMorph v2, fills the sheet and audits it against the 33 checks of the manual.</p>
          )}
          {st.status === 'error' && <p className="error">{st.message}</p>}
        </div>
      </aside>
    );
  }
  return (
    <aside className="inspector">
      {head}
      <ImageView base={base} layers={shown} opacity={opacity} empty={node.data.state.status === 'blocked' ? node.data.state.message : undefined} />
      {(out?.kind === 'm0' || out?.kind === 'fundus') && out.before && (
        <div className="legend">
          <button className={`chip ${before ? '' : 'on'}`} onClick={() => setBefore(false)}>After</button>
          <button className={`chip ${before ? 'on' : ''}`} onClick={() => setBefore(true)}>Before</button>
        </div>
      )}
      {branches && (
        <div className="legend">
          {branchKinds.map((k) => (
            <button key={k} className={`chip ${hidden[k] ? '' : 'on'}`} onClick={() => setHidden({ ...hidden, [k]: !hidden[k] })}>
              {BRANCH_LABEL[k]}
            </button>
          ))}
          <input className="slider" type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} title="Layer opacity" />
          <div className="keys">
            {branchLegend().map(([label, color]) => (
              <span key={label}><span className="dot" style={{ background: color }} />{label}</span>
            ))}
          </div>
        </div>
      )}
      {layerValues.length > 0 && (
        <div className="legend">
          {layerValues.map(([k]) => (
            <button key={k} className={`chip ${hidden[k] ? '' : 'on'}`} onClick={() => setHidden({ ...hidden, [k]: !hidden[k] })}>
              {LAYER_LABEL[k]}
            </button>
          ))}
          <input className="slider" type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} title="Layer opacity" />
          <div className="keys">
            {layerValues.flatMap(([k]) => legend(k)).map(([label, color]) => (
              <span key={label}><span className="dot" style={{ background: color }} />{label}</span>
            ))}
          </div>
        </div>
      )}
      <div className="iscroll">
        {details.length > 0 && <Section title="Result"><Rows rows={details} /></Section>}
        {model && (
          <Section title="Model">
            <Rows
              rows={[
                ['Network', model.label],
                ['Ensemble', model.members],
                ['Input', `${model.input[2]} × ${model.input[3]} px`],
                ['Download', `${model.parts.length} file${model.parts.length > 1 ? 's' : ''} · ${mb(model.bytes)} (${model.float32 ? 'float32' : 'float16'} weights)`],
                ['Members', model.parts.map((p) => p.member).join(', ')],
                ['SHA-256', <code>{model.parts[0].sha256.slice(0, 16)}…{model.parts.length > 1 ? ` (+${model.parts.length - 1})` : ''}</code>],
              ]}
            />
          </Section>
        )}
        {out && 'timing' in out && out.timing && <Section title="Timing"><Rows rows={timingRows(out.timing, adapter)} /></Section>}
        {node.data.type === 'input.fundus' && !out && (
          <Section title="Source"><Rows rows={[['Selected', sourceName(String(node.data.params.source ?? ''))]]} /></Section>
        )}
        {footnote && <p className="footnote">{footnote}</p>}
        {node.data.state.status === 'error' && <p className="error">{node.data.state.message}</p>}
      </div>
    </aside>
  );
}
