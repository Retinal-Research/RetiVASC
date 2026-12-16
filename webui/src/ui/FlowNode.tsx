import { VascxView } from './VascxPanel';
import { TgenView } from './TgenPanel';
import { Handle, Position, type Node, type NodeProps } from '@xyflow/react';
import { useMemo, useRef, type DragEvent } from 'react';
import { DISC } from '../automorph/postprocess';
import { QUALITY_CLASSES } from '../automorph/types';
import { GROUP_LABEL, SPECS } from '../engine/specs';
import { addUpload, sourceName } from '../engine/sources';
import type { Bifurcation, DiscCupValue, NodeValue, QualityValue } from '../engine/values';
import { DEFAULT_VIEW, useStudio, type StudioNodeData } from './context';
import { int, mb, pct, statusText } from './format';
import { branchCanvas, countLabels, isLayer, LAYER_LABEL, layerCanvas, type LayerKind } from './render';
import { AnalysisView } from './AnalysisPanel';
import { FolderBody, FolderFoot } from './FolderPanel';
import { FeaturesView } from './FeaturesPanel';
import { Markdown } from './Markdown';
import { ReportProgress } from './ReportPanel';
import { seen, useVesselColours } from './vesselColours';
import { TableView } from './TablePanel';
import { NodeMenu } from './NodeMenu';
import { DEFAULT_REQUEST } from '../engine/prompt';
import { ANALYSIS_STEPS, SheetProgress, SheetSummaryView } from './SheetPanel';
import { DevicePick, FilePick, StudyPhotosBody } from './StudyNodes';
import { Thumb } from './Thumb';

export type StudioNode = Node<StudioNodeData, 'studio'>;

const THUMB_W = 248;
const THUMB_H = 168;

import { fovShare } from '../engine/summary';

export { fovShare };

/** Bounding box of the disc in base-preview pixels, padded, or undefined. */
export function discCrop(v: DiscCupValue): { x: number; y: number; w: number; h: number } | undefined {
  const { width, height, labels } = v.map;
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (labels[y * width + x] === DISC.background) continue;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  if (x1 < 0) return undefined;
  const s = v.base.preview.width / width;
  const side = Math.max(x1 - x0, y1 - y0) * 2.2 + 8;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  return { x: (cx - side / 2) * s, y: (cy - side / 2) * s, w: side * s, h: side * s };
}

/** The input of a pipeline: one photo, or a folder whose photos each go through the steps after it. */
function InputMode({ id, type }: { id: string; type: string }) {
  const studio = useStudio();
  return (
    <div className="seg" role="radiogroup" aria-label="Input">
      {([['input.fundus', 'One photo'], ['input.folder', 'A folder (up to 1000 images)']] as const).map(([t, label]) => (
        <button key={t} role="radio" aria-checked={type === t} className={type === t ? 'on' : ''} disabled={studio.running}
                onClick={() => studio.setType(id, t)}>{label}</button>
      ))}
    </div>
  );
}

function QualityBars({ value }: { value: QualityValue }) {
  const { probs, prediction, gradable } = value.result;
  return (
    <div className="quality">
      {QUALITY_CLASSES.map((c, i) => (
        <div key={c} className={`qrow ${prediction === c ? 'top' : ''}`}>
          <span className="qlabel">{c}</span>
          <span className="qbar"><span className={`qfill q${i}`} style={{ width: pct(probs[i]) }} /></span>
          <span className="qval">{pct(probs[i], 1)}</span>
        </div>
      ))}
      <div className={`verdict ${gradable ? 'ok' : 'bad'}`}>
        {gradable ? 'Gradable — AutoMorph keeps it' : 'Not gradable — AutoMorph drops it'}
      </div>
    </div>
  );
}

/** A step this version does not have (from an older saved workflow): shown, so it can be deleted, instead of failing. */
export function FlowNode(props: NodeProps<StudioNode>) {
  if (!SPECS[props.data.type]) {
    return (
      <div className={`node st-error${props.selected ? ' selected' : ''}`}>
        <header className="node-head">
          <div className="node-title">Unknown step</div>
          <div className="node-sub">“{props.data.type}” is not in this version of RetiVASC. Delete it, or press Reset.</div>
        </header>
      </div>
    );
  }
  return <KnownNode {...props} />;
}

function KnownNode({ id, data, selected }: NodeProps<StudioNode>) {
  const studio = useStudio();
  const spec = SPECS[data.type];
  const fileInput = useRef<HTMLInputElement>(null);
  const outputs = studio.executor.outputs(id);
  const inputs = studio.executor.inputs(id);
  const version = data.state.version;
  const model = spec.model ? studio.engine?.manifest.models[spec.model] : undefined;

  const openFile = async (file: File | undefined) => {
    if (!file) return;
    const source = addUpload(file.name, await file.arrayBuffer());
    studio.setParams(id, { source });
  };
  const onDrop = (e: DragEvent) => {
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    e.preventDefault();
    e.stopPropagation();
    void openFile(file);
  };

  const colours = useVesselColours();  // thumbnails drawn again when the vessel colours change
  const body = useMemo(() => {
    const out = outputs ? Object.values(outputs)[0] : undefined;
    switch (data.type) {
      case 'input.fundus': {
        const source = String(data.params.source ?? '');
        const sample = studio.samples.find((s) => `sample:${s.file}` === source);
        const v = out?.kind === 'fundus' ? out : undefined;
        return (
          <div className="fundus" onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
            <InputMode id={id} type={data.type} />
            <div className="row">
              <select className="select" value={source} onChange={(e) => studio.setParams(id, { source: e.target.value })}>
                {studio.samples.map((s) => (
                  <option key={s.file} value={`sample:${s.file}`}>{s.label}</option>
                ))}
                {!sample && <option value={source}>{sourceName(source)}</option>}
              </select>
              <button className="btn small" onClick={() => fileInput.current?.click()}>Open…</button>
              <input ref={fileInput} type="file" accept="image/*" hidden onChange={(e) => void openFile(e.target.files?.[0])} />
            </div>
            <Thumb base={v?.preview} width={THUMB_W} height={150} />
            <div className="meta">
              {v ? `${v.width} × ${v.height} px` : sample ? `${sample.width} × ${sample.height} px` : sourceName(source)}
              {sample && <span className="faint"> · {sample.license}</span>}
            </div>
            <div className="hint">Drop a photo here. It stays on this computer.</div>
          </div>
        );
      }
      case 'automorph.m0':
      case 'vascx.prep': {
        const v = out?.kind === 'm0' ? out : undefined;
        return (
          <>
            <Thumb base={v?.preview} width={THUMB_W} height={THUMB_H} />
            {v && <div className="meta">field radius {int(Math.round(v.geometry.radius))} px · square {int(v.side)} px</div>}
          </>
        );
      }
      case 'retivasc.enhance': {
        const v = out?.kind === 'm0' ? out : undefined;
        const half = (THUMB_W - 6) / 2;
        const original = v?.before ?? (inputs?.image?.kind === 'm0' ? inputs.image.preview : undefined);
        return (
          <>
            <div className="pair">
              <figure><Thumb base={original} width={half} height={half} /><figcaption>Before</figcaption></figure>
              <figure><Thumb base={v?.preview} width={half} height={half} /><figcaption>After</figcaption></figure>
            </div>
            {v?.timing && <div className="meta">{data.params.quick ? 'TPOT at 256, resized back' : 'TPOT at 256 · fusion at 2048'} · square {int(v.side)} px</div>}
          </>
        );
      }
      case 'retivasc.grip': {
        const v = out?.kind === 'fundus' ? out : undefined;
        const half = (THUMB_W - 6) / 2;
        const original = v?.before ?? (inputs?.image?.kind === 'm0' ? inputs.image.preview : undefined);
        return (
          <>
            <div className="pair">
              <figure><Thumb base={original} width={half} height={half} /><figcaption>Before</figcaption></figure>
              <figure><Thumb base={v?.preview} width={half} height={half} /><figcaption>After</figcaption></figure>
            </div>
            {v && <div className="meta">{v.width} × {v.height} px{v.ms ? ` · ${(v.ms / 1000).toFixed(1)} s` : ''}</div>}
          </>
        );
      }
      case 'tgen.check': {
        const v = out?.kind === 'tgen' ? out : undefined;
        return (
          <div className="study">
            <FilePick label="TGen's list of failed photos (.csv, optional)" accept=".csv" id={String(data.params.listId ?? '')}
                      onPick={(listId) => studio.setParams(id, { listId })} />
            {v ? <TgenView value={v} /> : <div className="empty">Choose the folder of photos TGen could not grade, then press Run. After the last photo, open this step on the right to check the rescued ones.</div>}
          </div>
        );
      }
      case 'vascx.fovea': {
        const v = out?.kind === 'fovea' ? out : undefined;
        return (
          <>
            <Thumb base={v?.base.preview} layers={v ? [layerCanvas(v)] : []} width={THUMB_W} height={THUMB_H} />
            {v && <div className="meta">fovea at {int(v.x)}, {int(v.y)} px (of {int(v.size)})</div>}
          </>
        );
      }
      case 'automorph.m1':
        return out?.kind === 'quality' ? <QualityBars value={out} /> : <div className="empty">Run to grade the photo</div>;
      case 'automorph.vessel':
      case 'vascx.vessel': {
        const v = out?.kind === 'vessel' ? out : undefined;
        const count = v ? v.mask.reduce((a, b) => a + b, 0) : 0;
        return (
          <>
            <Thumb base={v?.base.preview} layers={v ? [layerCanvas(v)] : []} width={THUMB_W} height={THUMB_H} />
            {v && <div className="meta">vessels cover {pct(fovShare(count, v.size, v.base))} of the field</div>}
          </>
        );
      }
      case 'automorph.av':
      case 'vascx.av':
      case 'retivasc.rrwnet': {
        const v = out?.kind === 'av' ? out : undefined;
        // RRWNet gives vessels too: under its arteries and veins, as its AV3 map shows them
        const under = data.type === 'retivasc.rrwnet' && outputs?.vessel?.kind === 'vessel' ? [layerCanvas(outputs.vessel)] : [];
        const c = v ? countLabels(v.map.labels, 4) : [];
        return (
          <>
            <Thumb base={v?.base.preview} layers={v ? [...under, layerCanvas(v)] : []} width={THUMB_W} height={THUMB_H} />
            {v && (
              <div className="meta">
                <span className="dot" style={{ background: seen('artery', colours) }} /> artery {pct(fovShare(c[1], v.map.width, v.base))}
                <span className="dot" style={{ background: seen('vein', colours) }} /> vein {pct(fovShare(c[2], v.map.width, v.base))}
              </div>
            )}
          </>
        );
      }
      case 'retivasc.retiflow': {
        const v = out?.kind === 'bifurcations' ? out : undefined;
        const mean = (points: Bifurcation[]) => (points.length ? `${(points.reduce((a, p) => a + p.angle, 0) / points.length).toFixed(0)}°` : '–');
        return (
          <>
            <label className="scheck" title="AutoMorph's rule measures only gradable photos; RetiFlow measures every photo unless this is off">
              <input type="checkbox" checked={data.params.measureAll !== false} onChange={(e) => studio.setParams(id, { measureAll: e.target.checked })} />
              Measure anyway when not gradable
            </label>
            <Thumb base={v?.base.preview} layers={v ? [branchCanvas(v, 'artery'), branchCanvas(v, 'vein')] : []} width={THUMB_W} height={THUMB_H} />
            {v && (
              <div className="meta">
                <span className="dot" style={{ background: seen('artery', colours) }} /> {v.artery.points.length} · {mean(v.artery.points)}
                <span className="dot" style={{ background: seen('vein', colours) }} /> {v.vein.points.length} · {mean(v.vein.points)}
                <span className="faint"> branching points · mean angle</span>
              </div>
            )}
            {v?.failed && <div className="meta warn">Not measured: {v.failed}</div>}
            {v && !v.failed && (v.gradable === false || v.warning) && (
              <div className="meta warn">{v.warning ? 'Vessel map looks implausible: check it' : 'Photo not gradable: read with care'}</div>
            )}
          </>
        );
      }
      case 'view.table': {
        const v = out?.kind === 'table' ? out : undefined;
        return v ? <TableView value={v} workflow={studio.workflow} />
          : <div className="empty">Connect steps with results (or an AI report), then Run</div>;
      }
      case 'retivasc.gpt':
        return (
          <div className="soon-card">
            <strong>Coming soon</strong>
            <p>RetinalGPT, the lab’s conversational assistant for retinal photographs, will answer questions about the photo here. It is being prepared for RetiVASC.</p>
          </div>
        );
      case 'retivasc.retify':
        return (
          <div className="soon-card">
            <strong>Coming soon</strong>
            <p>Retify, a module of the lab, is being prepared for RetiVASC and will be added here.</p>
          </div>
        );
      case 'automorph.disc':
      case 'vascx.disc': {
        const v = out?.kind === 'disc' ? out : undefined;
        const c = v ? countLabels(v.map.labels, 3) : [];
        const crop = v ? discCrop(v) : undefined;
        return (
          <>
            <Thumb base={v?.base.preview} layers={v ? [layerCanvas(v)] : []} crop={crop} width={THUMB_W} height={150} />
            {v && (
              <div className="meta">
                {!crop ? 'no optic disc found' : data.type === 'vascx.disc' ? `disc ${int(c[1])} px (at ${v.map.width}²)` : `disc ${int(c[1] + c[2])} px · cup ${int(c[2])} px (at ${v.map.width}²)`}
              </div>
            )}
          </>
        );
      }
      case 'view.overlay': {
        const base = inputs?.image?.kind === 'm0' ? inputs.image : undefined;
        const view = data.view ?? DEFAULT_VIEW;
        const present = (['vessel', 'av', 'disc', 'fovea'] as LayerKind[]).filter((k) => isLayer(inputs?.[k]));
        const layers = present.filter((k) => view.layers[k]).map((k) => layerCanvas(inputs![k] as Parameters<typeof layerCanvas>[0]));
        const quality = inputs?.quality?.kind === 'quality' ? inputs.quality.result : undefined;
        return (
          <>
            <div className="view-frame">
              <Thumb base={base?.preview} layers={layers} opacity={view.opacity} width={300} height={300} />
              {quality && (
                <span className={`badge ${quality.gradable ? 'ok' : 'bad'}`}>
                  {quality.prediction} · {quality.gradable ? 'gradable' : 'not gradable'}
                </span>
              )}
            </div>
            {present.length > 0 && (
              <div className="row wrap">
                {present.map((k) => (
                  <button
                    key={k}
                    className={`chip ${view.layers[k] ? 'on' : ''}`}
                    onClick={() => studio.setView(id, { ...view, layers: { ...view.layers, [k]: !view.layers[k] } })}
                  >
                    {LAYER_LABEL[k]}
                  </button>
                ))}
                <input
                  className="slider"
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={view.opacity}
                  onChange={(e) => studio.setView(id, { ...view, opacity: Number(e.target.value) })}
                  title="Layer opacity"
                />
              </div>
            )}
            {!base && <div className="empty">Connect a cropped photo and run</div>}
          </>
        );
      }
      case 'automorph.m3': {
        const v = out?.kind === 'features' ? out : undefined;
        return (
          <>
            <label className="scheck" title="AutoMorph measures vessels on gradable photos only">
              <input type="checkbox" checked={!!data.params.measureAll} onChange={(e) => studio.setParams(id, { measureAll: e.target.checked })} />
              Measure anyway when not gradable
            </label>
            {v ? <FeaturesView value={v} /> : <div className="empty">Connect M0 and the three M2 steps, then run</div>}
          </>
        );
      }
      case 'ai.report': {
        const v = out?.kind === 'report' ? out : undefined;
        const folderScope = v?.facts.scope === 'folder';
        const text = data.state.status === 'running' ? data.state.text : v?.text;
        return (
          <div className="ai">
            <label className="sfield">
              <span className="ai-label">
                Prompt
                {data.params.prompt ? <button className="linkbtn" onClick={() => studio.setParams(id, { prompt: '' })}>Default</button> : null}
              </span>
              <textarea className="select ai-prompt" rows={4} value={String(data.params.prompt || DEFAULT_REQUEST[folderScope ? 'folder' : 'photo'])}
                        onChange={(e) => studio.setParams(id, { prompt: e.target.value === DEFAULT_REQUEST[folderScope ? 'folder' : 'photo'] ? '' : e.target.value })}
                        title="What to write. The rules the model follows are fixed on the RetiVASC server." />
            </label>
            <label className="sfield">
              <span>Reasoning</span>
              <select className="select" value={String(data.params.effort ?? 'medium')} onChange={(e) => studio.setParams(id, { effort: e.target.value })}
                      title="How hard the model thinks before it writes: higher is slower and costs more">
                <option value="low">Low · fastest</option>
                <option value="medium">Medium</option>
                <option value="high">High · most thorough</option>
              </select>
            </label>
            {data.state.status === 'running' && (
              <ReportProgress compact since={data.state.since} text={data.state.text} effort={String(data.params.effort ?? 'medium')} />
            )}
            {text ? (
              <div className="ai-text"><Markdown text={text} /></div>
            ) : data.state.status !== 'running' && (
              <div className="empty">Connect the steps to report on, then Run. After a folder, it writes one report on all photos.</div>
            )}
            {v && (
              <div className="meta">
                {v.writer === 'online' ? `${v.model} · the lab’s API` : `${v.model} on this computer · ${v.result?.tokensPerSecond.toFixed(0)} tokens/s`}
                {v.unchecked.length || v.judged.length ? ' · see the checks' : ' · numbers checked'}
              </div>
            )}
          </div>
        );
      }
      case 'input.folder':
        return (
          <>
            <InputMode id={id} type={data.type} />
            <FolderBody nodeId={id} params={data.params} />
          </>
        );
      case 'server.analyze': {
        const v = out?.kind === 'analysis' ? out : undefined;
        return (
          <div className="study">
            <DevicePick value={String(data.params.device ?? '')} onPick={(device) => studio.setParams(id, { device })} />
            {data.state.status === 'running' ? (
              <SheetProgress message={data.state.message} fraction={data.state.fraction} steps={ANALYSIS_STEPS} />
            ) : v ? (
              <AnalysisView value={v} />
            ) : (
              <div className="empty">Connect a photo and press Run. It is sent to the RetiVASC server, which runs the complete AutoMorph v2.</div>
            )}
          </div>
        );
      }
      case 'server.vascx': {
        const v = out?.kind === 'vascx' ? out : undefined;
        return (
          <div className="study">
            {data.state.status === 'running' ? (
              <SheetProgress message={data.state.message} fraction={data.state.fraction} />
            ) : v ? (
              <VascxView value={v} />
            ) : (
              <div className="empty">Connect a photo and press Run. It is sent to the RetiVASC server, which runs the official VascX: its models, then all its biomarkers.</div>
            )}
          </div>
        );
      }
      case 'study.photos': {
        const v = out?.kind === 'run' ? out : undefined;
        return <StudyPhotosBody params={data.params} setParams={(patch) => studio.setParams(id, patch)} photos={v?.photos} />;
      }
      case 'study.sheet': {
        const v = out?.kind === 'sheet' ? out : undefined;
        return (
          <div className="study">
            <FilePick label="Sheet template" id={String(data.params.templateId ?? '')} onPick={(templateId) => studio.setParams(id, { templateId })} />
            <FilePick label="Previous version (for the change log, optional)" id={String(data.params.previousId ?? '')} onPick={(previousId) => studio.setParams(id, { previousId })} />
            <label className="sfield">
              <span>Output file name</span>
              <input className="select" value={String(data.params.outName ?? '')} onChange={(e) => studio.setParams(id, { outName: e.target.value })} />
            </label>
            <label className="scheck">
              <input type="checkbox" checked={!!data.params.strict} onChange={(e) => studio.setParams(id, { strict: e.target.checked })} />
              Strict: never pick among several photos
            </label>
            <DevicePick value={String(data.params.device ?? '')} onPick={(device) => studio.setParams(id, { device })} />
            {data.state.status === 'running' ? (
              <SheetProgress message={data.state.message} fraction={data.state.fraction} />
            ) : v ? (
              <SheetSummaryView value={v} />
            ) : (
              <div className="empty">Choose the photos and the sheet template, then press Run</div>
            )}
          </div>
        );
      }
      default:
        return null;
    }
  }, [data.type, data.params, data.view, data.state, version, outputs, inputs, studio.samples, colours]);

  const s = data.state;
  return (
    <div className={`node g-${spec.group} st-${s.status}${selected ? ' selected' : ''}`}>
      <header className="node-head">
        <div className="node-kicker">
          <span className="kdot" />
          {GROUP_LABEL[spec.group]}
          {model && <span className="kmodel">{mb(model.bytes)}</span>}
          <NodeMenu id={id} />
        </div>
        <div className="node-title">{spec.title}{spec.soon && <span className="soon">Coming soon</span>}</div>
        <div className="node-sub">{spec.subtitle}</div>
      </header>
      {(spec.inputs.length > 0 || spec.outputs.length > 0) && (
        <div className="ports">
          <div className="ports-col">
            {spec.inputs.map((p) => (
              <div className="port in" key={p.id}>
                <Handle type="target" position={Position.Left} id={p.id} className={`h t-${p.type}`} />
                <span>{p.label}{p.optional && <i> · optional</i>}</span>
              </div>
            ))}
          </div>
          <div className="ports-col right">
            {spec.outputs.map((p) => (
              <div className="port out" key={p.id}>
                <span>{p.label}</span>
                <Handle type="source" position={Position.Right} id={p.id} className={`h t-${p.type}`} />
              </div>
            ))}
          </div>
        </div>
      )}
      <div className="node-body nodrag nowheel">
        {model && model.parts.length > 1 && (
          <label className="scheck" title="The complete ensemble is what AutoMorph v2 runs; one model is faster on slow computers">
            <input type="checkbox" checked={!!data.params.quick} onChange={(e) => studio.setParams(id, { quick: e.target.checked })} />
            Quick: 1 of {model.parts.length} models
          </label>
        )}
        {body}
      </div>
      {data.type === 'input.folder' ? (
        <FolderFoot nodeId={id} params={data.params} />
      ) : (
        <footer className="node-foot">
          <span className="sdot" />
          <span className="stext" title={statusText(s)}>{statusText(s)}</span>
          {s.status === 'running' && s.fraction !== undefined && (
            <span className="sbar"><span style={{ width: pct(s.fraction, 0) }} /></span>
          )}
        </footer>
      )}
    </div>
  );
}

export function firstOutput(outputs: Record<string, NodeValue> | undefined): NodeValue | undefined {
  return outputs ? Object.values(outputs)[0] : undefined;
}
