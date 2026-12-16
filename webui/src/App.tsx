import {
  addEdge,
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesInitialized,
  useNodesState,
  useReactFlow,
  type Connection,
  type Edge,
  type IsValidConnection,
} from '@xyflow/react';
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type DragEvent } from 'react';
import { Executor, type NodeState, type RunSummary } from './engine/executor';
import { loadSamples, type Sample } from './engine/sources';
import { acceptsType, modelsUsed, SPECS, type PortSpec } from './engine/specs';
import type { PortType } from './engine/values';
import { WORKFLOWS, type WorkflowFile } from './engine/workflows';
import { engine, siteModels } from './runtime/engine';
import type { EngineInfo, GpuChoice, ModelKey, ModelNeed, ModelStatus, Progress } from './runtime/protocol';
import { StudioContext, type Studio, type StudioNodeData, type ViewSettings } from './ui/context';
import { FlowNode, type StudioNode } from './ui/FlowNode';
import { RemovableEdge } from './ui/RemovableEdge';
import { Home } from './ui/Home';
import { Inspector } from './ui/Inspector';
import { DRAG_TYPE, Sidebar } from './ui/Sidebar';
import { RunBar, TopBar, type PreloadState } from './ui/TopBar';
import { Launch } from './ui/Launch';
import { firstVisit, Tour, tourFrom, type TourStep, type TourView } from './ui/Tour';
import { mb } from './ui/format';
import { useAppearance } from './ui/appearance';
import { Login, useAccount } from './ui/Login';
import { PerfBar } from './ui/PerfBar';
import { useFolderRun } from './ui/FolderPanel';
import { api } from './server/api';
import { exposeTestHooks } from './testHooks';
import { llm } from './llm/llm';
import { stopWriting } from './engine/report';
import type { LlmManifest, LlmStatus } from './llm/protocol';
import { Grip } from './ui/Grip';
import { isNum, recall, remember, useRemembered } from './remember';

const nodeTypes = { studio: FlowNode };
const edgeTypes = { removable: RemovableEdge };

/** Edge colour per port type; the values live in styles.css so they follow the theme. */
const portColor = (type: PortType | undefined) => (type ? `var(--port-${type})` : 'var(--faint)');

const IDLE: NodeState = { status: 'idle', version: 0 };

/** The inspector's width; it can be dragged between these, leaving the canvas some room. */
const INSPECTOR_W = 392;
const inspectorMax = () => window.innerWidth - 248 - 360;

/** The pipeline the canvas opens with: ours when it is there. */
const FIRST = WORKFLOWS.find((w) => w.id === 'retivasc') ?? WORKFLOWS[0];
const PIPELINES = WORKFLOWS.filter((w) => w.section === 'pipeline');

/** The home page, or the canvas (#studio, so a reload stays on the canvas). */
type View = 'home' | 'studio';
const viewOf = (): View => (window.location.hash === '#studio' ? 'studio' : 'home');

function port(nodes: StudioNode[], nodeId: string, handle: string | null | undefined, side: 'source' | 'target'): PortSpec | undefined {
  const node = nodes.find((n) => n.id === nodeId);
  const spec = node && SPECS[node.data.type];
  const ports = side === 'source' ? spec?.outputs : spec?.inputs;
  return ports?.find((p) => p.id === handle);
}

const portType = (nodes: StudioNode[], nodeId: string, handle: string | null | undefined, side: 'source' | 'target'): PortType | undefined => {
  const type = port(nodes, nodeId, handle, side)?.type;
  return type === 'any' ? undefined : type;  // only inputs take any kind
};

function styledEdge(nodes: StudioNode[], e: { source: string; sourceHandle: string; target: string; targetHandle: string }): Edge {
  const type = portType(nodes, e.source, e.sourceHandle, 'source');
  return {
    id: `${e.source}.${e.sourceHandle}->${e.target}.${e.targetHandle}`,
    ...e,
    type: 'removable',
    style: { stroke: portColor(type), strokeWidth: 2 },
  };
}

function toNodes(wf: WorkflowFile): StudioNode[] {
  return wf.nodes.map((n) => ({
    id: n.id,
    type: 'studio',
    position: n.position,
    data: { type: n.type, params: { ...(SPECS[n.type]?.defaults ?? {}), ...(n.params ?? {}) }, state: IDLE },
  }));
}

/** A workflow's steps (their saved parameters only: no local files, no folder) and connections, to compare with its default. */
function shape(wf: WorkflowFile): string {
  const nodes = toNodes(wf).map((n) => {
    const params = savedParams(n.data.params);
    return [n.id, n.data.type, Math.round(n.position.x), Math.round(n.position.y), Object.keys(params).sort().map((k) => [k, params[k]])];
  }).sort((a, b) => String(a[0]).localeCompare(String(b[0])));
  const edges = wf.edges.map((e) => `${e.source}.${e.sourceHandle}>${e.target}.${e.targetHandle}`).sort();
  return JSON.stringify([nodes, edges]);
}

/** The parameters worth keeping in a file or in the browser: a local photo or folder cannot be. */
function savedParams(p: Record<string, unknown>): Record<string, unknown> {
  const params = { ...p };
  if (typeof params.source === 'string' && !params.source.startsWith('sample:')) delete params.source;
  delete params.folderId;
  return params;
}

const isEdits = (v: unknown): v is Record<string, WorkflowFile> => !!v && typeof v === 'object' && !Array.isArray(v);
/** A remembered workflow this version can still show: every step type exists and every connection still fits
 *  (an older version's steps or ports may differ). */
const usable = (wf: WorkflowFile | undefined): wf is WorkflowFile => {
  if (!wf || !Array.isArray(wf.nodes) || !Array.isArray(wf.edges) || !wf.nodes.every((n) => !!SPECS[n.type])) return false;
  const types = new Map(wf.nodes.map((n) => [n.id, n.type]));
  return wf.edges.every((e) => {
    const from = SPECS[types.get(e.source) ?? '']?.outputs.find((p) => p.id === e.sourceHandle);
    const to = SPECS[types.get(e.target) ?? '']?.inputs.find((p) => p.id === e.targetHandle);
    return !!from && !!to && (from.type === 'any' || acceptsType(to, from.type));
  });
};

/** A step and every step it needs, directly or not. */
function upstream(edges: Edge[], start: string): Set<string> {
  const seen = new Set([start]);
  const queue = [start];
  while (queue.length) {
    const id = queue.shift()!;
    for (const e of edges) if (e.target === id && !seen.has(e.source)) { seen.add(e.source); queue.push(e.source); }
  }
  return seen;
}

function downstream(edges: Edge[], start: string): Set<string> {
  const seen = new Set([start]);
  const queue = [start];
  while (queue.length) {
    const id = queue.shift()!;
    for (const e of edges) if (e.source === id && !seen.has(e.target)) { seen.add(e.target); queue.push(e.target); }
  }
  return seen;
}

export function App() {
  const executor = useRef(new Executor()).current;
  const [appearance, setAppearance, theme] = useAppearance();
  const [account, setAccount] = useAccount();
  const flow = useReactFlow<StudioNode, Edge>();
  const [nodes, setNodes, onNodesChange] = useNodesState<StudioNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [selected, setSelected] = useState<string | undefined>();
  // the tutorial: by itself on the first visit, and from the Tutorial button
  const [tour, setTour] = useState<TourStep[] | undefined>(() => (firstVisit() ? tourFrom(viewOf()) : undefined));
  const [engineInfo, setEngineInfo] = useState<EngineInfo>();
  const [engineError, setEngineError] = useState<string>();
  // the models this site has, read before the engine starts (for the home page)
  const [installed, setInstalled] = useState<Set<string>>();
  const [gpu, setGpu] = useState<GpuChoice>(engine.gpu);
  const [modelStatus, setModelStatus] = useState<ModelStatus>();
  const [preloading, setPreloading] = useState<Progress>();
  // the language model of the AI report step: null when this site has none
  const [llmManifest, setLlmManifest] = useState<LlmManifest | null>();
  const [llmStatus, setLlmStatus] = useState<LlmStatus>();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [running, setRunning] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [lastRun, setLastRun] = useState<RunSummary>();
  const [name, setName] = useState(FIRST.name);
  const nameRef = useRef(name);
  nameRef.current = name;
  // each library workflow as the person left it: switching away and back keeps their changes (with their photo, until the
  // page closes), and the browser keeps them across visits; Reset goes back to the default
  const kept = useRef(new Map(Object.entries(recall('workflow-edits', {}, isEdits)).filter(([, wf]) => usable(wf))));
  const [view, setViewMode] = useState<View>(viewOf);
  // the launch screen while the engine starts, each time the canvas opens
  const [launching, setLaunching] = useState(() => viewOf() === 'studio');
  const [inspectorW, setInspectorW] = useRemembered('inspector-width', INSPECTOR_W, isNum);
  const nodesRef = useRef(nodes);
  const edgesRef = useRef(edges);
  nodesRef.current = nodes;
  edgesRef.current = edges;
  const counter = useRef(1);
  const fitPending = useRef(false);
  const nodesReady = useNodesInitialized();
  const folderRun = useFolderRun(executor);

  // closing the page stops a folder run; finished photos are kept, but say so
  useEffect(() => {
    if (!folderRun?.running) return;
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [folderRun?.running]);

  // frame a freshly loaded workflow once React Flow has measured its nodes
  useEffect(() => {
    if (!nodesReady || !fitPending.current) return;
    fitPending.current = false;
    void flow.fitView({ padding: 0.06, duration: 250, maxZoom: 1 });
  }, [nodesReady, flow]);

  const patchNode = useCallback(
    (id: string, patch: Partial<StudioNodeData>) =>
      setNodes((ns) => ns.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...patch } } : n))),
    [setNodes],
  );

  const refreshModels = useCallback(
    () => engine.call<ModelStatus>({ op: 'status' }).then(setModelStatus, () => setModelStatus(undefined)),
    [],
  );

  const busy = useRef(false);
  const again = useRef(false);  // a run asked for while another runs (e.g. a workflow opened mid-run)
  // quiet: the photo step opening its photo by itself (no Running…, no run summary); a Run pressed meanwhile waits for it
  const quietRun = useRef<Promise<void> | undefined>(undefined);
  const run = useCallback(async (target?: string, quiet = false): Promise<RunSummary | undefined> => {
    if (busy.current) {
      if (quiet) return;
      if (quietRun.current) {
        await quietRun.current;
        return runRef.current(target);
      }
      again.current = true;
      return;
    }
    busy.current = true;
    if (!quiet) setRunning(true);
    let release = () => {};
    if (quiet) quietRun.current = new Promise<void>((r) => { release = r; });
    try {
      await engine.boot();
      const graphNodes = nodesRef.current.map((n) => ({ id: n.id, type: n.data.type, params: n.data.params }));
      const graphEdges = edgesRef.current.map((e) => ({ source: e.source, sourceHandle: e.sourceHandle ?? '', target: e.target, targetHandle: e.targetHandle ?? '' }));
      const only = target ? upstream(edgesRef.current, target) : undefined;
      const summary = await executor.run(graphNodes, graphEdges, (id, state) => patchNode(id, { state }), only);
      if (!quiet) setLastRun(summary);
      void refreshModels();
      return summary;
    } catch (error) {
      setLastRun({ ms: 0, errors: 1, ran: 0, blocked: 0, photos: 0 });
      window.alert(error instanceof Error ? error.message : String(error));
    } finally {
      busy.current = false;
      quietRun.current = undefined;
      release();
      setRunning(false);
      setStopping(false);
      if (again.current) {
        again.current = false;
        setTimeout(() => void runRef.current?.(), 0);
      }
    }
  }, [executor, patchNode, refreshModels]);
  const runRef = useRef(run);
  runRef.current = run;

  const load = useCallback(
    (wf: WorkflowFile, autorun = false) => {
      // files saved before the AI report's input was named "context"
      const ai = new Set(wf.nodes.filter((n) => n.type === 'ai.report').map((n) => n.id));
      wf = { ...wf, edges: wf.edges.map((e) => (ai.has(e.target) && e.targetHandle === 'results' ? { ...e, targetHandle: 'context' } : e)) };
      const ns = toNodes(wf);
      setNodes(ns);
      setEdges(wf.edges.map((e) => styledEdge(ns, e)));
      setName(wf.name);
      setSelected(undefined);
      setLastRun(undefined);
      nodesRef.current = ns;
      edgesRef.current = wf.edges.map((e) => styledEdge(ns, e));
      fitPending.current = true;
      if (autorun) void run();
    },
    [flow, run, setEdges, setNodes],
  );

  /** The canvas as it is now, as a workflow file (with its local photo when `files`). */
  const current = useCallback((files: boolean): WorkflowFile => ({
    format: 'retivasc-studio/1',
    name: nameRef.current,
    nodes: nodesRef.current.map((n) => ({ id: n.id, type: n.data.type, position: n.position, params: files ? { ...n.data.params } : savedParams(n.data.params) })),
    edges: edgesRef.current.map((e) => ({ source: e.source, sourceHandle: e.sourceHandle ?? '', target: e.target, targetHandle: e.targetHandle ?? '' })),
  }), []);

  /** Open a library workflow as it was left; the one on the canvas is kept for later. */
  const switchTo = useCallback((wf: WorkflowFile) => {
    if (nodesRef.current.length && WORKFLOWS.some((w) => w.name === nameRef.current)) kept.current.set(nameRef.current, current(true));
    const left = kept.current.get(wf.name);
    if (left && !usable(left)) kept.current.delete(wf.name);
    load(usable(left) ? { ...wf, nodes: left.nodes, edges: left.edges } : wf);
  }, [current, load]);

  /** Back to the library's default of the workflow on the canvas. */
  const reset = useCallback(() => {
    const wf = WORKFLOWS.find((w) => w.name === nameRef.current);
    if (!wf) return;
    kept.current.delete(wf.name);
    load(wf);
  }, [load]);

  // the browser keeps the changed library workflows (without local photos), for the next visit
  const [edited, setEdited] = useState<string[]>([]);
  useEffect(() => {
    const t = setTimeout(() => {
      const wf = WORKFLOWS.find((w) => w.name === name);
      if (wf) {
        const now = current(false);
        if (shape(now) === shape(wf)) kept.current.delete(name);
        else if (!kept.current.has(name) || shape(kept.current.get(name)!) !== shape(now)) kept.current.set(name, current(true));
      }
      const store: Record<string, WorkflowFile> = {};
      for (const [k, f] of kept.current) {
        const def = WORKFLOWS.find((w) => w.name === k);
        const saved = { ...f, nodes: f.nodes.map((n) => ({ ...n, params: savedParams(n.params ?? {}) })) };
        if (def && shape(saved) !== shape(def)) store[k] = saved;
      }
      remember('workflow-edits', Object.keys(store).length ? store : undefined);
      setEdited(Object.keys(store));
    }, 400);
    return () => clearTimeout(t);
  }, [nodes, edges, name, current]);

  useEffect(() => {
    void siteModels().then(setInstalled);
    loadSamples().then(setSamples, () => setSamples([]));
    void llm.manifest.then((m) => setLlmManifest(m ?? null));
    switchTo(FIRST);
  }, []);

  // the engine starts with the canvas, behind the launch screen
  useEffect(() => {
    if (view !== 'studio' || engineInfo) return;
    engine.boot().then((info) => { setEngineInfo(info); void refreshModels(); }, (e: Error) => setEngineError(e.message));
  }, [view]);

  // nothing runs by itself: the canvas waits for Run, so opening the page downloads no models
  const go = useCallback((v: View) => {
    if (v === 'studio') fitPending.current = true;  // the canvas mounts again and has to be framed
    if (v === 'studio') setLaunching(true);
    setViewMode(v);
    const hash = v === 'studio' ? '#studio' : '';
    if (window.location.hash !== hash) window.history.pushState(null, '', hash || window.location.pathname + window.location.search);
  }, []);
  useEffect(() => {
    const back = () => { const v = viewOf(); if (v === 'studio') fitPending.current = true; setViewMode(v); };
    window.addEventListener('popstate', back);
    return () => window.removeEventListener('popstate', back);
  }, []);

  const setParams = useCallback(
    (id: string, params: Record<string, unknown>) => {
      const affected = downstream(edgesRef.current, id);
      setNodes((ns) =>
        ns.map((n) => {
          if (!affected.has(n.id)) return n;
          const data = { ...n.data, state: { ...n.data.state, status: 'idle' as const, message: 'Changed · press Run' } };
          if (n.id === id) data.params = { ...n.data.params, ...params };
          return { ...n, data };
        }),
      );
    },
    [setNodes],
  );

  const setView = useCallback((id: string, view: ViewSettings) => patchNode(id, { view }), [patchNode]);

  const setType = useCallback(
    (id: string, type: string) => {
      const spec = SPECS[type];
      if (!spec) return;
      setNodes((ns) => ns.map((n) => (n.id === id && n.data.type !== type
        ? { ...n, data: { ...n.data, type, params: { ...(spec.defaults ?? {}) }, state: IDLE } }
        : n)));
      setParams(id, {});  // everything after it has to run again
    },
    [setNodes, setParams],
  );

  const isValidConnection: IsValidConnection<Edge> = useCallback((c) => {
    if (c.source === c.target) return false;
    const ns = nodesRef.current;
    const a = portType(ns, c.source, c.sourceHandle, 'source');
    const b = port(ns, c.target, c.targetHandle, 'target');
    if (!a || !b || !acceptsType(b, a)) return false;
    return !downstream(edgesRef.current, c.target).has(c.source); // no loops
  }, []);

  const onConnect = useCallback(
    (c: Connection) => {
      const multi = !!port(nodesRef.current, c.target, c.targetHandle, 'target')?.multi;
      setEdges((es) => {
        const kept = multi ? es : es.filter((e) => !(e.target === c.target && e.targetHandle === c.targetHandle));
        const edge = styledEdge(nodesRef.current, { source: c.source, sourceHandle: c.sourceHandle ?? '', target: c.target, targetHandle: c.targetHandle ?? '' });
        return addEdge(edge, kept);
      });
      setParams(c.target, {});
    },
    [setEdges, setParams],
  );

  const addNode = useCallback(
    (type: string, position?: { x: number; y: number }) => {
      const spec = SPECS[type];
      if (!spec) return;
      let id = '';
      do id = `${type.split('.').pop()}-${counter.current++}`;
      while (nodesRef.current.some((n) => n.id === id));
      let pos = position ?? flow.screenToFlowPosition({ x: window.innerWidth / 2, y: window.innerHeight / 2 });
      if (!position) {
        // a clicked (not dropped) step goes to the first free spot below the centre
        const overlaps = (p: { x: number; y: number }) =>
          nodesRef.current.some((n) => {
            const w = n.measured?.width ?? 280;
            const h = n.measured?.height ?? 320;
            return p.x < n.position.x + w + 24 && p.x + 296 > n.position.x && p.y < n.position.y + h + 24 && p.y + 220 > n.position.y;
          });
        for (let i = 0; i < 80 && overlaps(pos); i++) pos = { x: pos.x, y: pos.y + 40 };
        fitPending.current = true;
      }
      setNodes((ns) => [...ns, { id, type: 'studio', position: pos, data: { type, params: { ...(spec.defaults ?? {}) }, state: IDLE } }]);
      setSelected(id);
    },
    [flow, setNodes],
  );

  const onDrop = useCallback(
    (e: DragEvent) => {
      const type = e.dataTransfer.getData(DRAG_TYPE);
      if (!type) return;
      e.preventDefault();
      addNode(type, flow.screenToFlowPosition({ x: e.clientX, y: e.clientY }));
    },
    [addNode, flow],
  );

  const save = useCallback(() => {
    const file: WorkflowFile = {
      format: 'retivasc-studio/1',
      name,
      nodes: nodesRef.current.map((n) => ({ id: n.id, type: n.data.type, position: n.position, params: savedParams(n.data.params) })),  // files are not saved
      edges: edgesRef.current.map((e) => ({ source: e.source, sourceHandle: e.sourceHandle ?? '', target: e.target, targetHandle: e.targetHandle ?? '' })),
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(file, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `${name.replace(/[^\w-]+/g, '_').replace(/^_+|_+$/g, '') || 'workflow'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [name]);

  const open = useCallback(
    async (f: File) => {
      try {
        const wf = JSON.parse(await f.text()) as WorkflowFile;
        if (wf.format !== 'retivasc-studio/1' || !Array.isArray(wf.nodes) || !Array.isArray(wf.edges)) throw new Error('not a RetiVASC Studio workflow file');
        const unknown = wf.nodes.find((n) => !SPECS[n.type]);
        if (unknown) throw new Error(`unknown step type “${unknown.type}”`);
        load({ ...wf, name: wf.name || f.name }, false);
      } catch (error) {
        window.alert(`Could not open ${f.name}: ${error instanceof Error ? error.message : String(error)}`);
      }
    },
    [load],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); void run(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [run]);

  useEffect(() => exposeTestHooks({ executor, run, load, setParams, nodes: () => nodesRef.current, engine: () => engineInfo }), [executor, run, load, setParams, engineInfo]);

  // another device: a new engine, so every result (and the images behind it) is gone
  const switchGpu = useCallback((next: GpuChoice) => {
    if (busy.current) return;
    setGpu(next);
    setEngineInfo(undefined);
    setEngineError(undefined);
    setModelStatus(undefined);
    setLastRun(undefined);
    executor.reset();
    setNodes((ns) => ns.map((n) => ({ ...n, data: { ...n.data, state: { status: 'idle', message: 'Engine restarted · press Run', version: 0 } } })));
    llm.restart();
    setLlmStatus(undefined);
    engine.restart(next).then((info) => { setEngineInfo(info); void refreshModels(); }, (e: Error) => setEngineError(e.message));
  }, [executor, setNodes, refreshModels]);

  // the models the canvas uses (that this site has), each with the members its settings run
  const needs: ModelNeed[] = useMemo(() => {
    const most = new Map<ModelKey, number>();
    for (const n of nodes) for (const m of modelsUsed(n.data.type, n.data.params)) most.set(m.key, Math.max(most.get(m.key) ?? 0, m.parts));
    return [...most].filter(([key]) => engineInfo?.manifest.models[key]).map(([key, parts]) => ({ key, parts }));
  }, [nodes, engineInfo]);

  // the model on this computer, where a report step would use it
  const local = (params: Record<string, unknown>) => params.engine === 'local';  // frozen: only a workflow file asks for it
  const usesLlm = !!llmManifest && nodes.some((n) => SPECS[n.data.type]?.llm && local(n.data.params));
  useEffect(() => {
    if (usesLlm) llm.status().then(setLlmStatus, () => setLlmStatus(undefined));
  }, [usesLlm, lastRun]);

  const preload = useCallback(async () => {
    setPreloading({ stage: 'download', message: 'Starting', fraction: 0 });
    try {
      if (needs.length) setModelStatus(await engine.call<ModelStatus>({ op: 'preload', models: needs }, setPreloading));
      if (usesLlm) setLlmStatus(await llm.load((p) => setPreloading({ ...p, message: `Language model · ${p.message}` })));
    } catch (error) {
      window.alert(`Could not load the models: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      setPreloading(undefined);
    }
  }, [needs, usesLlm]);

  const preloadState = useMemo((): PreloadState => {
    const models = engineInfo?.manifest.models;
    if (!models || (!needs.length && !usesLlm)) return { state: 'none', label: '', title: '' };
    if (preloading) {
      const pct = preloading.fraction === undefined ? '' : ` ${Math.round(preloading.fraction * 100)}%`;
      return { state: 'loading', label: `Loading${pct}`, title: preloading.message };
    }
    let files = 0, ready = 0, fetch = 0;
    for (const { key, parts } of needs) {
      const info = models[key]!;
      const n = Math.min(parts, info.parts.length);
      const st = modelStatus?.[key];
      files += n;
      ready += Math.min(n, st?.loaded ?? 0);
      fetch += info.parts.slice(Math.min(n, st?.cached ?? 0), n).reduce((sum, p) => sum + p.bytes, 0);
    }
    if (usesLlm && llmManifest) {
      files += 1;
      if (llmStatus?.loaded) ready += 1;
      if (!llmStatus?.cached) fetch += llmManifest.files.model.bytes + llmManifest.files.tokenizer.bytes;
    }
    if ((modelStatus || !needs.length) && (llmStatus || !usesLlm) && ready >= files) {
      return { state: 'ready', label: 'Models ready', title: `All ${files} model files this workflow uses are loaded; Run starts at once.` };
    }
    return {
      state: 'needed',
      label: 'Preload',
      title: `Load the ${files} model files this workflow uses now${fetch ? `, downloading ${mb(fetch)}` : ' (already downloaded)'}, so that Run starts at once. `
        + 'Downloaded models stay in this browser, also for use without the internet.',
    };
  }, [engineInfo, needs, modelStatus, preloading, usesLlm, llmManifest, llmStatus]);

  // the menu of each step, and the × on a selected connection
  const runStep = useCallback((id: string) => { void run(id); }, [run]);
  // the photo step runs by itself (it only opens the photo, no model): its preview shows at once
  useEffect(() => {
    if (!engineInfo || running || view !== 'studio') return;
    const waiting = nodes.find((n) => n.data.type === 'input.fundus' && n.data.state.status === 'idle' && n.data.params.source);
    if (waiting) void run(waiting.id, true);
  }, [engineInfo, running, view, nodes, run]);
  const removeEdge = useCallback((edgeId: string) => {
    const e = edgesRef.current.find((x) => x.id === edgeId);
    setEdges((es) => es.filter((x) => x.id !== edgeId));
    if (e) setParams(e.target, {});  // what came after it has to run again
  }, [setEdges, setParams]);
  const disconnect = useCallback((id: string) => {
    setEdges((es) => es.filter((e) => e.target !== id));
    setParams(id, {});
  }, [setEdges, setParams]);
  const remove = useCallback((id: string) => {
    for (const e of edgesRef.current) if (e.source === id) setParams(e.target, {});
    setEdges((es) => es.filter((e) => e.source !== id && e.target !== id));
    setNodes((ns) => ns.filter((n) => n.id !== id));
    setSelected((sel) => (sel === id ? undefined : sel));
  }, [setEdges, setNodes, setParams]);
  const duplicate = useCallback((id: string) => {
    const node = nodesRef.current.find((n) => n.id === id);
    if (!node) return;
    let copy = '';
    do copy = `${node.data.type.split('.').pop()}-${counter.current++}`;
    while (nodesRef.current.some((n) => n.id === copy));
    setNodes((ns) => [...ns, { ...node, id: copy, selected: false, position: { x: node.position.x + 40, y: node.position.y + 40 },
      data: { ...node.data, params: { ...node.data.params }, state: IDLE } }]);
    setSelected(copy);
  }, [setNodes]);

  const studio: Studio = useMemo(
    () => ({ executor, workflow: name, engine: engineInfo, samples, running, setParams, setType, setView, runStep, duplicate, disconnect, remove, removeEdge }),
    [executor, name, engineInfo, samples, running, setParams, setType, setView, runStep, duplicate, disconnect, remove, removeEdge],
  );
  // the tour goes from the home page to the canvas with the RetiVASC pipeline, as Start does, and zooms to
  // the step it explains
  const tourView = useCallback((v: TourView) => { if (v === 'studio' && !running && nameRef.current !== FIRST.name) switchTo(FIRST); go(v); }, [running, switchTo, go]);
  const tourFocus = useCallback((id?: string) => {
    void (id ? flow.fitView({ nodes: [{ id }], padding: 0.5, duration: 450, maxZoom: 1.1 }) : flow.fitView({ padding: 0.06, duration: 450, maxZoom: 1 }));
  }, [flow]);

  const selectedNode = nodes.find((n) => n.id === selected);
  const browserNode = nodes.find((n) => n.data.state.status === 'running' && SPECS[n.data.type]?.group !== 'server');

  // a pipeline needs every model its steps use; until the engine has started, assume they are there
  const has = (m: string) => (engineInfo ? !!engineInfo.manifest.models[m as ModelKey] : !installed || installed.has(m));
  const missing = (wf: WorkflowFile) => wf.nodes.some((n) => { const m = SPECS[n.type]?.model; return !!m && !has(m); });

  const endLaunch = useCallback(() => setLaunching(false), []);
  const tutorial = tour && <Tour steps={tour} view={view} onView={tourView} onFocus={tourFocus} onClose={() => setTour(undefined)} />;

  if (view === 'home') {
    return (
      <>
        <Home pipelines={PIPELINES} missing={missing} samples={samples} appearance={appearance} theme={theme} onAppearance={setAppearance}
              onStart={(wf) => { if (!running && wf.name !== nameRef.current) switchTo(wf); go('studio'); }} onTour={() => setTour(tourFrom('home'))} />
        {tutorial}
      </>
    );
  }

  return (
    <>
    <StudioContext.Provider value={studio}>
      <div className="app" style={{ '--inspector-w': `${inspectorW}px` } as CSSProperties}>
        <TopBar name={name} engine={engineInfo} engineError={engineError} gpu={gpu} onGpu={switchGpu} running={running} preloading={preloadState.state === 'loading'} appearance={appearance} theme={theme} onAppearance={setAppearance} account={account} onSignOut={() => void api.logout().finally(() => setAccount({ mode: 'signin' }))} onHome={() => go('home')} onTour={() => setTour(tourFrom('studio'))} />
        <Sidebar current={name} onLoad={(wf) => { if (wf.name !== name) switchTo(wf); }} edited={edited} onReset={reset} onAdd={(t) => addNode(t)} server={account.mode === 'ready'} onSave={save} onOpen={(f) => void open(f)} />
        <main className="canvas" onDragOver={(e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'move'; }} onDrop={onDrop}>
          <ReactFlow<StudioNode, Edge>
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={onConnect}
            // removed with Delete or Backspace: what came after has to run again
            onEdgesDelete={(es) => es.forEach((e) => setParams(e.target, {}))}
            onNodesDelete={(ns) => ns.forEach((n) => edgesRef.current.filter((e) => e.source === n.id).forEach((e) => setParams(e.target, {})))}
            isValidConnection={isValidConnection}
            onNodeClick={(_, n) => setSelected(n.id)}
            onPaneClick={() => setSelected(undefined)}
            colorMode={theme}
            minZoom={0.2}
            maxZoom={2}
            deleteKeyCode={['Backspace', 'Delete']}
          >
            <Background variant={BackgroundVariant.Dots} gap={22} size={1.2} color="var(--dots)" />
            <Controls showInteractive={false} />
            <MiniMap pannable zoomable nodeColor={(n) => `var(--g-${SPECS[(n.data as StudioNodeData).type]?.group ?? 'input'})`} maskColor="var(--mask)" />
          </ReactFlow>
          <RunBar engine={engineInfo} preload={preloadState} onPreload={() => void preload()} running={running} stopping={stopping} lastRun={lastRun}
                  onRun={() => void run()} onStop={() => { setStopping(true); executor.stop(); stopWriting(); }} />
        </main>
        <div className="inspector-cell">
          <Grip axis="x" sign={-1} value={inspectorW} min={300} max={inspectorMax} onChange={setInspectorW}
                onReset={() => setInspectorW(INSPECTOR_W)} label="Drag to change the width of the inspector" />
          <Inspector node={selectedNode} />
        </div>
        {(account.mode === 'ready' || account.mode === 'offline') && (
          <PerfBar engine={engineInfo} browserStep={browserNode && SPECS[browserNode.data.type]?.title} lastRun={lastRun} server={account.mode === 'ready'} />
        )}
        {account.mode === 'signin' && <Login onDone={(a) => setAccount({ mode: 'ready', account: a })} />}
      </div>
    </StudioContext.Provider>
    {tutorial}
    {/* after the tutorial, so the tutorial keeps its place (and its step) from the home page to the canvas */}
    {launching && <Launch engine={engineInfo} error={engineError} onDone={endLaunch} />}
    </>
  );
}
