// The pipeline library: ready-made workflows. Each is plain data, the same shape that
// "Save" writes, so a saved file and a template load the same way. The pipelines are what the
// home page offers (RetiVASC, AutoMorph, VascX, Custom); the single steps and the server
// workflows are listed after them in the sidebar.

import { DEFAULT_SOURCE } from './specs';

export interface WorkflowFile {
  format: 'retivasc-studio/1';
  name: string;
  description?: string;
  /** library entries only: a stable id (the home page links to it) and where the sidebar lists it */
  id?: string;
  section?: 'pipeline' | 'single' | 'server';
  nodes: Array<{ id: string; type: string; position: { x: number; y: number }; params?: Record<string, unknown> }>;
  edges: Array<{ source: string; sourceHandle: string; target: string; targetHandle: string }>;
}

const photo = (y: number) => ({ id: 'photo', type: 'input.fundus', position: { x: 0, y }, params: { source: DEFAULT_SOURCE } });
const m0 = (y: number) => ({ id: 'm0', type: 'automorph.m0', position: { x: 340, y } });
const link = (source: string, sourceHandle: string, target: string, targetHandle: string) => ({ source, sourceHandle, target, targetHandle });

const serverVascx: WorkflowFile = {
  format: 'retivasc-studio/1',
  id: 'vascx-server',
  section: 'server',
  name: 'VascX · official, on the server',
  description: 'Server: the official VascX, unmodified: its models, then all its biomarkers (full_v3, 101 columns), as the original gives them.',
  nodes: [
    photo(0),
    { id: 'vascx', type: 'server.vascx', position: { x: 340, y: 0 } },
    { id: 'table', type: 'view.table', position: { x: 760, y: 0 } },
  ],
  edges: [link('photo', 'image', 'vascx', 'image'), link('vascx', 'vascx', 'table', 'results')],
};

/** For the photos TGen could not grade: AutoMorph grades each original, GRiP-v6 enhances it, AutoMorph grades
 *  the enhanced photo, and a person checks every photo that only the enhancement made gradable. */
const tgen: WorkflowFile = {
  format: 'retivasc-studio/1',
  id: 'tgen',
  name: 'TGen Rescue',
  description: "The photos TGen could not grade, in this browser: grade each one, enhance it with GRiP-v6, grade it again, then confirm by eye every photo the enhancement rescued before it goes back to TGen; a results table and an AI report at the end.",
  nodes: [
    { id: 'folder', type: 'input.folder', position: { x: 0, y: 200 } },
    { id: 'm0', type: 'automorph.m0', position: { x: 340, y: 200 } },
    { id: 'm1', type: 'automorph.m1', position: { x: 690, y: 0 } },
    { id: 'grip', type: 'retivasc.grip', position: { x: 690, y: 400 } },
    { id: 'm0e', type: 'automorph.m0', position: { x: 1040, y: 400 } },
    { id: 'm1e', type: 'automorph.m1', position: { x: 1390, y: 400 } },
    { id: 'check', type: 'tgen.check', position: { x: 1740, y: 120 } },
    { id: 'report', type: 'ai.report', position: { x: 2140, y: -220 } },
    { id: 'table', type: 'view.table', position: { x: 2140, y: 560 } },
  ],
  edges: [
    link('folder', 'image', 'm0', 'image'),
    link('m0', 'image', 'm1', 'image'),
    link('folder', 'image', 'grip', 'image'),
    link('grip', 'image', 'm0e', 'image'),
    link('m0e', 'image', 'm1e', 'image'),
    link('m1', 'quality', 'check', 'before'),
    link('m1e', 'quality', 'check', 'after'),
    link('grip', 'image', 'check', 'enhanced'),
    // the report is told counts and rates only (tgenFacts); the table has a row per photo
    link('check', 'tgen', 'report', 'context'),
    link('m1', 'quality', 'table', 'results'),
    link('m1e', 'quality', 'table', 'results'),
    link('check', 'tgen', 'table', 'results'),
  ],
};

const studySheet: WorkflowFile = {
  format: 'retivasc-studio/1',
  section: 'server',
  name: 'Study · AutoMorph → Excel sheet',
  description: 'Server: run AutoMorph v2 on a folder of photos (or reuse an earlier run), then fill and audit a results sheet.',
  nodes: [
    { id: 'run', type: 'study.photos', position: { x: 0, y: 0 } },
    { id: 'sheet', type: 'study.sheet', position: { x: 440, y: 0 } },
  ],
  edges: [link('run', 'run', 'sheet', 'run')],
};

const serverFull: WorkflowFile = {
  format: 'retivasc-studio/1',
  section: 'server',
  name: 'Full analysis on the server',
  description: 'Server: the complete AutoMorph v2 (every ensemble member) with all 72 vascular features.',
  nodes: [photo(0), { id: 'full', type: 'server.analyze', position: { x: 340, y: 0 } }],
  edges: [link('photo', 'image', 'full', 'image')],
};

const automorph: WorkflowFile = {
  format: 'retivasc-studio/1',
  id: 'automorph',
  section: 'pipeline',
  name: 'AutoMorph',
  description: 'AutoMorph v2: grade the quality, segment vessels, arteries/veins and the optic disc, then measure 72 vascular features.',
  nodes: [
    photo(500),
    m0(500),
    { id: 'm1', type: 'automorph.m1', position: { x: 690, y: 0 } },
    { id: 'vessel', type: 'automorph.vessel', position: { x: 690, y: 285 } },
    { id: 'av', type: 'automorph.av', position: { x: 690, y: 665 } },
    { id: 'disc', type: 'automorph.disc', position: { x: 690, y: 1045 } },
    { id: 'view', type: 'view.overlay', position: { x: 1060, y: 460 } },
    { id: 'm3', type: 'automorph.m3', position: { x: 1060, y: -40 } },
    { id: 'table', type: 'view.table', position: { x: 1430, y: -40 } },
  ],
  edges: [
    link('photo', 'image', 'm0', 'image'),
    link('m0', 'image', 'm1', 'image'),
    link('m0', 'image', 'vessel', 'image'),
    link('m0', 'image', 'av', 'image'),
    link('m0', 'image', 'disc', 'image'),
    link('m0', 'image', 'view', 'image'),
    link('m1', 'quality', 'view', 'quality'),
    link('av', 'av', 'view', 'av'),
    link('disc', 'disc', 'view', 'disc'),
    link('m0', 'image', 'm3', 'image'),
    link('vessel', 'vessel', 'm3', 'vessel'),
    link('av', 'av', 'm3', 'av'),
    link('disc', 'disc', 'm3', 'disc'),
    link('m1', 'quality', 'm3', 'quality'),
    link('m1', 'quality', 'table', 'results'),
    link('m3', 'features', 'table', 'results'),
  ],
};

/** Ours: the lab's TPOT enhancement first, and every later step on the enhanced photo: the quality grade,
 *  RRWNet's arteries, veins and vessels (in place of AutoMorph's segmentation), AutoMorph's optic disc and
 *  72 vascular features, RetiFlow's branching angles on RRWNet's probability maps, and the AI report. */
const retivasc: WorkflowFile = {
  format: 'retivasc-studio/1',
  id: 'retivasc',
  section: 'pipeline',
  name: 'RetiVASC',
  description: "Our pipeline: the lab's TPOT enhancement, then on the enhanced photo the quality grade, RRWNet's arteries, veins and vessels, the optic disc, 72 vascular features, RetiFlow's branching angles, an AI report and a results table.",
  nodes: [
    photo(500),
    m0(500),
    { id: 'enhance', type: 'retivasc.enhance', position: { x: 690, y: 500 } },
    { id: 'm1', type: 'automorph.m1', position: { x: 1040, y: 0 } },
    { id: 'rrwnet', type: 'retivasc.rrwnet', position: { x: 1040, y: 300 } },
    { id: 'disc', type: 'automorph.disc', position: { x: 1040, y: 740 } },
    { id: 'm3', type: 'automorph.m3', position: { x: 1410, y: -20 } },
    { id: 'retiflow', type: 'retivasc.retiflow', position: { x: 1410, y: 480 } },
    { id: 'view', type: 'view.overlay', position: { x: 1410, y: 900 } },
    { id: 'report', type: 'ai.report', position: { x: 1790, y: -20 } },
    { id: 'table', type: 'view.table', position: { x: 1790, y: 520 } },
  ],
  // the AI report and the table take whatever finished: one step's failure does not stop them
  edges: [
    link('photo', 'image', 'm0', 'image'),
    link('m0', 'image', 'enhance', 'image'),
    link('enhance', 'image', 'm1', 'image'),
    link('enhance', 'image', 'rrwnet', 'image'),
    link('enhance', 'image', 'disc', 'image'),
    link('enhance', 'image', 'm3', 'image'),
    link('rrwnet', 'vessel', 'm3', 'vessel'),
    link('rrwnet', 'av', 'm3', 'av'),
    link('disc', 'disc', 'm3', 'disc'),
    link('m1', 'quality', 'm3', 'quality'),
    link('rrwnet', 'maps', 'retiflow', 'maps'),
    link('m1', 'quality', 'retiflow', 'quality'),
    link('enhance', 'image', 'view', 'image'),
    link('m1', 'quality', 'view', 'quality'),
    link('rrwnet', 'vessel', 'view', 'vessel'),
    link('rrwnet', 'av', 'view', 'av'),
    link('disc', 'disc', 'view', 'disc'),
    link('m1', 'quality', 'report', 'context'),
    link('m3', 'features', 'report', 'context'),
    link('retiflow', 'angles', 'report', 'context'),
    link('m1', 'quality', 'table', 'results'),
    link('m3', 'features', 'table', 'results'),
    link('retiflow', 'angles', 'table', 'results'),
  ],
};

/** VascX (Eyened Reading Center, Rotterdam): its own field-of-view crop, then its four models. */
const vascx: WorkflowFile = {
  format: 'retivasc-studio/1',
  id: 'vascx',
  section: 'pipeline',
  name: 'VascX',
  description: "VascX (Eyened, Rotterdam) in this browser: its own field-of-view crop, then vessels, arteries/veins, the optic disc and the fovea, the same as the official VascX gives them. Its biomarkers come from the official VascX on the RetiVASC server.",
  nodes: [
    photo(560),
    { id: 'prep', type: 'vascx.prep', position: { x: 340, y: 560 } },
    { id: 'vessel', type: 'vascx.vessel', position: { x: 690, y: 0 } },
    { id: 'av', type: 'vascx.av', position: { x: 690, y: 380 } },
    { id: 'disc', type: 'vascx.disc', position: { x: 690, y: 760 } },
    { id: 'fovea', type: 'vascx.fovea', position: { x: 690, y: 1140 } },
    { id: 'view', type: 'view.overlay', position: { x: 1060, y: 520 } },
    { id: 'table', type: 'view.table', position: { x: 1060, y: 0 } },
  ],
  edges: [
    link('photo', 'image', 'prep', 'image'),
    link('prep', 'image', 'vessel', 'image'),
    link('prep', 'image', 'av', 'image'),
    link('prep', 'image', 'disc', 'image'),
    link('prep', 'image', 'fovea', 'image'),
    link('prep', 'image', 'view', 'image'),
    link('av', 'av', 'view', 'av'),
    link('disc', 'disc', 'view', 'disc'),
    link('fovea', 'fovea', 'view', 'fovea'),
    link('vessel', 'vessel', 'table', 'results'),
    link('av', 'av', 'table', 'results'),
    link('disc', 'disc', 'table', 'results'),
    link('fovea', 'fovea', 'table', 'results'),
  ],
};

const custom: WorkflowFile = {
  format: 'retivasc-studio/1',
  id: 'custom',
  section: 'pipeline',
  name: 'Custom',
  description: 'Start from a photo and connect skills from the library yourself.',
  nodes: [photo(0)],
  edges: [],
};

export const WORKFLOWS: WorkflowFile[] = [
  retivasc,
  automorph,
  vascx,
  custom,
  tgen,
  {
    format: 'retivasc-studio/1',
    section: 'single',
    name: 'Image quality check',
    description: 'Is the photo good enough for AutoMorph to measure?',
    nodes: [photo(0), m0(0), { id: 'm1', type: 'automorph.m1', position: { x: 690, y: 0 } }],
    edges: [link('photo', 'image', 'm0', 'image'), link('m0', 'image', 'm1', 'image')],
  },
  {
    format: 'retivasc-studio/1',
    section: 'single',
    name: 'Vessel segmentation',
    description: 'Binary vessel map on top of the photo.',
    nodes: [
      photo(0),
      m0(0),
      { id: 'vessel', type: 'automorph.vessel', position: { x: 690, y: 0 } },
      { id: 'view', type: 'view.overlay', position: { x: 1060, y: 0 } },
    ],
    edges: [
      link('photo', 'image', 'm0', 'image'),
      link('m0', 'image', 'vessel', 'image'),
      link('m0', 'image', 'view', 'image'),
      link('vessel', 'vessel', 'view', 'vessel'),
    ],
  },
  {
    format: 'retivasc-studio/1',
    section: 'single',
    name: 'Artery / vein and optic disc',
    description: 'Arteries in red, veins in blue, the optic disc and cup outlined.',
    nodes: [
      photo(180),
      m0(180),
      { id: 'av', type: 'automorph.av', position: { x: 690, y: 0 } },
      { id: 'disc', type: 'automorph.disc', position: { x: 690, y: 370 } },
      { id: 'view', type: 'view.overlay', position: { x: 1060, y: 110 } },
    ],
    edges: [
      link('photo', 'image', 'm0', 'image'),
      link('m0', 'image', 'av', 'image'),
      link('m0', 'image', 'disc', 'image'),
      link('m0', 'image', 'view', 'image'),
      link('av', 'av', 'view', 'av'),
      link('disc', 'disc', 'view', 'disc'),
    ],
  },
  serverFull, serverVascx,
  studySheet,
];
