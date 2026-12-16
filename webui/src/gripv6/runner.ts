// Runs GRiP's kernels over the rows of an image: on this thread (`inline`), or on a pool of workers sharing the
// image's memory (`pool`, needs SharedArrayBuffer, i.e. a cross-origin isolated page). Rows are cut into chunks
// that depend only on the image, never on the number of threads, and partial sums come back per chunk and are
// added in order: the result is the same on any computer, with any number of threads.

import { kernel, type KernelArgs, type KernelName } from './kernels';

export interface RunOptions {
  /** numbers each chunk returns (its partial sums) */
  slots?: number;
  /** rows per chunk (default: about 128 chunks, at least 8 rows each) */
  chunk?: number;
}

export interface Runner {
  readonly threads: number;
  f32(n: number): Float32Array;
  f64(n: number): Float64Array;
  u8(n: number): Uint8Array;
  /** The kernel over rows [0, rows); the chunks' partial sums, chunk after chunk. */
  run<K extends KernelName>(name: K, args: KernelArgs<K>, rows: number, options?: RunOptions): Promise<Float64Array>;
}

export const chunkRows = (rows: number) => Math.max(8, Math.ceil(rows / 128));

function chunking(rows: number, options: RunOptions = {}) {
  const chunk = options.chunk ?? chunkRows(rows), slots = options.slots ?? 0;
  return { chunk, slots, count: Math.ceil(rows / chunk) };
}

export const inline: Runner = {
  threads: 1,
  f32: (n) => new Float32Array(n),
  f64: (n) => new Float64Array(n),
  u8: (n) => new Uint8Array(n),
  async run(name, args, rows, options) {
    const { chunk, slots, count } = chunking(rows, options);
    const sums = new Float64Array(count * slots), k = kernel(name);
    for (let c = 0; c < count; c++) k(args, c * chunk, Math.min(rows, (c + 1) * chunk), sums.subarray(c * slots, (c + 1) * slots));
    return sums;
  },
};

interface Task { id: number; name: KernelName; args: unknown; rows: number; chunk: number; slots: number; next: Int32Array; sums: Float64Array }
type Reply = { id: number; error?: string };

/** A worker's side: take chunks off the shared counter until none are left, then reply. */
export function serve(reply: (r: Reply) => void) {
  return (e: { data: Task }) => {
    const { id, name, args, rows, chunk, slots, next, sums } = e.data;
    try {
      const k = kernel(name);
      for (;;) {
        const c = Atomics.add(next, 0, 1), y0 = c * chunk;
        if (y0 >= rows) break;
        k(args, y0, Math.min(rows, y0 + chunk), sums.subarray(c * slots, (c + 1) * slots));
      }
      reply({ id });
    } catch (err) {
      reply({ id, error: err instanceof Error ? err.stack ?? err.message : String(err) });
    }
  };
}

/** What the pool needs of a worker (a browser Worker, or an adapter around node's worker_threads). */
export interface Port {
  postMessage(m: unknown): void;
  onmessage: ((e: { data: Reply }) => void) | null;
  onerror: ((e: unknown) => void) | null;
  terminate(): void;
}

export function pool(make: () => Port, threads: number): Runner & { close(): void } {
  const waiting = new Map<number, { left: number; sums: Float64Array; error?: string; resolve: (s: Float64Array) => void; reject: (e: Error) => void }>();
  let nextId = 0;
  const fail = (why: string) => {
    for (const job of waiting.values()) job.reject(new Error(why));
    waiting.clear();
  };
  const ports = Array.from({ length: threads }, () => {
    const port = make();
    port.onmessage = ({ data }) => {
      const job = waiting.get(data.id);
      if (!job) return;
      if (data.error) job.error ??= data.error;
      if (--job.left > 0) return;
      waiting.delete(data.id);
      if (job.error) job.reject(new Error(job.error));
      else job.resolve(job.sums);
    };
    port.onerror = (e) => fail(`GRiP worker failed: ${(e as { message?: string })?.message ?? e}`);
    return port;
  });
  const shared = (bytes: number) => new SharedArrayBuffer(Math.max(bytes, 8));
  return {
    threads,
    f32: (n) => new Float32Array(shared(4 * n), 0, n),
    f64: (n) => new Float64Array(shared(8 * n), 0, n),
    u8: (n) => new Uint8Array(shared(n), 0, n),
    run(name, args, rows, options) {
      const { chunk, slots, count } = chunking(rows, options);
      const id = nextId++;
      const task: Task = { id, name, args, rows, chunk, slots, next: new Int32Array(shared(4), 0, 1), sums: new Float64Array(shared(8 * count * slots), 0, count * slots) };
      return new Promise<Float64Array>((resolve, reject) => {
        waiting.set(id, { left: ports.length, sums: task.sums, resolve, reject });
        for (const p of ports) p.postMessage(task);
      });
    },
    close() {
      fail('GRiP workers closed');
      for (const p of ports) p.terminate();
    },
  };
}
