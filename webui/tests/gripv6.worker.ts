// A GRiP-v6 helper thread for tests/gripv6.ts, on node's worker_threads (the page uses src/gripv6/grip.worker.ts).
import { parentPort } from 'node:worker_threads';
import { serve } from '../src/gripv6/runner';

const handle = serve((reply) => parentPort!.postMessage(reply));
parentPort!.on('message', (data) => handle({ data }));
