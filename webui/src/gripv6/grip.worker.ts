/// <reference lib="webworker" />
// One of GRiP-v6's helper threads (runner.ts): runs kernels on chunks of rows of images in shared memory.

import { serve } from './runner';

declare const self: DedicatedWorkerGlobalScope;

self.onmessage = serve((reply) => self.postMessage(reply));
