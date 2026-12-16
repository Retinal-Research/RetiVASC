// rpca_gpu.py's polar RPCA, one colour plane at a time: inexact ALM with the truncated weighted nuclear norm's
// prox in the top-k subspace. The original runs the three planes as one batch sharing mu, but mu only depends
// on the start (the planes' mean spectral norm) and the iteration, so each plane can run alone (on its own thread).
// Small matrices, float64 throughout.

/** A fixed-seed normal generator for the random start (the original uses torch.manual_seed(0)). */
function normals(n: number, seed = 0): Float64Array {
  let s = (seed + 0x9e3779b9) >>> 0;
  const uniform = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  };
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(uniform())), th = 2 * Math.PI * uniform();
    out[i] = r * Math.cos(th);
    if (i + 1 < n) out[i + 1] = r * Math.sin(th);
  }
  return out;
}

/** Orthonormal columns spanning A's (m x k, row-major) columns: Gram-Schmidt, twice for accuracy. */
function orthonormal(a: Float64Array, m: number, k: number): Float64Array {
  const q = Float64Array.from(a);
  for (let j = 0; j < k; j++) {
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < j; i++) {
        let d = 0;
        for (let r = 0; r < m; r++) d += q[r * k + i] * q[r * k + j];
        for (let r = 0; r < m; r++) q[r * k + j] -= d * q[r * k + i];
      }
    }
    let nrm = 0;
    for (let r = 0; r < m; r++) nrm += q[r * k + j] ** 2;
    nrm = Math.sqrt(nrm) || 1;
    for (let r = 0; r < m; r++) q[r * k + j] /= nrm;
  }
  return q;
}

/** Eigenvalues (descending) and eigenvectors (columns, row-major n x n) of a small symmetric matrix: Jacobi. */
function symEig(a0: Float64Array, n: number): { values: Float64Array; vectors: Float64Array } {
  const a = Float64Array.from(a0), v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0, diag = 0;
    for (let p = 0; p < n; p++) for (let q = 0; q < n; q++) (p === q ? (diag += a[p * n + q] ** 2) : (off += a[p * n + q] ** 2));
    if (off <= 1e-30 * diag || off === 0) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (apq === 0) continue;
        const theta = (a[q * n + q] - a[p * n + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k * n + p], akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p * n + k], aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p], vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j * n + j] - a[i * n + i]);
  const values = Float64Array.from(order, (i) => a[i * n + i]);
  const vectors = new Float64Array(n * n);
  order.forEach((col, j) => { for (let r = 0; r < n; r++) vectors[r * n + j] = v[r * n + col]; });
  return { values, vectors };
}

/** The largest singular value of M (m x n): power iteration on M M^T. */
export function norm2(mat: Float64Array, m: number, n: number): number {
  let v = new Float64Array(m).fill(1 / Math.sqrt(m));
  let lambda = 0;
  const t = new Float64Array(n);
  for (let it = 0; it < 2000; it++) {
    t.fill(0);
    for (let r = 0; r < m; r++) { const vr = v[r], row = r * n; for (let c = 0; c < n; c++) t[c] += mat[row + c] * vr; }
    const u = new Float64Array(m);
    for (let r = 0; r < m; r++) { let s = 0; const row = r * n; for (let c = 0; c < n; c++) s += mat[row + c] * t[c]; u[r] = s; }
    let nrm = 0;
    for (let r = 0; r < m; r++) nrm += u[r] * u[r];
    nrm = Math.sqrt(nrm);
    for (let r = 0; r < m; r++) u[r] /= nrm || 1;
    v = u;
    if (Math.abs(nrm - lambda) <= 1e-15 * nrm) { lambda = nrm; break; }
    lambda = nrm;
  }
  return Math.sqrt(lambda);
}

/** rpca_gpu.twnn_prox_lowrank: the TWNN prox in the top-k subspace, warm-started from the last iteration's. */
function twnnProx(mat: Float64Array, m: number, n: number, tau: number, q0: Float64Array | null, seed: number, r = 1, C = 64, k = 16) {
  const mulMR = (right: Float64Array, cols: number) => {  // M (m x n) @ right (n x cols)
    const out = new Float64Array(m * cols);
    for (let i = 0; i < m; i++) {
      const oi = i * cols, mi = i * n;
      for (let c = 0; c < n; c++) {
        const a = mat[mi + c];
        if (a === 0) continue;
        const rc = c * cols;
        for (let j = 0; j < cols; j++) out[oi + j] += a * right[rc + j];
      }
    }
    return out;
  };
  const mulMtQ = (q: Float64Array) => {  // M^T (n x m) @ q (m x k)
    const out = new Float64Array(n * k);
    for (let i = 0; i < m; i++) {
      const qi = i * k, mi = i * n;
      for (let c = 0; c < n; c++) {
        const a = mat[mi + c], oc = c * k;
        for (let j = 0; j < k; j++) out[oc + j] += a * q[qi + j];
      }
    }
    return out;
  };
  let q = q0 ?? orthonormal(mulMR(normals(n * k, seed), k), m, k);
  q = orthonormal(mulMR(mulMtQ(q), k), m, k);
  // Bm = Q^T M (k x n), its Gram matrix (k x k)
  const bm = new Float64Array(k * n);
  for (let i = 0; i < m; i++) {
    const mi = i * n;
    for (let j = 0; j < k; j++) {
      const qij = q[i * k + j], bj = j * n;
      for (let c = 0; c < n; c++) bm[bj + c] += qij * mat[mi + c];
    }
  }
  const g = new Float64Array(k * k);
  for (let a = 0; a < k; a++) for (let b = a; b < k; b++) {
    let s = 0;
    const ba = a * n, bb = b * n;
    for (let c = 0; c < n; c++) s += bm[ba + c] * bm[bb + c];
    g[a * k + b] = g[b * k + a] = s;
  }
  const { values, vectors } = symEig(g, k);
  const scale = new Float64Array(k);
  for (let j = 0; j < k; j++) {
    const s = Math.sqrt(Math.max(values[j], 0));
    const sh = j < r ? s : Math.max(s - (tau * C) / (s + 1e-3), 0);
    scale[j] = s > 1e-9 ? sh / Math.max(s, 1e-12) : 0;
  }
  // U = Q Ub (m x k); L = U diag(scale) (U^T M) = U diag(scale) Ub^T Bm
  const u = new Float64Array(m * k);
  for (let i = 0; i < m; i++) for (let j = 0; j < k; j++) {
    let s = 0;
    for (let l = 0; l < k; l++) s += q[i * k + l] * vectors[l * k + j];
    u[i * k + j] = s;
  }
  const utm = new Float64Array(k * n);
  for (let j = 0; j < k; j++) {
    if (scale[j] === 0) continue;
    const uj = j * n;
    for (let l = 0; l < k; l++) {
      const v = vectors[l * k + j], bl = l * n;
      for (let c = 0; c < n; c++) utm[uj + c] += v * bm[bl + c];
    }
  }
  const low = new Float64Array(m * n);
  for (let i = 0; i < m; i++) {
    const li = i * n;
    for (let j = 0; j < k; j++) {
      const f = u[i * k + j] * scale[j];
      if (f === 0) continue;
      const uj = j * n;
      for (let c = 0; c < n; c++) low[li + c] += f * utm[uj + c];
    }
  }
  return { low, q };
}

/**
 * rpca_gpu.rpca for one plane (index `seed`): its low-rank part. mu0 = 1.25 / the planes' mean spectral norm,
 * then times rho each iteration (at most 1e7), as in the batched original.
 */
export function rpcaPlane(y: Float64Array, m: number, n: number, lam: number, norm: number, mu0: number, seed: number, iters = 80, rho = 1.5): Float64Array {
  let amax = 0;
  for (let i = 0; i < m * n; i++) amax = Math.max(amax, Math.abs(y[i]));
  const d = Math.max(norm, amax / lam);
  const z = new Float64Array(m * n), s = new Float64Array(m * n), mat = new Float64Array(m * n);
  for (let i = 0; i < m * n; i++) z[i] = y[i] / d;
  let low = new Float64Array(m * n), q: Float64Array | null = null, mu = mu0;
  for (let it = 0; it < iters; it++) {
    for (let i = 0; i < m * n; i++) mat[i] = y[i] - s[i] + z[i] / mu;
    ({ low, q } = twnnProx(mat, m, n, 1 / mu, q, seed));
    for (let i = 0; i < m * n; i++) {
      const t = y[i] - low[i] + z[i] / mu;
      s[i] = Math.sign(t) * Math.max(Math.abs(t) - lam / mu, 0);
      z[i] += mu * (y[i] - low[i] - s[i]);
    }
    mu = Math.min(mu * rho, 1e7);
  }
  return low;
}
