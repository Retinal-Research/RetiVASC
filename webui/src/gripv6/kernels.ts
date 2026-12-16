// GRiP-v6's full-size passes, as kernels over a range of rows, so that they can run on several threads
// (runner.ts): each writes only its own rows (or, for a reduction, its own partial sums), and reads planes that
// no kernel of the same pass writes. The arithmetic is the original's, step for step (see enhance.ts): every
// value the original keeps in a float32 image is rounded to float32 at the same point (Math.fround).

import { norm2, rpcaPlane } from './rpca';

const F = Math.fround;
export const EPS = 1 / 255;

// params_v6_s100.json: the 20 knobs in [0, 1] (u), decoded as ops.decode() does
const U = [
  0.5269248485565186, 0.1256127804517746, 0.6567866802215576, 0.001370656886138022, 0.27278733253479004,
  0.00043746241135522723, 0.0022587249986827374, 0.5727517008781433, 0.0002715903101488948, 0.041546668857336044,
  0.6678823232650757, 0.34501028060913086, 0.40790489315986633, 0.4895019233226776, 0.3333333432674408,
  0.006410794332623482, 0.11533594131469727, 0.178104966878891, 0.0003355039225425571, 0.18281002342700958,
];
// name, lo, hi, log scale
const KNOBS: Array<[string, number, number, boolean]> = [
  ['w_rpca', 0, 1, false], ['sbg', 0.02, 0.15, true], ['alpha', 0, 1.2, false], ['beta_l', 0, 1.2, false],
  ['beta_c', 0, 1, false], ['omega', 0, 0.8, false], ['gamma_h', 0, 1, false], ['kappa', 0, 2.5, false],
  ['g', 0, 1, false], ['s1', 0.002, 0.012, true], ['k_mid', 0.6, 2.5, false], ['k_fine', 0, 2, false],
  ['gamma', 0.6, 1.5, true], ['sat', 0.5, 1.6, false], ['clip', 1, 4, false], ['w_cl', 0, 1, false],
  ['kv', 0, 3, false], ['sv', 0.003, 0.012, true], ['w_dn', 0, 1, false], ['eps_dn', 1e-4, 1e-1, true],
];
export const P: Record<string, number> = Object.fromEntries(KNOBS.map(([n, lo, hi, log], i) => {
  const v = Math.min(Math.max(U[i], 0), 1);
  return [n, log ? lo * (hi / lo) ** v : lo + (hi - lo) * v];
}));
// good_target_log.npy (float32): the mean log level of the Good photos, R G B
export const T_GOOD = [-0.6450163125991821, -1.0538647174835205, -1.4496331214904785];

/** A pixel's value in [0, 1] (float32, as the original's image), the same at least EPS, and the log of that. */
export const X32 = Float32Array.from({ length: 256 }, (_, k) => k / 255);
export const XE32 = Float32Array.from(X32, (v) => Math.max(v, EPS));
export const LOG_XE = Float32Array.from(XE32, Math.log);

/** F.pad(mode="reflect") index: mirror without repeating the edge. */
export const reflect = (i: number, n: number) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
export const replicate = (i: number, n: number) => (i < 0 ? 0 : i >= n ? n - 1 : i);

/** torch.round: halves to even. */
export function roundEven(v: number): number {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
}

/** F.interpolate(mode="bilinear", align_corners=False) from n to N along one axis: the two taps and the weight. */
export function axis(n: number, N: number) {
  const i0 = new Int32Array(N), i1 = new Int32Array(N), l = new Float64Array(N);
  const sc = n / N;
  for (let j = 0; j < N; j++) {
    const s = Math.max(0, sc * (j + 0.5) - 0.5);
    i0[j] = Math.floor(s);
    i1[j] = i0[j] + (i0[j] < n - 1 ? 1 : 0);
    l[j] = s - i0[j];
  }
  return { i0, i1, l };
}
type Axis = ReturnType<typeof axis>;

/** One bilinear value of a small sw-wide image, as F.interpolate computes it. */
const lerp2 = (s: ArrayLike<number>, sw: number, ry: Axis, j: number, cx: Axis, i: number) => {
  const y0 = ry.i0[j] * sw, y1 = ry.i1[j] * sw, x0 = cx.i0[i], x1 = cx.i1[i], lx = cx.l[i], ly = ry.l[j];
  const top = s[y0 + x0] * (1 - lx) + s[y0 + x1] * lx;
  const bottom = s[y1 + x0] * (1 - lx) + s[y1 + x1] * lx;
  return top * (1 - ly) + bottom * ly;
};

/** One bilinear value at pixel (y, x) of an h x w upsampling of a small sh x sw image, as F.interpolate computes it. */
export function upsampledAt(s: ArrayLike<number>, sh: number, sw: number, h: number, w: number, y: number, x: number) {
  const sy = Math.max(0, (sh / h) * (y + 0.5) - 0.5), sx = Math.max(0, (sw / w) * (x + 0.5) - 0.5);
  const iy = Math.floor(sy), ix = Math.floor(sx), ly = sy - iy, lx = sx - ix;
  const y0 = iy * sw, y1 = (iy + (iy < sh - 1 ? 1 : 0)) * sw, x0 = ix, x1 = ix + (ix < sw - 1 ? 1 : 0);
  const top = s[y0 + x0] * (1 - lx) + s[y0 + x1] * lx;
  const bottom = s[y1 + x0] * (1 - lx) + s[y1 + x1] * lx;
  return top * (1 - ly) + bottom * ly;
}

/** grid_sample(bilinear, align_corners=True, padding_mode="border") of one plane at pixel coordinates. */
export function sample(src: ArrayLike<number>, h: number, w: number, px: number, py: number): number {
  const x = Math.min(Math.max(px, 0), w - 1), y = Math.min(Math.max(py, 0), h - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
  const fx = x - x0, fy = y - y0;
  return (src[y0 * w + x0] * (1 - fx) + src[y0 * w + x1] * fx) * (1 - fy) + (src[y1 * w + x0] * (1 - fx) + src[y1 * w + x1] * fx) * fy;
}

// ---------------------------------------------------------------- CIELAB, as kornia

const srgbToLinear = (v: number) => (v > 0.04045 ? Math.pow(Math.max(v + 0.055, 0) / 1.055, 2.4) : v / 12.92);
const linearToSrgb = (v: number) => (v > 0.0031308 ? 1.055 * Math.pow(Math.max(v, 0.0031308), 1 / 2.4) - 0.055 : 12.92 * v);
const W0 = 0.95047, W1 = 1.0, W2 = 1.08883;
const labF = (v: number, white: number) => {
  const n = v / white;
  return n > 0.008856 ? Math.pow(Math.max(n, 0.008856), 1 / 3) : 7.787 * n + 4 / 29;
};
const labInv = (f: number, white: number) => (f > 0.2068966 ? f ** 3 : (f - 4 / 29) / 7.787) * white;
const unit = (v: number) => Math.min(Math.max(linearToSrgb(v), 0), 1);

// ---------------------------------------------------------------- kernels

export type Plane = Float32Array;
/** A source row: a plane, or a value made from others on the way. */
export type Source =
  | { kind: 'plane'; a: Plane }
  | { kind: 'product'; a: Plane; b: Plane }                   // float32(a * b)
  | { kind: 'difference'; a: Plane; b: Plane }                // float32(a - b)
  | { kind: 'signal'; rgb: Uint8Array; mf: Uint8Array }       // ops.signal_conf
  | { kind: 'fov'; mf: Uint8Array }                           // the mask, 0 or 1
  | { kind: 'fovPixel'; rgb: Uint8Array; mf: Uint8Array; c: number };  // max(x, EPS) * mask

function readRow(s: Source, y: number, w: number, out: Float64Array) {
  const base = y * w;
  switch (s.kind) {
    case 'plane': for (let x = 0; x < w; x++) out[x] = s.a[base + x]; break;
    case 'product': for (let x = 0; x < w; x++) out[x] = F(s.a[base + x] * s.b[base + x]); break;
    case 'difference': for (let x = 0; x < w; x++) out[x] = F(s.a[base + x] - s.b[base + x]); break;
    case 'signal': {
      const lo = 2 / 255, hi = 8 / 255, { rgb, mf } = s;
      for (let x = 0; x < w; x++) {
        const p = base + x, l = 0.299 * X32[rgb[3 * p]] + 0.587 * X32[rgb[3 * p + 1]] + 0.114 * X32[rgb[3 * p + 2]];
        out[x] = F(Math.min(Math.max((l - lo) / (hi - lo), 0), 1) * mf[p]);
      }
      break;
    }
    case 'fov': for (let x = 0; x < w; x++) out[x] = s.mf[base + x]; break;
    case 'fovPixel': for (let x = 0; x < w; x++) out[x] = s.mf[base + x] ? XE32[s.rgb[3 * (base + x) + s.c]] : 0; break;
  }
}

/** A row padded by `r` on both sides, mirrored (reflect). */
function paddedRow(s: Source, y: number, w: number, r: number, vals: Float64Array, row: Float64Array) {
  readRow(s, y, w, vals);
  for (let x = -r; x < w + r; x++) row[x + r] = vals[reflect(x, w)];
}

export const KERNELS = {
  /** The spectral norm of each polar plane (rows = planes, one at a time; one partial each). */
  norms(a: { ys: Float64Array[]; m: number; n: number }, c0: number, c1: number, out: Float64Array) {
    for (let c = c0; c < c1; c++) out[c - c0] = norm2(a.ys[c], a.m, a.n);
  },

  /** The RPCA's low-rank part of each polar plane (rows = planes, one at a time). */
  rpca(a: { ys: Float64Array[]; m: number; n: number; lam: number; norms: number[]; mu0: number; iters: number; lows: Float64Array[] }, c0: number, c1: number) {
    for (let c = c0; c < c1; c++) a.lows[c].set(rpcaPlane(a.ys[c], a.m, a.n, a.lam, a.norms[c], a.mu0, c, a.iters));
  },

  /** max_pool2d / -max_pool2d(-x) of a 0/1 mask over 5 pixels along rows or columns, inside the image only. */
  pool(a: { src: Uint8Array; dst: Uint8Array; h: number; w: number; vertical: boolean; max: boolean }, y0: number, y1: number) {
    const { src, dst, h, w, vertical, max } = a;
    for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) {
      let v = max ? 0 : 1;
      if (vertical) for (let d = Math.max(0, y - 2); d <= Math.min(h - 1, y + 2); d++) v = max ? Math.max(v, src[d * w + x]) : Math.min(v, src[d * w + x]);
      else for (let d = Math.max(0, x - 2); d <= Math.min(w - 1, x + 2); d++) v = max ? Math.max(v, src[y * w + d]) : Math.min(v, src[y * w + d]);
      dst[y * w + x] = v;
    }
  },

  /** F.interpolate(mode="area") to oh x ow of the mask and of max(x, EPS) * mask (rows = output rows). */
  area(a: { rgb: Uint8Array; mf: Uint8Array; h: number; w: number; oh: number; ow: number; out: Plane[] }, i0: number, i1: number) {
    const { rgb, mf, h, w, oh, ow, out } = a;
    for (let i = i0; i < i1; i++) {
      const ya = Math.floor((i * h) / oh), yb = Math.floor(((i + 1) * h + oh - 1) / oh);
      for (let j = 0; j < ow; j++) {
        const xa = Math.floor((j * w) / ow), xb = Math.floor(((j + 1) * w + ow - 1) / ow);
        let sm = 0, s0 = 0, s1 = 0, s2 = 0;  // terms outside the mask are zeros: leaving them out changes no sum
        for (let y = ya; y < yb; y++) for (let x = xa; x < xb; x++) {
          const p = y * w + x;
          if (!mf[p]) continue;
          sm += 1; s0 += XE32[rgb[3 * p]]; s1 += XE32[rgb[3 * p + 1]]; s2 += XE32[rgb[3 * p + 2]];
        }
        const n = (yb - ya) * (xb - xa), o = i * ow + j;
        out[0][o] = sm / n; out[1][o] = s0 / n; out[2][o] = s1 / n; out[3][o] = s2 / n;
      }
    }
  },

  /** The log image: log(max(x, EPS)) inside the field of view, the fill (small, upsampled) outside. */
  logs(a: { rgb: Uint8Array; mf: Uint8Array; h: number; w: number; small: Plane[]; sh: number; sw: number; Y: Plane[] }, y0: number, y1: number) {
    const { rgb, mf, h, w, small, sh, sw, Y } = a;
    const ry = axis(sh, h), cx = axis(sw, w);
    for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) {
      const p = y * w + x;
      for (let c = 0; c < 3; c++) Y[c][p] = mf[p] ? LOG_XE[rgb[3 * p + c]] : Math.log(F(Math.max(F(lerp2(small[c], sw, ry, y, cx, x)), EPS)));
    }
  },

  /** Box means of several sources over (2r+1)^2 windows, reflect-padded, by running sums along rows and columns. */
  box(a: { h: number; w: number; r: number; srcs: Source[]; dsts: Plane[] }, y0: number, y1: number) {
    const { h, w, r, srcs, dsts } = a, k = 2 * r + 1, n = k * k;
    const vals = new Float64Array(w), row = new Float64Array(w + 2 * r), ring = new Float64Array(k * w), acc = new Float64Array(w);
    const slot = (v: number) => (((v % k) + k) % k) * w;
    srcs.forEach((src, si) => {
      const dst = dsts[si];
      const horizontal = (v: number) => {  // the row sums of (virtual, padded) row v into its ring slot
        paddedRow(src, reflect(v, h), w, r, vals, row);
        const o = slot(v);
        let s = 0;
        for (let t = 0; t < k; t++) s += row[t];
        for (let x = 0; x < w; x++) { ring[o + x] = s; s += row[x + k] - row[x]; }
      };
      acc.fill(0);
      for (let t = -r; t <= r; t++) {
        horizontal(y0 + t);
        const o = slot(y0 + t);
        for (let x = 0; x < w; x++) acc[x] += ring[o + x];
      }
      for (let y = y0; y < y1; y++) {
        if (y > y0) {
          const o = slot(y + r);  // the row leaving (y - r - 1) and the one entering (y + r) share a slot
          for (let x = 0; x < w; x++) acc[x] -= ring[o + x];
          horizontal(y + r);
          for (let x = 0; x < w; x++) acc[x] += ring[o + x];
        }
        for (let x = 0; x < w; x++) dst[y * w + x] = acc[x] / n;
      }
    });
  },

  /** The guided filter's a and b of one channel from the box means. */
  guideAB(a: { mI: Plane; mI2: Plane; mp: Plane; mpI: Plane; A: Plane; B: Plane; w: number; eps: number }, y0: number, y1: number) {
    const { mI, mI2, mp, mpI, A, B, w, eps } = a;
    for (let p = y0 * w; p < y1 * w; p++) {
      const varI = F(mI2[p] - mI[p] * mI[p]), cov = F(mpI[p] - mI[p] * mp[p]);
      const av = F(cov / (varI + eps));
      A[p] = av;
      B[p] = mp[p] - av * mI[p];
    }
  },

  /** The guided filter's output, blended into the channel (in place). */
  guide(a: { Y: Plane; I: Plane; ma: Plane; mb: Plane; w: number; wdn: number }, y0: number, y1: number) {
    const { Y, I, ma, mb, w, wdn } = a;
    for (let p = y0 * w; p < y1 * w; p++) Y[p] = (1 - wdn) * Y[p] + wdn * (ma[p] * I[p] + mb[p]);
  },

  /** A Gaussian along rows (reflect padding), the taps summed in order; four outputs at a time. */
  convRows(a: { w: number; k: Float64Array; src: Source; dst: Plane }, y0: number, y1: number) {
    const { w, k, src, dst } = a, K = k.length, r = (K - 1) / 2;
    const vals = new Float64Array(w), row = new Float64Array(w + 2 * r);
    for (let y = y0; y < y1; y++) {
      paddedRow(src, y, w, r, vals, row);
      const base = y * w;
      let x = 0;
      for (; x + 3 < w; x += 4) {
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let t = 0; t < K; t++) {
          const kt = k[t], o = x + t;
          a0 += kt * row[o]; a1 += kt * row[o + 1]; a2 += kt * row[o + 2]; a3 += kt * row[o + 3];
        }
        dst[base + x] = a0; dst[base + x + 1] = a1; dst[base + x + 2] = a2; dst[base + x + 3] = a3;
      }
      for (; x < w; x++) {
        let a0 = 0;
        for (let t = 0; t < K; t++) a0 += k[t] * row[x + t];
        dst[base + x] = a0;
      }
    }
  },

  /** The same along columns. */
  convCols(a: { h: number; w: number; k: Float64Array; src: Plane; dst: Plane }, y0: number, y1: number) {
    const { h, w, k, src, dst } = a, K = k.length, r = (K - 1) / 2;
    const off = new Int32Array(K);
    for (let y = y0; y < y1; y++) {
      for (let t = 0; t < K; t++) off[t] = reflect(y + t - r, h) * w;
      const base = y * w;
      let x = 0;
      for (; x + 3 < w; x += 4) {
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let t = 0; t < K; t++) {
          const kt = k[t], o = off[t] + x;
          a0 += kt * src[o]; a1 += kt * src[o + 1]; a2 += kt * src[o + 2]; a3 += kt * src[o + 3];
        }
        dst[base + x] = a0; dst[base + x + 1] = a1; dst[base + x + 2] = a2; dst[base + x + 3] = a3;
      }
      for (; x < w; x++) {
        let a0 = 0;
        for (let t = 0; t < K; t++) a0 += k[t] * src[off[t] + x];
        dst[base + x] = a0;
      }
    }
  },

  /** ops.vesselness on the blurred green, times sv^2: the Hessian from central differences (edges repeated). */
  hessian(a: { h: number; w: number; gs: Plane; dst: Plane; sv: number }, y0: number, y1: number) {
    const { h, w, gs, dst, sv } = a;
    const gx = (y: number, x: number) => F((gs[y * w + replicate(x + 1, w)] - gs[y * w + replicate(x - 1, w)]) / 2);
    const gy = (y: number, x: number) => F((gs[replicate(y + 1, h) * w + x] - gs[replicate(y - 1, h) * w + x]) / 2);
    for (let y = y0; y < y1; y++) {
      const up = replicate(y - 1, h), down = replicate(y + 1, h);
      for (let x = 0; x < w; x++) {
        const ixx = (gx(y, replicate(x + 1, w)) - gx(y, replicate(x - 1, w))) / 2;
        const iyy = (gy(down, x) - gy(up, x)) / 2;
        const ixy = (gx(down, x) - gx(up, x)) / 2;
        const tr = (ixx + iyy) / 2, det = Math.sqrt(((ixx - iyy) / 2) ** 2 + ixy * ixy + 1e-12);
        dst[y * w + x] = F(Math.max(0, tr + det - Math.abs(tr - det))) * sv * sv;
      }
    }
  },

  /**
   * The log background B: the polar RPCA's low-rank part mapped back to the image, mixed with the masked
   * Gaussian background (small and upsampled, or, for a tiny image, full-size planes of numerator and mask).
   */
  background(a: {
    h: number; w: number; cx: number; cy: number; rad: number; NR: number; NT: number; lows: Float64Array[];
    small?: Plane[]; sh: number; sw: number; full?: { bx: Plane[]; bm: Plane }; B: Plane[];
  }, y0: number, y1: number) {
    const { h, w, cx, cy, rad, NR, NT, lows, small, sh, sw, full, B } = a, wr = P.w_rpca;
    const ry = small ? axis(sh, h) : null, cxs = small ? axis(sw, w) : null;
    for (let y = y0; y < y1; y++) for (let x = 0; x < w; x++) {
      const p = y * w + x;
      const rr = Math.min(Math.hypot(y - cy, x - cx) / rad, 1);
      let tt = Math.atan2(y - cy, x - cx);
      if (tt < 0) tt += 2 * Math.PI;
      const px = (tt / (2 * Math.PI)) * NT, py = rr * (NR - 1);
      for (let c = 0; c < 3; c++) {
        const low = F(sample(lows[c], NR, NT + 1, px, py));
        const g = small ? F(lerp2(small[c], sw, ry!, y, cxs!, x)) : F(full!.bx[c][p] / Math.max(full!.bm[p], 1e-3));
        B[c][p] = wr * low + (1 - wr) * Math.log(Math.max(g, EPS));
      }
    }
  },

  /**
   * The vessel gain on the mid band, the fine band (D minus the unboosted mid band, into Y), and the sums the
   * green prior and the mean background need. Partial sums: mid den, num R G B; fine den, num R G B; B R G B; n.
   */
  gain(a: { w: number; Y: Plane[]; B: Plane[]; Dm: Plane[]; raw: Plane; conf: Plane; mf: Uint8Array; q: number }, y0: number, y1: number, sums: Float64Array) {
    const { w, Y, B, Dm, raw, conf, mf, q } = a, kv = P.kv;
    let dm = 0, m0 = 0, m1 = 0, m2 = 0, df = 0, f0 = 0, f1 = 0, f2 = 0, b0 = 0, b1 = 0, b2 = 0, n = 0;
    for (let p = y0 * w; p < y1 * w; p++) {
      const G = 1 + kv * Math.min(Math.max(raw[p] / q, 0), 1) * conf[p];
      const fine0 = F(F(Y[0][p] - B[0][p]) - Dm[0][p]), fine1 = F(F(Y[1][p] - B[1][p]) - Dm[1][p]), fine2 = F(F(Y[2][p] - B[2][p]) - Dm[2][p]);
      const mid0 = F(Dm[0][p] * G), mid1 = F(Dm[1][p] * G), mid2 = F(Dm[2][p] * G);
      Y[0][p] = fine0; Y[1][p] = fine1; Y[2][p] = fine2;
      Dm[0][p] = mid0; Dm[1][p] = mid1; Dm[2][p] = mid2;
      if (!mf[p]) continue;  // the original multiplies by the mask: outside, every term is a zero
      dm += mid1 * mid1; m0 += mid0 * mid1; m1 += mid1 * mid1; m2 += mid2 * mid1;
      df += fine1 * fine1; f0 += fine0 * fine1; f1 += fine1 * fine1; f2 += fine2 * fine1;
      b0 += B[0][p]; b1 += B[1][p]; b2 += B[2][p]; n += 1;
    }
    sums.set([dm, m0, m1, m2, df, f0, f1, f2, b0, b1, b2, n]);
  },

  /** Partial sums for the glare knee: of the mean log level, or (given its mean) of its squared deviations. */
  level(a: { w: number; B: Plane[]; mf: Uint8Array; T: number[]; mu: number[]; muL?: number }, y0: number, y1: number, sums: Float64Array) {
    const { w, B, mf, T, mu, muL } = a, al = P.alpha;
    let s = 0;
    for (let p = y0 * w; p < y1 * w; p++) {
      if (!mf[p]) continue;
      const lb = F((F(T[0] + al * (B[0][p] - mu[0])) + F(T[1] + al * (B[1][p] - mu[1])) + F(T[2] + al * (B[2][p] - mu[2]))) / 3);
      s += muL === undefined ? lb : F((lb - muL) ** 2);
    }
    sums[0] = s;
  },

  /** The background brought to the Good level, past the glare knee, as light: exp of it (into B). */
  light(a: { w: number; B: Plane[]; T: number[]; mu: number[]; muL: number; sdL: number }, y0: number, y1: number) {
    const { w, B, T, mu, muL, sdL } = a, al = P.alpha, gh = P.gamma_h, ks = P.kappa * sdL;
    for (let p = y0 * w; p < y1 * w; p++) {
      const v0 = F(T[0] + al * (B[0][p] - mu[0])), v1 = F(T[1] + al * (B[1][p] - mu[1])), v2 = F(T[2] + al * (B[2][p] - mu[2]));
      const cut = gh * Math.max(F((v0 + v1 + v2) / 3) - muL - ks, 0);
      B[0][p] = Math.exp(F(v0 - cut)); B[1][p] = Math.exp(F(v1 - cut)); B[2][p] = Math.exp(F(v2 - cut));
    }
  },

  /**
   * Scatter removal, the green prior, recombination, tone and saturation, then CIELAB: y into Dm, L / 100
   * (clamped, CLAHE's input) into Lc, a and b into the planes given.
   */
  tone(a: { w: number; Bl: Plane[]; Dm: Plane[]; Df: Plane[]; conf: Plane; A: number[]; aMid: number[]; aFine: number[]; Lc: Plane; La: Plane; Lb: Plane }, y0: number, y1: number) {
    const { w, Bl, Dm, Df, conf, A, aMid, aFine, Lc, La, Lb } = a;
    const { omega, g, k_mid, k_fine, gamma, sat } = P;
    const y = new Float64Array(3);
    for (let p = y0 * w; p < y1 * w; p++) {
      const dch = Math.min(Bl[0][p] / A[0], Bl[1][p] / A[1], Bl[2][p] / A[2]);
      const t = Math.max(1 - omega * dch, 0.2), cf = conf[p];
      const gm = Dm[1][p], gf = Df[1][p];
      for (let c = 0; c < 3; c++) {
        const b = F(Math.log(Math.max((Bl[c][p] - A[c]) / t + A[c], EPS)));
        const mid = F((1 - g) * Dm[c][p] + g * aMid[c] * gm), fine = F((1 - g) * Df[c][p] + g * aFine[c] * gf);
        y[c] = F(Math.exp(b + (1 + (k_mid - 1) * cf) * mid + (1 + (k_fine - 1) * cf) * fine));
      }
      const f = F(Math.max(0.299 * y[0] + 0.587 * y[1] + 0.114 * y[2], EPS) ** (gamma - 1));
      for (let c = 0; c < 3; c++) y[c] = F(y[c] * f);
      const l = F(0.299 * y[0] + 0.587 * y[1] + 0.114 * y[2]);
      for (let c = 0; c < 3; c++) y[c] = F(Math.min(Math.max(F(l + sat * (y[c] - l)), 0), 1));
      Dm[0][p] = y[0]; Dm[1][p] = y[1]; Dm[2][p] = y[2];
      // kornia rgb_to_lab
      const lr = srgbToLinear(y[0]), lg = srgbToLinear(y[1]), lb = srgbToLinear(y[2]);
      const fx = labF(0.412453 * lr + 0.35758 * lg + 0.180423 * lb, W0);
      const fy = labF(0.212671 * lr + 0.71516 * lg + 0.072169 * lb, W1);
      const fz = labF(0.019334 * lr + 0.119193 * lg + 0.950227 * lb, W2);
      Lc[p] = Math.min(Math.max(F(116 * fy - 16) / 100, 0), 1);
      La[p] = 500 * (fx - fy);
      Lb[p] = 200 * (fy - fz);
    }
  },

  /** CLAHE's histogram of one tile of the reflect-padded L (rows = tiles, one at a time). */
  histogram(a: { h: number; w: number; th: number; tw: number; grid: number; Lc: Plane; level: number }, t0: number, t1: number, hist: Float64Array) {
    const { h, w, th, tw, grid, Lc, level } = a;
    for (let t = t0; t < t1; t++) {
      const gy = Math.floor(t / grid), gx = t % grid, o = (t - t0) * 256;
      for (let y = gy * th; y < (gy + 1) * th; y++) {
        const row = reflect(y, h) * w;
        for (let x = gx * tw; x < (gx + 1) * tw; x++) {
          const v = Lc[row + reflect(x, w)];
          if (Math.min(Math.max(v, 0), 1) !== v) continue;  // outside [0, 1]: not counted
          hist[o + Math.min(Math.max(Math.trunc(v * level), 0), 255)]++;
        }
      }
    }
  },

  /** CLAHE's lookup, interpolated between tiles; back to RGB, blended, masked, to 8 bits. */
  finish(a: {
    h: number; w: number; th: number; tw: number; grid: number; odd: boolean; level: number; luts: Float64Array;
    y: Plane[]; Lc: Plane; La: Plane; Lb: Plane; mf: Uint8Array; out: Uint8Array;
  }, y0: number, y1: number) {
    const { w, th, tw, grid, odd, level, luts, y, Lc, La, Lb, mf, out } = a, wcl = P.w_cl;
    const lut = (ty: number, tx: number, v: number) => luts[(ty * grid + tx) * 256 + v];
    // per column: the two tiles and the weight (as clahe() in the first port)
    const c0 = new Int32Array(w), c1 = new Int32Array(w), cw = new Float64Array(w), edge = new Uint8Array(w);
    if (odd) {
      for (let x = 0; x < w; x++) {
        const c = (x - (tw - 1) / 2) / tw, f = Math.floor(c);
        cw[x] = c < 0 || c > grid - 1 ? 0 : Math.min(Math.max(c - f, 0), 1);
        c0[x] = Math.min(Math.max(f, 0), grid - 1); c1[x] = Math.min(Math.max(f + 1, 0), grid - 1);
      }
    } else {
      const iw = tw / 2, n = 2 * grid;
      for (let x = 0; x < w; x++) {
        const i = Math.floor(x / iw), xIn = x - i * iw;
        cw[x] = (tw - ((i - 1) % 2 === 0 ? 0 : iw) - xIn - 0.5) / tw;
        c0[x] = Math.floor((i - 1) / 2); c1[x] = c0[x] + 1;
        edge[x] = i === 0 ? 1 : i === n - 1 ? 2 : 0;
      }
    }
    for (let yy = y0; yy < y1; yy++) {
      let r0: number, r1: number, rw: number, rowEdge = 0;
      if (odd) {
        const c = (yy - (th - 1) / 2) / th, f = Math.floor(c);
        rw = c < 0 || c > grid - 1 ? 0 : Math.min(Math.max(c - f, 0), 1);
        r0 = Math.min(Math.max(f, 0), grid - 1); r1 = Math.min(Math.max(f + 1, 0), grid - 1);
      } else {
        const ih = th / 2, j = Math.floor(yy / ih), yIn = yy - j * ih;
        rw = (th - ((j - 1) % 2 === 0 ? 0 : ih) - yIn - 0.5) / th;
        r0 = Math.floor((j - 1) / 2); r1 = r0 + 1;
        rowEdge = j === 0 ? 1 : j === 2 * grid - 1 ? 2 : 0;
      }
      for (let x = 0; x < w; x++) {
        const p = yy * w + x, v = Math.trunc(Lc[p] * level);
        let e: number;
        if (odd) {
          const top = lut(r0, c1[x], v) + (lut(r0, c0[x], v) - lut(r0, c1[x], v)) * (1 - cw[x]);
          const bottom = lut(r1, c1[x], v) + (lut(r1, c0[x], v) - lut(r1, c1[x], v)) * (1 - cw[x]);
          e = (top + (bottom - top) * rw) / 255;
        } else {
          const er = rowEdge === 1 ? 0 : grid - 1, ec = edge[x] === 1 ? 0 : grid - 1;
          if (rowEdge && edge[x]) e = lut(er, ec, v);
          else if (edge[x]) { const t = lut(r0, ec, v), b = lut(r1, ec, v); e = b + rw * (t - b); }
          else if (rowEdge) { const l = lut(er, c0[x], v), r = lut(er, c1[x], v); e = r + cw[x] * (l - r); }
          else {
            const tl = lut(r0, c0[x], v), tr = lut(r0, c1[x], v), bl = lut(r1, c0[x], v), br = lut(r1, c1[x], v);
            const t = tr + cw[x] * (tl - tr), b = br + cw[x] * (bl - br);
            e = b + rw * (t - b);
          }
          e /= 255;
        }
        // kornia lab_to_rgb of the equalised L with the photo's a and b
        const fy = (F(e) * 100 + 16) / 116, fx = La[p] / 500 + fy, fz = Math.max(fy - Lb[p] / 200, 0);
        const X = labInv(fx, W0), Y = labInv(fy, W1), Z = labInv(fz, W2);
        const rgb0 = unit(3.2404813432005266 * X - 1.5371515162713185 * Y - 0.4985363261688878 * Z);
        const rgb1 = unit(-0.9692549499965682 * X + 1.8759900014898907 * Y + 0.0415559265582928 * Z);
        const rgb2 = unit(0.0556466391351772 * X - 0.2040413383665112 * Y + 1.0573110696453443 * Z);
        const m = mf[p];
        out[3 * p] = roundEven(Math.min(Math.max(F(F((1 - wcl) * y[0][p] + wcl * rgb0) * m), 0), 1) * 255);
        out[3 * p + 1] = roundEven(Math.min(Math.max(F(F((1 - wcl) * y[1][p] + wcl * rgb1) * m), 0), 1) * 255);
        out[3 * p + 2] = roundEven(Math.min(Math.max(F(F((1 - wcl) * y[2][p] + wcl * rgb2) * m), 0), 1) * 255);
      }
    }
  },
};

export type KernelName = keyof typeof KERNELS;
export type KernelArgs<K extends KernelName> = Parameters<(typeof KERNELS)[K]>[0];
type AnyKernel = (a: unknown, y0: number, y1: number, sums: Float64Array) => void;
export const kernel = (name: KernelName) => KERNELS[name] as unknown as AnyKernel;
