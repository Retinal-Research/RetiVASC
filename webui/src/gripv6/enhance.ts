// GRiP-v6: the lab's statistical fundus enhancement (no neural network touches the pixels), reproduced from
// its Python original (enhance.py, ops.py, rpca_gpu.py, params_v6_s100.json, good_target_log.npy) step for step:
//
//   the AutoMorph M0 crop, its field of view (threshold + convex hull, as scikit-image)
//   -> polar log-RPCA low-rank background (128 radii x 360 angles, inexact ALM, 80 iterations, truncated
//      weighted nuclear norm), mixed with a Gaussian background
//   -> detail split into a mid band (vessels) and a fine band; a Hessian vesselness gain on the mid band
//   -> brightness and colour cast pulled to the Good-population level; glare knee; dark-channel scatter removal
//   -> recombination, tone (gamma, saturation), CLAHE on CIELAB L (as kornia), blended
//
// Every size in it is a fraction of the image width, so the same knobs work at any size (ops.py says so). The
// original enhances at --size (256 by default, the size it was evaluated at); here the photo keeps its own size,
// as `enhance.py --size <the crop's side>` does. The images are float32, as in the original; sums and the RPCA's
// small matrices are float64, the RPCA from a fixed seed (the original starts from torch's random numbers, so two
// runs of it already differ by one level in a few pixels). tests/gripv6.ts holds the port to the original.
//
// The full-size passes are kernels over rows (kernels.ts), run on this thread or on several (runner.ts); the
// same passes are fused where the original makes one image from another pixel by pixel, so a 3500 px photo
// needs about a dozen float32 images at once. What stays here is small: the 64 px fill, the reduced Gaussian
// background, the polar sampling, the quantiles, CLAHE's tables.

import { resizePIL } from '../automorph/resample';
import type { RGBImage } from '../automorph/types';
import { EPS, LOG_XE, P, T_GOOD, reflect, replicate, roundEven, upsampledAt, type Plane, type Source } from './kernels';
import { chunkRows, inline, type Runner } from './runner';

const F = Math.fround;
const LEVEL = 255 * (1 + 2 ** -21);  // kornia's _level_scale for float images

// Every stage of ops.enhance is gated by a knob; with these knobs every one is on (the passes assume it).
for (const k of ['w_dn', 'kv', 'g', 'gamma_h', 'omega', 'w_cl'] as const) if (!(P[k] > 0)) throw new Error(`GRiP-v6: ${k} is off`);

// ---------------------------------------------------------------- small images (this thread)

const each = (p: Plane, f: (v: number, i: number) => number): Plane => {
  const out = new Float32Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = f(p[i], i);
  return out;
};

/** Correlate every row (or every column) with a kernel, the image padded by `pad`. */
function convolve(src: Plane, h: number, w: number, k: Float64Array, pad: (i: number, n: number) => number, vertical: boolean): Plane {
  const r = (k.length - 1) / 2, out = new Float32Array(h * w);
  if (!vertical) {
    const row = new Float64Array(w + 2 * r);
    for (let y = 0; y < h; y++) {
      const base = y * w;
      for (let x = -r; x < w + r; x++) row[x + r] = src[base + pad(x, w)];
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let t = 0; t < k.length; t++) a += k[t] * row[x + t];
        out[base + x] = a;
      }
    }
  } else {
    const acc = new Float64Array(w);
    for (let y = 0; y < h; y++) {
      acc.fill(0);
      for (let t = 0; t < k.length; t++) {
        const kt = k[t], from = pad(y + t - r, h) * w;
        for (let x = 0; x < w; x++) acc[x] += kt * src[from + x];
      }
      out.set(acc, y * w);
    }
  }
  return out;
}

/** ops.blur's taps: a Gaussian of radius ceil(3 sigma) (capped below the image side), float32; none below 0.3. */
function taps(sigma: number, h: number, w: number): Float64Array {
  if (sigma <= 0.3) return Float64Array.of(1);
  const r = Math.max(1, Math.min(Math.ceil(3 * sigma), Math.min(h, w) - 1));
  const k = new Float64Array(2 * r + 1);
  let sum = 0;
  for (let t = -r; t <= r; t++) sum += (k[t + r] = Math.fround(Math.exp(-(t * t) / (2 * sigma * sigma))));
  for (let i = 0; i < k.length; i++) k[i] = Math.fround(k[i] / sum);
  return k;
}

/** ops.blur on a small image: separable Gaussian, reflect padding. */
function blurSmall(src: Plane, h: number, w: number, sigma: number): Plane {
  if (sigma <= 0.3) return src;
  const k = taps(sigma, h, w);
  return convolve(convolve(src, h, w, k, reflect, false), h, w, k, reflect, true);
}

/** Mean over a (2r+1)^2 window with the image padded by `pad` (avg_pool2d on F.pad), on a small image. */
function boxSmall(src: Plane, h: number, w: number, r: number, pad: (i: number, n: number) => number): Plane {
  const k = 2 * r + 1, tmp = new Float64Array(h * w), out = new Float32Array(h * w);
  const row = new Float64Array(w + 2 * r);
  for (let y = 0; y < h; y++) {
    for (let x = -r; x < w + r; x++) row[x + r] = src[y * w + pad(x, w)];
    let s = 0;
    for (let t = 0; t < k; t++) s += row[t];
    for (let x = 0; x < w; x++) {
      tmp[y * w + x] = s;
      s += row[x + k] - row[x];
    }
  }
  const acc = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    acc.fill(0);
    for (let t = -r; t <= r; t++) {
      const from = pad(y + t, h) * w;
      for (let x = 0; x < w; x++) acc[x] += tmp[from + x];
    }
    for (let x = 0; x < w; x++) out[y * w + x] = acc[x] / (k * k);
  }
  return out;
}

/** ops.fill_outside at 64 px: from the area means of the mask and of the masked channels, each channel's fill. */
function fillSmall([ms, ...xs]: Plane[], low: number): Plane[] {
  const weight0 = each(ms, (m) => (m > 0.5 ? 1 : 0));
  return xs.map((xc) => {
    let y = each(xc, (v, i) => (v / Math.max(ms[i], 1e-6)) * weight0[i]);
    let wt = weight0;
    for (const r of [1, 2, 4, 8, 16, 32]) {
      const num = boxSmall(each(y, (v, i) => v * wt[i]), low, low, r, replicate);
      const den = boxSmall(wt, low, low, r, replicate);
      y = each(y, (v, i) => (wt[i] > 0 ? v : num[i] / Math.max(den[i], 1e-6)));
      wt = each(wt, (v, i) => Math.max(v, den[i] > 1e-3 ? 1 : 0));
    }
    return y;
  });
}

/** kernels.sample (grid_sample, bilinear, border) of an image given pixel by pixel. */
function sampleOf(at: (p: number) => number, h: number, w: number, px: number, py: number): number {
  const x = Math.min(Math.max(px, 0), w - 1), y = Math.min(Math.max(py, 0), h - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
  const fx = x - x0, fy = y - y0;
  return (at(y0 * w + x0) * (1 - fx) + at(y0 * w + x1) * fx) * (1 - fy) + (at(y1 * w + x0) * (1 - fx) + at(y1 * w + x1) * fx) * fy;
}

/** Partial sums added chunk after chunk. */
function total(sums: Float64Array, slots: number): number[] {
  const t = new Array<number>(slots).fill(0);
  for (let c = 0; c < sums.length / slots; c++) for (let s = 0; s < slots; s++) t[s] += sums[c * slots + s];
  return t;
}

/** Floyd and Rivest's selection: a[k] becomes the k-th smallest, smaller ones before it, larger after. */
function select(a: Float32Array, k: number, left = 0, right = a.length - 1): void {
  const swap = (i: number, j: number) => { const t = a[i]; a[i] = a[j]; a[j] = t; };
  while (right > left) {
    if (right - left > 600) {
      const n = right - left + 1, m = k - left + 1, z = Math.log(n), s = 0.5 * Math.exp((2 * z) / 3);
      const sd = 0.5 * Math.sqrt((z * s * (n - s)) / n) * (m - n / 2 < 0 ? -1 : 1);
      select(a, k, Math.max(left, Math.floor(k - (m * s) / n + sd)), Math.min(right, Math.floor(k + ((n - m) * s) / n + sd)));
    }
    const t = a[k];
    let i = left, j = right;
    swap(left, k);
    if (a[right] > t) swap(left, right);
    while (i < j) {
      swap(i, j);
      i++; j--;
      while (a[i] < t) i++;
      while (a[j] > t) j--;
    }
    if (a[left] === t) swap(left, j);
    else { j++; swap(j, right); }
    if (j <= k) left = j + 1;
    if (k <= j) right = j - 1;
  }
}

/** torch.quantile (linear interpolation) of the values inside the field of view, by selection, not sorting. */
function quantileInside(v: Plane, mf: Uint8Array, q: number): number {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += mf[i];
  const s = new Float32Array(n);
  for (let i = 0, j = 0; i < v.length; i++) if (mf[i]) s[j++] = v[i];
  const pos = q * (n - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, n - 1);
  select(s, lo);
  let next = s[lo];
  if (hi > lo) { next = Infinity; for (let i = lo + 1; i < n; i++) if (s[i] < next) next = s[i]; }
  return s[lo] + (next - s[lo]) * (pos - lo);
}

/** CLAHE's lookup tables from the tiles' histograms (kornia: clip, OpenCV's residual spread, rounded). */
function claheLuts(hist: Float64Array, pixels: number, clip: number): Float64Array {
  const bins = 256, luts = new Float64Array(hist.length);
  for (let t = 0; t < hist.length / bins; t++) {
    const hs = hist.slice(t * bins, (t + 1) * bins);
    if (clip > 0) {
      const maxVal = Math.max(Math.floor((clip * pixels) / bins), 1);
      let kept = 0;
      for (let i = 0; i < bins; i++) { hs[i] = Math.min(hs[i], maxVal); kept += hs[i]; }
      const clipped = pixels - kept, residual = clipped % bins, redist = (clipped - residual) / bins;
      const step = Math.max(Math.floor(bins / Math.max(residual, 1)), 1);
      for (let i = 0; i < bins; i++) hs[i] += redist + (i % step === 0 && Math.floor(i / step) < residual ? 1 : 0);
    }
    let cum = 0;
    for (let i = 0; i < bins; i++) { cum += hs[i]; luts[t * bins + i] = roundEven(Math.min(Math.max(cum * ((bins - 1) / pixels), 0), bins - 1)); }
  }
  return luts;
}

// ---------------------------------------------------------------- the field of view

/**
 * scikit-image's convex_hull_image: the hull of the pixels' edge midpoints (each pixel's centre +- 0.5 along
 * either axis), and every pixel whose centre is inside it or on its border. In doubled coordinates every point
 * is an integer, so the hull and the inside test are exact; the inside of a convex hull is one run per row.
 */
function convexHull(mask: Uint8Array, h: number, w: number, out: Uint8Array = new Uint8Array(h * w)): Uint8Array {
  const pts: Array<[number, number]> = [];
  for (let y = 0; y < h; y++) {
    let first = -1, last = -1;
    for (let x = 0; x < w; x++) if (mask[y * w + x]) { if (first < 0) first = x; last = x; }
    if (first < 0) continue;
    for (const x of first === last ? [first] : [first, last]) pts.push([2 * y - 1, 2 * x], [2 * y + 1, 2 * x], [2 * y, 2 * x - 1], [2 * y, 2 * x + 1]);
  }
  if (!pts.length) { out.set(mask); return out; }
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: [number, number], a: [number, number], b: [number, number]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Array<[number, number]> = [], upper: Array<[number, number]> = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  const hull = lower.slice(0, -1).concat(upper.slice(0, -1));  // counter-clockwise in (row, col)
  out.fill(0);
  for (let y = 0; y < h; y++) {
    // every edge a -> b keeps the points with cross(a, b, (2y, 2x)) >= 0, a bound on x
    let lo = 0, hi = w - 1;
    for (let i = 0; i < hull.length && lo <= hi; i++) {
      const a = hull[i], b = hull[(i + 1) % hull.length];
      const A = 2 * (b[0] - a[0]), B = -(b[0] - a[0]) * a[1] - (b[1] - a[1]) * (2 * y - a[0]);  // A x + B >= 0
      if (A > 0) lo = Math.max(lo, Math.ceil(-B / A));
      else if (A < 0) hi = Math.min(hi, Math.floor(-B / A));
      else if (B < 0) hi = -1;
    }
    if (lo <= hi) out.fill(1, y * w + lo, y * w + hi + 1);
  }
  return out;
}

/** ops.fov_mask: above 10/255 in any channel, closed with a 5 x 5 window, then its convex hull. */
async function fovMask(run: Runner, rgb: Uint8Array, h: number, w: number): Promise<Uint8Array> {
  const n = h * w, m = run.u8(n), t = run.u8(n);
  for (let i = 0; i < n; i++) m[i] = rgb[3 * i] > 10 || rgb[3 * i + 1] > 10 || rgb[3 * i + 2] > 10 ? 1 : 0;
  // max_pool2d(5, padding 2) pads with -inf: a window holds only pixels inside the image; a square window is
  // a row pass then a column pass
  for (const max of [true, false]) {
    await run.run('pool', { src: m, dst: t, h, w, vertical: false, max }, h);
    await run.run('pool', { src: t, dst: m, h, w, vertical: true, max }, h);
  }
  return convexHull(m, h, w, t);
}

// ---------------------------------------------------------------- the pipeline

/**
 * GRiP-v6 on an AutoMorph M0 crop: the enhanced photo, black outside the field of view, at the crop's own size
 * unless another is asked for. As enhance.py: load (Pillow's bicubic to size x size, which keeps a square crop as
 * it is; the convex-hull field of view), fov_mask, the RPCA background, ops.enhance, and (y * 255).round().
 * `run` decides where the full-size passes run; the result is the same either way.
 */
export async function gripEnhance(m0: RGBImage, size = Math.max(m0.width, m0.height), run: Runner = inline): Promise<RGBImage> {
  const src = m0.width === size && m0.height === size ? m0.data : resizePIL(m0, size, size, 'bicubic').data;
  const h = size, w = size, n = h * w;
  const rows = (name: Parameters<Runner['run']>[0], args: object, opts?: Parameters<Runner['run']>[3]) => run.run(name, args as never, h, opts);

  // enhance.load: pixels above 8 in any channel, their convex hull; outside it is set to 0
  const lit = new Uint8Array(n);
  for (let i = 0; i < n; i++) lit[i] = src[3 * i] > 8 || src[3 * i + 1] > 8 || src[3 * i + 2] > 8 ? 1 : 0;
  const hull = convexHull(lit, h, w, lit);
  const rgb = run.u8(3 * n);
  for (let i = 0; i < n; i++) if (hull[i]) { rgb[3 * i] = src[3 * i]; rgb[3 * i + 1] = src[3 * i + 1]; rgb[3 * i + 2] = src[3 * i + 2]; }
  const mf = await fovMask(run, rgb, h, w);

  // ops.fill_outside (the RPCA's input and the detail's start share it): at 64 px, upsampled outside the mask;
  // the log image Y
  const LOW = 64, low = [0, 1, 2, 3].map(() => run.f32(LOW * LOW));
  await run.run('area', { rgb, mf, h, w, oh: LOW, ow: LOW, out: low }, LOW);
  const fill = fillSmall(low, LOW);
  const Y = [run.f32(n), run.f32(n), run.f32(n)];
  await rows('logs', { rgb, mf, h, w, small: fill, sh: LOW, sw: LOW, Y });

  // rpca_gpu.background: the FOV's centre and radius, the log image in polar coordinates, its low-rank part
  const NR = 128, NT = 360;
  const widths = new Float64Array(h), colsum = new Float64Array(w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { widths[y] += mf[y * w + x]; colsum[x] += mf[y * w + x]; }
  let wmax = 0;
  for (const v of widths) wmax = Math.max(wmax, v);
  let rs = 0, rn = 0;
  for (let y = 0; y < h; y++) if (widths[y] >= 0.98 * wmax) { rs += y; rn++; }
  const cy = rs / rn;
  let cmin = w, cmax = -1;
  for (let x = 0; x < w; x++) if (colsum[x] > 0) { cmin = Math.min(cmin, x); cmax = Math.max(cmax, x); }
  const cx = (cmin + cmax) / 2, rad = (cmax - cmin + 1) / 2;
  const ys = [0, 1, 2].map((c) => {
    // the RPCA's log image: log(max(fill, EPS)) (Y is log of max(fill, EPS) rounded first; they differ below EPS)
    const ylog = (p: number) => {
      if (mf[p]) return LOG_XE[rgb[3 * p + c]];
      const y = Math.floor(p / w), x = p - y * w;
      return F(Math.log(Math.max(F(upsampledAt(fill[c], LOW, LOW, h, w, y, x)), EPS)));
    };
    const out = run.f64(NR * NT);
    for (let i = 0; i < NR; i++) {
      const r = i / (NR - 1);
      for (let j = 0; j < NT; j++) {
        const th = (2 * Math.PI * j) / NT;
        out[i * NT + j] = sampleOf(ylog, h, w, cx + r * rad * Math.cos(th), cy + r * rad * Math.sin(th));
      }
    }
    return out;
  });
  const norms = await run.run('norms', { ys, m: NR, n: NT }, 3, { chunk: 1, slots: 1 });
  const lam = 3 / Math.sqrt(Math.max(NR, NT)), mu0 = 1.25 / ((norms[0] + norms[1] + norms[2]) / 3);
  const lows = [0, 1, 2].map(() => run.f64(NR * NT));
  await run.run('rpca', { ys, m: NR, n: NT, lam, norms: Array.from(norms), mu0, iters: 80, lows }, 3, { chunk: 1 });
  // back to the image, the first angle repeated after the last so the circle closes
  const wrapped = lows.map((lr) => {
    const out = run.f64(NR * (NT + 1));
    for (let i = 0; i < NR; i++) { out.set(lr.subarray(i * NT, (i + 1) * NT), i * (NT + 1)); out[i * (NT + 1) + NT] = lr[i * NT]; }
    return out;
  });

  // green-guided edge-preserving denoising of Y (He et al. 2010), in place; red and blue first, as all use green
  const r = Math.max(1, Math.round(0.006 * w)), eps = P.eps_dn;
  const t6 = [0, 1, 2, 3, 4, 5].map(() => run.f32(n));
  const [mI, mI2, mp, mpI, ga, gb] = t6;
  const I = Y[1];
  const box = (srcs: Source[], dsts: Plane[]) => rows('box', { h, w, r, srcs, dsts }, { chunk: Math.max(chunkRows(h), 4 * r + 2) });
  await box([{ kind: 'plane', a: I }, { kind: 'product', a: I, b: I }], [mI, mI2]);
  for (const c of [0, 2, 1]) {
    if (c !== 1) await box([{ kind: 'plane', a: Y[c] }, { kind: 'product', a: Y[c], b: I }], [mp, mpI]);
    await rows('guideAB', { mI, mI2, mp: c === 1 ? mI : mp, mpI: c === 1 ? mI2 : mpI, A: ga, B: gb, w, eps });
    await box([{ kind: 'plane', a: ga }, { kind: 'plane', a: gb }], [mp, mpI]);
    await rows('guide', { Y: Y[c], I, ma: mp, mb: mpI, w, wdn: P.w_dn });
  }

  // the background B: RPCA's, mixed with ops.masked_blur's (a large sigma is blurred at reduced size)
  const tmp = run.f32(n);
  const blur = async (source: Source, dst: Plane, sigma: number) => {
    const k = taps(sigma, h, w);
    await rows('convRows', { w, k, src: source, dst: tmp });
    await rows('convCols', { h, w, k, src: tmp, dst });
  };
  const B = [mI, mI2, ga];
  const sigma = P.sbg * w, f = Math.max(1, Math.floor(sigma / 2));
  const sh = Math.max(8, Math.floor(h / f)), sw = Math.max(8, Math.floor(w / f));
  if (f > 1) {
    const s = (sigma * sh) / h, lowB = [0, 1, 2, 3].map(() => run.f32(sh * sw));
    await run.run('area', { rgb, mf, h, w, oh: sh, ow: sw, out: lowB }, sh);
    const bm = blurSmall(lowB[0], sh, sw, s);
    const small = lowB.slice(1).map((p) => each(blurSmall(p, sh, sw, s), (v, i) => v / Math.max(bm[i], 1e-3)));
    await rows('background', { h, w, cx, cy, rad, NR, NT, lows: wrapped, small, sh, sw, B });
  } else {
    const bm = run.f32(n), bx = [mp, mpI, gb];
    await blur({ kind: 'fov', mf }, bm, sigma);
    for (let c = 0; c < 3; c++) await blur({ kind: 'fovPixel', rgb, mf, c }, bx[c], sigma);
    await rows('background', { h, w, cx, cy, rad, NR, NT, lows: wrapped, full: { bx, bm }, sh, sw, B });
  }

  // the mid band Dm = blur(Y - B), the signal confidence, the vesselness of the green
  const Dm = [mp, mpI, gb], conf = run.f32(n), gs = run.f32(n);
  for (let c = 0; c < 3; c++) await blur({ kind: 'difference', a: Y[c], b: B[c] }, Dm[c], P.s1 * w);
  await blur({ kind: 'signal', rgb, mf }, conf, 0.004 * w);
  const sv = P.sv * w, raw = tmp;
  await blur({ kind: 'plane', a: Y[1] }, gs, sv);
  await rows('hessian', { h, w, gs, dst: raw, sv });

  // the vessel gain; the fine band (into Y); the green prior's and the mean background's sums
  const q = Math.max(quantileInside(raw, mf, 0.95), 1e-8);
  const [dm, m0s, m1s, m2s, df, f0s, f1s, f2s, b0, b1, b2, count] = total(await rows('gain', { w, Y, B, Dm, raw, conf, mf, q }, { slots: 12 }), 12);
  const aMid = [m0s, m1s, m2s].map((v) => v / Math.max(dm, 1e-8)), aFine = [f0s, f1s, f2s].map((v) => v / Math.max(df, 1e-8));

  // brightness and colour cast towards the Good population; illumination unevenness scaled by alpha; glare knee
  const mu = [b0, b1, b2].map((v) => v / Math.max(count, 1));
  const ell = (mu[0] + mu[1] + mu[2]) / 3, ellG = (T_GOOD[0] + T_GOOD[1] + T_GOOD[2]) / 3;
  const T = mu.map((m, c) => m + P.beta_l * (ellG - ell) + P.beta_c * ((T_GOOD[c] - ellG) - (m - ell)));
  const muL = total(await rows('level', { w, B, mf, T, mu }, { slots: 1 }), 1)[0] / Math.max(count, 1);
  const sdL = Math.sqrt(total(await rows('level', { w, B, mf, T, mu, muL }, { slots: 1 }), 1)[0] / Math.max(count, 1));
  await rows('light', { w, B, T, mu, muL, sdL });

  // dark-channel scatter removal, recombination, tone, CIELAB; CLAHE on L; back to RGB, blended
  const A = B.map((p) => Math.max(quantileInside(p, mf, 0.99), EPS));
  const Lc = raw, La = conf, Lb = Y[0];
  await rows('tone', { w, Bl: B, Dm, Df: Y, conf, A, aMid, aFine, Lc, La, Lb });
  const grid = 8, th = Math.ceil(h / grid), tw = Math.ceil(w / grid);
  const hist = await run.run('histogram', { h, w, th, tw, grid, Lc, level: LEVEL }, grid * grid, { chunk: 1, slots: 256 });
  const luts = claheLuts(hist, th * tw, P.clip);
  const out = run.u8(3 * n);
  await rows('finish', { h, w, th, tw, grid, odd: th % 2 === 1 || tw % 2 === 1, level: LEVEL, luts, y: Dm, Lc, La, Lb, mf, out });
  return { width: w, height: h, data: out.buffer instanceof ArrayBuffer ? out : new Uint8Array(out) };
}
