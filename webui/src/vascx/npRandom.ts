// numpy's default random generator, bit for bit: np.random.default_rng(seed) (SeedSequence -> PCG64) and
// Generator.choice(n, k, replace=False). retinalysis-fundusprep's circle fit draws its RANSAC samples with
// default_rng(42); drawing the same samples here gives the same circle, so the same 1024 crop as VascX.
// Checked against numpy 2.5 (tests/vascxprep.ts).

const M32 = 0xffffffffn;
const M64 = (1n << 64n) - 1n;
const M128 = (1n << 128n) - 1n;
// PCG64's multiplier, PCG_128BIT_CONSTANT(2549297995355413924, 4865540595714422341)
const MULT = (2549297995355413924n << 64n) + 4865540595714422341n;

/** SeedSequence(seed).generate_state(n64, uint64) for a seed below 2^32 and no spawn key. */
function seedState(seed: number, n64: number): bigint[] {
  const INIT_A = 0x43b0d7e5, MULT_A = 0x931e8875, INIT_B = 0x8b51f9dd, MULT_B = 0x58f38ded;
  const MIX_L = 0xca01f9dd, MIX_R = 0x4973f715;
  let hashA = INIT_A;
  const hashmix = (value: number) => {
    value = (value ^ hashA) >>> 0;
    hashA = Math.imul(hashA, MULT_A) >>> 0;
    value = Math.imul(value, hashA) >>> 0;
    return (value ^ (value >>> 16)) >>> 0;
  };
  const mix = (x: number, y: number) => {
    const r = (Math.imul(MIX_L, x) - Math.imul(MIX_R, y)) >>> 0;
    return (r ^ (r >>> 16)) >>> 0;
  };
  const entropy = [seed >>> 0];
  const pool = [0, 0, 0, 0].map((_, i) => hashmix(i < entropy.length ? entropy[i] : 0));
  for (let s = 0; s < 4; s++) for (let d = 0; d < 4; d++) if (s !== d) pool[d] = mix(pool[d], hashmix(pool[s]));
  const words: number[] = [];
  let hashB = INIT_B;
  for (let i = 0; i < n64 * 2; i++) {
    let v = (pool[i % 4] ^ hashB) >>> 0;
    hashB = Math.imul(hashB, MULT_B) >>> 0;
    v = Math.imul(v, hashB) >>> 0;
    words.push((v ^ (v >>> 16)) >>> 0);
  }
  const out: bigint[] = [];
  for (let i = 0; i < n64; i++) out.push(BigInt(words[2 * i]) | (BigInt(words[2 * i + 1]) << 32n));  // little-endian pairs
  return out;
}

export class NumpyRandom {
  private state: bigint;
  private inc: bigint;
  private half: number | undefined;  // the upper half of the last 64-bit draw, as numpy keeps it for next_uint32

  constructor(seed: number) {
    const [s0, s1, i0, i1] = seedState(seed, 4);
    // pcg_setseq_128_srandom_r: state 0, inc odd, step, add the seed, step
    this.inc = ((((i0 << 64n) | i1) << 1n) | 1n) & M128;
    this.state = 0n;
    this.step();
    this.state = (this.state + ((s0 << 64n) | s1)) & M128;
    this.step();
  }

  private step() {
    this.state = (this.state * MULT + this.inc) & M128;
  }

  /** PCG64 XSL-RR: a 64-bit draw. */
  nextUint64(): bigint {
    this.step();
    const x = ((this.state >> 64n) ^ this.state) & M64;
    const rot = Number(this.state >> 122n);
    return ((x >> BigInt(rot)) | (x << BigInt((64 - rot) & 63))) & M64;
  }

  /** numpy's next_uint32: the low half of a 64-bit draw, then its high half. */
  nextUint32(): number {
    if (this.half !== undefined) {
      const h = this.half;
      this.half = undefined;
      return h;
    }
    const v = this.nextUint64();
    this.half = Number((v >> 32n) & M32);
    return Number(v & M32);
  }

  /** random_bounded_uint64(0, rng) for rng < 2^32: Lemire's method on 32-bit draws. */
  bounded(rng: number): number {
    if (rng === 0) return 0;
    const excl = BigInt(rng + 1);
    let m = BigInt(this.nextUint32()) * excl;
    let leftover = Number(m & M32);
    if (leftover < rng + 1) {
      const threshold = (0xffffffff - rng) % (rng + 1);
      while (leftover < threshold) {
        m = BigInt(this.nextUint32()) * excl;
        leftover = Number(m & M32);
      }
    }
    return Number(m >> 32n);
  }

  /** Generator.choice(n, k, replace=False) for n <= 10000: Floyd's algorithm, then a shuffle. */
  choice(n: number, k: number): number[] {
    const out: number[] = [];
    const seen = new Set<number>();
    for (let j = n - k; j < n; j++) {
      const v = this.bounded(j);
      if (seen.has(v)) { seen.add(j); out.push(j); } else { seen.add(v); out.push(v); }
    }
    for (let i = k - 1; i >= 1; i--) {
      const j = this.bounded(i);
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }
}
