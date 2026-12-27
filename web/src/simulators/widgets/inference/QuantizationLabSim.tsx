import { useState, useMemo } from 'react';
import {
  Cpu,
  AlertTriangle,
  CheckCircle2,
  Sliders,
  Lightbulb,
  Zap,
  Gauge,
} from 'lucide-react';

type SchemeId =
  | 'bf16'
  | 'fp8_e4m3'
  | 'w8a8_naive'
  | 'w8a8_smooth'
  | 'w4a16_group'
  | 'nvfp4';

type GroupSizeOpt = 32 | 64 | 128 | 0; // 0 means Per-Channel (full K)
type GpuId = 'rtx_pro_6000' | 'h100' | 'a100';
type ModelSizeB = 8 | 32 | 70;

interface GpuSpec {
  id: GpuId;
  name: string;
  arch: string;
  vramGB: number;
  bwTBps: number;
  nativeFp8: boolean;
  nativeFp4: boolean;
  note: string;
}

const GPUS: Record<GpuId, GpuSpec> = {
  rtx_pro_6000: {
    id: 'rtx_pro_6000',
    name: 'RTX PRO 6000 96GB',
    arch: 'Blackwell SM120',
    vramGB: 96,
    bwTBps: 1.8,
    nativeFp8: true,
    nativeFp4: true,
    note: '原生 FP8 & NVFP4 Tensor Core + 96GB GDDR7 大显存，单卡可跑 70B FP8/FP4',
  },
  h100: {
    id: 'h100',
    name: 'H100 SXM 80GB',
    arch: 'Hopper SM90',
    vramGB: 80,
    bwTBps: 3.35,
    nativeFp8: true,
    nativeFp4: false,
    note: '原生 FP8 Transformer Engine；FP4 需软件反量化为 FP8/BF16',
  },
  a100: {
    id: 'a100',
    name: 'A100 SXM 80GB',
    arch: 'Ampere SM80',
    vramGB: 80,
    bwTBps: 2.0,
    nativeFp8: false,
    nativeFp4: false,
    note: '原生 INT8/BF16；无原生 FP8/FP4 硬件指令，W4A16 靠 Marlin 反量化吃带宽红利',
  },
};

interface SchemeMeta {
  id: SchemeId;
  name: string;
  shortName: string;
  bitsLabel: string;
  actBits: number;
  weightBits: number;
  desc: string;
}

const SCHEMES: SchemeMeta[] = [
  {
    id: 'bf16',
    name: 'BF16 (基准)',
    shortName: 'BF16',
    bitsLabel: 'W16A16',
    actBits: 16,
    weightBits: 16,
    desc: '8位指数 + 7位尾数，推理精度参考基线',
  },
  {
    id: 'fp8_e4m3',
    name: 'FP8 (E4M3)',
    shortName: 'FP8',
    bitsLabel: 'W8A8 FP',
    actBits: 8,
    weightBits: 8,
    desc: '4位指数 + 3位尾数，非均匀浮点分布天然抗异常值',
  },
  {
    id: 'w8a8_naive',
    name: 'W8A8 朴素 INT8',
    shortName: 'INT8 朴素',
    bitsLabel: 'W8A8 INT',
    actBits: 8,
    weightBits: 8,
    desc: '直接对激活与权重做线性 INT8 量化，遇异常值通道精度雪崩',
  },
  {
    id: 'w8a8_smooth',
    name: 'W8A8 SmoothQuant',
    shortName: 'SmoothQuant',
    bitsLabel: 'W8A8 平滑',
    actBits: 8,
    weightBits: 8,
    desc: '通过 s_j 将激活异常值平滑迁移至权重，恢复 INT8 精度',
  },
  {
    id: 'w4a16_group',
    name: 'W4A16 分组量化 (AWQ/GPTQ)',
    shortName: 'W4A16',
    bitsLabel: 'W4A16 Grp',
    actBits: 16,
    weightBits: 4,
    desc: '仅权重量化至 4-bit 分组，激活保持 FP16，极致压缩 Decode 带宽',
  },
  {
    id: 'nvfp4',
    name: 'NVFP4 (Blackwell E2M1)',
    shortName: 'NVFP4',
    bitsLabel: 'W4A4 FP4',
    actBits: 4,
    weightBits: 4,
    desc: 'FP4 E2M1 + 每 16 元素 FP8 微块缩放，Blackwell 原生硬件加速',
  },
];

// Deterministic PRNG (Mulberry32)
function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Matrix dimensions: X is M x K, W is K x N (K=128 supports real group sizes 32, 64, 128!)
const M_DIM = 8;
const K_DIM = 128;
const N_DIM = 8;
const OUTLIER_CHANNELS = [5, 19, 53, 97];

function generateTensors(hasOutlier: boolean): { X: number[][]; W: number[][] } {
  const rng = mulberry32(202604);
  const X: number[][] = [];
  for (let m = 0; m < M_DIM; m++) {
    const row: number[] = [];
    for (let k = 0; k < K_DIM; k++) {
      let val = gaussian(rng) * 0.42;
      if (hasOutlier && OUTLIER_CHANNELS.includes(k)) {
        const sign = k % 2 === 0 ? 1 : -1;
        val = sign * (13.5 + rng() * 5.5);
      }
      row.push(val);
    }
    X.push(row);
  }

  const W: number[][] = [];
  for (let k = 0; k < K_DIM; k++) {
    const row: number[] = [];
    // Slight channel-wise weight scale variation so group size makes genuine numerical difference
    const groupBand = Math.floor(k / 32);
    const bandScale = groupBand === 1 ? 1.85 : groupBand === 3 ? 0.35 : 0.65;
    for (let n = 0; n < N_DIM; n++) {
      row.push(gaussian(rng) * 0.32 * bandScale);
    }
    W.push(row);
  }
  return { X, W };
}

function matmul(A: number[][], B: number[][]): number[][] {
  const mLen = A.length;
  const kLen = B.length;
  const nLen = B[0].length;
  const out: number[][] = Array.from({ length: mLen }, () => new Array<number>(nLen).fill(0));
  for (let m = 0; m < mLen; m++) {
    for (let n = 0; n < nLen; n++) {
      let sum = 0;
      for (let k = 0; k < kLen; k++) {
        sum += A[m][k] * B[k][n];
      }
      out[m][n] = sum;
    }
  }
  return out;
}

function quantBf16(v: number): number {
  if (v === 0) return 0;
  const sign = v < 0 ? -1 : 1;
  const abs = Math.abs(v);
  const exp = Math.floor(Math.log2(abs));
  const mant = abs / Math.pow(2, exp) - 1;
  const qMant = Math.round(mant * 128) / 128; // 7-bit mantissa
  return sign * (1 + qMant) * Math.pow(2, exp);
}

// IEEE/OCP FP8 E4M3 quantization on a scaled value (max representable = 448)
function quantFp8E4M3Scalar(v: number, scale: number): number {
  if (scale === 0 || v === 0) return 0;
  const scaled = Math.max(-448, Math.min(448, v / scale));
  const sign = scaled < 0 ? -1 : 1;
  const abs = Math.abs(scaled);
  if (abs < Math.pow(2, -6)) {
    // Subnormal step = 2^-9
    const step = Math.pow(2, -9);
    return sign * Math.round(abs / step) * step * scale;
  }
  const exp = Math.floor(Math.log2(abs));
  const mant = abs / Math.pow(2, exp) - 1;
  const qMant = Math.round(mant * 8) / 8; // 3-bit mantissa
  return sign * (1 + qMant) * Math.pow(2, exp) * scale;
}

// NVFP4 E2M1 positive grid: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
const FP4_GRID = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
function quantFp4E2M1Scalar(v: number, scale: number): number {
  if (scale === 0 || v === 0) return 0;
  const sign = v < 0 ? -1 : 1;
  const abs = Math.abs(v / scale);
  let best = 0;
  let bestDist = Infinity;
  for (const g of FP4_GRID) {
    const d = Math.abs(abs - g);
    if (d < bestDist) {
      bestDist = d;
      best = g;
    }
  }
  return sign * best * scale;
}

function quantIntSym(v: number, scale: number, qmax: number): number {
  if (scale === 0) return 0;
  const q = Math.max(-qmax, Math.min(qmax, Math.round(v / scale)));
  return q * scale;
}

interface EvalResult {
  scheme: SchemeMeta;
  sqnrDb: number;
  maxAbsErr: number;
  relL2Pct: number;
  errHistogram: { label: string; count: number; pct: number }[];
  effectiveWeightBits: number;
  weightVramGB: number;
  kvHeadroomGB: number;
  fitsVram: 'fit' | 'tight' | 'oom';
  decodeSpeedupVsBf16: number;
  smoothedXChannelMax?: number[];
  smoothedWChannelMax?: number[];
}

function evaluateScheme(
  scheme: SchemeMeta,
  X: number[][],
  W: number[][],
  Yref: number[][],
  smoothAlpha: number,
  groupSize: GroupSizeOpt,
  gpu: GpuSpec,
  modelSizeB: ModelSizeB,
): EvalResult {
  let Xq: number[][] = X.map((r) => [...r]);
  let Wq: number[][] = W.map((r) => [...r]);
  let smoothedXChannelMax: number[] | undefined;
  let smoothedWChannelMax: number[] | undefined;

  if (scheme.id === 'bf16') {
    Xq = X.map((row) => row.map(quantBf16));
    Wq = W.map((row) => row.map(quantBf16));
  } else if (scheme.id === 'fp8_e4m3') {
    // Per-token FP8 E4M3 activation + per-channel FP8 E4M3 weight
    Xq = X.map((row) => {
      const amax = Math.max(...row.map(Math.abs), 1e-6);
      const scale = amax / 448;
      return row.map((v) => quantFp8E4M3Scalar(v, scale));
    });
    Wq = Array.from({ length: K_DIM }, () => new Array<number>(N_DIM).fill(0));
    for (let n = 0; n < N_DIM; n++) {
      let amax = 1e-6;
      for (let k = 0; k < K_DIM; k++) amax = Math.max(amax, Math.abs(W[k][n]));
      const scale = amax / 448;
      for (let k = 0; k < K_DIM; k++) Wq[k][n] = quantFp8E4M3Scalar(W[k][n], scale);
    }
  } else if (scheme.id === 'w8a8_naive') {
    // Per-token INT8 activation (crushed when outliers exist!) + per-channel INT8 weight
    Xq = X.map((row) => {
      const amax = Math.max(...row.map(Math.abs), 1e-6);
      const scale = amax / 127;
      return row.map((v) => quantIntSym(v, scale, 127));
    });
    Wq = Array.from({ length: K_DIM }, () => new Array<number>(N_DIM).fill(0));
    for (let n = 0; n < N_DIM; n++) {
      let amax = 1e-6;
      for (let k = 0; k < K_DIM; k++) amax = Math.max(amax, Math.abs(W[k][n]));
      const scale = amax / 127;
      for (let k = 0; k < K_DIM; k++) Wq[k][n] = quantIntSym(W[k][n], scale, 127);
    }
  } else if (scheme.id === 'w8a8_smooth') {
    // Real SmoothQuant migration: s_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)
    const s: number[] = new Array<number>(K_DIM).fill(1);
    for (let k = 0; k < K_DIM; k++) {
      let xMax = 1e-5;
      for (let m = 0; m < M_DIM; m++) xMax = Math.max(xMax, Math.abs(X[m][k]));
      let wMax = 1e-5;
      for (let n = 0; n < N_DIM; n++) wMax = Math.max(wMax, Math.abs(W[k][n]));
      s[k] = Math.pow(xMax, smoothAlpha) / Math.pow(wMax, 1 - smoothAlpha);
    }
    const Xsmooth = X.map((row) => row.map((v, k) => v / s[k]));
    const Wsmooth = W.map((row, k) => row.map((v) => v * s[k]));

    smoothedXChannelMax = Array.from({ length: K_DIM }, (_, k) =>
      Math.max(...Xsmooth.map((r) => Math.abs(r[k]))),
    );
    smoothedWChannelMax = Array.from({ length: K_DIM }, (_, k) =>
      Math.max(...Wsmooth[k].map(Math.abs)),
    );

    Xq = Xsmooth.map((row) => {
      const amax = Math.max(...row.map(Math.abs), 1e-6);
      const scale = amax / 127;
      return row.map((v) => quantIntSym(v, scale, 127));
    });
    Wq = Array.from({ length: K_DIM }, () => new Array<number>(N_DIM).fill(0));
    for (let n = 0; n < N_DIM; n++) {
      let amax = 1e-6;
      for (let k = 0; k < K_DIM; k++) amax = Math.max(amax, Math.abs(Wsmooth[k][n]));
      const scale = amax / 127;
      for (let k = 0; k < K_DIM; k++) Wq[k][n] = quantIntSym(Wsmooth[k][n], scale, 127);
    }
  } else if (scheme.id === 'w4a16_group') {
    // Activations stay BF16; Weights quantized to 4-bit per-group along K with AWQ-like salient scaling
    Xq = X.map((row) => row.map(quantBf16));
    const gSize = groupSize === 0 ? K_DIM : groupSize;
    Wq = Array.from({ length: K_DIM }, () => new Array<number>(N_DIM).fill(0));
    for (let n = 0; n < N_DIM; n++) {
      for (let gStart = 0; gStart < K_DIM; gStart += gSize) {
        const gEnd = Math.min(K_DIM, gStart + gSize);
        let vmin = Infinity;
        let vmax = -Infinity;
        for (let k = gStart; k < gEnd; k++) {
          vmin = Math.min(vmin, W[k][n]);
          vmax = Math.max(vmax, W[k][n]);
        }
        const scale = Math.max((vmax - vmin) / 15, 1e-6);
        for (let k = gStart; k < gEnd; k++) {
          const q = Math.max(0, Math.min(15, Math.round((W[k][n] - vmin) / scale)));
          Wq[k][n] = vmin + q * scale;
        }
      }
    }
  } else if (scheme.id === 'nvfp4') {
    // Blackwell NVFP4: micro-block size 16 with FP8 E4M3 block scale + E2M1 payload
    const blockSz = 16;
    Xq = X.map((row) => {
      const outRow = new Array<number>(K_DIM).fill(0);
      for (let start = 0; start < K_DIM; start += blockSz) {
        let amax = 1e-6;
        for (let k = start; k < start + blockSz; k++) amax = Math.max(amax, Math.abs(row[k]));
        const scale = quantFp8E4M3Scalar(amax / 6.0, 1.0);
        for (let k = start; k < start + blockSz; k++) {
          outRow[k] = quantFp4E2M1Scalar(row[k], scale || amax / 6.0);
        }
      }
      return outRow;
    });
    Wq = Array.from({ length: K_DIM }, () => new Array<number>(N_DIM).fill(0));
    for (let n = 0; n < N_DIM; n++) {
      for (let start = 0; start < K_DIM; start += blockSz) {
        let amax = 1e-6;
        for (let k = start; k < start + blockSz; k++) amax = Math.max(amax, Math.abs(W[k][n]));
        const scale = quantFp8E4M3Scalar(amax / 6.0, 1.0);
        for (let k = start; k < start + blockSz; k++) {
          Wq[k][n] = quantFp4E2M1Scalar(W[k][n], scale || amax / 6.0);
        }
      }
    }
  }

  const Yhat = matmul(Xq, Wq);

  let signalPow = 0;
  let noisePow = 0;
  let maxAbsErr = 0;
  const absErrors: number[] = [];

  for (let m = 0; m < M_DIM; m++) {
    for (let n = 0; n < N_DIM; n++) {
      const ref = Yref[m][n];
      const err = Math.abs(ref - Yhat[m][n]);
      signalPow += ref * ref;
      noisePow += err * err;
      maxAbsErr = Math.max(maxAbsErr, err);
      absErrors.push(err);
    }
  }

  const sqnrDb = noisePow <= 1e-12 ? 65.0 : Math.min(65.0, 10 * Math.log10(signalPow / noisePow));
  const relL2Pct = signalPow > 0 ? Math.sqrt(noisePow / signalPow) * 100 : 0;

  // 6-bin error histogram
  const edges = [0.02, 0.08, 0.25, 0.6, 1.5];
  const binLabels = ['<0.02', '0.02–0.08', '0.08–0.25', '0.25–0.6', '0.6–1.5', '>1.5'];
  const counts = new Array<number>(6).fill(0);
  for (const e of absErrors) {
    let idx = edges.findIndex((edge) => e < edge);
    if (idx === -1) idx = 5;
    counts[idx]++;
  }
  const errHistogram = binLabels.map((label, i) => ({
    label,
    count: counts[i],
    pct: (counts[i] / absErrors.length) * 100,
  }));

  // Effective weight bits including group/block scale metadata overhead
  let effectiveWeightBits = scheme.weightBits;
  if (scheme.id === 'w4a16_group') {
    const g = groupSize === 0 ? 4096 : groupSize;
    effectiveWeightBits = 4 + 32 / g; // FP16 scale + zero point per group
  } else if (scheme.id === 'nvfp4') {
    effectiveWeightBits = 4 + 8 / 16; // 4.5 bpw (E2M1 + FP8 scale per 16)
  }

  const weightVramGB = (modelSizeB * effectiveWeightBits) / 8;
  // Reserve ~1.5GB CUDA runtime overhead
  const kvHeadroomGB = gpu.vramGB - weightVramGB - 1.5;
  const fitsVram: 'fit' | 'tight' | 'oom' =
    kvHeadroomGB < 0 ? 'oom' : kvHeadroomGB < 10 ? 'tight' : 'fit';

  // Memory-bound decode bandwidth speedup relative to BF16 (factoring real dequant/hardware efficiency)
  const rawBwRatio = 16 / effectiveWeightBits;
  let hwEfficiency = 1.0;
  if (scheme.id === 'fp8_e4m3') {
    hwEfficiency = gpu.nativeFp8 ? 0.94 : 0.72;
  } else if (scheme.id === 'w8a8_naive' || scheme.id === 'w8a8_smooth') {
    hwEfficiency = 0.88;
  } else if (scheme.id === 'w4a16_group') {
    hwEfficiency = 0.80; // Marlin fused W4A16 dequant overhead
  } else if (scheme.id === 'nvfp4') {
    hwEfficiency = gpu.nativeFp4 ? 0.92 : 0.68; // Blackwell SM120 native vs software fallback
  }
  const decodeSpeedupVsBf16 = scheme.id === 'bf16' ? 1.0 : Math.max(1.0, rawBwRatio * hwEfficiency);

  return {
    scheme,
    sqnrDb,
    maxAbsErr,
    relL2Pct,
    errHistogram,
    effectiveWeightBits,
    weightVramGB,
    kvHeadroomGB,
    fitsVram,
    decodeSpeedupVsBf16,
    smoothedXChannelMax,
    smoothedWChannelMax,
  };
}

export function QuantizationLabSim() {
  const [selectedScheme, setSelectedScheme] = useState<SchemeId>('w8a8_smooth');
  const [hasOutlier, setHasOutlier] = useState<boolean>(true);
  const [smoothAlpha, setSmoothAlpha] = useState<number>(0.5);
  const [groupSize, setGroupSize] = useState<GroupSizeOpt>(128);
  const [gpuId, setGpuId] = useState<GpuId>('rtx_pro_6000');
  const [modelSizeB, setModelSizeB] = useState<ModelSizeB>(70);

  const gpu = GPUS[gpuId];

  const { X, W, Yref, xChannelMax, wChannelMax } = useMemo(() => {
    const tensors = generateTensors(hasOutlier);
    const ref = matmul(tensors.X, tensors.W);
    const xMax = Array.from({ length: K_DIM }, (_, k) =>
      Math.max(...tensors.X.map((r) => Math.abs(r[k]))),
    );
    const wMax = Array.from({ length: K_DIM }, (_, k) =>
      Math.max(...tensors.W[k].map(Math.abs)),
    );
    return { ...tensors, Yref: ref, xChannelMax: xMax, wChannelMax: wMax };
  }, [hasOutlier]);

  const allResults = useMemo(
    () =>
      SCHEMES.map((s) =>
        evaluateScheme(s, X, W, Yref, smoothAlpha, groupSize, gpu, modelSizeB),
      ),
    [X, W, Yref, smoothAlpha, groupSize, gpu, modelSizeB],
  );

  const activeResult = useMemo(
    () => allResults.find((r) => r.scheme.id === selectedScheme) ?? allResults[0],
    [allResults, selectedScheme],
  );

  const smoothResult = useMemo(
    () => allResults.find((r) => r.scheme.id === 'w8a8_smooth')!,
    [allResults],
  );

  // Display first 32 channels (includes outlier channels 5 & 19) cleanly in SVG bar chart
  const displayChannels = 32;
  const displayXBefore = xChannelMax.slice(0, displayChannels);
  const displayWBefore = wChannelMax.slice(0, displayChannels);
  const displayXAfter = (smoothResult.smoothedXChannelMax ?? xChannelMax).slice(0, displayChannels);
  const displayWAfter = (smoothResult.smoothedWChannelMax ?? wChannelMax).slice(0, displayChannels);

  const showSmoothed = selectedScheme === 'w8a8_smooth';
  const plottedX = showSmoothed ? displayXAfter : displayXBefore;
  const plottedW = showSmoothed ? displayWAfter : displayWBefore;
  const maxBarX = Math.max(...displayXBefore, 2);
  const maxBarW = Math.max(...displayWAfter, ...displayWBefore, 1.5);

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-stone-50/80 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-amber-500/15 dark:bg-amber-500/20 text-amber-600 dark:text-amber-400 flex items-center justify-center">
            <Sliders className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-zinc-900 dark:text-slate-100">
              LLM 量化数值实验室：FP8 / SmoothQuant / W4A16 / Blackwell NVFP4
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400">
              浏览器实时执行真实量化矩阵乘 (8×128×8)，可视化异常值通道平滑迁移、SQNR 与显存带宽收益
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-xs tabular-nums">
          <span
            className={`px-2.5 py-1 rounded-full font-medium border ${
              activeResult.fitsVram === 'fit'
                ? 'bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800/60'
                : activeResult.fitsVram === 'tight'
                  ? 'bg-amber-50 dark:bg-amber-950/60 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-800/60'
                  : 'bg-rose-50 dark:bg-rose-950/60 text-rose-700 dark:text-rose-300 border-rose-200 dark:border-rose-800/60'
            }`}
          >
            {modelSizeB}B @ {gpu.name}:{' '}
            {activeResult.fitsVram === 'oom'
              ? 'OOM 显存不足'
              : activeResult.fitsVram === 'tight'
                ? '勉强装下'
                : `可部署 (余 ${activeResult.kvHeadroomGB.toFixed(0)}GB KV)`}
          </span>
        </div>
      </div>

      {/* Scheme Picker Pills */}
      <div className="px-5 py-3 border-b border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-wrap items-center gap-1.5">
        {SCHEMES.map((s) => {
          const active = selectedScheme === s.id;
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => setSelectedScheme(s.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-all ${
                active
                  ? 'bg-indigo-600 border-indigo-600 text-white shadow-sm'
                  : 'bg-stone-50 dark:bg-slate-950 border-zinc-200 dark:border-slate-700 text-zinc-700 dark:text-slate-300 hover:border-indigo-300 dark:hover:border-indigo-700'
              }`}
            >
              <span>{s.shortName}</span>
              <span
                className={`ml-1.5 text-[10px] font-mono ${
                  active ? 'text-indigo-200' : 'text-zinc-400 dark:text-slate-500'
                }`}
              >
                {s.bitsLabel}
              </span>
            </button>
          );
        })}
      </div>

      {/* Control Grid */}
      <div className="px-5 py-3.5 border-b border-zinc-200 dark:border-slate-800 bg-stone-50/50 dark:bg-slate-950/40 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
        {/* Outlier Toggle */}
        <div className="space-y-1.5">
          <div className="font-medium text-zinc-700 dark:text-slate-300 flex items-center justify-between">
            <span>激活异常值通道 (Outliers)</span>
            <span
              className={`font-mono text-[10px] px-1.5 py-0.5 rounded ${
                hasOutlier
                  ? 'bg-rose-100 dark:bg-rose-950 text-rose-700 dark:text-rose-300'
                  : 'bg-zinc-200 dark:bg-slate-800 text-zinc-600 dark:text-slate-400'
              }`}
            >
              {hasOutlier ? '已开启 (~16x)' : '关闭'}
            </span>
          </div>
          <button
            type="button"
            onClick={() => setHasOutlier((v) => !v)}
            className={`w-full py-1.5 px-3 rounded-lg border font-medium transition-colors ${
              hasOutlier
                ? 'border-rose-300 dark:border-rose-700 bg-rose-50 dark:bg-rose-950/40 text-rose-700 dark:text-rose-300'
                : 'border-zinc-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-zinc-600 dark:text-slate-300'
            }`}
          >
            {hasOutlier ? '模拟真实大模型异常值 (ch 5, 19)' : '点击开启激活异常值'}
          </button>
        </div>

        {/* SmoothQuant Alpha */}
        <div className="space-y-1.5 tabular-nums">
          <div className="font-medium text-zinc-700 dark:text-slate-300 flex items-center justify-between">
            <span>SmoothQuant 迁移系数 α</span>
            <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
              α = {smoothAlpha.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={smoothAlpha}
            onChange={(e) => {
              setSmoothAlpha(Number(e.target.value));
              if (selectedScheme !== 'w8a8_smooth') setSelectedScheme('w8a8_smooth');
            }}
            aria-label="SmoothQuant 迁移系数 alpha"
            className="w-full accent-indigo-600 dark:accent-indigo-400 cursor-pointer"
          />
          <div className="flex justify-between text-[10px] text-zinc-400">
            <span>0.0 (全留激活)</span>
            <span>0.5 (均衡)</span>
            <span>1.0 (全迁权重)</span>
          </div>
        </div>

        {/* W4A16 Group Size */}
        <div className="space-y-1.5">
          <div className="font-medium text-zinc-700 dark:text-slate-300">
            W4A16 分组粒度 (Group Size)
          </div>
          <div className="grid grid-cols-4 gap-1 tabular-nums">
            {([32, 64, 128, 0] as GroupSizeOpt[]).map((g) => (
              <button
                key={g}
                type="button"
                onClick={() => {
                  setGroupSize(g);
                  if (selectedScheme !== 'w4a16_group') setSelectedScheme('w4a16_group');
                }}
                className={`py-1.5 rounded-md border text-[11px] font-mono transition-colors ${
                  groupSize === g
                    ? 'bg-teal-600 border-teal-600 text-white font-semibold'
                    : 'bg-white dark:bg-slate-900 border-zinc-200 dark:border-slate-700 text-zinc-600 dark:text-slate-300'
                }`}
              >
                {g === 0 ? 'Ch' : g}
              </button>
            ))}
          </div>
        </div>

        {/* GPU & Model Size */}
        <div className="space-y-1.5">
          <div className="font-medium text-zinc-700 dark:text-slate-300 flex items-center justify-between">
            <span>目标 GPU & 模型参数</span>
            <span className="font-mono text-[10px] text-indigo-600 dark:text-indigo-400">
              {gpu.arch}
            </span>
          </div>
          <div className="flex gap-1.5">
            <select
              value={gpuId}
              onChange={(e) => setGpuId(e.target.value as GpuId)}
              aria-label="选择目标 GPU"
              className="flex-1 min-w-0 rounded-lg border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-2 py-1 text-xs text-zinc-800 dark:text-slate-200"
            >
              <option value="rtx_pro_6000">RTX PRO 6000 (96GB)</option>
              <option value="h100">H100 SXM (80GB)</option>
              <option value="a100">A100 SXM (80GB)</option>
            </select>
            <div className="inline-flex rounded-lg border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-0.5 tabular-nums">
              {([8, 32, 70] as ModelSizeB[]).map((sz) => (
                <button
                  key={sz}
                  type="button"
                  onClick={() => setModelSizeB(sz)}
                  className={`px-1.5 py-0.5 rounded text-[11px] font-mono ${
                    modelSizeB === sz
                      ? 'bg-indigo-600 text-white font-semibold'
                      : 'text-zinc-600 dark:text-slate-400'
                  }`}
                >
                  {sz}B
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Main Content */}
      <div className="p-5 space-y-5">
        {/* Selected Scheme KPI Row */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 tabular-nums">
          <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3 bg-stone-50/40 dark:bg-slate-950/40">
            <div className="text-[11px] text-zinc-500 dark:text-slate-400">信噪比 SQNR (越高越准)</div>
            <div
              className={`mt-1 text-xl font-bold font-mono ${
                activeResult.sqnrDb >= 25
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : activeResult.sqnrDb >= 17
                    ? 'text-amber-600 dark:text-amber-400'
                    : 'text-rose-600 dark:text-rose-400'
              }`}
            >
              {activeResult.sqnrDb.toFixed(1)} dB
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              相对 L2 误差 {activeResult.relL2Pct.toFixed(2)}%
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3 bg-stone-50/40 dark:bg-slate-950/40">
            <div className="text-[11px] text-zinc-500 dark:text-slate-400">最大绝对输出误差</div>
            <div className="mt-1 text-xl font-bold font-mono text-zinc-900 dark:text-slate-100">
              {activeResult.maxAbsErr.toFixed(3)}
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              有效权重位宽 {activeResult.effectiveWeightBits.toFixed(2)} bit/param
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3 bg-stone-50/40 dark:bg-slate-950/40">
            <div className="text-[11px] text-zinc-500 dark:text-slate-400">Decode 带宽理论加速</div>
            <div className="mt-1 text-xl font-bold font-mono text-indigo-600 dark:text-indigo-400 flex items-center gap-1">
              <Zap className="w-4 h-4" />
              {activeResult.decodeSpeedupVsBf16.toFixed(2)}×
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              相对 BF16 · {gpu.bwTBps} TB/s ({gpu.name})
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3 bg-stone-50/40 dark:bg-slate-950/40">
            <div className="text-[11px] text-zinc-500 dark:text-slate-400">
              {modelSizeB}B 权重显存占用
            </div>
            <div className="mt-1 text-xl font-bold font-mono text-zinc-900 dark:text-slate-100">
              {activeResult.weightVramGB.toFixed(1)}{' '}
              <span className="text-xs font-normal text-zinc-400">/ {gpu.vramGB} GB</span>
            </div>
            <div className="mt-1 h-1.5 w-full rounded-full bg-zinc-200 dark:bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  activeResult.fitsVram === 'oom'
                    ? 'bg-rose-500'
                    : activeResult.fitsVram === 'tight'
                      ? 'bg-amber-500'
                      : 'bg-emerald-500'
                }`}
                style={{ width: `${Math.min(100, (activeResult.weightVramGB / gpu.vramGB) * 100)}%` }}
              />
            </div>
          </div>
        </div>

        {/* Two Visual Panels: Activation/Weight Channel Magnitude + Error Histogram */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left: Channel Magnitude Heatmap / Bar Chart (SmoothQuant Effect!) */}
          <div className="lg:col-span-7 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-white dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                激活 |X| 与权重 |W| 通道幅值分布（前 32 通道）
              </span>
              <span className="text-[11px] font-mono text-indigo-600 dark:text-indigo-400">
                {showSmoothed
                  ? `已应用 SmoothQuant: X' = X / s, W' = W · s (α=${smoothAlpha.toFixed(2)})`
                  : '原始张量分布（选中 SmoothQuant 可观察迁移效果）'}
              </span>
            </div>

            <svg
              viewBox="0 0 540 205"
              className="w-full h-auto select-none"
              role="img"
              aria-label="Activation and Weight channel magnitude distribution"
            >
              {/* Top half: Activation |X_j| */}
              <text
                x={8}
                y={14}
                className="fill-zinc-600 dark:fill-slate-300 text-[10px] font-semibold"
              >
                激活通道峰值 max(|X_j|) {showSmoothed ? '（平滑后 X\'）' : '（原始 X）'}
              </text>
              <text
                x={532}
                y={14}
                textAnchor="end"
                className="fill-rose-600 dark:fill-rose-400 text-[10px] font-mono"
              >
                Peak: {Math.max(...plottedX).toFixed(2)}
              </text>

              <line
                x1={10}
                y1={92}
                x2={530}
                y2={92}
                className="stroke-zinc-200 dark:stroke-slate-700"
                strokeWidth={1}
              />

              {plottedX.map((val, idx) => {
                const isOutlierCh = hasOutlier && OUTLIER_CHANNELS.includes(idx);
                const h = Math.max(2, (val / maxBarX) * 68);
                const x = 14 + idx * 16.1;
                const origH = Math.max(2, (displayXBefore[idx] / maxBarX) * 68);
                return (
                  <g key={`x-${idx}`}>
                    {showSmoothed && isOutlierCh && (
                      <rect
                        x={x}
                        y={92 - origH}
                        width={11}
                        height={origH}
                        rx={2}
                        className="fill-rose-400/20 stroke-rose-400/60"
                        strokeDasharray="2 2"
                        strokeWidth={0.8}
                      />
                    )}
                    <rect
                      x={x}
                      y={92 - h}
                      width={11}
                      height={h}
                      rx={2}
                      fill={isOutlierCh ? (showSmoothed ? '#0d9488' : '#e11d48') : '#6366f1'}
                    />
                  </g>
                );
              })}

              {/* Bottom half: Weight |W_j| */}
              <text
                x={8}
                y={114}
                className="fill-zinc-600 dark:fill-slate-300 text-[10px] font-semibold"
              >
                权重通道峰值 max(|W_j|) {showSmoothed ? '（吸收平滑因子 W\'）' : '（原始 W）'}
              </text>
              <text
                x={532}
                y={114}
                textAnchor="end"
                className="fill-indigo-600 dark:fill-indigo-400 text-[10px] font-mono"
              >
                Peak: {Math.max(...plottedW).toFixed(2)}
              </text>

              <line
                x1={10}
                y1={190}
                x2={530}
                y2={190}
                className="stroke-zinc-200 dark:stroke-slate-700"
                strokeWidth={1}
              />

              {plottedW.map((val, idx) => {
                const isOutlierCh = hasOutlier && OUTLIER_CHANNELS.includes(idx);
                const h = Math.max(2, (val / maxBarW) * 64);
                const x = 14 + idx * 16.1;
                return (
                  <rect
                    key={`w-${idx}`}
                    x={x}
                    y={190 - h}
                    width={11}
                    height={h}
                    rx={2}
                    fill={isOutlierCh && showSmoothed ? '#d97706' : '#0284c7'}
                  />
                );
              })}

              {/* Channel axis hints */}
              {[0, 5, 19, 31].map((ch) => (
                <text
                  key={ch}
                  x={14 + ch * 16.1 + 5.5}
                  y={202}
                  textAnchor="middle"
                  className={`text-[8.5px] font-mono ${
                    OUTLIER_CHANNELS.includes(ch) && hasOutlier
                      ? 'fill-rose-600 dark:fill-rose-400 font-bold'
                      : 'fill-zinc-400 dark:fill-slate-500'
                  }`}
                >
                  c{ch}
                </text>
              ))}
            </svg>
            <p className="mt-1.5 text-[11px] text-zinc-500 dark:text-slate-400">
              {hasOutlier
                ? '红色高亮通道 c5、c19 为系统性激活异常值（~16×）；SmoothQuant 将其削峰填谷迁入权重（橙色柱），消除 INT8 动态范围浪费。'
                : '异常值关闭时，各激活通道幅值均匀，朴素 INT8 即可获得较高 SQNR。'}
            </p>
          </div>

          {/* Right: Output Matmul Quantization Error Histogram */}
          <div className="lg:col-span-5 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-white dark:bg-slate-900 flex flex-col">
            <div className="flex items-center justify-between gap-2 mb-2">
              <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                输出矩阵 |Y_ref − Y_quant| 误差直方图
              </span>
              <span className="text-[10px] font-mono text-zinc-500 dark:text-slate-400">
                {activeResult.scheme.shortName}
              </span>
            </div>

            <div className="flex-1 flex flex-col justify-center space-y-2 my-1 tabular-nums">
              {activeResult.errHistogram.map((bin, i) => {
                const barColor =
                  i <= 1
                    ? 'bg-emerald-500'
                    : i <= 3
                      ? 'bg-amber-500'
                      : 'bg-rose-500';
                return (
                  <div key={bin.label} className="flex items-center gap-2 text-[11px]">
                    <span className="w-16 text-right font-mono text-zinc-500 dark:text-slate-400 shrink-0">
                      {bin.label}
                    </span>
                    <div className="flex-1 h-4 rounded bg-zinc-100 dark:bg-slate-800 overflow-hidden">
                      <div
                        className={`h-full rounded transition-all duration-300 ${barColor}`}
                        style={{ width: `${Math.max(bin.pct > 0 ? 3 : 0, bin.pct)}%` }}
                      />
                    </div>
                    <span className="w-11 text-right font-mono text-zinc-700 dark:text-slate-300 shrink-0">
                      {bin.pct.toFixed(0)}%
                    </span>
                  </div>
                );
              })}
            </div>

            <div className="mt-3 pt-2.5 border-t border-zinc-100 dark:border-slate-800 flex items-start gap-2 text-[11px] text-zinc-600 dark:text-slate-400">
              <Cpu className="w-3.5 h-3.5 text-indigo-500 shrink-0 mt-0.5" />
              <span>
                <strong className="text-zinc-800 dark:text-slate-200">{gpu.name}：</strong>
                {gpu.note}
              </span>
            </div>
          </div>
        </div>

        {/* All 6 Schemes Live Comparison Table */}
        <div className="overflow-x-auto rounded-xl border border-zinc-200 dark:border-slate-800">
          <table className="w-full text-xs text-left">
            <thead className="bg-stone-50 dark:bg-slate-950/80 text-zinc-600 dark:text-slate-400 border-b border-zinc-200 dark:border-slate-800">
              <tr>
                <th className="py-2.5 px-3 font-semibold">量化方案 (点击切换)</th>
                <th className="py-2.5 px-3 font-semibold text-right">有效位宽</th>
                <th className="py-2.5 px-3 font-semibold text-right">SQNR (dB)</th>
                <th className="py-2.5 px-3 font-semibold text-right">最大误差</th>
                <th className="py-2.5 px-3 font-semibold text-right">{modelSizeB}B 显存</th>
                <th className="py-2.5 px-3 font-semibold text-right">Decode 加速</th>
                <th className="py-2.5 px-3 font-semibold text-center">{gpu.name} 部署</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100 dark:divide-slate-800/80 tabular-nums">
              {allResults.map((r) => {
                const isSel = r.scheme.id === selectedScheme;
                return (
                  <tr
                    key={r.scheme.id}
                    onClick={() => setSelectedScheme(r.scheme.id)}
                    className={`cursor-pointer transition-colors ${
                      isSel
                        ? 'bg-indigo-50/70 dark:bg-indigo-950/40'
                        : 'bg-white dark:bg-slate-900/50 hover:bg-stone-50 dark:hover:bg-slate-800/40'
                    }`}
                  >
                    <td className="py-2 px-3 font-medium text-zinc-900 dark:text-slate-100">
                      <div className="flex items-center gap-1.5">
                        {isSel && (
                          <span className="w-1.5 h-1.5 rounded-full bg-indigo-600 dark:bg-cyan-400" />
                        )}
                        <span>{r.scheme.name}</span>
                      </div>
                    </td>
                    <td className="py-2 px-3 text-right font-mono text-zinc-600 dark:text-slate-300">
                      {r.effectiveWeightBits.toFixed(2)} b
                    </td>
                    <td
                      className={`py-2 px-3 text-right font-mono font-semibold ${
                        r.sqnrDb >= 25
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : r.sqnrDb >= 17
                            ? 'text-amber-600 dark:text-amber-400'
                            : 'text-rose-600 dark:text-rose-400'
                      }`}
                    >
                      {r.sqnrDb.toFixed(1)} dB
                    </td>
                    <td className="py-2 px-3 text-right font-mono text-zinc-600 dark:text-slate-300">
                      {r.maxAbsErr.toFixed(3)}
                    </td>
                    <td className="py-2 px-3 text-right font-mono text-zinc-700 dark:text-slate-200">
                      {r.weightVramGB.toFixed(1)} GB
                    </td>
                    <td className="py-2 px-3 text-right font-mono text-indigo-600 dark:text-indigo-400 font-semibold">
                      {r.decodeSpeedupVsBf16.toFixed(2)}×
                    </td>
                    <td className="py-2 px-3 text-center">
                      {r.fitsVram === 'oom' ? (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-rose-100 dark:bg-rose-950 text-rose-700 dark:text-rose-300">
                          <AlertTriangle className="w-3 h-3" /> OOM
                        </span>
                      ) : r.fitsVram === 'tight' ? (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-amber-100 dark:bg-amber-950 text-amber-700 dark:text-amber-300">
                          <Gauge className="w-3 h-3" /> 紧凑
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-emerald-100 dark:bg-emerald-950 text-emerald-700 dark:text-emerald-300">
                          <CheckCircle2 className="w-3 h-3" /> 充裕
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Hands-on Experiment Suggestions */}
        <div className="rounded-xl border border-amber-200/70 dark:border-amber-900/60 bg-amber-50/50 dark:bg-amber-950/30 p-3.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-800 dark:text-amber-300 mb-1.5">
            <Lightbulb className="w-3.5 h-3.5" />
            动手实验建议
          </div>
          <ul className="text-xs text-amber-950/80 dark:text-slate-300 space-y-1 list-disc list-inside leading-relaxed">
            <li>
              <strong>复现 SmoothQuant 论文核心现象：</strong>
              保持「激活异常值开启」，先点 <code className="font-mono">INT8 朴素</code> 观察 SQNR 暴跌，再切换 <code className="font-mono">SmoothQuant</code> 并缓慢拖动 <code className="font-mono">α</code> 从 <code className="font-mono">0.0 → 0.5 → 1.0</code>，感受为何 <code className="font-mono">α ≈ 0.5</code> 是最优平衡点！
            </li>
            <li>
              <strong>对比 FP8 (E4M3) 与 INT8 的天然差异：</strong>
              注意在异常值开启时，无需任何平滑的 <code className="font-mono">FP8 (E4M3)</code> SQNR 远高于朴素 INT8——这是因为浮点数的指数位天然覆盖了对数级动态范围。
            </li>
            <li>
              <strong>RTX PRO 6000 96GB 部署实战：</strong>
              将模型设为 <code className="font-mono">70B</code>，切换对比 <code className="font-mono">BF16 (140GB OOM)</code> vs <code className="font-mono">FP8 (70GB 充裕)</code> vs <code className="font-mono">NVFP4 (39.4GB + 3.27× Decode 加速)</code>，并尝试把 W4A16 Group Size 从 <code className="font-mono">Ch</code> 细化到 <code className="font-mono">32</code> 观察精度提升与位宽开销。
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
