import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gauge,
  HardDrive,
  Lightbulb,
  Zap,
} from 'lucide-react';

type PrecisionKey = 'bf16' | 'fp8' | 'int4';
type HardwareId = 'rtx-pro-6000' | 'h100-sxm' | 'a100-80g' | 'colab-t4' | 'm4-max';
type ModelId = 'llama3-8b' | 'llama3-70b' | 'deepseek-v3' | 'custom';

interface HardwareSpec {
  id: HardwareId;
  name: string;
  shortName: string;
  tag: string;
  vramGB: number;
  bandwidthGBs: number;
  tflops: Record<PrecisionKey, number>;
  archNote: string;
}

interface ModelSpec {
  id: ModelId;
  name: string;
  shortName: string;
  totalParamsB: number;
  activeParamsB: number;
  layers: number;
  hiddenDim: number;
  nQ: number;
  nKv: number;
  headDim: number;
  isMla: boolean;
  mlaDim: number;
  note: string;
}

const HARDWARE_PRESETS: HardwareSpec[] = [
  {
    id: 'rtx-pro-6000',
    name: 'NVIDIA RTX PRO 6000 (96GB GDDR7)',
    shortName: 'RTX PRO 6000',
    tag: 'Blackwell · 96GB',
    vramGB: 96,
    bandwidthGBs: 1800,
    tflops: { bf16: 500, fp8: 1000, int4: 2000 },
    archNote: 'SM120 原生支持 FP8/FP4 Tensor Core，96GB 大显存可单卡跑 70B FP8/INT4',
  },
  {
    id: 'h100-sxm',
    name: 'NVIDIA H100 SXM (80GB HBM3)',
    shortName: 'H100 SXM',
    tag: 'Hopper · 80GB',
    vramGB: 80,
    bandwidthGBs: 3350,
    tflops: { bf16: 989, fp8: 1979, int4: 989 },
    archNote: '3.35 TB/s HBM3 带宽 + 原生 FP8；INT4 (W4A16) 反量化回 BF16 执行',
  },
  {
    id: 'a100-80g',
    name: 'NVIDIA A100 80GB SXM (HBM2e)',
    shortName: 'A100 80GB',
    tag: 'Ampere · 80GB',
    vramGB: 80,
    bandwidthGBs: 2000,
    tflops: { bf16: 312, fp8: 312, int4: 312 },
    archNote: '无原生 FP8/FP4 Tensor Core，低比特主要靠压缩显存带宽提速 Decode',
  },
  {
    id: 'colab-t4',
    name: 'Google Colab T4 (16GB GDDR6)',
    shortName: 'Colab T4',
    tag: 'Turing · 16GB',
    vramGB: 16,
    bandwidthGBs: 320,
    tflops: { bf16: 65, fp8: 65, int4: 65 },
    archNote: '经典免费学习卡，16GB 显存需配合 INT4 量化运行 7B–8B 模型',
  },
  {
    id: 'm4-max',
    name: 'Apple M4 Max (128GB 统一内存)',
    shortName: 'Apple M4 Max',
    tag: 'Unified · 128GB',
    vramGB: 128,
    bandwidthGBs: 546,
    tflops: { bf16: 54, fp8: 54, int4: 54 },
    archNote: '546 GB/s 统一内存容量巨大，擅长本地离线 Decode，Prefill 易算力受限',
  },
];

const MODEL_PRESETS: ModelSpec[] = [
  {
    id: 'llama3-8b',
    name: 'Qwen3 / Llama-3 8B (Dense · GQA)',
    shortName: '8B Dense',
    totalParamsB: 8,
    activeParamsB: 8,
    layers: 32,
    hiddenDim: 4096,
    nQ: 32,
    nKv: 8,
    headDim: 128,
    isMla: false,
    mlaDim: 0,
    note: '32 层 GQA (32Q:8KV)，BF16 KV Cache 128 KB/tok',
  },
  {
    id: 'llama3-70b',
    name: 'Llama-3 70B (Dense · GQA)',
    shortName: '70B Dense',
    totalParamsB: 70.6,
    activeParamsB: 70.6,
    layers: 80,
    hiddenDim: 8192,
    nQ: 64,
    nKv: 8,
    headDim: 128,
    isMla: false,
    mlaDim: 0,
    note: '80 层 GQA (64Q:8KV)，BF16 KV Cache 320 KB/tok',
  },
  {
    id: 'deepseek-v3',
    name: 'DeepSeek-V3 (671B / 37B MoE · MLA)',
    shortName: 'DeepSeek-V3',
    totalParamsB: 671,
    activeParamsB: 37,
    layers: 61,
    hiddenDim: 7168,
    nQ: 128,
    nKv: 128,
    headDim: 128,
    isMla: true,
    mlaDim: 576,
    note: '256 专家路由激活 37B，MLA 压缩 KV 至 ~68.6 KB/tok (BF16)',
  },
  {
    id: 'custom',
    name: 'Custom 自定义参数模型',
    shortName: 'Custom',
    totalParamsB: 32,
    activeParamsB: 32,
    layers: 64,
    hiddenDim: 5120,
    nQ: 40,
    nKv: 8,
    headDim: 128,
    isMla: false,
    mlaDim: 0,
    note: '拖动下方 Total / Active 参数量滑块自由构造 Dense 或 MoE 模型',
  },
];

const PRECISION_META: Record<
  PrecisionKey,
  { label: string; weightBytes: number; kvBytes: number; desc: string }
> = {
  bf16: {
    label: 'BF16',
    weightBytes: 2,
    kvBytes: 2,
    desc: '权重 2B · KV 2B',
  },
  fp8: {
    label: 'FP8',
    weightBytes: 1,
    kvBytes: 1,
    desc: '权重 1B · KV 1B',
  },
  int4: {
    label: 'INT4',
    weightBytes: 0.55,
    kvBytes: 2,
    desc: '权重 ~0.55B (含缩放) · KV 2B',
  },
};

function formatLatencyMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  if (ms >= 10) return `${ms.toFixed(1)} ms`;
  return `${ms.toFixed(2)} ms`;
}

function formatNumber(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(2)}k`;
  if (n >= 100) return n.toFixed(0);
  if (n >= 10) return n.toFixed(1);
  return n.toFixed(2);
}

export function RooflineEstimator() {
  const [hwId, setHwId] = useState<HardwareId>('rtx-pro-6000');
  const [modelId, setModelId] = useState<ModelId>('llama3-8b');
  const [precision, setPrecision] = useState<PrecisionKey>('bf16');
  const [batchSize, setBatchSize] = useState<number>(1);
  const [promptLen, setPromptLen] = useState<number>(2048);
  const [contextLen, setContextLen] = useState<number>(4096);
  const [totalParamsB, setTotalParamsB] = useState<number>(8);
  const [activeParamsB, setActiveParamsB] = useState<number>(8);

  const hw = useMemo(
    () => HARDWARE_PRESETS.find((h) => h.id === hwId) ?? HARDWARE_PRESETS[0],
    [hwId],
  );

  const modelPreset = useMemo(
    () => MODEL_PRESETS.find((m) => m.id === modelId) ?? MODEL_PRESETS[0],
    [modelId],
  );

  const handleSelectModel = (id: ModelId) => {
    setModelId(id);
    const m = MODEL_PRESETS.find((item) => item.id === id);
    if (m) {
      setTotalParamsB(m.totalParamsB);
      setActiveParamsB(m.activeParamsB);
    }
  };

  const handleTotalChange = (val: number) => {
    setModelId('custom');
    setTotalParamsB(val);
    if (activeParamsB > val) {
      setActiveParamsB(val);
    }
  };

  const handleActiveChange = (val: number) => {
    setModelId('custom');
    setActiveParamsB(val);
    if (totalParamsB < val) {
      setTotalParamsB(val);
    }
  };

  const metrics = useMemo(() => {
    const pMeta = PRECISION_META[precision];
    const peakTflops = hw.tflops[precision];
    const bwTBps = hw.bandwidthGBs / 1000;
    const ridgePoint = peakTflops / bwTBps; // FLOPs / Byte

    // Derive architecture dims (exact for named presets, scaled heuristic for custom)
    const isCustom = modelId === 'custom';
    const layers = isCustom
      ? Math.max(16, Math.round(16 * Math.pow(activeParamsB, 0.36)))
      : modelPreset.layers;
    const hiddenDim = isCustom
      ? Math.round((Math.pow(activeParamsB * 1e9 / (12 * layers), 0.5)) / 128) * 128
      : modelPreset.hiddenDim;
    const attnDim = isCustom ? hiddenDim : modelPreset.nQ * modelPreset.headDim;

    const kvBytesPerTok = isCustom
      ? 2 * layers * Math.max(512, Math.round(hiddenDim * 0.25)) * pMeta.kvBytes
      : modelPreset.isMla
        ? layers * modelPreset.mlaDim * pMeta.kvBytes
        : 2 * layers * modelPreset.nKv * modelPreset.headDim * pMeta.kvBytes;

    // 1. VRAM Breakdown (GB, using 10^9 GB to match GPU marketing & bandwidth units)
    const weightsGB = totalParamsB * pMeta.weightBytes;
    const kvCacheGB = (batchSize * contextLen * kvBytesPerTok) / 1e9;
    // FlashAttention avoids O(S^2) activation explosion: peak ~ B * S_prefill * hidden * 10 bytes
    const activationsGB =
      (batchSize * Math.max(promptLen, 256) * hiddenDim * 10) / 1e9;
    const runtimeOverheadGB = Math.min(2.0, hw.vramGB * 0.03 + 0.6);
    const totalVramGB = weightsGB + kvCacheGB + activationsGB + runtimeOverheadGB;
    const isOom = totalVramGB > hw.vramGB;

    // 2. Prefill Roofline Calculation (processing B * S_prefill tokens)
    const prefillTokens = batchSize * promptLen;
    // Linear FLOPs = 2 * P_act * tokens; Causal Attention FLOPs = 2 * B * L * attnDim * S^2
    const prefillLinearFlops = 2 * activeParamsB * 1e9 * prefillTokens;
    const prefillAttnFlops =
      2 * batchSize * layers * attnDim * promptLen * promptLen;
    const prefillTotalFlops = prefillLinearFlops + prefillAttnFlops;

    // MoE effective weights touched across prefillTokens (coupon-collector saturation)
    const isMoe = totalParamsB > activeParamsB * 1.05;
    const activeRatio = Math.min(1, activeParamsB / Math.max(totalParamsB, 0.1));
    const prefillEffectiveParamsB = isMoe
      ? activeParamsB +
        (totalParamsB - activeParamsB) *
          (1 - Math.pow(1 - activeRatio, Math.min(prefillTokens, 2048)))
      : totalParamsB;

    const prefillWeightBytes = prefillEffectiveParamsB * 1e9 * pMeta.weightBytes;
    const prefillKvWriteBytes = prefillTokens * kvBytesPerTok;
    // Intermediate layer activations streamed through HBM (LayerNorm / residual / MLP I/O)
    const prefillActBytes = prefillTokens * layers * hiddenDim * 4;
    const prefillTotalBytes =
      prefillWeightBytes + prefillKvWriteBytes + prefillActBytes;

    const prefillIntensity = prefillTotalFlops / Math.max(prefillTotalBytes, 1);
    const prefillAttainableTflops = Math.min(
      peakTflops,
      prefillIntensity * bwTBps,
    );
    const prefillComputeBound = prefillIntensity >= ridgePoint;
    const ttftMs =
      (prefillTotalFlops / (prefillAttainableTflops * 1e12)) * 1000;

    // 3. Decode Roofline Calculation (1 new token per sequence in batch B at contextLen)
    const decodeLinearFlops = 2 * activeParamsB * 1e9 * batchSize;
    const decodeAttnFlops = 4 * batchSize * layers * attnDim * contextLen;
    const decodeTotalFlops = decodeLinearFlops + decodeAttnFlops;

    const decodeEffectiveParamsB = isMoe
      ? activeParamsB +
        (totalParamsB - activeParamsB) *
          (1 - Math.pow(1 - activeRatio, Math.max(0, batchSize - 1)))
      : totalParamsB;

    const decodeWeightBytes = decodeEffectiveParamsB * 1e9 * pMeta.weightBytes;
    const decodeKvReadBytes = batchSize * contextLen * kvBytesPerTok;
    const decodeTotalBytes = decodeWeightBytes + decodeKvReadBytes;

    const decodeIntensity = decodeTotalFlops / Math.max(decodeTotalBytes, 1);
    const decodeAttainableTflops = Math.min(
      peakTflops,
      decodeIntensity * bwTBps,
    );
    const decodeComputeBound = decodeIntensity >= ridgePoint;
    const tpotMs =
      (decodeTotalFlops / (decodeAttainableTflops * 1e12)) * 1000;
    const systemTokPerSec = batchSize / (tpotMs / 1000);
    const userTokPerSec = 1000 / tpotMs;

    return {
      peakTflops,
      bwTBps,
      ridgePoint,
      kvKBPerTok: kvBytesPerTok / 1024,
      weightsGB,
      kvCacheGB,
      activationsGB,
      runtimeOverheadGB,
      totalVramGB,
      isOom,
      isMoe,
      prefillIntensity,
      prefillAttainableTflops,
      prefillComputeBound,
      ttftMs,
      decodeIntensity,
      decodeAttainableTflops,
      decodeComputeBound,
      tpotMs,
      systemTokPerSec,
      userTokPerSec,
      decodeWeightRatio: decodeWeightBytes / Math.max(decodeTotalBytes, 1),
    };
  }, [
    hw,
    modelId,
    modelPreset,
    precision,
    batchSize,
    promptLen,
    contextLen,
    totalParamsB,
    activeParamsB,
  ]);

  // SVG Log-Log Roofline Coordinate Helpers
  const svgW = 640;
  const svgH = 310;
  const padL = 58;
  const padR = 24;
  const padT = 24;
  const padB = 44;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const minX = 0.5;
  const maxX = 4096;
  const minY = 0.5;
  const maxY = 4096;

  const xScale = (val: number) => {
    const clamped = Math.max(minX, Math.min(maxX, val));
    const t =
      (Math.log10(clamped) - Math.log10(minX)) /
      (Math.log10(maxX) - Math.log10(minX));
    return padL + t * plotW;
  };

  const yScale = (val: number) => {
    const clamped = Math.max(minY, Math.min(maxY, val));
    const t =
      (Math.log10(clamped) - Math.log10(minY)) /
      (Math.log10(maxY) - Math.log10(minY));
    return padT + (1 - t) * plotH;
  };

  const ridgeX = xScale(metrics.ridgePoint);
  const peakY = yScale(metrics.peakTflops);

  // Slope start point where line y = x * bwTBps enters plot box
  const slopeStartXVal = Math.max(minX, minY / metrics.bwTBps);
  const slopeStartYVal = slopeStartXVal * metrics.bwTBps;
  const pSlopeStart = { x: xScale(slopeStartXVal), y: yScale(slopeStartYVal) };
  const pRidge = { x: ridgeX, y: peakY };
  const pRoofEnd = { x: xScale(maxX), y: peakY };

  const prefillPt = {
    x: xScale(metrics.prefillIntensity),
    y: yScale(metrics.prefillAttainableTflops),
  };
  const decodePt = {
    x: xScale(metrics.decodeIntensity),
    y: yScale(metrics.decodeAttainableTflops),
  };

  const xTicks = [1, 4, 16, 64, 256, 1024, 4096];
  const yTicks = [1, 10, 100, 1000];

  const vramBarMax = Math.max(hw.vramGB * 1.15, metrics.totalVramGB * 1.05);
  const pct = (gb: number) => `${Math.min(100, (gb / vramBarMax) * 100).toFixed(2)}%`;
  const capPct = `${Math.min(100, (hw.vramGB / vramBarMax) * 100).toFixed(2)}%`;

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-lg bg-indigo-50 dark:bg-indigo-950/70 text-indigo-700 dark:text-indigo-300 border border-indigo-200/70 dark:border-indigo-800/60">
            <Gauge className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-zinc-900 dark:text-slate-100 leading-tight">
              Roofline 模型与 LLM 量化执行估算器
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400 mt-0.5">
              实时定位硬件拐点（Ridge Point）、Prefill/Decode 瓶颈与单卡显存占用
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 tabular-nums">
          <Cpu className="w-3.5 h-3.5" />
          拐点 {metrics.ridgePoint.toFixed(0)} FLOPs/Byte
        </span>
      </div>

      {/* Challenge Prompt */}
      <div className="mx-5 mt-4 px-3.5 py-2.5 rounded-xl bg-amber-50/80 dark:bg-amber-950/30 border border-amber-200/80 dark:border-amber-800/50 flex items-start gap-2.5 text-xs text-amber-900 dark:text-amber-200">
        <Lightbulb className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div>
          <span className="font-semibold">动手试一试：</span>
          把 <span className="font-mono font-semibold">Batch Size</span> 从 1 拉到 64，观察
          <span className="font-semibold text-rose-700 dark:text-rose-300"> Decode 点</span>
          如何沿斜坡向 Roofline 拐点右移；再切到{' '}
          <span className="font-mono font-semibold">RTX PRO 6000 (96GB)</span> +{' '}
          <span className="font-mono font-semibold">Llama-3 70B</span>，对比 BF16 (OOM) 与 FP8/INT4 单卡落地差异！
        </div>
      </div>

      <div className="p-5 space-y-5">
        {/* Hardware & Model Presets */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-7 space-y-2">
            <div className="text-xs font-medium text-zinc-600 dark:text-slate-400">
              目标硬件预设 (GPU / 芯片)
            </div>
            <div className="flex flex-wrap gap-1.5">
              {HARDWARE_PRESETS.map((item) => {
                const active = item.id === hwId;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setHwId(item.id)}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors text-left ${
                      active
                        ? 'bg-indigo-600 text-white border-indigo-600 shadow-sm'
                        : 'bg-zinc-50 dark:bg-slate-800/70 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700 hover:border-indigo-400 dark:hover:border-indigo-500'
                    }`}
                  >
                    <div>{item.shortName}</div>
                    <div
                      className={`text-[10px] ${
                        active ? 'text-indigo-100' : 'text-zinc-500 dark:text-slate-400'
                      }`}
                    >
                      {item.tag}
                    </div>
                  </button>
                );
              })}
            </div>
            <p className="text-[11px] text-zinc-500 dark:text-slate-400">
              {hw.name} · 带宽{' '}
              <span className="font-mono tabular-nums text-zinc-700 dark:text-slate-200">
                {(hw.bandwidthGBs / 1000).toFixed(2)} TB/s
              </span>{' '}
              · 当前精度算力{' '}
              <span className="font-mono tabular-nums text-zinc-700 dark:text-slate-200">
                {metrics.peakTflops} TFLOPS
              </span>{' '}
              — {hw.archNote}
            </p>
          </div>

          <div className="lg:col-span-5 space-y-2">
            <div className="text-xs font-medium text-zinc-600 dark:text-slate-400">
              模型架构与量化精度
            </div>
            <div className="flex flex-wrap gap-1.5">
              {MODEL_PRESETS.map((m) => {
                const active = m.id === modelId;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => handleSelectModel(m.id)}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                      active
                        ? 'bg-teal-700 dark:bg-teal-600 text-white border-teal-700 dark:border-teal-600'
                        : 'bg-zinc-50 dark:bg-slate-800/70 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700 hover:border-teal-500'
                    }`}
                  >
                    {m.shortName}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-1.5 pt-1">
              {(['bf16', 'fp8', 'int4'] as PrecisionKey[]).map((pk) => {
                const active = precision === pk;
                return (
                  <button
                    key={pk}
                    type="button"
                    onClick={() => setPrecision(pk)}
                    className={`flex-1 py-1.5 px-2 rounded-lg text-xs font-medium border transition-colors ${
                      active
                        ? 'bg-zinc-900 dark:bg-slate-100 text-white dark:text-slate-900 border-zinc-900 dark:border-slate-100'
                        : 'bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700 hover:bg-zinc-50 dark:hover:bg-slate-700'
                    }`}
                  >
                    {PRECISION_META[pk].label}
                  </button>
                );
              })}
            </div>
            <p className="text-[11px] text-zinc-500 dark:text-slate-400">
              {modelPreset.note} · {PRECISION_META[precision].desc}
            </p>
          </div>
        </div>

        {/* Sliders Panel */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 p-3.5 rounded-xl bg-zinc-50/90 dark:bg-slate-950/60 border border-zinc-200/80 dark:border-slate-800">
          <label className="space-y-1.5 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Batch Size</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {batchSize}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={128}
              step={1}
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              className="w-full accent-indigo-600 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-zinc-400 tabular-nums">
              <span>1</span>
              <span>32</span>
              <span>64</span>
              <span>128</span>
            </div>
          </label>

          <label className="space-y-1.5 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Prefill Prompt</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {promptLen.toLocaleString()}
              </span>
            </div>
            <input
              type="range"
              min={128}
              max={32768}
              step={128}
              value={promptLen}
              onChange={(e) => setPromptLen(Number(e.target.value))}
              className="w-full accent-indigo-600 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-zinc-400 tabular-nums">
              <span>128</span>
              <span>8K</span>
              <span>32K</span>
            </div>
          </label>

          <label className="space-y-1.5 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Decode Context</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {contextLen.toLocaleString()}
              </span>
            </div>
            <input
              type="range"
              min={256}
              max={65536}
              step={256}
              value={contextLen}
              onChange={(e) => setContextLen(Number(e.target.value))}
              className="w-full accent-teal-600 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-zinc-400 tabular-nums">
              <span>256</span>
              <span>16K</span>
              <span>64K</span>
            </div>
          </label>

          <label className="space-y-1.5 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Total Params</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {totalParamsB}B
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={671}
              step={1}
              value={totalParamsB}
              onChange={(e) => handleTotalChange(Number(e.target.value))}
              className="w-full accent-zinc-700 dark:accent-slate-300 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-zinc-400 tabular-nums">
              <span>1B</span>
              <span>70B</span>
              <span>671B</span>
            </div>
          </label>

          <label className="space-y-1.5 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Active Params</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {activeParamsB}B
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={Math.max(1, Math.round(totalParamsB))}
              step={1}
              value={Math.min(activeParamsB, totalParamsB)}
              onChange={(e) => handleActiveChange(Number(e.target.value))}
              className="w-full accent-zinc-700 dark:accent-slate-300 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-zinc-400 tabular-nums">
              <span>1B</span>
              <span>{metrics.isMoe ? 'MoE 稀疏' : 'Dense 稠密'}</span>
              <span>{totalParamsB}B</span>
            </div>
          </label>
        </div>

        {/* Main Roofline SVG + KPI Cards */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
          {/* SVG Log-Log Roofline Chart */}
          <div className="lg:col-span-8 rounded-xl border border-zinc-200 dark:border-slate-800 bg-[#FAF9F6] dark:bg-slate-950 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2 px-1">
              <span className="text-xs font-semibold text-zinc-800 dark:text-slate-200">
                Log-Log Roofline 性能包络图 ({hw.shortName} · {PRECISION_META[precision].label})
              </span>
              <div className="flex items-center gap-3 text-[11px]">
                <span className="inline-flex items-center gap-1.5 text-indigo-700 dark:text-indigo-300 font-medium">
                  <span className="w-2.5 h-2.5 rounded-full bg-indigo-600 dark:bg-indigo-400 inline-block" />
                  Prefill ({metrics.prefillComputeBound ? 'Compute-Bound' : 'Memory-Bound'})
                </span>
                <span className="inline-flex items-center gap-1.5 text-rose-700 dark:text-rose-300 font-medium">
                  <span className="w-2.5 h-2.5 rounded-full bg-rose-600 dark:bg-rose-400 inline-block" />
                  Decode ({metrics.decodeComputeBound ? 'Compute-Bound' : 'Memory-Bound'})
                </span>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="Log-Log Roofline Chart"
            >
              {/* Shaded Memory-Bound vs Compute-Bound Zones */}
              <rect
                x={padL}
                y={padT}
                width={Math.max(0, ridgeX - padL)}
                height={plotH}
                className="fill-amber-500/[0.06] dark:fill-amber-400/[0.06]"
              />
              <rect
                x={ridgeX}
                y={padT}
                width={Math.max(0, padL + plotW - ridgeX)}
                height={plotH}
                className="fill-indigo-500/[0.06] dark:fill-indigo-400/[0.07]"
              />

              {/* Gridlines */}
              {xTicks.map((tick) => {
                const x = xScale(tick);
                return (
                  <g key={`xt-${tick}`}>
                    <line
                      x1={x}
                      y1={padT}
                      x2={x}
                      y2={padT + plotH}
                      className="stroke-zinc-200 dark:stroke-slate-800"
                      strokeWidth={1}
                    />
                    <text
                      x={x}
                      y={padT + plotH + 16}
                      textAnchor="middle"
                      className="fill-zinc-500 dark:fill-slate-400 text-[10px] font-mono"
                    >
                      {tick}
                    </text>
                  </g>
                );
              })}

              {yTicks.map((tick) => {
                const y = yScale(tick);
                return (
                  <g key={`yt-${tick}`}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={padL + plotW}
                      y2={y}
                      className="stroke-zinc-200 dark:stroke-slate-800"
                      strokeWidth={1}
                    />
                    <text
                      x={padL - 8}
                      y={y + 3}
                      textAnchor="end"
                      className="fill-zinc-500 dark:fill-slate-400 text-[10px] font-mono"
                    >
                      {tick}
                    </text>
                  </g>
                );
              })}

              {/* Axes */}
              <line
                x1={padL}
                y1={padT + plotH}
                x2={padL + plotW}
                y2={padT + plotH}
                className="stroke-zinc-400 dark:stroke-slate-600"
                strokeWidth={1.2}
              />
              <line
                x1={padL}
                y1={padT}
                x2={padL}
                y2={padT + plotH}
                className="stroke-zinc-400 dark:stroke-slate-600"
                strokeWidth={1.2}
              />

              {/* Axis Labels */}
              <text
                x={padL + plotW / 2}
                y={svgH - 8}
                textAnchor="middle"
                className="fill-zinc-600 dark:fill-slate-400 text-[11px] font-medium"
              >
                算术强度 Arithmetic Intensity (FLOPs / Byte, Log Scale)
              </text>
              <text
                x={16}
                y={padT + plotH / 2}
                textAnchor="middle"
                transform={`rotate(-90 16 ${padT + plotH / 2})`}
                className="fill-zinc-600 dark:fill-slate-400 text-[11px] font-medium"
              >
                可达算力 TFLOPS (Log)
              </text>

              {/* Zone Watermarks */}
              <text
                x={padL + 10}
                y={padT + 16}
                className="fill-amber-700/80 dark:fill-amber-300/70 text-[10px] font-semibold"
              >
                Memory-Bound (访存带宽受限)
              </text>
              <text
                x={padL + plotW - 10}
                y={padT + 16}
                textAnchor="end"
                className="fill-indigo-700/80 dark:fill-indigo-300/70 text-[10px] font-semibold"
              >
                Compute-Bound (计算算力受限)
              </text>

              {/* Vertical Ridge Line */}
              <line
                x1={ridgeX}
                y1={padT}
                x2={ridgeX}
                y2={padT + plotH}
                className="stroke-zinc-400 dark:stroke-slate-500"
                strokeDasharray="4 4"
                strokeWidth={1.2}
              />

              {/* Roofline Curve */}
              <polyline
                points={`${pSlopeStart.x},${pSlopeStart.y} ${pRidge.x},${pRidge.y} ${pRoofEnd.x},${pRoofEnd.y}`}
                fill="none"
                className="stroke-zinc-900 dark:stroke-cyan-300"
                strokeWidth={2.6}
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {/* Ridge Point Marker */}
              <circle
                cx={pRidge.x}
                cy={pRidge.y}
                r={4.5}
                className="fill-white dark:fill-slate-950 stroke-zinc-900 dark:stroke-cyan-300"
                strokeWidth={2}
              />
              <text
                x={Math.min(pRidge.x + 8, padL + plotW - 135)}
                y={Math.max(padT + 30, pRidge.y - 8)}
                className="fill-zinc-800 dark:fill-cyan-200 text-[10px] font-mono font-semibold"
              >
                Ridge I*={metrics.ridgePoint.toFixed(0)} · {metrics.peakTflops} TF
              </text>

              {/* Decode Drop Lines & Point */}
              <line
                x1={decodePt.x}
                y1={decodePt.y}
                x2={decodePt.x}
                y2={padT + plotH}
                className="stroke-rose-500/50"
                strokeDasharray="3 3"
              />
              <circle
                cx={decodePt.x}
                cy={decodePt.y}
                r={11}
                className="fill-rose-500/20"
              />
              <circle
                cx={decodePt.x}
                cy={decodePt.y}
                r={6}
                className="fill-rose-600 dark:fill-rose-400 stroke-white dark:stroke-slate-950"
                strokeWidth={2}
              />
              <g
                transform={`translate(${
                  decodePt.x > padL + plotW - 150 ? decodePt.x - 142 : decodePt.x + 12
                }, ${Math.min(padT + plotH - 28, Math.max(padT + 26, decodePt.y + 4))})`}
              >
                <rect
                  x={0}
                  y={-13}
                  width={132}
                  height={28}
                  rx={5}
                  className="fill-white/95 dark:fill-slate-900/95 stroke-rose-300 dark:stroke-rose-700"
                />
                <text
                  x={6}
                  y={-1}
                  className="fill-rose-700 dark:fill-rose-300 text-[10px] font-semibold"
                >
                  Decode · I={formatNumber(metrics.decodeIntensity)}
                </text>
                <text
                  x={6}
                  y={11}
                  className="fill-zinc-600 dark:fill-slate-400 text-[9.5px] font-mono"
                >
                  {formatNumber(metrics.decodeAttainableTflops)} TFLOPS
                </text>
              </g>

              {/* Prefill Drop Lines & Point */}
              <line
                x1={prefillPt.x}
                y1={prefillPt.y}
                x2={prefillPt.x}
                y2={padT + plotH}
                className="stroke-indigo-500/50"
                strokeDasharray="3 3"
              />
              <circle
                cx={prefillPt.x}
                cy={prefillPt.y}
                r={11}
                className="fill-indigo-500/20"
              />
              <circle
                cx={prefillPt.x}
                cy={prefillPt.y}
                r={6}
                className="fill-indigo-600 dark:fill-indigo-400 stroke-white dark:stroke-slate-950"
                strokeWidth={2}
              />
              <g
                transform={`translate(${
                  prefillPt.x > padL + plotW - 150
                    ? prefillPt.x - 142
                    : prefillPt.x + 12
                }, ${prefillPt.y > padT + 50 ? prefillPt.y - 24 : prefillPt.y + 18})`}
              >
                <rect
                  x={0}
                  y={-13}
                  width={132}
                  height={28}
                  rx={5}
                  className="fill-white/95 dark:fill-slate-900/95 stroke-indigo-300 dark:stroke-indigo-700"
                />
                <text
                  x={6}
                  y={-1}
                  className="fill-indigo-700 dark:fill-indigo-300 text-[10px] font-semibold"
                >
                  Prefill · I={formatNumber(metrics.prefillIntensity)}
                </text>
                <text
                  x={6}
                  y={11}
                  className="fill-zinc-600 dark:fill-slate-400 text-[9.5px] font-mono"
                >
                  {formatNumber(metrics.prefillAttainableTflops)} TFLOPS
                </text>
              </g>
            </svg>
          </div>

          {/* Right KPI Stack */}
          <div className="lg:col-span-4 flex flex-col justify-between gap-3">
            <div className="p-3.5 rounded-xl border border-indigo-200/80 dark:border-indigo-900/60 bg-indigo-50/50 dark:bg-indigo-950/30">
              <div className="flex items-center justify-between text-xs text-indigo-800 dark:text-indigo-300">
                <span className="font-medium">TTFT (首 Token 延迟)</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-100 dark:bg-indigo-900/70 font-semibold">
                  {metrics.prefillComputeBound ? '算力受限' : '带宽受限'}
                </span>
              </div>
              <div className="mt-1.5 text-2xl font-bold font-mono text-zinc-900 dark:text-slate-50 tabular-nums">
                {formatLatencyMs(metrics.ttftMs)}
              </div>
              <div className="mt-1 text-[11px] text-zinc-600 dark:text-slate-400 tabular-nums">
                Prefill 强度 {formatNumber(metrics.prefillIntensity)} FLOPs/B ·{' '}
                {((metrics.prefillAttainableTflops / metrics.peakTflops) * 100).toFixed(0)}% 峰值算力
              </div>
            </div>

            <div className="p-3.5 rounded-xl border border-rose-200/80 dark:border-rose-900/60 bg-rose-50/50 dark:bg-rose-950/30">
              <div className="flex items-center justify-between text-xs text-rose-800 dark:text-rose-300">
                <span className="font-medium">TPOT (每 Token 生成延迟)</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-rose-100 dark:bg-rose-900/70 font-semibold">
                  {metrics.decodeComputeBound ? '算力受限' : '访存受限'}
                </span>
              </div>
              <div className="mt-1.5 text-2xl font-bold font-mono text-zinc-900 dark:text-slate-50 tabular-nums">
                {formatLatencyMs(metrics.tpotMs)}
              </div>
              <div className="mt-1 text-[11px] text-zinc-600 dark:text-slate-400 tabular-nums">
                单路流速 {metrics.userTokPerSec.toFixed(1)} tok/s · 权重读占比{' '}
                {(metrics.decodeWeightRatio * 100).toFixed(0)}%
              </div>
            </div>

            <div className="p-3.5 rounded-xl border border-teal-200/80 dark:border-teal-900/60 bg-teal-50/50 dark:bg-teal-950/30">
              <div className="flex items-center justify-between text-xs text-teal-800 dark:text-teal-300">
                <span className="font-medium inline-flex items-center gap-1">
                  <Zap className="w-3.5 h-3.5" />
                  系统总吞吐 (Decode)
                </span>
                <span className="text-[10px] font-mono tabular-nums">
                  Batch={batchSize}
                </span>
              </div>
              <div className="mt-1.5 text-2xl font-bold font-mono text-zinc-900 dark:text-slate-50 tabular-nums">
                {metrics.systemTokPerSec >= 1000
                  ? `${(metrics.systemTokPerSec / 1000).toFixed(2)}k`
                  : metrics.systemTokPerSec.toFixed(1)}{' '}
                <span className="text-sm font-normal text-zinc-500 dark:text-slate-400">
                  tok/s
                </span>
              </div>
              <div className="mt-1 text-[11px] text-zinc-600 dark:text-slate-400 tabular-nums">
                KV 大小 {metrics.kvKBPerTok.toFixed(1)} KB/tok · Roofline 理论上限
              </div>
            </div>
          </div>
        </div>

        {/* VRAM Breakdown Bar */}
        <div className="p-4 rounded-xl border border-zinc-200 dark:border-slate-800 bg-zinc-50/60 dark:bg-slate-950/60 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-zinc-800 dark:text-slate-200">
              <HardDrive className="w-4 h-4 text-zinc-500 dark:text-slate-400" />
              单卡显存占用拆解 (VRAM Budget)
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-mono tabular-nums text-zinc-700 dark:text-slate-300">
                需求{' '}
                <strong
                  className={
                    metrics.isOom
                      ? 'text-rose-600 dark:text-rose-400'
                      : 'text-emerald-700 dark:text-emerald-400'
                  }
                >
                  {metrics.totalVramGB.toFixed(1)} GB
                </strong>{' '}
                / {hw.vramGB} GB
              </span>
              {metrics.isOom ? (
                <span className="inline-flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded-full bg-rose-100 dark:bg-rose-950/80 text-rose-700 dark:text-rose-300 border border-rose-300 dark:border-rose-800">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  OOM 超出 {(metrics.totalVramGB - hw.vramGB).toFixed(1)} GB
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded-full bg-emerald-100 dark:bg-emerald-950/80 text-emerald-700 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-800">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  单卡可装下 (余 {(hw.vramGB - metrics.totalVramGB).toFixed(1)} GB)
                </span>
              )}
            </div>
          </div>

          {/* Stacked Bar with Capacity Line */}
          <div className="relative h-7 rounded-lg bg-zinc-200/80 dark:bg-slate-800 overflow-hidden flex">
            <div
              style={{ width: pct(metrics.weightsGB) }}
              className="h-full bg-indigo-600 dark:bg-indigo-500 transition-all duration-200"
              title={`模型权重: ${metrics.weightsGB.toFixed(1)} GB`}
            />
            <div
              style={{ width: pct(metrics.kvCacheGB) }}
              className="h-full bg-teal-600 dark:bg-teal-500 transition-all duration-200"
              title={`KV Cache: ${metrics.kvCacheGB.toFixed(1)} GB`}
            />
            <div
              style={{ width: pct(metrics.activationsGB + metrics.runtimeOverheadGB) }}
              className="h-full bg-amber-500 dark:bg-amber-400 transition-all duration-200"
              title={`激活与运行时开销: ${(metrics.activationsGB + metrics.runtimeOverheadGB).toFixed(1)} GB`}
            />
            {/* Hardware VRAM limit vertical indicator */}
            <div
              style={{ left: capPct }}
              className="absolute top-0 bottom-0 w-0.5 bg-rose-600 dark:bg-rose-400 z-10"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-600 dark:text-slate-400 tabular-nums">
            <div className="flex flex-wrap items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-indigo-600 dark:bg-indigo-500" />
                权重 {metrics.weightsGB.toFixed(1)} GB
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-teal-600 dark:bg-teal-500" />
                KV Cache {metrics.kvCacheGB.toFixed(1)} GB
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-amber-500 dark:bg-amber-400" />
                激活 + CUDA 开销 {(metrics.activationsGB + metrics.runtimeOverheadGB).toFixed(1)} GB
              </span>
            </div>
            <span className="text-rose-600 dark:text-rose-400 font-medium">
              红线 = {hw.shortName} 上限 {hw.vramGB} GB
            </span>
          </div>

          {metrics.isOom && (
            <div className="text-xs text-rose-700 dark:text-rose-300 bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-900 rounded-lg px-3 py-2">
              <strong>单卡显存不足建议：</strong>
              {precision === 'bf16'
                ? '可优先切换至 FP8 / INT4 量化（权重立减 50%–72%），'
                : ''}
              {metrics.weightsGB > hw.vramGB
                ? `或使用至少 ${Math.ceil((metrics.totalVramGB) / (hw.vramGB * 0.85))} 卡 Tensor Parallelism (TP) 分片权重。`
                : '或降低 Batch Size / Context Length、开启 FP8 KV Cache 压缩显存。'}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
