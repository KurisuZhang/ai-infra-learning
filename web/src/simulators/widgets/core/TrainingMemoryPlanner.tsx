import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Lightbulb,
  Sparkles,
  Wrench,
} from 'lucide-react';

type ModelKey = '7b' | '32b' | '70b';
type MethodKey = 'pretrain' | 'sft' | 'lora' | 'qlora' | 'grpo';
type ZeroStage = 0 | 1 | 2 | 3;
type CkptMode = 'off' | 'selective' | 'full';
type TargetGpuKey = 'rtx-pro-6000' | 'h100-80g' | 'a100-80g' | 'rtx-4090' | 't4-16g';

interface TrainModelSpec {
  id: ModelKey;
  label: string;
  paramsB: number;
  layers: number;
  hiddenDim: number;
  nKv: number;
  headDim: number;
}

const MODELS: TrainModelSpec[] = [
  { id: '7b', label: '7B / 8B (Qwen3-8B)', paramsB: 8, layers: 32, hiddenDim: 4096, nKv: 8, headDim: 128 },
  { id: '32b', label: '32B (Qwen2.5-32B)', paramsB: 32.5, layers: 64, hiddenDim: 5120, nKv: 8, headDim: 128 },
  { id: '70b', label: '70B (Llama-3-70B)', paramsB: 70.6, layers: 80, hiddenDim: 8192, nKv: 8, headDim: 128 },
];

const METHODS: { id: MethodKey; label: string; tag: string; desc: string }[] = [
  { id: 'pretrain', label: 'Full Pretrain', tag: '全参预训练', desc: 'BF16 权重 + 梯度 + FP32 Master & AdamW (16 B/param)' },
  { id: 'sft', label: 'Full SFT', tag: '全参微调', desc: '与 Pretrain 静态显存一致，通常配合梯度检查点与打包序列' },
  { id: 'lora', label: 'LoRA (r=16)', tag: '参数高效', desc: '冻结 BF16 基座 (2B/p)，仅约 1.2% 适配器参数保留梯度与 AdamW' },
  { id: 'qlora', label: 'QLoRA (NF4)', tag: '4-bit 微调', desc: 'NF4 双量化冻结基座 (~0.55B/p) + BF16 LoRA 适配器' },
  { id: 'grpo', label: 'GRPO RL', tag: '后训练 RL', desc: 'DeepSeek-R1/verl 主流范式：免 Critic，但含 Actor + Ref + Rollout KV' },
];

const TARGET_GPUS: { id: TargetGpuKey; label: string; vramGB: number }[] = [
  { id: 'rtx-pro-6000', label: 'RTX PRO 6000 (96GB)', vramGB: 96 },
  { id: 'h100-80g', label: 'H100 SXM (80GB)', vramGB: 80 },
  { id: 'a100-80g', label: 'A100 (80GB)', vramGB: 80 },
  { id: 'rtx-4090', label: 'RTX 4090 (24GB)', vramGB: 24 },
  { id: 't4-16g', label: 'Colab T4 (16GB)', vramGB: 16 },
];

interface OptimizationTip {
  id: string;
  text: string;
  savingsNote: string;
  actionLabel: string;
  apply: () => void;
}

export function TrainingMemoryPlanner() {
  const [modelKey, setModelKey] = useState<ModelKey>('32b');
  const [method, setMethod] = useState<MethodKey>('grpo');
  const [zeroStage, setZeroStage] = useState<ZeroStage>(2);
  const [ckptMode, setCkptMode] = useState<CkptMode>('selective');
  const [seqLen, setSeqLen] = useState<number>(4096);
  const [microBatch, setMicroBatch] = useState<number>(2);
  const [gpuCount, setGpuCount] = useState<number>(4);
  const [gpuKey, setGpuKey] = useState<TargetGpuKey>('rtx-pro-6000');
  const [grpoGroupSize, setGrpoGroupSize] = useState<number>(8);
  const [grpoOffloadRef, setGrpoOffloadRef] = useState<boolean>(false);

  const model = useMemo(
    () => MODELS.find((m) => m.id === modelKey) ?? MODELS[0],
    [modelKey],
  );
  const gpu = useMemo(
    () => TARGET_GPUS.find((g) => g.id === gpuKey) ?? TARGET_GPUS[0],
    [gpuKey],
  );

  const mem = useMemo(() => {
    const P = model.paramsB * 1e9;
    const isAdapter = method === 'lora' || method === 'qlora';
    const isGrpo = method === 'grpo';
    const trainableParams = isAdapter ? P * 0.012 : P; // ~1.2% for rank=16 all-linear LoRA

    // Effective sharding divisors across gpuCount GPUs
    const optDiv = zeroStage >= 1 ? gpuCount : 1;
    const gradDiv = zeroStage >= 2 ? gpuCount : 1;
    const weightDiv = zeroStage >= 3 ? gpuCount : 1;

    // 1. Model Weights (BF16 = 2B, QLoRA NF4 + double quant = 0.55B)
    const baseWeightBytesPerParam = method === 'qlora' ? 0.55 : 2.0;
    const baseWeightsBytes = (P * baseWeightBytesPerParam) / weightDiv;
    const adapterWeightsBytes = isAdapter ? (trainableParams * 2.0) / weightDiv : 0;
    const weightsGB = (baseWeightsBytes + adapterWeightsBytes) / 1e9;

    // 2. Gradients (BF16 = 2B on trainable params)
    const gradsGB = (trainableParams * 2.0) / gradDiv / 1e9;

    // 3. Optimizer States (FP32 Master 4B + AdamW m 4B + AdamW v 4B = 12B on trainable params)
    const optGB = (trainableParams * 12.0) / optDiv / 1e9;

    // 4. Activations (Megatron-LM with FlashAttention: Off ~34*L*b*s*h, Selective ~16*L*b*s*h, Full ~2*L*b*s*h + 1 layer peak)
    const L = model.layers;
    const h = model.hiddenDim;
    let actBytes = 0;
    let recomputeOverheadPct = 0;
    if (ckptMode === 'off') {
      actBytes = 34 * L * microBatch * seqLen * h;
      recomputeOverheadPct = 0;
    } else if (ckptMode === 'selective') {
      actBytes = 16 * L * microBatch * seqLen * h;
      recomputeOverheadPct = 10;
    } else {
      actBytes = 2 * L * microBatch * seqLen * h + 34 * microBatch * seqLen * h;
      recomputeOverheadPct = 33;
    }
    // Chunked / standard output logits buffer (Vocab ~128K FP32)
    const logitsBytes = microBatch * Math.min(seqLen, 2048) * 128000 * 4;
    const activationsGB = (actBytes + logitsBytes) / 1e9;

    // 5. GRPO RL Extra Phases (Reference Model + Rollout KV Cache; NO Critic!)
    const grpoRefGB = isGrpo
      ? grpoOffloadRef
        ? 0.4 // CPU offload active layer buffer only
        : (P * 2.0) / weightDiv / 1e9
      : 0;
    const kvPerTokBytes = 2 * L * model.nKv * model.headDim * 2; // BF16 KV
    const grpoRolloutKvGB = isGrpo
      ? (microBatch * grpoGroupSize * seqLen * kvPerTokBytes) / 1e9
      : 0;

    // 6. CUDA Context & Allocator Fragmentation
    const overheadGB = Math.min(2.4, 0.9 + gpu.vramGB * 0.015);

    // For GRPO hybrid engine (verl/OpenRLHF), Training Peak uses Actor(W+G+Opt+Act)+Ref, Rollout Peak uses Actor(W)+Ref+RolloutKV
    // We also show stacked total if naive colocated vs hybrid engine peak
    const trainingPhaseGB = weightsGB + gradsGB + optGB + activationsGB + grpoRefGB + overheadGB;
    const rolloutPhaseGB = isGrpo
      ? weightsGB + grpoRefGB + grpoRolloutKvGB + overheadGB
      : 0;

    const totalPeakGB = isGrpo
      ? Math.max(trainingPhaseGB, rolloutPhaseGB)
      : trainingPhaseGB;

    const naiveColocatedGB = trainingPhaseGB + grpoRolloutKvGB;
    const isOom = totalPeakGB > gpu.vramGB;
    const isTight = !isOom && totalPeakGB > gpu.vramGB * 0.85;
    const headroomGB = gpu.vramGB - totalPeakGB;

    // Comparison against PPO Critic savings (if GRPO)
    const ppoCriticSavedGB = isGrpo
      ? ((P * 2.0) / weightDiv + (P * 2.0) / gradDiv + (P * 12.0) / optDiv) / 1e9
      : 0;

    return {
      weightsGB,
      gradsGB,
      optGB,
      activationsGB,
      grpoRefGB,
      grpoRolloutKvGB,
      overheadGB,
      trainingPhaseGB,
      rolloutPhaseGB,
      totalPeakGB,
      naiveColocatedGB,
      isOom,
      isTight,
      headroomGB,
      recomputeOverheadPct,
      ppoCriticSavedGB,
    };
  }, [
    model,
    method,
    zeroStage,
    ckptMode,
    seqLen,
    microBatch,
    gpuCount,
    gpu.vramGB,
    grpoGroupSize,
    grpoOffloadRef,
  ]);

  // Context-Aware 1-Click Optimization Recommendations
  const tips = useMemo<OptimizationTip[]>(() => {
    const list: OptimizationTip[] = [];

    if (ckptMode !== 'full' && mem.activationsGB > 8) {
      const targetAct = (2 * model.layers * microBatch * seqLen * model.hiddenDim) / 1e9 + 1;
      const saved = Math.max(0, mem.activationsGB - targetAct);
      if (saved > 2) {
        list.push({
          id: 'ckpt-full',
          text: '开启 Full Activation Checkpointing 逐层重计算，大幅压缩激活显存',
          savingsNote: `约省 ${saved.toFixed(1)} GB（+33% 计算）`,
          actionLabel: '开启 Full 重计算',
          apply: () => setCkptMode('full'),
        });
      }
    }

    if (gpuCount > 1 && zeroStage < 3 && (mem.optGB + mem.weightsGB + mem.gradsGB) > gpu.vramGB * 0.45) {
      list.push({
        id: 'zero3',
        text: `升级至 ZeRO-3 / FSDP，将模型权重、梯度与优化器全部切分到 ${gpuCount} 张卡`,
        savingsNote: '消除单卡权重冗余',
        actionLabel: '切换 ZeRO-3',
        apply: () => setZeroStage(3),
      });
    }

    if (method === 'grpo' && !grpoOffloadRef && mem.grpoRefGB > 4) {
      list.push({
        id: 'ref-offload',
        text: '在 verl / OpenRLHF 中开启 Reference 模型 CPU Offload（仅计算 KL 散度时流式载入）',
        savingsNote: `立省 ${Math.max(0, mem.grpoRefGB - 0.4).toFixed(1)} GB`,
        actionLabel: '开启 Ref Offload',
        apply: () => setGrpoOffloadRef(true),
      });
    }

    if ((method === 'pretrain' || method === 'sft') && gpuCount === 1 && mem.isOom) {
      list.push({
        id: 'qlora',
        text: `单卡全参训练 ${model.paramsB}B 静态状态就需 ${(model.paramsB * 16).toFixed(0)} GB，切至 QLoRA (NF4) 即可单卡落地`,
        savingsNote: '静态显存暴降 >90%',
        actionLabel: '切换 QLoRA',
        apply: () => setMethod('qlora'),
      });
    }

    if (microBatch > 1 && mem.isOom) {
      list.push({
        id: 'mb1',
        text: '将 Micro-Batch Size 降至 1 并配合 Gradient Accumulation 维持等效全局 Batch',
        savingsNote: `激活显存减至 1/${microBatch}`,
        actionLabel: 'Micro-Batch → 1',
        apply: () => setMicroBatch(1),
      });
    }

    if (gpuCount === 1 && mem.isOom && method !== 'qlora' && method !== 'lora') {
      list.push({
        id: 'scale8',
        text: '扩展至 8 卡集群并启用 ZeRO-3 / FSDP 联合训练',
        savingsNote: '8× 集群总显存池',
        actionLabel: '扩展至 8 卡',
        apply: () => {
          setGpuCount(8);
          setZeroStage(3);
        },
      });
    }

    return list.slice(0, 3);
  }, [ckptMode, mem, model, microBatch, seqLen, gpuCount, zeroStage, gpu.vramGB, method, grpoOffloadRef]);

  const segments = [
    { key: 'weights', label: '模型权重', gb: mem.weightsGB, color: 'bg-indigo-600 dark:bg-indigo-500' },
    { key: 'grads', label: '梯度 (BF16)', gb: mem.gradsGB, color: 'bg-sky-500 dark:bg-sky-400' },
    { key: 'opt', label: 'FP32 Master + AdamW', gb: mem.optGB, color: 'bg-violet-600 dark:bg-violet-500' },
    { key: 'act', label: '激活值 (Activations)', gb: mem.activationsGB, color: 'bg-amber-500 dark:bg-amber-400' },
    ...(method === 'grpo'
      ? [
          { key: 'ref', label: 'GRPO Ref 模型', gb: mem.grpoRefGB, color: 'bg-teal-600 dark:bg-teal-400' },
          { key: 'kv', label: 'GRPO Rollout KV', gb: mem.grpoRolloutKvGB, color: 'bg-emerald-500 dark:bg-emerald-400' },
        ]
      : []),
    { key: 'overhead', label: 'CUDA 开销', gb: mem.overheadGB, color: 'bg-zinc-400 dark:bg-slate-600' },
  ];

  const barScaleMax = Math.max(
    gpu.vramGB * 1.15,
    (method === 'grpo' ? mem.naiveColocatedGB : mem.totalPeakGB) * 1.06,
  );
  const capPct = Math.min(100, (gpu.vramGB / barScaleMax) * 100);

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-lg bg-violet-50 dark:bg-violet-950/70 text-violet-700 dark:text-violet-300 border border-violet-200/70 dark:border-violet-800/60">
            <Database className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-zinc-900 dark:text-slate-100 leading-tight">
              现代训练与后训练（LoRA / QLoRA / GRPO RL）显存规划器
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400 mt-0.5">
              精算权重、梯度、AdamW 优化器、激活重计算与 GRPO 强化学习各阶段单卡 VRAM 账本
            </p>
          </div>
        </div>
        <span
          className={`inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-1 rounded-full border tabular-nums ${
            mem.isOom
              ? 'bg-rose-50 dark:bg-rose-950/70 text-rose-700 dark:text-rose-300 border-rose-300 dark:border-rose-800'
              : mem.isTight
                ? 'bg-amber-50 dark:bg-amber-950/70 text-amber-700 dark:text-amber-300 border-amber-300 dark:border-amber-800'
                : 'bg-emerald-50 dark:bg-emerald-950/70 text-emerald-700 dark:text-emerald-300 border-emerald-300 dark:border-emerald-800'
          }`}
        >
          {mem.isOom ? <AlertTriangle className="w-3.5 h-3.5" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
          {mem.isOom
            ? `OOM 超出 ${Math.abs(mem.headroomGB).toFixed(1)} GB`
            : `FIT 单卡峰值 ${mem.totalPeakGB.toFixed(1)} / ${gpu.vramGB} GB`}
        </span>
      </div>

      {/* Challenge Prompt */}
      <div className="mx-5 mt-4 px-3.5 py-2.5 rounded-xl bg-amber-50/80 dark:bg-amber-950/30 border border-amber-200/80 dark:border-amber-800/50 flex items-start gap-2.5 text-xs text-amber-900 dark:text-amber-200">
        <Lightbulb className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div>
          <span className="font-semibold">动手试一试：</span>
          选中 <span className="font-mono font-semibold">70B + 1× RTX PRO 6000 (96GB)</span>，依次对比{' '}
          <span className="font-mono font-semibold">Full SFT (1.1TB OOM)</span> →{' '}
          <span className="font-mono font-semibold">LoRA (仍 OOM)</span> →{' '}
          <span className="font-mono font-semibold">QLoRA (单卡轻松 FIT!)</span>；再切到{' '}
          <span className="font-mono font-semibold">GRPO RL</span>，对比 Rollout KV Cache 与 Ref Offload 的显存收益！
        </div>
      </div>

      <div className="p-5 space-y-5">
        {/* Top Selector Row: Method + Model + Target GPU */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 text-xs">
          <div className="lg:col-span-7 space-y-2">
            <div className="font-medium text-zinc-600 dark:text-slate-400">训练 / 后训练范式</div>
            <div className="flex flex-wrap gap-1.5">
              {METHODS.map((m) => {
                const active = m.id === method;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setMethod(m.id)}
                    className={`px-2.5 py-1.5 rounded-lg border text-left transition-colors ${
                      active
                        ? 'bg-violet-600 text-white border-violet-600'
                        : 'bg-zinc-50 dark:bg-slate-800/70 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700 hover:border-violet-400'
                    }`}
                  >
                    <div className="font-semibold">{m.label}</div>
                    <div className={`text-[10px] ${active ? 'text-violet-100' : 'text-zinc-500 dark:text-slate-400'}`}>
                      {m.tag}
                    </div>
                  </button>
                );
              })}
            </div>
            <p className="text-[11px] text-zinc-500 dark:text-slate-400">
              {METHODS.find((m) => m.id === method)?.desc}
            </p>
          </div>

          <div className="lg:col-span-5 space-y-2">
            <div className="font-medium text-zinc-600 dark:text-slate-400">模型规模与目标硬件</div>
            <div className="grid grid-cols-3 gap-1.5">
              {MODELS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setModelKey(m.id)}
                  className={`py-1.5 px-2 rounded-lg font-mono font-semibold border transition-colors ${
                    modelKey === m.id
                      ? 'bg-zinc-900 dark:bg-slate-100 text-white dark:text-slate-900 border-zinc-900 dark:border-slate-100'
                      : 'bg-zinc-50 dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700'
                  }`}
                >
                  {m.id.toUpperCase()}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <select
                value={gpuKey}
                onChange={(e) => setGpuKey(e.target.value as TargetGpuKey)}
                className="py-1.5 px-2 rounded-lg bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200 font-medium"
              >
                {TARGET_GPUS.map((g) => (
                  <option key={g.id} value={g.id}>{g.label}</option>
                ))}
              </select>
              <select
                value={gpuCount}
                onChange={(e) => setGpuCount(Number(e.target.value))}
                className="py-1.5 px-2 rounded-lg font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {[1, 2, 4, 8, 16, 64].map((c) => (
                  <option key={c} value={c}>{c} × GPU 集群</option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* Fine-grained Sliders & Toggles */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 p-3.5 rounded-xl bg-zinc-50/90 dark:bg-slate-950/60 border border-zinc-200/80 dark:border-slate-800 text-xs">
          <div className="space-y-1.5">
            <div className="text-zinc-600 dark:text-slate-400 font-medium">ZeRO / FSDP 分片阶段</div>
            <div className="grid grid-cols-4 gap-1">
              {([0, 1, 2, 3] as ZeroStage[]).map((z) => (
                <button
                  key={z}
                  type="button"
                  onClick={() => setZeroStage(z)}
                  className={`py-1 rounded font-mono font-semibold border ${
                    zeroStage === z
                      ? 'bg-indigo-600 text-white border-indigo-600'
                      : 'bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700'
                  }`}
                >
                  Z{z}
                </button>
              ))}
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400">
              {zeroStage === 0
                ? 'DDP 无分片'
                : zeroStage === 1
                  ? '分片 AdamW 优化器'
                  : zeroStage === 2
                    ? '分片优化器 + 梯度'
                    : 'FSDP 全分片 (含权重)'}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="text-zinc-600 dark:text-slate-400 font-medium">Activation Checkpointing</div>
            <div className="grid grid-cols-3 gap-1">
              {(
                [
                  ['off', 'Off'],
                  ['selective', 'Selective'],
                  ['full', 'Full'],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setCkptMode(k)}
                  className={`py-1 rounded font-medium border ${
                    ckptMode === k
                      ? 'bg-teal-700 dark:bg-teal-600 text-white border-teal-700 dark:border-teal-600'
                      : 'bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
            <div className="text-[10px] text-zinc-500 dark:text-slate-400 tabular-nums">
              重计算额外算力开销：+{mem.recomputeOverheadPct}%
            </div>
          </div>

          <label className="space-y-1.5 block">
            <div className="flex justify-between">
              <span className="text-zinc-600 dark:text-slate-400 font-medium">序列长度 Seq Len</span>
              <span className="font-mono font-bold text-zinc-900 dark:text-slate-100 tabular-nums">
                {seqLen.toLocaleString()}
              </span>
            </div>
            <input
              type="range"
              min={1024}
              max={32768}
              step={1024}
              value={seqLen}
              onChange={(e) => setSeqLen(Number(e.target.value))}
              className="w-full accent-indigo-600 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-zinc-400 tabular-nums">
              <span>1K</span>
              <span>8K</span>
              <span>32K</span>
            </div>
          </label>

          <label className="space-y-1.5 block">
            <div className="flex justify-between">
              <span className="text-zinc-600 dark:text-slate-400 font-medium">Micro-Batch Size</span>
              <span className="font-mono font-bold text-zinc-900 dark:text-slate-100 tabular-nums">
                {microBatch}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={16}
              step={1}
              value={microBatch}
              onChange={(e) => setMicroBatch(Number(e.target.value))}
              className="w-full accent-indigo-600 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-zinc-400 tabular-nums">
              <span>1</span>
              <span>8</span>
              <span>16</span>
            </div>
          </label>
        </div>

        {/* GRPO-Specific Sub-controls */}
        {method === 'grpo' && (
          <div className="p-3.5 rounded-xl bg-teal-50/60 dark:bg-teal-950/30 border border-teal-200/80 dark:border-teal-800/60 flex flex-wrap items-center justify-between gap-4 text-xs">
            <div className="flex items-center gap-2 text-teal-900 dark:text-teal-200">
              <Sparkles className="w-4 h-4 text-teal-600 dark:text-teal-400 shrink-0" />
              <span>
                <strong>GRPO 专属：</strong>已省去 PPO Critic 模型约{' '}
                <span className="font-mono font-bold tabular-nums">{mem.ppoCriticSavedGB.toFixed(1)} GB</span>/卡，
                采用 HybridEngine 分时复用 Rollout 采样期 ({mem.rolloutPhaseGB.toFixed(1)} GB) 与 Policy 更新期 ({mem.trainingPhaseGB.toFixed(1)} GB)
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-4">
              <label className="flex items-center gap-2">
                <span className="text-teal-800 dark:text-teal-300 font-medium">Group Size G=</span>
                <select
                  value={grpoGroupSize}
                  onChange={(e) => setGrpoGroupSize(Number(e.target.value))}
                  className="py-1 px-2 rounded font-mono bg-white dark:bg-slate-900 border border-teal-300 dark:border-teal-700 text-zinc-900 dark:text-slate-100"
                >
                  <option value={4}>4</option>
                  <option value={8}>8</option>
                  <option value={16}>16</option>
                </select>
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer select-none text-teal-900 dark:text-teal-200 font-medium">
                <input
                  type="checkbox"
                  checked={grpoOffloadRef}
                  onChange={(e) => setGrpoOffloadRef(e.target.checked)}
                  className="rounded accent-teal-600"
                />
                Ref 模型 CPU Offload
              </label>
            </div>
          </div>
        )}

        {/* Stacked VRAM Bar Visualizer */}
        <div className="p-4 rounded-xl border border-zinc-200 dark:border-slate-800 bg-[#FAF9F6] dark:bg-slate-950 space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-zinc-800 dark:text-slate-200">
              单卡显存组成堆叠图 ({gpuCount}× {gpu.label})
            </span>
            <span className="font-mono tabular-nums text-zinc-600 dark:text-slate-400">
              {method === 'grpo'
                ? `HybridEngine 峰值 ${mem.totalPeakGB.toFixed(1)} GB (朴素共置 ${mem.naiveColocatedGB.toFixed(1)} GB)`
                : `单卡总需求 ${mem.totalPeakGB.toFixed(1)} GB`}
            </span>
          </div>

          {/* Stacked Bar */}
          <div className="relative h-9 rounded-lg bg-zinc-200/80 dark:bg-slate-800 overflow-hidden flex">
            {segments.map((seg) => {
              const wPct = Math.min(100, (seg.gb / barScaleMax) * 100);
              if (seg.gb <= 0.05) return null;
              return (
                <div
                  key={seg.key}
                  style={{ width: `${wPct}%` }}
                  className={`h-full transition-all duration-300 flex items-center justify-center text-[10px] font-mono font-bold text-white overflow-hidden whitespace-nowrap px-0.5 ${seg.color}`}
                  title={`${seg.label}: ${seg.gb.toFixed(2)} GB`}
                >
                  {wPct >= 7 ? `${seg.gb.toFixed(1)}G` : ''}
                </div>
              );
            })}

            {/* GPU Capacity Line */}
            <div
              style={{ left: `${capPct}%` }}
              className="absolute top-0 bottom-0 w-0.5 bg-rose-600 dark:bg-rose-400 z-10"
            />
          </div>

          {/* Legend & Detailed Breakdown Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-[11px] tabular-nums">
            {segments.map((seg) => (
              <div
                key={seg.key}
                className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-zinc-200/80 dark:border-slate-800"
              >
                <div className="flex items-center gap-1.5 text-zinc-500 dark:text-slate-400">
                  <span className={`w-2.5 h-2.5 rounded-sm shrink-0 ${seg.color}`} />
                  <span className="truncate">{seg.label}</span>
                </div>
                <div className="font-mono font-bold text-zinc-900 dark:text-slate-100 mt-1">
                  {seg.gb.toFixed(2)} GB
                </div>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-500 dark:text-slate-400">
            <span>
              静态状态（权重+梯度+优化器）：
              <strong className="font-mono text-zinc-800 dark:text-slate-200 tabular-nums">
                {(mem.weightsGB + mem.gradsGB + mem.optGB).toFixed(1)} GB
              </strong>{' '}
              · 动态显存（激活{method === 'grpo' ? '+KV' : ''}）：
              <strong className="font-mono text-zinc-800 dark:text-slate-200 tabular-nums">
                {(mem.activationsGB + mem.grpoRolloutKvGB).toFixed(1)} GB
              </strong>
            </span>
            <span className="text-rose-600 dark:text-rose-400 font-medium">
              红线 = 单卡上限 {gpu.vramGB} GB
            </span>
          </div>
        </div>

        {/* Actionable Optimization Suggestions */}
        {tips.length > 0 && (
          <div className="rounded-xl border border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 p-4 space-y-2.5">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-zinc-800 dark:text-slate-200">
              <Wrench className="w-3.5 h-3.5 text-indigo-600 dark:text-indigo-400" />
              系统显存优化建议（点击右侧按钮一键体验效果）
            </div>
            <div className="space-y-2">
              {tips.map((tip) => (
                <div
                  key={tip.id}
                  className="flex flex-wrap items-center justify-between gap-2 p-2.5 rounded-lg bg-white dark:bg-slate-900 border border-zinc-200/80 dark:border-slate-800 text-xs"
                >
                  <div className="space-y-0.5">
                    <div className="text-zinc-800 dark:text-slate-200">{tip.text}</div>
                    <div className="text-[11px] font-mono text-emerald-700 dark:text-emerald-400">
                      {tip.savingsNote}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={tip.apply}
                    className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white hover:bg-indigo-700 transition-colors shrink-0"
                  >
                    {tip.actionLabel}
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
