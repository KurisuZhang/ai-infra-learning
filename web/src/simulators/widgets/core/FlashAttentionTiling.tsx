import { useEffect, useMemo, useState } from 'react';
import {
  Cpu,
  Flame,
  Lightbulb,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
} from 'lucide-react';

interface TileStep {
  i: number;
  j: number;
  skipped: boolean;
  tileMax: number;
  tileSumExp: number;
  oldM: number;
  newM: number;
  rescaleAlpha: number;
  oldL: number;
  newL: number;
  isFirstInRow: boolean;
  isLastInRow: boolean;
}

const SEQ_OPTIONS = [512, 1024, 2048] as const;
const BLOCK_OPTIONS = [64, 128, 256] as const;

// Deterministic synthetic tile logit max/sum so Online Softmax rescaling numbers are vivid & realistic
function syntheticTileStats(i: number, j: number): { maxLogit: number; sumExp: number } {
  const seed = Math.sin((i + 1) * 12.9898 + (j + 1) * 78.233) * 43758.5453;
  const frac = seed - Math.floor(seed);
  // Make diagonal / later blocks occasionally spike so alpha < 1 rescaling is clearly visible
  const diagBoost = i === j ? 1.1 : 0;
  const maxLogit = Number((1.2 + frac * 2.8 + diagBoost).toFixed(2));
  const sumExp = Number((2.4 + frac * 5.2).toFixed(2));
  return { maxLogit, sumExp };
}

function formatMB(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  if (mb >= 10) return `${mb.toFixed(1)} MB`;
  if (mb >= 1) return `${mb.toFixed(2)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

export function FlashAttentionTiling() {
  const [seqLen, setSeqLen] = useState<number>(512);
  const [blockBr, setBlockBr] = useState<number>(128);
  const [blockBc, setBlockBc] = useState<number>(128);
  const [causalMask, setCausalMask] = useState<boolean>(false);
  const [headDim, setHeadDim] = useState<number>(64);
  const [speedMs, setSpeedMs] = useState<number>(650);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [stepIdx, setStepIdx] = useState<number>(0);

  // Clamp Br / Bc so grid stays readable (at most 8 tiles per axis)
  const effectiveBr = useMemo(() => {
    const minValid = seqLen / 8;
    return Math.max(blockBr, minValid);
  }, [seqLen, blockBr]);

  const effectiveBc = useMemo(() => {
    const minValid = seqLen / 8;
    return Math.max(blockBc, minValid);
  }, [seqLen, blockBc]);

  const numTr = Math.max(1, Math.round(seqLen / effectiveBr));
  const numTc = Math.max(1, Math.round(seqLen / effectiveBc));

  // Precompute all FlashAttention-2 steps (outer loop i over Q blocks, inner loop j over K,V blocks)
  const steps = useMemo<TileStep[]>(() => {
    const list: TileStep[] = [];
    for (let i = 0; i < numTr; i++) {
      let runningM = -Infinity;
      let runningL = 0;
      const lastActiveJ = causalMask ? Math.min(numTc - 1, Math.floor(((i + 1) * effectiveBr - 1) / effectiveBc)) : numTc - 1;

      for (let j = 0; j < numTc; j++) {
        // Upper triangular tile skipped when causal mask is active
        const qEndToken = (i + 1) * effectiveBr - 1;
        const kStartToken = j * effectiveBc;
        const skipped = causalMask && kStartToken > qEndToken;

        const { maxLogit, sumExp } = syntheticTileStats(i, j);
        const oldM = runningM;
        const oldL = runningL;
        let newM = oldM;
        let newL = oldL;
        let rescaleAlpha = 1;

        if (!skipped) {
          if (oldM === -Infinity) {
            newM = maxLogit;
            rescaleAlpha = 0;
            newL = sumExp;
          } else {
            newM = Math.max(oldM, maxLogit);
            rescaleAlpha = Math.exp(oldM - newM);
            const tileScale = Math.exp(maxLogit - newM);
            newL = rescaleAlpha * oldL + tileScale * sumExp;
          }
          runningM = newM;
          runningL = newL;
        }

        list.push({
          i,
          j,
          skipped,
          tileMax: maxLogit,
          tileSumExp: sumExp,
          oldM,
          newM,
          rescaleAlpha,
          oldL,
          newL,
          isFirstInRow: j === 0,
          isLastInRow: j === lastActiveJ,
        });
      }
    }
    return list;
  }, [numTr, numTc, causalMask, effectiveBr, effectiveBc]);

  // Reset step when geometry changes
  useEffect(() => {
    setStepIdx(0);
    setIsPlaying(false);
  }, [seqLen, effectiveBr, effectiveBc, causalMask]);

  // Playback timer
  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setStepIdx((prev) => {
        if (prev >= steps.length) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, speedMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, speedMs, steps.length]);

  const currentStep = stepIdx > 0 ? steps[Math.min(stepIdx - 1, steps.length - 1)] : null;
  const progressRatio = steps.length > 0 ? Math.min(1, stepIdx / steps.length) : 0;

  // Exact HBM IO Traffic (per head, FP16 = 2 bytes)
  const ioStats = useMemo(() => {
    const elemBytes = 2; // FP16/BF16
    // Standard Attention:
    // Pass 1: Read Q,K (2Nd) + Write S (N^2)
    // Pass 2: Read S (N^2) + Write P (N^2)
    // Pass 3: Read P (N^2) + Read V (Nd) + Write O (Nd)
    const stdTotalBytes = (4 * seqLen * headDim + 4 * seqLen * seqLen) * elemBytes;
    const stdCurrentBytes = stdTotalBytes * progressRatio;
    const stdPeakIntermediateBytes = 2 * seqLen * seqLen * elemBytes; // S & P materialized

    // FlashAttention-2 accumulated up to stepIdx:
    let flashActiveBytes = 0;
    let flashTotalBytes = 0;
    const activeRowsStarted = new Set<number>();
    const activeRowsFinished = new Set<number>();

    const allRowsStarted = new Set<number>();
    const allRowsFinished = new Set<number>();

    steps.forEach((st, idx) => {
      let stepBytes = 0;
      if (!st.skipped) {
        if (!allRowsStarted.has(st.i)) {
          allRowsStarted.add(st.i);
          stepBytes += effectiveBr * headDim * elemBytes; // Load Q_i once
        }
        stepBytes += 2 * effectiveBc * headDim * elemBytes; // Load K_j, V_j
        if (st.isLastInRow && !allRowsFinished.has(st.i)) {
          allRowsFinished.add(st.i);
          stepBytes += effectiveBr * headDim * elemBytes; // Write O_i once
        }
      }
      flashTotalBytes += stepBytes;

      if (idx < stepIdx && !st.skipped) {
        let curStepBytes = 0;
        if (!activeRowsStarted.has(st.i)) {
          activeRowsStarted.add(st.i);
          curStepBytes += effectiveBr * headDim * elemBytes;
        }
        curStepBytes += 2 * effectiveBc * headDim * elemBytes;
        if (st.isLastInRow && !activeRowsFinished.has(st.i)) {
          activeRowsFinished.add(st.i);
          curStepBytes += effectiveBr * headDim * elemBytes;
        }
        flashActiveBytes += curStepBytes;
      }
    });

    // On-chip SRAM working set per tile (Q_i + K_j + V_j + O_i in FP16 + S_ij in FP32)
    const sramTileKB =
      ((2 * effectiveBr * headDim + 2 * effectiveBc * headDim) * 2 +
        effectiveBr * effectiveBc * 4) /
      1024;

    // 8K Context extrapolation so learners see quadratic scaling gap
    const longN = 8192;
    const std8kBytes = (4 * longN * headDim + 4 * longN * longN) * elemBytes;
    const flash8kBytes =
      (2 * longN * headDim + 2 * (longN / effectiveBr) * longN * headDim) *
      elemBytes *
      (causalMask ? 0.55 : 1);

    return {
      stdTotalBytes,
      stdCurrentBytes,
      stdPeakIntermediateBytes,
      flashTotalBytes,
      flashActiveBytes,
      ioRatio: stdTotalBytes / Math.max(flashTotalBytes, 1),
      sramTileKB,
      longRatio8k: std8kBytes / Math.max(flash8kBytes, 1),
    };
  }, [seqLen, headDim, effectiveBr, effectiveBc, steps, stepIdx, progressRatio, causalMask]);

  const stdPhaseLabel =
    progressRatio === 0
      ? '待启动'
      : progressRatio < 0.34
        ? 'Pass 1: 写回 N×N S=QKᵀ 到 HBM'
        : progressRatio < 0.67
          ? 'Pass 2: 从 HBM 读写 N×N Softmax(S)→P'
          : progressRatio < 1
            ? 'Pass 3: 从 HBM 读 P,V 写回 O'
            : '完成 (历经 4 次 N×N HBM 往返)';

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-lg bg-amber-50 dark:bg-amber-950/70 text-amber-700 dark:text-amber-300 border border-amber-200/70 dark:border-amber-800/60">
            <Flame className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-zinc-900 dark:text-slate-100 leading-tight">
              FlashAttention SRAM 分块与 Online Softmax 步进模拟器
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400 mt-0.5">
              对比传统 O(N²) HBM 读写与 FlashAttention 片上分块融合，实时追踪 (mᵢ, ℓᵢ, Oᵢ) 重缩放
            </p>
          </div>
        </div>
        <span className="text-xs font-mono font-semibold px-2.5 py-1 rounded-full bg-emerald-50 dark:bg-emerald-950/70 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800 tabular-nums">
          HBM IO 减少 {ioStats.ioRatio.toFixed(2)}× (8K 下 {ioStats.longRatio8k.toFixed(1)}×)
        </span>
      </div>

      {/* Challenge Prompt */}
      <div className="mx-5 mt-4 px-3.5 py-2.5 rounded-xl bg-amber-50/80 dark:bg-amber-950/30 border border-amber-200/80 dark:border-amber-800/50 flex items-start gap-2.5 text-xs text-amber-900 dark:text-amber-200">
        <Lightbulb className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div>
          <span className="font-semibold">动手试一试：</span>
          点击 <span className="font-mono font-semibold">步进 / 播放</span>，观察右侧每遍历一个{' '}
          <span className="font-mono">Kⱼ, Vⱼ</span> 分块时，Online Softmax 如何用{' '}
          <span className="font-mono">α = exp(m_old - m_new)</span> 修正旧累加值而无需把{' '}
          <span className="font-mono">N×N</span> 写回 HBM；再开启{' '}
          <span className="font-mono font-semibold">Causal Mask</span> 看右上三角如何直接跳过！
        </div>
      </div>

      <div className="p-5 space-y-5">
        {/* Controls Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-xl bg-zinc-50/90 dark:bg-slate-950/60 border border-zinc-200/80 dark:border-slate-800">
          {/* Playback Buttons */}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                if (stepIdx >= steps.length) setStepIdx(0);
                setIsPlaying((p) => !p);
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white hover:bg-indigo-700 transition-colors"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isPlaying ? '暂停' : stepIdx >= steps.length ? '重播' : '播放'}
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setStepIdx((s) => Math.max(0, s - 1));
              }}
              disabled={stepIdx === 0}
              className="p-1.5 rounded-lg border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 disabled:opacity-40 hover:border-indigo-400"
              title="上一步"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setStepIdx((s) => Math.min(steps.length, s + 1));
              }}
              disabled={stepIdx >= steps.length}
              className="p-1.5 rounded-lg border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 disabled:opacity-40 hover:border-indigo-400"
              title="单步执行"
            >
              <SkipForward className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setStepIdx(0);
              }}
              className="p-1.5 rounded-lg border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 hover:border-indigo-400"
              title="重置"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>

            <div className="ml-1 flex items-center rounded-lg border border-zinc-200 dark:border-slate-700 overflow-hidden text-[11px] font-mono">
              {[
                { label: '0.5×', ms: 1100 },
                { label: '1×', ms: 650 },
                { label: '2.5×', ms: 240 },
              ].map((sp) => (
                <button
                  key={sp.label}
                  type="button"
                  onClick={() => setSpeedMs(sp.ms)}
                  className={`px-2 py-1 ${
                    speedMs === sp.ms
                      ? 'bg-zinc-900 dark:bg-slate-100 text-white dark:text-slate-900 font-semibold'
                      : 'bg-white dark:bg-slate-800 text-zinc-600 dark:text-slate-400'
                  }`}
                >
                  {sp.label}
                </button>
              ))}
            </div>
          </div>

          {/* Geometry Parameters */}
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5">
              <span className="text-zinc-500 dark:text-slate-400">N=</span>
              <select
                value={seqLen}
                onChange={(e) => setSeqLen(Number(e.target.value))}
                className="py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {SEQ_OPTIONS.map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5">
              <span className="text-zinc-500 dark:text-slate-400">B_r=</span>
              <select
                value={effectiveBr}
                onChange={(e) => setBlockBr(Number(e.target.value))}
                className="py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {BLOCK_OPTIONS.filter((b) => seqLen / b <= 8 && b <= seqLen).map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5">
              <span className="text-zinc-500 dark:text-slate-400">B_c=</span>
              <select
                value={effectiveBc}
                onChange={(e) => setBlockBc(Number(e.target.value))}
                className="py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {BLOCK_OPTIONS.filter((b) => seqLen / b <= 8 && b <= seqLen).map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5">
              <span className="text-zinc-500 dark:text-slate-400">d=</span>
              <select
                value={headDim}
                onChange={(e) => setHeadDim(Number(e.target.value))}
                className="py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                <option value={64}>64</option>
                <option value={128}>128</option>
              </select>
            </label>

            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={causalMask}
                onChange={(e) => setCausalMask(e.target.checked)}
                className="rounded accent-teal-600"
              />
              <span className="text-zinc-700 dark:text-slate-300 font-medium">
                Causal Mask
              </span>
            </label>
          </div>
        </div>

        {/* Side-by-Side Comparison */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Left: Standard Attention O(N^2) HBM */}
          <div className="rounded-xl border border-rose-200/80 dark:border-rose-900/60 bg-rose-50/30 dark:bg-rose-950/15 p-4 flex flex-col justify-between gap-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold text-rose-800 dark:text-rose-300">
                  A. 传统标准 Attention（HBM 实体化 N×N）
                </div>
                <div className="text-[11px] text-zinc-500 dark:text-slate-400 mt-0.5">
                  {stdPhaseLabel}
                </div>
              </div>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-rose-100 dark:bg-rose-950 text-rose-700 dark:text-rose-300 tabular-nums">
                O(N²) 显存读写
              </span>
            </div>

            {/* Visual N x N Matrix in HBM */}
            <div className="rounded-lg border border-rose-200 dark:border-rose-900/70 bg-white dark:bg-slate-950 p-3 space-y-2">
              <div className="flex justify-between text-[11px] font-mono text-zinc-600 dark:text-slate-400">
                <span>HBM 中实体化的 S & P 矩阵 ({seqLen}×{seqLen})</span>
                <span className="text-rose-600 dark:text-rose-400 font-semibold tabular-nums">
                  中间缓冲 {formatMB(ioStats.stdPeakIntermediateBytes)} / 头
                </span>
              </div>

              <div
                className="grid gap-1 mx-auto max-w-[260px]"
                style={{ gridTemplateColumns: `repeat(${numTc}, minmax(0, 1fr))` }}
              >
                {steps.map((st, idx) => {
                  const filled = idx < stepIdx;
                  const active = idx === stepIdx - 1;
                  return (
                    <div
                      key={`std-${st.i}-${st.j}`}
                      className={`aspect-square rounded-[3px] border text-[9px] font-mono flex items-center justify-center transition-all ${
                        st.skipped
                          ? 'bg-zinc-100 dark:bg-slate-900 border-zinc-200 dark:border-slate-800 text-zinc-400 opacity-50'
                          : active
                            ? 'bg-rose-500 border-rose-700 text-white scale-105 shadow-sm'
                            : filled
                              ? 'bg-rose-300/80 dark:bg-rose-700/70 border-rose-400 dark:border-rose-600 text-rose-950 dark:text-rose-100'
                              : 'bg-rose-50 dark:bg-slate-900 border-rose-200/70 dark:border-slate-800 text-rose-300 dark:text-slate-600'
                      }`}
                    >
                      {st.skipped ? '−∞' : 'S,P'}
                    </div>
                  );
                })}
              </div>

              <div className="grid grid-cols-3 gap-1.5 text-[10px] text-center pt-1">
                {[
                  { label: '1. QKᵀ → HBM', active: progressRatio > 0 && progressRatio <= 0.34 },
                  { label: '2. Softmax ↔ HBM', active: progressRatio > 0.34 && progressRatio <= 0.67 },
                  { label: '3. P·V → HBM', active: progressRatio > 0.67 },
                ].map((p) => (
                  <div
                    key={p.label}
                    className={`py-1 px-1.5 rounded border font-medium ${
                      p.active
                        ? 'bg-rose-600 text-white border-rose-600'
                        : 'bg-zinc-50 dark:bg-slate-900 text-zinc-500 dark:text-slate-400 border-zinc-200 dark:border-slate-800'
                    }`}
                  >
                    {p.label}
                  </div>
                ))}
              </div>
            </div>

            <div className="flex items-center justify-between text-xs tabular-nums bg-white dark:bg-slate-900 rounded-lg border border-zinc-200 dark:border-slate-800 px-3 py-2">
              <span className="text-zinc-600 dark:text-slate-400">当前累计 HBM 流量</span>
              <span className="font-mono font-bold text-rose-700 dark:text-rose-400">
                {formatMB(ioStats.stdCurrentBytes)}{' '}
                <span className="font-normal text-zinc-400">/ {formatMB(ioStats.stdTotalBytes)}</span>
              </span>
            </div>
          </div>

          {/* Right: FlashAttention-2 SRAM Tiling + Online Softmax */}
          <div className="rounded-xl border border-teal-200/80 dark:border-teal-900/60 bg-teal-50/30 dark:bg-teal-950/15 p-4 flex flex-col justify-between gap-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold text-teal-800 dark:text-teal-300">
                  B. FlashAttention-2（片上 SRAM 分块融合）
                </div>
                <div className="text-[11px] text-zinc-500 dark:text-slate-400 mt-0.5 tabular-nums">
                  进度 Step {stepIdx} / {steps.length} · 外循环 Q ({numTr} 块) × 内循环 K,V ({numTc} 块)
                </div>
              </div>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-teal-100 dark:bg-teal-950 text-teal-700 dark:text-teal-300 tabular-nums">
                HBM 中间矩阵 0 MB
              </span>
            </div>

            {/* Tile Execution Grid + Live SRAM Online Softmax Workbench */}
            <div className="grid grid-cols-1 sm:grid-cols-12 gap-3 items-start">
              {/* Tile Grid */}
              <div className="sm:col-span-6 rounded-lg border border-teal-200 dark:border-teal-900/70 bg-white dark:bg-slate-950 p-2.5 space-y-1.5">
                <div className="flex justify-between text-[10px] font-mono text-zinc-500 dark:text-slate-400">
                  <span>行=Qᵢ (B_r={effectiveBr})</span>
                  <span>列=Kⱼ,Vⱼ (B_c={effectiveBc})</span>
                </div>
                <div
                  className="grid gap-1"
                  style={{ gridTemplateColumns: `repeat(${numTc}, minmax(0, 1fr))` }}
                >
                  {steps.map((st, idx) => {
                    const done = idx < stepIdx;
                    const active = idx === stepIdx - 1;
                    return (
                      <button
                        key={`fa-${st.i}-${st.j}`}
                        type="button"
                        onClick={() => {
                          setIsPlaying(false);
                          setStepIdx(idx + 1);
                        }}
                        className={`aspect-square rounded-[3px] border text-[9px] font-mono flex items-center justify-center transition-all ${
                          st.skipped
                            ? 'bg-zinc-100 dark:bg-slate-900 border-dashed border-zinc-300 dark:border-slate-700 text-zinc-400'
                            : active
                              ? 'bg-indigo-600 border-indigo-800 text-white scale-105 shadow-sm ring-2 ring-indigo-400/50'
                              : done
                                ? 'bg-teal-500/80 dark:bg-teal-600/80 border-teal-600 text-white'
                                : 'bg-zinc-50 dark:bg-slate-900 border-zinc-200 dark:border-slate-800 text-zinc-400 hover:border-teal-400'
                        }`}
                        title={`点击跳转到 Tile (i=${st.i}, j=${st.j})`}
                      >
                        {st.skipped ? '跳过' : active ? 'SRAM' : done ? '✓' : `${st.i},${st.j}`}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* On-Chip SRAM Online Softmax State Box */}
              <div className="sm:col-span-6 rounded-lg border border-indigo-200/80 dark:border-indigo-900/70 bg-white dark:bg-slate-950 p-2.5 space-y-2 text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-indigo-700 dark:text-indigo-300 inline-flex items-center gap-1">
                    <Cpu className="w-3.5 h-3.5" />
                    片上 SRAM 状态
                  </span>
                  <span className="font-mono text-[10px] text-zinc-500 dark:text-slate-400 tabular-nums">
                    {ioStats.sramTileKB.toFixed(0)} KB / 192 KB
                  </span>
                </div>

                {currentStep ? (
                  currentStep.skipped ? (
                    <div className="p-2 rounded bg-zinc-100 dark:bg-slate-900 text-zinc-600 dark:text-slate-400">
                      Tile (i={currentStep.i}, j={currentStep.j}) 位于 Causal Mask 上三角，
                      <strong>零 HBM 读取，直接跳过计算！</strong>
                    </div>
                  ) : (
                    <div className="space-y-1.5 font-mono tabular-nums text-[10.5px]">
                      <div className="flex justify-between text-zinc-700 dark:text-slate-300">
                        <span>驻留 Q[{currentStep.i}] · 载入 K[{currentStep.j}], V[{currentStep.j}]</span>
                      </div>
                      <div className="p-2 rounded bg-indigo-50/70 dark:bg-indigo-950/40 border border-indigo-200/60 dark:border-indigo-900/50 space-y-1">
                        <div className="flex justify-between">
                          <span className="text-zinc-500 dark:text-slate-400">本块 max m̃ᵢⱼ:</span>
                          <span className="font-semibold text-indigo-700 dark:text-indigo-300">
                            {currentStep.tileMax.toFixed(2)}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-zinc-500 dark:text-slate-400">mᵢ: old → new:</span>
                          <span>
                            {currentStep.oldM === -Infinity ? '-∞' : currentStep.oldM.toFixed(2)} →{' '}
                            <strong className="text-teal-700 dark:text-teal-300">
                              {currentStep.newM.toFixed(2)}
                            </strong>
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-zinc-500 dark:text-slate-400">重缩放 α=e^(m_old-m_new):</span>
                          <strong className="text-amber-700 dark:text-amber-300">
                            {currentStep.rescaleAlpha.toFixed(3)}
                          </strong>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-zinc-500 dark:text-slate-400">分母 ℓᵢ:</span>
                          <span>
                            {currentStep.oldL.toFixed(1)} →{' '}
                            <strong className="text-zinc-900 dark:text-slate-100">
                              {currentStep.newL.toFixed(1)}
                            </strong>
                          </span>
                        </div>
                      </div>
                      <div className="text-[10px] text-teal-700 dark:text-teal-300 font-sans">
                        Oᵢ ← diag(α)·Oᵢ + P̃ᵢⱼVⱼ
                        {currentStep.isLastInRow ? ' → 行结束，归一化 Oᵢ/ℓᵢ 并写回 HBM！' : ' (留在 SRAM 累加)'}
                      </div>
                    </div>
                  )
                ) : (
                  <div className="p-2.5 rounded bg-zinc-50 dark:bg-slate-900 text-zinc-500 dark:text-slate-400 leading-relaxed">
                    点击<strong>播放</strong>或<strong>单步</strong>，或直接点击左侧任意分块，观察 SRAM 内如何增量更新 (mᵢ, ℓᵢ, Oᵢ)。
                  </div>
                )}
              </div>
            </div>

            <div className="flex items-center justify-between text-xs tabular-nums bg-white dark:bg-slate-900 rounded-lg border border-zinc-200 dark:border-slate-800 px-3 py-2">
              <span className="text-zinc-600 dark:text-slate-400">当前累计 HBM 流量</span>
              <span className="font-mono font-bold text-teal-700 dark:text-teal-400">
                {formatMB(ioStats.flashActiveBytes)}{' '}
                <span className="font-normal text-zinc-400">/ {formatMB(ioStats.flashTotalBytes)}</span>
              </span>
            </div>
          </div>
        </div>

        {/* Bottom IO Comparison Meter */}
        <div className="p-3.5 rounded-xl border border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-zinc-800 dark:text-slate-200">
              总 HBM 访存字节对比 (单头 FP16, N={seqLen}, d={headDim})
            </span>
            <span className="font-mono text-emerald-700 dark:text-emerald-400 font-semibold tabular-nums">
              节省 {((1 - 1 / ioStats.ioRatio) * 100).toFixed(1)}% HBM 带宽流量 · 提速 {ioStats.ioRatio.toFixed(2)}×
            </span>
          </div>
          <div className="space-y-1.5">
            <div className="flex items-center gap-2 text-[11px]">
              <span className="w-24 text-zinc-600 dark:text-slate-400 shrink-0">Standard O(N²)</span>
              <div className="flex-1 h-3 rounded-full bg-zinc-200 dark:bg-slate-800 overflow-hidden">
                <div className="h-full bg-rose-500 dark:bg-rose-500 w-full rounded-full" />
              </div>
              <span className="w-16 text-right font-mono tabular-nums text-zinc-700 dark:text-slate-300">
                {formatMB(ioStats.stdTotalBytes)}
              </span>
            </div>
            <div className="flex items-center gap-2 text-[11px]">
              <span className="w-24 text-zinc-600 dark:text-slate-400 shrink-0">FlashAttention-2</span>
              <div className="flex-1 h-3 rounded-full bg-zinc-200 dark:bg-slate-800 overflow-hidden">
                <div
                  style={{
                    width: `${Math.max(3, (ioStats.flashTotalBytes / Math.max(ioStats.stdTotalBytes, 1)) * 100)}%`,
                  }}
                  className="h-full bg-teal-600 dark:bg-teal-400 rounded-full transition-all duration-300"
                />
              </div>
              <span className="w-16 text-right font-mono tabular-nums text-teal-700 dark:text-teal-300 font-semibold">
                {formatMB(ioStats.flashTotalBytes)}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
