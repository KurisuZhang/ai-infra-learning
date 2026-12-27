import { useMemo, useState } from 'react';
import { Compass, Layers, Lightbulb, RefreshCw } from 'lucide-react';

type KvPrecision = 'bf16' | 'fp8';

const SEQ_STEPS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

function formatSeq(s: number): string {
  if (s >= 1048576) return '1M';
  return `${s / 1024}K`;
}

function formatBytesGB(bytes: number): string {
  const gb = bytes / 1e9;
  if (gb >= 100) return `${gb.toFixed(0)} GB`;
  if (gb >= 10) return `${gb.toFixed(1)} GB`;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1e6).toFixed(0)} MB`;
}

export function AttentionKvComparator() {
  const [layers, setLayers] = useState<number>(64);
  const [hiddenDim, setHiddenDim] = useState<number>(7168);
  const [nQ, setNQ] = useState<number>(64);
  const [nKv, setNKv] = useState<number>(8);
  const [mlaDc, setMlaDc] = useState<number>(512);
  const [seqIdx, setSeqIdx] = useState<number>(4); // 64K default
  const [batchSize, setBatchSize] = useState<number>(8);
  const [precision, setPrecision] = useState<KvPrecision>('bf16');

  // RoPE 2D Phase Rotation Widget State
  const [posM, setPosM] = useState<number>(12);
  const [posN, setPosN] = useState<number>(5);
  const [freqBand, setFreqBand] = useState<'high' | 'mid' | 'low'>('mid');

  const seqLen = SEQ_STEPS[seqIdx] ?? 65536;
  const bytesPerElem = precision === 'bf16' ? 2 : 1;
  const mlaRopeDim = 64; // Decoupled RoPE key dim d_R in DeepSeek-V2/V3

  // Valid KV head options dividing nQ
  const kvHeadOptions = useMemo(() => {
    const opts: number[] = [];
    for (let k = 1; k <= nQ; k *= 2) {
      if (nQ % k === 0) opts.push(k);
    }
    return opts;
  }, [nQ]);

  const effectiveNKv = useMemo(() => {
    if (kvHeadOptions.includes(nKv)) return nKv;
    return kvHeadOptions[Math.min(3, kvHeadOptions.length - 1)] ?? 1;
  }, [kvHeadOptions, nKv]);

  const applyPreset = (preset: 'llama8b' | 'llama70b' | 'deepseekv3') => {
    if (preset === 'llama8b') {
      setLayers(32);
      setHiddenDim(4096);
      setNQ(32);
      setNKv(8);
      setMlaDc(512);
    } else if (preset === 'llama70b') {
      setLayers(80);
      setHiddenDim(8192);
      setNQ(64);
      setNKv(8);
      setMlaDc(512);
    } else {
      setLayers(61);
      setHiddenDim(7168);
      setNQ(128);
      setNKv(8);
      setMlaDc(512);
    }
  };

  const stats = useMemo(() => {
    const headDim = Math.max(32, Math.round(hiddenDim / nQ));
    const perTokMha = 2 * layers * nQ * headDim * bytesPerElem;
    const perTokGqa = 2 * layers * effectiveNKv * headDim * bytesPerElem;
    const perTokMqa = 2 * layers * 1 * headDim * bytesPerElem;
    const perTokMla = layers * (mlaDc + mlaRopeDim) * bytesPerElem;

    const totalTokens = batchSize * seqLen;

    const rows = [
      {
        id: 'mha',
        name: 'MHA (多头注意力)',
        short: 'MHA',
        formula: `2 × L × ${nQ} × ${headDim}`,
        perTokBytes: perTokMha,
        totalBytes: perTokMha * totalTokens,
        speedup: 1,
        barColor: 'bg-zinc-500 dark:bg-slate-500',
        badgeClass:
          'bg-zinc-100 dark:bg-slate-800 text-zinc-700 dark:text-slate-300',
      },
      {
        id: 'gqa',
        name: `GQA (${nQ}Q : ${effectiveNKv}KV)`,
        short: 'GQA',
        formula: `2 × L × ${effectiveNKv} × ${headDim}`,
        perTokBytes: perTokGqa,
        totalBytes: perTokGqa * totalTokens,
        speedup: perTokMha / Math.max(perTokGqa, 1),
        barColor: 'bg-indigo-600 dark:bg-indigo-500',
        badgeClass:
          'bg-indigo-50 dark:bg-indigo-950/70 text-indigo-700 dark:text-indigo-300',
      },
      {
        id: 'mqa',
        name: 'MQA (单 KV 头)',
        short: 'MQA',
        formula: `2 × L × 1 × ${headDim}`,
        perTokBytes: perTokMqa,
        totalBytes: perTokMqa * totalTokens,
        speedup: perTokMha / Math.max(perTokMqa, 1),
        barColor: 'bg-amber-500 dark:bg-amber-400',
        badgeClass:
          'bg-amber-50 dark:bg-amber-950/70 text-amber-700 dark:text-amber-300',
      },
      {
        id: 'mla',
        name: 'MLA (DeepSeek 低秩潜在)',
        short: 'MLA',
        formula: `L × (${mlaDc} + ${mlaRopeDim})`,
        perTokBytes: perTokMla,
        totalBytes: perTokMla * totalTokens,
        speedup: perTokMha / Math.max(perTokMla, 1),
        barColor: 'bg-teal-600 dark:bg-teal-400',
        badgeClass:
          'bg-teal-50 dark:bg-teal-950/70 text-teal-700 dark:text-teal-300',
      },
    ];

    return { headDim, rows, maxBytes: perTokMha * totalTokens };
  }, [layers, hiddenDim, nQ, effectiveNKv, mlaDc, batchSize, seqLen, bytesPerElem]);

  // RoPE 2D Math (unit vectors q0, k0 rotated by m*theta and n*theta)
  const ropeData = useMemo(() => {
    const thetaStep =
      freqBand === 'high' ? 0.42 : freqBand === 'mid' ? 0.18 : 0.06;
    const baseQAngle = 0.25; // radians
    const baseKAngle = -0.35; // radians
    const angleQ = baseQAngle + posM * thetaStep;
    const angleK = baseKAngle + posN * thetaStep;

    const qx = Math.cos(angleQ);
    const qy = Math.sin(angleQ);
    const kx = Math.cos(angleK);
    const ky = Math.sin(angleK);

    const dotProduct = qx * kx + qy * ky;
    const relPos = posM - posN;
    const relAngleDeg = (((angleQ - angleK) * 180) / Math.PI) % 360;

    return { qx, qy, kx, ky, angleQ, angleK, dotProduct, relPos, relAngleDeg };
  }, [posM, posN, freqBand]);

  // Visual slice of 8 representative Q heads for wiring diagram
  const visQCount = 8;
  const visGqaKvCount = Math.max(
    1,
    Math.min(visQCount, Math.round((effectiveNKv / nQ) * visQCount) || 1),
  );

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-lg bg-teal-50 dark:bg-teal-950/70 text-teal-700 dark:text-teal-300 border border-teal-200/70 dark:border-teal-800/60">
            <Layers className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-zinc-900 dark:text-slate-100 leading-tight">
              MHA / GQA / MQA / DeepSeek MLA 对比与 RoPE 旋转相位仪
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400 mt-0.5">
              量化对比 KV Cache 显存压缩倍数、Decode 带宽加速与 RoPE 相对位置不变性
            </p>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => applyPreset('llama8b')}
            className="px-2.5 py-1 rounded-md text-xs font-medium bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-700 dark:text-slate-300 hover:border-teal-500"
          >
            Llama-3 8B
          </button>
          <button
            type="button"
            onClick={() => applyPreset('llama70b')}
            className="px-2.5 py-1 rounded-md text-xs font-medium bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-700 dark:text-slate-300 hover:border-teal-500"
          >
            Llama-3 70B
          </button>
          <button
            type="button"
            onClick={() => applyPreset('deepseekv3')}
            className="px-2.5 py-1 rounded-md text-xs font-medium bg-teal-600 text-white border border-teal-600 hover:bg-teal-700"
          >
            DeepSeek-V3
          </button>
        </div>
      </div>

      {/* Challenge Prompt */}
      <div className="mx-5 mt-4 px-3.5 py-2.5 rounded-xl bg-amber-50/80 dark:bg-amber-950/30 border border-amber-200/80 dark:border-amber-800/50 flex items-start gap-2.5 text-xs text-amber-900 dark:text-amber-200">
        <Lightbulb className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div>
          <span className="font-semibold">动手试一试：</span>
          点击 <span className="font-mono font-semibold">DeepSeek-V3</span> 并将序列长度拉到{' '}
          <span className="font-mono font-semibold">128K</span>，观察 MLA 如何将数百 GB 的 MHA KV Cache 压缩至不足 1/20；再点击右下角{' '}
          <span className="font-mono font-semibold">“整体平移 +4”</span> 验证 RoPE 内积为何只依赖相对距离{' '}
          <span className="font-mono">m - n</span>！
        </div>
      </div>

      <div className="p-5 space-y-5">
        {/* Controls Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 p-3.5 rounded-xl bg-zinc-50/90 dark:bg-slate-950/60 border border-zinc-200/80 dark:border-slate-800">
          <label className="space-y-1 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Layers (L)</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {layers}
              </span>
            </div>
            <input
              type="range"
              min={16}
              max={96}
              step={1}
              value={layers}
              onChange={(e) => setLayers(Number(e.target.value))}
              className="w-full accent-teal-600 cursor-pointer"
            />
          </label>

          <label className="space-y-1 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Hidden (d_model)</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {hiddenDim}
              </span>
            </div>
            <input
              type="range"
              min={2048}
              max={8192}
              step={512}
              value={hiddenDim}
              onChange={(e) => setHiddenDim(Number(e.target.value))}
              className="w-full accent-teal-600 cursor-pointer"
            />
          </label>

          <label className="space-y-1 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Query Heads (n_q)</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {nQ} (d_h={stats.headDim})
              </span>
            </div>
            <div className="flex gap-1 pt-0.5">
              {[16, 32, 64, 128].map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => setNQ(q)}
                  className={`flex-1 py-1 text-[11px] font-mono rounded border ${
                    nQ === q
                      ? 'bg-indigo-600 text-white border-indigo-600'
                      : 'bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700'
                  }`}
                >
                  {q}
                </button>
              ))}
            </div>
          </label>

          <label className="space-y-1 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">GQA KV Heads</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {effectiveNKv}
              </span>
            </div>
            <select
              value={effectiveNKv}
              onChange={(e) => setNKv(Number(e.target.value))}
              className="w-full py-1 px-2 text-xs font-mono rounded-md bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
            >
              {kvHeadOptions.map((opt) => (
                <option key={opt} value={opt}>
                  {opt} KV Heads ({nQ / opt}:1 共享)
                </option>
              ))}
            </select>
          </label>

          <label className="space-y-1 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">MLA Latent (d_c)</span>
              <span className="font-mono font-semibold text-teal-700 dark:text-teal-300 tabular-nums">
                {mlaDc}
              </span>
            </div>
            <input
              type="range"
              min={256}
              max={1024}
              step={64}
              value={mlaDc}
              onChange={(e) => setMlaDc(Number(e.target.value))}
              className="w-full accent-teal-600 cursor-pointer"
            />
          </label>

          <label className="space-y-1 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Seq Len (S)</span>
              <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100 tabular-nums">
                {formatSeq(seqLen)}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={SEQ_STEPS.length - 1}
              step={1}
              value={seqIdx}
              onChange={(e) => setSeqIdx(Number(e.target.value))}
              className="w-full accent-indigo-600 cursor-pointer"
            />
          </label>

          <label className="space-y-1 block">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-600 dark:text-slate-400">Batch Size (B)</span>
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
          </label>

          <div className="space-y-1">
            <div className="text-xs text-zinc-600 dark:text-slate-400">KV Cache 精度</div>
            <div className="flex gap-1.5 pt-0.5">
              {(['bf16', 'fp8'] as KvPrecision[]).map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => setPrecision(p)}
                  className={`flex-1 py-1 text-xs font-medium rounded-md border ${
                    precision === p
                      ? 'bg-zinc-900 dark:bg-slate-100 text-white dark:text-slate-900 border-zinc-900 dark:border-slate-100'
                      : 'bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700'
                  }`}
                >
                  {p.toUpperCase()} ({p === 'bf16' ? '2B' : '1B'})
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Wiring Schematic SVG: MHA vs GQA vs MQA vs MLA */}
        <div className="rounded-xl border border-zinc-200 dark:border-slate-800 bg-[#FAF9F6] dark:bg-slate-950 p-3.5">
          <div className="text-xs font-semibold text-zinc-800 dark:text-slate-200 mb-2">
            KV 头共享拓扑连线示意图（以 8 个 Query 头切片为例）
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {/* MHA */}
            <div className="rounded-lg border border-zinc-200/80 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-2.5">
              <div className="text-[11px] font-semibold text-zinc-700 dark:text-slate-300 text-center mb-1">
                MHA (1:1 独立 KV)
              </div>
              <svg viewBox="0 0 160 88" className="w-full h-auto">
                {Array.from({ length: visQCount }).map((_, idx) => {
                  const x = 14 + idx * 19;
                  return (
                    <g key={`mha-${idx}`}>
                      <line
                        x1={x}
                        y1={22}
                        x2={x}
                        y2={58}
                        className="stroke-zinc-400 dark:stroke-slate-500"
                        strokeWidth={1.3}
                      />
                      <rect
                        x={x - 6}
                        y={8}
                        width={12}
                        height={14}
                        rx={3}
                        className="fill-indigo-500/85"
                      />
                      <rect
                        x={x - 6}
                        y={58}
                        width={12}
                        height={16}
                        rx={3}
                        className="fill-zinc-500 dark:fill-slate-500"
                      />
                    </g>
                  );
                })}
                <text x={80} y={84} textAnchor="middle" className="fill-zinc-500 dark:fill-slate-400 text-[8.5px]">
                  每 Q 头存完整 K,V
                </text>
              </svg>
            </div>

            {/* GQA */}
            <div className="rounded-lg border border-indigo-200/80 dark:border-indigo-900/60 bg-white dark:bg-slate-900/70 p-2.5">
              <div className="text-[11px] font-semibold text-indigo-700 dark:text-indigo-300 text-center mb-1">
                GQA ({nQ / effectiveNKv}:1 分组共享)
              </div>
              <svg viewBox="0 0 160 88" className="w-full h-auto">
                {Array.from({ length: visQCount }).map((_, idx) => {
                  const qx = 14 + idx * 19;
                  const groupSize = visQCount / visGqaKvCount;
                  const kvIdx = Math.min(visGqaKvCount - 1, Math.floor(idx / groupSize));
                  const kvSpan = 134 / visGqaKvCount;
                  const kvx = 13 + kvIdx * kvSpan + kvSpan / 2;
                  return (
                    <g key={`gqa-q-${idx}`}>
                      <line
                        x1={qx}
                        y1={22}
                        x2={kvx}
                        y2={58}
                        className="stroke-indigo-400 dark:stroke-indigo-500"
                        strokeWidth={1.3}
                      />
                      <rect
                        x={qx - 6}
                        y={8}
                        width={12}
                        height={14}
                        rx={3}
                        className="fill-indigo-500/85"
                      />
                    </g>
                  );
                })}
                {Array.from({ length: visGqaKvCount }).map((_, kvIdx) => {
                  const kvSpan = 134 / visGqaKvCount;
                  const kvx = 13 + kvIdx * kvSpan + kvSpan / 2;
                  return (
                    <rect
                      key={`gqa-kv-${kvIdx}`}
                      x={kvx - 9}
                      y={58}
                      width={18}
                      height={16}
                      rx={3}
                      className="fill-indigo-600 dark:fill-indigo-400"
                    />
                  );
                })}
                <text x={80} y={84} textAnchor="middle" className="fill-zinc-500 dark:fill-slate-400 text-[8.5px]">
                  组内共享 {effectiveNKv} 组 KV
                </text>
              </svg>
            </div>

            {/* MQA */}
            <div className="rounded-lg border border-amber-200/80 dark:border-amber-900/60 bg-white dark:bg-slate-900/70 p-2.5">
              <div className="text-[11px] font-semibold text-amber-700 dark:text-amber-300 text-center mb-1">
                MQA ({nQ}:1 全局单头)
              </div>
              <svg viewBox="0 0 160 88" className="w-full h-auto">
                {Array.from({ length: visQCount }).map((_, idx) => {
                  const qx = 14 + idx * 19;
                  return (
                    <g key={`mqa-${idx}`}>
                      <line
                        x1={qx}
                        y1={22}
                        x2={80}
                        y2={58}
                        className="stroke-amber-400 dark:stroke-amber-500"
                        strokeWidth={1.2}
                      />
                      <rect
                        x={qx - 6}
                        y={8}
                        width={12}
                        height={14}
                        rx={3}
                        className="fill-indigo-500/85"
                      />
                    </g>
                  );
                })}
                <rect
                  x={66}
                  y={58}
                  width={28}
                  height={16}
                  rx={4}
                  className="fill-amber-500 dark:fill-amber-400"
                />
                <text x={80} y={84} textAnchor="middle" className="fill-zinc-500 dark:fill-slate-400 text-[8.5px]">
                  仅存 1 份 K,V（易掉点）
                </text>
              </svg>
            </div>

            {/* MLA */}
            <div className="rounded-lg border border-teal-200/80 dark:border-teal-900/60 bg-white dark:bg-slate-900/70 p-2.5">
              <div className="text-[11px] font-semibold text-teal-700 dark:text-teal-300 text-center mb-1">
                MLA (低秩潜在压缩)
              </div>
              <svg viewBox="0 0 160 88" className="w-full h-auto">
                {Array.from({ length: visQCount }).map((_, idx) => {
                  const qx = 14 + idx * 19;
                  return (
                    <g key={`mla-${idx}`}>
                      <line
                        x1={qx}
                        y1={22}
                        x2={68}
                        y2={46}
                        className="stroke-teal-400/80 dark:stroke-teal-500/80"
                        strokeWidth={1.1}
                      />
                      <rect
                        x={qx - 6}
                        y={8}
                        width={12}
                        height={14}
                        rx={3}
                        className="fill-indigo-500/85"
                      />
                    </g>
                  );
                })}
                {/* Up-projection / Absorption Funnel */}
                <polygon
                  points="36,38 100,38 86,54 50,54"
                  className="fill-teal-500/15 stroke-teal-500/70"
                  strokeWidth={1}
                />
                <text x={68} y={49} textAnchor="middle" className="fill-teal-700 dark:fill-teal-300 text-[7.5px] font-mono">
                  矩阵吸收 W_UK
                </text>
                {/* Cached Latent Vector + Decoupled RoPE */}
                <rect
                  x={38}
                  y={58}
                  width={60}
                  height={16}
                  rx={4}
                  className="fill-teal-600 dark:fill-teal-400"
                />
                <text x={68} y={69} textAnchor="middle" className="fill-white dark:fill-slate-950 text-[8px] font-mono font-bold">
                  c_KV ({mlaDc})
                </text>
                <rect
                  x={104}
                  y={58}
                  width={34}
                  height={16}
                  rx={4}
                  className="fill-cyan-600 dark:fill-cyan-400"
                />
                <text x={121} y={69} textAnchor="middle" className="fill-white dark:fill-slate-950 text-[7.5px] font-mono font-bold">
                  k_R(64)
                </text>
                <text x={80} y={84} textAnchor="middle" className="fill-zinc-500 dark:fill-slate-400 text-[8.5px]">
                  仅缓存 c_KV + 解耦 RoPE
                </text>
              </svg>
            </div>
          </div>
        </div>

        {/* Bottom Split: KV Cache Comparison Bars + Interactive RoPE Dial */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* KV Comparison Bars */}
          <div className="lg:col-span-7 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 space-y-3.5 bg-zinc-50/50 dark:bg-slate-950/50">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-zinc-800 dark:text-slate-200">
                KV Cache 显存占用与 Decode 带宽加速对比
              </div>
              <span className="text-[11px] font-mono text-zinc-500 dark:text-slate-400 tabular-nums">
                B={batchSize} × S={formatSeq(seqLen)} · {precision.toUpperCase()}
              </span>
            </div>

            <div className="space-y-3">
              {stats.rows.map((row) => {
                const widthPct = Math.max(
                  2.5,
                  (row.totalBytes / Math.max(stats.maxBytes, 1)) * 100,
                );
                const fits96GB = row.totalBytes / 1e9 <= 96;
                return (
                  <div key={row.id} className="space-y-1">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-zinc-800 dark:text-slate-200">
                          {row.name}
                        </span>
                        <span className="text-[10px] font-mono text-zinc-400 hidden sm:inline">
                          {row.formula}
                        </span>
                      </div>
                      <div className="flex items-center gap-2 tabular-nums">
                        <span className="text-[11px] font-mono text-zinc-500 dark:text-slate-400">
                          {(row.perTokBytes / 1024).toFixed(1)} KB/tok
                        </span>
                        <span className="font-mono font-bold text-zinc-900 dark:text-slate-100">
                          {formatBytesGB(row.totalBytes)}
                        </span>
                        <span
                          className={`text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded ${row.badgeClass}`}
                        >
                          {row.speedup.toFixed(1)}×
                        </span>
                      </div>
                    </div>
                    <div className="h-3.5 rounded-full bg-zinc-200/80 dark:bg-slate-800 overflow-hidden">
                      <div
                        style={{ width: `${widthPct}%` }}
                        className={`h-full rounded-full transition-all duration-300 ${row.barColor}`}
                      />
                    </div>
                    {row.id === 'mla' && (
                      <div className="text-[11px] text-teal-700 dark:text-teal-300 tabular-nums">
                        相比 MHA 节省{' '}
                        <strong>
                          {((1 - 1 / row.speedup) * 100).toFixed(1)}%
                        </strong>{' '}
                        KV 显存，Decode KV 访存带宽理论提速{' '}
                        <strong>{row.speedup.toFixed(1)}×</strong>
                        {fits96GB ? ' · 可轻松装入 RTX PRO 6000 96GB' : ' · 需多卡或缩减 Batch'}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Interactive RoPE 2D Phase Rotation Widget */}
          <div className="lg:col-span-5 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-[#FAF9F6] dark:bg-slate-950 flex flex-col justify-between gap-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-zinc-800 dark:text-slate-200">
                <Compass className="w-4 h-4 text-indigo-600 dark:text-indigo-400" />
                RoPE 2D 旋转相位仪
              </div>
              <button
                type="button"
                onClick={() => {
                  const step = 4;
                  if (posM + step <= 32 && posN + step <= 32) {
                    setPosM(posM + step);
                    setPosN(posN + step);
                  } else {
                    const minPos = Math.min(posM, posN);
                    setPosM(posM - minPos);
                    setPosN(posN - minPos);
                  }
                }}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium bg-indigo-600 text-white hover:bg-indigo-700 transition-colors"
                title="将 m 和 n 同时平移 +4（保持 m - n 绝对不变），验证内积不变性"
              >
                <RefreshCw className="w-3 h-3" />
                整体平移 +4
              </button>
            </div>

            <div className="grid grid-cols-12 gap-2 items-center">
              {/* SVG Unit Circle */}
              <div className="col-span-6">
                <svg viewBox="0 0 150 150" className="w-full max-w-[155px] mx-auto">
                  <circle
                    cx={75}
                    cy={75}
                    r={56}
                    className="fill-white dark:fill-slate-900 stroke-zinc-300 dark:stroke-slate-700"
                    strokeWidth={1.2}
                  />
                  {/* Axes */}
                  <line
                    x1={15}
                    y1={75}
                    x2={135}
                    y2={75}
                    className="stroke-zinc-200 dark:stroke-slate-800"
                  />
                  <line
                    x1={75}
                    y1={15}
                    x2={75}
                    y2={135}
                    className="stroke-zinc-200 dark:stroke-slate-800"
                  />

                  {/* Query Vector (rotated by m*theta) */}
                  <line
                    x1={75}
                    y1={75}
                    x2={75 + ropeData.qx * 52}
                    y2={75 - ropeData.qy * 52}
                    className="stroke-indigo-600 dark:stroke-indigo-400"
                    strokeWidth={2.5}
                    strokeLinecap="round"
                  />
                  <circle
                    cx={75 + ropeData.qx * 52}
                    cy={75 - ropeData.qy * 52}
                    r={4}
                    className="fill-indigo-600 dark:fill-indigo-400"
                  />
                  <text
                    x={75 + ropeData.qx * 64}
                    y={75 - ropeData.qy * 64 + 3}
                    textAnchor="middle"
                    className="fill-indigo-700 dark:fill-indigo-300 text-[9.5px] font-mono font-bold"
                  >
                    q(m)
                  </text>

                  {/* Key Vector (rotated by n*theta) */}
                  <line
                    x1={75}
                    y1={75}
                    x2={75 + ropeData.kx * 52}
                    y2={75 - ropeData.ky * 52}
                    className="stroke-teal-600 dark:stroke-teal-400"
                    strokeWidth={2.5}
                    strokeLinecap="round"
                  />
                  <circle
                    cx={75 + ropeData.kx * 52}
                    cy={75 - ropeData.ky * 52}
                    r={4}
                    className="fill-teal-600 dark:fill-teal-400"
                  />
                  <text
                    x={75 + ropeData.kx * 64}
                    y={75 - ropeData.ky * 64 + 3}
                    textAnchor="middle"
                    className="fill-teal-700 dark:fill-teal-300 text-[9.5px] font-mono font-bold"
                  >
                    k(n)
                  </text>

                  {/* Origin */}
                  <circle cx={75} cy={75} r={2.5} className="fill-zinc-500" />
                </svg>
              </div>

              {/* RoPE Sliders & Numeric Verification */}
              <div className="col-span-6 space-y-2.5 text-xs">
                <label className="block space-y-0.5">
                  <div className="flex justify-between">
                    <span className="text-indigo-700 dark:text-indigo-300 font-medium">
                      Query 位置 m
                    </span>
                    <span className="font-mono font-bold tabular-nums">{posM}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={32}
                    value={posM}
                    onChange={(e) => setPosM(Number(e.target.value))}
                    className="w-full accent-indigo-600 cursor-pointer"
                  />
                </label>

                <label className="block space-y-0.5">
                  <div className="flex justify-between">
                    <span className="text-teal-700 dark:text-teal-300 font-medium">
                      Key 位置 n
                    </span>
                    <span className="font-mono font-bold tabular-nums">{posN}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={32}
                    value={posN}
                    onChange={(e) => setPosN(Number(e.target.value))}
                    className="w-full accent-teal-600 cursor-pointer"
                  />
                </label>

                <div className="flex gap-1">
                  {(
                    [
                      ['high', '高频'],
                      ['mid', '中频'],
                      ['low', '低频'],
                    ] as const
                  ).map(([band, label]) => (
                    <button
                      key={band}
                      type="button"
                      onClick={() => setFreqBand(band)}
                      className={`flex-1 py-0.5 text-[10px] rounded border ${
                        freqBand === band
                          ? 'bg-zinc-900 dark:bg-slate-100 text-white dark:text-slate-900 border-zinc-900 dark:border-slate-100'
                          : 'bg-white dark:bg-slate-800 text-zinc-600 dark:text-slate-400 border-zinc-200 dark:border-slate-700'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="rounded-lg bg-white dark:bg-slate-900 border border-zinc-200/90 dark:border-slate-800 px-3 py-2 text-[11px] space-y-1 tabular-nums">
              <div className="flex justify-between">
                <span className="text-zinc-500 dark:text-slate-400">相对距离 (m - n)</span>
                <span className="font-mono font-bold text-zinc-900 dark:text-slate-100">
                  {ropeData.relPos} (夹角 {Math.abs(ropeData.relAngleDeg).toFixed(1)}°)
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500 dark:text-slate-400">
                  内积 ⟨R_m q, R_n k⟩
                </span>
                <span className="font-mono font-bold text-emerald-700 dark:text-emerald-400">
                  {ropeData.dotProduct.toFixed(4)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
