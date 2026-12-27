import { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Lightbulb,
  Network,
  Server,
} from 'lucide-react';

type ClusterSize = 4 | 8 | 16 | 64;
type ZeroMode = 'ddp' | 'zero1' | 'zero2' | 'zero3';
type PpSchedule = '1f1b' | 'interleaved' | 'zero-bubble';
type InterconnectId = 'nvlink' | 'pcie5' | 'rdma';

interface InterconnectSpec {
  id: InterconnectId;
  name: string;
  shortName: string;
  bwGBs: number; // Effective unidirectional/bus bandwidth GB/s
  latencyUs: number;
  note: string;
}

const INTERCONNECTS: InterconnectSpec[] = [
  {
    id: 'nvlink',
    name: 'NVLink 4.0 / 5.0 (900 GB/s)',
    shortName: 'NVLink 900 GB/s',
    bwGBs: 450, // Bidirectional 900 GB/s -> 450 GB/s uni-dir algorithmic bus
    latencyUs: 2,
    note: '机内 8 卡全互联，适合高频 TP AllReduce 与 MoE EP AllToAll',
  },
  {
    id: 'pcie5',
    name: 'PCIe Gen5 x16 (64 GB/s)',
    shortName: 'PCIe Gen5 64 GB/s',
    bwGBs: 52, // Effective payload ~52 GB/s out of 64 GB/s
    latencyUs: 10,
    note: '常见工作站 / 多卡 RTX PRO 6000 互联；TP 通信开销较高，优先 PP/DP',
  },
  {
    id: 'rdma',
    name: 'InfiniBand NDR RDMA (400 Gbps)',
    shortName: 'RDMA 400Gbps (50 GB/s)',
    bwGBs: 45, // Effective ~45 GB/s out of 50 GB/s
    latencyUs: 18,
    note: '跨节点高速网络，适合 DP/ZeRO、PP 点对点与大 Batch EP',
  },
];

interface GanttBlock {
  stage: number;
  start: number;
  duration: number;
  type: 'F' | 'B' | 'W';
  label: string;
}

function buildPipelineSchedule(
  p: number,
  m: number,
  mode: PpSchedule,
): { blocks: GanttBlock[]; totalTime: number; bubbleFraction: number; activePeakHint: string } {
  const blocks: GanttBlock[] = [];
  if (p <= 1) {
    // Single stage: F then B back-to-back
    for (let i = 0; i < Math.min(m, 8); i++) {
      blocks.push({ stage: 0, start: i * 3, duration: 1, type: 'F', label: `F${i + 1}` });
      blocks.push({ stage: 0, start: i * 3 + 1, duration: 2, type: 'B', label: `B${i + 1}` });
    }
    return {
      blocks,
      totalTime: Math.min(m, 8) * 3,
      bubbleFraction: 0,
      activePeakHint: '无流水线切分，无气泡',
    };
  }

  // Exact analytical bubble fractions from Megatron-LM & Zero-Bubble papers
  if (mode === '1f1b') {
    const bubbleFraction = (p - 1) / (m + p - 1);
    const visM = Math.min(m, 12);
    // Standard 1F1B: F duration = 1, B duration = 2
    // Stage s starts warmup at t = s, runs (p - s) warmups before entering 1F1B steady state
    for (let s = 0; s < p; s++) {
      const warmup = Math.min(visM, p - s);
      let t = s;
      let fIdx = 0;
      let bIdx = 0;
      for (let w = 0; w < warmup; w++) {
        blocks.push({ stage: s, start: t, duration: 1, type: 'F', label: `F${++fIdx}` });
        t += 1;
      }
      // Wait for first backward from last stage: stage p-1 finishes F1 at p, starts B1 at p, reaches stage s at p + 2*(p-1-s)
      const firstBReady = p + 2 * (p - 1 - s);
      t = Math.max(t, firstBReady);
      // Steady state 1F1B
      while (fIdx < visM) {
        blocks.push({ stage: s, start: t, duration: 2, type: 'B', label: `B${++bIdx}` });
        t += 2;
        blocks.push({ stage: s, start: t, duration: 1, type: 'F', label: `F${++fIdx}` });
        t += 1;
      }
      // Cooldown
      while (bIdx < visM) {
        blocks.push({ stage: s, start: t, duration: 2, type: 'B', label: `B${++bIdx}` });
        t += 2;
      }
    }
    const maxEnd = blocks.reduce((acc, b) => Math.max(acc, b.start + b.duration), 1);
    return {
      blocks,
      totalTime: maxEnd,
      bubbleFraction,
      activePeakHint: `峰值激活 O(p)=${p} 个微批次（远优于 GPipe 的 O(m)=${m}）`,
    };
  }

  if (mode === 'interleaved') {
    const v = 2; // Virtual stages per GPU
    const bubbleFraction = (p - 1) / (v * m + p - 1);
    const visM = Math.min(m, 10);
    const totalChunks = visM * v;
    // Each chunk is half duration: F=0.5, B=1.0
    for (let s = 0; s < p; s++) {
      const warmup = Math.min(totalChunks, Math.max(1, p - s));
      let t = s * 0.5;
      let fIdx = 0;
      let bIdx = 0;
      for (let w = 0; w < warmup; w++) {
        blocks.push({ stage: s, start: t, duration: 0.5, type: 'F', label: `F${++fIdx}` });
        t += 0.5;
      }
      const firstBReady = p * 0.5 + 1.0 * (p - 1 - s);
      t = Math.max(t, firstBReady);
      while (fIdx < totalChunks) {
        blocks.push({ stage: s, start: t, duration: 1.0, type: 'B', label: `B${++bIdx}` });
        t += 1.0;
        blocks.push({ stage: s, start: t, duration: 0.5, type: 'F', label: `F${++fIdx}` });
        t += 0.5;
      }
      while (bIdx < totalChunks) {
        blocks.push({ stage: s, start: t, duration: 1.0, type: 'B', label: `B${++bIdx}` });
        t += 1.0;
      }
    }
    const maxEnd = blocks.reduce((acc, b) => Math.max(acc, b.start + b.duration), 1);
    return {
      blocks,
      totalTime: maxEnd,
      bubbleFraction,
      activePeakHint: `每卡切分 v=2 个虚拟段，气泡减半但 P2P 通信翻倍`,
    };
  }

  // Zero-Bubble (ZB-H1): Splits Backward (2u) into B_d (activation grad, 1u) + B_w (weight grad, 1u)
  // W blocks fill cooldown & warmup idle gaps!
  const bubbleFraction = (p - 1) / (3 * m + p - 1);
  const visM = Math.min(m, 10);
  for (let s = 0; s < p; s++) {
    const warmup = Math.min(visM, p - s);
    let t = s;
    let fIdx = 0;
    let bIdx = 0;
    let wIdx = 0;
    for (let w = 0; w < warmup; w++) {
      blocks.push({ stage: s, start: t, duration: 1, type: 'F', label: `F${++fIdx}` });
      t += 1;
    }
    // B_d passes backward at 1u per stage
    const firstBReady = p + (p - 1 - s);
    t = Math.max(t, firstBReady);
    // Steady state: B_d (1u) + W (1u, deferred for later stages) + F (1u)
    const deferW = p - 1 - s; // Keep `deferW` W blocks to pack into cooldown bubble
    while (fIdx < visM) {
      blocks.push({ stage: s, start: t, duration: 1, type: 'B', label: `B${++bIdx}` });
      t += 1;
      if (bIdx - wIdx > deferW) {
        blocks.push({ stage: s, start: t, duration: 1, type: 'W', label: `W${++wIdx}` });
        t += 1;
      }
      blocks.push({ stage: s, start: t, duration: 1, type: 'F', label: `F${++fIdx}` });
      t += 1;
    }
    while (bIdx < visM) {
      blocks.push({ stage: s, start: t, duration: 1, type: 'B', label: `B${++bIdx}` });
      t += 1;
      if (wIdx < bIdx) {
        blocks.push({ stage: s, start: t, duration: 1, type: 'W', label: `W${++wIdx}` });
        t += 1;
      }
    }
    while (wIdx < visM) {
      blocks.push({ stage: s, start: t, duration: 1, type: 'W', label: `W${++wIdx}` });
      t += 1;
    }
  }
  const maxEnd = blocks.reduce((acc, b) => Math.max(acc, b.start + b.duration), 1);
  return {
    blocks,
    totalTime: maxEnd,
    bubbleFraction,
    activePeakHint: '将反向拆为 B(激活梯度) + W(权重梯度)，用 W 填充尾段气泡至趋近于 0',
  };
}

const STAGE_BG_CLASSES = [
  'bg-indigo-100 dark:bg-indigo-950/80 border-indigo-300 dark:border-indigo-700 text-indigo-900 dark:text-indigo-200',
  'bg-teal-100 dark:bg-teal-950/80 border-teal-300 dark:border-teal-700 text-teal-900 dark:text-teal-200',
  'bg-amber-100 dark:bg-amber-950/80 border-amber-300 dark:border-amber-700 text-amber-900 dark:text-amber-200',
  'bg-rose-100 dark:bg-rose-950/80 border-rose-300 dark:border-rose-700 text-rose-900 dark:text-rose-200',
  'bg-sky-100 dark:bg-sky-950/80 border-sky-300 dark:border-sky-700 text-sky-900 dark:text-sky-200',
  'bg-purple-100 dark:bg-purple-950/80 border-purple-300 dark:border-purple-700 text-purple-900 dark:text-purple-200',
  'bg-emerald-100 dark:bg-emerald-950/80 border-emerald-300 dark:border-emerald-700 text-emerald-900 dark:text-emerald-200',
  'bg-orange-100 dark:bg-orange-950/80 border-orange-300 dark:border-orange-700 text-orange-900 dark:text-orange-200',
];

export function DistributedParallelSim() {
  const [clusterSize, setClusterSize] = useState<ClusterSize>(16);
  const [tp, setTp] = useState<number>(4);
  const [pp, setPp] = useState<number>(2);
  const [cp, setCp] = useState<number>(1);
  const [ep, setEp] = useState<number>(4);
  const [zeroMode, setZeroMode] = useState<ZeroMode>('zero2');
  const [enableSp, setEnableSp] = useState<boolean>(true);
  const [ppSchedule, setPpSchedule] = useState<PpSchedule>('1f1b');
  const [microBatches, setMicroBatches] = useState<number>(8);
  const [interconnectId, setInterconnectId] = useState<InterconnectId>('nvlink');
  const [selectedRank, setSelectedRank] = useState<number>(0);

  // Maintain valid factorization TP * PP * CP * DP = clusterSize
  const safeTp = Math.min(tp, clusterSize);
  const maxPp = Math.max(1, Math.floor(clusterSize / safeTp));
  const safePp = Math.min(pp, maxPp);
  const maxCp = Math.max(1, Math.floor(clusterSize / (safeTp * safePp)));
  const safeCp = Math.min(cp, maxCp);
  const dp = Math.max(1, Math.floor(clusterSize / (safeTp * safePp * safeCp)));
  const safeEp = Math.min(ep, clusterSize);

  const interconnect = useMemo(
    () => INTERCONNECTS.find((c) => c.id === interconnectId) ?? INTERCONNECTS[0],
    [interconnectId],
  );

  // Pipeline Gantt Calculation
  const gantt = useMemo(
    () => buildPipelineSchedule(safePp, microBatches, ppSchedule),
    [safePp, microBatches, ppSchedule],
  );

  // Collective Communication Volume & Latency Estimator (Reference 70B Dense / MoE 64 Experts, L=80, h=8192, S=8192, b=1)
  const commStats = useMemo(() => {
    const layers = 80;
    const layersPerStage = layers / safePp;
    const h = 8192;
    const seqLocal = 8192 / safeCp;
    const microBatch = 1;
    const elemBytes = 2; // BF16
    const actTensorBytes = microBatch * seqLocal * h * elemBytes; // ~134 MB at S=8192

    // 1. TP per layer (2x AllReduce in forward + 2x in backward = 4 collectives per layer per micro-batch)
    // With SP: each AllReduce splits into ReduceScatter + AllGather of identical algorithmic volume 2*(TP-1)/TP * Tensor
    const tpFactor = safeTp > 1 ? (2 * (safeTp - 1)) / safeTp : 0;
    const tpPerLayerBytes = tpFactor * actTensorBytes * 4; // Attn + MLP, Fwd + Bwd
    const tpStageTotalMB = (tpPerLayerBytes * layersPerStage) / 1e6;
    // TP always uses intra-node if <= 8, else drops to RDMA if crossing nodes!
    const tpBwGBs = safeTp > 8 ? Math.min(interconnect.bwGBs, 45) : interconnect.bwGBs;
    const tpLatencyMs =
      safeTp > 1
        ? (tpStageTotalMB / 1000 / tpBwGBs) * 1000 +
          (layersPerStage * 4 * interconnect.latencyUs) / 1000
        : 0;

    // 2. DP / ZeRO collective per optimizer step (70B weights partitioned across TP*PP)
    const stageParams = (70e9 / (safeTp * safePp));
    const stageParamBytes = stageParams * elemBytes; // BF16
    const dpFactor = dp > 1 ? (dp - 1) / dp : 0;
    // DDP AllReduce: 2*Psi*(dp-1)/dp; ZeRO-1/2: RS(1) + AG(1) = 2*Psi; ZeRO-3: AG_fwd + AG_bwd + RS_bwd = 3*Psi
    const zeroMultiplier = zeroMode === 'zero3' ? 3 : 2;
    const dpStepMB = (zeroMultiplier * dpFactor * stageParamBytes) / 1e6;
    const dpBwGBs = clusterSize > 8 ? Math.min(interconnect.bwGBs, 45) : interconnect.bwGBs;
    const dpLatencyMs =
      dp > 1 ? (dpStepMB / 1000 / dpBwGBs) * 1000 + (interconnect.latencyUs * 8) / 1000 : 0;

    // 3. CP RingAttention P2P KV exchange across CP ring
    const kvShardBytes = microBatch * seqLocal * (8 * 128 * 2) * elemBytes; // GQA 8 KV heads
    const cpTotalMB =
      safeCp > 1 ? ((safeCp - 1) * kvShardBytes * layersPerStage * 2) / 1e6 : 0;
    const cpLatencyMs = safeCp > 1 ? (cpTotalMB / 1000 / interconnect.bwGBs) * 1000 : 0;

    // 4. MoE EP AllToAll (Top-2 routing, Dispatch + Combine, Fwd + Bwd)
    const topK = 2;
    const epFactor = safeEp > 1 ? (safeEp - 1) / safeEp : 0;
    const epPerLayerBytes = 4 * epFactor * (microBatch * seqLocal * topK * h * elemBytes);
    const epTotalMB = (epPerLayerBytes * (layersPerStage * 0.5)) / 1e6; // Every other layer MoE
    const epLatencyMs =
      safeEp > 1
        ? (epTotalMB / 1000 / interconnect.bwGBs) * 1000 +
          (layersPerStage * 2 * interconnect.latencyUs) / 1000
        : 0;

    const maxLat = Math.max(tpLatencyMs, dpLatencyMs, cpLatencyMs, epLatencyMs, 1);

    // Per-GPU sharding ratios
    const weightDivisor = safeTp * safePp * (zeroMode === 'zero3' ? dp : 1);
    const optDivisor = safeTp * safePp * (zeroMode !== 'ddp' ? dp : 1);
    const actSeqDivisor = safeCp * (enableSp ? safeTp : 1);
    const expertsPerGpu = Math.round(64 / safeEp);

    return {
      tpStageTotalMB,
      tpLatencyMs,
      dpStepMB,
      dpLatencyMs,
      cpTotalMB,
      cpLatencyMs,
      epTotalMB,
      epLatencyMs,
      maxLat,
      weightDivisor,
      optDivisor,
      actSeqDivisor,
      expertsPerGpu,
    };
  }, [safeTp, safePp, safeCp, dp, safeEp, zeroMode, enableSp, interconnect, clusterSize]);

  // Decode selected rank's 4D coordinate (DP, PP, CP, TP)
  const clampedRank = Math.min(selectedRank, clusterSize - 1);
  const rankCoord = useMemo(() => {
    const tpIdx = clampedRank % safeTp;
    const cpIdx = Math.floor(clampedRank / safeTp) % safeCp;
    const ppIdx = Math.floor(clampedRank / (safeTp * safeCp)) % safePp;
    const dpIdx = Math.floor(clampedRank / (safeTp * safeCp * safePp));
    const epIdx = clampedRank % safeEp;
    const nodeIdx = Math.floor(clampedRank / 8);
    return { tpIdx, cpIdx, ppIdx, dpIdx, epIdx, nodeIdx };
  }, [clampedRank, safeTp, safeCp, safePp, safeEp]);

  const tpWarning =
    (safeTp > 8 && '⚠️ TP > 8 跨越机内 NVLink 边界，每层 AllReduce 将退化至 RDMA 带宽！') ||
    (safeTp > 1 &&
      interconnectId !== 'nvlink' &&
      `⚠️ 当前在 ${interconnect.shortName} 上开启 TP=${safeTp}，每层 4 次集合通信延迟将显著拖慢吞吐！`) ||
    null;

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-lg bg-indigo-50 dark:bg-indigo-950/70 text-indigo-700 dark:text-indigo-300 border border-indigo-200/70 dark:border-indigo-800/60">
            <Network className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-zinc-900 dark:text-slate-100 leading-tight">
              多卡 4D/5D 并行切分、流水线气泡与集合通信模拟器
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400 mt-0.5">
              联动探索 DP/ZeRO/FSDP、TP+SP、PP (1F1B / Interleaved / Zero-Bubble)、CP 与 MoE EP
            </p>
          </div>
        </div>
        <span className="text-xs font-mono font-semibold px-2.5 py-1 rounded-full bg-zinc-100 dark:bg-slate-800 text-zinc-800 dark:text-slate-200 border border-zinc-200 dark:border-slate-700 tabular-nums">
          TP{safeTp} × PP{safePp} × CP{safeCp} × DP{dp} = {clusterSize} GPUs
        </span>
      </div>

      {/* Challenge Prompt */}
      <div className="mx-5 mt-4 px-3.5 py-2.5 rounded-xl bg-amber-50/80 dark:bg-amber-950/30 border border-amber-200/80 dark:border-amber-800/50 flex items-start gap-2.5 text-xs text-amber-900 dark:text-amber-200">
        <Lightbulb className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div>
          <span className="font-semibold">动手试一试：</span>
          先设 <span className="font-mono font-semibold">PP=4, M=4</span> 观察 1F1B 高达{' '}
          <span className="font-mono">42.9%</span> 的流水线气泡，再切换{' '}
          <span className="font-mono font-semibold">Interleaved / Zero-Bubble</span> 或把{' '}
          <span className="font-mono font-semibold">M</span> 拉到 16 看气泡骤降；接着把互联从{' '}
          <span className="font-mono font-semibold">NVLink</span> 切到{' '}
          <span className="font-mono font-semibold">PCIe Gen5</span>，感受 TP 通信延迟暴涨！
        </div>
      </div>

      <div className="p-5 space-y-5">
        {/* Controls Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 p-3.5 rounded-xl bg-zinc-50/90 dark:bg-slate-950/60 border border-zinc-200/80 dark:border-slate-800 text-xs">
          {/* Cluster Size & Interconnect */}
          <div className="lg:col-span-5 space-y-2.5">
            <div>
              <div className="text-zinc-600 dark:text-slate-400 mb-1 font-medium">集群规模 (GPUs)</div>
              <div className="flex gap-1.5">
                {([4, 8, 16, 64] as ClusterSize[]).map((sz) => (
                  <button
                    key={sz}
                    type="button"
                    onClick={() => setClusterSize(sz)}
                    className={`flex-1 py-1.5 rounded-lg font-mono font-semibold border transition-colors ${
                      clusterSize === sz
                        ? 'bg-indigo-600 text-white border-indigo-600'
                        : 'bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700'
                    }`}
                  >
                    {sz} 卡
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="text-zinc-600 dark:text-slate-400 mb-1 font-medium">卡间互联带宽</div>
              <div className="grid grid-cols-3 gap-1.5">
                {INTERCONNECTS.map((ic) => (
                  <button
                    key={ic.id}
                    type="button"
                    onClick={() => setInterconnectId(ic.id)}
                    className={`py-1.5 px-1.5 rounded-lg text-[11px] font-medium border text-center transition-colors ${
                      interconnectId === ic.id
                        ? 'bg-zinc-900 dark:bg-slate-100 text-white dark:text-slate-900 border-zinc-900 dark:border-slate-100'
                        : 'bg-white dark:bg-slate-800 text-zinc-700 dark:text-slate-300 border-zinc-200 dark:border-slate-700'
                    }`}
                  >
                    {ic.id === 'nvlink' ? 'NVLink 900G' : ic.id === 'pcie5' ? 'PCIe5 64G' : 'RDMA 400G'}
                  </button>
                ))}
              </div>
              <p className="text-[10.5px] text-zinc-500 dark:text-slate-400 mt-1">
                {interconnect.note}
              </p>
            </div>
          </div>

          {/* Parallel Degrees */}
          <div className="lg:col-span-4 grid grid-cols-2 gap-2.5">
            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-zinc-600 dark:text-slate-400">TP 张量并行</span>
                <span className="font-mono font-bold text-indigo-700 dark:text-indigo-300">{safeTp}</span>
              </div>
              <select
                value={safeTp}
                onChange={(e) => setTp(Number(e.target.value))}
                className="w-full py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {[1, 2, 4, 8].filter((v) => v <= clusterSize).map((v) => (
                  <option key={v} value={v}>TP = {v}</option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-zinc-600 dark:text-slate-400">PP 流水线</span>
                <span className="font-mono font-bold text-teal-700 dark:text-teal-300">{safePp}</span>
              </div>
              <select
                value={safePp}
                onChange={(e) => setPp(Number(e.target.value))}
                className="w-full py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {[1, 2, 4, 8].filter((v) => v <= maxPp).map((v) => (
                  <option key={v} value={v}>PP = {v}</option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-zinc-600 dark:text-slate-400">CP RingAttn</span>
                <span className="font-mono font-bold text-sky-700 dark:text-sky-300">{safeCp}</span>
              </div>
              <select
                value={safeCp}
                onChange={(e) => setCp(Number(e.target.value))}
                className="w-full py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {[1, 2, 4].filter((v) => v <= maxCp).map((v) => (
                  <option key={v} value={v}>CP = {v}</option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-zinc-600 dark:text-slate-400">MoE EP 专家</span>
                <span className="font-mono font-bold text-amber-700 dark:text-amber-300">{safeEp}</span>
              </div>
              <select
                value={safeEp}
                onChange={(e) => setEp(Number(e.target.value))}
                className="w-full py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                {[1, 2, 4, 8].filter((v) => v <= clusterSize).map((v) => (
                  <option key={v} value={v}>{v === 1 ? 'EP = 1 (无)' : `EP = ${v}`}</option>
                ))}
              </select>
            </label>
          </div>

          {/* ZeRO / SP / Micro-batches */}
          <div className="lg:col-span-3 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-zinc-600 dark:text-slate-400 font-medium">DP={dp} 策略</span>
              <select
                value={zeroMode}
                onChange={(e) => setZeroMode(e.target.value as ZeroMode)}
                className="py-1 px-2 rounded-md font-mono bg-white dark:bg-slate-800 border border-zinc-200 dark:border-slate-700 text-zinc-800 dark:text-slate-200"
              >
                <option value="ddp">DDP (AllReduce)</option>
                <option value="zero1">ZeRO-1 (分片优化器)</option>
                <option value="zero2">ZeRO-2 (OS+梯度)</option>
                <option value="zero3">ZeRO-3 / FSDP</option>
              </select>
            </div>

            <label className="flex items-center justify-between cursor-pointer select-none">
              <span className="text-zinc-600 dark:text-slate-400">TP+SP 序列并行</span>
              <input
                type="checkbox"
                checked={enableSp}
                onChange={(e) => setEnableSp(e.target.checked)}
                className="rounded accent-indigo-600"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between">
                <span className="text-zinc-600 dark:text-slate-400">Micro-batches M</span>
                <span className="font-mono font-bold text-zinc-900 dark:text-slate-100 tabular-nums">
                  {microBatches}
                </span>
              </div>
              <input
                type="range"
                min={2}
                max={32}
                step={1}
                value={microBatches}
                onChange={(e) => setMicroBatches(Number(e.target.value))}
                className="w-full accent-teal-600 cursor-pointer"
              />
            </label>
          </div>
        </div>

        {tpWarning && (
          <div className="px-3.5 py-2 rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-900 text-xs text-rose-700 dark:text-rose-300 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            {tpWarning}
          </div>
        )}

        {/* GPU Sharding Grid & Rank Inspector */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-7 rounded-xl border border-zinc-200 dark:border-slate-800 bg-[#FAF9F6] dark:bg-slate-950 p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-zinc-800 dark:text-slate-200 inline-flex items-center gap-1.5">
                <Server className="w-3.5 h-3.5 text-indigo-600 dark:text-indigo-400" />
                GPU 集群拓扑与分片视图（按 PP Stage 着色，点击任意卡检查）
              </span>
              <span className="text-[11px] font-mono text-zinc-500 dark:text-slate-400">
                {clusterSize <= 8 ? '单机内' : `${clusterSize / 8} 节点 × 8 卡`}
              </span>
            </div>

            <div
              className={`grid gap-1.5 ${
                clusterSize === 4
                  ? 'grid-cols-4'
                  : clusterSize === 8
                    ? 'grid-cols-4 sm:grid-cols-8'
                    : 'grid-cols-8'
              }`}
            >
              {Array.from({ length: clusterSize }).map((_, rank) => {
                const rTp = rank % safeTp;
                const rPp = Math.floor(rank / (safeTp * safeCp)) % safePp;
                const isSelected = rank === clampedRank;
                const stageStyle = STAGE_BG_CLASSES[rPp % STAGE_BG_CLASSES.length];
                return (
                  <button
                    key={rank}
                    type="button"
                    onClick={() => setSelectedRank(rank)}
                    className={`rounded-md border px-1 py-1.5 text-center transition-all font-mono ${stageStyle} ${
                      isSelected ? 'ring-2 ring-zinc-900 dark:ring-white scale-[1.03]' : 'opacity-90 hover:opacity-100'
                    }`}
                  >
                    <div className="text-[10px] font-bold leading-none">G{rank}</div>
                    <div className="text-[8.5px] opacity-80 mt-0.5 leading-none">
                      P{rPp}·T{rTp}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Selected GPU Rank Sharding Details */}
          <div className="lg:col-span-5 rounded-xl border border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 p-3.5 flex flex-col justify-between gap-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-zinc-900 dark:text-slate-100 font-mono">
                GPU Rank #{clampedRank} (Node {rankCoord.nodeIdx})
              </span>
              <span className="text-[10.5px] font-mono px-2 py-0.5 rounded bg-indigo-100 dark:bg-indigo-950 text-indigo-700 dark:text-indigo-300">
                DP{rankCoord.dpIdx} · PP{rankCoord.ppIdx} · CP{rankCoord.cpIdx} · TP{rankCoord.tpIdx}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-[11px] tabular-nums">
              <div className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-zinc-200/80 dark:border-slate-800">
                <div className="text-zinc-500 dark:text-slate-400">单卡权重切片</div>
                <div className="font-mono font-bold text-zinc-900 dark:text-slate-100 mt-0.5">
                  1 / {commStats.weightDivisor} 权重
                </div>
              </div>
              <div className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-zinc-200/80 dark:border-slate-800">
                <div className="text-zinc-500 dark:text-slate-400">优化器状态切片</div>
                <div className="font-mono font-bold text-zinc-900 dark:text-slate-100 mt-0.5">
                  1 / {commStats.optDivisor} 状态
                </div>
              </div>
              <div className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-zinc-200/80 dark:border-slate-800">
                <div className="text-zinc-500 dark:text-slate-400">序列 / KV 分片</div>
                <div className="font-mono font-bold text-teal-700 dark:text-teal-300 mt-0.5">
                  KV 1/{safeCp} · Act 1/{commStats.actSeqDivisor}
                </div>
              </div>
              <div className="p-2 rounded-lg bg-white dark:bg-slate-900 border border-zinc-200/80 dark:border-slate-800">
                <div className="text-zinc-500 dark:text-slate-400">MoE 专家驻留</div>
                <div className="font-mono font-bold text-amber-700 dark:text-amber-300 mt-0.5">
                  {safeEp > 1 ? `${commStats.expertsPerGpu} / 64 专家 (EP#${rankCoord.epIdx})` : 'Dense / 全部专家'}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* PP Timeline Gantt Chart + Collective Comm Latency */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* PP Gantt SVG */}
          <div className="lg:col-span-7 rounded-xl border border-zinc-200 dark:border-slate-800 bg-[#FAF9F6] dark:bg-slate-950 p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-zinc-800 dark:text-slate-200">
                流水线并行 (PP={safePp}, M={microBatches}) 调度甘特图
              </div>
              <div className="flex items-center gap-1">
                {(
                  [
                    ['1f1b', '1F1B'],
                    ['interleaved', 'Interleaved'],
                    ['zero-bubble', 'Zero-Bubble'],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setPpSchedule(key)}
                    className={`px-2 py-0.5 rounded text-[11px] font-medium border ${
                      ppSchedule === key
                        ? 'bg-teal-700 dark:bg-teal-600 text-white border-teal-700 dark:border-teal-600'
                        : 'bg-white dark:bg-slate-900 text-zinc-600 dark:text-slate-400 border-zinc-200 dark:border-slate-700'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <svg
              viewBox={`0 0 540 ${Math.max(115, safePp * 28 + 30)}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="Pipeline Parallelism Gantt Chart"
            >
              <defs>
                <pattern
                  id="bubbleHatch"
                  width="6"
                  height="6"
                  patternUnits="userSpaceOnUse"
                  patternTransform="rotate(45)"
                >
                  <line
                    x1="0"
                    y1="0"
                    x2="0"
                    y2="6"
                    className="stroke-amber-400/35 dark:stroke-amber-500/25"
                    strokeWidth="2"
                  />
                </pattern>
              </defs>

              {Array.from({ length: safePp }).map((_, s) => {
                const y = 12 + s * 26;
                return (
                  <g key={`row-${s}`}>
                    <text
                      x={4}
                      y={y + 14}
                      className="fill-zinc-600 dark:fill-slate-400 text-[10px] font-mono font-semibold"
                    >
                      S{s}
                    </text>
                    {/* Background bubble hatch track */}
                    <rect
                      x={28}
                      y={y}
                      width={502}
                      height={20}
                      rx={3}
                      fill="url(#bubbleHatch)"
                      className="stroke-zinc-200 dark:stroke-slate-800"
                    />
                  </g>
                );
              })}

              {gantt.blocks.map((blk, idx) => {
                const x = 28 + (blk.start / gantt.totalTime) * 502;
                const w = Math.max(2, (blk.duration / gantt.totalTime) * 502 - 1);
                const y = 12 + blk.stage * 26;
                const fillClass =
                  blk.type === 'F'
                    ? 'fill-indigo-600 dark:fill-indigo-500'
                    : blk.type === 'B'
                      ? 'fill-teal-600 dark:fill-teal-500'
                      : 'fill-emerald-500 dark:fill-emerald-400';
                return (
                  <g key={`blk-${idx}`}>
                    <rect x={x} y={y + 1} width={w} height={18} rx={2.5} className={fillClass} />
                    {w >= 14 && (
                      <text
                        x={x + w / 2}
                        y={y + 13}
                        textAnchor="middle"
                        className="fill-white dark:fill-slate-950 text-[8px] font-mono font-bold"
                      >
                        {blk.label}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>

            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] tabular-nums">
              <div className="flex items-center gap-3 text-zinc-600 dark:text-slate-400">
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded-sm bg-indigo-600" /> Forward
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-2.5 rounded-sm bg-teal-600" /> Backward {ppSchedule === 'zero-bubble' ? '(B_d)' : ''}
                </span>
                {ppSchedule === 'zero-bubble' && (
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500" /> Weight Grad (W)
                  </span>
                )}
              </div>
              <span className="font-mono font-bold text-amber-700 dark:text-amber-300">
                理论气泡率 = {(gantt.bubbleFraction * 100).toFixed(1)}%
              </span>
            </div>
            <p className="text-[11px] text-zinc-500 dark:text-slate-400">
              {gantt.activePeakHint}
              {safePp > 1 && ppSchedule === '1f1b' && ` · 公式 (p-1)/(m+p-1) = ${safePp - 1}/${microBatches + safePp - 1}`}
              {safePp > 1 && ppSchedule === 'interleaved' && ` · 公式 (p-1)/(2m+p-1) = ${safePp - 1}/${2 * microBatches + safePp - 1}`}
              {safePp > 1 && ppSchedule === 'zero-bubble' && ` · 近似 (p-1)/(3m+p-1) = ${safePp - 1}/${3 * microBatches + safePp - 1}`}
            </p>
          </div>

          {/* Collective Communication Estimator */}
          <div className="lg:col-span-5 rounded-xl border border-zinc-200 dark:border-slate-800 bg-zinc-50/70 dark:bg-slate-950/60 p-3.5 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-zinc-800 dark:text-slate-200 inline-flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-teal-600 dark:text-teal-400" />
                集合通信量与延迟估算 (70B, S=8K)
              </span>
              <span className="text-[10.5px] font-mono text-zinc-500 dark:text-slate-400">
                {interconnect.shortName}
              </span>
            </div>

            <div className="space-y-2.5 text-[11px] tabular-nums">
              {[
                {
                  name: enableSp ? 'TP+SP (RS + AG)' : 'TP (AllReduce)',
                  volMB: commStats.tpStageTotalMB,
                  latMs: commStats.tpLatencyMs,
                  color: 'bg-indigo-600 dark:bg-indigo-500',
                  sub:
                    safeTp > 1
                      ? enableSp
                        ? '总流量与 AllReduce 等价，但激活显存降为 1/TP 且支持通信重叠'
                        : '每层 4 次阻塞 AllReduce，LayerNorm 激活在卡间冗余'
                      : 'TP=1 无张量切分通信',
                },
                {
                  name: `DP (${zeroMode.toUpperCase()})`,
                  volMB: commStats.dpStepMB,
                  latMs: commStats.dpLatencyMs,
                  color: 'bg-teal-600 dark:bg-teal-400',
                  sub:
                    dp > 1
                      ? zeroMode === 'zero3'
                        ? 'FSDP/ZeRO-3 需 3Ψ 通信 (前/反向 AG + 反向 RS)'
                        : '每步 2Ψ 梯度同步（可与反向计算高度 Overlap）'
                      : 'DP=1 无数据并行同步',
                },
                {
                  name: 'MoE EP (AllToAll)',
                  volMB: commStats.epTotalMB,
                  latMs: commStats.epLatencyMs,
                  color: 'bg-amber-500 dark:bg-amber-400',
                  sub:
                    safeEp > 1
                      ? `Top-2 路由 Dispatch + Combine，跨 ${safeEp} 卡全交换`
                      : 'EP=1 未启用专家并行',
                },
                {
                  name: 'CP (RingAttn P2P)',
                  volMB: commStats.cpTotalMB,
                  latMs: commStats.cpLatencyMs,
                  color: 'bg-sky-500 dark:bg-sky-400',
                  sub:
                    safeCp > 1
                      ? '环形传递 KV 分块，易被 FlashAttention 长计算完全掩盖'
                      : 'CP=1 未切分序列上下文',
                },
              ].map((item) => (
                <div key={item.name} className="space-y-1">
                  <div className="flex justify-between items-baseline">
                    <span className="font-semibold text-zinc-800 dark:text-slate-200">
                      {item.name}
                    </span>
                    <span className="font-mono text-zinc-700 dark:text-slate-300">
                      {item.volMB >= 1000
                        ? `${(item.volMB / 1000).toFixed(2)} GB`
                        : `${item.volMB.toFixed(0)} MB`}{' '}
                      · <strong>{item.latMs.toFixed(1)} ms</strong>
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-zinc-200 dark:bg-slate-800 overflow-hidden">
                    <div
                      style={{
                        width: `${
                          item.latMs > 0
                            ? Math.max(4, (item.latMs / commStats.maxLat) * 100)
                            : 0
                        }%`,
                      }}
                      className={`h-full rounded-full transition-all duration-300 ${item.color}`}
                    />
                  </div>
                  <div className="text-[10px] text-zinc-500 dark:text-slate-400">{item.sub}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
