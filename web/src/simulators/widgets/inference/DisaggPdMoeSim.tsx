import { useState, useMemo } from 'react';
import {
  Server,
  Network,
  Scale,
  ArrowRight,
  Zap,
  AlertTriangle,
  CheckCircle2,
  Lightbulb,
  BarChart3,
} from 'lucide-react';

type WorkbenchTab = 'pd' | 'moe';
type ClusterPresetId = 'rtx_pro_8' | 'h100_8' | 'h100_16';
type InterconnectId = 'nvlink' | 'ib_ndr' | 'pcie5' | 'roce100';
type KvArchId = 'gqa' | 'mla';

interface ClusterSpec {
  id: ClusterPresetId;
  name: string;
  gpus: number;
  vramGB: number;
  effPrefillTflops: number; // effective FP8 TFLOPS (MFU-adjusted)
  effBwTBps: number; // effective HBM/GDDR7 bandwidth TB/s
}

const CLUSTERS: Record<ClusterPresetId, ClusterSpec> = {
  rtx_pro_8: {
    id: 'rtx_pro_8',
    name: '8× RTX PRO 6000 (96GB)',
    gpus: 8,
    vramGB: 96,
    effPrefillTflops: 520,
    effBwTBps: 1.38,
  },
  h100_8: {
    id: 'h100_8',
    name: '8× H100 SXM (80GB)',
    gpus: 8,
    vramGB: 80,
    effPrefillTflops: 1020,
    effBwTBps: 2.55,
  },
  h100_16: {
    id: 'h100_16',
    name: '16× H100 SXM (80GB)',
    gpus: 16,
    vramGB: 80,
    effPrefillTflops: 1020,
    effBwTBps: 2.55,
  },
};

interface InterconnectSpec {
  id: InterconnectId;
  label: string;
  bwGBps: number;
  baseRttMs: number;
}

const INTERCONNECTS: Record<InterconnectId, InterconnectSpec> = {
  nvlink: { id: 'nvlink', label: 'NVLink 4/5 (450 GB/s)', bwGBps: 450, baseRttMs: 0.15 },
  pcie5: { id: 'pcie5', label: 'PCIe Gen5 (64 GB/s)', bwGBps: 64, baseRttMs: 0.35 },
  ib_ndr: { id: 'ib_ndr', label: 'IB NDR RDMA (50 GB/s)', bwGBps: 50, baseRttMs: 0.6 },
  roce100: { id: 'roce100', label: '100GbE RoCE (12.5 GB/s)', bwGBps: 12.5, baseRttMs: 1.2 },
};

// Workload baseline: 32B FP8 model (32GB weights, 64 GFLOP/tok)
const MODEL_WEIGHTS_GB = 32;
const FLOPS_PER_TOK = 64e9;

interface PdRatioPoint {
  pGpus: number;
  dGpus: number;
  prefillRps: number;
  decodeRps: number;
  goodputRps: number;
}

interface PdEval {
  kvSizeMB: number;
  prefillComputeMs: number;
  kvTransferMs: number;
  ttftTotalMs: number;
  ttftMet: boolean;
  tpotActualMs: number;
  tpotMet: boolean;
  maxBatchPerD: number;
  colocatedGoodputRps: number;
  currentGoodputRps: number;
  optimalP: number;
  optimalD: number;
  optimalGoodputRps: number;
  goodputGainVsColoc: number;
  bottleneck: 'prefill' | 'decode' | 'balanced' | 'sla_fail';
  sweep: PdRatioPoint[];
}

function evaluatePd(
  cluster: ClusterSpec,
  inputLen: number,
  outputLen: number,
  ttftSlaMs: number,
  tpotSlaMs: number,
  interconnect: InterconnectSpec,
  kvArch: KvArchId,
  selectedP: number,
): PdEval {
  // KV Cache bytes per token (GQA-8 32B-class ~ 160 KB/tok, MLA ~ 36 KB/tok)
  const kvKBPerTok = kvArch === 'gqa' ? 160 : 36;
  const kvSizeMB = (inputLen * kvKBPerTok) / 1024;
  const kvSizeGB = kvSizeMB / 1024;

  // 1 P-GPU prefill time for 1 request (ms)
  const prefillComputeMs = ((inputLen * FLOPS_PER_TOK) / (cluster.effPrefillTflops * 1e12)) * 1000;
  // KV transfer latency (ms)
  const kvTransferMs = (kvSizeGB / interconnect.bwGBps) * 1000 + interconnect.baseRttMs;
  const ttftTotalMs = prefillComputeMs + kvTransferMs;
  const ttftMet = ttftTotalMs <= ttftSlaMs;

  // 1 P-GPU sustainable RPS under TTFT SLA headroom (queueing margin ~ 0.85 utilization if SLA allows)
  const ttftHeadroomFactor = ttftMet
    ? Math.min(0.92, Math.max(0.35, 1 - ttftTotalMs / (ttftSlaMs * 1.45)))
    : 0.15;
  const singlePGpuRps = (1000 / Math.max(1, prefillComputeMs)) * ttftHeadroomFactor;

  // 1 D-GPU decode capacity under TPOT SLA and KV VRAM limit
  const baseWeightReadMs = (MODEL_WEIGHTS_GB / (cluster.effBwTBps * 1000)) * 1000;
  const avgCtxLen = inputLen + outputLen * 0.5;
  const kvPerActiveReqGB = (avgCtxLen * kvKBPerTok) / (1024 * 1024);
  const kvReadMsPerReq = (kvPerActiveReqGB / (cluster.effBwTBps * 1000)) * 1000;

  const availKvVramGB = Math.max(4, cluster.vramGB - MODEL_WEIGHTS_GB - 4);
  const vramMaxBatch = Math.max(1, Math.floor(availKvVramGB / Math.max(0.01, kvPerActiveReqGB)));

  const tpotMet = baseWeightReadMs < tpotSlaMs;
  const slaMaxBatch = tpotMet
    ? Math.max(1, Math.floor((tpotSlaMs - baseWeightReadMs) / Math.max(0.05, kvReadMsPerReq)))
    : 1;

  const maxBatchPerD = Math.min(vramMaxBatch, slaMaxBatch, 256);
  const tpotActualMs = baseWeightReadMs + maxBatchPerD * kvReadMsPerReq;
  const singleDGpuRps = tpotMet
    ? maxBatchPerD / ((outputLen * tpotActualMs) / 1000)
    : (maxBatchPerD / ((outputLen * tpotActualMs) / 1000)) * 0.2;

  // Sweep all P : D splits
  const sweep: PdRatioPoint[] = [];
  let optimalP = 1;
  let optimalGoodputRps = -1;

  for (let p = 1; p < cluster.gpus; p++) {
    const d = cluster.gpus - p;
    const prefillRps = p * singlePGpuRps;
    const decodeRps = d * singleDGpuRps;
    const goodputRps = ttftMet && tpotMet ? Math.min(prefillRps, decodeRps) : Math.min(prefillRps, decodeRps) * 0.25;
    sweep.push({ pGpus: p, dGpus: d, prefillRps, decodeRps, goodputRps });
    if (goodputRps > optimalGoodputRps) {
      optimalGoodputRps = goodputRps;
      optimalP = p;
    }
  }

  const clampedP = Math.max(1, Math.min(cluster.gpus - 1, selectedP));
  const currentPoint = sweep.find((s) => s.pGpus === clampedP) ?? sweep[0];

  // Colocated baseline across all N GPUs:
  // Every GPU splits time between Prefill & Decode AND suffers severe Prefill-Decode interference
  // (long prefills stall in-flight decode tokens, forcing conservative throttling to preserve TPOT SLA)
  const colocRawPerGpuRps = 1 / (1 / Math.max(0.01, singlePGpuRps) + 1 / Math.max(0.01, singleDGpuRps));
  const interferenceSeverity = Math.min(0.68, Math.max(0.28, prefillComputeMs / (tpotSlaMs * 16)));
  const colocatedGoodputRps =
    cluster.gpus * colocRawPerGpuRps * (1 - interferenceSeverity) * (ttftMet && tpotMet ? 1 : 0.25);

  const goodputGainVsColoc =
    colocatedGoodputRps > 0 ? currentPoint.goodputRps / colocatedGoodputRps : 1.0;

  let bottleneck: PdEval['bottleneck'] = 'balanced';
  if (!ttftMet || !tpotMet) {
    bottleneck = 'sla_fail';
  } else if (currentPoint.prefillRps < currentPoint.decodeRps * 0.92) {
    bottleneck = 'prefill';
  } else if (currentPoint.decodeRps < currentPoint.prefillRps * 0.92) {
    bottleneck = 'decode';
  }

  return {
    kvSizeMB,
    prefillComputeMs,
    kvTransferMs,
    ttftTotalMs,
    ttftMet,
    tpotActualMs,
    tpotMet,
    maxBatchPerD,
    colocatedGoodputRps,
    currentGoodputRps: currentPoint.goodputRps,
    optimalP,
    optimalD: cluster.gpus - optimalP,
    optimalGoodputRps,
    goodputGainVsColoc,
    bottleneck,
    sweep,
  };
}

// ---------------- Tab 2: MoE EP & EPLB Model ----------------

interface MoeEval {
  baselineRankLoads: number[];
  eplbRankLoads: number[];
  idealAvgLoad: number;
  baseImbalance: number;
  eplbImbalance: number;
  top5PctShare: number;
  allToAllMB: number;
  allToAllMs: number;
  baseComputeMs: number;
  eplbComputeMs: number;
  idealComputeMs: number;
  baseTotalMs: number;
  eplbTotalMs: number;
  eplbLatencyDropPct: number;
  hotExpertReplicas: { expertId: number; replicas: number; loadSharePct: number }[];
}

function evaluateMoe(
  numExperts: number,
  topK: number,
  epDegree: number,
  zipfTheta: number,
  interconnect: 'nvlink' | 'ib_ndr',
  eplbEnabled: boolean,
  redundantSlots: number,
): MoeEval {
  const batchTokens = 2048; // Tokens in a micro-batch across EP group
  const totalDispatched = batchTokens * topK;

  // Zipf weights over experts 0..E-1
  const rawWeights = Array.from({ length: numExperts }, (_, i) => Math.pow(i + 1, -zipfTheta));
  const weightSum = rawWeights.reduce((a, b) => a + b, 0);
  const expertLoads = rawWeights.map((w) => (w / weightSum) * totalDispatched);

  const top5Count = Math.max(1, Math.round(numExperts * 0.05));
  const top5PctShare =
    (expertLoads.slice(0, top5Count).reduce((a, b) => a + b, 0) / totalDispatched) * 100;

  // Baseline EP placement: static contiguous partition (experts 0..E/EP-1 on GPU 0, etc.)
  // Reflects unmitigated domain hot-spot drift onto a subset of EP ranks
  const expertsPerRank = Math.floor(numExperts / epDegree);
  const baselineRankLoads = new Array<number>(epDegree).fill(0);
  for (let e = 0; e < numExperts; e++) {
    const rank = Math.min(epDegree - 1, Math.floor(e / expertsPerRank));
    baselineRankLoads[rank] += expertLoads[e];
  }

  // DeepSeek EPLB Algorithm:
  // 1) Greedy hot-expert replication across `redundantSlots` extra physical slots
  const replicas = new Array<number>(numExperts).fill(1);
  const activeRedundant = eplbEnabled ? redundantSlots : 0;
  for (let r = 0; r < activeRedundant; r++) {
    let hottest = 0;
    let maxPerRep = -1;
    for (let e = 0; e < numExperts; e++) {
      const perRep = expertLoads[e] / replicas[e];
      if (perRep > maxPerRep) {
        maxPerRep = perRep;
        hottest = e;
      }
    }
    replicas[hottest] += 1;
  }

  // 2) LPT bin-packing of all (E + R) physical expert slots onto EP ranks
  const physicalSlots: number[] = [];
  for (let e = 0; e < numExperts; e++) {
    const perRep = expertLoads[e] / replicas[e];
    for (let rep = 0; rep < replicas[e]; rep++) {
      physicalSlots.push(perRep);
    }
  }
  physicalSlots.sort((a, b) => b - a);

  const eplbRankLoads = new Array<number>(epDegree).fill(0);
  const rankSlotCounts = new Array<number>(epDegree).fill(0);
  const maxSlotsPerRank = Math.ceil(physicalSlots.length / epDegree);

  for (const slotLoad of physicalSlots) {
    let bestRank = 0;
    let bestVal = Infinity;
    for (let rk = 0; rk < epDegree; rk++) {
      if (rankSlotCounts[rk] >= maxSlotsPerRank) continue;
      if (eplbRankLoads[rk] < bestVal) {
        bestVal = eplbRankLoads[rk];
        bestRank = rk;
      }
    }
    eplbRankLoads[bestRank] += slotLoad;
    rankSlotCounts[bestRank] += 1;
  }

  const idealAvgLoad = totalDispatched / epDegree;
  const baseMax = Math.max(...baselineRankLoads);
  const eplbMax = Math.max(...eplbRankLoads);
  const baseImbalance = idealAvgLoad > 0 ? baseMax / idealAvgLoad : 1;
  const eplbImbalance = idealAvgLoad > 0 ? eplbMax / idealAvgLoad : 1;

  // Compute & AllToAll Latency Model (DeepSeek-V3 scale hidden=7168, expert FFN ~0.00055 ms/token)
  const hiddenDim = 7168;
  const msPerExpertToken = 0.00062;
  const idealComputeMs = idealAvgLoad * msPerExpertToken;
  const baseComputeMs = baseMax * msPerExpertToken;
  const eplbComputeMs = eplbMax * msPerExpertToken;

  // Dispatch (FP8 = 1B) + Combine (BF16 = 2B) = 3 bytes/elem across remote ranks (EP-1)/EP
  const perRankDispatched = (batchTokens / epDegree) * topK;
  const allToAllBytes = perRankDispatched * hiddenDim * 3 * ((epDegree - 1) / epDegree);
  const allToAllMB = allToAllBytes / (1024 * 1024);

  const effBwGBps = interconnect === 'nvlink' ? 320 : 42;
  const baseFabricRtt = interconnect === 'nvlink' ? 0.08 : 0.35;
  const allToAllMs = (allToAllBytes / (effBwGBps * 1e9)) * 1000 + baseFabricRtt;

  // Dual-microbatch overlap hides ~35% of AllToAll behind compute
  const baseTotalMs = baseComputeMs + allToAllMs * 0.65;
  const eplbTotalMs = eplbComputeMs + allToAllMs * 0.65;
  const eplbLatencyDropPct =
    baseTotalMs > 0 ? Math.max(0, ((baseTotalMs - eplbTotalMs) / baseTotalMs) * 100) : 0;

  const hotExpertReplicas = Array.from({ length: 5 }, (_, i) => ({
    expertId: i,
    replicas: replicas[i],
    loadSharePct: (expertLoads[i] / totalDispatched) * 100,
  }));

  return {
    baselineRankLoads,
    eplbRankLoads,
    idealAvgLoad,
    baseImbalance,
    eplbImbalance,
    top5PctShare,
    allToAllMB,
    allToAllMs,
    baseComputeMs,
    eplbComputeMs,
    idealComputeMs,
    baseTotalMs,
    eplbTotalMs,
    eplbLatencyDropPct,
    hotExpertReplicas,
  };
}

export function DisaggPdMoeSim() {
  const [tab, setTab] = useState<WorkbenchTab>('pd');

  // PD Tab state
  const [clusterId, setClusterId] = useState<ClusterPresetId>('rtx_pro_8');
  const [inputLen, setInputLen] = useState<number>(4096);
  const [outputLen, setOutputLen] = useState<number>(512);
  const [ttftSlaMs, setTtftSlaMs] = useState<number>(750);
  const [tpotSlaMs, setTpotSlaMs] = useState<number>(36);
  const [interconnectId, setInterconnectId] = useState<InterconnectId>('ib_ndr');
  const [kvArch, setKvArch] = useState<KvArchId>('gqa');
  const [selectedP, setSelectedP] = useState<number>(3);

  // MoE Tab state
  const [numExperts, setNumExperts] = useState<number>(256);
  const [topK, setTopK] = useState<number>(8);
  const [epDegree, setEpDegree] = useState<number>(8);
  const [zipfTheta, setZipfTheta] = useState<number>(0.85);
  const [moeFabric, setMoeFabric] = useState<'nvlink' | 'ib_ndr'>('nvlink');
  const [eplbEnabled, setEplbEnabled] = useState<boolean>(true);
  const [redundantSlots, setRedundantSlots] = useState<number>(32);

  const cluster = CLUSTERS[clusterId];
  const interconnect = INTERCONNECTS[interconnectId];
  const clampedP = Math.max(1, Math.min(cluster.gpus - 1, selectedP));

  const pdEval = useMemo(
    () =>
      evaluatePd(
        cluster,
        inputLen,
        outputLen,
        ttftSlaMs,
        tpotSlaMs,
        interconnect,
        kvArch,
        clampedP,
      ),
    [cluster, inputLen, outputLen, ttftSlaMs, tpotSlaMs, interconnect, kvArch, clampedP],
  );

  const moeEval = useMemo(
    () =>
      evaluateMoe(
        numExperts,
        topK,
        epDegree,
        zipfTheta,
        moeFabric,
        eplbEnabled,
        redundantSlots,
      ),
    [numExperts, topK, epDegree, zipfTheta, moeFabric, eplbEnabled, redundantSlots],
  );

  const maxSweepRps = useMemo(
    () =>
      Math.max(
        ...pdEval.sweep.map((s) => Math.max(s.prefillRps, s.decodeRps)),
        pdEval.colocatedGoodputRps,
        1,
      ),
    [pdEval],
  );

  const maxMoeRankLoad = useMemo(
    () => Math.max(...moeEval.baselineRankLoads, ...moeEval.eplbRankLoads, 1),
    [moeEval],
  );

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header + Integrated Tabs */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-stone-50/80 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-teal-600/10 dark:bg-teal-500/20 text-teal-600 dark:text-teal-400 flex items-center justify-center">
            <Server className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-zinc-900 dark:text-slate-100">
              分布式推理系统工作台：PD 分离配比 & MoE EP 专家负载均衡
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400">
              深入 2025–2026 大规模集群推理两大支柱：DistServe/Mooncake PD 解耦与 DeepSeek-V3 EP/EPLB
            </p>
          </div>
        </div>

        {/* Tab Switcher */}
        <div className="inline-flex rounded-xl border border-zinc-200 dark:border-slate-700 p-0.5 bg-zinc-100/80 dark:bg-slate-900 text-xs">
          <button
            type="button"
            onClick={() => setTab('pd')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium transition-colors ${
              tab === 'pd'
                ? 'bg-white dark:bg-slate-800 text-indigo-600 dark:text-indigo-400 shadow-sm'
                : 'text-zinc-600 dark:text-slate-400 hover:text-zinc-900 dark:hover:text-slate-200'
            }`}
          >
            <Network className="w-3.5 h-3.5" />
            PD 分离配比器
          </button>
          <button
            type="button"
            onClick={() => setTab('moe')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium transition-colors ${
              tab === 'moe'
                ? 'bg-white dark:bg-slate-800 text-teal-600 dark:text-teal-400 shadow-sm'
                : 'text-zinc-600 dark:text-slate-400 hover:text-zinc-900 dark:hover:text-slate-200'
            }`}
          >
            <Scale className="w-3.5 h-3.5" />
            MoE EP & EPLB 通信器
          </button>
        </div>
      </div>

      {/* ================= TAB 1: PD DISAGGREGATION ================= */}
      {tab === 'pd' && (
        <div>
          {/* Controls */}
          <div className="px-5 py-3.5 border-b border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs tabular-nums">
            {/* Cluster + KV Arch */}
            <div className="space-y-2">
              <div className="font-medium text-zinc-700 dark:text-slate-300">推理集群 & KV 架构</div>
              <select
                value={clusterId}
                onChange={(e) => {
                  const next = e.target.value as ClusterPresetId;
                  setClusterId(next);
                  setSelectedP(Math.max(1, Math.floor(CLUSTERS[next].gpus / 3)));
                }}
                aria-label="选择 GPU 集群"
                className="w-full rounded-lg border border-zinc-200 dark:border-slate-700 bg-stone-50 dark:bg-slate-950 px-2.5 py-1.5 text-xs text-zinc-800 dark:text-slate-200"
              >
                <option value="rtx_pro_8">8× RTX PRO 6000 (96GB)</option>
                <option value="h100_8">8× H100 SXM (80GB)</option>
                <option value="h100_16">16× H100 SXM (80GB)</option>
              </select>
              <div className="grid grid-cols-2 gap-1">
                {(['gqa', 'mla'] as KvArchId[]).map((arch) => (
                  <button
                    key={arch}
                    type="button"
                    onClick={() => setKvArch(arch)}
                    className={`py-1 rounded-md border text-[11px] font-medium transition-colors ${
                      kvArch === arch
                        ? 'bg-indigo-600 border-indigo-600 text-white'
                        : 'bg-white dark:bg-slate-900 border-zinc-200 dark:border-slate-700 text-zinc-600 dark:text-slate-300'
                    }`}
                  >
                    {arch === 'gqa' ? 'GQA (160KB/t)' : 'MLA (36KB/t)'}
                  </button>
                ))}
              </div>
            </div>

            {/* Input / Output Lengths */}
            <div className="space-y-2">
              <div>
                <div className="flex justify-between text-zinc-700 dark:text-slate-300 font-medium">
                  <span>输入长度 L_in</span>
                  <span className="font-mono text-indigo-600 dark:text-indigo-400">{inputLen} tok</span>
                </div>
                <input
                  type="range"
                  min={512}
                  max={16384}
                  step={512}
                  value={inputLen}
                  onChange={(e) => setInputLen(Number(e.target.value))}
                  aria-label="输入长度"
                  className="w-full accent-indigo-600 dark:accent-indigo-400 cursor-pointer"
                />
              </div>
              <div>
                <div className="flex justify-between text-zinc-700 dark:text-slate-300 font-medium">
                  <span>输出长度 L_out</span>
                  <span className="font-mono text-teal-600 dark:text-teal-400">{outputLen} tok</span>
                </div>
                <input
                  type="range"
                  min={64}
                  max={2048}
                  step={64}
                  value={outputLen}
                  onChange={(e) => setOutputLen(Number(e.target.value))}
                  aria-label="输出长度"
                  className="w-full accent-teal-600 dark:accent-teal-400 cursor-pointer"
                />
              </div>
            </div>

            {/* SLA Targets */}
            <div className="space-y-2">
              <div>
                <div className="flex justify-between text-zinc-700 dark:text-slate-300 font-medium">
                  <span>TTFT SLA 目标</span>
                  <span className="font-mono text-zinc-900 dark:text-slate-100">{ttftSlaMs} ms</span>
                </div>
                <input
                  type="range"
                  min={200}
                  max={2500}
                  step={50}
                  value={ttftSlaMs}
                  onChange={(e) => setTtftSlaMs(Number(e.target.value))}
                  aria-label="TTFT SLA"
                  className="w-full accent-amber-600 dark:accent-amber-400 cursor-pointer"
                />
              </div>
              <div>
                <div className="flex justify-between text-zinc-700 dark:text-slate-300 font-medium">
                  <span>TPOT SLA 目标</span>
                  <span className="font-mono text-zinc-900 dark:text-slate-100">{tpotSlaMs} ms</span>
                </div>
                <input
                  type="range"
                  min={16}
                  max={80}
                  step={2}
                  value={tpotSlaMs}
                  onChange={(e) => setTpotSlaMs(Number(e.target.value))}
                  aria-label="TPOT SLA"
                  className="w-full accent-amber-600 dark:accent-amber-400 cursor-pointer"
                />
              </div>
            </div>

            {/* Interconnect + P:D Split */}
            <div className="space-y-2">
              <div className="font-medium text-zinc-700 dark:text-slate-300">KV 传输互联 & P:D 切分</div>
              <select
                value={interconnectId}
                onChange={(e) => setInterconnectId(e.target.value as InterconnectId)}
                aria-label="选择 KV 互联网络"
                className="w-full rounded-lg border border-zinc-200 dark:border-slate-700 bg-stone-50 dark:bg-slate-950 px-2.5 py-1 text-xs text-zinc-800 dark:text-slate-200"
              >
                {(Object.keys(INTERCONNECTS) as InterconnectId[]).map((id) => (
                  <option key={id} value={id}>
                    {INTERCONNECTS[id].label}
                  </option>
                ))}
              </select>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  min={1}
                  max={cluster.gpus - 1}
                  step={1}
                  value={clampedP}
                  onChange={(e) => setSelectedP(Number(e.target.value))}
                  aria-label="Prefill GPU 数量"
                  className="flex-1 accent-indigo-600 dark:accent-indigo-400 cursor-pointer"
                />
                <button
                  type="button"
                  onClick={() => setSelectedP(pdEval.optimalP)}
                  className="px-2 py-1 rounded-md text-[10px] font-medium bg-emerald-600 hover:bg-emerald-700 text-white shrink-0"
                >
                  最优 {pdEval.optimalP}:{pdEval.optimalD}
                </button>
              </div>
            </div>
          </div>

          <div className="p-5 space-y-5">
            {/* KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 tabular-nums">
              <div className="rounded-xl border border-emerald-200/80 dark:border-emerald-900/60 bg-emerald-50/40 dark:bg-emerald-950/20 p-3">
                <div className="text-[11px] text-emerald-700 dark:text-emerald-300 font-medium">
                  PD 分离 Goodput 增益
                </div>
                <div className="mt-1 text-xl font-bold font-mono text-emerald-600 dark:text-emerald-400 flex items-center gap-1">
                  <Zap className="w-4 h-4" />
                  {pdEval.goodputGainVsColoc.toFixed(2)}×
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  分离 {pdEval.currentGoodputRps.toFixed(1)} vs 混布 {pdEval.colocatedGoodputRps.toFixed(1)} req/s
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 dark:border-slate-800 bg-stone-50/40 dark:bg-slate-950/40 p-3">
                <div className="text-[11px] text-zinc-500 dark:text-slate-400">推荐最优配比 P* : D*</div>
                <div className="mt-1 text-xl font-bold font-mono text-indigo-600 dark:text-indigo-400">
                  {pdEval.optimalP}P : {pdEval.optimalD}D
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  峰值可达 {pdEval.optimalGoodputRps.toFixed(1)} req/s (当前 {clampedP}P:{cluster.gpus - clampedP}D)
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 dark:border-slate-800 bg-stone-50/40 dark:bg-slate-950/40 p-3">
                <div className="text-[11px] text-zinc-500 dark:text-slate-400">单请求 KV 传输开销</div>
                <div className="mt-1 text-xl font-bold font-mono text-zinc-900 dark:text-slate-100">
                  {pdEval.kvTransferMs.toFixed(1)} ms
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  KV 体积 {pdEval.kvSizeMB.toFixed(0)} MB · 占 Prefill{' '}
                  {((pdEval.kvTransferMs / Math.max(1, pdEval.prefillComputeMs)) * 100).toFixed(1)}%
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 dark:border-slate-800 bg-stone-50/40 dark:bg-slate-950/40 p-3">
                <div className="text-[11px] text-zinc-500 dark:text-slate-400">SLA 达标状态</div>
                <div className="mt-1 flex items-center gap-1.5 text-sm font-bold font-mono">
                  {pdEval.ttftMet && pdEval.tpotMet ? (
                    <span className="text-emerald-600 dark:text-emerald-400 inline-flex items-center gap-1">
                      <CheckCircle2 className="w-4 h-4" /> 双 SLA 达标
                    </span>
                  ) : (
                    <span className="text-rose-600 dark:text-rose-400 inline-flex items-center gap-1">
                      <AlertTriangle className="w-4 h-4" />{' '}
                      {!pdEval.ttftMet ? 'TTFT 超标' : 'TPOT 超标'}
                    </span>
                  )}
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  TTFT {pdEval.ttftTotalMs.toFixed(0)}ms · TPOT {pdEval.tpotActualMs.toFixed(1)}ms (B={pdEval.maxBatchPerD})
                </div>
              </div>
            </div>

            {/* Visual Topology + P:D Ratio Sweep Chart */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* Left: Cluster Topology & TTFT Breakdown */}
              <div className="lg:col-span-5 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-stone-50/50 dark:bg-slate-950/40 flex flex-col justify-between space-y-4">
                <div>
                  <div className="text-xs font-semibold text-zinc-900 dark:text-slate-100 mb-3">
                    当前集群拓扑（{clampedP} Prefill → KV Fabric → {cluster.gpus - clampedP} Decode）
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    {/* P-Pool */}
                    <div className="flex-1 rounded-lg border border-indigo-300/80 dark:border-indigo-700/70 bg-indigo-50/60 dark:bg-indigo-950/40 p-2.5">
                      <div className="text-[11px] font-semibold text-indigo-700 dark:text-indigo-300 mb-1.5">
                        Prefill 池 ({clampedP} GPU)
                      </div>
                      <div className="flex flex-wrap gap-1">
                        {Array.from({ length: clampedP }).map((_, i) => (
                          <span
                            key={i}
                            className="px-1.5 py-0.5 rounded bg-indigo-600 text-white text-[10px] font-mono font-semibold"
                          >
                            P{i}
                          </span>
                        ))}
                      </div>
                      <div className="mt-2 text-[10px] text-zinc-500 dark:text-slate-400">
                        算力密集 · 高 MFU 无打断
                      </div>
                    </div>

                    {/* KV Fabric Arrow */}
                    <div className="flex flex-col items-center px-1 text-center shrink-0 tabular-nums">
                      <span className="text-[10px] font-mono font-semibold text-amber-600 dark:text-amber-400">
                        {pdEval.kvSizeMB.toFixed(0)}MB
                      </span>
                      <ArrowRight className="w-5 h-5 text-amber-500 my-0.5" />
                      <span className="text-[10px] font-mono text-zinc-500 dark:text-slate-400">
                        {pdEval.kvTransferMs.toFixed(1)}ms
                      </span>
                    </div>

                    {/* D-Pool */}
                    <div className="flex-1 rounded-lg border border-teal-300/80 dark:border-teal-700/70 bg-teal-50/60 dark:bg-teal-950/40 p-2.5">
                      <div className="text-[11px] font-semibold text-teal-700 dark:text-teal-300 mb-1.5">
                        Decode 池 ({cluster.gpus - clampedP} GPU)
                      </div>
                      <div className="flex flex-wrap gap-1">
                        {Array.from({ length: cluster.gpus - clampedP }).map((_, i) => (
                          <span
                            key={i}
                            className="px-1.5 py-0.5 rounded bg-teal-600 text-white text-[10px] font-mono font-semibold"
                          >
                            D{i}
                          </span>
                        ))}
                      </div>
                      <div className="mt-2 text-[10px] text-zinc-500 dark:text-slate-400">
                        带宽密集 · 单卡 B={pdEval.maxBatchPerD}
                      </div>
                    </div>
                  </div>
                </div>

                {/* TTFT Budget Breakdown Bar */}
                <div className="space-y-1.5 tabular-nums">
                  <div className="flex justify-between text-[11px]">
                    <span className="font-medium text-zinc-700 dark:text-slate-300">
                      TTFT 耗时拆解 vs SLA ({ttftSlaMs} ms)
                    </span>
                    <span className="font-mono text-zinc-600 dark:text-slate-300">
                      {pdEval.prefillComputeMs.toFixed(0)}ms 计算 + {pdEval.kvTransferMs.toFixed(1)}ms KV传输
                    </span>
                  </div>
                  <div className="h-4 w-full rounded-md bg-zinc-200 dark:bg-slate-800 overflow-hidden flex">
                    <div
                      className="h-full bg-indigo-600 transition-all"
                      style={{
                        width: `${Math.min(100, (pdEval.prefillComputeMs / Math.max(ttftSlaMs, pdEval.ttftTotalMs)) * 100)}%`,
                      }}
                      title={`Prefill Compute: ${pdEval.prefillComputeMs.toFixed(1)}ms`}
                    />
                    <div
                      className="h-full bg-amber-500 transition-all"
                      style={{
                        width: `${Math.min(100, (pdEval.kvTransferMs / Math.max(ttftSlaMs, pdEval.ttftTotalMs)) * 100)}%`,
                      }}
                      title={`KV Transfer: ${pdEval.kvTransferMs.toFixed(1)}ms`}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[10px] text-zinc-500 dark:text-slate-400">
                    <span>
                      瓶颈诊断:{' '}
                      <strong className="text-zinc-800 dark:text-slate-200">
                        {pdEval.bottleneck === 'prefill'
                          ? 'Prefill 池偏小（建议增加 P 卡数）'
                          : pdEval.bottleneck === 'decode'
                            ? 'Decode 池偏小（建议增加 D 卡数）'
                            : pdEval.bottleneck === 'sla_fail'
                              ? '单卡无法满足 SLA（需放松 SLA 或用更强互联/MLA）'
                              : 'P/D 吞吐完美平衡！'}
                      </strong>
                    </span>
                  </div>
                </div>
              </div>

              {/* Right: P:D Ratio Sweep Chart */}
              <div className="lg:col-span-7 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-white dark:bg-slate-900">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                  <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                    不同 P:D 配比下的有效 Goodput (req/s) vs 混布基线
                  </span>
                  <div className="flex items-center gap-3 text-[10px]">
                    <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400">
                      <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500 inline-block" />
                      分离 Goodput
                    </span>
                    <span className="inline-flex items-center gap-1 text-rose-500">
                      <span className="w-3 h-0.5 border-t-2 border-dashed border-rose-500 inline-block" />
                      Colocated 混布 ({pdEval.colocatedGoodputRps.toFixed(1)})
                    </span>
                  </div>
                </div>

                <svg
                  viewBox="0 0 540 195"
                  className="w-full h-auto select-none"
                  role="img"
                  aria-label="Prefill Decode Ratio Goodput Chart"
                >
                  {(() => {
                    const padL = 40;
                    const padR = 16;
                    const padT = 16;
                    const padB = 30;
                    const plotW = 540 - padL - padR;
                    const plotH = 195 - padT - padB;
                    const yOf = (v: number) => padT + plotH - (v / maxSweepRps) * plotH;
                    const nBars = pdEval.sweep.length;
                    const slotW = plotW / nBars;
                    const barW = Math.min(34, slotW * 0.56);

                    return (
                      <>
                        {/* Y Grid */}
                        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                          const v = maxSweepRps * frac;
                          const y = yOf(v);
                          return (
                            <g key={frac}>
                              <line
                                x1={padL}
                                y1={y}
                                x2={540 - padR}
                                y2={y}
                                className="stroke-zinc-200 dark:stroke-slate-800"
                                strokeWidth={0.8}
                              />
                              <text
                                x={padL - 6}
                                y={y + 3}
                                textAnchor="end"
                                className="fill-zinc-400 dark:fill-slate-500 text-[9px] font-mono"
                              >
                                {v.toFixed(1)}
                              </text>
                            </g>
                          );
                        })}

                        {/* Bars */}
                        {pdEval.sweep.map((pt, idx) => {
                          const cx = padL + idx * slotW + slotW / 2;
                          const isCurr = pt.pGpus === clampedP;
                          const isOpt = pt.pGpus === pdEval.optimalP;
                          const gY = yOf(pt.goodputRps);
                          const gH = Math.max(2, padT + plotH - gY);

                          return (
                            <g
                              key={pt.pGpus}
                              onClick={() => setSelectedP(pt.pGpus)}
                              className="cursor-pointer"
                            >
                              {/* Ghost markers for P-cap and D-cap */}
                              <circle
                                cx={cx}
                                cy={yOf(pt.prefillRps)}
                                r={2.8}
                                className="fill-indigo-500"
                              />
                              <circle
                                cx={cx}
                                cy={yOf(pt.decodeRps)}
                                r={2.8}
                                className="fill-teal-500"
                              />

                              <rect
                                x={cx - barW / 2}
                                y={gY}
                                width={barW}
                                height={gH}
                                rx={4}
                                className={
                                  isCurr
                                    ? 'fill-indigo-600 dark:fill-cyan-500'
                                    : isOpt
                                      ? 'fill-emerald-500'
                                      : 'fill-emerald-500/45 dark:fill-emerald-500/35'
                                }
                              />
                              {isOpt && (
                                <text
                                  x={cx}
                                  y={Math.max(11, gY - 5)}
                                  textAnchor="middle"
                                  className="fill-emerald-600 dark:fill-emerald-400 text-[9px] font-mono font-bold"
                                >
                                  ★最优
                                </text>
                              )}
                              <text
                                x={cx}
                                y={195 - 10}
                                textAnchor="middle"
                                className={`text-[9.5px] font-mono ${
                                  isCurr
                                    ? 'fill-indigo-600 dark:fill-cyan-400 font-bold'
                                    : 'fill-zinc-500 dark:fill-slate-400'
                                }`}
                              >
                                {pt.pGpus}:{pt.dGpus}
                              </text>
                            </g>
                          );
                        })}

                        {/* Colocated horizontal baseline */}
                        <line
                          x1={padL}
                          y1={yOf(pdEval.colocatedGoodputRps)}
                          x2={540 - padR}
                          y2={yOf(pdEval.colocatedGoodputRps)}
                          className="stroke-rose-500"
                          strokeWidth={1.8}
                          strokeDasharray="5 3"
                        />
                      </>
                    );
                  })()}
                </svg>
                <p className="mt-1 text-[10.5px] text-zinc-500 dark:text-slate-400">
                  点击柱状图切换 P:D 配比。蓝点 = Prefill 池上限，绿点 = Decode 池上限，系统总 Goodput = min(P 池, D 池)。
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ================= TAB 2: MoE EP & EPLB ================= */}
      {tab === 'moe' && (
        <div>
          {/* MoE Controls */}
          <div className="px-5 py-3.5 border-b border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs tabular-nums">
            {/* Routing Skew Zipf theta */}
            <div className="space-y-1.5">
              <div className="flex justify-between font-medium text-zinc-700 dark:text-slate-300">
                <span>专家路由倾斜 Zipf θ</span>
                <span className="font-mono font-semibold text-rose-600 dark:text-rose-400">
                  θ = {zipfTheta.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1.4}
                step={0.05}
                value={zipfTheta}
                onChange={(e) => setZipfTheta(Number(e.target.value))}
                aria-label="Zipf 路由倾斜参数 theta"
                className="w-full accent-rose-600 dark:accent-rose-400 cursor-pointer"
              />
              <div className="flex justify-between text-[10px] text-zinc-400">
                <span>0.0 (理想均匀)</span>
                <span>0.85 (真实热点)</span>
                <span>1.4 (极端倾斜)</span>
              </div>
            </div>

            {/* Experts E & Top-K */}
            <div className="space-y-1.5">
              <div className="font-medium text-zinc-700 dark:text-slate-300">
                总专家数 E / 激活 Top-K
              </div>
              <div className="flex gap-1.5">
                <div className="flex-1 grid grid-cols-3 gap-1">
                  {[64, 128, 256].map((e) => (
                    <button
                      key={e}
                      type="button"
                      onClick={() => setNumExperts(e)}
                      className={`py-1 rounded border text-[11px] font-mono ${
                        numExperts === e
                          ? 'bg-indigo-600 border-indigo-600 text-white font-semibold'
                          : 'bg-white dark:bg-slate-900 border-zinc-200 dark:border-slate-700 text-zinc-600 dark:text-slate-300'
                      }`}
                    >
                      {e}
                    </button>
                  ))}
                </div>
                <div className="grid grid-cols-3 gap-1">
                  {[2, 4, 8].map((k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setTopK(k)}
                      className={`px-2 py-1 rounded border text-[11px] font-mono ${
                        topK === k
                          ? 'bg-teal-600 border-teal-600 text-white font-semibold'
                          : 'bg-white dark:bg-slate-900 border-zinc-200 dark:border-slate-700 text-zinc-600 dark:text-slate-300'
                      }`}
                    >
                      K{k}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* EP Degree & Fabric */}
            <div className="space-y-1.5">
              <div className="font-medium text-zinc-700 dark:text-slate-300">
                EP 并行度 & 互联网络
              </div>
              <div className="flex gap-1.5">
                <div className="grid grid-cols-3 gap-1">
                  {[4, 8, 16].map((ep) => (
                    <button
                      key={ep}
                      type="button"
                      onClick={() => setEpDegree(ep)}
                      className={`px-2 py-1 rounded border text-[11px] font-mono ${
                        epDegree === ep
                          ? 'bg-indigo-600 border-indigo-600 text-white font-semibold'
                          : 'bg-white dark:bg-slate-900 border-zinc-200 dark:border-slate-700 text-zinc-600 dark:text-slate-300'
                      }`}
                    >
                      EP{ep}
                    </button>
                  ))}
                </div>
                <select
                  value={moeFabric}
                  onChange={(e) => setMoeFabric(e.target.value as 'nvlink' | 'ib_ndr')}
                  aria-label="选择 MoE 互联网络"
                  className="flex-1 min-w-0 rounded-lg border border-zinc-200 dark:border-slate-700 bg-stone-50 dark:bg-slate-950 px-2 py-1 text-[11px] text-zinc-800 dark:text-slate-200"
                >
                  <option value="nvlink">NVLink (机内)</option>
                  <option value="ib_ndr">IB RDMA (跨机)</option>
                </select>
              </div>
            </div>

            {/* EPLB Redundant Replicas */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between font-medium text-zinc-700 dark:text-slate-300">
                <span>EPLB 冗余专家副本</span>
                <button
                  type="button"
                  onClick={() => setEplbEnabled((v) => !v)}
                  className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                    eplbEnabled
                      ? 'bg-emerald-600 text-white'
                      : 'bg-zinc-200 dark:bg-slate-700 text-zinc-700 dark:text-slate-300'
                  }`}
                >
                  {eplbEnabled ? '已开启' : '已关闭'}
                </button>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {[0, 8, 16, 32].map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => {
                      setRedundantSlots(r);
                      if (r > 0 && !eplbEnabled) setEplbEnabled(true);
                    }}
                    className={`py-1 rounded border text-[11px] font-mono ${
                      eplbEnabled && redundantSlots === r
                        ? 'bg-emerald-600 border-emerald-600 text-white font-semibold'
                        : 'bg-white dark:bg-slate-900 border-zinc-200 dark:border-slate-700 text-zinc-600 dark:text-slate-300'
                    }`}
                  >
                    +{r}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="p-5 space-y-5">
            {/* MoE KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 tabular-nums">
              <div className="rounded-xl border border-rose-200/80 dark:border-rose-900/60 bg-rose-50/40 dark:bg-rose-950/20 p-3">
                <div className="text-[11px] text-rose-700 dark:text-rose-300 font-medium">
                  静态放置负载倾斜 (Max/Avg)
                </div>
                <div className="mt-1 text-xl font-bold font-mono text-rose-600 dark:text-rose-400">
                  {moeEval.baseImbalance.toFixed(2)}×
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  Top 5% 热专家吃掉 {moeEval.top5PctShare.toFixed(1)}% 流量
                </div>
              </div>

              <div className="rounded-xl border border-emerald-200/80 dark:border-emerald-900/60 bg-emerald-50/40 dark:bg-emerald-950/20 p-3">
                <div className="text-[11px] text-emerald-700 dark:text-emerald-300 font-medium">
                  EPLB 均衡后倾斜 (Max/Avg)
                </div>
                <div className="mt-1 text-xl font-bold font-mono text-emerald-600 dark:text-emerald-400">
                  {moeEval.eplbImbalance.toFixed(2)}×
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  物理槽位 {numExperts} + {eplbEnabled ? redundantSlots : 0} ={' '}
                  {numExperts + (eplbEnabled ? redundantSlots : 0)}
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 dark:border-slate-800 bg-stone-50/40 dark:bg-slate-950/40 p-3">
                <div className="text-[11px] text-zinc-500 dark:text-slate-400">
                  AllToAll 通信耗时 (单卡)
                </div>
                <div className="mt-1 text-xl font-bold font-mono text-amber-600 dark:text-amber-400">
                  {moeEval.allToAllMs.toFixed(2)} ms
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  单层收发 {moeEval.allToAllMB.toFixed(1)} MB ({moeFabric === 'nvlink' ? 'NVLink' : 'RDMA'})
                </div>
              </div>

              <div className="rounded-xl border border-indigo-200/80 dark:border-indigo-900/60 bg-indigo-50/40 dark:bg-indigo-950/20 p-3">
                <div className="text-[11px] text-indigo-700 dark:text-indigo-300 font-medium">
                  MoE 层端到端延迟降幅
                </div>
                <div className="mt-1 text-xl font-bold font-mono text-indigo-600 dark:text-indigo-400">
                  −{moeEval.eplbLatencyDropPct.toFixed(1)}%
                </div>
                <div className="text-[10px] text-zinc-500 dark:text-slate-400">
                  {moeEval.baseTotalMs.toFixed(2)}ms → {moeEval.eplbTotalMs.toFixed(2)}ms
                </div>
              </div>
            </div>

            {/* Per-GPU Load Distribution SVG + Latency Breakdown */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* Per-GPU Token Load Comparison Chart */}
              <div className="lg:col-span-7 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-white dark:bg-slate-900">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                  <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                    各 EP GPU Rank 分配到的专家 Token 负载对比（Straggler 木桶效应）
                  </span>
                  <div className="flex items-center gap-3 text-[10px]">
                    <span className="inline-flex items-center gap-1 text-rose-600 dark:text-rose-400">
                      <span className="w-2.5 h-2.5 rounded-sm bg-rose-500/80 inline-block" />
                      静态放置 (拖尾)
                    </span>
                    <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-400">
                      <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500 inline-block" />
                      EPLB 均衡放置
                    </span>
                  </div>
                </div>

                <svg
                  viewBox="0 0 540 190"
                  className="w-full h-auto select-none"
                  role="img"
                  aria-label="Per GPU MoE Expert Load Distribution"
                >
                  {(() => {
                    const padL = 44;
                    const padR = 14;
                    const padT = 16;
                    const padB = 28;
                    const plotW = 540 - padL - padR;
                    const plotH = 190 - padT - padB;
                    const yOf = (v: number) => padT + plotH - (v / maxMoeRankLoad) * plotH;
                    const groupW = plotW / epDegree;
                    const barW = Math.min(20, groupW * 0.36);

                    return (
                      <>
                        {/* Ideal Average Line */}
                        <line
                          x1={padL}
                          y1={yOf(moeEval.idealAvgLoad)}
                          x2={540 - padR}
                          y2={yOf(moeEval.idealAvgLoad)}
                          className="stroke-indigo-500"
                          strokeWidth={1.4}
                          strokeDasharray="4 3"
                        />
                        <text
                          x={padL - 5}
                          y={yOf(moeEval.idealAvgLoad) + 3}
                          textAnchor="end"
                          className="fill-indigo-600 dark:fill-indigo-400 text-[9px] font-mono font-semibold"
                        >
                          Avg
                        </text>

                        {moeEval.baselineRankLoads.map((baseLoad, rk) => {
                          const eplbLoad = moeEval.eplbRankLoads[rk];
                          const cx = padL + rk * groupW + groupW / 2;
                          const bY = yOf(baseLoad);
                          const eY = yOf(eplbLoad);
                          const isStraggler = baseLoad >= Math.max(...moeEval.baselineRankLoads) * 0.99;

                          return (
                            <g key={rk}>
                              <rect
                                x={cx - barW - 1}
                                y={bY}
                                width={barW}
                                height={Math.max(2, padT + plotH - bY)}
                                rx={3}
                                className={
                                  isStraggler ? 'fill-rose-500' : 'fill-rose-400/55 dark:fill-rose-500/45'
                                }
                              />
                              <rect
                                x={cx + 1}
                                y={eY}
                                width={barW}
                                height={Math.max(2, padT + plotH - eY)}
                                rx={3}
                                className="fill-emerald-500"
                              />
                              <text
                                x={cx}
                                y={190 - 9}
                                textAnchor="middle"
                                className="fill-zinc-500 dark:fill-slate-400 text-[9px] font-mono"
                              >
                                G{rk}
                              </text>
                            </g>
                          );
                        })}
                      </>
                    );
                  })()}
                </svg>
                <p className="mt-1 text-[10.5px] text-zinc-500 dark:text-slate-400">
                  在 EP 同步屏障下，所有卡必须等最忙的红色 Straggler 卡算完才能进入 AllToAll Combine；EPLB 复制最热专家并采用 LPT 装箱拉平各卡负载！
                </p>
              </div>

              {/* Right: Latency Breakdown + Hot Expert Replicas */}
              <div className="lg:col-span-5 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-stone-50/40 dark:bg-slate-950/40 space-y-4 tabular-nums">
                <div>
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-zinc-900 dark:text-slate-100 mb-2.5">
                    <BarChart3 className="w-3.5 h-3.5 text-teal-600 dark:text-teal-400" />
                    MoE 单层延迟拆解（计算 + AllToAll）
                  </div>
                  <div className="space-y-2.5 text-[11px]">
                    {[
                      {
                        label: '静态放置 (无 EPLB)',
                        compute: moeEval.baseComputeMs,
                        comm: moeEval.allToAllMs * 0.65,
                        total: moeEval.baseTotalMs,
                        barClass: 'bg-rose-500',
                      },
                      {
                        label: `EPLB 均衡 (+${eplbEnabled ? redundantSlots : 0} 副本)`,
                        compute: moeEval.eplbComputeMs,
                        comm: moeEval.allToAllMs * 0.65,
                        total: moeEval.eplbTotalMs,
                        barClass: 'bg-emerald-500',
                      },
                    ].map((row) => {
                      const scaleMax = Math.max(moeEval.baseTotalMs, 0.5);
                      return (
                        <div key={row.label} className="space-y-1">
                          <div className="flex justify-between">
                            <span className="font-medium text-zinc-700 dark:text-slate-300">
                              {row.label}
                            </span>
                            <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100">
                              {row.total.toFixed(2)} ms
                            </span>
                          </div>
                          <div className="h-3.5 w-full rounded bg-zinc-200 dark:bg-slate-800 overflow-hidden flex">
                            <div
                              className={`h-full ${row.barClass} transition-all`}
                              style={{ width: `${(row.compute / scaleMax) * 100}%` }}
                              title={`Straggler FFN 计算: ${row.compute.toFixed(2)}ms`}
                            />
                            <div
                              className="h-full bg-amber-500 transition-all"
                              style={{ width: `${(row.comm / scaleMax) * 100}%` }}
                              title={`未掩盖 AllToAll 通信: ${row.comm.toFixed(2)}ms`}
                            />
                          </div>
                        </div>
                      );
                    })}
                    <div className="flex items-center gap-3 text-[10px] text-zinc-500 dark:text-slate-400">
                      <span>■ Straggler FFN 计算</span>
                      <span className="text-amber-600 dark:text-amber-400">
                        ■ 未掩盖 AllToAll 通信 (DeepEP 掩盖 35%)
                      </span>
                    </div>
                  </div>
                </div>

                {/* Top-5 Hottest Experts Replication Table */}
                <div className="pt-3 border-t border-zinc-200 dark:border-slate-800">
                  <div className="text-[11px] font-semibold text-zinc-800 dark:text-slate-200 mb-1.5">
                    Top-5 热门专家副本分配情况 (EPLB)
                  </div>
                  <div className="grid grid-cols-5 gap-1.5 text-center font-mono">
                    {moeEval.hotExpertReplicas.map((item) => (
                      <div
                        key={item.expertId}
                        className="rounded-lg border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 py-1.5 px-1"
                      >
                        <div className="text-[9.5px] text-zinc-400">E#{item.expertId}</div>
                        <div className="text-xs font-bold text-emerald-600 dark:text-emerald-400">
                          ×{item.replicas}
                        </div>
                        <div className="text-[9px] text-zinc-500">{item.loadSharePct.toFixed(1)}%</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Hands-on Experiment Suggestions (tailored to active tab) */}
      <div className="px-5 pb-5">
        <div className="rounded-xl border border-teal-200/70 dark:border-teal-900/60 bg-teal-50/50 dark:bg-teal-950/30 p-3.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-teal-800 dark:text-teal-300 mb-1.5">
            <Lightbulb className="w-3.5 h-3.5" />
            动手实验建议（{tab === 'pd' ? 'PD 分离配比' : 'MoE EP & EPLB'}）
          </div>
          {tab === 'pd' ? (
            <ul className="text-xs text-teal-950/80 dark:text-slate-300 space-y-1 list-disc list-inside leading-relaxed">
              <li>
                <strong>长输入场景 vs 长思维链 (CoT) 场景：</strong>
                先拉高 <code className="font-mono">L_in = 12288, L_out = 128</code>（RAG/文档摘要），观察最优配比向 <code className="font-mono">重 P 轻 D</code> 倾斜；再调成 <code className="font-mono">L_in = 1024, L_out = 2048</code>（DeepSeek-R1 长推理），观察最优配比大幅转向 <code className="font-mono">轻 P 重 D</code>！
              </li>
              <li>
                <strong>验证 MLA 为何是 PD 分离的绝配：</strong>
                把互联改为 <code className="font-mono">100GbE RoCE</code> 并将 <code className="font-mono">L_in</code> 拉到 <code className="font-mono">16384</code>，对比 <code className="font-mono">GQA</code> 与 <code className="font-mono">MLA</code>——MLA 把跨机 KV 传输延迟压缩 ~4.4×，直接拯救 TTFT SLA！
              </li>
              <li>
                <strong>对比混布干扰：</strong>
                收紧 <code className="font-mono">TPOT SLA</code> 至 <code className="font-mono">24ms</code>，观察混布 (红色虚线) 因无法容忍 Prefill 抢占而大幅掉队，PD 分离 Goodput 增益跃升至 1.8× 以上。
              </li>
            </ul>
          ) : (
            <ul className="text-xs text-teal-950/80 dark:text-slate-300 space-y-1 list-disc list-inside leading-relaxed">
              <li>
                <strong>感受 Zipf 热点导致的木桶效应：</strong>
                将倾斜度 <code className="font-mono">θ</code> 从 <code className="font-mono">0.0</code> 拖到 <code className="font-mono">1.1</code>，观察左侧红色柱子（GPU 0）急剧拉高，单卡拖尾让其余 7 张 GPU 陷入同步空等。
              </li>
              <li>
                <strong>复现 DeepSeek-V3 的 256+32 EPLB 魔法：</strong>
                在 <code className="font-mono">E=256, θ=0.9</code> 下依次点击冗余副本 <code className="font-mono">+0 → +8 → +32</code>，观察倾斜比从 <code className="font-mono">&gt;2.5×</code> 骤降至接近 <code className="font-mono">1.05×</code>，且只消耗了 12.5% 额外显存！
              </li>
              <li>
                <strong>观察跨机 RDMA AllToAll 瓶颈：</strong>
                把 EP 扩到 <code className="font-mono">EP16</code> 并切到 <code className="font-mono">IB RDMA</code>，观察橙色 AllToAll 通信条大幅扩张——这就是 DeepSeek 推出 DeepEP 低延迟 RDMA 内核与双微批重叠的根本原因。
              </li>
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
