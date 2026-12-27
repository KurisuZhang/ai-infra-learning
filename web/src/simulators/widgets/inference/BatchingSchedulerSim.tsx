import { useState, useEffect, useMemo } from 'react';
import {
  Play,
  Pause,
  StepForward,
  RotateCcw,
  Layers,
  Clock,
  Zap,
  Lightbulb,
  Activity,
} from 'lucide-react';

interface RequestSpec {
  id: string;
  label: string;
  arrivalMs: number;
  promptTokens: number;
  outputTokens: number;
  isLong: boolean;
  color: string;
}

type SlotKind = 'prefill' | 'decode' | 'padding' | 'stall' | 'idle';

interface SlotCell {
  kind: SlotKind;
  reqId?: string;
  tokens?: number;
  detail: string;
}

interface IterBlock {
  iterIndex: number;
  startMs: number;
  endMs: number;
  totalTokens: number;
  slots: SlotCell[];
}

interface ReqMetrics {
  id: string;
  arrivalMs: number;
  firstTokenMs: number;
  finishMs: number;
  itls: number[];
}

interface PolicyResult {
  name: string;
  subtitle: string;
  tag: string;
  blocks: IterBlock[];
  makespanMs: number;
  avgTtftMs: number;
  p99ItlMs: number;
  maxItlMs: number;
  decodeTokPerSec: number;
  totalTokPerSec: number;
  effectiveUtilPct: number;
  reqMetrics: ReqMetrics[];
}

type WorkloadKey = 'mixed' | 'burst';

const WORKLOADS: Record<WorkloadKey, { name: string; desc: string; requests: RequestSpec[] }> = {
  mixed: {
    name: '长短混合突发 (4K + 256)',
    desc: '短请求正在 Decode 时，突发 4096-token 长 Prompt 涌入',
    requests: [
      { id: 'R1', label: 'R1 (短 256→8)', arrivalMs: 0, promptTokens: 256, outputTokens: 8, isLong: false, color: '#4f46e5' },
      { id: 'R2', label: 'R2 (短 256→12)', arrivalMs: 0, promptTokens: 256, outputTokens: 12, isLong: false, color: '#0d9488' },
      { id: 'R3', label: 'R3 (短 256→5)', arrivalMs: 20, promptTokens: 256, outputTokens: 5, isLong: false, color: '#0284c7' },
      { id: 'R4', label: 'R4 (长 4096→7)', arrivalMs: 75, promptTokens: 4096, outputTokens: 7, isLong: true, color: '#d97706' },
      { id: 'R5', label: 'R5 (短 256→6)', arrivalMs: 140, promptTokens: 256, outputTokens: 6, isLong: false, color: '#7c3aed' },
      { id: 'R6', label: 'R6 (长 2048→5)', arrivalMs: 210, promptTokens: 2048, outputTokens: 5, isLong: true, color: '#e11d48' },
    ],
  },
  burst: {
    name: '重度长文本队列 (双 4K 冲击)',
    desc: '多个长上下文文档与短问答交替到达，放大队头阻塞效应',
    requests: [
      { id: 'R1', label: 'R1 (短 256→10)', arrivalMs: 0, promptTokens: 256, outputTokens: 10, isLong: false, color: '#4f46e5' },
      { id: 'R2', label: 'R2 (长 4096→6)', arrivalMs: 10, promptTokens: 4096, outputTokens: 6, isLong: true, color: '#d97706' },
      { id: 'R3', label: 'R3 (短 256→4)', arrivalMs: 45, promptTokens: 256, outputTokens: 4, isLong: false, color: '#0d9488' },
      { id: 'R4', label: 'R4 (短 256→8)', arrivalMs: 90, promptTokens: 256, outputTokens: 8, isLong: false, color: '#0284c7' },
      { id: 'R5', label: 'R5 (长 4096→5)', arrivalMs: 150, promptTokens: 4096, outputTokens: 5, isLong: true, color: '#e11d48' },
      { id: 'R6', label: 'R6 (短 256→6)', arrivalMs: 220, promptTokens: 256, outputTokens: 6, isLong: false, color: '#7c3aed' },
    ],
  },
};

// Roofline-inspired iteration latency model (ms):
// Fixed HBM weight read floor (18ms) + compute scaling (0.055ms / token)
function iterLatencyMs(totalTokens: number): number {
  if (totalTokens <= 0) return 18;
  return Math.round((18 + 0.055 * totalTokens) * 10) / 10;
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1);
  return sorted[Math.max(0, idx)];
}

function summarizePolicy(
  name: string,
  subtitle: string,
  tag: string,
  blocks: IterBlock[],
  reqs: RequestSpec[],
  metricsMap: Map<string, ReqMetrics>,
  maxBatchSize: number,
): PolicyResult {
  const makespanMs = blocks.length > 0 ? blocks[blocks.length - 1].endMs : 0;
  const reqMetrics = reqs
    .map((r) => metricsMap.get(r.id))
    .filter((m): m is ReqMetrics => m !== undefined);

  const avgTtftMs =
    reqMetrics.length > 0
      ? reqMetrics.reduce((acc, m) => acc + Math.max(0, m.firstTokenMs - m.arrivalMs), 0) /
        reqMetrics.length
      : 0;

  const allItls = reqMetrics.flatMap((m) => m.itls);
  const p99ItlMs = percentile(allItls, 99);
  const maxItlMs = allItls.length > 0 ? Math.max(...allItls) : 0;

  const totalDecodeTokens = reqs.reduce((acc, r) => acc + r.outputTokens, 0);
  const totalAllTokens = reqs.reduce((acc, r) => acc + r.promptTokens + r.outputTokens, 0);

  const decodeTokPerSec = makespanMs > 0 ? (totalDecodeTokens / makespanMs) * 1000 : 0;
  const totalTokPerSec = makespanMs > 0 ? (totalAllTokens / makespanMs) * 1000 : 0;

  // Compute time-weighted active slot utilization (prefill + decode vs total slot-time)
  let activeSlotMs = 0;
  let totalSlotMs = 0;
  for (const b of blocks) {
    const dt = b.endMs - b.startMs;
    totalSlotMs += dt * maxBatchSize;
    for (const s of b.slots) {
      if (s.kind === 'prefill' || s.kind === 'decode') {
        activeSlotMs += dt;
      }
    }
  }
  const effectiveUtilPct = totalSlotMs > 0 ? (activeSlotMs / totalSlotMs) * 100 : 0;

  return {
    name,
    subtitle,
    tag,
    blocks,
    makespanMs,
    avgTtftMs,
    p99ItlMs,
    maxItlMs,
    decodeTokPerSec,
    totalTokPerSec,
    effectiveUtilPct,
    reqMetrics,
  };
}

function simulateStaticBatching(reqs: RequestSpec[], maxBatchSize: number): PolicyResult {
  const remaining = [...reqs].sort((a, b) => a.arrivalMs - b.arrivalMs);
  const blocks: IterBlock[] = [];
  const metricsMap = new Map<string, ReqMetrics>();
  let now = 0;
  let iterIndex = 0;

  while (remaining.length > 0) {
    // Wait until at least 1 request has arrived
    if (remaining[0].arrivalMs > now) {
      const nextArrival = remaining[0].arrivalMs;
      blocks.push({
        iterIndex: iterIndex++,
        startMs: now,
        endMs: nextArrival,
        totalTokens: 0,
        slots: Array.from({ length: maxBatchSize }, () => ({
          kind: 'idle',
          detail: '等待请求到达',
        })),
      });
      now = nextArrival;
    }

    // Grab up to maxBatchSize already arrived requests
    const batch: RequestSpec[] = [];
    while (batch.length < maxBatchSize && remaining.length > 0 && remaining[0].arrivalMs <= now) {
      batch.push(remaining.shift()!);
    }

    // Step 1: Monolithic Prefill for entire static batch (padded to max prompt len conceptually, compute = sum prompt)
    const prefillTokens = batch.reduce((s, r) => s + r.promptTokens, 0);
    const prefillDur = iterLatencyMs(prefillTokens);
    const prefillEnd = Math.round((now + prefillDur) * 10) / 10;

    const prefillSlots: SlotCell[] = Array.from({ length: maxBatchSize }, (_, i) => {
      const req = batch[i];
      if (!req) return { kind: 'idle', detail: '空闲槽位' };
      return {
        kind: 'prefill',
        reqId: req.id,
        tokens: req.promptTokens,
        detail: `${req.id} Prefill (${req.promptTokens} tok)`,
      };
    });

    blocks.push({
      iterIndex: iterIndex++,
      startMs: now,
      endMs: prefillEnd,
      totalTokens: prefillTokens,
      slots: prefillSlots,
    });

    for (const r of batch) {
      metricsMap.set(r.id, {
        id: r.id,
        arrivalMs: r.arrivalMs,
        firstTokenMs: prefillEnd,
        finishMs: prefillEnd,
        itls: [],
      });
    }
    now = prefillEnd;

    // Step 2: Lockstep Decode until the longest output in this batch finishes
    const maxOut = Math.max(...batch.map((r) => r.outputTokens));
    for (let step = 2; step <= maxOut; step++) {
      // Static batch computes all slots in batch (including padded finished ones)
      const dur = iterLatencyMs(batch.length);
      const end = Math.round((now + dur) * 10) / 10;

      const slots: SlotCell[] = Array.from({ length: maxBatchSize }, (_, i) => {
        const req = batch[i];
        if (!req) return { kind: 'idle', detail: '空闲槽位' };
        if (step <= req.outputTokens) {
          const m = metricsMap.get(req.id)!;
          m.itls.push(dur);
          m.finishMs = end;
          return {
            kind: 'decode',
            reqId: req.id,
            tokens: 1,
            detail: `${req.id} Decode #${step}/${req.outputTokens}`,
          };
        }
        return {
          kind: 'padding',
          reqId: req.id,
          tokens: 0,
          detail: `${req.id} 已完成，等待同批最长请求 (Padding 浪费)`,
        };
      });

      blocks.push({
        iterIndex: iterIndex++,
        startMs: now,
        endMs: end,
        totalTokens: batch.length,
        slots,
      });
      now = end;
    }
  }

  return summarizePolicy(
    'Static Batching (静态批处理)',
    '整批锁步执行：短请求提前结束后必须空等 Padding，新请求无法插队',
    '高浪费',
    blocks,
    reqs,
    metricsMap,
    maxBatchSize,
  );
}

interface ActiveContinuousReq {
  spec: RequestSpec;
  slot: number;
  generated: number;
  lastTokenMs: number;
}

function simulateContinuousBatching(reqs: RequestSpec[], maxBatchSize: number): PolicyResult {
  const queue = [...reqs].sort((a, b) => a.arrivalMs - b.arrivalMs);
  const active: ActiveContinuousReq[] = [];
  const blocks: IterBlock[] = [];
  const metricsMap = new Map<string, ReqMetrics>();
  let now = 0;
  let iterIndex = 0;

  const findFreeSlot = (): number => {
    const used = new Set(active.map((a) => a.slot));
    for (let i = 0; i < maxBatchSize; i++) {
      if (!used.has(i)) return i;
    }
    return -1;
  };

  while (queue.length > 0 || active.length > 0) {
    // Advance clock if nothing active and queue not yet arrived
    if (active.length === 0 && queue.length > 0 && queue[0].arrivalMs > now) {
      const nextArrival = queue[0].arrivalMs;
      blocks.push({
        iterIndex: iterIndex++,
        startMs: now,
        endMs: nextArrival,
        totalTokens: 0,
        slots: Array.from({ length: maxBatchSize }, () => ({
          kind: 'idle',
          detail: '等待请求到达',
        })),
      });
      now = nextArrival;
    }

    // Check newly arrived requests that fit in free slots (Prefill-prioritized non-chunked)
    const newlyAdmitted: { spec: RequestSpec; slot: number }[] = [];
    while (queue.length > 0 && queue[0].arrivalMs <= now && active.length + newlyAdmitted.length < maxBatchSize) {
      const slot = (() => {
        const used = new Set([...active.map((a) => a.slot), ...newlyAdmitted.map((n) => n.slot)]);
        for (let i = 0; i < maxBatchSize; i++) {
          if (!used.has(i)) return i;
        }
        return -1;
      })();
      if (slot === -1) break;
      newlyAdmitted.push({ spec: queue.shift()!, slot });
    }

    if (newlyAdmitted.length > 0) {
      // Monolithic prefill step — stalls currently decoding requests!
      const prefillTokens = newlyAdmitted.reduce((s, n) => s + n.spec.promptTokens, 0);
      const dur = iterLatencyMs(prefillTokens);
      const end = Math.round((now + dur) * 10) / 10;

      const slots: SlotCell[] = Array.from({ length: maxBatchSize }, () => ({
        kind: 'idle',
        detail: '空闲槽位',
      }));

      for (const a of active) {
        slots[a.slot] = {
          kind: 'stall',
          reqId: a.spec.id,
          tokens: 0,
          detail: `${a.spec.id} Decode 被长 Prefill 阻塞 (${dur}ms Stall!)`,
        };
      }
      for (const n of newlyAdmitted) {
        slots[n.slot] = {
          kind: 'prefill',
          reqId: n.spec.id,
          tokens: n.spec.promptTokens,
          detail: `${n.spec.id} 整段 Prefill (${n.spec.promptTokens} tok)`,
        };
        metricsMap.set(n.spec.id, {
          id: n.spec.id,
          arrivalMs: n.spec.arrivalMs,
          firstTokenMs: end,
          finishMs: end,
          itls: [],
        });
        if (n.spec.outputTokens > 1) {
          active.push({
            spec: n.spec,
            slot: n.slot,
            generated: 1,
            lastTokenMs: end,
          });
        }
      }

      blocks.push({
        iterIndex: iterIndex++,
        startMs: now,
        endMs: end,
        totalTokens: prefillTokens,
        slots,
      });
      now = end;
      continue;
    }

    // Pure Decode iteration for all active requests
    if (active.length > 0) {
      const dur = iterLatencyMs(active.length);
      const end = Math.round((now + dur) * 10) / 10;

      const slots: SlotCell[] = Array.from({ length: maxBatchSize }, () => ({
        kind: 'idle',
        detail: '空闲槽位',
      }));

      const nextActive: ActiveContinuousReq[] = [];
      for (const a of active) {
        const nextGen = a.generated + 1;
        const m = metricsMap.get(a.spec.id)!;
        const itl = Math.round((end - a.lastTokenMs) * 10) / 10;
        m.itls.push(itl);
        m.finishMs = end;

        slots[a.slot] = {
          kind: 'decode',
          reqId: a.spec.id,
          tokens: 1,
          detail: `${a.spec.id} Decode #${nextGen}/${a.spec.outputTokens} (ITL ${itl}ms)`,
        };

        if (nextGen < a.spec.outputTokens) {
          nextActive.push({
            ...a,
            generated: nextGen,
            lastTokenMs: end,
          });
        }
      }

      active.length = 0;
      active.push(...nextActive);

      blocks.push({
        iterIndex: iterIndex++,
        startMs: now,
        endMs: end,
        totalTokens: slots.filter((s) => s.kind === 'decode').length,
        slots,
      });
      now = end;
    } else if (findFreeSlot() === -1) {
      break;
    }
  }

  return summarizePolicy(
    'Continuous Batching (迭代级批处理)',
    '请求完成即释放槽位无 Padding，但整段长 Prefill 会导致在途 Decode 严重卡顿 (ITL 尖峰)',
    'Decode 卡顿',
    blocks,
    reqs,
    metricsMap,
    maxBatchSize,
  );
}

interface ActiveChunkedReq {
  spec: RequestSpec;
  slot: number;
  prefillDone: number;
  generated: number;
  lastTokenMs: number;
}

function simulateChunkedPrefill(
  reqs: RequestSpec[],
  maxBatchSize: number,
  chunkBudget: number,
): PolicyResult {
  const queue = [...reqs].sort((a, b) => a.arrivalMs - b.arrivalMs);
  const active: ActiveChunkedReq[] = [];
  const blocks: IterBlock[] = [];
  const metricsMap = new Map<string, ReqMetrics>();
  let now = 0;
  let iterIndex = 0;

  while (queue.length > 0 || active.length > 0) {
    if (active.length === 0 && queue.length > 0 && queue[0].arrivalMs > now) {
      const nextArrival = queue[0].arrivalMs;
      blocks.push({
        iterIndex: iterIndex++,
        startMs: now,
        endMs: nextArrival,
        totalTokens: 0,
        slots: Array.from({ length: maxBatchSize }, () => ({
          kind: 'idle',
          detail: '等待请求到达',
        })),
      });
      now = nextArrival;
    }

    // Admit arriving requests into any free slots
    while (queue.length > 0 && queue[0].arrivalMs <= now && active.length < maxBatchSize) {
      const used = new Set(active.map((a) => a.slot));
      let freeSlot = -1;
      for (let i = 0; i < maxBatchSize; i++) {
        if (!used.has(i)) {
          freeSlot = i;
          break;
        }
      }
      if (freeSlot === -1) break;
      const spec = queue.shift()!;
      active.push({
        spec,
        slot: freeSlot,
        prefillDone: 0,
        generated: 0,
        lastTokenMs: 0,
      });
    }

    // Sarathi-Serve / vLLM V1 scheduling:
    // 1) All currently decoding requests ALWAYS get 1 token first (piggybacked!)
    // 2) Remaining token budget is spent on prefill chunks in FIFO order
    const decodingReqs = active.filter((a) => a.prefillDone >= a.spec.promptTokens);
    const prefillingReqs = active.filter((a) => a.prefillDone < a.spec.promptTokens);

    let budgetLeft = Math.max(0, chunkBudget - decodingReqs.length);
    const prefillAlloc = new Map<string, number>();

    for (const p of prefillingReqs) {
      if (budgetLeft <= 0) break;
      const need = p.spec.promptTokens - p.prefillDone;
      const alloc = Math.min(need, budgetLeft);
      prefillAlloc.set(p.spec.id, alloc);
      budgetLeft -= alloc;
    }

    const totalIterTokens =
      decodingReqs.length + Array.from(prefillAlloc.values()).reduce((a, b) => a + b, 0);
    const dur = iterLatencyMs(totalIterTokens);
    const end = Math.round((now + dur) * 10) / 10;

    const slots: SlotCell[] = Array.from({ length: maxBatchSize }, () => ({
      kind: 'idle',
      detail: '空闲槽位',
    }));

    const nextActive: ActiveChunkedReq[] = [];
    for (const a of active) {
      if (a.prefillDone >= a.spec.promptTokens) {
        // Decode token
        const nextGen = a.generated + 1;
        const m = metricsMap.get(a.spec.id)!;
        const itl = Math.round((end - a.lastTokenMs) * 10) / 10;
        m.itls.push(itl);
        m.finishMs = end;

        slots[a.slot] = {
          kind: 'decode',
          reqId: a.spec.id,
          tokens: 1,
          detail: `${a.spec.id} Decode #${nextGen}/${a.spec.outputTokens} (搭便车融合, ITL ${itl}ms)`,
        };

        if (nextGen < a.spec.outputTokens) {
          nextActive.push({ ...a, generated: nextGen, lastTokenMs: end });
        }
      } else {
        const chunk = prefillAlloc.get(a.spec.id) ?? 0;
        if (chunk > 0) {
          const newDone = a.prefillDone + chunk;
          const finishedPrefill = newDone >= a.spec.promptTokens;
          slots[a.slot] = {
            kind: 'prefill',
            reqId: a.spec.id,
            tokens: chunk,
            detail: `${a.spec.id} Prefill 分块 +${chunk} (${newDone}/${a.spec.promptTokens})`,
          };
          if (finishedPrefill) {
            metricsMap.set(a.spec.id, {
              id: a.spec.id,
              arrivalMs: a.spec.arrivalMs,
              firstTokenMs: end,
              finishMs: end,
              itls: [],
            });
            if (a.spec.outputTokens > 1) {
              nextActive.push({
                ...a,
                prefillDone: newDone,
                generated: 1,
                lastTokenMs: end,
              });
            }
          } else {
            nextActive.push({ ...a, prefillDone: newDone });
          }
        } else {
          // Waiting for budget in next iteration
          slots[a.slot] = {
            kind: 'idle',
            reqId: a.spec.id,
            tokens: 0,
            detail: `${a.spec.id} 排队等待下轮 Token Budget`,
          };
          nextActive.push(a);
        }
      }
    }

    active.length = 0;
    active.push(...nextActive);

    blocks.push({
      iterIndex: iterIndex++,
      startMs: now,
      endMs: end,
      totalTokens: totalIterTokens,
      slots,
    });
    now = end;
  }

  return summarizePolicy(
    `Chunked Prefill (分块预填充, B=${chunkBudget})`,
    '长 Prompt 按 Token Budget 切片，Decode 搭便车零阻塞，兼顾低 P99 ITL 与高吞吐',
    '现代默认 (vLLM V1)',
    blocks,
    reqs,
    metricsMap,
    maxBatchSize,
  );
}

const SLOT_COLORS: Record<SlotKind, { fill: string; darkFill: string; label: string }> = {
  prefill: { fill: '#4f46e5', darkFill: '#6366f1', label: 'Prefill 计算' },
  decode: { fill: '#0d9488', darkFill: '#14b8a6', label: 'Decode 生成' },
  padding: { fill: '#f59e0b', darkFill: '#d97706', label: 'Padding 浪费' },
  stall: { fill: '#e11d48', darkFill: '#f43f5e', label: 'Decode 被阻塞 (Stall)' },
  idle: { fill: '#e4e4e7', darkFill: '#1e293b', label: '空闲槽位' },
};

export function BatchingSchedulerSim() {
  const [workloadKey, setWorkloadKey] = useState<WorkloadKey>('mixed');
  const [chunkBudget, setChunkBudget] = useState<number>(512);
  const [maxBatchSize, setMaxBatchSize] = useState<number>(4);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentMs, setCurrentMs] = useState<number>(0);
  const [hoveredInfo, setHoveredInfo] = useState<string | null>(null);

  const workload = WORKLOADS[workloadKey];

  const results = useMemo(() => {
    const staticRes = simulateStaticBatching(workload.requests, maxBatchSize);
    const contRes = simulateContinuousBatching(workload.requests, maxBatchSize);
    const chunkRes = simulateChunkedPrefill(workload.requests, maxBatchSize, chunkBudget);
    return [staticRes, contRes, chunkRes];
  }, [workload, maxBatchSize, chunkBudget]);

  const maxHorizonMs = useMemo(
    () => Math.max(...results.map((r) => r.makespanMs), 100),
    [results],
  );

  // Initialize cursor to full view when parameters change so user sees full comparison immediately,
  // or keep clamped when playing.
  useEffect(() => {
    setCurrentMs(maxHorizonMs);
    setIsPlaying(false);
  }, [workloadKey, chunkBudget, maxBatchSize, maxHorizonMs]);

  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setCurrentMs((prev) => {
        const next = prev + 28;
        if (next >= maxHorizonMs) {
          setIsPlaying(false);
          return maxHorizonMs;
        }
        return next;
      });
    }, 65);
    return () => window.clearInterval(timer);
  }, [isPlaying, maxHorizonMs]);

  const handlePlayToggle = () => {
    if (isPlaying) {
      setIsPlaying(false);
    } else {
      if (currentMs >= maxHorizonMs - 1) {
        setCurrentMs(0);
      }
      setIsPlaying(true);
    }
  };

  const handleStep = () => {
    setIsPlaying(false);
    setCurrentMs((prev) => {
      if (prev >= maxHorizonMs) return 35;
      return Math.min(maxHorizonMs, Math.round(prev + 35));
    });
  };

  const handleReset = () => {
    setIsPlaying(false);
    setCurrentMs(0);
  };

  const p99ReductionPct = useMemo(() => {
    const contP99 = results[1].p99ItlMs;
    const chunkP99 = results[2].p99ItlMs;
    if (contP99 <= 0) return 0;
    return Math.max(0, ((contP99 - chunkP99) / contP99) * 100);
  }, [results]);

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-stone-50/80 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-indigo-600/10 dark:bg-indigo-500/20 text-indigo-600 dark:text-indigo-400 flex items-center justify-center">
            <Layers className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-zinc-900 dark:text-slate-100">
              调度策略实时模拟器：Static vs Continuous vs Chunked Prefill
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400">
              同一请求流并行驱动三种推理调度器，观察长 Prompt 引发的 Padding 浪费与 Decode Stall
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300 border border-emerald-200/70 dark:border-emerald-800/60 tabular-nums">
            <Zap className="w-3 h-3" />
            P99 ITL 降幅 {p99ReductionPct.toFixed(0)}%
          </span>
        </div>
      </div>

      {/* Controls Bar */}
      <div className="px-5 py-3.5 border-b border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900 flex flex-wrap items-center justify-between gap-4">
        {/* Playback */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={handlePlayToggle}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 hover:bg-indigo-700 text-white transition-colors"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {isPlaying ? '暂停' : currentMs >= maxHorizonMs ? '重播动画' : '播放'}
          </button>
          <button
            type="button"
            onClick={handleStep}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-zinc-200 dark:border-slate-700 text-zinc-700 dark:text-slate-200 hover:bg-zinc-50 dark:hover:bg-slate-800 transition-colors"
          >
            <StepForward className="w-3.5 h-3.5" />
            单步
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-zinc-200 dark:border-slate-700 text-zinc-700 dark:text-slate-200 hover:bg-zinc-50 dark:hover:bg-slate-800 transition-colors"
            title="重置时间轴到 0ms"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <div className="ml-2 flex items-center gap-1.5 text-xs text-zinc-600 dark:text-slate-300 tabular-nums">
            <Clock className="w-3.5 h-3.5 text-zinc-400" />
            <span className="font-mono font-medium">{Math.round(currentMs)}ms</span>
            <span className="text-zinc-400">/ {Math.round(maxHorizonMs)}ms</span>
          </div>
        </div>

        {/* Sliders & Presets */}
        <div className="flex flex-wrap items-center gap-4 text-xs">
          <div className="flex items-center gap-1.5">
            <span className="text-zinc-500 dark:text-slate-400">流量模式:</span>
            <div className="inline-flex rounded-lg border border-zinc-200 dark:border-slate-700 p-0.5 bg-zinc-50 dark:bg-slate-950">
              {(Object.keys(WORKLOADS) as WorkloadKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setWorkloadKey(key)}
                  className={`px-2 py-1 rounded-md text-xs font-medium transition-colors ${
                    workloadKey === key
                      ? 'bg-white dark:bg-slate-800 text-indigo-600 dark:text-indigo-400 shadow-sm'
                      : 'text-zinc-600 dark:text-slate-400 hover:text-zinc-900 dark:hover:text-slate-200'
                  }`}
                >
                  {key === 'mixed' ? '长短混合' : '双4K冲击'}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-zinc-500 dark:text-slate-400">Chunk Budget:</span>
            <div className="inline-flex rounded-lg border border-zinc-200 dark:border-slate-700 p-0.5 bg-zinc-50 dark:bg-slate-950 tabular-nums">
              {[256, 512, 1024, 2048].map((b) => (
                <button
                  key={b}
                  type="button"
                  onClick={() => setChunkBudget(b)}
                  className={`px-2 py-1 rounded-md text-xs font-mono transition-colors ${
                    chunkBudget === b
                      ? 'bg-indigo-600 text-white font-semibold'
                      : 'text-zinc-600 dark:text-slate-400 hover:text-zinc-900 dark:hover:text-slate-200'
                  }`}
                >
                  {b}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-zinc-500 dark:text-slate-400">Max Batch:</span>
            <div className="inline-flex rounded-lg border border-zinc-200 dark:border-slate-700 p-0.5 bg-zinc-50 dark:bg-slate-950 tabular-nums">
              {[2, 3, 4, 6].map((bs) => (
                <button
                  key={bs}
                  type="button"
                  onClick={() => setMaxBatchSize(bs)}
                  className={`px-2 py-1 rounded-md text-xs font-mono transition-colors ${
                    maxBatchSize === bs
                      ? 'bg-teal-600 text-white font-semibold'
                      : 'text-zinc-600 dark:text-slate-400 hover:text-zinc-900 dark:hover:text-slate-200'
                  }`}
                >
                  {bs}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Incoming Request Strip + Timeline Scrubber */}
      <div className="px-5 py-3 bg-stone-50/60 dark:bg-slate-950/40 border-b border-zinc-200 dark:border-slate-800 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-slate-400 mr-1">
              请求流:
            </span>
            {workload.requests.map((r) => {
              const arrived = currentMs >= r.arrivalMs;
              return (
                <span
                  key={r.id}
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-mono border tabular-nums transition-opacity ${
                    arrived ? 'opacity-100' : 'opacity-40'
                  } ${
                    r.isLong
                      ? 'bg-amber-50 dark:bg-amber-950/50 border-amber-300/80 dark:border-amber-700/60 text-amber-800 dark:text-amber-300 font-semibold'
                      : 'bg-white dark:bg-slate-900 border-zinc-200 dark:border-slate-700 text-zinc-700 dark:text-slate-300'
                  }`}
                >
                  <span>{r.id}</span>
                  <span className="text-zinc-400 dark:text-slate-500">@{r.arrivalMs}ms</span>
                  <span>
                    P:{r.promptTokens}→D:{r.outputTokens}
                  </span>
                </span>
              );
            })}
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[11px]">
            {(['prefill', 'decode', 'padding', 'stall', 'idle'] as SlotKind[]).map((k) => (
              <span key={k} className="inline-flex items-center gap-1.5 text-zinc-600 dark:text-slate-300">
                <span
                  className="w-2.5 h-2.5 rounded-sm inline-block"
                  style={{ backgroundColor: SLOT_COLORS[k].fill }}
                />
                {SLOT_COLORS[k].label}
              </span>
            ))}
          </div>
        </div>

        {/* Scrubber */}
        <div className="flex items-center gap-3">
          <span className="text-[11px] text-zinc-500 dark:text-slate-400 shrink-0">时间轴拖动:</span>
          <input
            type="range"
            min={0}
            max={Math.ceil(maxHorizonMs)}
            value={Math.round(currentMs)}
            onChange={(e) => {
              setIsPlaying(false);
              setCurrentMs(Number(e.target.value));
            }}
            aria-label="模拟时间轴 (ms)"
            className="w-full accent-indigo-600 dark:accent-indigo-400 h-1.5 rounded-lg cursor-pointer"
          />
        </div>
      </div>

      {/* 3 Synchronized Gantt Timelines */}
      <div className="p-5 space-y-4">
        {results.map((res, pIdx) => {
          const rowH = 18;
          const gapY = 3;
          const chartH = maxBatchSize * (rowH + gapY) + 18;
          const svgW = 860;
          const leftPad = 46;
          const rightPad = 14;
          const plotW = svgW - leftPad - rightPad;
          const xScale = (ms: number) => leftPad + (ms / maxHorizonMs) * plotW;
          const playheadX = xScale(Math.min(currentMs, maxHorizonMs));

          const tagColor =
            pIdx === 0
              ? 'bg-amber-50 dark:bg-amber-950/50 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-800/60'
              : pIdx === 1
                ? 'bg-rose-50 dark:bg-rose-950/50 text-rose-700 dark:text-rose-300 border-rose-200 dark:border-rose-800/60'
                : 'bg-emerald-50 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800/60';

          return (
            <div
              key={res.name}
              className="rounded-xl border border-zinc-200/90 dark:border-slate-800 bg-stone-50/40 dark:bg-slate-950/50 p-3.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                    {res.name}
                  </span>
                  <span className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${tagColor}`}>
                    {res.tag}
                  </span>
                </div>
                <div className="flex items-center gap-3 text-[11px] text-zinc-500 dark:text-slate-400 tabular-nums">
                  <span>
                    总耗时 <strong className="text-zinc-800 dark:text-slate-200">{res.makespanMs.toFixed(0)}ms</strong>
                  </span>
                  <span>
                    P99 ITL{' '}
                    <strong
                      className={
                        res.p99ItlMs > 120
                          ? 'text-rose-600 dark:text-rose-400'
                          : 'text-emerald-600 dark:text-emerald-400'
                      }
                    >
                      {res.p99ItlMs.toFixed(1)}ms
                    </strong>
                  </span>
                  <span>
                    有效槽位率{' '}
                    <strong className="text-indigo-600 dark:text-indigo-400">
                      {res.effectiveUtilPct.toFixed(1)}%
                    </strong>
                  </span>
                </div>
              </div>
              <p className="text-[11px] text-zinc-500 dark:text-slate-400 mb-2">{res.subtitle}</p>

              <div className="w-full overflow-x-auto">
                <svg
                  viewBox={`0 0 ${svgW} ${chartH}`}
                  className="w-full min-w-[600px] h-auto select-none"
                  role="img"
                  aria-label={`${res.name} GPU Slot Gantt Chart`}
                >
                  <defs>
                    <pattern
                      id={`hatch-pad-${pIdx}`}
                      width="6"
                      height="6"
                      patternUnits="userSpaceOnUse"
                      patternTransform="rotate(45)"
                    >
                      <rect width="6" height="6" fill="#f59e0b" fillOpacity="0.25" />
                      <line x1="0" y1="0" x2="0" y2="6" stroke="#d97706" strokeWidth="2" />
                    </pattern>
                    <pattern
                      id={`hatch-stall-${pIdx}`}
                      width="6"
                      height="6"
                      patternUnits="userSpaceOnUse"
                      patternTransform="rotate(-45)"
                    >
                      <rect width="6" height="6" fill="#f43f5e" fillOpacity="0.28" />
                      <line x1="0" y1="0" x2="0" y2="6" stroke="#e11d48" strokeWidth="2.2" />
                    </pattern>
                  </defs>

                  {/* Slot Row Labels */}
                  {Array.from({ length: maxBatchSize }).map((_, sIdx) => {
                    const y = sIdx * (rowH + gapY);
                    return (
                      <g key={sIdx}>
                        <text
                          x={leftPad - 6}
                          y={y + rowH / 2 + 3.5}
                          textAnchor="end"
                          className="fill-zinc-500 dark:fill-slate-400 text-[10px] font-mono"
                        >
                          Slot {sIdx}
                        </text>
                        <rect
                          x={leftPad}
                          y={y}
                          width={plotW}
                          height={rowH}
                          rx={3}
                          className="fill-zinc-100 dark:fill-slate-900"
                        />
                      </g>
                    );
                  })}

                  {/* Iteration Blocks */}
                  {res.blocks.map((block) => {
                    if (block.startMs > currentMs) return null;
                    const visibleEnd = Math.min(block.endMs, currentMs);
                    const x = xScale(block.startMs);
                    const w = Math.max(1.5, xScale(visibleEnd) - x - 0.8);

                    return (
                      <g key={block.iterIndex}>
                        {block.slots.map((cell, sIdx) => {
                          if (cell.kind === 'idle') return null;
                          const y = sIdx * (rowH + gapY);
                          const fill =
                            cell.kind === 'padding'
                              ? `url(#hatch-pad-${pIdx})`
                              : cell.kind === 'stall'
                                ? `url(#hatch-stall-${pIdx})`
                                : SLOT_COLORS[cell.kind].fill;

                          return (
                            <g
                              key={sIdx}
                              onMouseEnter={() =>
                                setHoveredInfo(
                                  `[${res.name}] Iter #${block.iterIndex + 1} (${block.startMs.toFixed(0)}–${block.endMs.toFixed(0)}ms, 总 ${block.totalTokens} tok) · Slot ${sIdx}: ${cell.detail}`,
                                )
                              }
                              onMouseLeave={() => setHoveredInfo(null)}
                              className="cursor-pointer"
                            >
                              <rect
                                x={x}
                                y={y}
                                width={w}
                                height={rowH}
                                rx={2.5}
                                fill={fill}
                                stroke={
                                  cell.kind === 'stall'
                                    ? '#e11d48'
                                    : cell.kind === 'padding'
                                      ? '#d97706'
                                      : 'none'
                                }
                                strokeWidth={cell.kind === 'stall' || cell.kind === 'padding' ? 0.7 : 0}
                              />
                              {w > 22 && cell.reqId && (
                                <text
                                  x={x + w / 2}
                                  y={y + rowH / 2 + 3.2}
                                  textAnchor="middle"
                                  className={`text-[9px] font-mono font-semibold pointer-events-none ${
                                    cell.kind === 'padding' || cell.kind === 'stall'
                                      ? 'fill-zinc-900 dark:fill-white'
                                      : 'fill-white'
                                  }`}
                                >
                                  {cell.kind === 'prefill'
                                    ? `${cell.reqId} P`
                                    : cell.kind === 'decode'
                                      ? `${cell.reqId}`
                                      : cell.kind === 'stall'
                                        ? 'STALL'
                                        : 'PAD'}
                                </text>
                              )}
                            </g>
                          );
                        })}
                      </g>
                    );
                  })}

                  {/* Time Axis ticks */}
                  {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                    const ms = Math.round(maxHorizonMs * frac);
                    const tx = xScale(ms);
                    return (
                      <g key={frac}>
                        <line
                          x1={tx}
                          y1={0}
                          x2={tx}
                          y2={maxBatchSize * (rowH + gapY)}
                          className="stroke-zinc-300/60 dark:stroke-slate-700/60"
                          strokeDasharray="2 2"
                          strokeWidth={0.8}
                        />
                        <text
                          x={tx}
                          y={chartH - 3}
                          textAnchor={frac === 1 ? 'end' : frac === 0 ? 'start' : 'middle'}
                          className="fill-zinc-400 dark:fill-slate-500 text-[9px] font-mono"
                        >
                          {ms}ms
                        </text>
                      </g>
                    );
                  })}

                  {/* Playhead */}
                  <line
                    x1={playheadX}
                    y1={0}
                    x2={playheadX}
                    y2={maxBatchSize * (rowH + gapY)}
                    className="stroke-indigo-600 dark:stroke-cyan-400"
                    strokeWidth={1.6}
                  />
                </svg>
              </div>
            </div>
          );
        })}

        {/* Hover Inspector Bar */}
        <div className="min-h-[28px] px-3 py-1.5 rounded-lg bg-zinc-100/80 dark:bg-slate-800/70 text-xs text-zinc-600 dark:text-slate-300 flex items-center gap-2 font-mono">
          <Activity className="w-3.5 h-3.5 text-indigo-500 shrink-0" />
          <span className="truncate">
            {hoveredInfo ?? '悬停任意时间片块查看该 Iteration 的 Token 构成、延迟与阻塞详情'}
          </span>
        </div>

        {/* Metrics Comparison Table */}
        <div className="overflow-x-auto rounded-xl border border-zinc-200 dark:border-slate-800">
          <table className="w-full text-xs text-left">
            <thead className="bg-stone-50 dark:bg-slate-950/80 text-zinc-600 dark:text-slate-400 border-b border-zinc-200 dark:border-slate-800">
              <tr>
                <th className="py-2.5 px-3.5 font-semibold">调度策略</th>
                <th className="py-2.5 px-3 font-semibold text-right">Avg TTFT (首字延迟)</th>
                <th className="py-2.5 px-3 font-semibold text-right">P99 ITL (最大卡顿)</th>
                <th className="py-2.5 px-3 font-semibold text-right">总吞吐 (tok/s)</th>
                <th className="py-2.5 px-3 font-semibold text-right">Decode 吞吐</th>
                <th className="py-2.5 px-3 font-semibold text-right">有效槽位利用率</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100 dark:divide-slate-800/80 tabular-nums">
              {results.map((res, idx) => (
                <tr
                  key={res.name}
                  className={
                    idx === 2
                      ? 'bg-emerald-50/40 dark:bg-emerald-950/20 font-medium'
                      : 'bg-white dark:bg-slate-900/60'
                  }
                >
                  <td className="py-2.5 px-3.5 text-zinc-900 dark:text-slate-100 font-medium">
                    {res.name}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono text-zinc-700 dark:text-slate-200">
                    {res.avgTtftMs.toFixed(1)} ms
                  </td>
                  <td
                    className={`py-2.5 px-3 text-right font-mono font-semibold ${
                      res.p99ItlMs > 120
                        ? 'text-rose-600 dark:text-rose-400'
                        : res.p99ItlMs < 65
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : 'text-amber-600 dark:text-amber-400'
                    }`}
                  >
                    {res.p99ItlMs.toFixed(1)} ms
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono text-zinc-700 dark:text-slate-200">
                    {Math.round(res.totalTokPerSec).toLocaleString()} tok/s
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono text-zinc-700 dark:text-slate-200">
                    {res.decodeTokPerSec.toFixed(1)} tok/s
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono text-indigo-600 dark:text-indigo-400">
                    {res.effectiveUtilPct.toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Hands-on Experiment Suggestions */}
        <div className="rounded-xl border border-indigo-200/70 dark:border-indigo-900/60 bg-indigo-50/50 dark:bg-indigo-950/30 p-3.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-indigo-800 dark:text-indigo-300 mb-1.5">
            <Lightbulb className="w-3.5 h-3.5" />
            动手实验建议
          </div>
          <ul className="text-xs text-indigo-950/80 dark:text-slate-300 space-y-1 list-disc list-inside leading-relaxed">
            <li>
              <strong>对比红色 STALL 与黄色 PAD：</strong>
              观察 <code className="font-mono">R4 (4096 tok)</code> 在 75ms 到达时，Continuous Batching 虽然消除了静态批处理的 Padding 浪费，但把正在生成的 R1/R2 整整冻结了 ~243ms（P99 ITL 飙升）。
            </li>
            <li>
              <strong>调节 Chunk Budget（256 → 512 → 2048）：</strong>
              把预算从 <code className="font-mono">512</code> 降到 <code className="font-mono">256</code>，观察 P99 ITL 进一步压低但总耗时略增（因为增加了额外的 Weight 读取次数的固定开销）；拉到 <code className="font-mono">2048</code> 时 ITL 恶化，体会 Sarathi-Serve 的吞吐-延迟帕累托权衡。
            </li>
            <li>
              <strong>切换到「双 4K 冲击」并将 Max Batch 调为 2：</strong>
              观察低并发槽位下 Static Batching 的队头阻塞（TTFT 急剧恶化）与 Chunked Prefill 维持平稳流式输出的优势。
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
