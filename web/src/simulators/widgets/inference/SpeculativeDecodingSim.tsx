import { useState, useEffect, useMemo, useCallback } from 'react';
import {
  Play,
  Pause,
  StepForward,
  RotateCcw,
  Shuffle,
  Sparkles,
  Check,
  X,
  Lightbulb,
  Zap,
} from 'lucide-react';

type SpecMode = 'draft_model' | 'mtp_eagle';
type RoundPhase = 'idle' | 'drafting' | 'verifying' | 'resolved';

interface TokenCandidate {
  pos: number;
  draftToken: string;
  targetToken: string;
  qProb: number;
  pProb: number;
  status: 'pending' | 'accepted' | 'rejected' | 'discarded';
}

interface RoundRecord {
  roundId: number;
  kProposed: number;
  acceptedCount: number;
  emittedTokens: string[];
  hadBonus: boolean;
  candidates: TokenCandidate[];
  correctionOrBonusToken: string;
  targetUnitsSpent: number;
}

const TARGET_STREAM: { target: string; wrongDraft: string }[] = [
  { target: 'FlashAttention', wrongDraft: 'StandardAttn' },
  { target: 'avoids', wrongDraft: 'reduces' },
  { target: 'materializing', wrongDraft: 'computing' },
  { target: 'the', wrongDraft: 'any' },
  { target: 'N×N', wrongDraft: 'dense' },
  { target: 'attention', wrongDraft: 'softmax' },
  { target: 'matrix', wrongDraft: 'tensor' },
  { target: 'in', wrongDraft: 'on' },
  { target: 'slow', wrongDraft: 'global' },
  { target: 'HBM', wrongDraft: 'DRAM' },
  { target: 'by', wrongDraft: 'via' },
  { target: 'tiling', wrongDraft: 'splitting' },
  { target: 'Q,K,V', wrongDraft: 'blocks' },
  { target: 'into', wrongDraft: 'inside' },
  { target: 'on-chip', wrongDraft: 'fast' },
  { target: 'SRAM', wrongDraft: 'cache' },
  { target: 'with', wrongDraft: 'using' },
  { target: 'online', wrongDraft: 'fused' },
  { target: 'softmax', wrongDraft: 'scaling' },
  { target: 'rescaling', wrongDraft: 'updates' },
  { target: 'and', wrongDraft: 'while' },
  { target: 'KV', wrongDraft: 'page' },
  { target: 'paging', wrongDraft: 'sharing' },
  { target: 'boosts', wrongDraft: 'lifts' },
  { target: 'decode', wrongDraft: 'prefill' },
  { target: 'throughput', wrongDraft: 'latency' },
  { target: 'by', wrongDraft: 'over' },
  { target: 'eliminating', wrongDraft: 'removing' },
  { target: 'memory', wrongDraft: 'compute' },
  { target: 'fragmentation.', wrongDraft: 'bottlenecks.' },
];

function expectedTokensPerStep(alpha: number, k: number): number {
  if (Math.abs(1 - alpha) < 1e-6) return k + 1;
  return (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
}

function expectedSpeedup(alpha: number, k: number, c: number): number {
  return expectedTokensPerStep(alpha, k) / (k * c + 1);
}

// Seeded PRNG for clean reproducible rolls
function nextRand(seed: number): { val: number; nextSeed: number } {
  const s = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return { val: s / 4294967296, nextSeed: s };
}

export function SpeculativeDecodingSim() {
  const [mode, setMode] = useState<SpecMode>('mtp_eagle');
  const [lookaheadK, setLookaheadK] = useState<number>(4);
  const [alpha, setAlpha] = useState<number>(0.78);
  const [costRatioC, setCostRatioC] = useState<number>(0.04);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  const [seed, setSeed] = useState<number>(4219);
  const [cursorIdx, setCursorIdx] = useState<number>(0);
  const [phase, setPhase] = useState<RoundPhase>('idle');
  const [activeCandidates, setActiveCandidates] = useState<TokenCandidate[]>([]);
  const [activeBonusOrCorr, setActiveBonusOrCorr] = useState<{
    token: string;
    isBonus: boolean;
  } | null>(null);
  const [history, setHistory] = useState<RoundRecord[]>([]);

  const handleModeSwitch = (nextMode: SpecMode) => {
    setMode(nextMode);
    if (nextMode === 'mtp_eagle') {
      setCostRatioC(0.03);
      setAlpha(0.8);
      setLookaheadK(4);
    } else {
      setCostRatioC(0.1);
      setAlpha(0.72);
      setLookaheadK(4);
    }
  };

  const resetPlayback = useCallback((newSeed?: number) => {
    setIsPlaying(false);
    setCursorIdx(0);
    setPhase('idle');
    setActiveCandidates([]);
    setActiveBonusOrCorr(null);
    setHistory([]);
    if (newSeed !== undefined) setSeed(newSeed);
  }, []);

  const advanceStep = useCallback(() => {
    // Wrap if sequence completed
    if (cursorIdx >= TARGET_STREAM.length && phase === 'resolved') {
      resetPlayback(seed + 137);
      return;
    }

    if (phase === 'idle' || phase === 'resolved') {
      // Phase 1: Draft model / MTP head proposes K tokens
      const k = Math.min(lookaheadK, Math.max(1, TARGET_STREAM.length - cursorIdx));
      let s = seed + cursorIdx * 31 + history.length * 17;
      const cands: TokenCandidate[] = [];
      for (let i = 0; i < k; i++) {
        const item = TARGET_STREAM[(cursorIdx + i) % TARGET_STREAM.length];
        const r1 = nextRand(s);
        s = r1.nextSeed;
        const r2 = nextRand(s);
        s = r2.nextSeed;

        const willAccept = r1.val < alpha;
        const qProb = Number((0.55 + r2.val * 0.4).toFixed(2));
        const pProb = willAccept
          ? Number(Math.min(0.99, qProb * (0.95 + r2.val * 0.25)).toFixed(2))
          : Number(Math.max(0.06, qProb * (0.15 + r2.val * 0.35)).toFixed(2));

        cands.push({
          pos: cursorIdx + i,
          draftToken: willAccept ? item.target : item.wrongDraft,
          targetToken: item.target,
          qProb,
          pProb,
          status: 'pending',
        });
      }
      setSeed(s);
      setActiveCandidates(cands);
      setActiveBonusOrCorr(null);
      setPhase('drafting');
      return;
    }

    if (phase === 'drafting') {
      // Phase 2: Target LLM verifies all K+1 positions in ONE parallel forward pass
      setPhase('verifying');
      return;
    }

    if (phase === 'verifying') {
      // Phase 3: Lossless rejection sampling resolves accepted prefix + correction/bonus token
      let firstRejectIdx = -1;
      const resolved: TokenCandidate[] = activeCandidates.map((c, idx) => {
        if (firstRejectIdx !== -1) {
          return { ...c, status: 'discarded' };
        }
        const accepted = c.draftToken === c.targetToken;
        if (!accepted) {
          firstRejectIdx = idx;
          return { ...c, status: 'rejected' };
        }
        return { ...c, status: 'accepted' };
      });

      const acceptedTokens = resolved
        .filter((c) => c.status === 'accepted')
        .map((c) => c.draftToken);
      const allAccepted = firstRejectIdx === -1;

      const corrOrBonusToken = allAccepted
        ? TARGET_STREAM[(cursorIdx + resolved.length) % TARGET_STREAM.length].target
        : resolved[firstRejectIdx].targetToken;

      const emittedTokens = [...acceptedTokens, corrOrBonusToken];
      const nextCursor = Math.min(TARGET_STREAM.length, cursorIdx + emittedTokens.length);

      const record: RoundRecord = {
        roundId: history.length + 1,
        kProposed: resolved.length,
        acceptedCount: acceptedTokens.length,
        emittedTokens,
        hadBonus: allAccepted,
        candidates: resolved,
        correctionOrBonusToken: corrOrBonusToken,
        targetUnitsSpent: resolved.length * costRatioC + 1,
      };

      setActiveCandidates(resolved);
      setActiveBonusOrCorr({ token: corrOrBonusToken, isBonus: allAccepted });
      setHistory((prev) => [...prev, record]);
      setCursorIdx(nextCursor);
      setPhase('resolved');

      if (nextCursor >= TARGET_STREAM.length) {
        setIsPlaying(false);
      }
    }
  }, [activeCandidates, alpha, costRatioC, cursorIdx, history.length, lookaheadK, phase, resetPlayback, seed]);

  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      advanceStep();
    }, 850);
    return () => window.clearInterval(timer);
  }, [isPlaying, advanceStep]);

  // Theoretical curve & optimal K*
  const curveStats = useMemo(() => {
    const ks = Array.from({ length: 12 }, (_, i) => i + 1);
    const points = ks.map((k) => ({
      k,
      speedup: expectedSpeedup(alpha, k, costRatioC),
      mtpCompare: expectedSpeedup(alpha, k, 0.03),
      draftCompare: expectedSpeedup(alpha, k, 0.12),
    }));
    let optimalK = 1;
    let maxSpeedup = -Infinity;
    for (const pt of points) {
      if (pt.speedup > maxSpeedup) {
        maxSpeedup = pt.speedup;
        optimalK = pt.k;
      }
    }
    const currentSpeedup = expectedSpeedup(alpha, lookaheadK, costRatioC);
    const currentExpTokens = expectedTokensPerStep(alpha, lookaheadK);
    return { points, optimalK, maxSpeedup, currentSpeedup, currentExpTokens };
  }, [alpha, costRatioC, lookaheadK]);

  // Empirical stats from simulation history
  const empiricalStats = useMemo(() => {
    const totalEmitted = history.reduce((s, r) => s + r.emittedTokens.length, 0);
    const totalUnits = history.reduce((s, r) => s + r.targetUnitsSpent, 0);
    const totalProposed = history.reduce((s, r) => s + r.kProposed, 0);
    const totalAccepted = history.reduce((s, r) => s + r.acceptedCount, 0);
    const speedup = totalUnits > 0 ? totalEmitted / totalUnits : 0;
    const empAlpha = totalProposed > 0 ? totalAccepted / totalProposed : 0;
    return { totalEmitted, totalUnits, speedup, empAlpha };
  }, [history]);

  // Committed output tokens so far
  const committedTokens = useMemo(
    () => history.flatMap((r) => r.emittedTokens),
    [history],
  );

  // SVG chart scaling
  const svgW = 540;
  const svgH = 210;
  const padL = 44;
  const padR = 18;
  const padT = 18;
  const padB = 30;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const maxY = Math.max(
    4.5,
    Math.ceil(Math.max(...curveStats.points.map((p) => Math.max(p.speedup, p.mtpCompare))) + 0.5),
  );
  const xOf = (k: number) => padL + ((k - 1) / 11) * plotW;
  const yOf = (val: number) => padT + plotH - (Math.max(0, Math.min(maxY, val)) / maxY) * plotH;

  const mainPath = curveStats.points
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(p.k).toFixed(1)} ${yOf(p.speedup).toFixed(1)}`)
    .join(' ');
  const ghostPath = curveStats.points
    .map(
      (p, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${xOf(p.k).toFixed(1)} ${yOf(
          mode === 'mtp_eagle' ? p.draftCompare : p.mtpCompare,
        ).toFixed(1)}`,
    )
    .join(' ');

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="px-5 py-4 border-b border-zinc-200 dark:border-slate-800 bg-stone-50/80 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-indigo-600/10 dark:bg-indigo-500/20 text-indigo-600 dark:text-indigo-400 flex items-center justify-center">
            <Sparkles className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-zinc-900 dark:text-slate-100">
              投机采样 (Speculative Decoding) & DeepSeek MTP 步进动画与加速分析
            </h3>
            <p className="text-xs text-zinc-500 dark:text-slate-400">
              用单次并行 Verify 吃满 Decode 阶段闲置算力，实现严格数学无损的多 Token 并发生成
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-xs tabular-nums">
          <span
            className={`px-2.5 py-1 rounded-full font-semibold border ${
              curveStats.currentSpeedup >= 1.0
                ? 'bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800/60'
                : 'bg-rose-50 dark:bg-rose-950/60 text-rose-700 dark:text-rose-300 border-rose-200 dark:border-rose-800/60'
            }`}
          >
            理论加速 {curveStats.currentSpeedup.toFixed(2)}× (最优 K*={curveStats.optimalK})
          </span>
        </div>
      </div>

      {/* Mode + Sliders Bar */}
      <div className="px-5 py-3.5 border-b border-zinc-200 dark:border-slate-800 bg-white dark:bg-slate-900 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
        {/* Mode Switch */}
        <div className="space-y-1.5">
          <div className="font-medium text-zinc-700 dark:text-slate-300">起草架构模式</div>
          <div className="grid grid-cols-2 gap-1 p-0.5 rounded-lg border border-zinc-200 dark:border-slate-700 bg-zinc-50 dark:bg-slate-950">
            <button
              type="button"
              onClick={() => handleModeSwitch('draft_model')}
              className={`py-1.5 px-2 rounded-md font-medium transition-colors ${
                mode === 'draft_model'
                  ? 'bg-white dark:bg-slate-800 text-indigo-600 dark:text-indigo-400 shadow-sm'
                  : 'text-zinc-600 dark:text-slate-400'
              }`}
            >
              独立 Draft 模型
            </button>
            <button
              type="button"
              onClick={() => handleModeSwitch('mtp_eagle')}
              className={`py-1.5 px-2 rounded-md font-medium transition-colors ${
                mode === 'mtp_eagle'
                  ? 'bg-white dark:bg-slate-800 text-teal-600 dark:text-teal-400 shadow-sm'
                  : 'text-zinc-600 dark:text-slate-400'
              }`}
            >
              MTP / EAGLE 头
            </button>
          </div>
          <p className="text-[10px] text-zinc-400 dark:text-slate-500">
            {mode === 'mtp_eagle'
              ? '复用 Target 隐状态与 KV，起草极轻 (c≈0.03)'
              : '独立小模型 (如 1B→70B)，维护独立 KV (c≈0.10)'}
          </p>
        </div>

        {/* Lookahead K */}
        <div className="space-y-1.5 tabular-nums">
          <div className="font-medium text-zinc-700 dark:text-slate-300 flex justify-between">
            <span>起草步长 K (Lookahead)</span>
            <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
              K = {lookaheadK}
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={8}
            step={1}
            value={lookaheadK}
            onChange={(e) => setLookaheadK(Number(e.target.value))}
            aria-label="起草步长 K"
            className="w-full accent-indigo-600 dark:accent-indigo-400 cursor-pointer"
          />
          <div className="flex justify-between text-[10px] text-zinc-400">
            <span>1</span>
            <span>最优 K* = {curveStats.optimalK}</span>
            <span>8</span>
          </div>
        </div>

        {/* Acceptance Rate Alpha */}
        <div className="space-y-1.5 tabular-nums">
          <div className="font-medium text-zinc-700 dark:text-slate-300 flex justify-between">
            <span>平均接收率 α</span>
            <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
              α = {alpha.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0.3}
            max={0.95}
            step={0.01}
            value={alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
            aria-label="接收率 alpha"
            className="w-full accent-emerald-600 dark:accent-emerald-400 cursor-pointer"
          />
          <div className="flex justify-between text-[10px] text-zinc-400">
            <span>0.30 (难任务)</span>
            <span>0.75</span>
            <span>0.95 (代码/翻译)</span>
          </div>
        </div>

        {/* Draft-to-Target Latency Ratio c */}
        <div className="space-y-1.5 tabular-nums">
          <div className="font-medium text-zinc-700 dark:text-slate-300 flex justify-between">
            <span>起草/目标耗时比 c</span>
            <span className="font-mono font-semibold text-amber-600 dark:text-amber-400">
              c = {costRatioC.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0.02}
            max={0.3}
            step={0.01}
            value={costRatioC}
            onChange={(e) => setCostRatioC(Number(e.target.value))}
            aria-label="耗时比 c"
            className="w-full accent-amber-600 dark:accent-amber-400 cursor-pointer"
          />
          <div className="flex justify-between text-[10px] text-zinc-400">
            <span>0.02 (极快 MTP)</span>
            <span>0.15</span>
            <span>0.30 (偏慢 Draft)</span>
          </div>
        </div>
      </div>

      {/* Main Content */}
      <div className="p-5 space-y-5">
        {/* Interactive Token Ribbon Animator */}
        <div className="rounded-xl border border-zinc-200 dark:border-slate-800 bg-stone-50/50 dark:bg-slate-950/50 p-4 space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  if (!isPlaying && cursorIdx >= TARGET_STREAM.length) {
                    resetPlayback(seed + 19);
                    setIsPlaying(true);
                  } else {
                    setIsPlaying((p) => !p);
                  }
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 hover:bg-indigo-700 text-white transition-colors"
              >
                {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {isPlaying ? '暂停' : '自动播放'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  advanceStep();
                }}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-zinc-700 dark:text-slate-200 hover:bg-zinc-50 dark:hover:bg-slate-800 transition-colors"
              >
                <StepForward className="w-3.5 h-3.5" />
                单步 ({phase === 'idle' || phase === 'resolved' ? '1.起草' : phase === 'drafting' ? '2.并行验证' : '3.无损结算'})
              </button>
              <button
                type="button"
                onClick={() => resetPlayback((seed * 13 + 7) % 99991)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-zinc-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-zinc-700 dark:text-slate-200 hover:bg-zinc-50 dark:hover:bg-slate-800 transition-colors"
              >
                <Shuffle className="w-3.5 h-3.5" />
                换新序列采样
              </button>
              <button
                type="button"
                onClick={() => resetPlayback()}
                className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-xs text-zinc-500 hover:text-zinc-900 dark:text-slate-400 dark:hover:text-slate-100"
                title="重置"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>

            {/* Phase Pipeline Indicator */}
            <div className="flex items-center gap-1.5 text-[11px] font-medium">
              {[
                { id: 'drafting', label: `① ${mode === 'mtp_eagle' ? 'MTP' : 'Draft'} 起草 K=${lookaheadK}` },
                { id: 'verifying', label: '② Target 一次并行 Verify' },
                { id: 'resolved', label: '③ 无损接收 / 残差修正' },
              ].map((st) => {
                const active = phase === st.id;
                return (
                  <span
                    key={st.id}
                    className={`px-2 py-0.5 rounded-full border transition-colors ${
                      active
                        ? 'bg-indigo-600 text-white border-indigo-600'
                        : 'bg-white dark:bg-slate-900 text-zinc-500 dark:text-slate-400 border-zinc-200 dark:border-slate-800'
                    }`}
                  >
                    {st.label}
                  </span>
                );
              })}
            </div>
          </div>

          {/* Active Speculative Verification Ribbon */}
          <div className="rounded-lg border border-zinc-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 p-3.5">
            <div className="text-[11px] font-medium text-zinc-500 dark:text-slate-400 mb-2 flex items-center justify-between">
              <span>当前轮次投机验证带（Target 一次前向同时计算全部 K+1 个位置 logits）：</span>
              <span className="font-mono tabular-nums">
                本轮耗时 = {lookaheadK}×{costRatioC.toFixed(2)} + 1.00 ={' '}
                <strong className="text-zinc-800 dark:text-slate-200">
                  {(lookaheadK * costRatioC + 1).toFixed(2)} T_target
                </strong>
              </span>
            </div>

            {activeCandidates.length === 0 ? (
              <div className="py-5 text-center text-xs text-zinc-400 dark:text-slate-500">
                点击「单步」或「自动播放」，观察 {mode === 'mtp_eagle' ? 'MTP 头' : 'Draft 小模型'} 一次提议 {lookaheadK} 个候选 Token → Target 并行验证 → 无损输出的全过程！
              </div>
            ) : (
              <div className="flex flex-wrap items-stretch gap-2">
                {activeCandidates.map((cand, idx) => {
                  const isAccepted = cand.status === 'accepted';
                  const isRejected = cand.status === 'rejected';
                  const isDiscarded = cand.status === 'discarded';
                  const isVerifying = phase === 'verifying';

                  return (
                    <div
                      key={`${cand.pos}-${idx}`}
                      className={`min-w-[112px] rounded-lg border p-2 transition-all tabular-nums ${
                        isAccepted
                          ? 'border-emerald-400 dark:border-emerald-600 bg-emerald-50/70 dark:bg-emerald-950/40'
                          : isRejected
                            ? 'border-rose-400 dark:border-rose-600 bg-rose-50/70 dark:bg-rose-950/40'
                            : isDiscarded
                              ? 'border-zinc-200 dark:border-slate-800 bg-zinc-100/70 dark:bg-slate-950/60 opacity-45'
                              : isVerifying
                                ? 'border-indigo-400 dark:border-cyan-500 bg-indigo-50/50 dark:bg-indigo-950/40 ring-1 ring-indigo-400/50'
                                : 'border-zinc-300 dark:border-slate-700 bg-stone-50 dark:bg-slate-950'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[10px] font-mono text-zinc-500 dark:text-slate-400">
                        <span>Draft #{idx + 1}</span>
                        {isAccepted && <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />}
                        {isRejected && <X className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400" />}
                        {isDiscarded && <span className="text-[9px]">舍弃</span>}
                      </div>
                      <div
                        className={`mt-1 text-xs font-mono font-semibold ${
                          isRejected || isDiscarded
                            ? 'line-through text-rose-600 dark:text-rose-400'
                            : 'text-zinc-900 dark:text-slate-100'
                        }`}
                      >
                        {cand.draftToken}
                      </div>
                      <div className="mt-1 text-[9.5px] font-mono text-zinc-500 dark:text-slate-400">
                        q={cand.qProb.toFixed(2)}
                        {phase !== 'drafting' && (
                          <span className="ml-1 text-indigo-600 dark:text-cyan-400">
                            p={cand.pProb.toFixed(2)}
                          </span>
                        )}
                      </div>
                      {isRejected && activeBonusOrCorr && !activeBonusOrCorr.isBonus && (
                        <div className="mt-1.5 pt-1.5 border-t border-rose-200 dark:border-rose-800/70">
                          <div className="text-[9px] text-amber-700 dark:text-amber-300 font-medium">
                            无损残差采样修正:
                          </div>
                          <div className="text-xs font-mono font-bold text-amber-700 dark:text-amber-300">
                            → {activeBonusOrCorr.token}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}

                {/* Bonus Token slot when all K accepted! */}
                {phase === 'resolved' && activeBonusOrCorr?.isBonus && (
                  <div className="min-w-[116px] rounded-lg border-2 border-cyan-500 dark:border-cyan-400 bg-cyan-50/80 dark:bg-cyan-950/50 p-2">
                    <div className="flex items-center justify-between text-[10px] font-mono text-cyan-700 dark:text-cyan-300 font-semibold">
                      <span>+1 BONUS!</span>
                      <Zap className="w-3 h-3" />
                    </div>
                    <div className="mt-1 text-xs font-mono font-bold text-cyan-900 dark:text-cyan-100">
                      {activeBonusOrCorr.token}
                    </div>
                    <div className="mt-1 text-[9.5px] text-cyan-700 dark:text-cyan-300">
                      全中白赚第 K+1 词
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Committed Output Stream */}
          <div className="rounded-lg border border-zinc-200/70 dark:border-slate-800 bg-white/80 dark:bg-slate-900/70 px-3 py-2">
            <div className="flex items-center justify-between text-[11px] text-zinc-500 dark:text-slate-400 mb-1.5 tabular-nums">
              <span>已提交无损输出序列 ({committedTokens.length}/{TARGET_STREAM.length} tokens)</span>
              {history.length > 0 && (
                <span className="font-mono">
                  实测累计加速:{' '}
                  <strong className="text-emerald-600 dark:text-emerald-400">
                    {empiricalStats.speedup.toFixed(2)}×
                  </strong>{' '}
                  (实测 α={empiricalStats.empAlpha.toFixed(2)})
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-1 min-h-[24px]">
              {committedTokens.length === 0 ? (
                <span className="text-xs text-zinc-400 italic">等待首轮输出...</span>
              ) : (
                committedTokens.map((tok, i) => (
                  <span
                    key={`${tok}-${i}`}
                    className="px-1.5 py-0.5 rounded bg-indigo-50 dark:bg-indigo-950/60 border border-indigo-200/60 dark:border-indigo-800/60 text-xs font-mono text-indigo-900 dark:text-indigo-200"
                  >
                    {tok}
                  </span>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Speedup Math Chart + Key Metrics */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* SVG Speedup Curve S(K) */}
          <div className="lg:col-span-8 rounded-xl border border-zinc-200 dark:border-slate-800 p-4 bg-white dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <div>
                <span className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                  期望加速比曲线 S(K) = (1 − α<sup>K+1</sup>) / [(1 − α)(K·c + 1)]
                </span>
              </div>
              <div className="flex items-center gap-3 text-[10px]">
                <span className="inline-flex items-center gap-1 text-indigo-600 dark:text-indigo-400 font-medium">
                  <span className="w-3 h-0.5 bg-indigo-600 dark:bg-indigo-400 inline-block" />
                  当前配置 (c={costRatioC.toFixed(2)})
                </span>
                <span className="inline-flex items-center gap-1 text-zinc-400">
                  <span className="w-3 h-0.5 border-t border-dashed border-zinc-400 inline-block" />
                  对比 ({mode === 'mtp_eagle' ? 'Draft c=0.12' : 'MTP c=0.03'})
                </span>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${svgW} ${svgH}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="Speculative Decoding Expected Speedup vs K"
            >
              {/* Danger zone below 1.0x */}
              <rect
                x={padL}
                y={yOf(1.0)}
                width={plotW}
                height={Math.max(0, padT + plotH - yOf(1.0))}
                className="fill-rose-500/10"
              />

              {/* Horizontal Grid Lines */}
              {Array.from({ length: Math.floor(maxY) + 1 }, (_, i) => i).map((val) => {
                const y = yOf(val);
                const isBaseline = val === 1;
                return (
                  <g key={val}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={svgW - padR}
                      y2={y}
                      className={
                        isBaseline
                          ? 'stroke-rose-400 dark:stroke-rose-500'
                          : 'stroke-zinc-200 dark:stroke-slate-800'
                      }
                      strokeDasharray={isBaseline ? '4 3' : undefined}
                      strokeWidth={isBaseline ? 1.2 : 0.8}
                    />
                    <text
                      x={padL - 7}
                      y={y + 3.5}
                      textAnchor="end"
                      className={`text-[9.5px] font-mono ${
                        isBaseline
                          ? 'fill-rose-600 dark:fill-rose-400 font-semibold'
                          : 'fill-zinc-400 dark:fill-slate-500'
                      }`}
                    >
                      {val}.0×
                    </text>
                  </g>
                );
              })}

              {/* Ghost comparison curve */}
              <path
                d={ghostPath}
                fill="none"
                className="stroke-zinc-400/70 dark:stroke-slate-500/70"
                strokeWidth={1.5}
                strokeDasharray="4 3"
              />

              {/* Main Speedup Curve */}
              <path
                d={mainPath}
                fill="none"
                className="stroke-indigo-600 dark:stroke-cyan-400"
                strokeWidth={2.5}
              />

              {/* Optimal K* Vertical Guide */}
              <line
                x1={xOf(curveStats.optimalK)}
                y1={padT}
                x2={xOf(curveStats.optimalK)}
                y2={padT + plotH}
                className="stroke-emerald-500/70"
                strokeDasharray="3 3"
                strokeWidth={1.2}
              />

              {/* Data Points */}
              {curveStats.points.map((pt) => {
                const cx = xOf(pt.k);
                const cy = yOf(pt.speedup);
                const isOpt = pt.k === curveStats.optimalK;
                const isCurr = pt.k === lookaheadK;
                return (
                  <g
                    key={pt.k}
                    onClick={() => pt.k <= 8 && setLookaheadK(pt.k)}
                    className={pt.k <= 8 ? 'cursor-pointer' : ''}
                  >
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isCurr ? 5.5 : isOpt ? 5 : 3}
                      className={
                        isCurr
                          ? 'fill-indigo-600 dark:fill-cyan-400 stroke-white dark:stroke-slate-900'
                          : isOpt
                            ? 'fill-emerald-500 stroke-white dark:stroke-slate-900'
                            : 'fill-white dark:fill-slate-900 stroke-indigo-500 dark:stroke-cyan-500'
                      }
                      strokeWidth={1.8}
                    />
                    <text
                      x={cx}
                      y={svgH - 10}
                      textAnchor="middle"
                      className={`text-[9.5px] font-mono ${
                        isCurr
                          ? 'fill-indigo-600 dark:fill-cyan-400 font-bold'
                          : 'fill-zinc-500 dark:fill-slate-400'
                      }`}
                    >
                      {pt.k}
                    </text>
                  </g>
                );
              })}

              {/* Optimal K* Badge */}
              <g
                transform={`translate(${Math.min(svgW - 115, Math.max(padL + 4, xOf(curveStats.optimalK) - 42))}, ${Math.max(4, yOf(curveStats.maxSpeedup) - 24)})`}
              >
                <rect
                  width={94}
                  height={18}
                  rx={5}
                  className="fill-emerald-600 dark:fill-emerald-500"
                />
                <text
                  x={47}
                  y={12.5}
                  textAnchor="middle"
                  className="fill-white text-[9.5px] font-mono font-semibold"
                >
                  K*={curveStats.optimalK} ({curveStats.maxSpeedup.toFixed(2)}×)
                </text>
              </g>
            </svg>
          </div>

          {/* Right Summary Cards & Recent Rounds */}
          <div className="lg:col-span-4 space-y-3 tabular-nums">
            <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3.5 bg-stone-50/50 dark:bg-slate-950/40 space-y-2.5">
              <div className="text-xs font-semibold text-zinc-900 dark:text-slate-100">
                当前数学期望指标
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-zinc-500 dark:text-slate-400">单轮期望产出 Token</span>
                <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100">
                  {curveStats.currentExpTokens.toFixed(2)} tok / step
                </span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-zinc-500 dark:text-slate-400">单轮时间开销</span>
                <span className="font-mono font-semibold text-zinc-900 dark:text-slate-100">
                  {(lookaheadK * costRatioC + 1).toFixed(2)} T_target
                </span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-zinc-500 dark:text-slate-400">当前 K={lookaheadK} 期望加速</span>
                <span
                  className={`font-mono font-bold ${
                    curveStats.currentSpeedup >= 1
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-rose-600 dark:text-rose-400'
                  }`}
                >
                  {curveStats.currentSpeedup.toFixed(2)}×
                </span>
              </div>
              <div className="flex justify-between text-xs pt-2 border-t border-zinc-200 dark:border-slate-800">
                <span className="text-zinc-500 dark:text-slate-400">理论最优步长 K*</span>
                <span className="font-mono font-bold text-indigo-600 dark:text-cyan-400">
                  K* = {curveStats.optimalK} ({curveStats.maxSpeedup.toFixed(2)}×)
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-zinc-200 dark:border-slate-800 p-3.5 bg-white dark:bg-slate-900">
              <div className="text-xs font-semibold text-zinc-900 dark:text-slate-100 mb-2">
                最近验证轮次记录
              </div>
              {history.length === 0 ? (
                <p className="text-[11px] text-zinc-400">暂无记录，点击上方「单步」或「自动播放」。</p>
              ) : (
                <div className="space-y-1.5 max-h-[120px] overflow-y-auto pr-1">
                  {history
                    .slice()
                    .reverse()
                    .slice(0, 5)
                    .map((rec) => (
                      <div
                        key={rec.roundId}
                        className="flex items-center justify-between text-[11px] font-mono px-2 py-1 rounded bg-stone-50 dark:bg-slate-950/60"
                      >
                        <span className="text-zinc-500">R{rec.roundId}</span>
                        <span className="text-zinc-700 dark:text-slate-300">
                          中 {rec.acceptedCount}/{rec.kProposed}
                          {rec.hadBonus ? ' +Bonus' : ' +修正'}
                        </span>
                        <span className="font-semibold text-emerald-600 dark:text-emerald-400">
                          +{rec.emittedTokens.length}t
                        </span>
                      </div>
                    ))}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Hands-on Experiment Suggestions */}
        <div className="rounded-xl border border-indigo-200/70 dark:border-indigo-900/60 bg-indigo-50/50 dark:bg-indigo-950/30 p-3.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-indigo-800 dark:text-indigo-300 mb-1.5">
            <Lightbulb className="w-3.5 h-3.5" />
            动手实验建议
          </div>
          <ul className="text-xs text-indigo-950/80 dark:text-slate-300 space-y-1 list-disc list-inside leading-relaxed">
            <li>
              <strong>观察“反向减速”陷阱（负加速区）：</strong>
              把接收率 <code className="font-mono">α</code> 调低到 <code className="font-mono">0.40</code>、耗时比 <code className="font-mono">c</code> 调大到 <code className="font-mono">0.25</code>，再将 <code className="font-mono">K</code> 拉到 <code className="font-mono">8</code>，观察曲线跌入红色 <code className="font-mono">&lt;1.0×</code> 区域——说明起草太慢或猜不准时，投机采样反而比自回归更慢！
            </li>
            <li>
              <strong>体会 DeepSeek MTP / EAGLE 为何统治 2025–2026：</strong>
              对比「独立 Draft 模型」与「MTP / EAGLE 头」，注意当 <code className="font-mono">c</code> 从 <code className="font-mono">0.12</code> 压缩到 <code className="font-mono">0.03</code> 时，最优步长 <code className="font-mono">K*</code> 右移且峰值加速比直接抬升近 1 倍。
            </li>
            <li>
              <strong>单步验证“数学严格无损”与 Bonus Token：</strong>
              点击「单步」逐阶段观察：无论某个草稿被拒（触发残差分布修正）还是全中（触发 +1 Bonus），每一轮至少产出 1 个严格服从 Target 分布的 Token，输出质量 100% 等价于大模型原生采样。
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
