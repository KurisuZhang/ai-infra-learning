import { useState } from 'react';
import {
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cloud,
  Copy,
  Cpu,
  ExternalLink,
  FlaskConical,
  Laptop,
  PlayCircle,
  SlidersHorizontal,
  Sparkles,
  Target,
  Terminal,
} from 'lucide-react';
import type { HardwareTier, LessonLabTask, NotebookRuntimeTier } from '../types/curriculum';
import { MathText } from './MathText';

const TIER_META: Record<
  HardwareTier,
  {
    label: string;
    icon: typeof Laptop;
    badgeClass: string;
    borderAccent: string;
  }
> = {
  mac: {
    label: 'Tier 1 · 本地 Mac CPU/MPS 直接运行',
    icon: Laptop,
    badgeClass:
      'bg-teal-50 dark:bg-emerald-950/60 text-teal-800 dark:text-emerald-300 border-teal-200 dark:border-emerald-800/60',
    borderAccent: 'border-l-teal-600 dark:border-l-emerald-400',
  },
  colab: {
    label: 'Tier 2 · Google Colab GPU (L4 / A100)',
    icon: Cloud,
    badgeClass:
      'bg-amber-50 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/60',
    borderAccent: 'border-l-amber-500 dark:border-l-amber-400',
  },
  gpu96: {
    label: 'Tier 3 · RTX PRO 6000 (96GB Blackwell)',
    icon: Cpu,
    badgeClass:
      'bg-indigo-50 dark:bg-indigo-950/60 text-indigo-800 dark:text-indigo-300 border-indigo-200 dark:border-indigo-800/60',
    borderAccent: 'border-l-indigo-600 dark:border-l-indigo-400',
  },
};

const RUNTIME_TIER_META: Record<
  NotebookRuntimeTier,
  {
    label: string;
    icon: typeof Cloud;
    badgeClass: string;
    borderAccent: string;
  }
> = {
  colab_ultra: {
    label: 'Colab Ultra · L4 / A100 一键运行 Notebook',
    icon: Cloud,
    badgeClass:
      'bg-amber-50 dark:bg-amber-950/60 text-amber-900 dark:text-amber-200 border-amber-300/90 dark:border-amber-700/70',
    borderAccent: 'border-l-amber-500 dark:border-l-amber-400',
  },
  rtx_pro_6000: {
    label: 'RTX PRO 6000 · 96GB Blackwell 专属 Notebook',
    icon: Cpu,
    badgeClass:
      'bg-indigo-50 dark:bg-violet-950/60 text-indigo-900 dark:text-violet-200 border-indigo-300/90 dark:border-violet-700/70',
    borderAccent: 'border-l-indigo-600 dark:border-l-violet-400',
  },
};

export interface LabTaskCardProps {
  lab: LessonLabTask;
  onOpenLesson?: () => void;
  lessonLinkLabel?: string;
}

export function LabTaskCard({ lab, onOpenLesson, lessonLinkLabel }: LabTaskCardProps) {
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [copiedNbPath, setCopiedNbPath] = useState(false);
  const [cliExpanded, setCliExpanded] = useState(false);

  const hasNotebook = Boolean(lab.notebookPath || lab.colabUrl || lab.runtimeTier);
  const runtimeMeta = lab.runtimeTier ? RUNTIME_TIER_META[lab.runtimeTier] : undefined;
  const legacyMeta = TIER_META[lab.tier];

  const badgeMeta = runtimeMeta ?? legacyMeta;
  const BadgeIcon = badgeMeta.icon;

  const copyText = async (text: string, which: 'cmd' | 'nb') => {
    try {
      await navigator.clipboard.writeText(text);
      if (which === 'cmd') {
        setCopiedCmd(true);
        window.setTimeout(() => setCopiedCmd(false), 1800);
      } else {
        setCopiedNbPath(true);
        window.setTimeout(() => setCopiedNbPath(false), 1800);
      }
    } catch {
      // Ignore clipboard failure
    }
  };

  return (
    <div
      className={`rounded-xl border border-paper-border dark:border-night-border border-l-4 ${badgeMeta.borderAccent} bg-white dark:bg-night-elevated p-5 shadow-sm`}
    >
      {/* Top Row: Runtime Badge + Title + Primary Notebook Actions */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${badgeMeta.badgeClass}`}
            >
              <BadgeIcon className="w-3 h-3" />
              <span>{badgeMeta.label}</span>
            </span>
            {hasNotebook && lab.filePath && (
              <span className="inline-flex items-center gap-1 rounded-full bg-paper-subtle dark:bg-night-subtle border border-paper-border/80 dark:border-night-border px-2 py-0.5 font-mono text-[10px] text-ink-faint dark:text-slate-400">
                含本地 .py 回归
              </span>
            )}
          </div>
          <h4 className="mt-2 text-[15px] sm:text-base font-semibold text-ink dark:text-slate-100 leading-snug">
            {lab.title}
          </h4>
        </div>

        {/* Right Header Action Buttons (Notebook mode vs Legacy .py mode) */}
        {hasNotebook ? (
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {lab.colabUrl && (
              <a
                href={lab.colabUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-amber-500 to-orange-500 hover:from-amber-600 hover:to-orange-600 dark:from-amber-400 dark:to-orange-400 dark:hover:from-amber-300 dark:hover:to-orange-300 px-3.5 py-1.5 text-xs font-bold text-white dark:text-slate-950 shadow-xs transition-all"
              >
                <PlayCircle className="w-3.5 h-3.5" />
                <span>Open in Colab</span>
                <ExternalLink className="w-3 h-3 opacity-85" />
              </a>
            )}
            {lab.githubUrl && (
              <a
                href={lab.githubUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-paper/70 dark:bg-night-subtle hover:border-indigo-400 dark:hover:border-cyan-500 px-3 py-1.5 text-xs font-medium text-ink dark:text-slate-200 transition-colors"
              >
                <span>GitHub 查看</span>
                <ExternalLink className="w-3 h-3 text-ink-faint dark:text-slate-400" />
              </a>
            )}
            {lab.notebookPath && (
              <button
                type="button"
                onClick={() => copyText(lab.notebookPath!, 'nb')}
                title={`复制本地路径：${lab.notebookPath}`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated hover:border-indigo-400 dark:hover:border-cyan-500 px-2.5 py-1.5 font-mono text-[11px] text-ink-muted dark:text-slate-300 transition-colors"
              >
                {copiedNbPath ? (
                  <>
                    <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                    <span className="text-emerald-700 dark:text-emerald-300">已复制路径</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" />
                    <span>复制 .ipynb 路径</span>
                  </>
                )}
              </button>
            )}
            {onOpenLesson && (
              <button
                type="button"
                onClick={onOpenLesson}
                className="inline-flex items-center gap-1 rounded-lg border border-indigo-200/80 dark:border-cyan-800/70 bg-indigo-50/70 dark:bg-cyan-950/40 px-2.5 py-1.5 text-xs font-medium text-indigo-700 dark:text-cyan-300 hover:opacity-90 transition-opacity"
              >
                <BookOpen className="w-3 h-3" />
                <span>{lessonLinkLabel ?? '配套课程'}</span>
              </button>
            )}
          </div>
        ) : (
          <code className="rounded-md bg-paper-subtle dark:bg-night-subtle border border-paper-border dark:border-night-border px-2.5 py-1 font-mono text-[11px] text-ink-muted dark:text-slate-300">
            {lab.filePath}
          </code>
        )}
      </div>

      {/* Notebook Path Pill */}
      {lab.notebookPath && (
        <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[11px]">
          <code className="rounded-md bg-paper-subtle/90 dark:bg-night-subtle border border-paper-border/80 dark:border-night-border px-2 py-0.5 font-mono text-ink-muted dark:text-slate-300">
            {lab.notebookPath}
          </code>
        </div>
      )}

      {/* Key Highlights (★ 重点拆解) */}
      {lab.keyHighlights && lab.keyHighlights.length > 0 && (
        <div className="mt-3.5 rounded-xl border border-paper-border/80 dark:border-night-border/80 bg-paper/55 dark:bg-night/45 px-4 py-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-indigo-700 dark:text-cyan-300">
            <Sparkles className="w-3.5 h-3.5" />
            <span>★ 重点拆解（代码逐段标注 + matplotlib 可视化）</span>
          </div>
          <ul className="mt-2 space-y-1 text-xs leading-relaxed text-ink-muted dark:text-slate-300">
            {lab.keyHighlights.map((hl, idx) => (
              <li key={idx} className="flex items-start gap-2">
                <span className="mt-0.5 font-mono text-[10.5px] font-bold text-amber-600 dark:text-amber-400 shrink-0">
                  [{idx + 1}]
                </span>
                <span>
                  <MathText text={hl} />
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Zero-Code #@param Break-It Ablation Tip */}
      {lab.ablationTip && (
        <div className="mt-3 rounded-xl border border-amber-200/90 dark:border-amber-800/60 bg-amber-50/60 dark:bg-amber-950/25 px-4 py-2.5 text-xs leading-relaxed text-amber-950 dark:text-amber-100 flex items-start gap-2">
          <SlidersHorizontal className="w-3.5 h-3.5 mt-0.5 shrink-0 text-amber-600 dark:text-amber-400" />
          <div>
            <span className="font-semibold text-amber-800 dark:text-amber-300">
              一键消融观察（#@param Break-It）：
            </span>
            <MathText text={lab.ablationTip} />
          </div>
        </div>
      )}

      {/* Goal & Expected signal */}
      <div className="mt-3.5 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs leading-relaxed">
        <div className="rounded-lg bg-paper-subtle/60 dark:bg-night-subtle/50 p-3">
          <div className="flex items-center gap-1.5 font-semibold text-ink dark:text-slate-200">
            <Target className="w-3.5 h-3.5 text-indigo-600 dark:text-cyan-400" />
            <span>实验目标</span>
          </div>
          <p className="mt-1 text-ink-muted dark:text-slate-300">
            <MathText text={lab.goal} />
          </p>
        </div>
        <div className="rounded-lg bg-paper-subtle/60 dark:bg-night-subtle/50 p-3">
          <div className="flex items-center gap-1.5 font-semibold text-ink dark:text-slate-200">
            <CheckCircle2 className="w-3.5 h-3.5 text-teal-700 dark:text-emerald-400" />
            <span>预期观测信号</span>
          </div>
          <p className="mt-1 text-ink-muted dark:text-slate-300">
            <MathText text={lab.expectedSignal} />
          </p>
        </div>
      </div>

      {/* CLI Command Bar: prominent for pure .py labs, clean collapsible secondary block for Notebook cards */}
      {hasNotebook ? (
        <div className="mt-3.5 pt-3 border-t border-paper-border/70 dark:border-night-border/70">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setCliExpanded((v) => !v)}
              className="inline-flex items-center gap-1.5 text-[11.5px] font-medium text-ink-muted dark:text-slate-400 hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
            >
              <FlaskConical className="w-3.5 h-3.5 text-teal-600 dark:text-emerald-400" />
              <span>
                本地 <code className="font-mono">.py</code> 回归命令（{lab.filePath}）
              </span>
              {cliExpanded ? (
                <ChevronUp className="w-3.5 h-3.5" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5" />
              )}
            </button>
            <button
              type="button"
              onClick={() => copyText(lab.command, 'cmd')}
              className="inline-flex items-center gap-1 rounded-md border border-paper-border dark:border-night-border bg-paper/70 dark:bg-night-subtle px-2 py-0.5 text-[11px] font-medium text-ink-muted dark:text-slate-300 hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
            >
              {copiedCmd ? (
                <>
                  <Check className="w-3 h-3 text-emerald-600 dark:text-emerald-400" />
                  <span className="text-emerald-700 dark:text-emerald-300">已复制命令</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" />
                  <span>复制 CLI</span>
                </>
              )}
            </button>
          </div>

          {cliExpanded && (
            <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-paper-border dark:border-night-border bg-[#151A26] dark:bg-[#080B12] px-3.5 py-2 text-slate-100">
              <div className="flex items-center gap-2 overflow-x-auto min-w-0">
                <Terminal className="w-3.5 h-3.5 shrink-0 text-cyan-400" />
                <code className="whitespace-nowrap font-mono text-xs text-cyan-100">
                  {lab.command}
                </code>
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="mt-3.5 flex items-center justify-between gap-2 rounded-lg border border-paper-border dark:border-night-border bg-[#151A26] dark:bg-[#080B12] px-3.5 py-2.5 text-slate-100">
          <div className="flex items-center gap-2 overflow-x-auto min-w-0">
            <Terminal className="w-3.5 h-3.5 shrink-0 text-cyan-400" />
            <code className="whitespace-nowrap font-mono text-xs text-cyan-100">
              {lab.command}
            </code>
          </div>
          <button
            type="button"
            onClick={() => copyText(lab.command, 'cmd')}
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700 transition-colors"
          >
            {copiedCmd ? (
              <>
                <Check className="w-3 h-3 text-emerald-400" />
                <span className="text-emerald-300">已复制</span>
              </>
            ) : (
              <>
                <Copy className="w-3 h-3" />
                <span>复制命令</span>
              </>
            )}
          </button>
        </div>
      )}

      {lab.hardwareNote && (
        <p className="mt-2.5 text-[11.5px] text-indigo-700 dark:text-cyan-300/90">
          硬件提示：<MathText text={lab.hardwareNote} />
        </p>
      )}
    </div>
  );
}
