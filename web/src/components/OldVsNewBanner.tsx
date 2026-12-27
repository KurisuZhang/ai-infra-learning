import { ArrowRight, History, Sparkles, Zap } from 'lucide-react';
import type { LessonOldVsNew } from '../types/curriculum';
import { MathText } from './MathText';

export interface OldVsNewBannerProps {
  data: LessonOldVsNew;
}

export function OldVsNewBanner({ data }: OldVsNewBannerProps) {
  return (
    <section
      aria-label="认知纠偏：旧范式 vs 现代范式"
      className="my-7 overflow-hidden rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated shadow-sm"
    >
      <div className="flex items-center justify-between gap-2 border-b border-paper-border dark:border-night-border bg-paper-subtle/70 dark:bg-night-subtle/70 px-5 py-2.5">
        <div className="flex items-center gap-2 text-xs font-semibold tracking-wide text-ink dark:text-slate-200">
          <Zap className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400" />
          <span>阶段 1 · 认知纠偏：打破过时直觉，建立 2025–2026 现代工程范式</span>
        </div>
        <span className="hidden sm:inline font-mono text-[11px] text-ink-faint dark:text-slate-400">
          Old DL → Modern AI Infra
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-paper-border dark:divide-night-border">
        {/* Old paradigm */}
        <div className="p-5 bg-rose-50/30 dark:bg-rose-950/10">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-rose-100/80 dark:bg-rose-950/60 border border-rose-200/80 dark:border-rose-800/50 px-2.5 py-0.5 text-[11px] font-semibold text-rose-700 dark:text-rose-300">
            <History className="w-3 h-3" />
            <span>旧直觉 / 易过时假设</span>
          </div>
          <h3 className="mt-2.5 text-sm font-semibold text-ink dark:text-slate-100">
            <MathText text={data.oldTitle} />
          </h3>
          <p className="mt-1.5 text-[13.5px] leading-relaxed text-ink-muted dark:text-slate-300">
            <MathText text={data.oldDesc} />
          </p>
        </div>

        {/* New paradigm */}
        <div className="p-5 bg-indigo-50/35 dark:bg-cyan-950/15">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-indigo-100/90 dark:bg-cyan-950/70 border border-indigo-200/80 dark:border-cyan-700/50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 dark:text-cyan-300">
            <Sparkles className="w-3 h-3" />
            <span>2025–2026 现代范式</span>
          </div>
          <h3 className="mt-2.5 text-sm font-semibold text-ink dark:text-slate-100">
            <MathText text={data.newTitle} />
          </h3>
          <p className="mt-1.5 text-[13.5px] leading-relaxed text-ink-muted dark:text-slate-300">
            <MathText text={data.newDesc} />
          </p>
        </div>
      </div>

      {/* Why changed strip */}
      <div className="border-t border-paper-border dark:border-night-border bg-paper-subtle/50 dark:bg-night-subtle/50 px-5 py-3 text-xs leading-relaxed text-ink-muted dark:text-slate-300 flex items-start gap-2">
        <ArrowRight className="w-3.5 h-3.5 mt-0.5 shrink-0 text-teal-700 dark:text-emerald-400" />
        <div>
          <span className="font-semibold text-teal-800 dark:text-emerald-300">演进根因：</span>
          <MathText text={data.whyChanged} />
        </div>
      </div>
    </section>
  );
}
