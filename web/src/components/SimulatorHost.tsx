import { Component, Suspense, type ReactNode } from 'react';
import { AlertTriangle, Cpu, Layers, Loader2, Sparkles } from 'lucide-react';
import { getLazySimulator, getSimulatorMeta } from '../simulators/registry';
import type { SimulatorId } from '../types/curriculum';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class SimulatorErrorBoundary extends Component<
  { children: ReactNode; title: string },
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error.message };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="rounded-xl border border-rose-200 dark:border-rose-900/60 bg-rose-50/70 dark:bg-rose-950/30 p-6 text-sm">
          <div className="flex items-center gap-2 font-semibold text-rose-700 dark:text-rose-300">
            <AlertTriangle className="w-4 h-4" />
            <span>模拟器渲染异常：{this.props.title}</span>
          </div>
          <p className="mt-2 font-mono text-xs text-rose-600 dark:text-rose-400">
            {this.state.message}
          </p>
        </div>
      );
    }
    return this.props.children;
  }
}

export interface SimulatorHostProps {
  id: SimulatorId;
  guidePrompt?: string;
}

export function SimulatorHost({ id, guidePrompt }: SimulatorHostProps) {
  const meta = getSimulatorMeta(id);
  const LazyComp = getLazySimulator(id);

  if (!meta) {
    return null;
  }

  if (!LazyComp) {
    return (
      <div className="rounded-2xl border border-dashed border-paper-border dark:border-night-border bg-paper-subtle/60 dark:bg-night-subtle/50 p-6 md:p-8">
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div>
            <div className="inline-flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-indigo-700 dark:text-cyan-400">
              {meta.track === 'inference' ? (
                <Sparkles className="w-3.5 h-3.5" />
              ) : (
                <Cpu className="w-3.5 h-3.5" />
              )}
              <span>
                {meta.track === 'inference' ? 'Inference Focus Simulator' : 'Core Systems Simulator'}
              </span>
            </div>
            <h4 className="mt-1.5 text-lg font-semibold text-ink dark:text-slate-100">
              {meta.title}
            </h4>
            <p className="mt-1 text-sm text-ink-muted dark:text-slate-400">{meta.tagline}</p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300/70 dark:border-amber-700/50 bg-amber-50 dark:bg-amber-950/40 px-3 py-1 text-xs font-medium text-amber-800 dark:text-amber-300">
            <Layers className="w-3.5 h-3.5" />
            等待组件装载 · {meta.exportName}
          </span>
        </div>
        {guidePrompt && (
          <div className="mt-4 rounded-xl bg-white/80 dark:bg-night-elevated/80 border border-paper-border dark:border-night-border px-4 py-3 text-xs text-ink-muted dark:text-slate-300">
            <span className="font-semibold text-indigo-700 dark:text-cyan-300">预设实验提示：</span>
            {guidePrompt}
          </div>
        )}
        <div className="mt-4 flex flex-wrap gap-2">
          {meta.highlights.map((h) => (
            <span
              key={h}
              className="rounded-md bg-white dark:bg-night-elevated border border-paper-border dark:border-night-border px-2.5 py-1 text-xs text-ink-muted dark:text-slate-300"
            >
              {h}
            </span>
          ))}
        </div>
      </div>
    );
  }

  return (
    <SimulatorErrorBoundary title={meta.title}>
      <Suspense
        fallback={
          <div className="flex items-center justify-center gap-2 rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated py-16 text-sm text-ink-muted dark:text-slate-400">
            <Loader2 className="w-4 h-4 animate-spin text-indigo-600 dark:text-cyan-400" />
            <span>正在加载交互模拟器：{meta.shortTitle}…</span>
          </div>
        }
      >
        <div className="rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated shadow-sm overflow-hidden">
          {guidePrompt && (
            <div className="border-b border-paper-border dark:border-night-border bg-indigo-50/60 dark:bg-cyan-950/25 px-5 py-3 text-xs md:text-sm text-indigo-950 dark:text-cyan-100 flex items-start gap-2">
              <Sparkles className="w-4 h-4 mt-0.5 shrink-0 text-indigo-600 dark:text-cyan-400" />
              <span>
                <strong className="font-semibold">本节引导实验：</strong>
                {guidePrompt}
              </span>
            </div>
          )}
          <div className="p-3 sm:p-5">
            <LazyComp />
          </div>
        </div>
      </Suspense>
    </SimulatorErrorBoundary>
  );
}
