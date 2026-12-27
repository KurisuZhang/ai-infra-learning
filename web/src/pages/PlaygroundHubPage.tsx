import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, BookOpen, Cpu, Sparkles, Zap } from 'lucide-react';
import {
  SIMULATOR_CATALOG,
  getSimulatorMeta,
  isSimulatorAvailable,
} from '../simulators/registry';
import { ALL_LESSONS } from '../data';
import type { SimulatorId } from '../types/curriculum';
import type { Route } from '../hooks/useRouter';
import { SimulatorHost } from '../components/SimulatorHost';

export interface PlaygroundHubPageProps {
  initialSimId?: SimulatorId;
  onNavigate: (route: Route) => void;
}

export function PlaygroundHubPage({ initialSimId, onNavigate }: PlaygroundHubPageProps) {
  const [trackFilter, setTrackFilter] = useState<'all' | 'inference' | 'core'>('all');
  const [activeSimId, setActiveSimId] = useState<SimulatorId>(
    initialSimId && getSimulatorMeta(initialSimId) ? initialSimId : 'roofline-estimator',
  );

  useEffect(() => {
    if (initialSimId && getSimulatorMeta(initialSimId)) {
      setActiveSimId(initialSimId);
    }
  }, [initialSimId]);

  const filteredSims = useMemo(() => {
    if (trackFilter === 'all') return SIMULATOR_CATALOG;
    return SIMULATOR_CATALOG.filter((s) => s.track === trackFilter);
  }, [trackFilter]);

  const activeMeta = getSimulatorMeta(activeSimId) ?? SIMULATOR_CATALOG[0];
  const pairedLesson = useMemo(
    () =>
      ALL_LESSONS.find((l) => l.simulator?.id === activeMeta.id) ??
      ALL_LESSONS.find((l) => l.moduleId === activeMeta.moduleId),
    [activeMeta],
  );

  const mountedCount = SIMULATOR_CATALOG.filter((s) => isSimulatorAvailable(s.id)).length;

  const handleSelectSim = (simId: SimulatorId) => {
    setActiveSimId(simId);
    onNavigate({ page: 'playground', simId });
  };

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 py-10 space-y-8">
      {/* Header */}
      <header className="flex flex-col md:flex-row md:items-end justify-between gap-5 border-b border-paper-border dark:border-night-border pb-6">
        <div>
          <div className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 dark:bg-cyan-950/60 border border-indigo-200 dark:border-cyan-800/60 px-3 py-1 font-mono text-xs font-semibold text-indigo-700 dark:text-cyan-300">
            <Cpu className="w-3.5 h-3.5" />
            <span>INTERACTIVE SIMULATOR WORKBENCH · {mountedCount}/10 READY</span>
          </div>
          <h1 className="mt-3 font-serif text-3xl sm:text-4xl font-bold tracking-tight text-ink dark:text-white">
            10 大 AI Infra 实时交互模拟器工作台
          </h1>
          <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink-muted dark:text-slate-300">
            纯浏览器端实时数学建模与动画可视化——无需排队 GPU，随时调节 Batch、精度、分块、并行拓扑、路由偏态与 PD 配比，直接建立系统性能直觉。
          </p>
        </div>

        {/* Track Filter */}
        <div className="inline-flex shrink-0 rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-1 shadow-xs">
          {(
            [
              ['all', '全部 (10)'],
              ['inference', '推理优化专项 (5)'],
              ['core', '底层核心系统 (5)'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setTrackFilter(key)}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                trackFilter === key
                  ? 'bg-indigo-700 dark:bg-cyan-500 text-white dark:text-slate-950'
                  : 'text-ink-muted dark:text-slate-400 hover:text-ink dark:hover:text-slate-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      {/* Gallery Selector Grid */}
      <section aria-label="模拟器切换列表" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        {filteredSims.map((sim) => {
          const active = sim.id === activeMeta.id;
          const live = isSimulatorAvailable(sim.id);
          const isInf = sim.track === 'inference';

          return (
            <button
              key={sim.id}
              type="button"
              onClick={() => handleSelectSim(sim.id)}
              className={`text-left flex flex-col justify-between rounded-xl border p-3.5 transition-all ${
                active
                  ? isInf
                    ? 'border-amber-500 dark:border-amber-400 bg-amber-50/75 dark:bg-amber-950/35 ring-1 ring-amber-400/40'
                    : 'border-indigo-600 dark:border-cyan-400 bg-indigo-50/75 dark:bg-cyan-950/35 ring-1 ring-indigo-500/30 dark:ring-cyan-400/30'
                  : 'border-paper-border dark:border-night-border bg-white dark:bg-night-elevated hover:border-indigo-400/70 dark:hover:border-cyan-500/60'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-1.5">
                  <span
                    className={`inline-flex items-center gap-1 font-mono text-[10px] font-bold uppercase ${
                      isInf
                        ? 'text-amber-700 dark:text-amber-400'
                        : 'text-indigo-700 dark:text-cyan-400'
                    }`}
                  >
                    {isInf ? <Zap className="w-3 h-3" /> : <Sparkles className="w-3 h-3" />}
                    {sim.moduleId.toUpperCase()}
                  </span>
                  <span
                    className={`h-2 w-2 rounded-full ${
                      live ? 'bg-emerald-500' : 'bg-slate-300 dark:bg-slate-600'
                    }`}
                    title={live ? '组件已就绪' : '组件装配中'}
                  />
                </div>
                <div className="mt-1.5 text-xs sm:text-[13px] font-semibold text-ink dark:text-slate-100 leading-snug">
                  {sim.shortTitle}
                </div>
                <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-ink-muted dark:text-slate-400">
                  {sim.tagline}
                </p>
              </div>
            </button>
          );
        })}
      </section>

      {/* Active Full-Width Simulator Workbench */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-paper-border dark:border-night-border bg-paper-subtle/65 dark:bg-night-subtle/60 px-5 py-3.5">
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded bg-indigo-100 dark:bg-cyan-950/80 px-2 py-0.5 font-mono text-[10.5px] font-bold text-indigo-700 dark:text-cyan-300 uppercase">
                {activeMeta.moduleId}
              </span>
              <h2 className="text-base sm:text-lg font-bold text-ink dark:text-white">
                {activeMeta.title}
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-ink-muted dark:text-slate-400">
              {activeMeta.tagline}
            </p>
          </div>

          {pairedLesson && (
            <button
              type="button"
              onClick={() => onNavigate({ page: 'lesson', lessonId: pairedLesson.id })}
              className="inline-flex items-center gap-1.5 rounded-xl bg-white dark:bg-night-elevated border border-paper-border dark:border-night-border hover:border-indigo-400 dark:hover:border-cyan-500 px-3.5 py-2 text-xs font-semibold text-ink dark:text-slate-100 transition-colors"
            >
              <BookOpen className="w-3.5 h-3.5 text-indigo-600 dark:text-cyan-400" />
              <span>精读配套课程：{pairedLesson.number}</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        <SimulatorHost
          id={activeMeta.id}
          guidePrompt={pairedLesson?.simulator?.guidePrompt}
        />
      </section>
    </div>
  );
}
