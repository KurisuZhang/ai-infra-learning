import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Clock,
  Cpu,
  FlaskConical,
  Scale,
  Sparkles,
  Zap,
} from 'lucide-react';
import { ALL_LESSONS, MODULES, getCurriculumStats } from '../data';
import { SOURCE_AUDIT_DATA } from '../data/auditLoader';
import { SIMULATOR_CATALOG, isSimulatorAvailable } from '../simulators/registry';
import type { Route } from '../hooks/useRouter';
import type { LearningProgressState } from '../hooks/useProgress';
import { InteractiveStackDiagram } from '../components/InteractiveStackDiagram';

export interface HomePageProps {
  progress: LearningProgressState;
  onNavigate: (route: Route) => void;
}

const ACCENT_MAP: Record<string, { border: string; pill: string; bar: string; iconBg: string }> = {
  indigo: {
    border: 'border-paper-border dark:border-night-border hover:border-indigo-400/70 dark:hover:border-indigo-500/60',
    pill: 'bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border-indigo-200/80 dark:border-indigo-800/60',
    bar: 'bg-indigo-600 dark:bg-indigo-400',
    iconBg: 'text-indigo-700 dark:text-indigo-400',
  },
  cyan: {
    border: 'border-paper-border dark:border-night-border hover:border-sky-400/70 dark:hover:border-cyan-500/60',
    pill: 'bg-sky-50 dark:bg-cyan-950/60 text-sky-700 dark:text-cyan-300 border-sky-200/80 dark:border-cyan-800/60',
    bar: 'bg-sky-600 dark:bg-cyan-400',
    iconBg: 'text-sky-700 dark:text-cyan-400',
  },
  teal: {
    border: 'border-paper-border dark:border-night-border hover:border-teal-400/70 dark:hover:border-emerald-500/60',
    pill: 'bg-teal-50 dark:bg-emerald-950/60 text-teal-700 dark:text-emerald-300 border-teal-200/80 dark:border-emerald-800/60',
    bar: 'bg-teal-600 dark:bg-emerald-400',
    iconBg: 'text-teal-700 dark:text-emerald-400',
  },
  amber: {
    border:
      'border-amber-400/80 dark:border-amber-500/60 ring-1 ring-amber-400/25 dark:ring-amber-400/20',
    pill: 'bg-amber-100/90 dark:bg-amber-950/70 text-amber-800 dark:text-amber-300 border-amber-300/80 dark:border-amber-700/60',
    bar: 'bg-amber-500 dark:bg-amber-400',
    iconBg: 'text-amber-600 dark:text-amber-400',
  },
  violet: {
    border: 'border-paper-border dark:border-night-border hover:border-violet-400/70 dark:hover:border-violet-500/60',
    pill: 'bg-violet-50 dark:bg-violet-950/60 text-violet-700 dark:text-violet-300 border-violet-200/80 dark:border-violet-800/60',
    bar: 'bg-violet-600 dark:bg-violet-400',
    iconBg: 'text-violet-700 dark:text-violet-400',
  },
};

export function HomePage({ progress, onNavigate }: HomePageProps) {
  const stats = getCurriculumStats();
  const completedSet = new Set(progress.completedLessons);
  const completedCount = ALL_LESSONS.filter((l) => completedSet.has(l.id)).length;
  const completionPct = stats.totalLessons
    ? Math.round((completedCount / stats.totalLessons) * 100)
    : 0;

  const resumeLessonId =
    progress.lastLessonId && ALL_LESSONS.some((l) => l.id === progress.lastLessonId)
      ? progress.lastLessonId
      : ALL_LESSONS[0]?.id ?? 'mod1-roofline';

  const mod4 = MODULES.find((m) => m.id === 'mod4');
  const mod4FirstLessonId = mod4?.lessons[0]?.id ?? 'mod4-batching-chunked-prefill';

  const userSourceCount = SOURCE_AUDIT_DATA.items.filter((i) => i.origin === 'user_provided').length;
  const newSourceCount = SOURCE_AUDIT_DATA.items.filter(
    (i) => i.origin === 'newly_discovered',
  ).length;
  const mountedSimCount = SIMULATOR_CATALOG.filter((s) => isSimulatorAvailable(s.id)).length;

  return (
    <div className="space-y-14">
      {/* Hero Banner */}
      <section className="relative overflow-hidden border-b border-paper-border dark:border-night-border editorial-grid">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 pt-12 pb-12 md:pt-16 md:pb-14">
          <div className="max-w-3xl">
            <div className="inline-flex items-center gap-2 rounded-full border border-indigo-200/80 dark:border-cyan-800/70 bg-white/90 dark:bg-night-elevated/90 px-3 py-1 text-xs font-medium text-indigo-700 dark:text-cyan-300 shadow-xs">
              <Sparkles className="w-3.5 h-3.5" />
              <span>2025–2026 现代大模型基础设施交互指南 · 推理优化核心专项</span>
            </div>

            <h1 className="mt-5 font-serif text-3xl sm:text-4xl md:text-[2.75rem] font-bold tracking-tight leading-[1.18] text-ink dark:text-white">
              从过时 DL 直觉跃迁至
              <span className="text-indigo-700 dark:text-cyan-400"> 第一性原理 AI Infra</span>
            </h1>

            <p className="mt-4 text-[15px] sm:text-base leading-[1.8] text-ink-muted dark:text-slate-300">
              为 CS 本硕工程师打造的 Distill.pub 风格交互学习平台：用 Roofline 算术强度与显存带宽模型穿透大模型底层，配套{' '}
              <strong className="font-semibold text-ink dark:text-slate-100">
                10 个浏览器实时硬件模拟器
              </strong>
              、严格甄别的{' '}
              <strong className="font-semibold text-ink dark:text-slate-100">
                中英文一手资料矩阵
              </strong>
              ，以及{' '}
              <strong className="font-semibold text-ink dark:text-slate-100">
                16 份 Colab Ultra / RTX PRO 6000 说明型 Notebook + 60 项本地回归单测
              </strong>
              。
            </p>

            {/* Primary CTA Buttons */}
            <div className="mt-7 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate({ page: 'lesson', lessonId: resumeLessonId })}
                className="inline-flex items-center gap-2 rounded-xl bg-indigo-700 hover:bg-indigo-800 dark:bg-cyan-500 dark:hover:bg-cyan-400 px-5 py-2.5 text-sm font-semibold text-white dark:text-slate-950 shadow-sm transition-colors"
              >
                <BookOpen className="w-4 h-4" />
                <span>{progress.lastLessonId ? '继续上次学习' : '从第 1 课开始学习'}</span>
                <ArrowRight className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={() => onNavigate({ page: 'lesson', lessonId: mod4FirstLessonId })}
                className="inline-flex items-center gap-2 rounded-xl border border-amber-400/80 dark:border-amber-500/60 bg-amber-50/90 dark:bg-amber-950/40 hover:bg-amber-100/80 dark:hover:bg-amber-950/70 px-4 py-2.5 text-sm font-semibold text-amber-900 dark:text-amber-200 transition-colors"
              >
                <Zap className="w-4 h-4 text-amber-600 dark:text-amber-400" />
                <span>直奔 Mod 4 推理极致优化</span>
              </button>

              <button
                type="button"
                onClick={() => onNavigate({ page: 'playground' })}
                className="inline-flex items-center gap-2 rounded-xl border border-paper-border dark:border-night-border bg-white/95 dark:bg-night-elevated px-4 py-2.5 text-sm font-medium text-ink dark:text-slate-200 hover:border-indigo-400 dark:hover:border-cyan-500 transition-colors"
              >
                <Cpu className="w-4 h-4 text-indigo-600 dark:text-cyan-400" />
                <span>10 大交互模拟器</span>
              </button>
            </div>
          </div>

          {/* Compact Telemetry KPI Strip */}
          <div className="mt-9 grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="rounded-xl border border-paper-border dark:border-night-border bg-white/90 dark:bg-night-elevated/90 px-4 py-3.5">
              <div className="text-[11px] font-medium text-ink-faint dark:text-slate-400">
                系统课程与学习进度
              </div>
              <div className="mt-1 flex items-baseline justify-between">
                <span className="font-mono text-xl font-bold text-ink dark:text-white tabular-nums">
                  {completedCount} / {stats.totalLessons}
                </span>
                <span className="font-mono text-xs text-teal-700 dark:text-emerald-400 tabular-nums">
                  {completionPct}% 已掌握
                </span>
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-paper-subtle dark:bg-night-subtle">
                <div
                  className="h-full rounded-full bg-indigo-600 dark:bg-cyan-400 transition-all duration-300"
                  style={{ width: `${Math.max(completionPct, 4)}%` }}
                />
              </div>
            </div>

            <div className="rounded-xl border border-paper-border dark:border-night-border bg-white/90 dark:bg-night-elevated/90 px-4 py-3.5">
              <div className="text-[11px] font-medium text-ink-faint dark:text-slate-400">
                交互式系统模拟器
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="font-mono text-xl font-bold text-ink dark:text-white tabular-nums">
                  10 座
                </span>
                <span className="text-xs text-ink-muted dark:text-slate-400">
                  （5 核心 + 5 推理专项）
                </span>
              </div>
              <div className="mt-1.5 text-[11px] text-teal-700 dark:text-emerald-400 font-mono">
                {mountedSimCount > 0
                  ? `${mountedSimCount}/10 实时可交互就绪`
                  : '纯前端零延迟 SVG 仿真'}
              </div>
            </div>

            <div className="rounded-xl border border-paper-border dark:border-night-border bg-white/90 dark:bg-night-elevated/90 px-4 py-3.5">
              <div className="text-[11px] font-medium text-ink-faint dark:text-slate-400">
                说明型 Notebook + 本地回归
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="font-mono text-xl font-bold text-ink dark:text-white tabular-nums">
                  16 NB · 60 单测
                </span>
              </div>
              <div className="mt-1.5 text-[11px] text-amber-700 dark:text-amber-300 font-medium">
                13 份 Colab 一键运行 + 3 份 RTX PRO 6000 专属
              </div>
            </div>

            <div className="rounded-xl border border-paper-border dark:border-night-border bg-white/90 dark:bg-night-elevated/90 px-4 py-3.5">
              <div className="text-[11px] font-medium text-ink-faint dark:text-slate-400">
                权威资料严格甄别 (Mod 6)
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="font-mono text-xl font-bold text-ink dark:text-white tabular-nums">
                  {userSourceCount} + {newSourceCount}
                </span>
                <span className="text-xs text-ink-muted dark:text-slate-400">份源深度审计</span>
              </div>
              <div className="mt-1.5 text-[11px] text-ink-muted dark:text-slate-400">
                剔除过时/应用层噪声，直连一线源码
              </div>
            </div>
          </div>

          {/* 6-Layer Interactive AI Infra Stack Overview */}
          <div className="mt-10">
            <InteractiveStackDiagram onNavigate={onNavigate} />
          </div>
        </div>
      </section>

      {/* Main Content Container */}
      <div className="mx-auto max-w-7xl px-4 sm:px-6 space-y-14">
        {/* Curriculum Roadmap (Modules 1-5) */}
        <section>
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-cyan-400">
                Structured Learning Path · ~{stats.totalHours} Hours
              </span>
              <h2 className="mt-1 font-serif text-2xl sm:text-3xl font-bold tracking-tight text-ink dark:text-white">
                五大技术模块学习路线图
              </h2>
              <p className="mt-1.5 text-sm text-ink-muted dark:text-slate-400">
                每课均遵循 Distill 五段式心智构建：认知纠偏 → 第一性原理推导 → 实时模拟器实验 → 本地/GPU 代码实测 → 自测与溯源。
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate({ page: 'labs' })}
              className="inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-3.5 py-2 text-xs font-medium text-ink dark:text-slate-200 hover:border-indigo-400 dark:hover:border-cyan-500 transition-colors"
            >
              <FlaskConical className="w-3.5 h-3.5 text-teal-600 dark:text-emerald-400" />
              <span>打开 16 份 Colab / RTX 6000 Notebook 手册</span>
            </button>
          </div>

          <div className="mt-6 space-y-5">
            {MODULES.map((mod) => {
              const style = ACCENT_MAP[mod.accent] ?? ACCENT_MAP.indigo;
              const modCompleted = mod.lessons.filter((l) => completedSet.has(l.id)).length;
              const isFocus = mod.id === 'mod4';

              return (
                <div
                  key={mod.id}
                  className={`rounded-2xl border bg-white dark:bg-night-elevated shadow-sm transition-all overflow-hidden ${style.border}`}
                >
                  {isFocus && (
                    <div className="flex flex-wrap items-center justify-between gap-2 bg-gradient-to-r from-amber-500/15 via-indigo-500/10 to-transparent dark:from-amber-500/20 dark:via-cyan-500/10 border-b border-amber-300/60 dark:border-amber-700/40 px-5 py-2 text-xs font-semibold text-amber-900 dark:text-amber-200">
                      <span className="inline-flex items-center gap-1.5">
                        <Zap className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400" />
                        重点深耕方向 · Inference Optimization Focus Track（配备 5 大专属推理模拟器 + RTX PRO 6000 96GB vLLM/SGLang 实战）
                      </span>
                      <span className="font-mono text-[11px] opacity-80">
                        TTFT · TPOT · Goodput · FP8/FP4 · PD 分离
                      </span>
                    </div>
                  )}

                  <div className="p-5 sm:p-6">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="max-w-3xl">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-xs font-bold ${style.pill}`}
                          >
                            MOD {mod.number}
                          </span>
                          {mod.badge && (
                            <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800 dark:text-amber-300">
                              {mod.badge}
                            </span>
                          )}
                          <span className="inline-flex items-center gap-1 text-xs text-ink-faint dark:text-slate-400 font-mono">
                            <Clock className="w-3 h-3" />
                            约 {mod.estimatedHours} 小时
                          </span>
                        </div>

                        <h3 className="mt-2.5 text-lg sm:text-xl font-bold text-ink dark:text-white">
                          {mod.title}
                        </h3>
                        <p className="mt-0.5 font-mono text-xs text-ink-muted dark:text-slate-400">
                          {mod.subtitle}
                        </p>
                        <p className="mt-2 text-sm leading-relaxed text-ink-muted dark:text-slate-300">
                          {mod.description}
                        </p>
                      </div>

                      <div className="text-right shrink-0">
                        <div className="font-mono text-xs text-ink-faint dark:text-slate-400 tabular-nums">
                          完成 {modCompleted} / {mod.lessons.length} 课
                        </div>
                        <div className="mt-1.5 h-1.5 w-28 overflow-hidden rounded-full bg-paper-subtle dark:bg-night-subtle">
                          <div
                            className={`h-full rounded-full ${style.bar}`}
                            style={{
                              width: `${mod.lessons.length ? (modCompleted / mod.lessons.length) * 100 : 0}%`,
                            }}
                          />
                        </div>
                      </div>
                    </div>

                    {/* Lesson cards grid */}
                    <div className="mt-5 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                      {mod.lessons.map((lesson) => {
                        const done = completedSet.has(lesson.id);
                        return (
                          <button
                            key={lesson.id}
                            type="button"
                            onClick={() => onNavigate({ page: 'lesson', lessonId: lesson.id })}
                            className="group text-left flex flex-col justify-between rounded-xl border border-paper-border dark:border-night-border bg-paper/55 dark:bg-night/55 hover:bg-white dark:hover:bg-night-subtle hover:border-indigo-400/70 dark:hover:border-cyan-500/60 p-4 transition-all"
                          >
                            <div>
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-mono text-xs font-semibold text-indigo-700 dark:text-cyan-400">
                                  Lesson {lesson.number}
                                </span>
                                <div className="flex items-center gap-1.5">
                                  <span className="rounded bg-paper-subtle dark:bg-night-elevated px-1.5 py-0.5 text-[10px] font-medium text-ink-muted dark:text-slate-400">
                                    {lesson.difficulty}
                                  </span>
                                  {done && (
                                    <CheckCircle2 className="w-4 h-4 text-teal-600 dark:text-emerald-400" />
                                  )}
                                </div>
                              </div>
                              <h4 className="mt-1.5 text-sm font-semibold text-ink dark:text-slate-100 group-hover:text-indigo-700 dark:group-hover:text-cyan-300 transition-colors leading-snug">
                                {lesson.title}
                              </h4>
                              <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-ink-muted dark:text-slate-400">
                                {lesson.subtitle}
                              </p>
                            </div>

                            <div className="mt-3 pt-2.5 border-t border-paper-border/70 dark:border-night-border/70 flex items-center justify-between text-[11px] text-ink-faint dark:text-slate-400">
                              <span className="font-mono">{lesson.readingMinutes} min</span>
                              <div className="flex items-center gap-2">
                                {lesson.simulator && (
                                  <span className="inline-flex items-center gap-1 text-indigo-700 dark:text-cyan-400 font-medium">
                                    <Cpu className="w-3 h-3" />
                                    模拟器
                                  </span>
                                )}
                                {lesson.labs.length > 0 && (
                                  <span className="inline-flex items-center gap-1 text-teal-700 dark:text-emerald-400 font-medium">
                                    <FlaskConical className="w-3 h-3" />
                                    {lesson.labs.length} Lab
                                  </span>
                                )}
                              </div>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Module 6: Source Audit Matrix Highlight + Quick Launches */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Module 6 Card */}
          <div className="lg:col-span-7 rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-6 shadow-sm flex flex-col justify-between">
            <div>
              <div className="inline-flex items-center gap-1.5 rounded-full bg-violet-50 dark:bg-violet-950/60 border border-violet-200 dark:border-violet-800/60 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-violet-700 dark:text-violet-300">
                <Scale className="w-3.5 h-3.5" />
                <span>MODULE 06 · SOURCE AUDIT MATRIX</span>
              </div>
              <h3 className="mt-3 font-serif text-xl sm:text-2xl font-bold text-ink dark:text-white">
                去伪存真：8 份原始资料审计 + 2025–2026 权威前沿补充
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-muted dark:text-slate-300">
                不再盲目通读过时教材或误入 NLP 应用层支线！我们从时效性、工程深度、理论严谨性与可复现性四个维度打分，精确标注每本书「该读哪几章、该跳过什么过时陷阱」，并补全 Stanford CS336、HF Ultra-Scale Playbook、JAX Scaling Book、vLLM V1/SGLang 与 DeepSeek Open Infra 等最新标杆资料。
              </p>
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-paper-border dark:border-night-border">
              <div className="flex items-center gap-4 text-xs font-mono text-ink-muted dark:text-slate-400 tabular-nums">
                <span>原始审计：{userSourceCount} 份</span>
                <span>重磅新增：{newSourceCount} 份</span>
              </div>
              <button
                type="button"
                onClick={() => onNavigate({ page: 'audit' })}
                className="inline-flex items-center gap-1.5 rounded-xl bg-ink dark:bg-slate-100 text-white dark:text-slate-950 hover:opacity-90 px-4 py-2 text-xs font-semibold transition-opacity"
              >
                <span>打开资料甄别矩阵</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Quick Launch: Simulators + RTX PRO 6000 Labs */}
          <div className="lg:col-span-5 grid grid-cols-1 gap-5">
            <div className="rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-5 shadow-sm flex flex-col justify-between">
              <div>
                <div className="flex items-center gap-2 text-xs font-semibold text-indigo-700 dark:text-cyan-400">
                  <Cpu className="w-4 h-4" />
                  <span>INTERACTIVE SIMULATOR WORKBENCH</span>
                </div>
                <h4 className="mt-2 text-base font-bold text-ink dark:text-white">
                  10 大浏览器端交互模拟器工作台
                </h4>
                <p className="mt-1 text-xs leading-relaxed text-ink-muted dark:text-slate-300">
                  零配置拖拽滑块：实时对比 Roofline 拐点、MLA 压缩、FlashAttention 分块、Chunked Prefill、Paged/Radix Cache、SmoothQuant/FP8 与 PD 分离！
                </p>
              </div>
              <div className="mt-4">
                <button
                  type="button"
                  onClick={() => onNavigate({ page: 'playground' })}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-700 dark:text-cyan-400 hover:underline"
                >
                  <span>进入模拟器全览工作台</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <div className="rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-5 shadow-sm flex flex-col justify-between">
              <div>
                <div className="flex items-center gap-2 text-xs font-semibold text-teal-700 dark:text-emerald-400">
                  <FlaskConical className="w-4 h-4" />
                  <span>COLAB ULTRA + RTX PRO 6000 NOTEBOOKS</span>
                </div>
                <h4 className="mt-2 text-base font-bold text-ink dark:text-white">
                  16 份说明型 Notebook + 60 项本地回归单测
                </h4>
                <p className="mt-1 text-xs leading-relaxed text-ink-muted dark:text-slate-300">
                  13 份零配置一键 Open in Colab（L4/A100 跑真实 Qwen2.5 + Triton + matplotlib 组图 + #@param 消融），3 份 RTX PRO 6000 (96GB) 专属（多卡 NCCL / 72B-FP8 / 32B HybridEngine GRPO），保留 60 项 pytest 本地回归。
                </p>
              </div>
              <div className="mt-4">
                <button
                  type="button"
                  onClick={() => onNavigate({ page: 'labs' })}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-teal-700 dark:text-emerald-400 hover:underline"
                >
                  <span>进入 16 份 Notebook 与实战手册</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
