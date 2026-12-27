import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Calculator,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clock,
  Cpu,
  FlaskConical,
  HelpCircle,
  Lightbulb,
  ListTree,
  Maximize2,
  PanelLeftClose,
  PanelLeftOpen,
  Scale,
} from 'lucide-react';
import { MODULES, getAdjacentLessons, getLessonById, getModuleById } from '../data';
import type { Route } from '../hooks/useRouter';
import type { LearningProgressState } from '../hooks/useProgress';
import { MathBlock, MathText } from '../components/MathText';
import { CodeBlock } from '../components/CodeBlock';
import { OldVsNewBanner } from '../components/OldVsNewBanner';
import { SimulatorHost } from '../components/SimulatorHost';
import { LabTaskCard } from '../components/LabTaskCard';
import { QuizCard } from '../components/QuizCard';
import { SourceAnchorCard } from '../components/SourceAnchorCard';

export interface LessonPageProps {
  lessonId: string;
  isDark: boolean;
  progress: LearningProgressState;
  onNavigate: (route: Route) => void;
  onToggleComplete: (lessonId: string) => void;
  onRecordQuizAnswer: (
    lessonId: string,
    qIdx: number,
    optIdx: number,
    answerIndices: number[],
  ) => void;
  onResetQuiz: (lessonId: string) => void;
  onVisitLesson: (lessonId: string) => void;
}

interface TocItem {
  id: string;
  label: string;
  level: 1 | 2;
}

export function LessonPage({
  lessonId,
  isDark,
  progress,
  onNavigate,
  onToggleComplete,
  onRecordQuizAnswer,
  onResetQuiz,
  onVisitLesson,
}: LessonPageProps) {
  const lesson = getLessonById(lessonId) ?? MODULES[0].lessons[0];
  const currentModule = getModuleById(lesson.moduleId) ?? MODULES[0];
  const { prev, next } = getAdjacentLessons(lesson.id);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [expandedModules, setExpandedModules] = useState<Record<string, boolean>>(() => {
    const init: Record<string, boolean> = {};
    MODULES.forEach((m) => {
      init[m.id] = true;
    });
    return init;
  });
  const [scrollPct, setScrollPct] = useState(0);
  const [activeTocId, setActiveTocId] = useState<string>('stage-old-vs-new');

  const completedSet = useMemo(
    () => new Set(progress.completedLessons),
    [progress.completedLessons],
  );
  const isCompleted = completedSet.has(lesson.id);
  const quizRecord = progress.quizRecords[lesson.id];

  useEffect(() => {
    onVisitLesson(lesson.id);
  }, [lesson.id, onVisitLesson]);

  // Reading scroll progress bar
  useEffect(() => {
    const onScroll = () => {
      const doc = document.documentElement;
      const total = doc.scrollHeight - window.innerHeight;
      if (total <= 0) {
        setScrollPct(0);
      } else {
        setScrollPct(Math.min(100, Math.max(0, (window.scrollY / total) * 100)));
      }
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, [lesson.id]);

  // Build on-page Table of Contents
  const tocItems = useMemo<TocItem[]>(() => {
    const items: TocItem[] = [{ id: 'stage-old-vs-new', label: '1. 认知纠偏：旧 vs 新', level: 1 }];
    lesson.sections.forEach((sec) => {
      items.push({ id: `sec-${sec.id}`, label: sec.heading, level: 2 });
    });
    if (lesson.simulator) {
      items.push({ id: 'stage-simulator', label: '3. 交互模拟器实验', level: 1 });
    }
    if (lesson.labs.length > 0) {
      items.push({ id: 'stage-labs', label: '4. 动手代码实验', level: 1 });
    }
    if (lesson.quiz.length > 0) {
      items.push({ id: 'stage-quiz', label: '5. 核心概念自测', level: 1 });
    }
    if (lesson.sourceAnchors.length > 0) {
      items.push({ id: 'stage-sources', label: '由浅入深 · 原资料直达', level: 1 });
    }
    return items;
  }, [lesson]);

  // IntersectionObserver for active TOC section
  useEffect(() => {
    const ids = tocItems.map((t) => t.id);
    const elements = ids
      .map((id) => document.getElementById(id))
      .filter((el): el is HTMLElement => Boolean(el));
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible[0]?.target.id) {
          setActiveTocId(visible[0].target.id);
        }
      },
      { rootMargin: '-80px 0px -65% 0px', threshold: 0.05 },
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [tocItems, lesson.id]);

  const toggleModuleExpand = (modId: string) => {
    setExpandedModules((prevMap) => ({ ...prevMap, [modId]: !prevMap[modId] }));
  };

  const scrollToAnchor = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      setActiveTocId(id);
    }
  };

  const renderCalloutIcon = (type: 'insight' | 'warning' | 'quant') => {
    if (type === 'warning') {
      return <AlertTriangle className="w-4 h-4 shrink-0 text-amber-600 dark:text-amber-400" />;
    }
    if (type === 'quant') {
      return <Calculator className="w-4 h-4 shrink-0 text-teal-700 dark:text-emerald-400" />;
    }
    return <Lightbulb className="w-4 h-4 shrink-0 text-indigo-600 dark:text-cyan-400" />;
  };

  const calloutStyle = (type: 'insight' | 'warning' | 'quant') => {
    if (type === 'warning') {
      return 'border-amber-300/80 dark:border-amber-700/60 bg-amber-50/70 dark:bg-amber-950/25';
    }
    if (type === 'quant') {
      return 'border-teal-300/80 dark:border-emerald-700/60 bg-teal-50/65 dark:bg-emerald-950/25';
    }
    return 'border-indigo-300/80 dark:border-cyan-700/60 bg-indigo-50/60 dark:bg-cyan-950/25';
  };

  const renderCurriculumTree = () => (
    <div className="space-y-3">
      {MODULES.map((mod) => {
        const expanded = expandedModules[mod.id] ?? true;
        const modDone = mod.lessons.filter((l) => completedSet.has(l.id)).length;
        return (
          <div key={mod.id}>
            <button
              type="button"
              onClick={() => toggleModuleExpand(mod.id)}
              className="w-full flex items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left hover:bg-paper-subtle dark:hover:bg-night-subtle transition-colors"
            >
              <div className="flex items-center gap-1.5 min-w-0">
                {expanded ? (
                  <ChevronDown className="w-3.5 h-3.5 shrink-0 text-ink-faint dark:text-slate-500" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5 shrink-0 text-ink-faint dark:text-slate-500" />
                )}
                <span className="font-mono text-[10.5px] font-bold text-indigo-700 dark:text-cyan-400 shrink-0">
                  M{mod.number}
                </span>
                <span className="truncate text-xs font-semibold text-ink dark:text-slate-200">
                  {mod.title}
                </span>
              </div>
              <span className="font-mono text-[10px] text-ink-faint dark:text-slate-500 tabular-nums shrink-0">
                {modDone}/{mod.lessons.length}
              </span>
            </button>

            {expanded && (
              <ul className="mt-1 ml-2.5 border-l border-paper-border dark:border-night-border pl-2.5 space-y-0.5">
                {mod.lessons.map((item) => {
                  const active = item.id === lesson.id;
                  const done = completedSet.has(item.id);
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        onClick={() => {
                          onNavigate({ page: 'lesson', lessonId: item.id });
                          setMobileNavOpen(false);
                        }}
                        className={`w-full text-left flex items-start justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs transition-colors ${
                          active
                            ? 'bg-indigo-50 dark:bg-cyan-950/50 font-semibold text-indigo-800 dark:text-cyan-300'
                            : 'text-ink-muted dark:text-slate-400 hover:bg-paper-subtle/70 dark:hover:bg-night-subtle/60 hover:text-ink dark:hover:text-slate-200'
                        }`}
                      >
                        <span className="leading-snug">
                          <span className="font-mono text-[11px] opacity-75 mr-1">
                            {item.number}
                          </span>
                          {item.title}
                        </span>
                        {done && (
                          <CheckCircle2 className="w-3.5 h-3.5 mt-0.5 shrink-0 text-teal-600 dark:text-emerald-400" />
                        )}
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        );
      })}
    </div>
  );

  return (
    <div className="relative">
      {/* Sticky Reading Progress Hairline Bar */}
      <div className="fixed top-14 left-0 right-0 z-30 h-[2.5px] bg-transparent pointer-events-none">
        <div
          className="h-full bg-indigo-600 dark:bg-cyan-400 transition-[width] duration-100"
          style={{ width: `${scrollPct}%` }}
        />
      </div>

      {/* Mobile curriculum drawer button */}
      <div className="lg:hidden border-b border-paper-border dark:border-night-border bg-paper-subtle/60 dark:bg-night-subtle/60 px-4 py-2.5 flex items-center justify-between">
        <button
          type="button"
          onClick={() => setMobileNavOpen((v) => !v)}
          className="inline-flex items-center gap-2 text-xs font-semibold text-ink dark:text-slate-200"
        >
          <BookOpen className="w-4 h-4 text-indigo-600 dark:text-cyan-400" />
          <span>课程目录 · Lesson {lesson.number}</span>
          <ChevronDown className={`w-3.5 h-3.5 transition-transform ${mobileNavOpen ? 'rotate-180' : ''}`} />
        </button>
        <span className="font-mono text-[11px] text-ink-faint dark:text-slate-400 tabular-nums">
          {Math.round(scrollPct)}%
        </span>
      </div>

      {mobileNavOpen && (
        <div className="lg:hidden border-b border-paper-border dark:border-night-border bg-paper dark:bg-night px-4 py-4 max-h-[60vh] overflow-y-auto">
          {renderCurriculumTree()}
        </div>
      )}

      {/* 3-Column Editorial Desktop Layout */}
      <div className="mx-auto max-w-[90rem] px-4 sm:px-6 py-8">
        <div className="flex items-start gap-8">
          {/* Left Collapsible Sidebar */}
          {sidebarOpen ? (
            <aside className="hidden lg:block w-64 shrink-0 sticky top-20 max-h-[calc(100vh-6rem)] overflow-y-auto pr-2">
              <div className="mb-3 flex items-center justify-between px-2">
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-ink-faint dark:text-slate-400">
                  Curriculum
                </span>
                <button
                  type="button"
                  onClick={() => setSidebarOpen(false)}
                  title="收起左侧目录"
                  className="rounded p-1 text-ink-faint hover:bg-paper-subtle dark:hover:bg-night-subtle hover:text-ink dark:hover:text-slate-200"
                >
                  <PanelLeftClose className="w-4 h-4" />
                </button>
              </div>
              {renderCurriculumTree()}
            </aside>
          ) : (
            <div className="hidden lg:block sticky top-20 shrink-0">
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                title="展开课程目录"
                className="rounded-lg border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-2 text-ink-muted dark:text-slate-300 hover:border-indigo-400 dark:hover:border-cyan-500 shadow-xs"
              >
                <PanelLeftOpen className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* Center Reading Article Column */}
          <article className="min-w-0 flex-1 max-w-4xl mx-auto">
            {/* Breadcrumb & Metadata Header */}
            <header className="pb-6 border-b border-paper-border dark:border-night-border">
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                <div className="flex items-center gap-1.5 text-ink-muted dark:text-slate-400">
                  <button
                    type="button"
                    onClick={() => onNavigate({ page: 'home' })}
                    className="hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
                  >
                    总览
                  </button>
                  <span>/</span>
                  <span className="font-mono text-indigo-700 dark:text-cyan-400 font-semibold">
                    MOD {currentModule.number}
                  </span>
                  <span>/</span>
                  <span className="truncate max-w-[200px] sm:max-w-none">
                    {currentModule.title}
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => onToggleComplete(lesson.id)}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                    isCompleted
                      ? 'border-teal-300 dark:border-emerald-700 bg-teal-50 dark:bg-emerald-950/50 text-teal-800 dark:text-emerald-300'
                      : 'border-paper-border dark:border-night-border bg-white dark:bg-night-elevated text-ink-muted dark:text-slate-300 hover:border-teal-400 dark:hover:border-emerald-500'
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>{isCompleted ? '已掌握' : '标记完成'}</span>
                </button>
              </div>

              <div className="mt-4 flex flex-wrap items-center gap-2">
                <span className="rounded-md bg-indigo-50 dark:bg-cyan-950/60 border border-indigo-200/70 dark:border-cyan-800/60 px-2 py-0.5 font-mono text-xs font-bold text-indigo-700 dark:text-cyan-300">
                  Lesson {lesson.number}
                </span>
                <span className="rounded-md bg-paper-subtle dark:bg-night-subtle px-2 py-0.5 text-xs font-medium text-ink-muted dark:text-slate-300">
                  难度：{lesson.difficulty}
                </span>
                <span className="inline-flex items-center gap-1 text-xs font-mono text-ink-faint dark:text-slate-400">
                  <Clock className="w-3.5 h-3.5" />
                  预计精读 {lesson.readingMinutes} 分钟
                </span>
              </div>

              <h1 className="mt-3 font-serif text-2xl sm:text-3xl md:text-[2.15rem] font-bold tracking-tight leading-[1.22] text-ink dark:text-white">
                {lesson.title}
              </h1>

              <p className="mt-2 text-base sm:text-lg leading-relaxed text-ink-muted dark:text-slate-300">
                <MathText text={lesson.subtitle} />
              </p>

              {/* Tags */}
              <div className="mt-4 flex flex-wrap gap-1.5">
                {lesson.tags.map((tag) => (
                  <span
                    key={tag}
                    className="rounded-md border border-paper-border dark:border-night-border bg-white/80 dark:bg-night-elevated px-2.5 py-0.5 font-mono text-[11px] text-ink-muted dark:text-slate-300"
                  >
                    #{tag}
                  </span>
                ))}
              </div>

              {/* Lead Summary Box */}
              <div className="mt-5 rounded-xl border border-paper-border dark:border-night-border bg-paper-subtle/60 dark:bg-night-subtle/50 px-5 py-4 text-sm leading-[1.8] text-ink dark:text-slate-200">
                <span className="font-semibold text-indigo-700 dark:text-cyan-400">核心提要：</span>
                <MathText text={lesson.summary} />
              </div>
            </header>

            {/* Stage 1: Old vs New Paradigm Shift */}
            <div id="stage-old-vs-new" className="scroll-mt-20">
              <OldVsNewBanner data={lesson.oldVsNew} />
            </div>

            {/* Stage 2: Deep Technical Sections (Distill Prose + Math + Tables + Code) */}
            <div className="space-y-10 mt-9">
              {lesson.sections.map((section, secIdx) => (
                <section
                  key={section.id}
                  id={`sec-${section.id}`}
                  className="scroll-mt-20 space-y-4"
                >
                  <div className="flex items-baseline gap-2.5 border-b border-paper-border/70 dark:border-night-border/70 pb-2">
                    <span className="font-mono text-xs font-bold text-indigo-600 dark:text-cyan-400">
                      2.{secIdx + 1}
                    </span>
                    <h2 className="font-serif text-xl sm:text-2xl font-bold tracking-tight text-ink dark:text-white">
                      {section.heading}
                    </h2>
                  </div>

                  <div className="space-y-4 max-w-[74ch] text-[15.5px] leading-[1.85] text-ink/90 dark:text-slate-200/95">
                    {section.paragraphs.map((para, pIdx) => (
                      <p key={pIdx}>
                        <MathText text={para} />
                      </p>
                    ))}
                  </div>

                  {section.formula && (
                    <MathBlock
                      latex={section.formula.latex}
                      caption={section.formula.caption}
                    />
                  )}

                  {section.callout && (
                    <aside
                      className={`my-5 rounded-xl border px-5 py-4 ${calloutStyle(section.callout.type)}`}
                    >
                      <div className="flex items-center gap-2 text-sm font-semibold text-ink dark:text-slate-100">
                        {renderCalloutIcon(section.callout.type)}
                        <span>{section.callout.title}</span>
                      </div>
                      <p className="mt-1.5 text-[13.5px] leading-[1.78] text-ink-muted dark:text-slate-200">
                        <MathText text={section.callout.body} />
                      </p>
                    </aside>
                  )}

                  {section.table && (
                    <div className="my-6 overflow-x-auto rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated shadow-xs">
                      <table className="w-full border-collapse text-left text-xs sm:text-[13px]">
                        <thead>
                          <tr className="border-b border-paper-border dark:border-night-border bg-paper-subtle/75 dark:bg-night-subtle/75">
                            {section.table.headers.map((header, hIdx) => (
                              <th
                                key={hIdx}
                                className="px-4 py-2.5 font-semibold text-ink dark:text-slate-100 whitespace-nowrap"
                              >
                                <MathText text={header} />
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-paper-border/70 dark:divide-night-border/70">
                          {section.table.rows.map((row, rIdx) => (
                            <tr
                              key={rIdx}
                              className="hover:bg-paper-subtle/40 dark:hover:bg-night-subtle/40 transition-colors"
                            >
                              {row.map((cell, cIdx) => (
                                <td
                                  key={cIdx}
                                  className={`px-4 py-2.5 text-ink-muted dark:text-slate-300 ${
                                    cIdx === 0 ? 'font-medium text-ink dark:text-slate-100' : ''
                                  }`}
                                >
                                  <MathText text={cell} />
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {section.code && (
                    <CodeBlock
                      code={section.code.content}
                      language={section.code.lang}
                      filename={section.code.filename}
                      caption={section.code.caption}
                      isDark={isDark}
                    />
                  )}
                </section>
              ))}
            </div>

            {/* Stage 3: Interactive Simulator Embed */}
            {lesson.simulator && (
              <section id="stage-simulator" className="mt-14 scroll-mt-20">
                <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
                  <div>
                    <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-cyan-400">
                      <Cpu className="w-3.5 h-3.5" />
                      <span>Stage 3 · Interactive Mental Model</span>
                    </div>
                    <h2 className="mt-1 font-serif text-xl sm:text-2xl font-bold text-ink dark:text-white">
                      {lesson.simulator.title}
                    </h2>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      onNavigate({ page: 'playground', simId: lesson.simulator!.id })
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-3 py-1.5 text-xs font-medium text-ink-muted dark:text-slate-300 hover:border-indigo-400 dark:hover:border-cyan-500 hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
                  >
                    <Maximize2 className="w-3.5 h-3.5" />
                    <span>在全屏工作台打开</span>
                  </button>
                </div>

                <SimulatorHost
                  id={lesson.simulator.id}
                  guidePrompt={lesson.simulator.guidePrompt}
                />
              </section>
            )}

            {/* Stage 4: Hands-on Tiered Labs */}
            {lesson.labs.length > 0 && (
              <section id="stage-labs" className="mt-14 scroll-mt-20">
                <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
                  <div>
                    <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-teal-700 dark:text-emerald-400">
                      <FlaskConical className="w-3.5 h-3.5" />
                      <span>Stage 4 · Reproducible Engineering Labs</span>
                    </div>
                    <h2 className="mt-1 font-serif text-xl sm:text-2xl font-bold text-ink dark:text-white">
                      动手实验复现（Colab Ultra Notebook · RTX PRO 6000 · 本地回归）
                    </h2>
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate({ page: 'labs' })}
                    className="text-xs font-medium text-teal-700 dark:text-emerald-400 hover:underline"
                  >
                    打开 16 份 Notebook 与 pytest 手册 →
                  </button>
                </div>

                <div className="space-y-4">
                  {lesson.labs.map((lab, idx) => (
                    <LabTaskCard key={`${lab.filePath}-${idx}`} lab={lab} />
                  ))}
                </div>
              </section>
            )}

            {/* Stage 5: Self-Check Quiz */}
            {lesson.quiz.length > 0 && (
              <section id="stage-quiz" className="mt-14 scroll-mt-20">
                <div className="mb-4">
                  <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-cyan-400">
                    <HelpCircle className="w-3.5 h-3.5" />
                    <span>Stage 5 · Quantitative Self-Check</span>
                  </div>
                  <h2 className="mt-1 font-serif text-xl sm:text-2xl font-bold text-ink dark:text-white">
                    核心直觉校验测验
                  </h2>
                </div>

                <QuizCard
                  lessonId={lesson.id}
                  items={lesson.quiz}
                  savedAnswers={quizRecord?.answers ?? {}}
                  onSelectAnswer={(qIdx, optIdx) =>
                    onRecordQuizAnswer(
                      lesson.id,
                      qIdx,
                      optIdx,
                      lesson.quiz.map((q) => q.answerIndex),
                    )
                  }
                  onReset={() => onResetQuiz(lesson.id)}
                />
              </section>
            )}

            {/* Source Anchors / Progressive Deep-Link Reading Path */}
            {lesson.sourceAnchors.length > 0 && (
              <section id="stage-sources" className="mt-14 scroll-mt-20">
                <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
                  <div>
                    <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-violet-700 dark:text-violet-400">
                      <Scale className="w-3.5 h-3.5" />
                      <span>Progressive Deep-Link Reading Path</span>
                    </div>
                    <h2 className="mt-1 font-serif text-xl sm:text-2xl font-bold text-ink dark:text-white">
                      由浅入深 · 精选原资料直达
                    </h2>
                    <p className="mt-1 text-xs text-ink-muted dark:text-slate-400">
                      按 L1 入门直觉 → L2 教材/本地 PDF 对应页码 → L3 单集视频与源码 排列；同阶按质量与你的原资料优先，L4 原始论文默认折叠按需展开。
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => onNavigate({ page: 'audit' })}
                    className="text-xs font-medium text-indigo-700 dark:text-cyan-400 hover:underline shrink-0"
                  >
                    查看全部资料「质量 × 难易度」索引 →
                  </button>
                </div>

                <SourceAnchorCard
                  anchors={lesson.sourceAnchors}
                  onInspectAudit={(sourceId) =>
                    onNavigate({ page: 'audit', highlightSourceId: sourceId })
                  }
                />
              </section>
            )}

            {/* Completion CTA & Prev/Next Footer */}
            <footer className="mt-14 pt-8 border-t border-paper-border dark:border-night-border space-y-6">
              <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 rounded-2xl border border-paper-border dark:border-night-border bg-paper-subtle/60 dark:bg-night-subtle/50 p-5">
                <div>
                  <h3 className="text-sm font-semibold text-ink dark:text-slate-100">
                    {isCompleted ? '你已掌握本课核心概念！' : '读完并做完交互实验了吗？'}
                  </h3>
                  <p className="mt-0.5 text-xs text-ink-muted dark:text-slate-400">
                    学习进度与测验记录会自动保存在本地浏览器 localStorage 中。
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onToggleComplete(lesson.id)}
                  className={`inline-flex shrink-0 items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition-colors ${
                    isCompleted
                      ? 'bg-teal-600 dark:bg-emerald-500 text-white dark:text-slate-950'
                      : 'bg-indigo-700 hover:bg-indigo-800 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950'
                  }`}
                >
                  <CheckCircle2 className="w-4 h-4" />
                  <span>{isCompleted ? '已完成（点击取消）' : '标记本课已完成'}</span>
                </button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                {prev ? (
                  <button
                    type="button"
                    onClick={() => onNavigate({ page: 'lesson', lessonId: prev.id })}
                    className="group text-left rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4 hover:border-indigo-400 dark:hover:border-cyan-500 transition-colors"
                  >
                    <div className="flex items-center gap-1 text-xs text-ink-faint dark:text-slate-400">
                      <ArrowLeft className="w-3.5 h-3.5 group-hover:-translate-x-0.5 transition-transform" />
                      <span>上一课 · Lesson {prev.number}</span>
                    </div>
                    <div className="mt-1 text-sm font-semibold text-ink dark:text-slate-100 group-hover:text-indigo-700 dark:group-hover:text-cyan-300">
                      {prev.title}
                    </div>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => onNavigate({ page: 'home' })}
                    className="group text-left rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4 hover:border-indigo-400 dark:hover:border-cyan-500 transition-colors"
                  >
                    <div className="flex items-center gap-1 text-xs text-ink-faint dark:text-slate-400">
                      <ChevronLeft className="w-3.5 h-3.5" />
                      <span>返回首页</span>
                    </div>
                    <div className="mt-1 text-sm font-semibold text-ink dark:text-slate-100">
                      AI Infra 6 层全景总览
                    </div>
                  </button>
                )}

                {next ? (
                  <button
                    type="button"
                    onClick={() => onNavigate({ page: 'lesson', lessonId: next.id })}
                    className="group text-right rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4 hover:border-indigo-400 dark:hover:border-cyan-500 transition-colors"
                  >
                    <div className="flex items-center justify-end gap-1 text-xs text-ink-faint dark:text-slate-400">
                      <span>下一课 · Lesson {next.number}</span>
                      <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
                    </div>
                    <div className="mt-1 text-sm font-semibold text-ink dark:text-slate-100 group-hover:text-indigo-700 dark:group-hover:text-cyan-300">
                      {next.title}
                    </div>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => onNavigate({ page: 'labs' })}
                    className="group text-right rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4 hover:border-teal-400 dark:hover:border-emerald-500 transition-colors"
                  >
                    <div className="flex items-center justify-end gap-1 text-xs text-teal-700 dark:text-emerald-400">
                      <span>全部课程已完成 · 前往实战</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </div>
                    <div className="mt-1 text-sm font-semibold text-ink dark:text-slate-100">
                      三档硬件实验与 RTX PRO 6000 压测手册
                    </div>
                  </button>
                )}
              </div>
            </footer>
          </article>

          {/* Right Sticky On-Page Table of Contents */}
          <aside className="hidden xl:block w-56 shrink-0 sticky top-20 max-h-[calc(100vh-6rem)] overflow-y-auto">
            <div className="flex items-center gap-1.5 text-[11px] font-mono font-semibold uppercase tracking-wider text-ink-faint dark:text-slate-400 mb-3">
              <ListTree className="w-3.5 h-3.5" />
              <span>本页导览</span>
            </div>
            <nav aria-label="本页目录" className="border-l border-paper-border dark:border-night-border">
              <ul className="space-y-1">
                {tocItems.map((item) => {
                  const active = activeTocId === item.id;
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        onClick={() => scrollToAnchor(item.id)}
                        className={`block w-full text-left border-l-2 -ml-[1px] py-1 text-xs transition-colors ${
                          item.level === 2 ? 'pl-5' : 'pl-3'
                        } ${
                          active
                            ? 'border-indigo-600 dark:border-cyan-400 font-semibold text-indigo-700 dark:text-cyan-300'
                            : 'border-transparent text-ink-muted dark:text-slate-400 hover:text-ink dark:hover:text-slate-200'
                        }`}
                      >
                        {item.label}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </nav>

            <div className="mt-6 rounded-xl border border-paper-border dark:border-night-border bg-paper-subtle/60 dark:bg-night-subtle/50 p-3 text-[11px] text-ink-muted dark:text-slate-400">
              <div className="flex items-center justify-between font-mono tabular-nums">
                <span>阅读进度</span>
                <span className="font-semibold text-ink dark:text-slate-200">
                  {Math.round(scrollPct)}%
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white dark:bg-night">
                <div
                  className="h-full rounded-full bg-indigo-600 dark:bg-cyan-400"
                  style={{ width: `${scrollPct}%` }}
                />
              </div>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
