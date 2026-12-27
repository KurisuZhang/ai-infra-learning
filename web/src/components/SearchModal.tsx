import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Cpu,
  FlaskConical,
  Scale,
  Search,
  Sparkles,
  X,
} from 'lucide-react';
import { ALL_LESSONS, MODULES } from '../data';
import { NOTEBOOK_CATALOG } from '../data/notebookCatalog';
import { SOURCE_AUDIT_DATA } from '../data/auditLoader';
import { SIMULATOR_CATALOG } from '../simulators/registry';
import type { Route } from '../hooks/useRouter';

type SearchCategory = 'all' | 'lesson' | 'simulator' | 'lab' | 'source';

interface SearchEntry {
  id: string;
  category: Exclude<SearchCategory, 'all'>;
  title: string;
  subtitle: string;
  badge: string;
  keywords: string;
  route: Route;
}

export interface SearchModalProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (route: Route) => void;
}

export function SearchModal({ open, onClose, onNavigate }: SearchModalProps) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<SearchCategory>('all');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const index = useMemo<SearchEntry[]>(() => {
    const entries: SearchEntry[] = [];

    // Lessons & section concepts
    for (const mod of MODULES) {
      for (const lesson of mod.lessons) {
        entries.push({
          id: `lesson-${lesson.id}`,
          category: 'lesson',
          title: `${lesson.number} ${lesson.title}`,
          subtitle: lesson.subtitle,
          badge: `Mod ${mod.number} · ${lesson.difficulty}`,
          keywords: [
            lesson.title,
            lesson.subtitle,
            lesson.summary,
            ...lesson.tags,
            ...lesson.sections.map((s) => s.heading),
            mod.title,
          ]
            .join(' ')
            .toLowerCase(),
          route: { page: 'lesson', lessonId: lesson.id },
        });

        // Labs attached to lesson
        lesson.labs.forEach((lab, labIdx) => {
          entries.push({
            id: `lab-${lesson.id}-${labIdx}-${lab.filePath}`,
            category: 'lab',
            title: lab.title,
            subtitle: `${lab.notebookPath ?? lab.filePath} · ${lab.goal}`,
            badge:
              lab.runtimeTier === 'colab_ultra'
                ? 'Colab Ultra NB'
                : lab.runtimeTier === 'rtx_pro_6000'
                  ? 'RTX PRO 6000 NB'
                  : lab.tier === 'mac'
                    ? 'Mac Tier 1'
                    : lab.tier === 'colab'
                      ? 'Colab Tier 2'
                      : 'RTX PRO 6000',
            keywords: [
              lab.title,
              lab.filePath,
              lab.notebookPath ?? '',
              lab.command,
              lab.goal,
              lab.tier,
              lab.runtimeTier ?? '',
              ...(lab.keyHighlights ?? []),
              lab.ablationTip ?? '',
              lesson.title,
            ]
              .join(' ')
              .toLowerCase(),
            route: { page: 'lesson', lessonId: lesson.id, sectionId: 'stage-labs' },
          });
        });
      }
    }

    // 16 Canonical Explanatory Notebooks (Colab Ultra + RTX PRO 6000 Exclusive)
    for (const nb of NOTEBOOK_CATALOG) {
      entries.push({
        id: `notebook-${nb.id}`,
        category: 'lab',
        title: nb.title,
        subtitle: `${nb.notebookPath} · ${nb.defaultGpuProfile}`,
        badge: nb.runtimeTier === 'colab_ultra' ? 'Colab Ultra NB' : 'RTX PRO 6000 专属',
        keywords: [
          nb.title,
          nb.filename,
          nb.notebookPath,
          nb.filePath,
          nb.defaultGpuProfile,
          nb.defaultModel,
          nb.whyThisTier,
          nb.goal,
          ...(nb.keyHighlights ?? []),
          nb.ablationTip ?? '',
          'colab',
          'notebook',
          'ipynb',
        ]
          .join(' ')
          .toLowerCase(),
        route: {
          page: 'labs',
          tier: nb.runtimeTier === 'colab_ultra' ? 'colab' : 'gpu96',
        },
      });
    }

    // Simulators
    for (const sim of SIMULATOR_CATALOG) {
      entries.push({
        id: `sim-${sim.id}`,
        category: 'simulator',
        title: sim.title,
        subtitle: sim.tagline,
        badge: sim.track === 'inference' ? '推理模拟器' : '核心模拟器',
        keywords: [sim.title, sim.shortTitle, sim.tagline, sim.id, ...sim.highlights]
          .join(' ')
          .toLowerCase(),
        route: { page: 'playground', simId: sim.id },
      });
    }

    // Audited sources
    for (const item of SOURCE_AUDIT_DATA.items) {
      entries.push({
        id: `source-${item.id}`,
        category: 'source',
        title: item.title,
        subtitle: item.summary,
        badge: item.verdictLabel,
        keywords: [
          item.title,
          item.summary,
          item.verdictLabel,
          ...item.keepParts,
          ...item.modules,
        ]
          .join(' ')
          .toLowerCase(),
        route: { page: 'audit', highlightSourceId: item.id },
      });
    }

    return entries;
  }, []);

  const results = useMemo(() => {
    const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return index
      .filter((entry) => {
        if (category !== 'all' && entry.category !== category) return false;
        if (tokens.length === 0) return true;
        return tokens.every(
          (tok) =>
            entry.title.toLowerCase().includes(tok) ||
            entry.subtitle.toLowerCase().includes(tok) ||
            entry.keywords.includes(tok),
        );
      })
      .slice(0, 24);
  }, [index, query, category]);

  useEffect(() => {
    if (open) {
      setActiveIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    } else {
      setQuery('');
      setCategory('all');
    }
  }, [open]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query, category]);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveIdx((prev) => (results.length ? (prev + 1) % results.length : 0));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveIdx((prev) => (results.length ? (prev - 1 + results.length) % results.length : 0));
      } else if (e.key === 'Enter' && results[activeIdx]) {
        e.preventDefault();
        onNavigate(results[activeIdx].route);
        onClose();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [open, results, activeIdx, onNavigate, onClose]);

  if (!open) return null;

  const categoryIcon = (cat: SearchEntry['category']) => {
    switch (cat) {
      case 'lesson':
        return <BookOpen className="w-4 h-4 text-indigo-600 dark:text-indigo-400" />;
      case 'simulator':
        return <Cpu className="w-4 h-4 text-teal-600 dark:text-cyan-400" />;
      case 'lab':
        return <FlaskConical className="w-4 h-4 text-amber-600 dark:text-amber-400" />;
      case 'source':
        return <Scale className="w-4 h-4 text-violet-600 dark:text-violet-400" />;
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-slate-950/50 backdrop-blur-sm px-4 pt-[10vh]"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="全局搜索"
    >
      <div
        className="w-full max-w-2xl overflow-hidden rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Search Input */}
        <div className="flex items-center gap-3 border-b border-paper-border dark:border-night-border px-4 py-3.5">
          <Search className="w-4 h-4 text-ink-faint dark:text-slate-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索课程、概念（如 Roofline / MLA / Chunked Prefill / FP8 / GRPO）、模拟器或资料…"
            className="w-full bg-transparent text-sm text-ink dark:text-slate-100 placeholder:text-ink-faint dark:placeholder:text-slate-500 focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery('')}
              className="rounded p-1 text-ink-faint hover:text-ink dark:hover:text-slate-200"
              aria-label="清空搜索"
            >
              <X className="w-4 h-4" />
            </button>
          )}
          <kbd className="hidden sm:inline-block rounded border border-paper-border dark:border-night-border bg-paper-subtle dark:bg-night-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-faint dark:text-slate-400">
            ESC
          </kbd>
        </div>

        {/* Filter pills */}
        <div className="flex items-center gap-1.5 overflow-x-auto border-b border-paper-border/70 dark:border-night-border/70 bg-paper-subtle/50 dark:bg-night-subtle/50 px-4 py-2">
          {(
            [
              ['all', `全部 (${index.length})`],
              ['lesson', `课程 (${ALL_LESSONS.length})`],
              ['simulator', `模拟器 (${SIMULATOR_CATALOG.length})`],
              ['lab', `Notebook & Lab`],
              ['source', `资料甄别 (${SOURCE_AUDIT_DATA.items.length})`],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setCategory(key)}
              className={`shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                category === key
                  ? 'bg-indigo-600 dark:bg-cyan-500 text-white dark:text-slate-950'
                  : 'text-ink-muted dark:text-slate-400 hover:bg-white dark:hover:bg-night-elevated'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Results */}
        <div className="max-h-[55vh] overflow-y-auto p-2">
          {results.length === 0 ? (
            <div className="py-12 text-center text-sm text-ink-muted dark:text-slate-400">
              <Sparkles className="mx-auto mb-2 w-5 h-5 opacity-60" />
              <p>未找到与 “{query}” 匹配的内容，试试 “FP8”、“PagedAttention” 或 “Roofline”。</p>
            </div>
          ) : (
            <ul className="space-y-1">
              {results.map((item, idx) => {
                const active = idx === activeIdx;
                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      onMouseEnter={() => setActiveIdx(idx)}
                      onClick={() => {
                        onNavigate(item.route);
                        onClose();
                      }}
                      className={`w-full text-left flex items-start gap-3 rounded-xl px-3.5 py-2.5 transition-colors ${
                        active
                          ? 'bg-indigo-50/90 dark:bg-cyan-950/40'
                          : 'hover:bg-paper-subtle/70 dark:hover:bg-night-subtle/60'
                      }`}
                    >
                      <span className="mt-0.5 shrink-0">{categoryIcon(item.category)}</span>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="truncate text-sm font-medium text-ink dark:text-slate-100">
                            {item.title}
                          </span>
                          <span className="shrink-0 rounded bg-paper-subtle dark:bg-night-subtle border border-paper-border dark:border-night-border px-1.5 py-0.5 text-[10px] font-medium text-ink-muted dark:text-slate-300">
                            {item.badge}
                          </span>
                        </div>
                        <p className="mt-0.5 truncate text-xs text-ink-muted dark:text-slate-400">
                          {item.subtitle}
                        </p>
                      </div>
                      {active && (
                        <ArrowRight className="w-4 h-4 mt-1 shrink-0 text-indigo-600 dark:text-cyan-400" />
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Footer hints */}
        <div className="flex items-center justify-between border-t border-paper-border dark:border-night-border bg-paper-subtle/50 dark:bg-night-subtle/50 px-4 py-2 text-[11px] text-ink-faint dark:text-slate-400">
          <div className="flex items-center gap-3">
            <span>↑↓ 切换</span>
            <span>↵ 跳转</span>
            <span>ESC 关闭</span>
          </div>
          <span className="font-mono">AI Infra Atlas Index</span>
        </div>
      </div>
    </div>
  );
}
