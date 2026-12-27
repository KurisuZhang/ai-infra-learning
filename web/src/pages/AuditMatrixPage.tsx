import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileText,
  Filter,
  FlaskConical,
  LayoutGrid,
  Scale,
  Search,
  Sparkles,
  Star,
  Table2,
  XCircle,
} from 'lucide-react';
import { SOURCE_AUDIT_DATA, isLiveAuditDataset } from '../data/auditLoader';
import type {
  AuditVerdict,
  DifficultyLevel,
  SourceAuditItem,
  SourceOrigin,
} from '../types/curriculum';
import type { Route } from '../hooks/useRouter';
import { MODULES } from '../data';

export interface AuditMatrixPageProps {
  highlightSourceId?: string;
  onNavigate: (route: Route) => void;
}

type AuditTab = 'recommended' | 'matrix' | 'archived';
type SortKey =
  | 'difficulty_then_quality'
  | 'quality_desc'
  | 'freshness'
  | 'engineeringDepth'
  | 'theoryRigor'
  | 'reproducibility';

const DIFFICULTY_ORDER: Record<DifficultyLevel, number> = {
  L1: 1,
  L2: 2,
  L3: 3,
  L4: 4,
};

const DIFFICULTY_META: Record<
  DifficultyLevel,
  { label: string; shortLabel: string; badge: string }
> = {
  L1: {
    label: 'L1 · 入门直觉',
    shortLabel: 'L1 入门',
    badge:
      'bg-teal-50 dark:bg-emerald-950/60 text-teal-800 dark:text-emerald-300 border-teal-200 dark:border-emerald-800/60',
  },
  L2: {
    label: 'L2 · 系统教材 / PDF',
    shortLabel: 'L2 教材',
    badge:
      'bg-indigo-50 dark:bg-cyan-950/60 text-indigo-800 dark:text-cyan-300 border-indigo-200 dark:border-cyan-800/60',
  },
  L3: {
    label: 'L3 · 视频与源码实战',
    shortLabel: 'L3 视频/源码',
    badge:
      'bg-amber-50 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/60',
  },
  L4: {
    label: 'L4 · 前沿内核与论文',
    shortLabel: 'L4 进阶',
    badge:
      'bg-violet-50 dark:bg-violet-950/60 text-violet-800 dark:text-violet-300 border-violet-200 dark:border-violet-800/60',
  },
};

const VERDICT_META: Record<
  AuditVerdict,
  { label: string; badge: string; dot: string }
> = {
  keep_core: {
    label: '核心主干',
    badge:
      'bg-teal-50 dark:bg-emerald-950/60 text-teal-800 dark:text-emerald-300 border-teal-200 dark:border-emerald-800/60',
    dot: 'bg-teal-600 dark:bg-emerald-400',
  },
  recommended_addition: {
    label: '优质补充',
    badge:
      'bg-indigo-50 dark:bg-cyan-950/60 text-indigo-800 dark:text-cyan-300 border-indigo-200 dark:border-cyan-800/60',
    dot: 'bg-indigo-600 dark:bg-cyan-400',
  },
  selective: {
    label: '局部精读',
    badge:
      'bg-amber-50 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/60',
    dot: 'bg-amber-500 dark:bg-amber-400',
  },
  outdated_or_offtopic: {
    label: '已剔除 / 过时',
    badge:
      'bg-rose-50 dark:bg-rose-950/60 text-rose-800 dark:text-rose-300 border-rose-200 dark:border-rose-800/60',
    dot: 'bg-rose-600 dark:bg-rose-400',
  },
};

function avgScore(item: SourceAuditItem): number {
  const s = item.scores;
  return (s.freshness + s.engineeringDepth + s.theoryRigor + s.reproducibility) / 4;
}

/**
 * Uses explicit `item.difficultyLevel` from docs/source-audit.json when present,
 * with a deterministic fallback mapping so the 2D UI always renders cleanly.
 */
function resolveDifficulty(item: SourceAuditItem): DifficultyLevel {
  if (item.difficultyLevel) return item.difficultyLevel;
  const id = item.id.toLowerCase();
  if (id.includes('hands-on') || id.includes('llm-internals') || id.includes('ai-infra-guide')) {
    return 'L1';
  }
  if (
    id.includes('flash-attention-3-4') ||
    id.includes('flashinfer') ||
    id.includes('deepseek-open-infra') ||
    id.includes('verl')
  ) {
    return 'L4';
  }
  if (
    id.includes('hugging-infra') ||
    id.includes('cs336') ||
    id.includes('gpu-mode') ||
    id.includes('nano-vllm') ||
    id.includes('vllm-sglang')
  ) {
    return 'L3';
  }
  return 'L2';
}

const AI_INFRA_BOOK_REPO_URL = 'https://github.com/bojieli/ai-infra-book';

function isLocalRuntime(): boolean {
  if (typeof window === 'undefined') return true;
  const host = window.location.hostname;
  return host === 'localhost' || host === '127.0.0.1' || host === '::1';
}

function resolveDirectLink(item: SourceAuditItem): {
  href?: string;
  isLocalPdf: boolean;
  localOnlyBlocked: boolean;
  repoFallbackUrl?: string;
} {
  if (item.urlOrPath.startsWith('http')) {
    return { href: item.urlOrPath, isLocalPdf: false, localOnlyBlocked: false };
  }
  const local = isLocalRuntime();
  if (item.urlOrPath.includes('AI-Infra-Book.pdf')) {
    return local
      ? { href: '/local-pdfs/AI-Infra-Book.pdf#page=1', isLocalPdf: true, localOnlyBlocked: false }
      : {
          href: undefined,
          isLocalPdf: true,
          localOnlyBlocked: true,
          repoFallbackUrl: AI_INFRA_BOOK_REPO_URL,
        };
  }
  if (item.urlOrPath.includes('图解大模型')) {
    return local
      ? { href: '/local-pdfs/hands-on-llms.pdf#page=1', isLocalPdf: true, localOnlyBlocked: false }
      : { href: undefined, isLocalPdf: true, localOnlyBlocked: true };
  }
  return { href: undefined, isLocalPdf: false, localOnlyBlocked: false };
}

function ScoreBar({ label, value }: { label: string; value: number }) {
  const pct = Math.min(100, Math.max(0, (value / 5) * 100));
  const barColor =
    value >= 4.5
      ? 'bg-teal-600 dark:bg-emerald-400'
      : value >= 3.5
        ? 'bg-indigo-600 dark:bg-cyan-400'
        : value >= 2.5
          ? 'bg-amber-500 dark:bg-amber-400'
          : 'bg-rose-500 dark:bg-rose-400';

  return (
    <div>
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-ink-muted dark:text-slate-400">{label}</span>
        <span className="font-mono font-semibold text-ink dark:text-slate-200 tabular-nums">
          {value}/5
        </span>
      </div>
      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-paper-subtle dark:bg-night-subtle">
        <div className={`h-full rounded-full ${barColor}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

export function AuditMatrixPage({ highlightSourceId, onNavigate }: AuditMatrixPageProps) {
  const items = SOURCE_AUDIT_DATA.items;

  const curatedItems = useMemo(
    () => items.filter((i) => i.verdict !== 'outdated_or_offtopic'),
    [items],
  );
  const archivedItems = useMemo(
    () => items.filter((i) => i.verdict === 'outdated_or_offtopic'),
    [items],
  );

  const [activeTab, setActiveTab] = useState<AuditTab>(() => {
    if (highlightSourceId && archivedItems.some((a) => a.id === highlightSourceId)) {
      return 'archived';
    }
    return 'recommended';
  });
  const [difficultyFilter, setDifficultyFilter] = useState<'all' | DifficultyLevel>('all');
  const [originFilter, setOriginFilter] = useState<'all' | SourceOrigin>('all');
  const [moduleFilter, setModuleFilter] = useState<string>('all');
  const [search, setSearch] = useState('');
  const [sortKey, setSortKey] = useState<SortKey>('difficulty_then_quality');
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>(() => {
    const init: Record<string, boolean> = {};
    if (highlightSourceId) init[highlightSourceId] = true;
    return init;
  });

  useEffect(() => {
    if (highlightSourceId) {
      if (archivedItems.some((a) => a.id === highlightSourceId)) {
        setActiveTab('archived');
      } else {
        setActiveTab('recommended');
      }
      setExpandedIds((prev) => ({ ...prev, [highlightSourceId]: true }));
      window.setTimeout(() => {
        const el = document.getElementById(`audit-item-${highlightSourceId}`);
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 100);
    }
  }, [highlightSourceId, archivedItems]);

  const stats = useMemo(() => {
    const curatedUser = curatedItems.filter((i) => i.origin === 'user_provided').length;
    const curatedNew = curatedItems.filter((i) => i.origin === 'newly_discovered').length;
    return {
      total: items.length,
      curatedTotal: curatedItems.length,
      curatedUser,
      curatedNew,
      archivedCount: archivedItems.length,
    };
  }, [items, curatedItems, archivedItems]);

  const filteredCurated = useMemo(() => {
    const q = search.trim().toLowerCase();
    return curatedItems
      .filter((item) => {
        const diff = resolveDifficulty(item);
        if (difficultyFilter !== 'all' && diff !== difficultyFilter) return false;
        if (originFilter !== 'all' && item.origin !== originFilter) return false;
        if (moduleFilter !== 'all' && !item.modules.includes(moduleFilter)) return false;
        if (q) {
          const hay = [
            item.title,
            item.summary,
            item.verdictLabel,
            item.difficultyLabel ?? '',
            diff,
            item.urlOrPath,
            ...item.keepParts,
            ...item.dropOrCautionParts,
            ...item.bestForLabs,
          ]
            .join(' ')
            .toLowerCase();
          return hay.includes(q);
        }
        return true;
      })
      .sort((a, b) => {
        if (sortKey === 'difficulty_then_quality') {
          const da = DIFFICULTY_ORDER[resolveDifficulty(a)];
          const db = DIFFICULTY_ORDER[resolveDifficulty(b)];
          if (da !== db) return da - db;
          const qa = avgScore(a);
          const qb = avgScore(b);
          if (qb !== qa) return qb - qa;
          if (a.origin !== b.origin) return a.origin === 'user_provided' ? -1 : 1;
          return 0;
        }
        if (sortKey === 'quality_desc') {
          const diff = avgScore(b) - avgScore(a);
          if (diff !== 0) return diff;
          return DIFFICULTY_ORDER[resolveDifficulty(a)] - DIFFICULTY_ORDER[resolveDifficulty(b)];
        }
        return b.scores[sortKey] - a.scores[sortKey];
      });
  }, [curatedItems, difficultyFilter, originFilter, moduleFilter, search, sortKey]);

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const renderSourceCard = (item: SourceAuditItem, isArchived = false) => {
    const vMeta = VERDICT_META[item.verdict] ?? VERDICT_META.selective;
    const diffLevel = resolveDifficulty(item);
    const diffMeta = DIFFICULTY_META[diffLevel];
    const isHighlighted = highlightSourceId === item.id;
    const expanded = expandedIds[item.id] ?? (isHighlighted || isArchived);
    const link = resolveDirectLink(item);
    const isUser = item.origin === 'user_provided';

    return (
      <article
        key={item.id}
        id={`audit-item-${item.id}`}
        className={`rounded-2xl border bg-white dark:bg-night-elevated p-5 sm:p-6 shadow-sm transition-all ${
          isHighlighted
            ? 'border-indigo-500 dark:border-cyan-400 ring-2 ring-indigo-500/20 dark:ring-cyan-400/20'
            : isArchived
              ? 'border-rose-200/80 dark:border-rose-900/50'
              : 'border-paper-border dark:border-night-border'
        }`}
      >
        <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-5">
          {/* Left: Meta & Summary */}
          <div className="flex-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              {!isArchived && (
                <span
                  className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${diffMeta.badge}`}
                >
                  {item.difficultyLabel ?? diffMeta.label}
                </span>
              )}
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${vMeta.badge}`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${vMeta.dot}`} />
                {item.verdictLabel}
              </span>
              {isUser ? (
                <span className="rounded-full border border-amber-300/80 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/50 px-2 py-0.5 text-[10.5px] font-semibold text-amber-800 dark:text-amber-300">
                  ★ 你的原资料
                </span>
              ) : (
                <span className="rounded-md bg-paper-subtle dark:bg-night-subtle border border-paper-border dark:border-night-border px-2 py-0.5 text-[10.5px] font-medium text-ink-muted dark:text-slate-300">
                  2025–2026 补充
                </span>
              )}
              <span className="font-mono text-[11px] text-ink-faint dark:text-slate-400">
                {item.year}
              </span>
              <span className="ml-auto lg:ml-0 inline-flex items-center gap-1 font-mono text-xs font-bold text-indigo-700 dark:text-cyan-400 tabular-nums">
                <Star className="w-3 h-3 fill-amber-400 text-amber-500" />
                {avgScore(item).toFixed(2)} / 5.0
              </span>
            </div>

            <h3 className="mt-2.5 text-lg font-bold text-ink dark:text-white leading-snug">
              {item.title}
            </h3>

            <div className="mt-1.5 flex flex-wrap items-center gap-2.5 text-xs">
              {link.href ? (
                <a
                  href={link.href}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono text-indigo-700 dark:text-cyan-400 hover:underline break-all"
                >
                  {link.isLocalPdf && <FileText className="w-3.5 h-3.5 shrink-0" />}
                  <span>{link.isLocalPdf ? `打开本地 PDF（${item.urlOrPath}）` : item.urlOrPath}</span>
                  <ExternalLink className="w-3 h-3 shrink-0" />
                </a>
              ) : link.localOnlyBlocked ? (
                <>
                  <span className="inline-flex items-center gap-1 rounded-md border border-paper-border dark:border-night-border bg-paper-subtle/80 dark:bg-night-subtle px-2 py-0.5 text-[11px] text-ink-muted dark:text-slate-400">
                    <FileText className="w-3 h-3 shrink-0" />
                    <span>仅本地运行可打开（版权 PDF 不托管在线）</span>
                  </span>
                  {link.repoFallbackUrl && (
                    <a
                      href={link.repoFallbackUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 font-medium text-indigo-700 dark:text-cyan-400 hover:underline"
                    >
                      <span>配套开源仓库</span>
                      <ExternalLink className="w-3 h-3 shrink-0" />
                    </a>
                  )}
                </>
              ) : (
                <span className="inline-flex items-center gap-1 font-mono text-ink-faint dark:text-slate-400">
                  <FileText className="w-3 h-3" />
                  本地文件：{item.urlOrPath}
                </span>
              )}
            </div>

            <p className="mt-3 text-sm leading-relaxed text-ink-muted dark:text-slate-300">
              {item.summary}
            </p>

            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              {item.modules.map((m) => (
                <span
                  key={m}
                  className="rounded bg-paper-subtle dark:bg-night-subtle border border-paper-border dark:border-night-border px-2 py-0.5 font-mono text-[10.5px] font-medium text-ink-muted dark:text-slate-300"
                >
                  {m.toUpperCase()}
                </span>
              ))}
            </div>
          </div>

          {/* Right: 4-Dimension Score Bars */}
          <div className="lg:w-64 shrink-0 rounded-xl border border-paper-border/80 dark:border-night-border/80 bg-paper/55 dark:bg-night/55 p-3.5 space-y-2.5">
            <ScoreBar label="时效性 (Freshness)" value={item.scores.freshness} />
            <ScoreBar label="工程深度 (Engineering)" value={item.scores.engineeringDepth} />
            <ScoreBar label="理论严谨 (Theory)" value={item.scores.theoryRigor} />
            <ScoreBar label="可复现性 (Repro)" value={item.scores.reproducibility} />
          </div>
        </div>

        {/* Expandable Keep vs Drop Details */}
        <div className="mt-4 pt-3 border-t border-paper-border/70 dark:border-night-border/70">
          <button
            type="button"
            onClick={() => toggleExpand(item.id)}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-700 dark:text-cyan-400 hover:underline"
          >
            {expanded ? (
              <>
                <ChevronUp className="w-3.5 h-3.5" />
                <span>收起精读/避坑清单</span>
              </>
            ) : (
              <>
                <ChevronDown className="w-3.5 h-3.5" />
                <span>
                  展开阅读建议（{item.keepParts.length} 项精选保留 /{' '}
                  {item.dropOrCautionParts.length} 项跳过与注意）
                </span>
              </>
            )}
          </button>

          {expanded && (
            <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs leading-relaxed">
              <div className="rounded-xl border border-teal-200/80 dark:border-emerald-800/50 bg-teal-50/45 dark:bg-emerald-950/20 p-4">
                <div className="flex items-center gap-1.5 font-semibold text-teal-800 dark:text-emerald-300">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>保留 / 推荐章节 (Keep)</span>
                </div>
                <ul className="mt-2 space-y-1.5 list-disc list-inside text-ink-muted dark:text-slate-300">
                  {item.keepParts.map((kp, i) => (
                    <li key={i}>{kp}</li>
                  ))}
                </ul>
              </div>

              <div className="rounded-xl border border-rose-200/80 dark:border-rose-800/50 bg-rose-50/45 dark:bg-rose-950/20 p-4">
                <div className="flex items-center gap-1.5 font-semibold text-rose-800 dark:text-rose-300">
                  <XCircle className="w-4 h-4" />
                  <span>跳过 / 过时避坑说明 (Drop / Caution)</span>
                </div>
                <ul className="mt-2 space-y-1.5 list-disc list-inside text-ink-muted dark:text-slate-300">
                  {item.dropOrCautionParts.map((dp, i) => (
                    <li key={i}>{dp}</li>
                  ))}
                </ul>
              </div>

              {item.bestForLabs.length > 0 && (
                <div className="md:col-span-2 rounded-xl border border-paper-border dark:border-night-border bg-paper-subtle/60 dark:bg-night-subtle/50 px-4 py-3 flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1 font-semibold text-ink dark:text-slate-200">
                    <FlaskConical className="w-3.5 h-3.5 text-indigo-600 dark:text-cyan-400" />
                    配套实战：
                  </span>
                  {item.bestForLabs.map((lab, i) => (
                    <span
                      key={i}
                      className="rounded-md bg-white dark:bg-night-elevated border border-paper-border dark:border-night-border px-2 py-0.5 text-[11px] text-ink-muted dark:text-slate-300"
                    >
                      {lab}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </article>
    );
  };

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 py-10 space-y-10">
      {/* Header */}
      <header className="border-b border-paper-border dark:border-night-border pb-7">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-violet-50 dark:bg-violet-950/60 border border-violet-200 dark:border-violet-800/60 px-3 py-1 font-mono text-xs font-semibold text-violet-700 dark:text-violet-300">
            <Scale className="w-3.5 h-3.5" />
            <span>MODULE 06 · DIFFICULTY × QUALITY SOURCE AUDIT</span>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-3 py-1 font-mono text-[11px] text-ink-muted dark:text-slate-400">
            <span
              className={`h-2 w-2 rounded-full ${
                isLiveAuditDataset ? 'bg-emerald-500' : 'bg-amber-400'
              }`}
            />
            {isLiveAuditDataset
              ? `已加载 docs/source-audit.json (${SOURCE_AUDIT_DATA.generatedAt})`
              : '内置预览数据集'}
          </span>
        </div>

        <h1 className="mt-4 font-serif text-3xl sm:text-4xl font-bold tracking-tight text-ink dark:text-white">
          资料甄别与「质量 × 难易度」二维阅读索引
        </h1>
        <p className="mt-3 max-w-4xl text-sm sm:text-[15px] leading-[1.8] text-ink-muted dark:text-slate-300">
          默认只展示通过筛选的{' '}
          <strong className="font-semibold text-ink dark:text-slate-100">
            {stats.curatedTotal} 份高质量资料
          </strong>
          （保留你的 {stats.curatedUser} 份优质原资料 + 补充 {stats.curatedNew} 份 2025–2026
          一手资源），按 <strong className="font-semibold text-ink dark:text-slate-100">L1 入门直觉 → L2 系统教材 → L3 视频与源码 → L4 进阶参考</strong>{' '}
          由浅入深排序；{stats.archivedCount} 份重复或偏应用的资料已移入独立剔除档案，避免干扰日常学习。
        </p>

        {/* Compact KPI strip */}
        <div className="mt-6 grid grid-cols-2 md:grid-cols-4 gap-3.5">
          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">当前推荐学习池</div>
            <div className="mt-1 font-mono text-2xl font-bold text-teal-700 dark:text-emerald-400 tabular-nums">
              {stats.curatedTotal} 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              不含已剔除与偏应用资料
            </div>
          </div>

          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">保留你的原资料</div>
            <div className="mt-1 font-mono text-2xl font-bold text-amber-700 dark:text-amber-300 tabular-nums">
              {stats.curatedUser} / 8 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              含本地 PDF 页码直达与在线精读章节
            </div>
          </div>

          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">2025–2026 补充源</div>
            <div className="mt-1 font-mono text-2xl font-bold text-indigo-700 dark:text-cyan-400 tabular-nums">
              +{stats.curatedNew} 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              CS336 / Scaling Book / vLLM / SGLang / DeepSeek
            </div>
          </div>

          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">已剔除 / 归档</div>
            <div className="mt-1 font-mono text-2xl font-bold text-rose-700 dark:text-rose-400 tabular-nums">
              {stats.archivedCount} 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              重复旧链或偏 NLP 应用层，已移出主列表
            </div>
          </div>
        </div>
      </header>

      {/* Primary 3-Tab Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex flex-wrap rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-1 shadow-xs">
          <button
            type="button"
            onClick={() => setActiveTab('recommended')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'recommended'
                ? 'bg-indigo-700 dark:bg-cyan-500 text-white dark:text-slate-950'
                : 'text-ink-muted dark:text-slate-400 hover:text-ink dark:hover:text-slate-200'
            }`}
          >
            <LayoutGrid className="w-3.5 h-3.5" />
            <span>精选推荐（按难易梯度 × 质量 · {stats.curatedTotal}）</span>
          </button>

          <button
            type="button"
            onClick={() => setActiveTab('matrix')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'matrix'
                ? 'bg-indigo-700 dark:bg-cyan-500 text-white dark:text-slate-950'
                : 'text-ink-muted dark:text-slate-400 hover:text-ink dark:hover:text-slate-200'
            }`}
          >
            <Table2 className="w-3.5 h-3.5" />
            <span>二维矩阵总览（{stats.curatedTotal}）</span>
          </button>

          <button
            type="button"
            onClick={() => setActiveTab('archived')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'archived'
                ? 'bg-rose-600 dark:bg-rose-500 text-white'
                : 'text-ink-muted dark:text-slate-400 hover:text-ink dark:hover:text-slate-200'
            }`}
          >
            <Archive className="w-3.5 h-3.5" />
            <span>已剔除/过时档案（{stats.archivedCount}）</span>
          </button>
        </div>
      </div>

      {/* Filter & Sort Bar (for Recommended + Matrix views) */}
      {activeTab !== 'archived' && (
        <section className="rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4 sm:p-5 space-y-4 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="relative flex-1 min-w-[220px]">
              <Search className="w-4 h-4 text-ink-faint dark:text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="筛选资料名、关键词、保留章节或实验（如 Roofline / MLA / Triton / FP8）…"
                className="w-full rounded-xl border border-paper-border dark:border-night-border bg-paper/60 dark:bg-night/60 pl-9 pr-3 py-2 text-xs sm:text-sm text-ink dark:text-slate-100 placeholder:text-ink-faint focus:border-indigo-500 dark:focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <select
              value={sortKey}
              onChange={(e) => setSortKey(e.target.value as SortKey)}
              aria-label="排序方式"
              className="rounded-lg border border-paper-border dark:border-night-border bg-paper/60 dark:bg-night/60 px-3 py-2 text-xs font-medium text-ink dark:text-slate-200 focus:outline-none"
            >
              <option value="difficulty_then_quality">由浅入深（默认：L1→L4，同阶质量优先）</option>
              <option value="quality_desc">质量最高优先（综合均分降序）</option>
              <option value="freshness">按时效性排序</option>
              <option value="engineeringDepth">按工程深度排序</option>
              <option value="theoryRigor">按理论严谨性排序</option>
              <option value="reproducibility">按可复现性排序</option>
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-y-2.5 gap-x-5 text-xs">
            {/* Difficulty filter */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="inline-flex items-center gap-1 text-ink-faint dark:text-slate-400 font-medium mr-1">
                <Filter className="w-3 h-3" />
                难易度：
              </span>
              {(
                [
                  ['all', '全部梯度'],
                  ['L1', 'L1 入门'],
                  ['L2', 'L2 系统教材'],
                  ['L3', 'L3 视频与源码'],
                  ['L4', 'L4 进阶参考'],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => setDifficultyFilter(val)}
                  className={`rounded-full px-2.5 py-1 font-medium transition-colors ${
                    difficultyFilter === val
                      ? 'bg-indigo-700 dark:bg-cyan-500 text-white dark:text-slate-950'
                      : 'bg-paper-subtle dark:bg-night-subtle text-ink-muted dark:text-slate-300 hover:bg-paper-border/60 dark:hover:bg-night-border'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* Origin filter */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-ink-faint dark:text-slate-400 font-medium mr-1">来源：</span>
              {(
                [
                  ['all', `全部 (${stats.curatedTotal})`],
                  ['user_provided', `★ 你的原资料 (${stats.curatedUser})`],
                  ['newly_discovered', `2025–2026 补充 (${stats.curatedNew})`],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => setOriginFilter(val)}
                  className={`rounded-full px-2.5 py-1 font-medium transition-colors ${
                    originFilter === val
                      ? 'bg-ink dark:bg-slate-100 text-white dark:text-slate-950'
                      : 'bg-paper-subtle dark:bg-night-subtle text-ink-muted dark:text-slate-300 hover:bg-paper-border/60 dark:hover:bg-night-border'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* Module filter */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-ink-faint dark:text-slate-400 font-medium mr-1">模块：</span>
              {['all', 'mod1', 'mod2', 'mod3', 'mod4', 'mod5'].map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setModuleFilter(m)}
                  className={`rounded-md px-2 py-1 font-mono text-[11px] font-medium transition-colors ${
                    moduleFilter === m
                      ? 'bg-teal-700 dark:bg-emerald-500 text-white dark:text-slate-950'
                      : 'bg-paper-subtle dark:bg-night-subtle text-ink-muted dark:text-slate-300 hover:bg-paper-border/60 dark:hover:bg-night-border'
                  }`}
                >
                  {m === 'all' ? 'ALL' : m.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Main Content per Active Tab */}
      {activeTab === 'archived' ? (
        <section className="space-y-4">
          <div className="rounded-xl border border-rose-200/80 dark:border-rose-900/50 bg-rose-50/50 dark:bg-rose-950/20 px-5 py-3.5 text-xs leading-relaxed text-rose-900 dark:text-rose-200">
            以下 {archivedItems.length} 份资料已在课程主线中剔除或降级，仅在此存档供查阅原因。其中《图解大模型》仅在第 1/5 模块的 L1 入门环节按需引用其 Ch3/Ch12/附录 R1 页码，绝不作为 AI Infra 主教材。
          </div>
          {archivedItems.map((item) => renderSourceCard(item, true))}
        </section>
      ) : filteredCurated.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-paper-border dark:border-night-border py-14 text-center text-sm text-ink-muted dark:text-slate-400">
          没有符合当前筛选条件的资料，请清空搜索或切换筛选条件。
        </div>
      ) : activeTab === 'matrix' ? (
        <div className="overflow-x-auto rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated shadow-sm">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-paper-border dark:border-night-border bg-paper-subtle/75 dark:bg-night-subtle/75 text-ink dark:text-slate-200">
                <th className="px-4 py-3 font-semibold">资料名称</th>
                <th className="px-3 py-3 font-semibold">难易度</th>
                <th className="px-3 py-3 font-semibold">来源</th>
                <th className="px-2.5 py-3 font-semibold text-center">时效</th>
                <th className="px-2.5 py-3 font-semibold text-center">工程</th>
                <th className="px-2.5 py-3 font-semibold text-center">理论</th>
                <th className="px-2.5 py-3 font-semibold text-center">复现</th>
                <th className="px-3 py-3 font-semibold text-center">综合质量</th>
                <th className="px-4 py-3 font-semibold">直达</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-paper-border/70 dark:divide-night-border/70">
              {filteredCurated.map((item) => {
                const diff = resolveDifficulty(item);
                const dMeta = DIFFICULTY_META[diff];
                const link = resolveDirectLink(item);
                return (
                  <tr
                    key={item.id}
                    id={`audit-item-${item.id}`}
                    className={`hover:bg-paper-subtle/50 dark:hover:bg-night-subtle/40 transition-colors ${
                      highlightSourceId === item.id ? 'bg-indigo-50/70 dark:bg-cyan-950/30' : ''
                    }`}
                  >
                    <td className="px-4 py-3 max-w-xs">
                      <div className="font-semibold text-ink dark:text-slate-100">{item.title}</div>
                      <div className="mt-0.5 text-[11px] text-ink-faint dark:text-slate-400 line-clamp-1">
                        {item.summary}
                      </div>
                    </td>
                    <td className="px-3 py-3 whitespace-nowrap">
                      <span
                        className={`inline-flex rounded-full border px-2 py-0.5 font-mono text-[10.5px] font-semibold ${dMeta.badge}`}
                      >
                        {dMeta.shortLabel}
                      </span>
                    </td>
                    <td className="px-3 py-3 whitespace-nowrap">
                      {item.origin === 'user_provided' ? (
                        <span className="rounded-full bg-amber-50 dark:bg-amber-950/60 border border-amber-300/70 dark:border-amber-700/60 px-2 py-0.5 text-[10.5px] font-semibold text-amber-800 dark:text-amber-300">
                          ★ 原资料
                        </span>
                      ) : (
                        <span className="rounded bg-paper-subtle dark:bg-night-subtle px-2 py-0.5 text-[10.5px] text-ink-muted dark:text-slate-300">
                          补充 · {item.year}
                        </span>
                      )}
                    </td>
                    <td className="px-2.5 py-3 text-center font-mono tabular-nums">
                      {item.scores.freshness}
                    </td>
                    <td className="px-2.5 py-3 text-center font-mono tabular-nums">
                      {item.scores.engineeringDepth}
                    </td>
                    <td className="px-2.5 py-3 text-center font-mono tabular-nums">
                      {item.scores.theoryRigor}
                    </td>
                    <td className="px-2.5 py-3 text-center font-mono tabular-nums">
                      {item.scores.reproducibility}
                    </td>
                    <td className="px-3 py-3 text-center font-mono font-bold text-indigo-700 dark:text-cyan-400 tabular-nums">
                      {avgScore(item).toFixed(2)}
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap">
                      {link.href ? (
                        <a
                          href={link.href}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-medium text-indigo-700 dark:text-cyan-400 hover:underline"
                        >
                          <span>{link.isLocalPdf ? '打开 PDF' : '打开'}</span>
                          <ExternalLink className="w-3 h-3" />
                        </a>
                      ) : link.repoFallbackUrl ? (
                        <a
                          href={link.repoFallbackUrl}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-medium text-indigo-700 dark:text-cyan-400 hover:underline"
                        >
                          <span>开源仓库</span>
                          <ExternalLink className="w-3 h-3" />
                        </a>
                      ) : link.localOnlyBlocked ? (
                        <span className="text-[11px] text-ink-faint dark:text-slate-500">
                          仅本地 PDF
                        </span>
                      ) : (
                        <span className="text-ink-faint">—</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="space-y-4">
          {filteredCurated.map((item) => renderSourceCard(item, false))}
        </div>
      )}

      {/* Per-Module Recommendations & Outdated Traps */}
      <section className="pt-6 border-t border-paper-border dark:border-night-border space-y-5">
        <div>
          <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-cyan-400">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Per-Module Study Roadmap</span>
          </div>
          <h2 className="mt-1 font-serif text-2xl font-bold text-ink dark:text-white">
            分模块主干教材、精选实验与过时认知避坑
          </h2>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {SOURCE_AUDIT_DATA.topicRecommendations.map((rec) => {
            const matchedMod = MODULES.find((m) => m.id === rec.moduleId);
            const firstLesson = matchedMod?.lessons[0];
            return (
              <div
                key={rec.moduleId}
                className={`rounded-2xl border bg-white dark:bg-night-elevated p-5 shadow-sm flex flex-col justify-between ${
                  rec.moduleId === 'mod4'
                    ? 'border-amber-400/80 dark:border-amber-600/60 lg:col-span-2'
                    : 'border-paper-border dark:border-night-border'
                }`}
              >
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-base font-bold text-ink dark:text-white">
                      {rec.moduleTitle}
                    </h3>
                    {firstLesson && (
                      <button
                        type="button"
                        onClick={() => onNavigate({ page: 'lesson', lessonId: firstLesson.id })}
                        className="text-xs font-semibold text-indigo-700 dark:text-cyan-400 hover:underline"
                      >
                        进入该模块学习 →
                      </button>
                    )}
                  </div>

                  {/* Primary Sources */}
                  <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
                    <span className="text-ink-faint dark:text-slate-400 font-medium">主干参考：</span>
                    {rec.primarySources.map((srcId) => {
                      const src = items.find((i) => i.id === srcId);
                      return (
                        <button
                          key={srcId}
                          type="button"
                          onClick={() => {
                            setActiveTab('recommended');
                            setDifficultyFilter('all');
                            setOriginFilter('all');
                            setModuleFilter('all');
                            setExpandedIds((p) => ({ ...p, [srcId]: true }));
                            window.setTimeout(() => {
                              const el = document.getElementById(`audit-item-${srcId}`);
                              if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
                            }, 50);
                          }}
                          className="rounded-md bg-indigo-50 dark:bg-cyan-950/60 border border-indigo-200/70 dark:border-cyan-800/60 px-2 py-0.5 text-[11px] font-medium text-indigo-700 dark:text-cyan-300 hover:opacity-85"
                        >
                          {src ? src.title.split('(')[0].trim() : srcId}
                        </button>
                      );
                    })}
                  </div>

                  {/* Top Labs */}
                  <div className="mt-4 space-y-2">
                    <div className="text-xs font-semibold text-ink dark:text-slate-200">
                      推荐高价值实操实验
                    </div>
                    {rec.topLabs.map((lab, idx) => (
                      <div
                        key={idx}
                        className="rounded-xl border border-paper-border/80 dark:border-night-border/80 bg-paper/60 dark:bg-night/60 px-3.5 py-2.5 text-xs"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold text-ink dark:text-slate-100">
                            {lab.name}
                          </span>
                          <span className="rounded-full bg-paper-subtle dark:bg-night-subtle px-2 py-0.5 font-mono text-[10px] font-semibold text-teal-700 dark:text-emerald-400 uppercase">
                            {lab.tier}
                          </span>
                        </div>
                        <p className="mt-1 text-ink-muted dark:text-slate-400">{lab.note}</p>
                        {lab.url.startsWith('http') && (
                          <a
                            href={lab.url}
                            target="_blank"
                            rel="noreferrer"
                            className="mt-1 inline-flex items-center gap-1 font-mono text-[11px] text-indigo-700 dark:text-cyan-400 hover:underline"
                          >
                            <span>{lab.url}</span>
                            <ExternalLink className="w-3 h-3" />
                          </a>
                        )}
                      </div>
                    ))}
                  </div>

                  {/* Outdated Traps */}
                  <div className="mt-4 rounded-xl border border-amber-200/80 dark:border-amber-800/50 bg-amber-50/50 dark:bg-amber-950/20 p-3.5 text-xs">
                    <div className="flex items-center gap-1.5 font-semibold text-amber-800 dark:text-amber-300">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      <span>需要主动抛弃的过时直觉</span>
                    </div>
                    <ul className="mt-1.5 space-y-1 list-disc list-inside text-ink-muted dark:text-slate-300">
                      {rec.outdatedTraps.map((trap, i) => (
                        <li key={i}>{trap}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
