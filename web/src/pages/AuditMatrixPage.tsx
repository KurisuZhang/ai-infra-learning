import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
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
  Table2,
  XCircle,
} from 'lucide-react';
import { SOURCE_AUDIT_DATA, isLiveAuditDataset } from '../data/auditLoader';
import type { AuditVerdict, SourceAuditItem, SourceOrigin } from '../types/curriculum';
import type { Route } from '../hooks/useRouter';
import { MODULES } from '../data';

export interface AuditMatrixPageProps {
  highlightSourceId?: string;
  onNavigate: (route: Route) => void;
}

type SortKey = 'average' | 'freshness' | 'engineeringDepth' | 'theoryRigor' | 'reproducibility';

const VERDICT_META: Record<
  AuditVerdict,
  { label: string; badge: string; dot: string }
> = {
  keep_core: {
    label: '精选主干',
    badge:
      'bg-teal-50 dark:bg-emerald-950/60 text-teal-800 dark:text-emerald-300 border-teal-200 dark:border-emerald-800/60',
    dot: 'bg-teal-600 dark:bg-emerald-400',
  },
  recommended_addition: {
    label: '重磅补充',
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
    label: '过时/偏应用剔除',
    badge:
      'bg-rose-50 dark:bg-rose-950/60 text-rose-800 dark:text-rose-300 border-rose-200 dark:border-rose-800/60',
    dot: 'bg-rose-600 dark:bg-rose-400',
  },
};

function avgScore(item: SourceAuditItem): number {
  const s = item.scores;
  return (s.freshness + s.engineeringDepth + s.theoryRigor + s.reproducibility) / 4;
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
  const [originFilter, setOriginFilter] = useState<'all' | SourceOrigin>('all');
  const [verdictFilter, setVerdictFilter] = useState<'all' | AuditVerdict>('all');
  const [moduleFilter, setModuleFilter] = useState<string>('all');
  const [search, setSearch] = useState('');
  const [sortKey, setSortKey] = useState<SortKey>('average');
  const [viewMode, setViewMode] = useState<'cards' | 'table'>('cards');
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>(() => {
    const init: Record<string, boolean> = {};
    if (highlightSourceId) init[highlightSourceId] = true;
    return init;
  });

  useEffect(() => {
    if (highlightSourceId) {
      setExpandedIds((prev) => ({ ...prev, [highlightSourceId]: true }));
      window.setTimeout(() => {
        const el = document.getElementById(`audit-item-${highlightSourceId}`);
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 100);
    }
  }, [highlightSourceId]);

  const items = SOURCE_AUDIT_DATA.items;

  const stats = useMemo(() => {
    const userCount = items.filter((i) => i.origin === 'user_provided').length;
    const newCount = items.filter((i) => i.origin === 'newly_discovered').length;
    const coreAndNew = items.filter(
      (i) => i.verdict === 'keep_core' || i.verdict === 'recommended_addition',
    ).length;
    const cautionOrDrop = items.filter((i) => i.verdict === 'outdated_or_offtopic').length;
    return { total: items.length, userCount, newCount, coreAndNew, cautionOrDrop };
  }, [items]);

  const filteredItems = useMemo(() => {
    const q = search.trim().toLowerCase();
    return items
      .filter((item) => {
        if (originFilter !== 'all' && item.origin !== originFilter) return false;
        if (verdictFilter !== 'all' && item.verdict !== verdictFilter) return false;
        if (moduleFilter !== 'all' && !item.modules.includes(moduleFilter)) return false;
        if (q) {
          const hay = [
            item.title,
            item.summary,
            item.verdictLabel,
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
        if (sortKey === 'average') return avgScore(b) - avgScore(a);
        return b.scores[sortKey] - a.scores[sortKey];
      });
  }, [items, originFilter, verdictFilter, moduleFilter, search, sortKey]);

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 py-10 space-y-10">
      {/* Header */}
      <header className="border-b border-paper-border dark:border-night-border pb-7">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-violet-50 dark:bg-violet-950/60 border border-violet-200 dark:border-violet-800/60 px-3 py-1 font-mono text-xs font-semibold text-violet-700 dark:text-violet-300">
            <Scale className="w-3.5 h-3.5" />
            <span>MODULE 06 · AI INFRA SOURCE AUDIT MATRIX</span>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-3 py-1 font-mono text-[11px] text-ink-muted dark:text-slate-400">
            <span
              className={`h-2 w-2 rounded-full ${
                isLiveAuditDataset ? 'bg-emerald-500' : 'bg-amber-400'
              }`}
            />
            {isLiveAuditDataset
              ? `已实时载入 docs/source-audit.json (${SOURCE_AUDIT_DATA.generatedAt})`
              : '预览数据集 · 等待 docs/source-audit.json 同步'}
          </span>
        </div>

        <h1 className="mt-4 font-serif text-3xl sm:text-4xl font-bold tracking-tight text-ink dark:text-white">
          权威资料甄别、去重与 2025–2026 前沿补充矩阵
        </h1>
        <p className="mt-3 max-w-4xl text-sm sm:text-[15px] leading-[1.8] text-ink-muted dark:text-slate-300">
          {SOURCE_AUDIT_DATA.methodology}
        </p>

        {/* KPI Cards */}
        <div className="mt-6 grid grid-cols-2 md:grid-cols-4 gap-3.5">
          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">用户提供原始资料</div>
            <div className="mt-1 font-mono text-2xl font-bold text-ink dark:text-white tabular-nums">
              {stats.userCount} 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              含 2 本本地 PDF 与 6 份在线开源书/库
            </div>
          </div>

          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">2025–2026 主动检索补充</div>
            <div className="mt-1 font-mono text-2xl font-bold text-indigo-700 dark:text-cyan-400 tabular-nums">
              +{stats.newCount} 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              补齐 CS336 / vLLM / SGLang / DeepSeek 一手源
            </div>
          </div>

          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">精选主干 + 重磅补充</div>
            <div className="mt-1 font-mono text-2xl font-bold text-teal-700 dark:text-emerald-400 tabular-nums">
              {stats.coreAndNew} 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              构成核心主线与高保真实验底座
            </div>
          </div>

          <div className="rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4">
            <div className="text-xs text-ink-faint dark:text-slate-400">剔除 / 偏应用警告</div>
            <div className="mt-1 font-mono text-2xl font-bold text-rose-700 dark:text-rose-400 tabular-nums">
              {stats.cautionOrDrop} 份
            </div>
            <div className="mt-0.5 text-[11px] text-ink-muted dark:text-slate-400">
              明确标出过时章节与避坑点，省下数十小时
            </div>
          </div>
        </div>
      </header>

      {/* Filter & Controls Toolbar */}
      <section className="rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4 sm:p-5 space-y-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Search box */}
          <div className="relative flex-1 min-w-[220px]">
            <Search className="w-4 h-4 text-ink-faint dark:text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="筛选书名、关键词、保留章节或避坑点（如 MLA / FP8 / CS336）…"
              className="w-full rounded-xl border border-paper-border dark:border-night-border bg-paper/60 dark:bg-night/60 pl-9 pr-3 py-2 text-xs sm:text-sm text-ink dark:text-slate-100 placeholder:text-ink-faint focus:border-indigo-500 dark:focus:border-cyan-400 focus:outline-none"
            />
          </div>

          {/* Sort & View mode */}
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={sortKey}
              onChange={(e) => setSortKey(e.target.value as SortKey)}
              aria-label="排序维度"
              className="rounded-lg border border-paper-border dark:border-night-border bg-paper/60 dark:bg-night/60 px-2.5 py-2 text-xs text-ink dark:text-slate-200 focus:outline-none"
            >
              <option value="average">按综合均分排序</option>
              <option value="freshness">按时效性排序</option>
              <option value="engineeringDepth">按工程深度排序</option>
              <option value="theoryRigor">按理论严谨性排序</option>
              <option value="reproducibility">按可复现性排序</option>
            </select>

            <div className="inline-flex rounded-lg border border-paper-border dark:border-night-border p-0.5 bg-paper-subtle dark:bg-night-subtle">
              <button
                type="button"
                onClick={() => setViewMode('cards')}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium ${
                  viewMode === 'cards'
                    ? 'bg-white dark:bg-night-elevated text-ink dark:text-white shadow-xs'
                    : 'text-ink-muted dark:text-slate-400'
                }`}
              >
                <LayoutGrid className="w-3.5 h-3.5" />
                <span>卡片</span>
              </button>
              <button
                type="button"
                onClick={() => setViewMode('table')}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium ${
                  viewMode === 'table'
                    ? 'bg-white dark:bg-night-elevated text-ink dark:text-white shadow-xs'
                    : 'text-ink-muted dark:text-slate-400'
                }`}
              >
                <Table2 className="w-3.5 h-3.5" />
                <span>矩阵表</span>
              </button>
            </div>
          </div>
        </div>

        {/* Multi-row filter pills */}
        <div className="flex flex-wrap items-center gap-y-2.5 gap-x-4 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 text-ink-faint dark:text-slate-400 font-medium mr-1">
              <Filter className="w-3 h-3" />
              来源：
            </span>
            {(
              [
                ['all', `全部 (${stats.total})`],
                ['user_provided', `用户原始 (${stats.userCount})`],
                ['newly_discovered', `2025–2026 新增 (${stats.newCount})`],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setOriginFilter(val)}
                className={`rounded-full px-2.5 py-1 font-medium transition-colors ${
                  originFilter === val
                    ? 'bg-indigo-700 dark:bg-cyan-500 text-white dark:text-slate-950'
                    : 'bg-paper-subtle dark:bg-night-subtle text-ink-muted dark:text-slate-300 hover:bg-paper-border/60 dark:hover:bg-night-border'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-ink-faint dark:text-slate-400 font-medium mr-1">结论：</span>
            {(
              [
                ['all', '全部'],
                ['keep_core', '精选主干'],
                ['recommended_addition', '重磅补充'],
                ['selective', '局部精读'],
                ['outdated_or_offtopic', '过时/偏应用'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setVerdictFilter(val)}
                className={`rounded-full px-2.5 py-1 font-medium transition-colors ${
                  verdictFilter === val
                    ? 'bg-ink dark:bg-slate-100 text-white dark:text-slate-950'
                    : 'bg-paper-subtle dark:bg-night-subtle text-ink-muted dark:text-slate-300 hover:bg-paper-border/60 dark:hover:bg-night-border'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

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

      {/* Main Audit Display: Cards or Compact Matrix Table */}
      {filteredItems.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-paper-border dark:border-night-border py-14 text-center text-sm text-ink-muted dark:text-slate-400">
          没有符合当前筛选条件的资料，请清空搜索或切换筛选条件。
        </div>
      ) : viewMode === 'table' ? (
        <div className="overflow-x-auto rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated shadow-sm">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-paper-border dark:border-night-border bg-paper-subtle/75 dark:bg-night-subtle/75 text-ink dark:text-slate-200">
                <th className="px-4 py-3 font-semibold">资料名称与年份</th>
                <th className="px-3 py-3 font-semibold">来源</th>
                <th className="px-3 py-3 font-semibold">甄别结论</th>
                <th className="px-3 py-3 font-semibold text-center">时效</th>
                <th className="px-3 py-3 font-semibold text-center">工程</th>
                <th className="px-3 py-3 font-semibold text-center">理论</th>
                <th className="px-3 py-3 font-semibold text-center">复现</th>
                <th className="px-3 py-3 font-semibold text-center">均分</th>
                <th className="px-4 py-3 font-semibold">覆盖模块</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-paper-border/70 dark:divide-night-border/70">
              {filteredItems.map((item) => {
                const vMeta = VERDICT_META[item.verdict] ?? VERDICT_META.selective;
                return (
                  <tr
                    key={item.id}
                    id={`audit-item-${item.id}`}
                    className={`hover:bg-paper-subtle/50 dark:hover:bg-night-subtle/40 transition-colors ${
                      highlightSourceId === item.id
                        ? 'bg-indigo-50/70 dark:bg-cyan-950/30'
                        : ''
                    }`}
                  >
                    <td className="px-4 py-3 max-w-xs">
                      <div className="font-semibold text-ink dark:text-slate-100">{item.title}</div>
                      <div className="mt-0.5 text-[11px] text-ink-faint dark:text-slate-400 line-clamp-2">
                        {item.summary}
                      </div>
                    </td>
                    <td className="px-3 py-3 whitespace-nowrap">
                      <span className="rounded bg-paper-subtle dark:bg-night-subtle px-2 py-0.5 text-[10.5px] text-ink-muted dark:text-slate-300">
                        {item.origin === 'user_provided' ? '用户提供' : '重磅新增'} · {item.year}
                      </span>
                    </td>
                    <td className="px-3 py-3 whitespace-nowrap">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold ${vMeta.badge}`}
                      >
                        <span className={`h-1.5 w-1.5 rounded-full ${vMeta.dot}`} />
                        {item.verdictLabel}
                      </span>
                    </td>
                    <td className="px-3 py-3 text-center font-mono tabular-nums">
                      {item.scores.freshness}
                    </td>
                    <td className="px-3 py-3 text-center font-mono tabular-nums">
                      {item.scores.engineeringDepth}
                    </td>
                    <td className="px-3 py-3 text-center font-mono tabular-nums">
                      {item.scores.theoryRigor}
                    </td>
                    <td className="px-3 py-3 text-center font-mono tabular-nums">
                      {item.scores.reproducibility}
                    </td>
                    <td className="px-3 py-3 text-center font-mono font-bold text-indigo-700 dark:text-cyan-400 tabular-nums">
                      {avgScore(item).toFixed(2)}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-1">
                        {item.modules.map((m) => (
                          <span
                            key={m}
                            className="rounded bg-paper-subtle dark:bg-night-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-muted dark:text-slate-300"
                          >
                            {m}
                          </span>
                        ))}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="space-y-4">
          {filteredItems.map((item) => {
            const vMeta = VERDICT_META[item.verdict] ?? VERDICT_META.selective;
            const isHighlighted = highlightSourceId === item.id;
            const expanded = expandedIds[item.id] ?? isHighlighted;
            const isUrl = item.urlOrPath.startsWith('http');

            return (
              <article
                key={item.id}
                id={`audit-item-${item.id}`}
                className={`rounded-2xl border bg-white dark:bg-night-elevated p-5 sm:p-6 shadow-sm transition-all ${
                  isHighlighted
                    ? 'border-indigo-500 dark:border-cyan-400 ring-2 ring-indigo-500/20 dark:ring-cyan-400/20'
                    : 'border-paper-border dark:border-night-border'
                }`}
              >
                <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-5">
                  {/* Left: Meta & Summary */}
                  <div className="flex-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${vMeta.badge}`}
                      >
                        <span className={`h-1.5 w-1.5 rounded-full ${vMeta.dot}`} />
                        {item.verdictLabel}
                      </span>
                      <span className="rounded-md bg-paper-subtle dark:bg-night-subtle border border-paper-border dark:border-night-border px-2 py-0.5 text-[11px] font-medium text-ink-muted dark:text-slate-300">
                        {item.origin === 'user_provided' ? '用户提供原始资料' : '2025–2026 前沿补充'}
                      </span>
                      <span className="font-mono text-[11px] text-ink-faint dark:text-slate-400">
                        {item.year}
                      </span>
                      <span className="ml-auto lg:ml-0 font-mono text-xs font-bold text-indigo-700 dark:text-cyan-400 tabular-nums">
                        均分 {avgScore(item).toFixed(2)} / 5.0
                      </span>
                    </div>

                    <h3 className="mt-2.5 text-lg font-bold text-ink dark:text-white leading-snug">
                      {item.title}
                    </h3>

                    <div className="mt-1 flex flex-wrap items-center gap-3 text-xs">
                      {isUrl ? (
                        <a
                          href={item.urlOrPath}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-mono text-indigo-700 dark:text-cyan-400 hover:underline break-all"
                        >
                          <span>{item.urlOrPath}</span>
                          <ExternalLink className="w-3 h-3 shrink-0" />
                        </a>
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
                        <span>收起精读/剔除清单</span>
                      </>
                    ) : (
                      <>
                        <ChevronDown className="w-3.5 h-3.5" />
                        <span>
                          展开精确阅读建议（{item.keepParts.length} 项精选保留 /{' '}
                          {item.dropOrCautionParts.length} 项剔除与注意）
                        </span>
                      </>
                    )}
                  </button>

                  {expanded && (
                    <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs leading-relaxed">
                      <div className="rounded-xl border border-teal-200/80 dark:border-emerald-800/50 bg-teal-50/45 dark:bg-emerald-950/20 p-4">
                        <div className="flex items-center gap-1.5 font-semibold text-teal-800 dark:text-emerald-300">
                          <CheckCircle2 className="w-4 h-4" />
                          <span>精选保留 / 必读部分 (Keep)</span>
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
                          <span>跳过 / 过时避坑提示 (Drop / Caution)</span>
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
                            最适合配套实战：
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
          })}
        </div>
      )}

      {/* Per-Module Recommendations & Outdated Traps */}
      <section className="pt-6 border-t border-paper-border dark:border-night-border space-y-5">
        <div>
          <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-cyan-400">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Per-Module Curated Blueprint</span>
          </div>
          <h2 className="mt-1 font-serif text-2xl font-bold text-ink dark:text-white">
            分模块最佳主干教材、精选实验与过时认知陷阱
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
                            setOriginFilter('all');
                            setVerdictFilter('all');
                            setModuleFilter('all');
                            setExpandedIds((p) => ({ ...p, [srcId]: true }));
                            const el = document.getElementById(`audit-item-${srcId}`);
                            if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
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
                      <span>需要主动抛弃的过时认知陷阱</span>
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
