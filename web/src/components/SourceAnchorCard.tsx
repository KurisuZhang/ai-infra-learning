import { useMemo, useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronUp,
  Clock,
  Code2,
  Compass,
  ExternalLink,
  FileText,
  PlayCircle,
  Scale,
  ScrollText,
  Star,
} from 'lucide-react';
import type { AnchorFormat, DifficultyLevel, LessonSourceAnchor } from '../types/curriculum';
import { getAuditItemById } from '../data/auditLoader';
import { MathText } from './MathText';

export interface SourceAnchorCardProps {
  anchors: LessonSourceAnchor[];
  onInspectAudit: (sourceId: string) => void;
}

interface ResolvedAnchor {
  anchor: LessonSourceAnchor;
  level: DifficultyLevel;
  format: AnchorFormat;
  qualityScore: number;
  isUserSource: boolean;
  resolvedUrl?: string;
  hasAuditEntry: boolean;
  verdictLabel?: string;
}

const LEVEL_META: Record<
  DifficultyLevel,
  {
    badge: string;
    title: string;
    subtitle: string;
    accentBorder: string;
    badgeClass: string;
  }
> = {
  L1: {
    badge: 'L1 · 入门直觉',
    title: '先建画面感（零前置）',
    subtitle: '图解与第一性原理短文，10–20 分钟先搞懂「为什么会有这个问题」',
    accentBorder: 'border-l-teal-600 dark:border-l-emerald-400',
    badgeClass:
      'bg-teal-50 dark:bg-emerald-950/60 text-teal-800 dark:text-emerald-300 border-teal-200 dark:border-emerald-800/60',
  },
  L2: {
    badge: 'L2 · 系统教材 / PDF 页码直达',
    title: '精读教材与精确章节',
    subtitle: '直达本地 PDF 对应页码或在线教材具体小节，按质量与你的原资料优先排序',
    accentBorder: 'border-l-indigo-600 dark:border-l-cyan-400',
    badgeClass:
      'bg-indigo-50 dark:bg-cyan-950/60 text-indigo-800 dark:text-cyan-300 border-indigo-200 dark:border-cyan-800/60',
  },
  L3: {
    badge: 'L3 · 单集视频与源码拆解',
    title: '看懂一讲硬核视频或关键源码',
    subtitle: '具体到单集课程视频、Notebook 或核心实现文件，不含泛泛首页链接',
    accentBorder: 'border-l-amber-500 dark:border-l-amber-400',
    badgeClass:
      'bg-amber-50 dark:bg-amber-950/60 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800/60',
  },
  L4: {
    badge: 'L4 · 原始论文（可选跳读）',
    title: '按需查阅原论文关键章节与图表',
    subtitle: '每篇均标明前置要求与跳读路径，入门与首轮精读阶段可直接跳过',
    accentBorder: 'border-l-violet-600 dark:border-l-violet-400',
    badgeClass:
      'bg-violet-50 dark:bg-violet-950/60 text-violet-800 dark:text-violet-300 border-violet-200 dark:border-violet-800/60',
  },
};

function inferFormat(anchor: LessonSourceAnchor, url?: string): AnchorFormat {
  if (anchor.format) return anchor.format;
  const u = (url ?? '').toLowerCase();
  if (u.includes('/local-pdfs/') || u.endsWith('.pdf') || u.includes('.pdf#')) return 'pdf';
  if (u.includes('youtube.com') || u.includes('youtu.be') || u.includes('bilibili.com')) {
    return 'video';
  }
  if (u.includes('arxiv.org')) return 'paper';
  if (u.includes('github.com')) return 'code';
  return 'article';
}

function inferLevel(anchor: LessonSourceAnchor, format: AnchorFormat): DifficultyLevel {
  if (anchor.level) return anchor.level;
  if (format === 'paper') return 'L4';
  if (format === 'video' || format === 'code') return 'L3';
  return 'L2';
}

function formatIcon(format: AnchorFormat) {
  switch (format) {
    case 'pdf':
      return <FileText className="w-3.5 h-3.5 shrink-0" />;
    case 'video':
      return <PlayCircle className="w-3.5 h-3.5 shrink-0" />;
    case 'code':
      return <Code2 className="w-3.5 h-3.5 shrink-0" />;
    case 'paper':
      return <ScrollText className="w-3.5 h-3.5 shrink-0" />;
    default:
      return <BookOpen className="w-3.5 h-3.5 shrink-0" />;
  }
}

function ctaLabel(format: AnchorFormat, pdfPage?: number): string {
  switch (format) {
    case 'pdf':
      return pdfPage ? `打开 PDF 第 ${pdfPage} 页` : '打开本地 PDF';
    case 'video':
      return '直达本讲视频';
    case 'code':
      return '打开对应代码';
    case 'paper':
      return '打开论文原文';
    default:
      return '直达对应章节';
  }
}

function ctaButtonClass(format: AnchorFormat): string {
  switch (format) {
    case 'pdf':
      return 'bg-indigo-700 hover:bg-indigo-800 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950';
    case 'video':
      return 'bg-amber-600 hover:bg-amber-700 dark:bg-amber-400 dark:hover:bg-amber-300 text-white dark:text-slate-950';
    case 'code':
      return 'bg-slate-800 hover:bg-slate-900 dark:bg-slate-200 dark:hover:bg-white text-white dark:text-slate-950';
    case 'paper':
      return 'border border-violet-300 dark:border-violet-700 bg-violet-50 dark:bg-violet-950/50 text-violet-800 dark:text-violet-200 hover:bg-violet-100 dark:hover:bg-violet-900/50';
    default:
      return 'bg-teal-700 hover:bg-teal-800 dark:bg-emerald-500 dark:hover:bg-emerald-400 text-white dark:text-slate-950';
  }
}

function isLocalRuntime(): boolean {
  if (typeof window === 'undefined') return true;
  const host = window.location.hostname;
  return host === 'localhost' || host === '127.0.0.1' || host === '::1';
}

const AI_INFRA_BOOK_REPO_URL = 'https://github.com/bojieli/ai-infra-book';

export function SourceAnchorCard({ anchors, onInspectAudit }: SourceAnchorCardProps) {
  const [papersExpanded, setPapersExpanded] = useState(false);

  const grouped = useMemo(() => {
    const resolved: ResolvedAnchor[] = anchors.map((anchor) => {
      const auditItem = getAuditItemById(anchor.sourceId);
      const resolvedUrl =
        anchor.url ??
        (auditItem?.urlOrPath.startsWith('http') ? auditItem.urlOrPath : undefined);
      const format = inferFormat(anchor, resolvedUrl);
      const level = inferLevel(anchor, format);
      const auditAvg = auditItem
        ? (auditItem.scores.freshness +
            auditItem.scores.engineeringDepth +
            auditItem.scores.theoryRigor +
            auditItem.scores.reproducibility) /
          4
        : 4.0;
      const qualityScore = anchor.qualityScore ?? Number(auditAvg.toFixed(1));
      const isUserSource =
        anchor.isUserSource ?? auditItem?.origin === 'user_provided';

      return {
        anchor,
        level,
        format,
        qualityScore,
        isUserSource,
        resolvedUrl,
        hasAuditEntry: Boolean(auditItem),
        verdictLabel: auditItem?.verdictLabel,
      };
    });

    const sortTier = (list: ResolvedAnchor[]) =>
      [...list].sort((a, b) => {
        if (b.qualityScore !== a.qualityScore) return b.qualityScore - a.qualityScore;
        if (a.isUserSource !== b.isUserSource) return a.isUserSource ? -1 : 1;
        return (a.anchor.estimatedMinutes ?? 999) - (b.anchor.estimatedMinutes ?? 999);
      });

    return {
      L1: sortTier(resolved.filter((r) => r.level === 'L1')),
      L2: sortTier(resolved.filter((r) => r.level === 'L2')),
      L3: sortTier(resolved.filter((r) => r.level === 'L3')),
      L4: sortTier(resolved.filter((r) => r.level === 'L4')),
    };
  }, [anchors]);

  if (!anchors.length) return null;

  const renderAnchorCard = (item: ResolvedAnchor, idx: number) => {
    const { anchor, format, qualityScore, isUserSource, resolvedUrl, hasAuditEntry } = item;
    const levelMeta = LEVEL_META[item.level];
    const isLocalPdf = Boolean(resolvedUrl && resolvedUrl.startsWith('/local-pdfs/'));
    const canOpenLocalPdf = isLocalPdf && isLocalRuntime();
    const isOnlineLocalPdf = isLocalPdf && !canOpenLocalPdf;

    return (
      <div
        key={`${anchor.sourceId}-${item.level}-${idx}`}
        className={`flex flex-col justify-between rounded-xl border border-paper-border dark:border-night-border border-l-4 ${levelMeta.accentBorder} bg-white dark:bg-night-elevated p-4 shadow-xs`}
      >
        <div>
          {/* Top badges row */}
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <span className="inline-flex items-center gap-1 font-semibold text-ink dark:text-slate-100">
              <span className="text-indigo-700 dark:text-cyan-400">{formatIcon(format)}</span>
              <span>{anchor.sourceTitle}</span>
            </span>

            {isUserSource && (
              <span className="inline-flex items-center gap-0.5 rounded-full border border-amber-300/80 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/50 px-2 py-0.5 text-[10px] font-semibold text-amber-800 dark:text-amber-300">
                ★ 你的原资料
              </span>
            )}

            <span className="ml-auto inline-flex items-center gap-1 rounded-md bg-paper-subtle dark:bg-night-subtle border border-paper-border/80 dark:border-night-border px-1.5 py-0.5 font-mono text-[10.5px] font-semibold text-ink dark:text-slate-200 tabular-nums">
              <Star className="w-2.5 h-2.5 fill-amber-400 text-amber-500" />
              <span>{qualityScore.toFixed(1)}/5</span>
            </span>

            {anchor.estimatedMinutes && (
              <span className="inline-flex items-center gap-0.5 font-mono text-[10.5px] text-ink-faint dark:text-slate-400 tabular-nums">
                <Clock className="w-3 h-3" />
                <span>约 {anchor.estimatedMinutes} 分钟</span>
              </span>
            )}
          </div>

          {/* Exact location */}
          <p className="mt-2 font-mono text-xs font-medium text-teal-700 dark:text-emerald-400 leading-snug">
            {anchor.location}
          </p>

          {/* Prerequisite callout (especially helpful for L3/L4) */}
          {anchor.prerequisite && (
            <p className="mt-2 rounded-lg bg-paper-subtle/75 dark:bg-night-subtle/70 border border-paper-border/70 dark:border-night-border/70 px-2.5 py-1.5 text-[11.5px] leading-relaxed text-ink-muted dark:text-slate-300">
              <span className="font-semibold text-ink dark:text-slate-100">前置要求：</span>
              <MathText text={anchor.prerequisite} />
            </p>
          )}

          {/* Read guide ("怎么读/看哪一段") */}
          {anchor.readGuide && (
            <p className="mt-2 text-xs leading-relaxed text-ink dark:text-slate-200">
              <span className="font-semibold text-indigo-700 dark:text-cyan-400">精读指引：</span>
              <MathText text={anchor.readGuide} />
            </p>
          )}

          {/* Concise note */}
          {anchor.note && (
            <p className="mt-1.5 text-xs leading-relaxed text-ink-muted dark:text-slate-400">
              <MathText text={anchor.note} />
            </p>
          )}
        </div>

        {/* Footer actions */}
        <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-paper-border/70 dark:border-night-border/70 pt-3">
          <div className="flex items-center gap-2.5">
            {hasAuditEntry && (
              <button
                type="button"
                onClick={() => onInspectAudit(anchor.sourceId)}
                className="inline-flex items-center gap-1 text-[11.5px] font-medium text-ink-muted dark:text-slate-400 hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
              >
                <Scale className="w-3 h-3" />
                <span>资料评分</span>
              </button>
            )}
            {canOpenLocalPdf && (
              <span className="text-[10.5px] text-ink-faint dark:text-slate-500">
                本地 PDF 直连
              </span>
            )}
          </div>

          {isOnlineLocalPdf ? (
            <div className="flex flex-wrap items-center justify-end gap-2">
              <span className="rounded-lg border border-paper-border dark:border-night-border bg-paper-subtle/80 dark:bg-night-subtle px-2.5 py-1 text-[11px] text-ink-muted dark:text-slate-400">
                {anchor.pdfPage
                  ? `仅本地运行可直跳第 ${anchor.pdfPage} 页（版权 PDF 不托管在线）`
                  : '仅本地运行可打开（版权 PDF 不托管在线）'}
              </span>
              {anchor.sourceId === 'ai-infra-book' && (
                <a
                  href={AI_INFRA_BOOK_REPO_URL}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 dark:border-cyan-800 bg-indigo-50/70 dark:bg-cyan-950/40 px-2.5 py-1 text-xs font-medium text-indigo-700 dark:text-cyan-300 hover:opacity-90 transition-opacity"
                >
                  <span>配套开源仓库</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
          ) : (
            resolvedUrl && (
              <a
                href={resolvedUrl}
                target="_blank"
                rel="noreferrer"
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${ctaButtonClass(format)}`}
              >
                <span>{ctaLabel(format, anchor.pdfPage)}</span>
                <ExternalLink className="w-3 h-3" />
              </a>
            )
          )}
        </div>
      </div>
    );
  };

  const mainLevels: ('L1' | 'L2' | 'L3')[] = ['L1', 'L2', 'L3'];

  return (
    <div className="space-y-6">
      {/* L1 -> L2 -> L3 progressive tiers */}
      {mainLevels.map((lvl) => {
        const list = grouped[lvl];
        if (!list.length) return null;
        const meta = LEVEL_META[lvl];

        return (
          <div key={lvl} className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${meta.badgeClass}`}
                >
                  {meta.badge}
                </span>
                <span className="text-sm font-semibold text-ink dark:text-slate-100">
                  {meta.title}
                </span>
              </div>
              <span className="text-[11.5px] text-ink-faint dark:text-slate-400">
                {meta.subtitle}
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              {list.map((item, idx) => renderAnchorCard(item, idx))}
            </div>
          </div>
        );
      })}

      {/* L4 Original Papers — collapsed by default with reading guide */}
      {grouped.L4.length > 0 && (
        <div className="rounded-2xl border border-paper-border dark:border-night-border bg-paper-subtle/50 dark:bg-night-subtle/40 overflow-hidden">
          <button
            type="button"
            onClick={() => setPapersExpanded((v) => !v)}
            aria-expanded={papersExpanded}
            className="w-full flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-left hover:bg-paper-subtle/90 dark:hover:bg-night-subtle/70 transition-colors"
          >
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${LEVEL_META.L4.badgeClass}`}
              >
                <Compass className="w-3 h-3" />
                <span>{LEVEL_META.L4.badge}</span>
              </span>
              <span className="text-xs sm:text-sm font-semibold text-ink dark:text-slate-100">
                {papersExpanded ? '收起' : '展开'}进阶原始论文（{grouped.L4.length}{' '}
                篇 · 附前置要求与跳读指南，入门阶段可跳过）
              </span>
            </div>
            <span className="inline-flex items-center gap-1 text-xs font-medium text-violet-700 dark:text-violet-300 shrink-0">
              <span>{papersExpanded ? '收起' : '按需展开'}</span>
              {papersExpanded ? (
                <ChevronUp className="w-4 h-4" />
              ) : (
                <ChevronDown className="w-4 h-4" />
              )}
            </span>
          </button>

          {papersExpanded && (
            <div className="border-t border-paper-border dark:border-night-border p-4 space-y-3">
              <p className="text-xs text-ink-muted dark:text-slate-400">
                以下论文仅建议在完成 L1–L3 或动手实验后按需查阅，优先按卡片内的「精读指引」跳读核心图表与公式，不必从第 1 页通读。
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                {grouped.L4.map((item, idx) => renderAnchorCard(item, idx))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
