import { BookOpen, ExternalLink, Scale } from 'lucide-react';
import type { LessonSourceAnchor } from '../types/curriculum';
import { getAuditItemById } from '../data/auditLoader';

export interface SourceAnchorCardProps {
  anchors: LessonSourceAnchor[];
  onInspectAudit: (sourceId: string) => void;
}

export function SourceAnchorCard({ anchors, onInspectAudit }: SourceAnchorCardProps) {
  if (!anchors.length) return null;

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
      {anchors.map((anchor, idx) => {
        const auditItem = getAuditItemById(anchor.sourceId);
        const externalUrl =
          anchor.url ??
          (auditItem?.urlOrPath.startsWith('http') ? auditItem.urlOrPath : undefined);

        return (
          <div
            key={`${anchor.sourceId}-${idx}`}
            className="flex flex-col justify-between rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-4 shadow-sm"
          >
            <div>
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-semibold text-indigo-700 dark:text-cyan-400">
                  <BookOpen className="w-3.5 h-3.5 shrink-0" />
                  <span>{anchor.sourceTitle}</span>
                </div>
                {auditItem && (
                  <span className="shrink-0 rounded-full bg-paper-subtle dark:bg-night-subtle border border-paper-border dark:border-night-border px-2 py-0.5 text-[10px] font-medium text-ink-muted dark:text-slate-300">
                    {auditItem.verdictLabel}
                  </span>
                )}
              </div>
              <p className="mt-1.5 font-mono text-[11.5px] text-teal-700 dark:text-emerald-400">
                {anchor.location}
              </p>
              <p className="mt-1.5 text-xs leading-relaxed text-ink-muted dark:text-slate-300">
                {anchor.note}
              </p>
            </div>

            <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-paper-border/70 dark:border-night-border/70 pt-2.5">
              {auditItem && (
                <button
                  type="button"
                  onClick={() => onInspectAudit(anchor.sourceId)}
                  className="inline-flex items-center gap-1 text-[11.5px] font-medium text-indigo-700 dark:text-cyan-400 hover:underline"
                >
                  <Scale className="w-3 h-3" />
                  <span>查看资料甄别评分</span>
                </button>
              )}
              {externalUrl && (
                <a
                  href={externalUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[11.5px] font-medium text-ink-muted dark:text-slate-400 hover:text-ink dark:hover:text-slate-200 ml-auto"
                >
                  <span>打开原文</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
