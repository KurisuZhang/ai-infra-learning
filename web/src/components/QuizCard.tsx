import { CheckCircle2, HelpCircle, RotateCcw, XCircle } from 'lucide-react';
import type { LessonQuizItem } from '../types/curriculum';
import { MathText } from './MathText';

export interface QuizCardProps {
  lessonId: string;
  items: LessonQuizItem[];
  savedAnswers: Record<number, number>;
  onSelectAnswer: (questionIdx: number, optionIdx: number) => void;
  onReset: () => void;
}

const OPTION_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F'];

export function QuizCard({
  items,
  savedAnswers,
  onSelectAnswer,
  onReset,
}: QuizCardProps) {
  const answeredCount = Object.keys(savedAnswers).length;
  const correctCount = items.reduce(
    (acc, q, idx) => (savedAnswers[idx] === q.answerIndex ? acc + 1 : acc),
    0,
  );

  return (
    <div className="space-y-5">
      {/* Header summary bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-paper-border dark:border-night-border bg-paper-subtle/65 dark:bg-night-subtle/60 px-4 py-3">
        <div className="flex items-center gap-2 text-xs sm:text-sm font-medium text-ink dark:text-slate-200">
          <HelpCircle className="w-4 h-4 text-indigo-600 dark:text-cyan-400" />
          <span>
            自测进度：
            <span className="font-mono tabular-nums font-semibold">
              {answeredCount}/{items.length}
            </span>
          </span>
          {answeredCount > 0 && (
            <span className="ml-2 rounded-full bg-emerald-100 dark:bg-emerald-950/60 border border-emerald-200 dark:border-emerald-800/60 px-2.5 py-0.5 text-xs font-semibold text-emerald-800 dark:text-emerald-300 tabular-nums">
              正确 {correctCount}/{answeredCount}
            </span>
          )}
        </div>
        {answeredCount > 0 && (
          <button
            type="button"
            onClick={onReset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-2.5 py-1 text-xs font-medium text-ink-muted dark:text-slate-300 hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>重新作答</span>
          </button>
        )}
      </div>

      {/* Question list */}
      {items.map((item, qIdx) => {
        const chosen = savedAnswers[qIdx];
        const hasAnswered = chosen !== undefined;
        const isCorrect = chosen === item.answerIndex;

        return (
          <div
            key={qIdx}
            className="rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-5 shadow-sm"
          >
            <div className="flex items-start gap-3">
              <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-indigo-50 dark:bg-cyan-950/60 font-mono text-xs font-semibold text-indigo-700 dark:text-cyan-300">
                Q{qIdx + 1}
              </span>
              <div className="text-[15px] font-medium leading-relaxed text-ink dark:text-slate-100">
                <MathText text={item.question} />
              </div>
            </div>

            <div className="mt-4 space-y-2.5">
              {item.options.map((opt, optIdx) => {
                const isSelected = chosen === optIdx;
                const isRightOption = optIdx === item.answerIndex;

                let stateClasses =
                  'border-paper-border dark:border-night-border bg-paper/50 dark:bg-night/40 hover:border-indigo-400/70 dark:hover:border-cyan-500/60 hover:bg-indigo-50/40 dark:hover:bg-cyan-950/20';

                if (hasAnswered) {
                  if (isRightOption) {
                    stateClasses =
                      'border-emerald-400 dark:border-emerald-600 bg-emerald-50/80 dark:bg-emerald-950/35 text-emerald-950 dark:text-emerald-100';
                  } else if (isSelected && !isRightOption) {
                    stateClasses =
                      'border-rose-400 dark:border-rose-600 bg-rose-50/80 dark:bg-rose-950/35 text-rose-950 dark:text-rose-100';
                  } else {
                    stateClasses =
                      'border-paper-border/60 dark:border-night-border/60 bg-transparent opacity-65';
                  }
                }

                return (
                  <button
                    key={optIdx}
                    type="button"
                    onClick={() => onSelectAnswer(qIdx, optIdx)}
                    className={`w-full text-left flex items-start gap-3 rounded-xl border px-3.5 py-3 text-sm transition-all ${stateClasses}`}
                  >
                    <span
                      className={`mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded font-mono text-xs font-semibold ${
                        hasAnswered && isRightOption
                          ? 'bg-emerald-600 text-white'
                          : hasAnswered && isSelected && !isRightOption
                            ? 'bg-rose-600 text-white'
                            : 'bg-paper-subtle dark:bg-night-subtle text-ink-muted dark:text-slate-300'
                      }`}
                    >
                      {OPTION_LETTERS[optIdx] ?? optIdx + 1}
                    </span>
                    <span className="flex-1 leading-relaxed text-ink dark:text-slate-200">
                      <MathText text={opt} />
                    </span>
                    {hasAnswered && isRightOption && (
                      <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
                    )}
                    {hasAnswered && isSelected && !isRightOption && (
                      <XCircle className="w-4 h-4 mt-0.5 shrink-0 text-rose-600 dark:text-rose-400" />
                    )}
                  </button>
                );
              })}
            </div>

            {hasAnswered && (
              <div
                className={`mt-4 rounded-xl border px-4 py-3 text-xs sm:text-[13px] leading-relaxed ${
                  isCorrect
                    ? 'border-emerald-200 dark:border-emerald-800/60 bg-emerald-50/70 dark:bg-emerald-950/25 text-emerald-950 dark:text-emerald-100'
                    : 'border-amber-200 dark:border-amber-800/60 bg-amber-50/70 dark:bg-amber-950/25 text-amber-950 dark:text-amber-100'
                }`}
              >
                <span className="font-semibold">
                  {isCorrect ? '回答正确 · 深度解析：' : '解析与纠偏：'}
                </span>
                <MathText text={item.explanation} />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
