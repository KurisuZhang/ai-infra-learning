import { useState } from 'react';
import { Highlight, themes, type Language } from 'prism-react-renderer';
import { Check, Copy, FileCode2 } from 'lucide-react';
import { MathText } from './MathText';

export interface CodeBlockProps {
  code: string;
  language?: string;
  filename?: string;
  caption?: string;
  isDark: boolean;
  compact?: boolean;
}

function normalizeLanguage(lang?: string): Language {
  const lower = (lang ?? 'python').toLowerCase();
  if (lower === 'sh' || lower === 'shell' || lower === 'zsh') return 'bash';
  if (lower === 'py') return 'python';
  if (lower === 'ts') return 'typescript';
  if (lower === 'js') return 'javascript';
  if (lower === 'cuda' || lower === 'cu') return 'cpp';
  return lower as Language;
}

export function CodeBlock({
  code,
  language = 'python',
  filename,
  caption,
  isDark,
  compact = false,
}: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored
    }
  };

  return (
    <figure className={compact ? 'my-3' : 'my-6'}>
      <div className="overflow-hidden rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-[#0D1320] shadow-sm">
        <div className="flex items-center justify-between gap-3 border-b border-paper-border dark:border-night-border bg-paper-subtle/75 dark:bg-night-subtle/80 px-4 py-2">
          <div className="flex items-center gap-2 min-w-0">
            <FileCode2 className="w-3.5 h-3.5 shrink-0 text-indigo-600 dark:text-cyan-400" />
            <span className="truncate font-mono text-xs font-medium text-ink dark:text-slate-200">
              {filename ?? `snippet.${language}`}
            </span>
            <span className="rounded bg-white/90 dark:bg-night-elevated border border-paper-border dark:border-night-border px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-faint dark:text-slate-400">
              {language}
            </span>
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-md border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-2.5 py-1 text-xs font-medium text-ink-muted dark:text-slate-300 hover:text-indigo-700 dark:hover:text-cyan-300 hover:border-indigo-300 dark:hover:border-cyan-500/50 transition-colors"
            aria-label="复制代码"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
                <span className="text-emerald-700 dark:text-emerald-300">已复制</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span>复制</span>
              </>
            )}
          </button>
        </div>

        <Highlight
          theme={isDark ? themes.nightOwl : themes.github}
          code={code.trimEnd()}
          language={normalizeLanguage(language)}
        >
          {({ className, style, tokens, getLineProps, getTokenProps }) => (
            <pre
              className={`${className} overflow-x-auto p-4 font-mono text-[12.5px] leading-[1.65]`}
              style={{
                ...style,
                backgroundColor: 'transparent',
                margin: 0,
              }}
            >
              {tokens.map((line, i) => (
                <div key={i} {...getLineProps({ line })} className="table-row">
                  {!compact && (
                    <span className="table-cell select-none pr-4 text-right text-[11px] text-ink-faint/60 dark:text-slate-600 tabular-nums">
                      {i + 1}
                    </span>
                  )}
                  <span className="table-cell">
                    {line.map((token, key) => (
                      <span key={key} {...getTokenProps({ token })} />
                    ))}
                  </span>
                </div>
              ))}
            </pre>
          )}
        </Highlight>
      </div>
      {caption && (
        <figcaption className="mt-2 px-1 text-xs text-ink-muted dark:text-slate-400">
          <MathText text={caption} />
        </figcaption>
      )}
    </figure>
  );
}
