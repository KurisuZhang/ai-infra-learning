import React, { useMemo } from 'react';
import katex from 'katex';

interface Segment {
  type: 'text' | 'inline-math' | 'block-math';
  value: string;
}

/**
 * Safely tokenizes mixed Chinese/English technical prose with inline `$...$`
 * and display `$$...$$` LaTeX expressions without ever crashing on literal `$`
 * (e.g. `$100`, `$PATH`, `$HOME`, or unbalanced `$`).
 */
function tokenizeMath(input: string): Segment[] {
  const segments: Segment[] = [];
  let i = 0;
  let buffer = '';
  const n = input.length;

  const flushText = () => {
    if (buffer) {
      segments.push({ type: 'text', value: buffer });
      buffer = '';
    }
  };

  while (i < n) {
    // Escaped dollar sign \$
    if (input[i] === '\\' && input[i + 1] === '$') {
      buffer += '$';
      i += 2;
      continue;
    }

    // Display math $$...$$
    if (input[i] === '$' && input[i + 1] === '$') {
      const end = input.indexOf('$$', i + 2);
      if (end !== -1 && end > i + 2) {
        flushText();
        segments.push({ type: 'block-math', value: input.slice(i + 2, end).trim() });
        i = end + 2;
        continue;
      }
    }

    // Inline math $...$
    if (input[i] === '$') {
      const nextChar = input[i + 1];
      // Do not open inline math if followed by whitespace, end-of-string, or another $
      if (nextChar && !/\s/.test(nextChar) && nextChar !== '$') {
        let j = i + 1;
        let foundEnd = -1;
        while (j < n) {
          if (input[j] === '\\' && j + 1 < n) {
            j += 2;
            continue;
          }
          if (input[j] === '\n') {
            break;
          }
          if (input[j] === '$') {
            const prevChar = input[j - 1];
            const afterChar = input[j + 1];
            const candidate = input.slice(i + 1, j);
            // Reject literal currency ranges like "$100-$200" ONLY when no LaTeX/math syntax is present
            // and the closing $ is immediately followed by a digit.
            const hasMathSyntax = /\\[a-zA-Z]+|[=^_{}<>]/.test(candidate);
            const looksLikeCurrencyRange =
              !hasMathSyntax &&
              Boolean(afterChar && /\d/.test(afterChar)) &&
              /^\d[\d,._]*(?:[kKmMbB])?\s*(?:[-–—~]|to|and|or|至|到|元|美元)?\s*$/.test(candidate);
            if (prevChar && !/\s/.test(prevChar) && !looksLikeCurrencyRange && candidate.length > 0) {
              foundEnd = j;
              break;
            }
          }
          j += 1;
        }

        if (foundEnd !== -1) {
          const expr = input.slice(i + 1, foundEnd);
          const hasMathSyntax = /\\[a-zA-Z]+|[=^_{}<>]/.test(expr);
          const looksLikeCurrencyPhrase =
            !hasMathSyntax && /^\d[\d,._]*\s*(?:to|and|or|元|美元|万|亿)(?:\s|$)/.test(expr);
          if (!looksLikeCurrencyPhrase) {
            flushText();
            segments.push({ type: 'inline-math', value: expr });
            i = foundEnd + 1;
            continue;
          }
        }
      }
    }

    buffer += input[i];
    i += 1;
  }

  flushText();
  return segments;
}

function renderInlineCode(
  text: string,
  keyPrefix: string,
  insideBold = false,
): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  const pattern = /`([^`]+?)`/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  let codeIdx = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIdx) {
      parts.push(text.slice(lastIdx, match.index));
    }
    parts.push(
      <code
        key={`${keyPrefix}-c-${codeIdx++}`}
        className={`mx-0.5 rounded bg-paper-subtle dark:bg-night-subtle border border-paper-border/80 dark:border-night-border px-1.5 py-0.5 font-mono text-[0.86em] text-indigo-700 dark:text-cyan-300${
          insideBold ? ' font-semibold' : ''
        }`}
      >
        {match[1]}
      </code>,
    );
    lastIdx = match.index + match[0].length;
  }

  if (lastIdx < text.length) {
    parts.push(text.slice(lastIdx));
  }

  return parts;
}

interface BoldChunk {
  bold: boolean;
  value: string;
}

/**
 * Splits prose into top-level `**bold**` vs normal chunks while respecting
 * inline code `` `...` `` and LaTeX `$...$` / `$$...$$` spans so bold spans
 * wrapping inline math (e.g. `**RTX PRO 6000 ($1792\text{ GB/s}$)**`) and
 * nested bold code (e.g. `` **`Qwen2.5`** ``) both render cleanly.
 */
function splitBoldChunks(input: string): BoldChunk[] {
  const chunks: BoldChunk[] = [];
  const n = input.length;
  let i = 0;
  let normalStart = 0;

  const skipProtected = (pos: number): number => {
    const ch = input[pos];
    if (ch === '\\' && pos + 1 < n) return pos + 2;
    if (ch === '`') {
      const end = input.indexOf('`', pos + 1);
      if (end !== -1) return end + 1;
    }
    if (ch === '$') {
      if (input[pos + 1] === '$') {
        const end = input.indexOf('$$', pos + 2);
        if (end !== -1) return end + 2;
      } else if (pos + 1 < n && !/\s/.test(input[pos + 1])) {
        let j = pos + 1;
        while (j < n && input[j] !== '\n') {
          if (input[j] === '\\' && j + 1 < n) {
            j += 2;
            continue;
          }
          if (input[j] === '$' && !/\s/.test(input[j - 1])) {
            return j + 1;
          }
          j += 1;
        }
      }
    }
    return pos + 1;
  };

  while (i < n) {
    if (input[i] === '*' && input[i + 1] === '*') {
      let j = i + 2;
      let closeIdx = -1;
      while (j < n) {
        if (input[j] === '*' && input[j + 1] === '*') {
          if (j > i + 2) {
            closeIdx = j;
            break;
          }
        }
        j = skipProtected(j);
      }
      if (closeIdx !== -1) {
        if (i > normalStart) {
          chunks.push({ bold: false, value: input.slice(normalStart, i) });
        }
        chunks.push({ bold: true, value: input.slice(i + 2, closeIdx) });
        i = closeIdx + 2;
        normalStart = i;
        continue;
      }
    }
    i = skipProtected(i);
  }

  if (normalStart < n) {
    chunks.push({ bold: false, value: input.slice(normalStart) });
  }

  return chunks;
}

function renderKatexSafe(latex: string, displayMode: boolean): string {
  try {
    return katex.renderToString(latex, {
      displayMode,
      throwOnError: false,
      strict: false,
      trust: false,
    });
  } catch {
    return latex;
  }
}

function renderMathAndCode(
  input: string,
  keyPrefix: string,
  insideBold = false,
): React.ReactNode[] {
  const segments = tokenizeMath(input);
  return segments.map((seg, idx) => {
    if (seg.type === 'text') {
      return (
        <React.Fragment key={`${keyPrefix}-t-${idx}`}>
          {renderInlineCode(seg.value, `${keyPrefix}-tc-${idx}`, insideBold)}
        </React.Fragment>
      );
    }
    const html = renderKatexSafe(seg.value, seg.type === 'block-math');
    if (seg.type === 'block-math') {
      return (
        <span
          key={`${keyPrefix}-bm-${idx}`}
          className="my-3 block overflow-x-auto py-1 text-center"
          dangerouslySetInnerHTML={{ __html: html }}
        />
      );
    }
    return (
      <span
        key={`${keyPrefix}-im-${idx}`}
        className="inline-block align-baseline px-0.5"
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  });
}

export interface MathTextProps {
  text: string;
  className?: string;
}

export function MathText({ text, className }: MathTextProps) {
  const rendered = useMemo(() => {
    const chunks = splitBoldChunks(text);
    return chunks.map((chunk, idx) => {
      if (chunk.bold) {
        return (
          <strong
            key={`b-${idx}`}
            className="font-semibold text-ink dark:text-slate-100"
          >
            {renderMathAndCode(chunk.value, `b-${idx}`, true)}
          </strong>
        );
      }
      return (
        <React.Fragment key={`n-${idx}`}>
          {renderMathAndCode(chunk.value, `n-${idx}`, false)}
        </React.Fragment>
      );
    });
  }, [text]);

  return <span className={className}>{rendered}</span>;
}

export interface MathBlockProps {
  latex: string;
  caption?: string;
}

export function MathBlock({ latex, caption }: MathBlockProps) {
  const html = useMemo(() => renderKatexSafe(latex, true), [latex]);

  return (
    <figure className="my-6 rounded-xl border border-paper-border dark:border-night-border bg-white/80 dark:bg-night-elevated/80 px-5 py-4 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
      <div
        className="overflow-x-auto py-1 text-center text-ink dark:text-slate-100"
        dangerouslySetInnerHTML={{ __html: html }}
      />
      {caption && (
        <figcaption className="mt-3 border-t border-paper-border/70 dark:border-night-border/70 pt-2.5 text-center text-xs leading-relaxed text-ink-muted dark:text-slate-400">
          <MathText text={caption} />
        </figcaption>
      )}
    </figure>
  );
}
