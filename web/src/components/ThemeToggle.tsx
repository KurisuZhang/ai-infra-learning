import { Moon, Sun } from 'lucide-react';
import type { ThemeMode } from '../hooks/useTheme';

export interface ThemeToggleProps {
  theme: ThemeMode;
  onToggle: () => void;
}

export function ThemeToggle({ theme, onToggle }: ThemeToggleProps) {
  const isDark = theme === 'dark';

  return (
    <button
      type="button"
      onClick={onToggle}
      title={isDark ? '切换到浅色纸感模式 (Light Editorial)' : '切换到深色极客模式 (Dark Slate)'}
      aria-label={isDark ? '切换到浅色模式' : '切换到深色模式'}
      className="inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-white/90 dark:bg-night-elevated px-2.5 py-1.5 text-xs font-medium text-ink-muted dark:text-slate-300 hover:border-indigo-400/60 dark:hover:border-cyan-500/60 hover:text-ink dark:hover:text-white transition-all"
    >
      {isDark ? (
        <>
          <Sun className="w-3.5 h-3.5 text-amber-400" />
          <span className="hidden sm:inline">浅色</span>
        </>
      ) : (
        <>
          <Moon className="w-3.5 h-3.5 text-indigo-600" />
          <span className="hidden sm:inline">深色</span>
        </>
      )}
    </button>
  );
}
