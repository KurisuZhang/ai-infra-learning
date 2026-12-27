import { useState } from 'react';
import {
  BookOpen,
  CheckCircle2,
  Cpu,
  FlaskConical,
  Home,
  Menu,
  Scale,
  Search,
  X,
} from 'lucide-react';
import type { Route } from '../hooks/useRouter';
import type { ThemeMode } from '../hooks/useTheme';
import { ALL_LESSONS } from '../data';
import { ThemeToggle } from './ThemeToggle';

export interface NavbarProps {
  route: Route;
  theme: ThemeMode;
  completedCount: number;
  lastLessonId?: string;
  onToggleTheme: () => void;
  onNavigate: (route: Route) => void;
  onOpenSearch: () => void;
}

export function Navbar({
  route,
  theme,
  completedCount,
  lastLessonId,
  onToggleTheme,
  onNavigate,
  onOpenSearch,
}: NavbarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const totalLessons = ALL_LESSONS.length;
  const targetLessonId = lastLessonId ?? ALL_LESSONS[0]?.id ?? 'mod1-roofline';

  const navItems: {
    key: Route['page'];
    label: string;
    icon: typeof Home;
    route: Route;
    badge?: string;
  }[] = [
    { key: 'home', label: '总览', icon: Home, route: { page: 'home' } },
    {
      key: 'lesson',
      label: '交互课程',
      icon: BookOpen,
      route: { page: 'lesson', lessonId: targetLessonId },
    },
    {
      key: 'playground',
      label: '10 大模拟器',
      icon: Cpu,
      route: { page: 'playground' },
    },
    {
      key: 'audit',
      label: '资料甄别',
      icon: Scale,
      route: { page: 'audit' },
      badge: 'Mod 6',
    },
    {
      key: 'labs',
      label: '实战 Notebook',
      icon: FlaskConical,
      route: { page: 'labs' },
      badge: '16 NB',
    },
  ];

  const handleNav = (next: Route) => {
    onNavigate(next);
    setMobileOpen(false);
  };

  return (
    <header className="sticky top-0 z-40 border-b border-paper-border/90 dark:border-night-border/90 bg-paper/90 dark:bg-night/90 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6">
        {/* Brand */}
        <button
          type="button"
          onClick={() => handleNav({ page: 'home' })}
          className="flex items-center gap-2.5 text-left group"
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-700 dark:bg-cyan-500 text-white dark:text-slate-950 font-mono text-xs font-bold shadow-sm group-hover:scale-105 transition-transform">
            AI
          </span>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight text-ink dark:text-slate-100">
              AI Infra Atlas
            </div>
            <div className="hidden sm:block font-mono text-[10px] text-ink-faint dark:text-slate-400">
              2025–2026 Interactive Systems Guide
            </div>
          </div>
        </button>

        {/* Desktop navigation */}
        <nav className="hidden lg:flex items-center gap-1" aria-label="主导航">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = route.page === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => handleNav(item.route)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-indigo-50 dark:bg-cyan-950/50 text-indigo-700 dark:text-cyan-300'
                    : 'text-ink-muted dark:text-slate-400 hover:bg-paper-subtle dark:hover:bg-night-subtle hover:text-ink dark:hover:text-slate-100'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{item.label}</span>
                {item.badge && (
                  <span className="rounded bg-paper-subtle dark:bg-night-subtle border border-paper-border dark:border-night-border px-1 py-0.2 font-mono text-[9.5px] text-ink-faint dark:text-slate-400">
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Right utility controls */}
        <div className="flex items-center gap-2">
          {/* Completion pill */}
          <div
            title="已完成课程数"
            className="hidden md:inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-white/80 dark:bg-night-elevated px-2.5 py-1.5 text-xs font-mono tabular-nums text-ink-muted dark:text-slate-300"
          >
            <CheckCircle2 className="w-3.5 h-3.5 text-teal-600 dark:text-emerald-400" />
            <span>
              {completedCount}/{totalLessons}
            </span>
          </div>

          {/* Cmd+K Search button */}
          <button
            type="button"
            onClick={onOpenSearch}
            className="inline-flex items-center gap-2 rounded-lg border border-paper-border dark:border-night-border bg-white/90 dark:bg-night-elevated px-2.5 py-1.5 text-xs text-ink-muted dark:text-slate-300 hover:border-indigo-400/60 dark:hover:border-cyan-500/60 hover:text-ink dark:hover:text-white transition-colors"
            aria-label="打开全局搜索"
          >
            <Search className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">搜索</span>
            <kbd className="hidden md:inline-block rounded bg-paper-subtle dark:bg-night-subtle px-1.5 py-0.5 font-mono text-[10px] text-ink-faint dark:text-slate-400">
              ⌘K
            </kbd>
          </button>

          <ThemeToggle theme={theme} onToggle={onToggleTheme} />

          {/* Mobile menu toggle */}
          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            className="lg:hidden inline-flex items-center justify-center rounded-lg border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-1.5 text-ink-muted dark:text-slate-300"
            aria-label="菜单"
          >
            {mobileOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Mobile Nav Drawer */}
      {mobileOpen && (
        <div className="lg:hidden border-t border-paper-border dark:border-night-border bg-paper dark:bg-night px-4 py-3 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = route.page === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => handleNav(item.route)}
                className={`w-full flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium ${
                  active
                    ? 'bg-indigo-50 dark:bg-cyan-950/50 text-indigo-700 dark:text-cyan-300'
                    : 'text-ink-muted dark:text-slate-300 hover:bg-paper-subtle dark:hover:bg-night-subtle'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>
      )}
    </header>
  );
}
