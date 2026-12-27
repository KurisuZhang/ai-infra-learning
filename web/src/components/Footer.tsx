import type { Route } from '../hooks/useRouter';

export interface FooterProps {
  onNavigate: (route: Route) => void;
}

export function Footer({ onNavigate }: FooterProps) {
  return (
    <footer className="mt-20 border-t border-paper-border dark:border-night-border bg-paper-subtle/40 dark:bg-night-elevated/40">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 py-10">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div>
            <div className="flex items-center gap-2">
              <span className="inline-flex h-6 w-6 items-center justify-center rounded bg-indigo-700 dark:bg-cyan-500 font-mono text-[10px] font-bold text-white dark:text-slate-950">
                AI
              </span>
              <span className="text-sm font-semibold text-ink dark:text-slate-100">
                AI Infra Atlas · 2025–2026 现代大模型系统学习平台
              </span>
            </div>
            <p className="mt-1.5 text-xs text-ink-muted dark:text-slate-400 max-w-xl leading-relaxed">
              面向 CS 本硕进阶学习者，以 Distill.pub 交互式技术出版美学融合定量 Roofline 直觉、10 大浏览器端模拟器、权威资料甄别矩阵与 Mac / Colab / RTX PRO 6000 (96GB Blackwell) 三档实战代码。
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-ink-muted dark:text-slate-400">
            <button
              type="button"
              onClick={() => onNavigate({ page: 'home' })}
              className="hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
            >
              架构总览
            </button>
            <button
              type="button"
              onClick={() => onNavigate({ page: 'playground' })}
              className="hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
            >
              10 大交互模拟器
            </button>
            <button
              type="button"
              onClick={() => onNavigate({ page: 'audit' })}
              className="hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
            >
              资料甄别矩阵 (Mod 6)
            </button>
            <button
              type="button"
              onClick={() => onNavigate({ page: 'labs' })}
              className="hover:text-indigo-700 dark:hover:text-cyan-300 transition-colors"
            >
              16 份实战 Notebook
            </button>
          </div>
        </div>
      </div>
    </footer>
  );
}
