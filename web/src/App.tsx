import { useEffect, useState } from 'react';
import { useTheme } from './hooks/useTheme';
import { useProgress } from './hooks/useProgress';
import { useRouter } from './hooks/useRouter';
import { Navbar } from './components/Navbar';
import { Footer } from './components/Footer';
import { SearchModal } from './components/SearchModal';
import { HomePage } from './pages/HomePage';
import { LessonPage } from './pages/LessonPage';
import { AuditMatrixPage } from './pages/AuditMatrixPage';
import { PlaygroundHubPage } from './pages/PlaygroundHubPage';
import { LabsGuidePage } from './pages/LabsGuidePage';

export function App() {
  const { theme, isDark, toggleTheme } = useTheme();
  const {
    progress,
    toggleLessonComplete,
    setLastLesson,
    recordQuizAnswer,
    resetQuiz,
  } = useProgress();
  const { route, navigate } = useRouter();
  const [searchOpen, setSearchOpen] = useState(false);

  // Global Cmd+K / Ctrl+K shortcut for instant search modal
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-paper text-ink dark:bg-night dark:text-[#E5E7EB] transition-colors duration-200">
      <Navbar
        route={route}
        theme={theme}
        completedCount={progress.completedLessons.length}
        lastLessonId={progress.lastLessonId}
        onToggleTheme={toggleTheme}
        onNavigate={navigate}
        onOpenSearch={() => setSearchOpen(true)}
      />

      <main className="flex-1">
        {route.page === 'home' && (
          <HomePage progress={progress} onNavigate={navigate} />
        )}

        {route.page === 'lesson' && (
          <LessonPage
            lessonId={route.lessonId}
            isDark={isDark}
            progress={progress}
            onNavigate={navigate}
            onToggleComplete={toggleLessonComplete}
            onRecordQuizAnswer={recordQuizAnswer}
            onResetQuiz={resetQuiz}
            onVisitLesson={setLastLesson}
          />
        )}

        {route.page === 'audit' && (
          <AuditMatrixPage
            highlightSourceId={route.highlightSourceId}
            onNavigate={navigate}
          />
        )}

        {route.page === 'playground' && (
          <PlaygroundHubPage
            initialSimId={route.simId}
            onNavigate={navigate}
          />
        )}

        {route.page === 'labs' && (
          <LabsGuidePage
            initialTier={route.tier}
            isDark={isDark}
            onNavigate={navigate}
          />
        )}
      </main>

      <Footer onNavigate={navigate} />

      <SearchModal
        open={searchOpen}
        onClose={() => setSearchOpen(false)}
        onNavigate={navigate}
      />
    </div>
  );
}

export default App;
