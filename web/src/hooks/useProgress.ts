import { useCallback, useEffect, useState } from 'react';

export interface QuizProgressRecord {
  answers: Record<number, number>;
  correctCount: number;
  totalCount: number;
  updatedAt: string;
}

export interface LearningProgressState {
  completedLessons: string[];
  quizRecords: Record<string, QuizProgressRecord>;
  lastLessonId?: string;
}

const STORAGE_KEY = 'ai-infra-progress-v1';

const DEFAULT_STATE: LearningProgressState = {
  completedLessons: [],
  quizRecords: {},
};

function loadProgress(): LearningProgressState {
  if (typeof window === 'undefined') return DEFAULT_STATE;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_STATE;
    const parsed = JSON.parse(raw) as Partial<LearningProgressState>;
    return {
      completedLessons: Array.isArray(parsed.completedLessons) ? parsed.completedLessons : [],
      quizRecords:
        parsed.quizRecords && typeof parsed.quizRecords === 'object' ? parsed.quizRecords : {},
      lastLessonId: typeof parsed.lastLessonId === 'string' ? parsed.lastLessonId : undefined,
    };
  } catch {
    return DEFAULT_STATE;
  }
}

export function useProgress() {
  const [progress, setProgress] = useState<LearningProgressState>(loadProgress);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(progress));
    } catch {
      // Ignore storage failures
    }
  }, [progress]);

  const isLessonCompleted = useCallback(
    (lessonId: string) => progress.completedLessons.includes(lessonId),
    [progress.completedLessons],
  );

  const toggleLessonComplete = useCallback((lessonId: string) => {
    setProgress((prev) => {
      const exists = prev.completedLessons.includes(lessonId);
      const completedLessons = exists
        ? prev.completedLessons.filter((id) => id !== lessonId)
        : [...prev.completedLessons, lessonId];
      return { ...prev, completedLessons };
    });
  }, []);

  const markLessonCompleted = useCallback((lessonId: string) => {
    setProgress((prev) => {
      if (prev.completedLessons.includes(lessonId)) return prev;
      return {
        ...prev,
        completedLessons: [...prev.completedLessons, lessonId],
      };
    });
  }, []);

  const setLastLesson = useCallback((lessonId: string) => {
    setProgress((prev) => {
      if (prev.lastLessonId === lessonId) return prev;
      return { ...prev, lastLessonId: lessonId };
    });
  }, []);

  const recordQuizAnswer = useCallback(
    (lessonId: string, questionIdx: number, selectedOption: number, answerIndices: number[]) => {
      setProgress((prev) => {
        const existing = prev.quizRecords[lessonId]?.answers ?? {};
        const nextAnswers = { ...existing, [questionIdx]: selectedOption };
        let correctCount = 0;
        answerIndices.forEach((ans, idx) => {
          if (nextAnswers[idx] === ans) correctCount += 1;
        });
        return {
          ...prev,
          quizRecords: {
            ...prev.quizRecords,
            [lessonId]: {
              answers: nextAnswers,
              correctCount,
              totalCount: answerIndices.length,
              updatedAt: new Date().toISOString(),
            },
          },
        };
      });
    },
    [],
  );

  const resetQuiz = useCallback((lessonId: string) => {
    setProgress((prev) => {
      const next = { ...prev.quizRecords };
      delete next[lessonId];
      return { ...prev, quizRecords: next };
    });
  }, []);

  const resetAllProgress = useCallback(() => {
    setProgress(DEFAULT_STATE);
  }, []);

  return {
    progress,
    isLessonCompleted,
    toggleLessonComplete,
    markLessonCompleted,
    setLastLesson,
    recordQuizAnswer,
    resetQuiz,
    resetAllProgress,
  };
}
