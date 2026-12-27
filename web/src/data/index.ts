import type { LessonDef, ModuleDef, ModuleId } from '../types/curriculum';
import { FALLBACK_MODULES } from './fallbackModules';

const MODULE_ORDER: ModuleId[] = ['mod1', 'mod2', 'mod3', 'mod4', 'mod5'];

/**
 * Automatically discovers Wave 2 content modules placed in `./modules/mod1.ts` .. `mod5.ts`.
 * Supports either default export or any named export matching the ModuleDef shape.
 * Falls back gracefully to FALLBACK_MODULES for any module not yet generated.
 */
const discoveredFiles = import.meta.glob<Record<string, unknown>>('./modules/mod*.ts', {
  eager: true,
});

function isModuleDef(candidate: unknown): candidate is ModuleDef {
  if (!candidate || typeof candidate !== 'object') return false;
  const obj = candidate as Record<string, unknown>;
  return (
    typeof obj.id === 'string' &&
    MODULE_ORDER.includes(obj.id as ModuleId) &&
    typeof obj.title === 'string' &&
    Array.isArray(obj.lessons) &&
    obj.lessons.length > 0
  );
}

function loadModules(): { modules: ModuleDef[]; liveModuleIds: Set<ModuleId> } {
  const discoveredById = new Map<ModuleId, ModuleDef>();

  for (const modExports of Object.values(discoveredFiles)) {
    if (!modExports || typeof modExports !== 'object') continue;
    for (const exportedValue of Object.values(modExports)) {
      if (isModuleDef(exportedValue)) {
        discoveredById.set(exportedValue.id, exportedValue);
      }
    }
  }

  const liveModuleIds = new Set<ModuleId>(discoveredById.keys());
  const modules = MODULE_ORDER.map((id) => {
    const live = discoveredById.get(id);
    if (live) return live;
    return FALLBACK_MODULES.find((m) => m.id === id)!;
  });

  return { modules, liveModuleIds };
}

const { modules: RESOLVED_MODULES, liveModuleIds } = loadModules();

export const MODULES: ModuleDef[] = RESOLVED_MODULES;
export const LIVE_MODULE_IDS: Set<ModuleId> = liveModuleIds;

export const ALL_LESSONS: LessonDef[] = MODULES.flatMap((m) => m.lessons);

export function getModuleById(id: ModuleId): ModuleDef | undefined {
  return MODULES.find((m) => m.id === id);
}

export function getLessonById(id: string): LessonDef | undefined {
  return ALL_LESSONS.find((l) => l.id === id);
}

export function getAdjacentLessons(lessonId: string): {
  prev?: LessonDef;
  next?: LessonDef;
} {
  const idx = ALL_LESSONS.findIndex((l) => l.id === lessonId);
  if (idx === -1) return {};
  return {
    prev: idx > 0 ? ALL_LESSONS[idx - 1] : undefined,
    next: idx < ALL_LESSONS.length - 1 ? ALL_LESSONS[idx + 1] : undefined,
  };
}

export function getCurriculumStats() {
  const totalLessons = ALL_LESSONS.length;
  const totalHours = MODULES.reduce((acc, m) => acc + m.estimatedHours, 0);
  const totalLabs = ALL_LESSONS.reduce((acc, l) => acc + l.labs.length, 0);
  const totalQuizQuestions = ALL_LESSONS.reduce((acc, l) => acc + l.quiz.length, 0);
  return { totalLessons, totalHours, totalLabs, totalQuizQuestions };
}
