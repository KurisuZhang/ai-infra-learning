// ============================================================================
// Shared Type Contracts for AI Infra Interactive Learning Platform
// ============================================================================

export type ModuleId = 'mod1' | 'mod2' | 'mod3' | 'mod4' | 'mod5';

export type HardwareTier = 'mac' | 'colab' | 'gpu96';

export type NotebookRuntimeTier = 'colab_ultra' | 'rtx_pro_6000';

export type DifficultyLevel = 'L1' | 'L2' | 'L3' | 'L4';

export type AnchorFormat = 'article' | 'pdf' | 'video' | 'code' | 'paper';

export type AuditVerdict =
  | 'keep_core'
  | 'selective'
  | 'recommended_addition'
  | 'outdated_or_offtopic';

export type SourceOrigin = 'user_provided' | 'newly_discovered';

export interface AuditScores {
  freshness: number;
  engineeringDepth: number;
  theoryRigor: number;
  reproducibility: number;
}

export interface SourceAuditItem {
  id: string;
  title: string;
  urlOrPath: string;
  origin: SourceOrigin;
  year: string;
  verdict: AuditVerdict;
  verdictLabel: string;
  scores: AuditScores;
  modules: string[];
  summary: string;
  keepParts: string[];
  dropOrCautionParts: string[];
  bestForLabs: string[];
  // Phase 3: Difficulty × Quality classification (optional for backwards compat)
  difficultyLevel?: DifficultyLevel;
  difficultyLabel?: string;
  qualityRank?: number;
}

export interface TopicLabRecommendation {
  name: string;
  url: string;
  tier: HardwareTier;
  note: string;
}

export interface TopicRecommendation {
  moduleId: string;
  moduleTitle: string;
  primarySources: string[];
  topLabs: TopicLabRecommendation[];
  outdatedTraps: string[];
}

export interface SourceAuditDataset {
  generatedAt: string;
  methodology: string;
  items: SourceAuditItem[];
  topicRecommendations: TopicRecommendation[];
}

// ============================================================================
// 10 Interactive Simulators
// ============================================================================

export type SimulatorId =
  | 'roofline-estimator'
  | 'attention-kv-comparator'
  | 'flash-attention-tiling'
  | 'distributed-parallel-sim'
  | 'training-memory-planner'
  | 'batching-scheduler-sim'
  | 'paged-radix-cache-sim'
  | 'quantization-lab-sim'
  | 'speculative-decoding-sim'
  | 'disagg-pd-moe-sim';

// ============================================================================
// Curriculum Types (5-Part Distill.pub Pedagogy per Lesson)
// ============================================================================

export interface LessonOldVsNew {
  oldTitle: string;
  oldDesc: string;
  newTitle: string;
  newDesc: string;
  whyChanged: string;
}

export interface LessonFormula {
  latex: string;
  caption: string;
}

export interface LessonCallout {
  type: 'insight' | 'warning' | 'quant';
  title: string;
  body: string;
}

export interface LessonTable {
  headers: string[];
  rows: string[][];
}

export interface LessonCodeBlock {
  lang: string;
  filename: string;
  content: string;
  caption?: string;
}

export interface LessonSection {
  id: string;
  heading: string;
  paragraphs: string[];
  formula?: LessonFormula;
  callout?: LessonCallout;
  table?: LessonTable;
  code?: LessonCodeBlock;
}

export interface LessonSimulatorEmbed {
  id: SimulatorId;
  title: string;
  guidePrompt: string;
}

export interface LessonLabTask {
  tier: HardwareTier;
  title: string;
  filePath: string;
  command: string;
  goal: string;
  expectedSignal: string;
  hardwareNote?: string;
  // Phase 2: Explanatory Colab Ultra / RTX PRO 6000 Notebook fields (optional for backwards compat)
  notebookPath?: string;
  colabUrl?: string;
  githubUrl?: string;
  runtimeTier?: NotebookRuntimeTier;
  keyHighlights?: string[];
  ablationTip?: string;
}

export type LabTask = LessonLabTask;

export interface LessonQuizItem {
  question: string;
  options: string[];
  answerIndex: number;
  explanation: string;
}

export interface LessonSourceAnchor {
  sourceId: string;
  sourceTitle: string;
  location: string;
  note: string;
  url?: string;
  // Phase 3: 4-tier Difficulty × Quality deep-link fields (optional for backwards compat)
  level?: DifficultyLevel;
  format?: AnchorFormat;
  qualityScore?: number;
  estimatedMinutes?: number;
  pdfPage?: number;
  isUserSource?: boolean;
  prerequisite?: string;
  readGuide?: string;
}

export interface LessonDef {
  id: string;
  moduleId: ModuleId;
  number: string;
  title: string;
  subtitle: string;
  readingMinutes: number;
  difficulty: '基础' | '进阶' | '硬核';
  tags: string[];
  summary: string;
  oldVsNew: LessonOldVsNew;
  sections: LessonSection[];
  simulator?: LessonSimulatorEmbed;
  labs: LessonLabTask[];
  quiz: LessonQuizItem[];
  sourceAnchors: LessonSourceAnchor[];
}

export interface ModuleDef {
  id: ModuleId;
  number: string;
  title: string;
  subtitle: string;
  badge?: string;
  estimatedHours: number;
  accent: string;
  description: string;
  lessons: LessonDef[];
}
