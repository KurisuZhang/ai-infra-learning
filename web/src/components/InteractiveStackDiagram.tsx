import { useState } from 'react';
import { ArrowRight, Cpu, Layers, Sparkles } from 'lucide-react';
import type { ModuleId, SimulatorId } from '../types/curriculum';
import type { Route } from '../hooks/useRouter';
import { MODULES } from '../data';

interface StackLayer {
  level: string;
  name: string;
  enName: string;
  focus?: boolean;
  moduleId?: ModuleId;
  simId: SimulatorId;
  accentBar: string;
  activeBg: string;
  keywords: string[];
  bottleneck: string;
  ruleOfThumb: string;
  shift2026: string;
}

const STACK_LAYERS: StackLayer[] = [
  {
    level: 'L6',
    name: '训练系统与后训练 / Reasoning RL Infra',
    enName: 'Pretraining · LoRA/QLoRA · GRPO · verl / OpenRLHF',
    moduleId: 'mod5',
    simId: 'training-memory-planner',
    accentBar: 'bg-violet-600 dark:bg-violet-400',
    activeBg: 'bg-violet-50/80 dark:bg-violet-950/30 border-violet-300 dark:border-violet-700/60',
    keywords: ['16Ψ 混合精度显存', 'Activation Checkpointing', 'GRPO 去除 Critic', '训推异步协同'],
    bottleneck: '长 CoT Rollout 采样（占 70%+ RL 耗时）与大序列激活显存',
    ruleOfThumb: 'BF16+AdamW 静态显存 ≈ 16 Bytes/参数；GRPO 靠推理引擎加速采样。',
    shift2026: '从老式 4 模型同步 PPO 全面转向无 Critic 的 GRPO + vLLM/SGLang 异构训推引擎。',
  },
  {
    level: 'L5',
    name: '现代推理系统与性能工程 [重点模块]',
    enName: 'vLLM V1 · SGLang · Chunked Prefill · Paged/Radix · FP8/FP4 · MTP · PD 分离',
    focus: true,
    moduleId: 'mod4',
    simId: 'batching-scheduler-sim',
    accentBar: 'bg-amber-500 dark:bg-amber-400',
    activeBg: 'bg-amber-50/85 dark:bg-amber-950/30 border-amber-400 dark:border-amber-600/70',
    keywords: ['Continuous Batching', 'Paged & RadixAttention', 'FP8 / W4A16 AWQ', 'Speculative / MTP', 'PD 分离 & MoE EPLB'],
    bottleneck: 'TTFT vs P99 ITL 冲突、KV Cache 碎片与 Decode 显存带宽墙',
    ruleOfThumb: 'Chunked Prefill 消解长尾卡顿；FP8/FP4 让 70B 单卡装进 RTX PRO 6000 96GB！',
    shift2026: '围绕 Goodput（SLA 内有效吞吐）重构：前缀复用 + 原生 FP8/FP4 + PD 物理分离。',
  },
  {
    level: 'L4',
    name: '分布式 5D 并行与集合通信',
    enName: 'FSDP2 / ZeRO · TP+SP · PP 1F1B/DualPipe · CP RingAttention · MoE EP',
    moduleId: 'mod3',
    simId: 'distributed-parallel-sim',
    accentBar: 'bg-teal-600 dark:bg-emerald-400',
    activeBg: 'bg-teal-50/80 dark:bg-emerald-950/30 border-teal-300 dark:border-emerald-700/60',
    keywords: ['AllReduce / RS+AG', 'NVLink vs RDMA 域', '1F1B 气泡控制', 'AllToAll EP 路由'],
    bottleneck: '高频跨节点同步通信与 MoE 热点专家长尾 Straggler',
    ruleOfThumb: 'TP 锁死在机内 NVLink 域（≤8 卡），PP/DP/CP 跨节点走 RDMA 并做计算-通信重叠。',
    shift2026: '从单纯 DDP/ZeRO 演进到 5D 协同，DeepSeek DualPipe 与 DeepEP 把通信与计算充分重叠。',
  },
  {
    level: 'L3',
    name: 'GPU 算子融合与编译执行栈',
    enName: 'FlashAttention-2/3/4 · Triton · torch.compile · CUDA Graph',
    moduleId: 'mod2',
    simId: 'flash-attention-tiling',
    accentBar: 'bg-sky-600 dark:bg-cyan-400',
    activeBg: 'bg-sky-50/80 dark:bg-cyan-950/30 border-sky-300 dark:border-cyan-700/60',
    keywords: ['IO-Aware 算法', 'SRAM Tiling', 'Online Softmax', 'Kernel Fusion', '零 Python Dispatch'],
    bottleneck: 'HBM 往返读写带宽与小 Batch 下微秒级 CPU Launch 开销',
    ruleOfThumb: '宁可多算 FLOPs 也不落盘 HBM；Decode 必开 CUDA Graph 消除 Launch 抖动。',
    shift2026: 'Triton + torch.compile 成为主流生产力层，FlashAttention 与 FP8 TMA 异步拷贝成标配。',
  },
  {
    level: 'L2',
    name: '现代 LLM 架构与定量模型',
    enName: 'Roofline · RMSNorm · SwiGLU · RoPE · GQA / DeepSeek MLA · Fine-grained MoE',
    moduleId: 'mod1',
    simId: 'attention-kv-comparator',
    accentBar: 'bg-indigo-600 dark:bg-indigo-400',
    activeBg: 'bg-indigo-50/80 dark:bg-indigo-950/30 border-indigo-300 dark:border-indigo-700/60',
    keywords: ['Arithmetic Intensity', 'KV Cache 压缩 90%+', '矩阵吸收 Weight Absorption', '稀疏激活 MoE'],
    bottleneck: '128K–1M 超长上下文下 KV Cache 容量与每 Token 搬运体积',
    ruleOfThumb: 'Prefill 看 Compute（GEMM），Decode 看 Bandwidth（GEMV），MLA 让 KV 暴降 10×+。',
    shift2026: '架构设计直接面向系统效率：GQA/MLA 压缩 KV，细粒度 MoE 解耦容量与计算。',
  },
  {
    level: 'L1',
    name: '加速器硬件微架构与高速互联底座',
    enName: 'Blackwell RTX PRO 6000 96GB · H100/B200 · Tensor Core · HBM/GDDR7 · NVLink',
    moduleId: 'mod1',
    simId: 'roofline-estimator',
    accentBar: 'bg-slate-700 dark:bg-slate-400',
    activeBg: 'bg-slate-100/90 dark:bg-slate-800/60 border-slate-300 dark:border-slate-600',
    keywords: ['Ridge Point 拐点', 'Tensor Core FP8/FP4', 'SRAM vs HBM/GDDR7', '96GB 单卡显存甜点'],
    bottleneck: '算力与显存带宽的剪刀差（Ridge Point 升至 250–600 FLOPs/Byte）',
    ruleOfThumb: 'RTX PRO 6000 96GB ≈ 1.8 TB/s 带宽 + 1000 TFLOPS FP8，单卡可跑 70B FP8！',
    shift2026: '硬件原生低精度（FP8/FP4）与大显存单卡让个人工作站即可复现生产级大模型服务。',
  },
];

export interface InteractiveStackDiagramProps {
  onNavigate: (route: Route) => void;
}

export function InteractiveStackDiagram({ onNavigate }: InteractiveStackDiagramProps) {
  // Default select L5 (Inference Focus) so the user immediately sees their focus area highlighted
  const [selectedIdx, setSelectedIdx] = useState(1);
  const current = STACK_LAYERS[selectedIdx];
  const targetModule = MODULES.find((m) => m.id === current.moduleId);
  const firstLessonId = targetModule?.lessons[0]?.id ?? 'mod4-batching-chunked-prefill';

  return (
    <div className="rounded-2xl border border-paper-border dark:border-night-border bg-white/95 dark:bg-night-elevated/95 shadow-sm overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-paper-border dark:border-night-border bg-paper-subtle/70 dark:bg-night-subtle/70 px-5 py-3">
        <div className="flex items-center gap-2 text-xs font-semibold text-ink dark:text-slate-100">
          <Layers className="w-4 h-4 text-indigo-600 dark:text-cyan-400" />
          <span>交互式 6 层现代 AI Infra 技术全景栈</span>
        </div>
        <span className="text-[11px] text-ink-faint dark:text-slate-400">
          点击或悬停任意层级，查看 2026 核心瓶颈与直达入口
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-paper-border dark:divide-night-border">
        {/* Left: 6 interactive stack layers */}
        <div className="lg:col-span-7 p-4 space-y-2">
          {STACK_LAYERS.map((layer, idx) => {
            const active = idx === selectedIdx;
            return (
              <button
                key={layer.level}
                type="button"
                onClick={() => setSelectedIdx(idx)}
                onMouseEnter={() => setSelectedIdx(idx)}
                className={`w-full text-left flex items-center gap-3 rounded-xl border px-3.5 py-2.5 transition-all ${
                  active
                    ? `${layer.activeBg} shadow-xs`
                    : 'border-paper-border/80 dark:border-night-border/80 bg-paper/40 dark:bg-night/40 hover:bg-paper-subtle/70 dark:hover:bg-night-subtle/60'
                }`}
              >
                <span className={`h-8 w-1.5 rounded-full shrink-0 ${layer.accentBar}`} />
                <span className="font-mono text-xs font-bold text-ink-faint dark:text-slate-400 w-6 shrink-0">
                  {layer.level}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-xs sm:text-[13.5px] font-semibold text-ink dark:text-slate-100">
                      {layer.name}
                    </span>
                    {layer.focus && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 dark:bg-amber-400/15 border border-amber-400/50 px-2 py-0.5 text-[10px] font-semibold text-amber-800 dark:text-amber-300">
                        <Sparkles className="w-2.5 h-2.5" />
                        重点专项
                      </span>
                    )}
                  </div>
                  <p className="truncate font-mono text-[11px] text-ink-muted dark:text-slate-400 mt-0.5">
                    {layer.enName}
                  </p>
                </div>
                <ArrowRight
                  className={`w-4 h-4 shrink-0 transition-transform ${
                    active
                      ? 'text-indigo-700 dark:text-cyan-400 translate-x-0.5'
                      : 'text-ink-faint/50 dark:text-slate-600'
                  }`}
                />
              </button>
            );
          })}
        </div>

        {/* Right: Active Layer Inspector */}
        <div className="lg:col-span-5 p-5 flex flex-col justify-between bg-paper/40 dark:bg-night/30">
          <div>
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-xs font-bold uppercase tracking-wider text-indigo-700 dark:text-cyan-400">
                {current.level} · Layer Deep-Dive
              </span>
              {current.focus && (
                <span className="rounded-full bg-amber-100 dark:bg-amber-950/70 px-2.5 py-0.5 text-[10.5px] font-semibold text-amber-800 dark:text-amber-300">
                  Inference Optimization Focus
                </span>
              )}
            </div>

            <h3 className="mt-2 text-base font-semibold text-ink dark:text-slate-100">
              {current.name}
            </h3>

            <div className="mt-3 flex flex-wrap gap-1.5">
              {current.keywords.map((kw) => (
                <span
                  key={kw}
                  className="rounded-md border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-2 py-0.5 text-[11px] font-medium text-ink-muted dark:text-slate-300"
                >
                  {kw}
                </span>
              ))}
            </div>

            <dl className="mt-4 space-y-3 text-xs leading-relaxed">
              <div className="rounded-xl border border-paper-border/80 dark:border-night-border/80 bg-white dark:bg-night-elevated p-3">
                <dt className="font-semibold text-rose-700 dark:text-rose-400">核心物理瓶颈</dt>
                <dd className="mt-1 text-ink-muted dark:text-slate-300">{current.bottleneck}</dd>
              </div>
              <div className="rounded-xl border border-paper-border/80 dark:border-night-border/80 bg-white dark:bg-night-elevated p-3">
                <dt className="font-semibold text-teal-700 dark:text-emerald-400">定量经验法则</dt>
                <dd className="mt-1 text-ink-muted dark:text-slate-300">{current.ruleOfThumb}</dd>
              </div>
              <div className="rounded-xl border border-paper-border/80 dark:border-night-border/80 bg-white dark:bg-night-elevated p-3">
                <dt className="font-semibold text-indigo-700 dark:text-cyan-400">2025–2026 关键范式跃迁</dt>
                <dd className="mt-1 text-ink-muted dark:text-slate-300">{current.shift2026}</dd>
              </div>
            </dl>
          </div>

          <div className="mt-5 flex flex-wrap items-center gap-2.5 pt-3 border-t border-paper-border dark:border-night-border">
            <button
              type="button"
              onClick={() => onNavigate({ page: 'lesson', lessonId: firstLessonId })}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-700 hover:bg-indigo-800 dark:bg-cyan-500 dark:hover:bg-cyan-400 px-3.5 py-2 text-xs font-semibold text-white dark:text-slate-950 transition-colors"
            >
              <span>进入对应模块</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate({ page: 'playground', simId: current.simId })}
              className="inline-flex items-center gap-1.5 rounded-lg border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated px-3.5 py-2 text-xs font-medium text-ink dark:text-slate-200 hover:border-indigo-400 dark:hover:border-cyan-500 transition-colors"
            >
              <Cpu className="w-3.5 h-3.5 text-indigo-600 dark:text-cyan-400" />
              <span>打开配套模拟器</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
