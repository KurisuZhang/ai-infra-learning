import { lazy, type ComponentType, type LazyExoticComponent } from 'react';
import type { ModuleId, SimulatorId } from '../types/curriculum';

export interface SimulatorMeta {
  id: SimulatorId;
  title: string;
  shortTitle: string;
  moduleId: ModuleId;
  track: 'core' | 'inference';
  exportName: string;
  fileHint: string;
  tagline: string;
  highlights: string[];
}

export const SIMULATOR_CATALOG: SimulatorMeta[] = [
  {
    id: 'roofline-estimator',
    title: 'Roofline 模型与 LLM 定量执行估算器',
    shortTitle: 'Roofline 定量估算',
    moduleId: 'mod1',
    track: 'core',
    exportName: 'RooflineEstimator',
    fileHint: 'core/RooflineEstimator.tsx',
    tagline: 'Log-Log Roofline 实时绘图 + RTX PRO 6000 / H100 / M4 Max 显存与 TTFT/TPOT 估算',
    highlights: ['Compute vs Memory-Bound', 'VRAM 组成与 OOM 预警', 'RTX PRO 6000 96GB 预设'],
  },
  {
    id: 'attention-kv-comparator',
    title: 'MHA / GQA / DeepSeek MLA & RoPE 对比器',
    shortTitle: 'KV 压缩与 RoPE',
    moduleId: 'mod1',
    track: 'core',
    exportName: 'AttentionKvComparator',
    fileHint: 'core/AttentionKvComparator.tsx',
    tagline: '可视化 KV 头共享连线、1M 上下文 KV 显存对比与 RoPE 2D 旋转相角不变性',
    highlights: ['MHA vs MQA vs GQA vs MLA', '带宽加速比测算', 'RoPE 相对位置旋转盘'],
  },
  {
    id: 'flash-attention-tiling',
    title: 'FlashAttention SRAM 分块与 Online Softmax 模拟器',
    shortTitle: 'FlashAttention 分块',
    moduleId: 'mod2',
    track: 'core',
    exportName: 'FlashAttentionTiling',
    fileHint: 'core/FlashAttentionTiling.tsx',
    tagline: '步进演示 Q/K/V 片上 SRAM 分块加载与在线 Softmax 校正，实时对比 HBM IO 削减比',
    highlights: ['步进/自动播放动画', 'Online Softmax (m, l, O)', 'HBM 字节读写实时对比'],
  },
  {
    id: 'distributed-parallel-sim',
    title: '多卡 5D 并行与集合通信模拟器',
    shortTitle: '5D 并行与集合通信',
    moduleId: 'mod3',
    track: 'core',
    exportName: 'DistributedParallelSim',
    fileHint: 'core/DistributedParallelSim.tsx',
    tagline: '交互配置 DP/ZeRO/TP/SP/PP/EP，可视化 1F1B 流水线气泡与 NVLink/RDMA 通信延迟',
    highlights: ['GPU Rank 分片矩阵', '1F1B 气泡甘特图', 'AllReduce / AllToAll 带宽'],
  },
  {
    id: 'batching-scheduler-sim',
    title: 'Static vs Continuous Batching vs Chunked Prefill 调度器',
    shortTitle: '批处理与 Chunked Prefill',
    moduleId: 'mod4',
    track: 'inference',
    exportName: 'BatchingSchedulerSim',
    fileHint: 'inference/BatchingSchedulerSim.tsx',
    tagline: '同流对比三种调度策略的 GPU 槽位甘特图，直观揭示 Chunked Prefill 消除 P99 ITL 卡顿',
    highlights: ['三策略同步步进', 'P99 ITL 尾延迟对比', 'Token Budget 实时调节'],
  },
  {
    id: 'paged-radix-cache-sim',
    title: 'PagedAttention 块表 & RadixAttention 前缀树沙盒',
    shortTitle: 'Paged & Radix KV 缓存',
    moduleId: 'mod4',
    track: 'inference',
    exportName: 'PagedRadixCacheSim',
    fileHint: 'inference/PagedRadixCacheSim.tsx',
    tagline: '交互注入共享前缀请求与 CoW 并行采样，实时观察物理块引用计数、碎片率与 Radix 树复用',
    highlights: ['连续分配碎片对比', 'RefCnt & Copy-on-Write', 'Radix Tree LRU 淘汰'],
  },
  {
    id: 'quantization-lab-sim',
    title: 'LLM 量化实验室（FP8 / SmoothQuant / W4A16 AWQ / NVFP4）',
    shortTitle: '低比特量化实验室',
    moduleId: 'mod4',
    track: 'inference',
    exportName: 'QuantizationLabSim',
    fileHint: 'inference/QuantizationLabSim.tsx',
    tagline: '实时 JS 数值模拟激活离群值与 SmoothQuant 迁移因子，测算 SQNR 与 RTX PRO 6000 显存适配',
    highlights: ['激活离群值开关', '误差热力图与 SQNR', 'Blackwell FP8 / NVFP4'],
  },
  {
    id: 'speculative-decoding-sim',
    title: 'Speculative Decoding & DeepSeek MTP 步进验证器',
    shortTitle: '投机解码与 MTP',
    moduleId: 'mod4',
    track: 'inference',
    exportName: 'SpeculativeDecodingSim',
    fileHint: 'inference/SpeculativeDecodingSim.tsx',
    tagline: '动画演示 Draft 起草 -> Target 单次并行验证 -> 拒绝采样修正与最优前瞻步数 K* 曲线',
    highlights: ['逐 Token 接受/拒绝动画', '无损修正与 Bonus Token', '理论加速比曲线与 K*'],
  },
  {
    id: 'disagg-pd-moe-sim',
    title: 'PD 分离配比器 & MoE 专家负载均衡模拟器',
    shortTitle: 'PD 分离与 MoE EPLB',
    moduleId: 'mod4',
    track: 'inference',
    exportName: 'DisaggPdMoeSim',
    fileHint: 'inference/DisaggPdMoeSim.tsx',
    tagline: '计算 SLA 约束下最优 P:D GPU 配比，并模拟 Zipf 路由偏态与 DeepSeek EPLB 冗余专家均衡',
    highlights: ['KV Transfer NVLink vs RDMA', '最优 P:D 配比与 Goodput', 'MoE 热点专家与 EPLB'],
  },
  {
    id: 'training-memory-planner',
    title: '训练与后训练（Full / LoRA / QLoRA / GRPO）显存规划器',
    shortTitle: '训练与 GRPO 显存规划',
    moduleId: 'mod5',
    track: 'core',
    exportName: 'TrainingMemoryPlanner',
    fileHint: 'core/TrainingMemoryPlanner.tsx',
    tagline: '精细拆解权重、梯度、AdamW 优化器、激活与 GRPO Actor/Ref/Rollout 阶段显存占用',
    highlights: ['ZeRO-0/1/2/3 与重计算', 'GRPO 训推显存剖析', 'RTX PRO 6000 适配建议'],
  },
];

export function getSimulatorMeta(id: SimulatorId): SimulatorMeta | undefined {
  return SIMULATOR_CATALOG.find((s) => s.id === id);
}

// Automatically discover simulator components authored in ./widgets/**/*.tsx
// without touching files inside ./widgets/*
type WidgetModule = Record<string, ComponentType>;
const widgetModules = import.meta.glob<WidgetModule>('./widgets/**/*.tsx');

const lazyCache = new Map<SimulatorId, LazyExoticComponent<ComponentType>>();

function findWidgetLoader(meta: SimulatorMeta): (() => Promise<WidgetModule>) | undefined {
  for (const [modulePath, loader] of Object.entries(widgetModules)) {
    if (modulePath.endsWith(meta.fileHint) || modulePath.endsWith(`/${meta.exportName}.tsx`)) {
      return loader;
    }
  }
  return undefined;
}

export function isSimulatorAvailable(id: SimulatorId): boolean {
  const meta = getSimulatorMeta(id);
  if (!meta) return false;
  return Boolean(findWidgetLoader(meta));
}

export function getLazySimulator(id: SimulatorId): LazyExoticComponent<ComponentType> | null {
  if (lazyCache.has(id)) {
    return lazyCache.get(id)!;
  }
  const meta = getSimulatorMeta(id);
  if (!meta) return null;
  const loader = findWidgetLoader(meta);
  if (!loader) return null;

  const LazyComp = lazy(async () => {
    const mod = await loader();
    const Comp = mod[meta.exportName] ?? mod.default;
    if (!Comp) {
      throw new Error(`Simulator component "${meta.exportName}" not exported from ${meta.fileHint}`);
    }
    return { default: Comp };
  });

  lazyCache.set(id, LazyComp);
  return LazyComp;
}
