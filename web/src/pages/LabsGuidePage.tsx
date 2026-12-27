import { useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  Cloud,
  Cpu,
  ExternalLink,
  FlaskConical,
  Laptop,
  Layers,
  PlayCircle,
  Sparkles,
  Terminal,
  Zap,
} from 'lucide-react';
import type { HardwareTier, LessonLabTask, ModuleId } from '../types/curriculum';
import type { Route } from '../hooks/useRouter';
import {
  COLAB_NOTEBOOK_COUNT,
  GITHUB_REPO_URL,
  NOTEBOOK_CATALOG,
  RTX6000_NOTEBOOK_COUNT,
} from '../data/notebookCatalog';
import { CodeBlock } from '../components/CodeBlock';
import { LabTaskCard } from '../components/LabTaskCard';

export interface LabsGuidePageProps {
  initialTier?: 'all' | HardwareTier;
  isDark: boolean;
  onNavigate?: (route: Route) => void;
}

type GuideTab = 'all_nb' | 'colab_ultra' | 'rtx_pro_6000' | 'local_py';

interface IndexedPyLab extends LessonLabTask {
  moduleId: ModuleId;
  moduleLabel: string;
}

const LOCAL_PY_REGRESSION_LABS: IndexedPyLab[] = [
  // Mod 1 (10 pytest)
  {
    moduleId: 'mod1',
    moduleLabel: 'Mod 1 · 架构与量化估算 (test_mod1.py: 10 passed)',
    tier: 'mac',
    title: 'Lab 1.1 · Roofline & TTFT/TPOT 定量计算器',
    filePath: 'labs/01_llm_quant/lab1_1_roofline_calculator.py',
    command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_1_roofline_calculator.py',
    goal: '计算 Llama3-8B/70B、Qwen2.5-32B 与 DeepSeek-V3 在 RTX PRO 6000 (96GB, 1792 GB/s)、H100、B200、A100、L4、T4 上的算术强度、临界批大小 $B^*$ 与 TTFT/TPOT。',
    expectedSignal: '输出完整 Roofline 瓶颈矩阵与 RTX PRO 6000 96GB 部署评估；`test_mod1.py` 10 项测试全绿。',
  },
  {
    moduleId: 'mod1',
    moduleLabel: 'Mod 1 · 架构与量化估算 (test_mod1.py: 10 passed)',
    tier: 'mac',
    title: 'Lab 1.2 · 手写现代 Transformer 模块（RMSNorm / SwiGLU / RoPE / GQA / MLA）',
    filePath: 'labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
    command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
    goal: '从零用 PyTorch 实现现代核心组件并精确测量 DeepSeek MLA 相比 MHA 的 KV Cache 压缩比与矩阵吸收等价性。',
    expectedSignal: '验证 RoPE 相对位置不变性、DeepSeek MLA 56.89× KV 压缩比与矩阵吸收数值误差 < 1e-6。',
  },
  // Mod 2 (15 pytest)
  {
    moduleId: 'mod2',
    moduleLabel: 'Mod 2 · GPU 与算子编译 (test_mod2.py: 15 passed)',
    tier: 'mac',
    title: 'Lab 2.1 · 分块 FlashAttention-2 与 Online Softmax 数值验证',
    filePath: 'labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
    command: 'labs/.venv/bin/python labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
    goal: '在纯 PyTorch 中复现分块 Online Softmax，与 `F.scaled_dot_product_attention` 校验数值精度并统计 HBM IO 削减比。',
    expectedSignal: '与 SDPA 最大绝对误差 < 5e-7，N=1024 下 HBM IO 削减 3.57×；`test_mod2.py` 15 项测试全绿。',
  },
  {
    moduleId: 'mod2',
    moduleLabel: 'Mod 2 · GPU 与算子编译 (test_mod2.py: 15 passed)',
    tier: 'colab',
    title: 'Lab 2.2 · Triton Fused RMSNorm & Online Softmax GPU Kernel 脚本',
    filePath: 'labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py',
    command: 'python labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py --benchmark',
    goal: '在 NVIDIA GPU 上运行真实 Triton 融合内核并与 PyTorch Eager 对比有效显存带宽（Mac 支持 CPU 回退校验）。',
    expectedSignal: 'Triton 融合算子显著消除中间张量回写，有效带宽逼近硬件峰值。',
  },
  {
    moduleId: 'mod2',
    moduleLabel: 'Mod 2 · GPU 与算子编译 (test_mod2.py: 15 passed)',
    tier: 'gpu96',
    title: 'Lab 2.3 · torch.compile 与 CUDA Graph 消除 Decode Launch 开销',
    filePath: 'labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py',
    command: 'labs/.venv/bin/python labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py --cpu-demo',
    goal: '实测小 Batch Decode 步中 Eager vs `torch.compile(mode="reduce-overhead")` vs 显式 `torch.cuda.CUDAGraph` 的端到端延迟。',
    expectedSignal: 'Mac 上 `--cpu-demo` 冒烟通过；GPU 上去掉 `--cpu-demo` 即可实测静态图加速。',
  },
  // Mod 3 (8 pytest)
  {
    moduleId: 'mod3',
    moduleLabel: 'Mod 3 · 分布式 5D 并行 (test_mod3.py: 8 passed)',
    tier: 'mac',
    title: 'Lab 3.1 · Megatron Column/Row Tensor Parallel + Sequence Parallel 仿真',
    filePath: 'labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
    command: 'labs/.venv/bin/python labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
    goal: '从零验证 Megatron TP 与单卡前向/反向精确等价，并量化 SP 用 ReduceScatter+AllGather 节省 4× Norm/残差激活显存。',
    expectedSignal: 'TP 前向+反向梯度与单卡误差 < 1e-6；`test_mod3.py` 8 项测试全绿。',
  },
  {
    moduleId: 'mod3',
    moduleLabel: 'Mod 3 · 分布式 5D 并行 (test_mod3.py: 8 passed)',
    tier: 'mac',
    title: 'Lab 3.2 · 1F1B 流水线调度与 ZeRO-1/2/3 分片显存模拟器',
    filePath: 'labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py',
    command: 'labs/.venv/bin/python labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py',
    goal: '仿真 GPipe / 1F1B / Interleaved 气泡占比 $(p-1)/(m+p-1)$，验证 ZeRO-1/2/3 多步 PyTorch AdamW 精确等价。',
    expectedSignal: '输出完整调度时序及 ZeRO-0/1/2/3 单卡显存对比表，参数等价误差 0.00e+00。',
  },
  {
    moduleId: 'mod3',
    moduleLabel: 'Mod 3 · 分布式 5D 并行 (test_mod3.py: 8 passed)',
    tier: 'gpu96',
    title: 'Lab 3.3 · torch.distributed / NCCL 集合通信带宽脚本',
    filePath: 'labs/03_distributed/lab3_3_nccl_collectives_gpu.py',
    command: 'labs/.venv/bin/python labs/03_distributed/lab3_3_nccl_collectives_gpu.py --local-mp 2',
    goal: '实测 AllReduce、AllGather、ReduceScatter、AllToAll 在不同消息尺寸下的 `algbw` 与 `busbw`（多卡节点用 `torchrun --nproc_per_node=2`）。',
    expectedSignal: 'Mac 本地 `--local-mp 2` 走 Gloo 端到端跑通；多卡 GPU 自动启用 NCCL。',
  },
  // Mod 4 (19 pytest)
  {
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [专项] (test_mod4.py: 19 passed)',
    tier: 'mac',
    title: 'Lab 4.1 · Continuous Batching 与 Chunked Prefill 调度引擎对比',
    filePath: 'labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
    goal: '同流对比 Static / Continuous / Chunked Prefill 的 TTFT、P99 ITL 与 SLA Goodput。',
    expectedSignal: 'Chunked Prefill (budget=512) 将 P99 ITL 削减 6.89×（372.0ms → 54.0ms），Goodput 0.61 → 3.32 req/s。',
  },
  {
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [专项] (test_mod4.py: 19 passed)',
    tier: 'mac',
    title: 'Lab 4.2 · PagedAttention 真实算子 + SGLang RadixAttention 前缀树',
    filePath: 'labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
    goal: '实现 BlockAllocator、RefCnt/CoW、真实 GQA 分页注意力与支持级联 LRU 淘汰的 RadixPrefixCache。',
    expectedSignal: 'PagedAttention 误差 < 5.1e-7，多轮前缀零拷贝复用全绿。',
  },
  {
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [专项] (test_mod4.py: 19 passed)',
    tier: 'mac',
    title: 'Lab 4.3 · SmoothQuant / W4A16 AWQ / DeepSeek 块级 FP8 量化实现',
    filePath: 'labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
    goal: '验证含激活离群值线性层的 SmoothQuant、分组 W4A16 AWQ 与块缩放 FP8 E4M3FN。',
    expectedSignal: 'SmoothQuant +13.3 dB SQNR，AWQ MSE 降 5.07×，DeepSeek 块级 FP8 +2.6 dB。',
  },
  {
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [专项] (test_mod4.py: 19 passed)',
    tier: 'mac',
    title: 'Lab 4.4 · 严格无损 Speculative Decoding 与卡方检验',
    filePath: 'labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
    goal: '验证 Leviathan/Chen 无损拒绝采样与 `DeepSeekStyleMTPHead`。',
    expectedSignal: '1-token (p=0.49) 与 2-token (p=0.96) 分布一致性检验全过。',
  },
  {
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [专项] (test_mod4.py: 19 passed)',
    tier: 'mac',
    title: 'Lab 4.5 · PD 分离配比模型 & MoE EPLB 冗余专家均衡',
    filePath: 'labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
    goal: '求解 RAG vs CoT 的 P:D 最优卡数配比并验证 EPLB 降低 Zipf 路由偏态。',
    expectedSignal: 'MLA 加速 KV 传输 4.3×，EPLB 负载不均衡 5.14× → 1.01×；`test_mod4.py` 19 项测试全绿。',
  },
  {
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [专项] (test_mod4.py: 19 passed)',
    tier: 'colab',
    title: 'Colab CLI · 7B 量化、KV Cache 与 torch.compile 快速脚本',
    filePath: 'labs/04_inference_opt/colab_inference_quickstart.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/colab_inference_quickstart.py --dry-run',
    goal: 'Colab 命令行快速验证脚本（交互式可视化体验请优先使用 NB 4.6）。',
    expectedSignal: 'Mac 本地 `--dry-run` 预览完整实验计划；Colab 上加 `--load-in-4bit` 实测。',
  },
  {
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [专项] (test_mod4.py: 19 passed)',
    tier: 'gpu96',
    title: 'RTX PRO 6000 CLI · vLLM V1 & SGLang 96GB 流式压测工具',
    filePath: 'labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-32b-fp8',
    goal: '打印 96GB 显存预算与 vLLM/SGLang 消融命令，或对接线上端点跑 SSE 并发压测导出 CSV。',
    expectedSignal: '输出完整显存预算与可复制启动命令（交互式 CDF 分析见 NB 4.7）。',
  },
  // Mod 5 (8 pytest)
  {
    moduleId: 'mod5',
    moduleLabel: 'Mod 5 · 训练与 RL 后训练 (test_mod5.py: 8 passed)',
    tier: 'mac',
    title: 'Lab 5.1 · LoRA 无损权重合并、NF4 与 Activation Checkpointing',
    filePath: 'labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py',
    command: 'labs/.venv/bin/python labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py',
    goal: '验证 LoRA 无损合并、QLoRA NF4 码本与 `saved_tensors_hooks` 检查点梯度精确等价。',
    expectedSignal: 'NF4 0.9959 余弦相似度 / 6.74× 压缩；Checkpointing 省 8.11× 激活显存且梯度误差 0.00e+00。',
  },
  {
    moduleId: 'mod5',
    moduleLabel: 'Mod 5 · 训练与 RL 后训练 (test_mod5.py: 8 passed)',
    tier: 'mac',
    title: 'Lab 5.2 · DeepSeek GRPO 强化学习后训练核心实现',
    filePath: 'labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
    command: 'labs/.venv/bin/python labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
    goal: '验证 GRPO 组内相对优势归一化、非负 Schulman KL 与端到端玩具 RL 收敛。',
    expectedSignal: 'Reward 0.148 → 0.803；`test_mod5.py` 8 项测试全绿。',
  },
  {
    moduleId: 'mod5',
    moduleLabel: 'Mod 5 · 训练与 RL 后训练 (test_mod5.py: 8 passed)',
    tier: 'gpu96',
    title: 'Lab 5.3 · FSDP2 / QLoRA / GRPO 训练配方 CLI（配套 NB 5.2）',
    filePath: 'labs/05_training_rl/train_fsdp2_grpo_gpu.py',
    command: 'labs/.venv/bin/python labs/05_training_rl/train_fsdp2_grpo_gpu.py --preset cpu_smoke',
    goal: '支持 5 档显存预设与 PyTorch FSDP2 (`fully_shard`) 实战配方（配套 `lab5_3_rtx_pro_6000_training_recipe.md`）。',
    expectedSignal: 'Mac 本地 `--preset cpu_smoke` 秒级冒烟通过；96GB 服务器切至 `rtx_pro_6000_96gb_qlora_32b`。',
  },
];

const VALIDATE_AND_PYTEST_SNIPPET = `# 1. 隔离冷启动验证任意 Notebook（拷贝至 /tmp/nb_isolated_*，检查零 TODO、零本地依赖、PNG 输出与全部 assert！）
cd /Users/lin/Desktop/ai-infra
labs/.venv/bin/python labs/tools/validate_notebooks.py labs/notebooks/*.ipynb

# 2. 如需重跑并回写最新图表输出到 .ipynb：
labs/.venv/bin/python labs/tools/validate_notebooks.py --save-executed labs/notebooks/04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb

# 3. 本地 Mac 3 秒全量回归验证（保留全部 60 项 pytest：Mod1:10 · Mod2:15 · Mod3:8 · Mod4:19 · Mod5:8）
labs/.venv/bin/pytest labs -v`;

const RTX6000_NOTEBOOK_SNIPPET = `# 在你的个人 NVIDIA RTX PRO 6000 (96GB Blackwell, SM120) 服务器上运行 3 份专属 Notebook：
# 1. 拉取仓库并启动 JupyterLab（运行 03_3 / 04_7 / 05_2 专属 Notebook）
git clone https://github.com/KurisuZhang/ai-infra-learning.git && cd ai-infra-learning
pip install -U jupyterlab matplotlib transformers accelerate "vllm>=0.8.0" "sglang[all]" flashinfer-python
jupyter lab labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb

# 2. 或直接命令行查看 96GB 显存预算并启动 vLLM V1 并发压测：
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-72b-fp8
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py \\
  --benchmark --base-url http://127.0.0.1:8000 \\
  --model Qwen/Qwen2.5-72B-Instruct-FP8 --concurrency 16 --num-requests 64 --csv-out bench_rtx6000.csv`;

function initialTabFromTier(tier?: 'all' | HardwareTier): GuideTab {
  if (tier === 'colab') return 'colab_ultra';
  if (tier === 'gpu96') return 'rtx_pro_6000';
  if (tier === 'mac') return 'local_py';
  return 'all_nb';
}

export function LabsGuidePage({
  initialTier = 'all',
  isDark,
  onNavigate,
}: LabsGuidePageProps) {
  const [activeTab, setActiveTab] = useState<GuideTab>(() => initialTabFromTier(initialTier));
  const [moduleFilter, setModuleFilter] = useState<'all' | ModuleId>('all');

  useEffect(() => {
    setActiveTab(initialTabFromTier(initialTier));
  }, [initialTier]);

  const filteredNotebooks = useMemo(() => {
    return NOTEBOOK_CATALOG.filter((nb) => {
      if (activeTab === 'colab_ultra' && nb.runtimeTier !== 'colab_ultra') return false;
      if (activeTab === 'rtx_pro_6000' && nb.runtimeTier !== 'rtx_pro_6000') return false;
      if (moduleFilter !== 'all' && nb.moduleId !== moduleFilter) return false;
      return true;
    });
  }, [activeTab, moduleFilter]);

  const filteredPyLabs = useMemo(() => {
    return LOCAL_PY_REGRESSION_LABS.filter((lab) => {
      if (moduleFilter !== 'all' && lab.moduleId !== moduleFilter) return false;
      return true;
    });
  }, [moduleFilter]);

  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6 py-10 space-y-10">
      {/* Hero Header */}
      <header className="border-b border-paper-border dark:border-night-border pb-8">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 dark:bg-amber-950/60 border border-amber-300/80 dark:border-amber-700/60 px-3 py-1 font-mono text-xs font-semibold text-amber-900 dark:text-amber-200">
            <PlayCircle className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400" />
            <span>COLAB ULTRA FIRST · 16 EXPLANATORY NOTEBOOKS</span>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 dark:bg-emerald-950/50 border border-emerald-200 dark:border-emerald-800/60 px-3 py-1 font-mono text-[11px] font-semibold text-emerald-800 dark:text-emerald-300 tabular-nums">
            <CheckCircle2 className="w-3.5 h-3.5" />
            <span>13 Colab 一键运行 · 3 RTX PRO 6000 专属 · 60/60 pytest 回归底座</span>
          </span>
        </div>

        <div className="mt-4 flex flex-wrap items-end justify-between gap-4">
          <div className="max-w-4xl">
            <h1 className="font-serif text-3xl sm:text-4xl font-bold tracking-tight text-ink dark:text-white">
              Colab Ultra 优先 · 16 份说明型 Notebook 实验体系
            </h1>
            <p className="mt-2.5 text-sm sm:text-[15px] leading-[1.8] text-ink-muted dark:text-slate-300">
              所有核心实验已全面升级为{' '}
              <strong className="font-semibold text-ink dark:text-slate-100">
                100% 独立单文件、预执行带图、零 TODO 完整答案
              </strong>{' '}
              的说明型 Jupyter Notebook（<code className="font-mono text-xs">.ipynb</code>）：每份均内置{' '}
              <code className="font-mono text-xs"># ★ 重点 [1/N]</code> 逐段高亮剖析、实测对比理论 Roofline 的{' '}
              <code className="font-mono text-xs">matplotlib</code> 组图、Colab{' '}
              <code className="font-mono text-xs">#@param</code> 零代码 Break-It 消融开关与自动化{' '}
              <code className="font-mono text-xs">assert</code> 自检；同时完整保留本地 60 项{' '}
              <code className="font-mono text-xs">pytest</code> 快速回归底座！
            </p>
          </div>
          <a
            href={`${GITHUB_REPO_URL}/tree/main/labs/notebooks`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated hover:border-indigo-400 dark:hover:border-cyan-500 px-3.5 py-2 text-xs font-semibold text-ink dark:text-slate-100 transition-colors"
          >
            <span>GitHub 查看全部 Notebook</span>
            <ExternalLink className="w-3.5 h-3.5 text-ink-faint dark:text-slate-400" />
          </a>
        </div>

        {/* Hardware Tiering Decision Matrix (Colab Ultra vs RTX PRO 6000 vs Local Pytest) */}
        <div className="mt-7 overflow-hidden rounded-2xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-paper-border dark:border-night-border bg-paper-subtle/70 dark:bg-night-subtle/70 px-5 py-3">
            <div className="flex items-center gap-2 text-xs font-semibold text-ink dark:text-slate-100">
              <Layers className="w-4 h-4 text-indigo-600 dark:text-cyan-400" />
              <span>硬件分层决策表：为何 13 份首选 Colab Ultra，3 份留给 RTX PRO 6000 (96GB)？</span>
            </div>
            <span className="font-mono text-[11px] text-ink-faint dark:text-slate-400">
              Repo: KurisuZhang/ai-infra-learning
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-paper-border dark:border-night-border bg-paper/60 dark:bg-night/50 text-ink dark:text-slate-200">
                  <th className="px-4 py-3 font-semibold whitespace-nowrap">运行档位</th>
                  <th className="px-4 py-3 font-semibold whitespace-nowrap">数量与覆盖</th>
                  <th className="px-4 py-3 font-semibold">默认硬件与模型配置</th>
                  <th className="px-4 py-3 font-semibold">为何归入本档位（工程边界）</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-paper-border/70 dark:divide-night-border/70 text-ink-muted dark:text-slate-300">
                <tr className="hover:bg-amber-50/35 dark:hover:bg-amber-950/15 transition-colors">
                  <td className="px-4 py-3.5 whitespace-nowrap">
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 dark:border-amber-700/70 bg-amber-50 dark:bg-amber-950/60 px-2.5 py-0.5 font-semibold text-amber-900 dark:text-amber-200">
                      <Cloud className="w-3 h-3" />
                      Colab Ultra 优先
                    </span>
                  </td>
                  <td className="px-4 py-3.5 font-mono font-bold text-amber-800 dark:text-amber-300 whitespace-nowrap">
                    {COLAB_NOTEBOOK_COUNT} 份 .ipynb
                  </td>
                  <td className="px-4 py-3.5">
                    默认适配 <strong className="text-ink dark:text-slate-100">L4 (24GB) / A100 (40GB)</strong>，使用 <code className="font-mono text-[11px]">Qwen2.5-0.5B/1.5B</code> 秒级实跑；提供 <code className="font-mono text-[11px]">#@param</code> 一键升至 <code className="font-mono text-[11px]">7B/14B</code>（A100 80GB / H100）。
                  </td>
                  <td className="px-4 py-3.5">
                    覆盖 100% 架构、Triton/FlashAttention、CUDA Graph、TP/SP/PP/ZeRO、全部 6 大推理核心算法（含独立 <code className="font-mono text-[11px]">vllm</code> 消融 <code className="font-mono text-[11px]">04_6</code>）与 LoRA/GRPO，点一下 <strong className="text-amber-800 dark:text-amber-300">Open in Colab</strong> 零配置开跑！
                  </td>
                </tr>
                <tr className="hover:bg-indigo-50/35 dark:hover:bg-violet-950/15 transition-colors">
                  <td className="px-4 py-3.5 whitespace-nowrap">
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-300 dark:border-violet-700/70 bg-indigo-50 dark:bg-violet-950/60 px-2.5 py-0.5 font-semibold text-indigo-900 dark:text-violet-200">
                      <Cpu className="w-3 h-3" />
                      RTX PRO 6000 专属
                    </span>
                  </td>
                  <td className="px-4 py-3.5 font-mono font-bold text-indigo-700 dark:text-violet-300 whitespace-nowrap">
                    {RTX6000_NOTEBOOK_COUNT} 份 .ipynb
                  </td>
                  <td className="px-4 py-3.5">
                    <strong className="text-ink dark:text-slate-100">96GB GDDR7 Blackwell (SM120)</strong>；单卡 72B-FP8 / 32B-BF16 / 32B QLoRA + <code className="font-mono text-[11px]">verl</code> GRPO 与多卡 NCCL。
                  </td>
                  <td className="px-4 py-3.5">
                    精准隔离 Colab 无法复现的 3 类重型场景：<code className="font-mono text-[11px]">03_3</code>（多卡 NVLink/P2P 集合通信）、<code className="font-mono text-[11px]">04_7</code>（单卡 96GB 72B-FP8 + SM120 NVFP4 + 并发 SSE）、<code className="font-mono text-[11px]">05_2</code>（32B HybridEngine 防 Colab 40GB OOM）。
                  </td>
                </tr>
                <tr className="hover:bg-teal-50/35 dark:hover:bg-emerald-950/15 transition-colors">
                  <td className="px-4 py-3.5 whitespace-nowrap">
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-300 dark:border-emerald-700/70 bg-teal-50 dark:bg-emerald-950/60 px-2.5 py-0.5 font-semibold text-teal-800 dark:text-emerald-300">
                      <Laptop className="w-3 h-3" />
                      本地 .py 回归底座
                    </span>
                  </td>
                  <td className="px-4 py-3.5 font-mono font-bold text-teal-700 dark:text-emerald-400 whitespace-nowrap">
                    18 脚本 · 60 pytest
                  </td>
                  <td className="px-4 py-3.5">
                    本地 Mac (Python 3.12 + PyTorch 2.16 CPU/MPS) 预装 <code className="font-mono text-[11px]">labs/.venv</code>，3 秒跑完 60 项数值/分布/SLA 单元测试。
                  </td>
                  <td className="px-4 py-3.5">
                    不依赖任何 GPU 配额的离线算法真相源，配合 <code className="font-mono text-[11px]">validate_notebooks.py</code> 隔离冷启动检查保障全部 16 份 Notebook 零报错可复现。
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </header>

      {/* Verification & Launch Snippets */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div>
          <div className="flex items-center gap-2 text-sm font-bold text-ink dark:text-white mb-1">
            <Terminal className="w-4 h-4 text-teal-600 dark:text-emerald-400" />
            <span>Notebook 隔离质检 + 60 项本地 pytest 一键回归</span>
          </div>
          <CodeBlock
            code={VALIDATE_AND_PYTEST_SNIPPET}
            language="bash"
            filename="verify_notebooks_and_pytest.sh"
            isDark={isDark}
            compact
          />
        </div>

        <div>
          <div className="flex items-center gap-2 text-sm font-bold text-ink dark:text-white mb-1">
            <Sparkles className="w-4 h-4 text-indigo-600 dark:text-cyan-400" />
            <span>RTX PRO 6000 (96GB Blackwell) 专属 Notebook 启动</span>
          </div>
          <CodeBlock
            code={RTX6000_NOTEBOOK_SNIPPET}
            language="bash"
            filename="rtx_pro_6000_notebooks.sh"
            isDark={isDark}
            compact
          />
        </div>
      </section>

      {/* Main Interactive Directory */}
      <section className="space-y-5 pt-6 border-t border-paper-border dark:border-night-border">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-serif text-2xl font-bold text-ink dark:text-white">
              {activeTab === 'local_py'
                ? `本地 .py 回归底座（${filteredPyLabs.length} 项脚本 · 60 pytest）`
                : `说明型 Notebook 实验目录（显示 ${filteredNotebooks.length} / ${NOTEBOOK_CATALOG.length} 份）`}
            </h2>
            <p className="mt-1 text-xs text-ink-muted dark:text-slate-400">
              {activeTab === 'local_py'
                ? '适合离线单步调试与 pytest 回归验证；推荐优先使用上方带图表和 #@param 交互的 Notebook 体系。'
                : '每份 Colab Notebook 均支持一键 Open in Colab 运行，并附带 ★ 重点剖析、#@param 消融建议与配套课程直达。'}
            </p>
          </div>

          {/* 4 Primary Tabs */}
          <div className="inline-flex flex-wrap rounded-xl border border-paper-border dark:border-night-border bg-white dark:bg-night-elevated p-1 shadow-xs">
            {(
              [
                ['all_nb', `全部 Notebook (${NOTEBOOK_CATALOG.length})`],
                ['colab_ultra', `Colab Ultra 一键运行 (${COLAB_NOTEBOOK_COUNT})`],
                ['rtx_pro_6000', `RTX PRO 6000 专属 (${RTX6000_NOTEBOOK_COUNT})`],
                ['local_py', '本地 .py 回归底座 (60 pytest)'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setActiveTab(key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                  activeTab === key
                    ? key === 'colab_ultra'
                      ? 'bg-amber-500 text-white dark:text-slate-950'
                      : key === 'rtx_pro_6000'
                        ? 'bg-indigo-700 dark:bg-violet-500 text-white'
                        : 'bg-indigo-700 dark:bg-cyan-500 text-white dark:text-slate-950'
                    : 'text-ink-muted dark:text-slate-400 hover:text-ink dark:hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Module Filter Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              ['all', '全部模块'],
              ['mod1', 'Mod 1 · 架构与估算 (2 NB)'],
              ['mod2', 'Mod 2 · GPU 与算子 (2 NB)'],
              ['mod3', 'Mod 3 · 分布式并行 (3 NB)'],
              ['mod4', 'Mod 4 · 推理优化 [核心专项 · 7 NB]'],
              ['mod5', 'Mod 5 · 训练与 GRPO (2 NB)'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setModuleFilter(id)}
              className={`inline-flex items-center gap-1 rounded-full px-3 py-1 text-xs font-medium transition-colors ${
                moduleFilter === id
                  ? id === 'mod4'
                    ? 'bg-amber-500 text-white dark:text-slate-950'
                    : 'bg-ink dark:bg-slate-100 text-white dark:text-slate-950'
                  : 'bg-paper-subtle dark:bg-night-subtle text-ink-muted dark:text-slate-300 hover:bg-paper-border/70 dark:hover:bg-night-border'
              }`}
            >
              {id === 'mod4' && <Zap className="w-3 h-3" />}
              <span>{label}</span>
            </button>
          ))}
        </div>

        {/* Notebook Cards OR Local .py Cards */}
        {activeTab === 'local_py' ? (
          <div className="space-y-4">
            {filteredPyLabs.map((lab) => (
              <div key={lab.filePath} className="space-y-1">
                <div className="flex items-center gap-2 px-1 text-[11px] font-mono font-semibold text-ink-faint dark:text-slate-400">
                  <FlaskConical className="w-3 h-3 text-teal-600 dark:text-emerald-400" />
                  <span>{lab.moduleLabel}</span>
                </div>
                <LabTaskCard lab={lab} />
              </div>
            ))}
          </div>
        ) : filteredNotebooks.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-paper-border dark:border-night-border py-12 text-center text-sm text-ink-muted dark:text-slate-400">
            当前筛选条件下无对应 Notebook（提示：Mod 1 / Mod 2 全部在 Colab Ultra 档位，RTX PRO 6000 专属位于 Mod 3 / Mod 4 / Mod 5）。
          </div>
        ) : (
          <div className="space-y-5">
            {filteredNotebooks.map((nb) => (
              <div key={nb.id} className="space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] font-mono">
                  <div className="flex items-center gap-2 font-semibold text-ink-faint dark:text-slate-400">
                    <CheckCircle2
                      className={`w-3.5 h-3.5 ${
                        nb.runtimeTier === 'colab_ultra'
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-indigo-600 dark:text-violet-400'
                      }`}
                    />
                    <span>{nb.moduleLabel}</span>
                    <span className="text-ink-faint/60">·</span>
                    <span className="text-ink-muted dark:text-slate-300">
                      {nb.defaultGpuProfile}
                    </span>
                    <span className="hidden sm:inline text-ink-faint/60">·</span>
                    <span className="hidden sm:inline text-teal-700 dark:text-emerald-400">
                      {nb.defaultModel}
                    </span>
                  </div>
                  <span className="text-[10.5px] text-ink-faint dark:text-slate-400">
                    {nb.whyThisTier}
                  </span>
                </div>
                <LabTaskCard
                  lab={nb}
                  onOpenLesson={
                    onNavigate
                      ? () => onNavigate({ page: 'lesson', lessonId: nb.linkedLessonId })
                      : undefined
                  }
                />
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
