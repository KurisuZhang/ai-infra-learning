import type { LessonLabTask, ModuleId, NotebookRuntimeTier } from '../types/curriculum';

export const GITHUB_REPO_URL = 'https://github.com/KurisuZhang/ai-infra-learning';
export const GITHUB_BRANCH = 'main';

export function buildGithubNotebookUrl(filename: string): string {
  return `${GITHUB_REPO_URL}/blob/${GITHUB_BRANCH}/labs/notebooks/${filename}`;
}

export function buildColabNotebookUrl(filename: string): string {
  return `https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/${GITHUB_BRANCH}/labs/notebooks/${filename}`;
}

export interface NotebookCatalogEntry extends LessonLabTask {
  id: string;
  filename: string;
  moduleId: ModuleId;
  moduleLabel: string;
  linkedLessonId: string;
  runtimeTier: NotebookRuntimeTier;
  defaultGpuProfile: string;
  defaultModel: string;
  whyThisTier: string;
  notebookPath: string;
  githubUrl: string;
}

function makeNotebook(
  entry: Omit<NotebookCatalogEntry, 'notebookPath' | 'githubUrl' | 'colabUrl'> & {
    colabEnabled: boolean;
  },
): NotebookCatalogEntry {
  const { colabEnabled, ...rest } = entry;
  return {
    ...rest,
    notebookPath: `labs/notebooks/${entry.filename}`,
    githubUrl: buildGithubNotebookUrl(entry.filename),
    colabUrl: colabEnabled ? buildColabNotebookUrl(entry.filename) : undefined,
  };
}

export const NOTEBOOK_CATALOG: NotebookCatalogEntry[] = [
  // ============================================================================
  // Module 1 (2 Colab Ultra)
  // ============================================================================
  makeNotebook({
    id: 'nb-01-1',
    filename: '01_1_roofline_and_gpu_telemetry.ipynb',
    moduleId: 'mod1',
    moduleLabel: 'Mod 1 · 架构与量化估算',
    linkedLessonId: 'mod1-roofline',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'FP16/BF16 GEMM + 70B Roofline',
    whyThisTier: '单卡 L4/A100 即可在 30 秒内实测真实 GEMM TFLOPS 与 HBM Streaming 带宽并直接投射到 Roofline 曲线上。',
    title: 'NB 1.1 · Roofline 量化模型与真实 GPU 带宽/算力微基准',
    filePath: 'labs/01_llm_quant/lab1_1_roofline_calculator.py',
    command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_1_roofline_calculator.py',
    goal: '在 Colab L4/A100 上用 `torch.cuda.Event` 实测 HBM 拷贝带宽与不同 Batch 矩阵乘算力，把真实测量点叠加在理论 Roofline 折线上，并输出 RTX PRO 6000 (96GB) 部署矩阵。',
    expectedSignal: '清晰看到 Batch 跨过临界点 $B^*$ 时从 Memory-Bound 跃迁至 Compute-Bound，且实测带宽严格满足物理上限约束。',
    keyHighlights: [
      '实测 GPU 真实 Streaming HBM BW 与 Tensor Core GEMM 拐点',
      '对比 W4A16（降 $B^*$ 4×）与 FP8（算力带宽同翻倍）的 Roofline 移动轨迹',
      '一键生成 Llama-3.3-70B / Qwen2.5-32B 在 RTX PRO 6000 96GB 的显存与吞吐账本',
    ],
    ablationTip: '将 `#@param BATCH_SIZE` 从 1 拖到 256 并切换 `PRECISION` (BF16/FP8/W4A16)，观察实测/映射点如何跨过硬件 Ridge Point。',
  }),
  makeNotebook({
    id: 'nb-01-2',
    filename: '01_2_modern_llm_blocks_and_mla.ipynb',
    moduleId: 'mod1',
    moduleLabel: 'Mod 1 · 架构与量化估算',
    linkedLessonId: 'mod1-kv-attention-evolution',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'Qwen/Qwen2.5-0.5B + DeepSeek MLA',
    whyThisTier: '轻量级实测 Qwen2.5 真实 GQA/RoPE 维度，并在单卡毫秒级验证 DeepSeek MLA 56.89× KV 压缩与矩阵吸收精确等价。',
    title: 'NB 1.2 · 现代 LLM 核心积木、RoPE 与 DeepSeek MLA 矩阵吸收',
    filePath: 'labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
    command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
    goal: '完整实现 RMSNorm、SwiGLU、RoPE、GQA 与 DeepSeek-V3 MLA（含解耦 RoPE 与矩阵吸收），同时检查真实 `Qwen/Qwen2.5-0.5B` 权重张量形状与长上下文 KV Cache 增长曲线。',
    expectedSignal: 'MLA 矩阵吸收前向误差 `< 1e-6`，相比 MHA 实现 `56.89×` KV Cache 压缩，并输出 4K–128K 显存对比图。',
    keyHighlights: [
      '逐行剖析 `Qwen/Qwen2.5-0.5B` 真实 `q_proj` vs `k_proj/v_proj` GQA 维度压缩',
      '手写 DeepSeek MLA 低秩潜向量 $c_t^{KV}$ 与 Weight Absorption 等价证明',
      '可视化 MHA → GQA → MLA 在 128K 上下文下的显存雪崩缓解曲线',
    ],
    ablationTip: '修改 `#@param CONTEXT_LEN`（4K → 128K）并切换 `MLA_LATENT_DIM`，直观看见为何长上下文时代 KV Cache 会碾压模型权重。',
  }),

  // ============================================================================
  // Module 2 (2 Colab Ultra)
  // ============================================================================
  makeNotebook({
    id: 'nb-02-1',
    filename: '02_1_flash_attention_triton_profiler.ipynb',
    moduleId: 'mod2',
    moduleLabel: 'Mod 2 · GPU 与算子编译',
    linkedLessonId: 'mod2-flash-attention',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'FlashAttention-2 + Triton Kernels',
    whyThisTier: 'Colab L4/A100 原生支持 Triton 编译、`triton.testing.do_bench`、`kernel.asm["ptx"]` 与 `torch.profiler` 峰值显存录制。',
    title: 'NB 2.1 · FlashAttention-2 分块、Triton 融合算子与 GPU Profiler',
    filePath: 'labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
    command: 'labs/.venv/bin/python labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
    goal: '从分块 Online Softmax 与 Causal Block Skipping 到真实 `@triton.jit` 融合 RMSNorm/Softmax 内核，结合 `torch.cuda.memory._record_memory_history()` 实测消除 $O(N^2)$ HBM 访存。',
    expectedSignal: '分块 FlashAttention 与 SDPA 误差 `< 1e-5`（$N=1024$ 削减 3.57× HBM IO）；GPU 模式下实测 Triton 带宽逼近 HBM 峰值并打印 PTX 汇编片段。',
    keyHighlights: [
      '分块 Online Softmax 延迟归一化与 Causal 下三角跳过精确计数',
      '真实 `@triton.jit` 融合算子 + `do_bench` 有效带宽 + `asm["ptx"]` 窥视',
      'Naive $O(N^2)$ 显存峰值 vs SDPA/FlashAttention 实测对比四联图',
    ],
    ablationTip: '勾选 `#@param DISABLE_TILING_COMPARE` 与关闭 `ENABLE_CAUSAL_SKIP`，立即在图表中观测 $O(N^2)$ HBM 读写爆炸与耗时陡增。',
  }),
  makeNotebook({
    id: 'nb-02-2',
    filename: '02_2_torch_compile_and_cuda_graph.ipynb',
    moduleId: 'mod2',
    moduleLabel: 'Mod 2 · GPU 与算子编译',
    linkedLessonId: 'mod2-triton-compile-cudagraph',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'MiniDecodeBlock / Qwen2.5 Decode',
    whyThisTier: '单卡 L4/A100 可直接复现小 Batch Decode 下 Python CPU Launch 开销瓶颈，并对比 Eager / `torch.compile` / 显式 CUDA Graph。',
    title: 'NB 2.2 · torch.compile 与 CUDA Graph 消灭 Decode Launch 气泡',
    filePath: 'labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py',
    command: 'labs/.venv/bin/python labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py --cpu-demo',
    goal: '用 `torch.profiler` 拆解小 Batch Decode 的 CPU Dispatch 时间占比，对比 Eager、`torch.compile(mode="reduce-overhead")` 与显式 `torch.cuda.CUDAGraph` 静态图重放延迟。',
    expectedSignal: '画出 CPU Launch 气泡瀑布图与不同 Batch 下的端到端加速比曲线，直观理解为何 vLLM V1 必须采用分段 CUDA Graph。',
    keyHighlights: [
      'Eager vs `torch.compile(reduce-overhead)` vs 显式 `torch.cuda.CUDAGraph` 同台计时',
      '`torch.profiler` 量化 Python Dispatch 气泡在小 Batch Decode 中的占比',
      'Batch Size 扫描揭示静态图收益随算子颗粒度变大而递减的拐点',
    ],
    ablationTip: '调节 `#@param BATCH_SIZE`（1 → 64）与 `NUM_LAYERS`，观察 Batch=1 时 CUDA Graph 的惊人提速如何在大 Batch 时被真实算力掩盖。',
  }),

  // ============================================================================
  // Module 3 (2 Colab Ultra + 1 RTX PRO 6000 Exclusive)
  // ============================================================================
  makeNotebook({
    id: 'nb-03-1',
    filename: '03_1_tensor_sequence_and_ring_parallel.ipynb',
    moduleId: 'mod3',
    moduleLabel: 'Mod 3 · 分布式 5D 并行',
    linkedLessonId: 'mod3-tp-sp-cp',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'Megatron TP/SP + RingAttention',
    whyThisTier: '单卡/CPU 即可完整复现 Megatron Column/RowParallel 梯度等价、SP 4× 激活节省与 RingAttention 分块精确注意力。',
    title: 'NB 3.1 · 张量并行 TP、序列并行 SP 与上下文并行 RingAttention',
    filePath: 'labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
    command: 'labs/.venv/bin/python labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
    goal: '从零手写 ColumnParallel/RowParallel SwiGLU 与 GQA 验证前向+反向梯度 `< 1e-6` 等价，证明 SP 将 AllReduce 拆为 ReduceScatter+AllGather 零额外通信字节且降 4× 激活显存，并实现 RingAttention 在线拼接。',
    expectedSignal: 'TP 前反向误差 `< 1e-6`，RingAttention 与全局 Causal Attention 数值完全等价，并绘制 NVLink vs RDMA 下 TP 通信开销占比图。',
    keyHighlights: [
      'Megatron TP 仅用每层 2 次 AllReduce 保持前向与梯度完全数学等价',
      'SP 将 AllReduce 拆解为 ReduceScatter + AllGather：0 额外字节换 4× 激活显存削减',
      'RingAttention + Zig-Zag Causal 负载均衡突破单卡百万上下文上限',
    ],
    ablationTip: '切换 `#@param INTERCONNECT`（NVLink 900GB/s vs RDMA 50GB/s）并拉高 `TP_SIZE`，亲眼见证跨节点拉大 TP 的通信雪崩。',
  }),
  makeNotebook({
    id: 'nb-03-2',
    filename: '03_2_pipeline_1f1b_and_zero_fsdp.ipynb',
    moduleId: 'mod3',
    moduleLabel: 'Mod 3 · 分布式 5D 并行',
    linkedLessonId: 'mod3-pp-zero-5d',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: '1F1B/DualPipe + ZeRO-1/2/3',
    whyThisTier: '精确仿真流水线调度甘特图与多步 PyTorch ZeRO-1/2/3 分片 AdamW 等价性，无需多机即可吃透 5D 并行规划数学。',
    title: 'NB 3.2 · 1F1B / DualPipe 流水线气泡与 ZeRO / FSDP2 显存拆解',
    filePath: 'labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py',
    command: 'labs/.venv/bin/python labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py',
    goal: '绘制 GPipe、1F1B、Interleaved 1F1B 与 DualPipe 调度甘特图对比气泡占比与激活峰值，并运行真实多步 PyTorch ZeRO-1/2/3 优化器分片验证 `0.00e+00` 参数等价。',
    expectedSignal: '输出完整甘特对比图与 $16\\Psi$ 静态显存按 Stage 分片曲线，多步训练权重与单卡完全一致。',
    keyHighlights: [
      'GPipe vs 1F1B vs Interleaved vs DualPipe 气泡公式与可视化甘特图',
      '真实 PyTorch 多步 AdamW 验证 ZeRO-1/2/3 与单卡训练误差 `0.00e+00`',
      '70B 模型 8 卡 1.02TB → 130GB 单卡显存拆解与 5D 并行决策树',
    ],
    ablationTip: '调节 `#@param NUM_MICROBATCHES`（4 → 32）与 `PP_STAGES`，观察 1F1B 气泡 $(p-1)/(m+p-1)$ 与峰值激活如何同时被压缩。',
  }),
  makeNotebook({
    id: 'nb-03-3',
    filename: '03_3_nccl_collectives_rtx6000.ipynb',
    moduleId: 'mod3',
    moduleLabel: 'Mod 3 · 分布式 5D 并行',
    linkedLessonId: 'mod3-interconnect-collectives',
    tier: 'gpu96',
    runtimeTier: 'rtx_pro_6000',
    colabEnabled: false,
    defaultGpuProfile: 'RTX PRO 6000 多卡 / 本地工作站',
    defaultModel: 'NCCL AllReduce / AllToAll 压测',
    whyThisTier: 'Colab 单卡虚拟环境无法测量真实多卡 NCCL NVLink / PCIe P2P 集合通信带宽与拓扑跳数，需在多卡 RTX PRO 6000 / 服务器节点实测（无多卡时自动运行 Gloo + 理论 BusBW 曲线）。',
    title: 'NB 3.3 · 多卡 NCCL 集合通信带宽压测（AllReduce / AllToAll）',
    filePath: 'labs/03_distributed/lab3_3_nccl_collectives_gpu.py',
    command: 'labs/.venv/bin/python labs/03_distributed/lab3_3_nccl_collectives_gpu.py --local-mp 2',
    goal: '用 `torch.distributed` 实测 AllReduce、AllGather、ReduceScatter、AllToAll 在 1MB–512MB 消息尺寸下的 `algbw` 与标准折算 `busbw`，识别小包延迟主导区与大包带宽饱和区。',
    expectedSignal: '输出 4 种集合原语随消息尺寸攀升的 `busbw` 实测/理论对照曲线，验证 Ring AllReduce 的 $2(N-1)/N$ 折算系数。',
    keyHighlights: [
      '精确区分算法带宽 `algbw` 与物理总线带宽 `busbw` 折算公式',
      '对比 AllReduce、ReduceScatter、AllGather 与 MoE 关键路径 AllToAll 的扩展瓶颈',
      '单卡/本地环境自动降级为多进程 Gloo 实测 + NVLink/PCIe5/IB 理论天花板对比',
    ],
    ablationTip: '调整 `#@param MSG_SIZES_MB` 与 `WORLD_SIZE`，观察小包（<4MB）受限于固定延迟 $\\alpha$ 而无法吃满物理链路的现象。',
    hardwareNote: '为何非 Colab：Colab 仅提供单张 GPU，无法触发真实 GPU-to-GPU NCCL P2P/NVLink 链路。',
  }),

  // ============================================================================
  // Module 4 — INFERENCE OPTIMIZATION FOCUS TRACK (6 Colab Ultra + 1 RTX PRO 6000 Exclusive)
  // ============================================================================
  makeNotebook({
    id: 'nb-04-1',
    filename: '04_1_batching_and_chunked_prefill.ipynb',
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [核心专项]',
    linkedLessonId: 'mod4-batching-chunked-prefill',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'Qwen/Qwen2.5-0.5B（可升 1.5B/7B）',
    whyThisTier: '先在 Colab GPU 上实测真实 `Qwen2.5` 的 Prefill vs Decode 延迟参数，再驱动三种调度引擎绘制 Gantt 图与 P99 ITL 分布！',
    title: 'NB 4.1 · 实测 Prefill/Decode + Continuous Batching 与 Chunked Prefill',
    filePath: 'labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
    goal: '用真实 `Qwen/Qwen2.5-0.5B` 校准硬件 Prefill/Decode 步时，在相同混合长短请求流下对比 Static、Continuous 与 Chunked Prefill 的槽位 Gantt 图、P99 ITL 尾延迟与 SLA Goodput。',
    expectedSignal: 'Chunked Prefill (`budget=512`) 将长 Prompt 引发的 P99 ITL 卡顿削减 ~6.9×（372ms → 54ms），Goodput 跃升 5×+。',
    keyHighlights: [
      '真实 `Qwen2.5` 计时校准 Roofline 模型，告别拍脑袋延迟假设',
      '三策略并排 Gantt 甘特图直观暴露 Padding 浪费与长 Prefill 阻塞 Decode',
      'Token Budget 扫描曲线找到 TTFT 与 P99 ITL 双赢甜点区间',
    ],
    ablationTip: '把 `#@param CHUNK_TOKEN_BUDGET` 从 512 调大到 4096（等效关闭切块），亲眼观察 P99 ITL 柱状图瞬间暴涨！',
  }),
  makeNotebook({
    id: 'nb-04-2',
    filename: '04_2_paged_attention_and_radix_cache.ipynb',
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [核心专项]',
    linkedLessonId: 'mod4-paged-radix-kv',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'Qwen/Qwen2.5-0.5B Tokenizer + GQA',
    whyThisTier: '使用真实 `Qwen2.5` Tokenizer 编码真实多轮/RAG 系统提示词驱动 Radix Tree，并在单卡上验证分块在线 Softmax PagedAttention 精确度。',
    title: 'NB 4.2 · PagedAttention 分页内核与 SGLang RadixAttention 前缀树',
    filePath: 'labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
    goal: '完整实现 `BlockAllocator`、引用计数 Copy-on-Write 与真实 GQA `paged_attention_forward`（`< 1e-6` 对齐 Dense），并用真实 `Qwen2.5` Token ID 驱动 SGLang `RadixPrefixCache` 边分裂与级联 LRU 淘汰。',
    expectedSignal: '分页注意力误差 `< 5.1e-7`，可视化连续预分配 60%–99% 碎片浪费 vs 分页零碎片热力图与多轮 Agent 前缀命中率。',
    keyHighlights: [
      '真实 `Qwen2.5` Tokenizer 对真实 System Prompt + 多轮 Agent 对话做最长前缀复用',
      '手写支持 MHA/GQA/MQA 的分块 Online-Softmax `paged_attention_forward`',
      '物理 HBM 块分配热力图 + Copy-on-Write 并行采样分叉与 LRU 叶子驱逐',
    ],
    ablationTip: '关闭 `#@param ENABLE_PREFIX_CACHING` 或调大 `BLOCK_SIZE`（16 → 128），观察重复 Prefill Token 飙升与尾块内部碎片上升。',
  }),
  makeNotebook({
    id: 'nb-04-3',
    filename: '04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb',
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [核心专项]',
    linkedLessonId: 'mod4-quantization',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'Qwen/Qwen2.5-0.5B（可升 1.5B/7B）',
    whyThisTier: '在 Colab L4/A100 上 12 秒内 Hook 真实 `Qwen2.5` 隐藏层抓取 `3,721×` 真实激活离群值，现场对比 6 种工业量化方案！',
    title: 'NB 4.3 · 真实 Qwen2.5 激活离群值捕获：SmoothQuant / W4A16 AWQ / 块级 FP8',
    filePath: 'labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
    goal: '通过 Forward Hook 扫描真实 `Qwen/Qwen2.5-0.5B` 全部 24 层捕捉 Massive Activation Outliers，实测对比 Naive W8A8、SmoothQuant、W4A16 RTN/AWQ 与 DeepSeek-V3 `1×128 / 128×128` 块缩放 FP8 E4M3FN！',
    expectedSignal: '真实 `layers[2].mlp.down_proj` 离群比达 `3,721×`：SmoothQuant 抬升 `+9.8 dB`、AWQ 暴涨 `+24.1 dB`（MSE 降 `259×`）、块级 FP8 抬升 `+9.8 dB`！',
    keyHighlights: [
      '用真实 `Qwen2.5` 对比高斯玩具 `torch.randn`：证明为什么玩具数据测不出 AWQ/SmoothQuant 威力',
      '可视化迁移前后通道峰值对比，直观看到离群值如何被平滑转移至权重侧',
      '叠加 RTX PRO 6000 (96GB) 与 Colab A100/L4 上 8B/32B/70B 低比特解码 Roofline',
    ],
    ablationTip: '切换 `#@param ENABLE_SMOOTHQUANT=False` 或将 `W4_GROUP_SIZE` 从 128 改到 Per-Channel，直观看见真实模型 SQNR 断崖式下跌！',
  }),
  makeNotebook({
    id: 'nb-04-4',
    filename: '04_4_speculative_decoding_and_mtp.ipynb',
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [核心专项]',
    linkedLessonId: 'mod4-speculative-mtp',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'Qwen/Qwen2.5-0.5B → 1.5B/7B',
    whyThisTier: 'Colab L4/A100 可直接加载 `0.5B` 草稿模型 + `1.5B/7B` 目标模型验证真实 Token 接受率与无损拒绝采样！',
    title: 'NB 4.4 · 无损投机解码（Speculative Decoding）、卡方证明与 DeepSeek MTP',
    filePath: 'labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
    goal: '完整实现 Leviathan/Chen 拒绝采样与残差重采样并通过 1-token / 2-token 卡方无损检验，运行真实 `Qwen2.5` 草稿-目标协同验证演示与 `DeepSeekStyleMTPHead`，绘制 $S(K, \\alpha, c)$ 加速等高线。',
    expectedSignal: '卡方无损分布检验通过（$p > 0.05$），高接受率场景实现 2×–4.8× 目标模型前向调用缩减并自动标出最优前瞻步数 $K^*$。',
    keyHighlights: [
      '数学+统计双重证明拒绝采样 + 残差分布严格保持目标分布 $p(x)$ 无损',
      '真实 `Qwen2.5` Token 级并行验证演示（Colab 支持一键升级 `0.5B → 1.5B/7B` 真配对）',
      '绘制 $S(K, \\alpha, c)$ 加速曲面，定位高 Batch 算力饱和时的「投机反转陷阱」',
    ],
    ablationTip: '在 `#@param` 中把 `DRAFT_RATIO_C` 调高或将 `ACCEPTANCE_ALPHA` 降到 0.4，观察何时开启投机解码反而变慢。',
  }),
  makeNotebook({
    id: 'nb-04-5',
    filename: '04_5_pd_disagg_and_moe_eplb.ipynb',
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [核心专项]',
    linkedLessonId: 'mod4-pd-disagg-moe',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'PD 集群建模 + PyTorch SparseMoE',
    whyThisTier: '单卡即可运行精确 `SparseMoELayer` 数值校验、Zipf 偏态路由与 DeepSeek EPLB 冗余专家重排，以及 RAG vs CoT 的 P:D 配比优化器。',
    title: 'NB 4.5 · PD 分离配比求解器与 MoE 专家负载均衡（DeepSeek EPLB）',
    filePath: 'labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
    goal: '定量建模 Colocated vs Disaggregated P:D 最优卡数配比（对比 RAG 长输入 7P:1D 与 CoT 长输出 2P:6D，及 MLA 4.3× KV 传输缩减），并实现 PyTorch `SparseMoELayer` + DeepSeek EPLB 削平热点专家尾延迟。',
    expectedSignal: 'MLA 缩短 KV 跨机传输 4.3×；EPLB 冗余专家将 Zipf 负载不均衡从 `5.14×` 压至 `1.01×`、EP 步延迟降低 `2.92×` 且数值误差 `< 1e-7`。',
    keyHighlights: [
      '同图对比 RAG（重 Prefill）与 Reasoning CoT（重 Decode）下 P:D 最优卡数翻转',
      '量化 NVLink vs RDMA 网络与 GQA vs DeepSeek MLA 对 KV 传输隐藏的决定性影响',
      'PyTorch `SparseMoELayer` + EPLB 贪心复制与 LPT 装箱可视化削平 Straggler 长尾',
    ],
    ablationTip: '把 `#@param ZIPF_SKEW` 拉高到 1.4 并切换 `ENABLE_EPLB`，观察热点 GPU 柱子从独领风骚瞬间被拉平！',
  }),
  makeNotebook({
    id: 'nb-04-6',
    filename: '04_6_vllm_sglang_colab_ablation.ipynb',
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [核心专项]',
    linkedLessonId: 'mod4-engines-rtx-pro-6000',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB（独立引擎环境）',
    defaultModel: 'Qwen/Qwen2.5-1.5B / 7B + vLLM',
    whyThisTier: '将重依赖 `vllm` 隔离在专属引擎 Notebook 中（避免污染算法 Notebook 的 `torch`/`transformers` 环境），在 Colab L4/A100 上实跑生产推理引擎消融！',
    title: 'NB 4.6 · 独立引擎实战：Colab L4/A100 上 vLLM V1 生产特性消融实验',
    filePath: 'labs/04_inference_opt/colab_inference_quickstart.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/colab_inference_quickstart.py --dry-run',
    goal: '在独立 Colab GPU 会话中一键拉起真实 vLLM 离线引擎，系统消融 Prefix Caching（ON/OFF）、Chunked Prefill（ON/OFF）、FP8/AWQ vs BF16 与投机解码在真实多轮工作负载下的吞吐与延迟增益。',
    expectedSignal: '输出真实实测 TTFT/TPOT/吞吐消融柱状图（离线/无 GPU CI 模式下自动切换透明 Roofline 校验路径并清晰标注）。',
    keyHighlights: [
      '严格隔离 `vllm` 依赖安装，绝不重装 Colab 原生 CUDA PyTorch，避免重启内核',
      '真机对比 `--enable-prefix-caching` 与 `--enable-chunked-prefill` 开关实测收益',
      '支持 `#@param` 一键在 `Qwen2.5-1.5B` (L4 秒跑) 与 `Qwen2.5-7B` (A100 压测) 间切换',
    ],
    ablationTip: '在 Colab A100 上对比 `ENABLE_PREFIX_CACHING=False` vs `True` 的多轮共享系统提示词延迟，感受 3×–8× TTFT 暴降。',
  }),
  makeNotebook({
    id: 'nb-04-7',
    filename: '04_7_rtx_pro_6000_96gb_serving_playbook.ipynb',
    moduleId: 'mod4',
    moduleLabel: 'Mod 4 · 推理极致优化 [核心专项]',
    linkedLessonId: 'mod4-engines-rtx-pro-6000',
    tier: 'gpu96',
    runtimeTier: 'rtx_pro_6000',
    colabEnabled: false,
    defaultGpuProfile: 'RTX PRO 6000 (96GB Blackwell SM120)',
    defaultModel: 'Qwen2.5-32B-BF16 / 72B-FP8 / Llama-3.3-70B-FP8',
    whyThisTier: 'Colab L4 (24GB) 与 A100 (40GB/80GB) 无法单卡容纳 72B-FP8 + 高并发 KV Cache，更缺乏 Blackwell SM120 原生 NVFP4 Tensor Core 与常驻并发 SSE 压测环境！',
    title: 'NB 4.7 · RTX PRO 6000 (96GB Blackwell) 生产推理与并发压测手册',
    filePath: 'labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py',
    command: 'labs/.venv/bin/python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-32b-fp8',
    goal: '专为 96GB Blackwell 单卡打造：绘制 32B-BF16 / 72B-FP8 / 70B-FP8 + FP8 KV 并发容量热力图，生成 vLLM V1 vs SGLang 启动命令，运行异步 SSE 流式压测并绘制 TTFT/ITL CDF 分布与排障矩阵。',
    expectedSignal: '输出完整 96GB 显存并发容量图、TTFT/ITL/TPOT CDF 曲线与生产症状→参数排障速查表（无 GPU 时基于仿真 trace 无缝绘图验证）。',
    keyHighlights: [
      '单卡 96GB 精准显存账本：32B-FP8 ~105 并发 4K 序列，72B-FP8 + FP8 KV 稳跑 20+ 并发',
      'Blackwell SM120 原生 FP8 / NVFP4 与 vLLM V1 vs SGLang 生产参数对照生成器',
      '内置零依赖异步 SSE 流式压测客户端，一键输出 P50/P95/P99 TTFT & ITL CDF 图',
    ],
    ablationTip: '切换 `#@param MODEL_PRESET`（32B-FP8 vs 72B-FP8）与 `KV_CACHE_DTYPE`（bf16 vs fp8），实时查看最大并发序列数翻倍效果。',
    hardwareNote: '为何非 Colab：需 96GB 显存单卡装下 70B/72B-FP8 + KV Cache，且依赖 Blackwell SM120 FP8/NVFP4 硬件单元。',
  }),

  // ============================================================================
  // Module 5 (1 Colab Ultra + 1 RTX PRO 6000 Exclusive)
  // ============================================================================
  makeNotebook({
    id: 'nb-05-1',
    filename: '05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
    moduleId: 'mod5',
    moduleLabel: 'Mod 5 · 训练与 RL 后训练',
    linkedLessonId: 'mod5-grpo-rl-infra',
    tier: 'colab',
    runtimeTier: 'colab_ultra',
    colabEnabled: true,
    defaultGpuProfile: 'Colab L4 / A100 40GB',
    defaultModel: 'Qwen/Qwen2.5-0.5B + GRPO Loop',
    whyThisTier: '单卡 L4/A100 即可在 1 分钟内跑完真实 `Qwen2.5-0.5B` LoRA 无损合并、NF4 量化、激活检查点显存瀑布图与从零 GRPO 强化学习收敛曲线！',
    title: 'NB 5.1 · 真实 Qwen2.5 LoRA/QLoRA、激活检查点与从零 DeepSeek GRPO',
    filePath: 'labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
    command: 'labs/.venv/bin/python labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
    goal: '在真实 `Qwen/Qwen2.5-0.5B` 上验证 LoRA 零初始化无损合并、QLoRA 4-bit NF4 压缩（0.9959 余弦相似度）与 Activation Checkpointing 8.11× 激活显存节省，并端到端训练一个无 Critic 的 DeepSeek GRPO 策略循环！',
    expectedSignal: 'LoRA 合并误差 `< 1e-5`、检查点梯度误差 `0.00e+00`，GRPO 组内相对优势零均值单位方差且 Reward 从 ~0.15 稳定抬升至 >0.80。',
    keyHighlights: [
      '真实 `Qwen2.5` 上演示 LoRA `merge_and_unload()` 与 `disable_adapter()` 零拷贝 Ref 策略',
      '实测 Activation Checkpointing 用 1.33× 计算换取 8.11× 激活显存削减',
      '从零实现无 Critic 的 DeepSeek GRPO（组内优势 + 非负 Schulman KL）并画出 Reward/KL 曲线',
    ],
    ablationTip: '修改 `#@param GROUP_SIZE_G`（2 → 16）与 `KL_BETA`（0.0 vs 0.04），观察组内优势方差抖动与策略 KL 漂移。',
  }),
  makeNotebook({
    id: 'nb-05-2',
    filename: '05_2_fsdp2_grpo_verl_rtx6000.ipynb',
    moduleId: 'mod5',
    moduleLabel: 'Mod 5 · 训练与 RL 后训练',
    linkedLessonId: 'mod5-peft-fsdp2-ckpt',
    tier: 'gpu96',
    runtimeTier: 'rtx_pro_6000',
    colabEnabled: false,
    defaultGpuProfile: 'RTX PRO 6000 (96GB Blackwell)',
    defaultModel: '32B QLoRA / FSDP2 + verl GRPO',
    whyThisTier: '32B QLoRA/FSDP2 + `verl` HybridEngine（vLLM Rollout + FSDP2 Policy Update + Sleep Mode 显存切换）需 96GB 大显存空间，在 Colab 40GB 上会直接 OOM！',
    title: 'NB 5.2 · RTX PRO 6000 (96GB) FSDP2 / 32B QLoRA 与 verl HybridEngine GRPO',
    filePath: 'labs/05_training_rl/train_fsdp2_grpo_gpu.py',
    command: 'labs/.venv/bin/python labs/05_training_rl/train_fsdp2_grpo_gpu.py --preset rtx_pro_6000_96gb_qlora_32b --dry-run',
    goal: '系统规划单卡 96GB 运行 7B 全参 BF16 / 32B QLoRA / 2卡 FSDP2 14B 的精确显存时序（Rollout KV Cache vs Training Gradients/Optimizer + Sleep Mode 卸载），附带可一键运行的 `verl` 与 PyTorch FSDP2 (`fully_shard`) 实战配方。',
    expectedSignal: '绘制 HybridEngine Rollout ↔ Update 阶段显存时序瀑布图（清晰对比 Colab 40GB 红线 OOM vs RTX PRO 6000 96GB 充裕空间），并跑通本地 `cpu_smoke` 冒烟校验。',
    keyHighlights: [
      '对比 4 模型 PPO (252GB) → 无 Critic GRPO (126GB) → 单卡 96GB 32B QLoRA+Sleep Mode',
      '可视化 `verl` HybridEngine 在 Rollout（推理引擎）与 Policy Update（FSDP2）间的显存复用时序',
      '内置 PyTorch FSDP2 (`DTensor` `fully_shard`) 与 `lab5_3_rtx_pro_6000_training_recipe.md` 完整启动参数',
    ],
    ablationTip: '切换 `#@param ENABLE_SLEEP_MODE` 与 `MODEL_SIZE_B`（7B/14B/32B），直观查看显存峰值如何跨越 40GB Colab 红线与 96GB 安全线。',
    hardwareNote: '为何非 Colab：32B QLoRA + 长 CoT Rollout KV Cache 的 HybridEngine 训推同驻需要 96GB 显存甜点，Colab 40GB 会直接 OOM。',
  }),
];

export const COLAB_NOTEBOOK_COUNT = NOTEBOOK_CATALOG.filter(
  (n) => n.runtimeTier === 'colab_ultra',
).length;

export const RTX6000_NOTEBOOK_COUNT = NOTEBOOK_CATALOG.filter(
  (n) => n.runtimeTier === 'rtx_pro_6000',
).length;
