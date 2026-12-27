import type { ModuleDef } from '../types/curriculum';

/**
 * Fallback module definitions used ONLY if Wave 2 module files
 * (`src/data/modules/mod1.ts` .. `mod5.ts`) have not been created yet.
 * Automatically overridden the instant real module files appear.
 */
export const FALLBACK_MODULES: ModuleDef[] = [
  {
    id: 'mod1',
    number: '01',
    title: '现代 LLM 架构与量化估算',
    subtitle: 'Roofline 第一性原理 · RoPE · GQA/MLA · MoE',
    estimatedHours: 6,
    accent: 'indigo',
    description:
      '从传统深度学习过渡到 2025–2026 大模型系统的第一课：用算术强度（Arithmetic Intensity）与显存带宽模型看透架构演进的本质。',
    lessons: [
      {
        id: 'mod1-roofline',
        moduleId: 'mod1',
        number: '1.1',
        title: 'Roofline 模型与大模型定量估算',
        subtitle: '用三行心算公式判断 Prefill 算力瓶颈与 Decode 显存带宽墙',
        readingMinutes: 14,
        difficulty: '基础',
        tags: ['Roofline', 'Arithmetic Intensity', 'Prefill vs Decode', 'RTX PRO 6000'],
        summary:
          '理解现代 AI Infra 的一切起点，是分清一个算子究竟受限于 GPU Tensor Core 的峰值算力，还是受限于 HBM/GDDR7 显存带宽。',
        oldVsNew: {
          oldTitle: '传统 DL 直觉：只看 FLOPs 与参数量',
          oldDesc: '在 CNN / 小型 Transformer 时代，模型常处于高 Batch 密集计算区，工程师习惯用 FLOPs 直接代表延迟。',
          newTitle: '2025–2026 AI Infra 范式：算术强度主导的 Roofline 视角',
          newDesc:
            'LLM 自回归 Decode 每生成一个 Token 都要把整份权重从显存搬运一次，算术强度低至 $O(B)$，在绝大多数 Batch 下完全受限于显存带宽（Memory-Bound）。',
          whyChanged:
            '过去十年 GPU 算力（TFLOPS）暴涨数十倍，而显存带宽（TB/s）仅增长数倍，硬件拐点（Ridge Point）被推高至 250–600 FLOPs/Byte。',
        },
        sections: [
          {
            id: 'ridge-point',
            heading: '硬件拐点与算术强度',
            paragraphs: [
              '任何硬件加速器都由两个核心物理上限刻画：峰值计算吞吐 $F_{\\text{peak}}$（单位 FLOP/s）与峰值显存带宽 $B_{\\text{mem}}$（单位 Byte/s）。二者的比值定义了硬件的**算术强度拐点（Ridge Point）**。',
              '以单卡 **NVIDIA RTX PRO 6000 (96GB Blackwell)** 为例：其 GDDR7 带宽约 $1.8\\text{ TB/s}$，FP8 算力约 $1000\\text{ TFLOPS}$，拐点高达 $\\approx 556\\text{ FLOPs/Byte}$。这意味着平均每从显存读取 1 字节权重，必须执行超过 556 次浮点运算才能吃满算力！',
            ],
            formula: {
              latex: 'I_{\\text{ridge}} = \\frac{F_{\\text{peak}}}{B_{\\text{mem}}}, \\quad \\text{Attainable Perf} = \\min\\left(F_{\\text{peak}},\\; I_{\\text{op}} \\cdot B_{\\text{mem}}\\right)',
              caption: 'Roofline 性能上限方程：当算子算术强度低于硬件拐点时进入 Memory-Bound 区域。',
            },
            callout: {
              type: 'quant',
              title: '三秒心算 70B 模型 Decode 延迟上限',
              body: 'Llama-3.3-70B 在 FP8 下权重约 70 GB。在 RTX PRO 6000（$1.8\\text{ TB/s}$）上，Batch=1 时每生成一个 Token 仅搬运权重至少需 $70\\text{ GB} / 1800\\text{ GB/s} \\approx 38.9\\text{ ms}$（理论上限 $\\approx 25.7\\text{ tok/s}$）。这就是为什么大 Batch 与量化能直接拉升吞吐！',
            },
          },
          {
            id: 'prefill-vs-decode',
            heading: 'Prefill 与 Decode 的物理鸿沟',
            paragraphs: [
              '在 **Prefill 阶段**，长度为 $S$ 的 Prompt 一次性通过矩阵乘法（GEMM）并行计算，矩阵维度为 $[B\\cdot S, d] \\times [d, d]$，算术强度随 $B\\cdot S$ 线性增长，极易突破拐点成为 **Compute-Bound**。',
              '而在 **Decode 阶段**，每次仅生成 1 个新 Token，退化为矩阵-向量乘（GEMV），读取一次权重仅服务 $B$ 个 Token，算术强度约为 $B$（FP16 下），远低于硬件拐点，因此是典型的 **Memory-Bound**。',
            ],
            code: {
              lang: 'python',
              filename: 'roofline_quick_check.py',
              caption: '用 10 行 Python 验证不同 Batch 下的理论 TPOT 与算术强度',
              content: `def estimate_decode_tpot_ms(params_b: float, bytes_per_param: float, mem_bw_tb_s: float, peak_tflops: float, batch: int):
    weight_bytes = params_b * 1e9 * bytes_per_param
    flops = 2.0 * params_b * 1e9 * batch
    mem_time_ms = (weight_bytes / (mem_bw_tb_s * 1e12)) * 1e3
    compute_time_ms = (flops / (peak_tflops * 1e12)) * 1e3
    return max(mem_time_ms, compute_time_ms), "Compute-Bound" if compute_time_ms > mem_time_ms else "Memory-Bound"

print(estimate_decode_tpot_ms(70, 1.0, 1.8, 1000, batch=1))    # RTX PRO 6000 FP8 B=1
print(estimate_decode_tpot_ms(70, 1.0, 1.8, 1000, batch=256))  # Approaching Ridge Point`,
            },
          },
        ],
        simulator: {
          id: 'roofline-estimator',
          title: '交互式 Roofline 模型与大模型执行估算器',
          guidePrompt: '选择 RTX PRO 6000 96GB 与 Llama3-70B，拖动 Batch Size 与精度滑块，观察 Prefill 与 Decode 两个红蓝点如何跨过硬件拐点！',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 1.1: Roofline & TTFT/TPOT 定量分析器',
            filePath: 'labs/01_llm_quant/lab1_1_roofline_calculator.py',
            command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_1_roofline_calculator.py',
            goal: '在本地 Mac 复现 Llama3-8B/70B 与 DeepSeek-V3 在多种 GPU 下的 Roofline 瓶颈分析。',
            expectedSignal: '终端输出各硬件 Ridge Point、显存占用拆分及 Batch 临界点报告，pytest 全绿。',
          },
        ],
        quiz: [
          {
            question: '在单卡 RTX PRO 6000 (96GB, 1.8 TB/s, 1000 TFLOPS FP8) 上以 Batch=1 运行 70B FP8 Decode，首要性能瓶颈是什么？',
            options: [
              'Tensor Core FP8 峰值算力不足',
              'GDDR7 显存带宽墙（Memory-Bound）',
              'CPU Tokenizer 编解码开销',
              'PCIe 主机到设备传输带宽',
            ],
            answerIndex: 1,
            explanation: 'Batch=1 时 Decode 算术强度仅约 2 FLOPs/Byte，远低于该卡 ~556 FLOPs/Byte 的 FP8 拐点，因此 99% 以上的时间都在等待权重从显存搬运至计算单元。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'ai-infra-book',
            sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
            location: '第 1–2 章 · 量化分析与 Roofline 模型',
            note: '系统推导了 Prefill 与 Decode 算术强度临界点。',
          },
          {
            sourceId: 'jax-scaling-book',
            sourceTitle: 'How to Scale Your Model (JAX Scaling Book)',
            location: 'Part 1 & Part 7 · Roofline & Inference',
            note: '给出最严谨的临界批大小（Critical Batch Size）解析式。',
            url: 'https://jax-ml.github.io/scaling-book/',
          },
        ],
      },
      {
        id: 'mod1-modern-arch',
        moduleId: 'mod1',
        number: '1.2',
        title: '现代 LLM 架构演进：RoPE、GQA、MLA 与 MoE',
        subtitle: '为什么 KV Cache 压缩是 2025–2026 架构创新的绝对主线',
        readingMinutes: 16,
        difficulty: '进阶',
        tags: ['RoPE', 'GQA', 'DeepSeek MLA', 'MoE', 'SwiGLU'],
        summary: '拆解现代 LLM 如何通过 GQA 与 DeepSeek MLA 打破 KV Cache 显存墙，以及 MoE 稀疏激活如何解耦参数规模与推理 FLOPs。',
        oldVsNew: {
          oldTitle: '2020 经典 Transformer：MHA + 绝对位置编码 + Dense FFN',
          oldDesc: '每个 Query Head 独占独立 K/V Head，长上下文下 KV Cache 迅速撑爆显存。',
          newTitle: '2025–2026 现代标准：RMSNorm + SwiGLU + RoPE + GQA/MLA + 细粒度 MoE',
          newDesc: '通过共享 KV 头（GQA）或低秩联合压缩（MLA）将每 Token KV Cache 降低 8×–20×，同时以稀疏 MoE 放大知识容量。',
          whyChanged: '长上下文（128K–1M）与高并发推理下，KV Cache 取代模型权重成为新的显存与带宽主导项。',
        },
        sections: [
          {
            id: 'kv-compression',
            heading: '从 MHA 到 GQA 与 DeepSeek MLA',
            paragraphs: [
              '标准 MHA 为每个注意力头缓存独立的 $K, V$ 向量；GQA 让每组 $g$ 个 Query Head 共享 1 组 KV Head；DeepSeek-V2/V3 提出的 **MLA（Multi-Head Latent Attention）** 则进一步将所有头的 KV 联合投影到低秩潜空间 $c_t^{KV} \\in \\mathbb{R}^{d_c}$，并在推理时通过矩阵吸收（Weight Absorption）直接与 $W^Q$ 融合，避免在显存中还原完整 KV！',
            ],
            formula: {
              latex: '\\text{KV Bytes/Token}_{\\text{GQA}} = 2 \\cdot L \\cdot n_{kv} \\cdot d_h \\cdot b, \\quad \\text{KV Bytes/Token}_{\\text{MLA}} = L \\cdot (d_c + d_R) \\cdot b',
              caption: 'MLA 仅缓存低秩潜向量与解耦 RoPE 向量，可将 KV 占用压低至 MHA 的 5%–10%。',
            },
          },
        ],
        simulator: {
          id: 'attention-kv-comparator',
          title: 'MHA vs GQA vs DeepSeek MLA & RoPE 交互对比器',
          guidePrompt: '将序列长度拉到 128K，对比 MHA、GQA(8) 与 DeepSeek MLA 的 KV Cache 体积与 Decode 带宽加速比。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 1.2: 手写现代 Transformer 模块与 MLA 压缩验证',
            filePath: 'labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
            command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
            goal: '从零实现 RMSNorm、SwiGLU、RoPE、GQA 与 MLA 并验证精确数值与显存压缩率。',
            expectedSignal: '验证 RoPE 相对位置不变性及 MLA KV 缓存压缩率 > 90%。',
          },
        ],
        quiz: [
          {
            question: 'DeepSeek MLA 在推理 Decode 阶段是如何避免在显存中展开完整多头 K/V 矩阵的？',
            options: [
              '直接丢弃历史 Token 的 Key 向量',
              '将升维矩阵 $W^{UK}$ 吸收合并到 Query 侧权重矩阵中，直接用潜向量计算注意力分数',
              '改用滑动窗口局部注意力',
              '强制在 CPU 内存中计算 Softmax',
            ],
            answerIndex: 1,
            explanation: '利用矩阵乘法结合律 $(q W^{UQ})(c^{KV} W^{UK})^\\top = q (W^{UQ} {W^{UK}}^\\top) {c^{KV}}^\\top$，实现了经典的矩阵吸收技巧。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'deepseek-open-infra',
            sourceTitle: 'DeepSeek-V3 Technical Report & FlashMLA',
            location: 'Section 2.1 · Multi-Head Latent Attention',
            note: '完整阐述 MLA 低秩压缩与解耦 RoPE 设计。',
            url: 'https://github.com/deepseek-ai',
          },
        ],
      },
    ],
  },
  {
    id: 'mod2',
    number: '02',
    title: 'GPU 微架构与算子编译执行',
    subtitle: 'HBM/SRAM · FlashAttention · Triton · torch.compile & CUDA Graph',
    estimatedHours: 7,
    accent: 'cyan',
    description: '深入 GPU 存储层次与 SM 调度，掌握以 IO-Aware 为核心的算子融合、FlashAttention 分块在线 Softmax 与编译执行栈。',
    lessons: [
      {
        id: 'mod2-flash-attention',
        moduleId: 'mod2',
        number: '2.1',
        title: 'IO-Aware 算子设计：FlashAttention 与 Online Softmax',
        subtitle: '用片上 SRAM 分块重计算换取 $O(N^2)$ HBM 读写的彻底消除',
        readingMinutes: 16,
        difficulty: '硬核',
        tags: ['FlashAttention', 'Online Softmax', 'SRAM Tiling', 'Triton', 'CUDA Graph'],
        summary: '剖析 FlashAttention-2/3 的核心直觉：如何通过分块与 Online Softmax 递推公式，让注意力计算全程停留在高带宽片上 SRAM 中。',
        oldVsNew: {
          oldTitle: '旧式算子优化：只追求减少 FLOPs',
          oldDesc: '逐算子调用 MatMul -> Mask -> Softmax -> Dropout -> MatMul，每步把 $N\\times N$ 中间张量写回 HBM。',
          newTitle: '现代 IO-Aware 范式：算子融合 + 分块重计算 + CUDA Graph',
          newDesc: '宁可多算一点 FLOPs，也绝不把中间矩阵落盘到慢速 HBM；并用 Triton 与 CUDA Graph 消灭 Python Launch 开销。',
          whyChanged: 'SRAM 带宽比 HBM 高一个数量级以上（~20 TB/s vs ~2–3 TB/s），数据搬运能耗与延迟远超计算本身。',
        },
        sections: [
          {
            id: 'online-softmax',
            heading: 'Online Softmax 分块递推直觉',
            paragraphs: [
              '标准 Softmax 需要先扫一遍整行求全局最大值 $m$，再扫一遍求归一化分母 $\\ell$。FlashAttention 在遍历 $K_j, V_j$ 分块时动态维护当前最大值 $m_i$ 与缩放因子，发现更大值时按 $e^{m_i^{\\text{old}} - m_i^{\\text{new}}}$ 原地校正已累加的输出块 $O_i$。',
            ],
            formula: {
              latex: 'm_i^{\\text{new}} = \\max(m_i, \\tilde{m}_{ij}), \\quad O_i^{\\text{new}} = \\text{diag}(\\ell_i^{\\text{new}})^{-1}\\!\\left(\\text{diag}(\\ell_i) e^{m_i - m_i^{\\text{new}}} O_i + e^{\\tilde{m}_{ij} - m_i^{\\text{new}}} \\tilde{P}_{ij} V_j\\right)',
              caption: 'FlashAttention-2 Online Softmax 输出重缩放更新公式（延迟除法到循环末尾进一步省算力）。',
            },
          },
        ],
        simulator: {
          id: 'flash-attention-tiling',
          title: 'FlashAttention SRAM 分块与 Online Softmax 步进模拟器',
          guidePrompt: '点击「步进」或「播放」，观察标准注意力与 FlashAttention 在 HBM 读写字节数上的巨大差距。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 2.1: 手写分块 FlashAttention-2 与 IO 字节统计',
            filePath: 'labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
            command: 'labs/.venv/bin/python labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
            goal: '在纯 PyTorch 中实现分块 Online Softmax 并验证与 `F.scaled_dot_product_attention` 误差 < 1e-5。',
            expectedSignal: '输出 max abs diff < 1e-5 与 HBM 访存压缩倍数。',
          },
          {
            tier: 'gpu96',
            title: 'Lab 2.2 & 2.3: Triton 融合算子与 CUDA Graph 基准测试',
            filePath: 'labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py',
            command: 'python labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py --benchmark',
            goal: '在 GPU 上实测 Triton Fused RMSNorm 相比 Eager PyTorch 的显存带宽利用率提升。',
            expectedSignal: 'Fused Triton Kernel 达到接近硬件峰值的有效内存带宽。',
          },
        ],
        quiz: [
          {
            question: 'FlashAttention 之所以在长序列下比标准 Attention 快数倍且显存从 $O(N^2)$ 降至 $O(N)$，最根本原因是？',
            options: [
              '采用了稀疏近似丢弃了大部分注意力权重',
              '利用 SRAM 分块与 Online Softmax 避免了 $N\\times N$ 注意力矩阵在 HBM 中的物化与反复读写',
              '把 Softmax 换成了 ReLU',
              '利用了更大的 PCIe 带宽',
            ],
            answerIndex: 1,
            explanation: 'FlashAttention 是数学上完全精确（Exact）的注意力实现，其提速来自 IO-Aware 算法大幅削减了慢速 HBM 访问量。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'aispe',
            sourceTitle: 'AI Systems Performance Engineering',
            location: 'GPU Memory Hierarchy & Kernel Fusion',
            note: '深入解析 SRAM/HBM 带宽层级与 Triton/CUDA Graph 实战。',
            url: 'https://aispe.notlate.cn/',
          },
        ],
      },
    ],
  },
  {
    id: 'mod3',
    number: '03',
    title: '分布式并行与高速互联网络',
    subtitle: 'NVLink/RDMA · 集合通信 · FSDP2/ZeRO · 5D 并行 (TP/SP/PP/CP/EP)',
    estimatedHours: 7,
    accent: 'teal',
    description: '掌握多卡与多机扩展背后的物理互联边界、集合通信算法与现代 5D 并行协同设计。',
    lessons: [
      {
        id: 'mod3-5d-parallel',
        moduleId: 'mod3',
        number: '3.1',
        title: '5D 并行体系与集合通信代价建模',
        subtitle: 'DP/ZeRO/FSDP2、TP+SP、PP 1F1B、CP 与 MoE EP 的分工边界',
        readingMinutes: 18,
        difficulty: '硬核',
        tags: ['TP/SP', 'PP 1F1B', 'ZeRO/FSDP2', 'RingAttention', 'AllReduce'],
        summary: '搞清楚为什么 TP 必须限制在机内 NVLink 域，而 DP/PP/CP 可跨机走 RDMA，以及 1F1B 流水线气泡的精确推导。',
        oldVsNew: {
          oldTitle: '旧式单维并行：只会 DataParallel / 基础 DDP',
          oldDesc: '每张卡完整复制模型、梯度与优化器状态，面对 70B+ 模型直接 OOM。',
          newTitle: '现代 5D 混合并行：节点内 TP+SP / EP，跨节点 FSDP2 + PP + CP',
          newDesc: '依据通信频次与数据量，将高频同步的 TP 绑定在 900GB/s+ NVLink 域，低频点对点通信的 PP 跨越 InfiniBand/RoCE。',
          whyChanged: 'NVLink 机内带宽是跨机 RDMA 的 10×–20×，并行策略必须严格匹配物理拓扑分层。',
        },
        sections: [
          {
            id: 'comm-hierarchy',
            heading: '通信原语与流水线气泡公式',
            paragraphs: [
              '在 Ring AllReduce 中，每张卡发送与接收的总数据量为 $2\\frac{N-1}{N}M$；使用 Sequence Parallelism (SP) 时，原本的 AllReduce 拆分为等价的 **ReduceScatter + AllGather**，零额外通信成本即可将 LayerNorm/Dropout 激活按序列维度切分 $N$ 倍！',
            ],
            formula: {
              latex: '\\text{Bubble}_{\\text{1F1B}} = \\frac{p - 1}{m + p - 1}, \\quad \\text{Vol}_{\\text{Ring-AllReduce}} = 2\\,\\frac{N-1}{N}\\,M',
              caption: 'PP 阶段数 $p$ 与微批次数量 $m$ 决定了流水线空闲气泡占比。',
            },
          },
        ],
        simulator: {
          id: 'distributed-parallel-sim',
          title: '多卡 5D 并行拓扑与集合通信模拟器',
          guidePrompt: '切换 NVLink vs PCIe 互联并调整 Micro-batches $M$，观察 TP 通信占比与 1F1B 流水线气泡变化。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 3.1 & 3.2: Megatron TP/SP 等价验证与 1F1B/ZeRO 模拟',
            filePath: 'labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
            command: 'labs/.venv/bin/python labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
            goal: '验证 ColumnParallel + RowParallel 数学等价性，并测算 ZeRO-1/2/3 显存节省。',
            expectedSignal: 'TP 前向输出与单卡精确一致（误差 < 1e-5）。',
          },
        ],
        quiz: [
          {
            question: '为什么在多机集群上通常把 Tensor Parallelism (TP) 限制在单个节点内部（如 TP=8），而不在跨节点间拉大 TP？',
            options: [
              'PyTorch 不支持跨节点 TP',
              'TP 在每一层 Transformer 都需要两次高频率同步通信，跨越低带宽 RDMA 网络会导致通信时间远超计算时间',
              'TP 会增加模型总参数量',
              'TP 只能在推理时使用',
            ],
            answerIndex: 1,
            explanation: 'TP 的激活同步位于关键路径且频次极高（每层两次 AllReduce 或 RS+AG），必须依托超高带宽低延迟的机内 NVLink。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'hf-ultrascale-playbook',
            sourceTitle: 'The Ultra-Scale Playbook (Hugging Face)',
            location: '5D Parallelism & Overlap Chapters',
            note: '最详尽的现代 5D 并行实证与公式指南。',
            url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
          },
        ],
      },
    ],
  },
  {
    id: 'mod4',
    number: '04',
    title: '现代推理系统与极致优化',
    subtitle: 'Continuous Batching · Paged/RadixAttention · FP8/AWQ · Speculative · PD 分离',
    badge: '核心专项 · Focus Track',
    estimatedHours: 12,
    accent: 'amber',
    description:
      '本平台重点深耕方向：系统吃透 vLLM V1 与 SGLang 背后的五大推理支柱，并在本地 Mac 与个人 RTX PRO 6000 96GB Blackwell 上完成全链路实测。',
    lessons: [
      {
        id: 'mod4-batching-chunked-prefill',
        moduleId: 'mod4',
        number: '4.1',
        title: '调度革命：Continuous Batching 与 Chunked Prefill',
        subtitle: '消除队头阻塞与长 Prompt 引发的 P99 Decode 卡顿',
        readingMinutes: 16,
        difficulty: '进阶',
        tags: ['Continuous Batching', 'Chunked Prefill', 'TTFT', 'TPOT/ITL', 'vLLM V1'],
        summary: '理解现代推理调度器如何从静态批处理进化到 Iteration-level 调度，再通过 Chunked Prefill 将长 Prefill 切块与 Decode 混批执行。',
        oldVsNew: {
          oldTitle: '旧范式：Static Batching（静态批处理）',
          oldDesc: '一个 Batch 内所有请求必须等最长序列生成完毕才能释放槽位，且短序列被迫填充大量无效 Padding。',
          newTitle: '现代范式：Continuous Batching + Chunked Prefill (Sarathi / vLLM V1)',
          newDesc: '每个 Decode Step 动态补入新请求；并将长 Prompt 切成固定 Token Budget 的小块与 Decode 合并成混合批次，消除长尾 ITL 抖动！',
          whyChanged: '在线服务同时约束 TTFT 与 TPOT/ITL SLA，单独执行一次 16K 长 Prefill 会让同卡所有正在流式输出的 Decode 用户瞬间卡顿数百毫秒。',
        },
        sections: [
          {
            id: 'sla-metrics',
            heading: '推理核心指标：TTFT、TPOT/ITL 与 Goodput',
            paragraphs: [
              '现代推理优化绝不只追求单一吞吐量（Tokens/s），而是在满足 **TTFT（首字延迟）** 与 **TPOT / ITL（Token 间生成延迟）** 双重 SLA 约束下的有效吞吐，即 **Goodput**。',
            ],
            callout: {
              type: 'insight',
              title: 'Chunked Prefill 的「搭便车（Piggybacking）」魔法',
              body: '由于 Decode 是 Memory-Bound（GPU 算力大量闲置），将 512–1024 Token 的 Prefill Chunk 与 Decode Token 塞进同一次前向传播，Prefill 计算几乎可以「免费」利用原本闲置的 Tensor Core 算力！',
            },
          },
        ],
        simulator: {
          id: 'batching-scheduler-sim',
          title: 'Static vs Continuous Batching vs Chunked Prefill 实时调度模拟器',
          guidePrompt: '点击播放对比三种调度策略在混合长短 Prompt 请求流下的 Gantt 槽位图与 P99 ITL 卡顿变化。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 4.1: 三种推理调度策略与 P99 ITL 量化对比',
            filePath: 'labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
            command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
            goal: '在相同请求到达流下定量对比 Static / Continuous / Chunked Prefill 的 TTFT、P99 ITL 与 Goodput。',
            expectedSignal: 'Chunked Prefill 将 P99 ITL 尾延迟大幅压低，同时保持高吞吐。',
          },
        ],
        quiz: [
          {
            question: 'Chunked Prefill 在生产推理引擎（如 vLLM V1）中最直接解决的痛点是什么？',
            options: [
              '减少模型权重文件在磁盘上的占用',
              '消除长 Prompt Prefill 长时间独占 GPU 导致的同批次 Decode 请求 P99 ITL 卡顿，并提升混批算力利用率',
              '替代 RoPE 位置编码',
              '自动将 FP16 模型转换为 INT4',
            ],
            answerIndex: 1,
            explanation: '把长 Prefill 拆分为受 Token Budget 限制的小块后，每次前向耗时变得可控，Decode 用户不再遭遇突发性的长尾停顿。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'vllm-sglang-tech-blogs',
            sourceTitle: 'vLLM V1 Architecture & Sarathi-Serve',
            location: 'Unified Scheduler & Chunked Prefill',
            note: 'vLLM V1 默认启用统一 Token 预算调度与 Chunked Prefill。',
            url: 'https://blog.vllm.ai/',
          },
        ],
      },
      {
        id: 'mod4-paged-radix-kv',
        moduleId: 'mod4',
        number: '4.2',
        title: 'KV 显存革命：PagedAttention 与 RadixAttention 前缀缓存',
        subtitle: '操作系统虚拟内存分页思想与前缀树零拷贝复用',
        readingMinutes: 16,
        difficulty: '硬核',
        tags: ['PagedAttention', 'RadixAttention', 'Prefix Caching', 'Copy-on-Write', 'SGLang'],
        summary: '深度掌握 vLLM 分页块表如何将 KV 碎片率从 60%+ 降至 <4%，以及 SGLang Radix Tree 如何在多轮对话与 Agent 场景中跨请求复用前缀 KV。',
        oldVsNew: {
          oldTitle: '旧范式：按 max_seq_len 预分配连续 KV 显存',
          oldDesc: '每个请求一进来就预留最大长度连续显存，导致严重的内部碎片、外部碎片与重复 Prefill 计算。',
          newTitle: '现代范式：PagedAttention 块表 + RadixAttention LRU 前缀树',
          newDesc: '按固定 Block Size（如 16 Token）按需分配非连续物理块，并用 Radix Tree 自动索引与复用共享 System Prompt 与多轮历史前缀。',
          whyChanged: 'Agent 工作流与多轮对话中 70%–95% 的输入 Token 是重复前缀，前缀缓存可将 TTFT 压缩一个数量级。',
        },
        sections: [
          {
            id: 'cow-and-radix',
            heading: '逻辑块表、引用计数与 Radix 树驱逐',
            paragraphs: [
              'PagedAttention 借鉴操作系统虚拟内存：每个序列维护一张 `BlockTable`，把逻辑块映射到显存池中的物理块索引；并行采样（Beam Search / Best-of-N）只需递增物理块引用计数 `ref_cnt`，仅在写入不同分支 Token 时触发 **Copy-on-Write**。',
              'SGLang 进一步用 **Radix Tree** 管理已完成的 KV 块——请求结束后不立刻销毁其 KV，而是留在树中供后续共享前缀的请求零拷贝命中；显存紧张时按 **LRU 策略从叶子节点逐级回收**。',
            ],
          },
        ],
        simulator: {
          id: 'paged-radix-cache-sim',
          title: 'PagedAttention 块表 & RadixAttention 前缀树双模沙盒',
          guidePrompt: '依次注入共享 System Prompt 的请求与并行采样分支，观察物理显存池引用计数与 Radix 树命中率。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 4.2: PagedAttention 精确算子 + Radix Tree 前缀缓存',
            filePath: 'labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
            command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
            goal: '实现真实 PyTorch 分页注意力并与连续注意力对齐，测试 Radix Tree 最长前缀匹配与 LRU 淘汰。',
            expectedSignal: 'PagedAttention 数值误差 < 1e-5，多轮共享前缀命中率显著提升。',
          },
        ],
        quiz: [
          {
            question: '在 SGLang 的 RadixAttention 中，当 KV 显存池满需要淘汰缓存时，应优先回收哪类节点？',
            options: [
              '根节点（包含最多共享 System Prompt 的前缀）',
              '引用计数为 0 的最久未使用（LRU）叶子节点',
              '正在运行请求的当前解码块',
              '随机挑选任意中间节点',
            ],
            answerIndex: 1,
            explanation: '根节点通常被最多请求共享，优先淘汰无活跃引用的 LRU 叶子节点才能最大化保留公共前缀价值。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'vllm-sglang-tech-blogs',
            sourceTitle: 'vLLM PagedAttention & SGLang RadixAttention',
            location: 'SOSP 2023 & NeurIPS 2024 SGLang Paper',
            note: '现代推理引擎内存管理的双壁基石。',
            url: 'https://blog.vllm.ai/',
          },
        ],
      },
      {
        id: 'mod4-quantization',
        moduleId: 'mod4',
        number: '4.3',
        title: '推理量化实战：FP8、SmoothQuant 与 W4A16 AWQ / Blackwell FP4',
        subtitle: '精准匹配算力瓶颈与显存带宽瓶颈的低比特选型方法论',
        readingMinutes: 17,
        difficulty: '硬核',
        tags: ['FP8 E4M3', 'SmoothQuant', 'W4A16 AWQ', 'NVFP4', 'RTX PRO 6000'],
        summary: '深入激活离群值难题，理解 SmoothQuant 难度迁移、AWQ 显著通道保护，以及 Hopper/Blackwell 原生 FP8/FP4 块缩放量化。',
        oldVsNew: {
          oldTitle: '旧式量化认知：INT8 只能做校准后掉点严重的粗粒度量化',
          oldDesc: '忽视 LLM 激活中少数固定通道出现的百倍离群值（Outliers），导致朴素 W8A8 精度崩塌。',
          newTitle: '2025–2026 现代量化：原生 FP8 块量化 + W4A16 AWQ + Blackwell NVFP4',
          newDesc: '小 Batch 带宽受限时用 W4A16/FP4 直接翻倍解码速度；大 Batch 与 Blackwell/Hopper 卡优先用硬件原生 FP8 兼得算力与带宽双加速。',
          whyChanged: 'RTX PRO 6000 (Blackwell SM120) 原生具备 FP8 与 FP4 Tensor Core，使低精度推理几乎实现零精度损与 2×–4× 吞吐飞跃。',
        },
        sections: [
          {
            id: 'smoothquant-awq',
            heading: '激活离群值与数学等价变换',
            paragraphs: [
              'LLM 激活矩阵 $X$ 的离群值集中在极少数特征通道上，而权重 $W$ 分布平滑。SmoothQuant 通过对角缩放矩阵 $\\text{diag}(s)$ 做等价变换 $Y = (X \\cdot \\text{diag}(s)^{-1})(\\text{diag}(s) \\cdot W)$，将量化难度平滑迁移到权重侧。',
            ],
            formula: {
              latex: 's_j = \\frac{\\max(|X_j|)^{\\alpha}}{\\max(|W_j|)^{1-\\alpha}}, \\quad Y = \\left(X \\cdot \\text{diag}(s)^{-1}\\right)\\left(\\text{diag}(s) \\cdot W\\right)',
              caption: 'SmoothQuant 迁移因子公式（通常取 $\\alpha = 0.5$）。',
            },
          },
        ],
        simulator: {
          id: 'quantization-lab-sim',
          title: 'LLM 量化实验室（FP8 / SmoothQuant / W4A16 AWQ / NVFP4）',
          guidePrompt: '开启「激活离群值通道」，对比朴素 INT8 与 SmoothQuant/FP8 的 SQNR 与误差热力图变化。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 4.3: SmoothQuant、W4A16 AWQ 与 DeepSeek 块级 FP8 实现',
            filePath: 'labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
            command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
            goal: '从零实现三种主流量化算法，定量评测含激活离群值线性层的 SQNR (dB) 与余弦相似度。',
            expectedSignal: 'SmoothQuant 在离群值场景下显著提升 SQNR，FP8 块量化保持极高保真度。',
          },
        ],
        quiz: [
          {
            question: '为何在单卡 RTX PRO 6000 96GB 上运行 70B 模型时，FP8 相比 BF16 既能装下模型又能提速？',
            options: [
              'FP8 直接把 70B 权重从 ~140GB 压到 ~70GB（单卡 96GB 可容纳并留出 ~20GB KV Cache），且减半显存读取带宽并激活 FP8 Tensor Core',
              'FP8 省略了 Attention 计算',
              'FP8 会自动减少生成 Token 数量',
              'FP8 不需要 KV Cache',
            ],
            answerIndex: 0,
            explanation: 'BF16 下 70B 权重需 ~140GB 超出 96GB 单卡显存；FP8 不仅使其完整装入单卡，还带来近 2× 的解码带宽提速与 Prefill 算力翻倍。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'deepseek-open-infra',
            sourceTitle: 'DeepSeek-V3 Fine-Grained FP8 Quantization',
            location: 'Section 3.3 · FP8 Mixed Precision Framework',
            note: '1x128 激活分组与 128x128 权重块缩放成为现代 FP8 标杆。',
            url: 'https://github.com/deepseek-ai',
          },
        ],
      },
      {
        id: 'mod4-speculative-mtp',
        moduleId: 'mod4',
        number: '4.4',
        title: '打破串行解码瓶颈：Speculative Decoding 与 DeepSeek MTP',
        subtitle: '用一次并行验证换取多个无损 Token 的数学魔法',
        readingMinutes: 15,
        difficulty: '进阶',
        tags: ['Speculative Decoding', 'MTP', 'EAGLE', 'Rejection Sampling'],
        summary: '推导投机采样的严格无损拒绝采样定理，理解为什么它能利用 Decode 阶段闲置算力实现 2×–3× 端到端低延迟加速。',
        oldVsNew: {
          oldTitle: '传统认知：自回归解码每步只能严格吐出 1 个 Token',
          oldDesc: '即使 GPU 算力利用率不到 5%，也只能串行执行 $T$ 次大模型前向传播。',
          newTitle: '现代范式：Draft/EAGLE/MTP 投机起草 + Target 单次并行验证',
          newDesc: '用极轻量草稿头提出 $K$ 个候选 Token，大模型一次前向并行验证全部 $K+1$ 个位置，以拒绝采样保证输出分布与原模型严格一致！',
          whyChanged: '小 Batch Decode 严重受限于显存带宽，读取一次权重验证 $K+1$ 个 Token 的耗时几乎等于验证 1 个 Token。',
        },
        sections: [
          {
            id: 'lossless-verification',
            heading: '无损拒绝采样与理论加速比',
            paragraphs: [
              '给定草稿分布 $q(x)$ 与目标分布 $p(x)$，以概率 $\\min(1, p(x)/q(x))$ 接受候选 Token；若拒绝，则从残差分布 $\\text{norm}(\\max(0, p - q))$ 重采样修正 Token。可严格证明最终边际分布精确等于 $p(x)$。',
            ],
            formula: {
              latex: '\\text{Expected Speedup}(K, \\alpha, c) = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(K \\cdot c + 1)}',
              caption: '投机解码期望加速比公式：$\alpha$ 为平均接受率，$c$ 为草稿步与目标步耗时比。',
            },
          },
        ],
        simulator: {
          id: 'speculative-decoding-sim',
          title: 'Speculative Decoding & MTP 逐 Token 步进验证器',
          guidePrompt: '调节接受率 $\alpha$ 与前瞻步数 $K$，观察最优 $K^*$ 曲线与单步接受/拒绝修正动画。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 4.4: 严格无损投机解码实现与统计分布校验',
            filePath: 'labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
            command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
            goal: '手写 Leviathan/Chen 拒绝采样算法并通过卡方检验验证与目标模型分布完全一致。',
            expectedSignal: '统计检验通过，且高接受率下目标模型前向调用次数减少 2×–3×。',
          },
        ],
        quiz: [
          {
            question: '在什么场景下 Speculative Decoding 的收益最大，而在什么场景下收益会缩小？',
            options: [
              '超大 Batch（Compute-Bound）收益最大，小 Batch 收益最小',
              '小 Batch / 低并发延迟敏感场景（Memory-Bound，算力富余）且代码/摘要等高可预测任务收益最大；超大 Batch 已 Compute-Bound 时验证额外 Token 反而增加延迟',
              '与 Batch Size 完全无关',
              '仅在温度 temperature=0 时有效',
            ],
            answerIndex: 1,
            explanation: '投机解码本质是「拿富余算力换显存带宽次数」，因此最适合低延迟小 Batch 场景；若系统已经算力饱和，投机验证会挤占有效算力。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'deepseek-open-infra',
            sourceTitle: 'DeepSeek-V3 Multi-Token Prediction (MTP)',
            location: 'Section 2.2 · Multi-Token Prediction',
            note: '将投机草稿头直接内化进主模型预训练目标，推理端开箱即用。',
            url: 'https://github.com/deepseek-ai',
          },
        ],
      },
      {
        id: 'mod4-pd-disagg-moe',
        moduleId: 'mod4',
        number: '4.5',
        title: '2025–2026 大规模推理前沿：PD 分离与 MoE 分布式推理',
        subtitle: 'Prefill-Decode 解耦、KV 传输开销与 DeepSeek EPLB 专家负载均衡',
        readingMinutes: 17,
        difficulty: '硬核',
        tags: ['PD Disaggregation', 'MoE Serving', 'EPLB', 'RTX PRO 6000 Benchmark'],
        summary: '剖析超大规模推理集群如何通过 PD 分离彻底消除干扰，以及万亿级 MoE 推理中的 AllToAll 通信与热点专家冗余复制（EPLB）。',
        oldVsNew: {
          oldTitle: '旧范式：全节点混布 Colocated Serving',
          oldDesc: '所有 GPU 同时承担 Prefill 与 Decode，无法独立扩缩容也无法采用各自最优的并行策略。',
          newTitle: '现代范式：PD 分离（Disaggregated Serving）+ 大规模 EP + EPLB 负载均衡',
          newDesc: 'Prefill 池用高算力配置追求低 TTFT，Decode 池用大 Batch + 大 EP 追求高吞吐，通过 NVLink/RDMA 异步传输 KV Cache。',
          whyChanged: 'Prefill 偏好小 TP 高算力，Decode 偏好大 Batch / 大 EP 降带宽成本；物理隔离后二者的 Goodput 可同时推向极限。',
        },
        sections: [
          {
            id: 'pd-and-eplb',
            heading: 'PD 配比与 MoE 热点专家长尾',
            paragraphs: [
              '在 PD 分离系统中，核心权衡是 **KV Transfer 时间是否能被隐藏在 Prefill 计算流水线内**；而在 MoE 推理（如 DeepSeek-V3 256 专家）中，Token 路由天然呈现 Zipf 偏态分布，少数「热点专家」拖慢整批同步，工业界通过 **EPLB（Expert Parallelism Load Balancer）** 动态为热点专家部署冗余副本以削平长尾！',
            ],
          },
        ],
        simulator: {
          id: 'disagg-pd-moe-sim',
          title: 'PD 分离配比器 & MoE 专家负载均衡模拟器',
          guidePrompt: '切换「PD 分离配比」与「MoE 负载均衡」双标签，调节 Zipf 偏态系数观察 EPLB 冗余复制对尾延迟的削平效果。',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 4.5: PD 分离配比模型与 MoE EPLB 负载均衡实验',
            filePath: 'labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
            command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
            goal: '定量模拟 Colocated vs Disaggregated P:D 最优卡数配比，并验证 EPLB 降低 MoE 最大负载倍数。',
            expectedSignal: '输出 P:D 最优比例与 EPLB 负载均衡前后最大专家负载对比。',
          },
          {
            tier: 'gpu96',
            title: 'Tier 3 终极压测: RTX PRO 6000 96GB vLLM V1 / SGLang 实战',
            filePath: 'labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py',
            command: 'labs/.venv/bin/python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-32b-fp8',
            goal: '在 96GB Blackwell 单卡上系统扫描 Prefix Caching、Chunked Prefill、FP8 与并发度对 TTFT/TPOT 的真实影响。',
            expectedSignal: '生成包含 TTFT/TPOT/ITL P50/P99 与总吞吐的完整 CSV 压测报告。',
            hardwareNote: '专为个人 RTX PRO 6000 (96GB GDDR7, Blackwell SM120) 定制，单卡流畅运行 32B/70B-FP8。',
          },
        ],
        quiz: [
          {
            question: '在 MoE 模型大规模 Expert Parallelism (EP) 推理中，DeepSeek EPLB 采用的核心负载均衡手段是什么？',
            options: [
              '强制随机丢弃超出容量的所有 Token',
              '监控各专家历史路由热度，为高频热点专家创建冗余副本并跨 GPU 重排放置',
              '将所有专家合并成一个巨大的 Dense FFN',
              '把 MoE 专家迁移到 CPU 执行',
            ],
            answerIndex: 1,
            explanation: '冗余专家复制（Redundant Experts）可在不改变模型数学语义的前提下把热点专家的流量均摊到多张 GPU 上，大幅压低同步尾延迟。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'vllm-sglang-tech-blogs',
            sourceTitle: 'DistServe / Mooncake & SGLang PD Disaggregation',
            location: 'OSDI 2024 DistServe & SGLang 2025 PD Blog',
            note: '工业界 PD 分离与 KV 传输调度标杆实践。',
            url: 'https://blog.vllm.ai/',
          },
        ],
      },
    ],
  },
  {
    id: 'mod5',
    number: '05',
    title: '现代训练系统与后训练 / RL Infra',
    subtitle: '显存拆解 · Activation Checkpointing · LoRA/QLoRA · GRPO 训推一体',
    estimatedHours: 7,
    accent: 'violet',
    description: '打通预训练、微调与 2025–2026 最炙手可热的强化学习后训练（GRPO / verl / OpenRLHF）系统工程。',
    lessons: [
      {
        id: 'mod5-training-grpo',
        moduleId: 'mod5',
        number: '5.1',
        title: '训练显存解剖与 GRPO 训推一体架构',
        subtitle: '从混合精度 16Ψ 显存公式到 LoRA/QLoRA 与 Reasoning RL 系统调度',
        readingMinutes: 16,
        difficulty: '进阶',
        tags: ['AdamW 16Ψ', 'Activation Checkpointing', 'LoRA/QLoRA', 'GRPO', 'verl'],
        summary: '精确拆解训练显存构成，并理解为什么 DeepSeek-R1 时代的 GRPO 后训练演变成了「高吞吐推理引擎 + 分布式训练引擎」的深度协同。',
        oldVsNew: {
          oldTitle: '旧式微调/对齐：4 模型同步 PPO（Actor + Critic + Ref + RM）',
          oldDesc: '需同时常驻 4 份大模型权重，且 Rollout 采样阶段长期拖垮整机 GPU 利用率。',
          newTitle: '2025–2026 现代范式：GRPO 去除 Critic + 推理引擎 Rollout（verl / OpenRLHF）',
          newDesc: '对同一 Prompt 采样一组回复并用组内相对奖励计算优势，省去与 Actor 等大的 Critic 网络，并以 vLLM/SGLang 加速 Rollout 采样！',
          whyChanged: '长思维链（CoT）采样占 RL 训练 70%–85% 的时间，推理优化技术（PagedAttention / FP8 / Prefix Cache）直接决定了 RL 后训练效率。',
        },
        sections: [
          {
            id: 'memory-16psi',
            heading: '混合精度训练显存公式与 GRPO 优势归一化',
            paragraphs: [
              '标准 BF16 + FP32 AdamW 混合精度训练中，每 1 个参数需占用 $2\\text{B (BF16 权重)} + 2\\text{B (BF16 梯度)} + 4\\text{B (FP32 主权重)} + 8\\text{B (AdamW 一/二阶矩)} = 16\\text{ Bytes}$，即著名的 **$16\\Psi$ 静态显存公式**（不含激活显存）。',
              '而在 GRPO 中，同一问题采样 $G$ 条轨迹 $\\{o_1, \\dots, o_G\\}$ 并获得标量奖励 $\\{r_1, \\dots, r_G\\}$，无需训练 Value/Critic 模型即可直接计算组内标准化优势：',
            ],
            formula: {
              latex: '\\hat{A}_i = \\frac{r_i - \\text{mean}(\\{r_1, \\dots, r_G\\})}{\\text{std}(\\{r_1, \\dots, r_G\\}) + \\epsilon}',
              caption: 'DeepSeek GRPO 组内相对优势估计，大幅简化 RLHF 系统显存开销。',
            },
          },
        ],
        simulator: {
          id: 'training-memory-planner',
          title: '训练与后训练（Full / LoRA / QLoRA / GRPO）显存规划器',
          guidePrompt: '将目标 GPU 设为 RTX PRO 6000 96GB，切换 32B 模型的 Full SFT、LoRA 与 QLoRA，观察 OOM 到 Fit 的变化！',
        },
        labs: [
          {
            tier: 'mac',
            title: 'Lab 5.1 & 5.2: LoRA 合并等价与 GRPO 后训练核心实现',
            filePath: 'labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
            command: 'labs/.venv/bin/python labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
            goal: '从零验证 GRPO 组内优势零均值单位方差、Clipped Objective 与 KL 惩罚项梯度流。',
            expectedSignal: 'pytest 校验通过，GRPO loss 与梯度稳定收敛。',
          },
        ],
        quiz: [
          {
            question: '为什么说在 2025–2026 的 Reasoning RL（如 GRPO）系统中，「推理优化」反过来成为了训练吞吐的第一瓶颈？',
            options: [
              '因为反向传播被彻底取消了',
              '因为 RL 每步都需要为大量 Prompt 生成长思维链 Rollout 样本，其自回归解码耗时占整个训练步的 70% 以上',
              '因为 GRPO 不支持 GPU 训练',
              '因为 KL 散度必须在 CPU 上计算',
            ],
            answerIndex: 1,
            explanation: '长 CoT Rollout 本质是大批量长序列自回归推理，因此 verl / OpenRLHF 均引入 vLLM/SGLang 承担 Rollout 生成并在权重同步后切回训练引擎。',
          },
        ],
        sourceAnchors: [
          {
            sourceId: 'stanford-cs336',
            sourceTitle: 'Stanford CS336 & DeepSeek-R1 Technical Report',
            location: 'Post-Training RL & GRPO Systems',
            note: '系统展示训推协同在后训练中的核心地位。',
            url: 'https://stanford-cs336.github.io/spring2025/',
          },
        ],
      },
    ],
  },
];
