import type { ModuleDef } from '../../types/curriculum';

export const MOD2: ModuleDef = {
  id: 'mod2',
  number: '02',
  title: 'GPU 微架构与算子编译执行',
  subtitle: '存储层次与 Tensor Core · FlashAttention-2/3/4 · Triton · torch.compile & CUDA Graph',
  estimatedHours: 7,
  accent: 'cyan',
  description:
    '潜入 GPU 芯片内部，从 SM、Warp、SRAM/HBM 带宽层级与 Hopper/Blackwell 硬件特性出发，彻底掌握 IO-Aware 算子设计（FlashAttention-2/3/4）、Triton 块级内核开发以及 `torch.compile` + CUDA Graph 现代执行栈。',
  lessons: [
    // =========================================================================
    // Lesson 2.1: GPU Memory Hierarchy, Tensor Core & Data Movement
    // =========================================================================
    {
      id: 'mod2-gpu-microarch',
      moduleId: 'mod2',
      number: '2.1',
      title: 'GPU 存储层次、Tensor Core 与数据搬移第一性原理',
      subtitle: '理解 SM/Warp、SRAM vs HBM 带宽鸿沟，以及 Hopper SM90 到 Blackwell SM100/SM120 的硬件演进',
      readingMinutes: 16,
      difficulty: '进阶',
      tags: ['SM & Warp', 'HBM vs SRAM', 'Tensor Core', 'TMA', 'Blackwell SM120'],
      summary:
        '为什么同样的 FLOPs，不同写法的 GPU 算子性能可以相差 10 倍以上？答案不在算术指令本身，而在存储金字塔的每一层带宽与延迟差异。本课解剖现代 NVIDIA GPU 微架构（Ampere → Hopper → Blackwell），建立面向 Tiling 与合并访存的数据搬移第一性原理。',
      oldVsNew: {
        oldTitle: '经典算法观：把 GPU 当作平坦的「超大并行 CPU」，只关心减少运算次数',
        oldDesc:
          '认为只要矩阵乘法或激活函数跑在 GPU 上就自动飞快，忽视全局显存（HBM）与片上共享内存（SRAM）之间高达 10× 以上的带宽鸿沟。',
        newTitle: '2025–2026 GPU 系统观：一切优化围绕「最小化 HBM 读写 + 最大化片上数据复用」',
        newDesc:
          '通过分块（Tiling）把工作集钉在片上 SRAM/Register 中重复喂给 Tensor Core，并用 Hopper TMA / Blackwell 异步拷贝硬件把数据搬运隐藏在计算流水线之后。',
        whyChanged:
          '现代 GPU 每次 FP16 乘加（FMA）能耗仅亚皮焦，而从 HBM 搬运 1 字节的能耗高出 2 个数量级；随着 Blackwell Tensor Core 算力继续暴涨，数据搬移与 SFU 延迟成为决定性瓶颈。',
      },
      sections: [
        {
          id: 'sm-warp-memory-hierarchy',
          heading: 'GPU 执行模型与存储金字塔：吞吐优先的物理哲学',
          paragraphs: [
            'CPU 为单线程低延迟而设计（庞大的分支预测、乱序执行与多级大缓存）；而 GPU 奉行**极致吞吐哲学**：把绝大多数晶体管投入成百上千个 **SM（Streaming Multiprocessor，流多处理器）** 与 **Tensor Core 矩阵引擎**，靠海量活跃线程的零开销硬件上下文切换来掩盖显存访问延迟（Latency Hiding）。',
            '执行粒度严格分层：一个 Kernel 启动为 **Grid**，拆分为众多 **Thread Block（CTA）** 并调度到各个 SM 上执行；每个 SM 内部以 **32 个线程为 1 个 Warp** 按 SIMT 方式锁步发射指令。与执行层次严丝合缝对应的是四级存储金字塔：',
            '1) **寄存器文件（Register File）**：每个 SM 约 256 KB，单周期访问，是速度最快但最稀缺的私有空间（每线程占太多寄存器会降低 SM 上可驻留的并发 Warp 数量，即降低 **Occupancy**）；2) **片上 SRAM（Shared Memory / L1 Cache）**：每个 SM 仅 164–256 KB，片上聚合带宽高达 **20–50+ TB/s**，是同一 CTA 内线程协作与 Tiling 分块的主战场；3) **L2 Cache**：全芯片共享 40–128 MB；4) **全局显存（HBM3 / HBM3e / GDDR7）**：容量大（16–192 GB），但延迟高达数百周期、带宽仅 0.3–8.0 TB/s。',
          ],
          callout: {
            type: 'quant',
            title: '片上 SRAM vs 主显存 HBM：一个数量级的物理鸿沟',
            body: '在 H100 SXM5 上，HBM3 带宽为 $3.35\\text{ TB/s}$，而 132 个 SM 合计的片上 SRAM 带宽超过 $30\\text{ TB/s}$（容量仅 ~30 MB）；在 **RTX PRO 6000 Blackwell (SM120)** 上，GDDR7 带宽为 $1.792\\text{ TB/s}$，而 188 个 SM 的片上 SRAM 聚合带宽同样超过十倍于主显存。核心铁律：**任何能留在片上 SRAM 算完的数据，绝不要中途写回 HBM 再读回来！**',
          },
        },
        {
          id: 'hopper-to-blackwell',
          heading: '从 Ampere (SM80) → Hopper (SM90) → Blackwell (SM100 / SM120)',
          paragraphs: [
            '理解 2025–2026 的算子前沿（如 FlashAttention-3/4、FlashInfer、DeepGEMM），必须分清三代 NVIDIA 架构的关键硬件革新：',
            '- **Ampere (SM80, A100)**：引入异步全局到共享内存拷贝 `cp.async` 与第 3 代 Tensor Core（BF16/TF32），奠定了 FlashAttention-1/2 的硬件基础，但尚无原生 FP8 硬件支持。',
            '- **Hopper (SM90, H100)**：引入两大颠覆性硬件特性——**TMA（Tensor Memory Accelerator）** 与 **WGMMA（Warpgroup MMA）**。过去数据从 HBM 搬到 SRAM 需要大量线程手算地址并占用寄存器；TMA 作为专用硬件 DMA 引擎，只需 1 个线程下发多维张量描述符即可异步搬运整块 Tile，从而催生了 **Warp Specialization**（专门分出一组 Producer Warp 专职喂数据、Consumer Warpgroup 专职喂 Tensor Core）。同时原生引入 FP8 Tensor Core（算力相对 BF16 翻倍）。',
            '- **Blackwell (SM100 B200 & SM120 RTX PRO 6000)**：搭载第 5 代 Tensor Core，全面引入硬件原生 **FP4（NVFP4 / MXFP4）**（Dense 峰值较 FP8 再翻倍！）。需要注意数据中心 SM100（B200）引入了独立片上 **TMEM（Tensor Memory）** 与跨双 CTA 协作的 `tcgen05.mma` 指令；而个人服务器主力 **RTX PRO 6000 (SM120)** 采用 96GB ECC GDDR7（512-bit, $1792\\text{ GB/s}$）与 188 SM，原生支持 BF16/FP8/FP4 Tensor Core，使单卡 96GB 成为个人开发者最强的现代算子与大模型推理实验台。',
          ],
          callout: {
            type: 'warning',
            title: '2026 前沿警示：Blackwell 时代的「非对称硬件扩展（Asymmetric Scaling）」',
            body: '从 Hopper 到 Blackwell，Tensor Core 矩阵算力再次翻倍暴涨，但芯片上的 **SFU（Special Function Unit，负责 `exp`、`rsqrt`、`sin/cos`）吞吐与 Shared Memory 带宽几乎没有同步翻倍**！这意味着过去几乎免费 Softmax 指数计算，在 Blackwell 上反而变成了拖慢 Tensor Core 的新瓶颈——这直接解释了 FlashAttention-4 为何要用软件多项式近似模拟 `exp`！',
          },
          table: {
            headers: ['架构代际', '代表芯片', '显存介质与带宽', 'SRAM / SM', 'Tensor Core 关键特性', '编程模型里程碑'],
            rows: [
              ['Ampere (SM80)', 'A100 SXM4 (80GB)', 'HBM2e · 2.04 TB/s', '164 KB', 'BF16 / TF32 MMA，`cp.async`', 'FlashAttention-2、经典 CUTLASS'],
              ['Hopper (SM90)', 'H100 SXM5 (80GB)', 'HBM3 · 3.35 TB/s', '228 KB', 'FP8、WGMMA、**TMA 异步引擎**', 'FA3 Warp Specialization、DeepGEMM'],
              ['Blackwell DC (SM100)', 'B200 SXM (192GB)', 'HBM3e · 8.00 TB/s', '256 KB + TMEM', '原生 FP4、**TMEM**、2-CTA `tcgen05`', 'FlashAttention-4、CuTe-DSL'],
              ['**Blackwell WS (SM120)**', '**RTX PRO 6000 (96GB)**', '**GDDR7 ECC · 1.79 TB/s**', '**228 KB**', '**原生 BF16 / FP8 / NVFP4**', 'CUDA 12.8+、单卡 70B-FP8/FP4 推理'],
            ],
          },
        },
        {
          id: 'ai-elementwise-vs-gemm',
          heading: 'Elementwise 算子 vs 分块 GEMM：为什么 Tiling 是万能钥匙？',
          paragraphs: [
            '对比两类典型算子的算术强度，你就能瞬间明白 GPU 优化的全部秘密。以向量加法或 SiLU 激活这类 **Elementwise 算子**为例：每个元素读进来（2 Bytes BF16），算 1–4 次操作，立刻写回 HBM（2 Bytes），算术强度恒定在 **$\\le 1\\text{ FLOP/Byte}$**——无论你的 Tensor Core 有多快，它永远死锁在 Roofline 最左侧的访存斜坡上，唯一的出路就是**算子融合（Kernel Fusion）**，把相邻多个 Elementwise 算子合并到同一次 HBM 读写中！',
            '再看矩阵乘法 $C = A B$（$A \\in \\mathbb{R}^{M \\times K}, B \\in \\mathbb{R}^{K \\times N}$）。如果朴素地每个线程直接从 HBM 读整行 $A$ 和整列 $B$，总计要从 HBM 搬运 $2 M N K$ 次元素，算术强度退化到 $< 1\\text{ FLOP/Byte}$！而采用 **2D SRAM 分块（Tiling）** 后，每个 CTA 每次把 $B_M \\times B_K$ 的 $A$ 块与 $B_K \\times B_N$ 的 $B$ 块加载进片上 SRAM，在片上执行 $2 B_M B_N B_K$ 次乘加。分块后的单块算术强度直接跃升至：',
          ],
          formula: {
            latex: '\\text{AI}_{\\text{tiled-GEMM}} = \\frac{2 B_M B_N B_K}{b \\cdot (B_M B_K + B_K B_N)} = \\frac{2}{b} \\cdot \\frac{B_M B_N}{B_M + B_N} \\xrightarrow{B_M = B_N = T} \\frac{T}{b}',
            caption: '2D Tiling 算术强度增益：取 $T=128$、BF16 ($b=2$)，片上复用仅靠分块即可把算术强度拉升 64 倍以上！',
          },
        },
        {
          id: 'coalescing-and-tiling-code',
          heading: '合并访存（Coalescing）与有效带宽测量方法论',
          paragraphs: [
            '在实际写 CUDA/Triton 内核时，除了 Tiling，还要死守两条底线：一是**合并访存（Memory Coalescing）**——同一个 Warp 内的 32 个相邻线程必须访问连续对齐的显存地址（一次 128-Byte Cache Line 事务服务全 Warp，切忌按列跨步读取导致 32 倍带宽浪费）；二是**评估有效带宽利用率（Effective Bandwidth）**——衡量一个 Memory-Bound 算子写得好不好，不要只看毫秒数，而要算它跑出了硬件理论带宽（如 RTX PRO 6000 的 $1792\\text{ GB/s}$）的百分之几，超过 75%–85% 才算接近物理极限！',
          ],
          code: {
            lang: 'python',
            filename: 'effective_bandwidth_check.py',
            caption: '用精确读写字节公式衡量 Memory-Bound 融合算子的硬件带宽利用率',
            content: `def report_effective_bw(name: str, num_elems: int, dtype_bytes: int,
                        rw_factor: float, latency_ms: float, hw_peak_gb_s: float):
    """
    rw_factor: 每个元素经历的 HBM 读写次数
      - Fused RMSNorm: 读 x(1) + 写 y(1) => rw_factor = 2.0 (权重 gamma 远小于激活可忽略)
      - Unfused 3-pass PyTorch RMSNorm: 往往高达 5.0 ~ 6.0!
    """
    total_bytes = num_elems * dtype_bytes * rw_factor
    eff_bw_gb_s = (total_bytes / 1e9) / (latency_ms / 1e3)
    util_pct = (eff_bw_gb_s / hw_peak_gb_s) * 100.0
    print(f"{name:22s} | {latency_ms:6.3f} ms | Eff BW: {eff_bw_gb_s:7.1f} GB/s ({util_pct:5.1f}% of peak)")

# 示例：Batch*Seq = 8192, Hidden = 4096, BF16 (2B), RTX PRO 6000 (1792 GB/s)
elems = 8192 * 4096
report_effective_bw("Eager Unfused RMSNorm", elems, 2, rw_factor=2.0, latency_ms=0.140, hw_peak_gb_s=1792.0)
report_effective_bw("Triton Fused RMSNorm",  elems, 2, rw_factor=2.0, latency_ms=0.045, hw_peak_gb_s=1792.0)`,
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 2.1: GPU 访存层次、Triton 融合算子与 PTX/Profiler 深度剖析',
          notebookPath: 'labs/notebooks/02_1_flash_attention_triton_profiler.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_1_flash_attention_triton_profiler.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_1_flash_attention_triton_profiler.ipynb',
          filePath: 'labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py',
          command: 'python labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py --benchmark',
          goal: '在 Colab L4/A100 上编译并运行单遍片上融合 `@triton.jit` RMSNorm/Softmax 内核，使用 `triton.testing.do_bench` 实测有效显存带宽、打印 `kernel.asm["ptx"]` 汇编并结合 `torch.profiler` 录制峰值显存对比。',
          expectedSignal:
            'GPU 模式下 Triton 单遍融合带宽逼近硬件峰值并输出 PTX；Naive $O(N^2)$ 峰值显存与分块 SDPA 在 $N=512$ 形成 `8.50 MB -> 0.52 MB` 鲜明对比（无 CUDA 时透明运行 CPU 校验 + Roofline 投影，10 项 `assert` 全绿）。',
          keyHighlights: [
            '真实 `@triton.jit` 单遍片上融合内核 + `do_bench` 实测有效 HBM 带宽 + 窥视 `kernel.asm["ptx"]`',
            '`torch.cuda.memory._record_memory_history()` 实录峰值显存（$N=512$：`8.50 MB -> 0.52 MB`）',
            '附带跨 GPU 架构 Roofline 对比四联图，直击 SRAM 复用与 HBM 带宽天花板',
          ],
          ablationTip:
            '切换 `#@param TARGET_GPU`（`RTX_PRO_6000_96GB` / `Colab_L4_24GB` / `Colab_A100_80GB` / `Colab_H100_80GB`）与 `BLOCK_SIZE`（32/64/128），观察不同分块尺寸下的 SRAM 占用与 HBM IO 缩减比。',
        },
        {
          tier: 'mac',
          title: 'Lab 1.1: 多代 GPU 微架构参数与 Roofline 拐点核查',
          filePath: 'labs/01_llm_quant/lab1_1_roofline_calculator.py',
          command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_1_roofline_calculator.py',
          goal: '结合 `labs/common/hardware_specs.py` 对比 A100 (SM80)、H100 (SM90)、B200 (SM100) 与 RTX PRO 6000 (SM120) 的带宽、SRAM 容量与 Dense Tensor Core 拐点。',
          expectedSignal: '输出完整硬件规格矩阵，直观验证跨代硬件 Ridge Point 从 153 (A100) 跃迁至 279–295 (BF16) 及 558–591 (FP8)。',
        },
      ],
      quiz: [
        {
          question:
            '在矩阵乘法 $C = A B$ 中，若采用大小为 $T \\times T$ 的 2D SRAM 分块（Tiling），为什么能把算术强度相对朴素无分块实现提高近 $O(T)$ 倍？',
          options: [
            '因为分块减少了矩阵乘法的总浮点乘加次数',
            '因为每个元素只需从慢速 HBM 加载进片上 SRAM 一次，就可以在片上被重复使用 $T$ 次参与乘加计算，使 HBM 访存量缩小 $O(T)$ 倍',
            '因为 SRAM 的浮点计算单元比 Tensor Core 更快',
            '因为分块自动把 BF16 转换成了 FP4',
          ],
          answerIndex: 1,
          explanation:
            '2D Tiling 并不减少总 FLOPs，而是把主显存访存量从 $2 M N K$ 压缩为 $\\approx 2 M N K / T$，利用高带宽片上 SRAM 实现数据复用，从而让算术强度突破 GPU Roofline 拐点。',
        },
        {
          question:
            'NVIDIA Hopper (SM90) 引入的 TMA（Tensor Memory Accelerator）硬件单元为 FlashAttention-3 等前沿算子带来了哪项核心能力？',
          options: [
            '把 HBM 容量扩大到 1 TB',
            '以专用硬件 DMA 引擎单线程异步搬运多维张量块到片上 SRAM，释放计算线程寄存器并支持 Producer/Consumer Warp Specialization',
            '自动在编译期把 Python 转成 C++',
            '取消了 GPU 内部的 Warp 调度概念',
          ],
          answerIndex: 1,
          explanation:
            'TMA 接管了繁琐的多维坐标越界检查与异步拷贝，使 Producer Warp 专职发起数据预取、Consumer Warpgroup 专职吃满 WGMMA Tensor Core，实现近乎完美的数据搬移与计算流水重叠。',
        },
        {
          question:
            '什么是 2025–2026 Blackwell 架构上备受关注的「非对称硬件扩展（Asymmetric Hardware Scaling）」？',
          options: [
            'GPU 左半边的 SM 数量多于右半边',
            'Tensor Core 矩阵算力持续翻倍暴涨，而 SFU（`exp`/`rsqrt` 特殊函数单元）与 Shared Memory 带宽增速明显滞后，使 Softmax 等非矩阵乘操作成为新瓶颈',
            'PCIe 带宽超过了 HBM3e 带宽',
            'FP32 算力超过了 FP8 算力',
          ],
          answerIndex: 1,
          explanation:
            '当矩阵乘越来越快、而指数 `exp` 与 Shared Memory 读写速度相对滞后时，FlashAttention 等算子中占比原本很小的非矩阵乘（Non-MatMul）指令瞬间变成拖累 Tensor Core 利用率的主因。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering (Chris Fregly)',
          location: 'Ch 6–9 · GPU Microarchitecture, Memory Coalescing, Tiling & Warp Specialization',
          note: '极具工程深度的 Hopper/Blackwell 微架构、Occupancy 与 CUTLASS 微调指南。',
          url: 'https://aispe.notlate.cn/',
        },
        {
          sourceId: 'gpu-mode-and-triton-puzzles',
          sourceTitle: 'GPU MODE Lectures & Modal GPU Glossary',
          location: 'GPU Glossary (SM/Warp/Tensor Core/TMA) & Blackwell Architecture Lectures',
          note: '查询 SM、CTA、Register、Bank Conflict 与 tcgen05 等微架构术语的最佳权威词典。',
          url: 'https://github.com/gpu-mode/lectures',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 4 章 · GPU/Blackwell 加速器微架构与存储层次',
          note: '对比 Hopper、Blackwell SM100/SM120 与片上互联的定量体系结构分析。',
        },
        {
          sourceId: 'flash-attention-3-4',
          sourceTitle: 'FlashAttention-3 & FlashAttention-4 Papers (Dao-AILab)',
          location: 'Hardware Evolution Analysis · Hopper TMA & Blackwell Asymmetric Scaling',
          note: '一手揭示硬件代际演进如何倒逼底层算子流水线重写。',
          url: 'https://github.com/Dao-AILab/flash-attention',
        },
      ],
    },

    // =========================================================================
    // Lesson 2.2: FlashAttention, Online Softmax & FA3/FA4 Evolution
    // =========================================================================
    {
      id: 'mod2-flash-attention',
      moduleId: 'mod2',
      number: '2.2',
      title: 'FlashAttention：在线 Softmax、SRAM Tiling 与 FA3/FA4 演进',
      subtitle: '用片上分块递推与重计算彻底消灭 $O(N^2)$ HBM 读写，追踪到 Blackwell FA4 前沿',
      readingMinutes: 18,
      difficulty: '硬核',
      tags: ['FlashAttention-2', 'Online Softmax', 'Causal Block Skip', 'FA3 TMA/FP8', 'FA4 CuTe-DSL'],
      summary:
        'FlashAttention 是现代 AI Infra 最具代表性的 **IO-Aware 算法**——它不做任何数学近似，却把长序列注意力从 $O(N^2)$ 显存压缩到 $O(N)$ 并提速数倍。本课完整推导 Online Softmax 的分块重缩放公式、Causal 块跳过机制，并梳理从 FA2 到 Hopper FA3 与 2026 Blackwell FA4 的协同设计演进。',
      oldVsNew: {
        oldTitle: '旧式优化思路：以为减少 FLOPs 才能加速，盲目追求稀疏/线性近似注意力',
        oldDesc:
          '标准 Attention 依次执行 `S = Q @ K.T` → `Mask` → `P = softmax(S)` → `O = P @ V`，每一步都把庞大的 $N \\times N$ 中间矩阵完整写回 HBM 再读出，长序列直接 OOM 且算力利用率极低。',
        newTitle: '现代 IO-Aware 范式：精算不降精度，用片上 SRAM 分块 + Online Softmax + 反向重计算换零物化',
        newDesc:
          '宁可反向时多算一点点重计算 FLOPs，也绝不把 $N \\times N$ 中间矩阵落盘到慢速 HBM；在 Hopper/Blackwell 上进一步引入异步流水、FP8 非相干量化与软件模拟 `exp` 压榨硬件极限。',
        whyChanged:
          '注意力计算的真正瓶颈是 $O(N^2)$ HBM IO 而非 $O(N^2 d)$ 浮点计算；只要将工作块装进片上 SRAM 一次算完，Exact Attention 就能比许多粗糙近似方法更快、更省显存！',
      },
      sections: [
        {
          id: 'standard-attn-io-bottleneck',
          heading: '标准注意力的 O(N²) HBM 灾难',
          paragraphs: [
            '给定单个注意力头的 $Q, K, V \\in \\mathbb{R}^{N \\times d}$，标准实现需要把注意力分数矩阵 $S = Q K^\\top \\in \\mathbb{R}^{N \\times N}$ 写入 HBM，再由 Softmax Kernel 从 HBM 读回 $S$、写出概率矩阵 $P \\in \\mathbb{R}^{N \\times N}$，最后再由第二次 GEMM 读回 $P$ 乘以 $V$。',
            '当 $N = 16384$、BF16 精度、32 个注意力头时，单层仅物化 $S$ 和 $P$ 就需要消耗 $2 \\times 32 \\times 16384^2 \\times 2 \\text{ B} = \\mathbf{34.4\\text{ GB}}$ 显存与近百 GB 的无效 HBM 往返搬运！而最终需要保留的输出 $O \\in \\mathbb{R}^{N \\times d}$ 却仅有微不足道的 $2\\text{ MB}$。FlashAttention 的核心发问振聋发聩：**既然 $S$ 和 $P$ 只是过渡矩阵，我们能否分块在片上 SRAM 里边算 Softmax 边累加 $O$，全程不让 $S$ 和 $P$ 触碰 HBM？**',
          ],
        },
        {
          id: 'online-softmax-math',
          heading: '从 3-Pass Safe Softmax 到 FlashAttention-2 单循环递推',
          paragraphs: [
            '直接对 Softmax 分块面临一个棘手障碍：Softmax 的分母 $\\sum_j e^{x_j - m}$ 依赖于整行的全局最大值 $m = \\max_j x_j$ 与全局指数和 $\\ell$。在只看到前 $j$ 个 $K_j$ 分块时，我们根本不知道后面的分块里会不会突然冒出一个更大的注意力分数！',
            '**Online Softmax** 用一个极其优美的代数重缩放（Rescaling）解开了这个死结：在遍历每个 $K_j, V_j$ 分块时，算法在片上寄存器中维护「截至当前块的局部最大值 $m_i$」、「截至当前块的指数和 $\\ell_i$」以及「**尚未除以分母的未归一化累加输出** $\\tilde{O}_i$」。每当新块带来更大的局部最大值 $m_i^{\\text{new}} = \\max(m_i^{\\text{old}},\\, \\tilde{m}_{ij})$，只需给此前已累加的 $\\ell_i^{\\text{old}}$ 与 $\\tilde{O}_i^{\\text{old}}$ 统一乘上修正因子 $\\alpha = e^{m_i^{\\text{old}} - m_i^{\\text{new}}} \\le 1$，即可精确对齐到新的基准最大值！直到所有 $K_j, V_j$ 块全部扫完，才在循环末尾**一次性**执行 $O_i = \\text{diag}(\\ell_i)^{-1} \\tilde{O}_i$。',
            '这就是 **FlashAttention-2** 相比初代 FA1 的关键加速之一：延迟除法到循环终点，避免在每块内部反复乘除 $\\ell_i$，且外层并行 $Q$ 块、内层扫描 $K/V$ 块，让各个 CTA 之间完全免去写冲突。对于自回归 LLM 的 **Causal Mask（因果掩码）**，只要当前块满足列起始索引大于行结束索引（位于严格上三角），整个 $B_r \\times B_c$ 分块可直接跳过零计算零加载（**Causal Block Skipping**），立省近 50% 算力与 HBM 读取！',
          ],
          formula: {
            latex: 'm_i^{\\text{new}} = \\max(m_i,\\, \\tilde{m}_{ij}), \\quad \\alpha = e^{m_i - m_i^{\\text{new}}}, \\quad \\ell_i^{\\text{new}} = \\alpha \\ell_i + \\text{rowsum}(\\tilde{P}_{ij}), \\quad \\tilde{O}_i^{\\text{new}} = \\text{diag}(\\alpha)\\tilde{O}_i + \\tilde{P}_{ij} V_j',
            caption: 'FlashAttention-2 核心分块递推公式（其中 $\\tilde{P}_{ij} = \\exp(S_{ij} - m_i^{\\text{new}})$）；全部 $K_j, V_j$ 块扫描结束后仅执行一次 $O_i = \\text{diag}(\\ell_i)^{-1} \\tilde{O}_i$。',
          },
          callout: {
            type: 'quant',
            title: 'IO 复杂度证明与 lab2_1 真实测量数字',
            body: '设片上 SRAM 容量为 $M$，标准注意力 HBM 访问量为 $\\Theta(N d + N^2)$，而 FlashAttention 将其压低至 $\\Theta(N^2 d^2 / M)$（且激活显存仅需保存输出 $O$ 与每行标量 $L_i = m_i + \\log \\ell_i$，空间复杂度从 $O(N^2)$ 降至 $O(N)$）。在 `lab2_1_online_softmax_flash_attn.py` 实测中（$H=8, d=64$ Causal）：$N=1024$ 时 HBM IO 从 **68.00 MB 骤降至 19.03 MB（3.57× 削减）**，有效 Tile 因 Causal Skip 从 256 减至 136，且与 PyTorch SDPA 最大误差仅 **$4.77 \\times 10^{-7}$**（数学精确等价）！',
          },
        },
        {
          id: 'fa2-fa3-fa4-evolution',
          heading: '代际跃迁：从 FA2 到 Hopper FA3 与 2026 Blackwell FA4',
          paragraphs: [
            '许多教程止步于 2023 年的 FlashAttention-2，但在 2025–2026 的 Hopper 与 Blackwell 卡上，直接跑 FA2 甚至连一半硬件峰值都吃不到——算法必须紧跟硬件微架构持续演进：',
            '- **FlashAttention-3（Hopper SM90）**：针对 H100 利用 **TMA + WGMMA** 引入 **Warp Specialization** 与两阶段 **Ping-Pong 调度**——一个 Warpgroup 执行 Softmax 指数计算的同时，另一个 Warpgroup 在 Tensor Core 上执行下一块的 GEMM，将低吞吐的 Softmax 完全隐藏在矩阵乘背后；此外针对 FP8 量化中的异常值问题，引入 **Block Quantization + Incoherent Processing（随机 Hadamard 正交旋转打散异常值）**，把 FP8 注意力误差降低 2.6 倍，在 H100 上将 BF16 利用率推至 75%+（740+ TFLOPS），FP8 逼近 1.2 PFLOPS。',
            '- **FlashAttention-4（Blackwell SM100, 2026）**：面对 Blackwell B200 上 Tensor Core 翻倍至 2.25 PFLOPS 而 SFU `exp` 单元滞后的**非对称扩展**，FA4 祭出四大杀招：(1) **软件多项式近似模拟 `exp`**：分流一部分指数计算到闲置的普通 FMA ALU 单元，打破 SFU 拥堵；(2) **条件跳过 Rescaling**：当新块最大值未显著超过旧最大值时跳过冗余重缩放；(3) **2-CTA MMA + TMEM**：两个相邻 CTA 协同共享操作数与片上 Tensor Memory，翻倍有效分块尺寸并减半 Shared Memory 流量；(4) **Python CuTe-DSL 编写**：彻底告别漫长晦涩的 C++ 模板编译，将编译速度提速 20–30 倍的同时突破 1600+ TFLOPS！',
          ],
          table: {
            headers: ['版本与年份', '目标硬件', '核心调度与算法创新', '典型算力利用率 / 亮点'],
            rows: [
              ['FlashAttention-1 (2022)', 'Ampere SM80', '首次提出 SRAM 分块 + Online Softmax + 反向重计算', '消灭 $O(N^2)$ 显存，A100 利用率 ~30–40%'],
              ['FlashAttention-2 (2023)', 'Ampere SM80', '外循环 $Q$ 内循环 $K/V$，延迟除法，减少非 MatMul 占比', 'A100 利用率提升至 ~50–73%，成为广泛基线'],
              ['FlashAttention-3 (2024–25)', 'Hopper SM90', 'TMA+WGMMA 异步流水、Ping-Pong Warp Specialization、FP8 Hadamard', 'H100 BF16 达 740+ TFLOPS (~75%)，FP8 ~1.2 PFLOPS'],
              ['**FlashAttention-4 (2026)**', '**Blackwell SM100**', '**软件模拟 `exp`、条件跳过 Rescaling、2-CTA MMA/TMEM、CuTe-DSL**', '**攻克非对称硬件扩展，B200 突破 1600+ TFLOPS**'],
            ],
          },
        },
        {
          id: 'fa2-code',
          heading: '清晰可运行的分块 FlashAttention-2 核心递推实现',
          paragraphs: [
            '阅读以下纯 PyTorch 教学版分块循环（完整含 IO 字节计数与反向逻辑见 `lab2_1_online_softmax_flash_attn.py`），逐行对照上方的递推公式与 Causal Block Skipping 判断：',
          ],
          code: {
            lang: 'python',
            filename: 'flash_attn_v2_tiled.py',
            caption: 'FlashAttention-2 外循环 Q 块、内循环 K/V 块与 Causal 跳过核心实现',
            content: `import math
import torch

def flash_attention_v2_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    br: int = 64, bc: int = 64, causal: bool = True,
) -> torch.Tensor:
    B, H, N, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q)

    for q_start in range(0, N, br):
        q_end = min(q_start + br, N)
        qi = q[:, :, q_start:q_end, :]                      # Load Q_i tile -> SRAM
        m_i = torch.full((B, H, q_end - q_start, 1), -float("inf"), device=q.device)
        l_i = torch.zeros((B, H, q_end - q_start, 1), device=q.device)
        o_acc = torch.zeros((B, H, q_end - q_start, d), device=q.device)

        for kv_start in range(0, N, bc):
            kv_end = min(kv_start + bc, N)
            if causal and kv_start >= q_end:                # Causal Block Skipping!
                break

            kj = k[:, :, kv_start:kv_end, :]                # Load K_j, V_j -> SRAM
            vj = v[:, :, kv_start:kv_end, :]
            s_ij = torch.matmul(qi, kj.transpose(-2, -1)) * scale

            if causal and kv_end > q_start:                 # 仅对角跨界块需精细掩码
                q_idx = torch.arange(q_start, q_end, device=q.device)[:, None]
                k_idx = torch.arange(kv_start, kv_end, device=q.device)[None, :]
                s_ij = s_ij.masked_fill(k_idx > q_idx, -float("inf"))

            m_new = torch.maximum(m_i, s_ij.max(dim=-1, keepdim=True).values)
            alpha = torch.exp(m_i - m_new)                  # Online Softmax 重缩放系数
            p_tilde = torch.exp(s_ij - m_new)
            l_i = alpha * l_i + p_tilde.sum(dim=-1, keepdim=True)
            o_acc = alpha * o_acc + torch.matmul(p_tilde, vj)
            m_i = m_new

        out[:, :, q_start:q_end, :] = o_acc / l_i           # 延迟除法：循环结束仅除一次!
    return out`,
          },
        },
      ],
      simulator: {
        id: 'flash-attention-tiling',
        title: 'FlashAttention SRAM 分块与 Online Softmax 步进模拟器',
        guidePrompt:
          '打开 Causal Mask 开关并点击「步进」或「播放」，观察上三角块如何被整体跳过、重缩放系数 α = exp(m_old - m_new) 如何实时修正累加输出，以及右侧 HBM IO 字节的悬殊差距！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 2.1: FlashAttention-2 在线 Softmax、SRAM 分块与 Triton Profiler',
          notebookPath: 'labs/notebooks/02_1_flash_attention_triton_profiler.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_1_flash_attention_triton_profiler.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_1_flash_attention_triton_profiler.ipynb',
          filePath: 'labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
          command: 'labs/.venv/bin/python labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
          goal: '手写 Online Softmax 与外循环 $Q$ 块 FlashAttention-2（含 Causal Block Skip 与延迟归一化），精确计量 HBM IO 字节数，并在 Colab GPU 上对接真实 Triton 内核与显存峰值曲线。',
          expectedSignal:
            'Online Softmax `+1000` 极端平移误差仅 `2.91e-11`；FlashAttn-2 ($N=137$) 与 SDPA 误差 `5.36e-07`；$N=512$ 下 HBM IO 削减 **3.26×**、峰值显存从 `8.50 MB` 骤降至 `0.52 MB`，10 项 `assert` 全绿！',
          keyHighlights: [
            'Online Softmax `+1000` 数值溢出平移测试误差 `2.91e-11`，FlashAttn-2 非整除长度 $N=137$ 误差 `5.36e-07`',
            '外循环 $Q$ 块 + Causal Tile Skip + 延迟归一化：$N=512$ 下削减 **3.26×** HBM IO，峰值显存 `8.50 -> 0.52 MB`',
            'Colab L4/A100 上同步编译运行真实 Triton 融合核与 `torch.profiler` 吞吐/显存四联图',
          ],
          ablationTip:
            '在 `#@param` 控制台将 `SEQ_LEN` 升至 1024、关闭 `ENABLE_CAUSAL_SKIP=False` 或勾选 `DISABLE_TILING_COMPARE=True`，亲眼见证上三角冗余算力与 $O(N^2)$ HBM 读写的爆炸差异！',
        },
        {
          tier: 'mac',
          title: 'Mod 2 自动化单元测试套件（15 项精度与 IO 断言）',
          filePath: 'labs/02_gpu_kernels/test_mod2.py',
          command: 'labs/.venv/bin/pytest labs/02_gpu_kernels/test_mod2.py -v',
          goal: '全面验证 Online Softmax、非整除长度分块、Causal 跳过与 HBM IO 计数器的严格正确性。',
          expectedSignal: '终端显示 `15 passed`，全部数值误差 $< 10^{-6}$。',
        },
      ],
      quiz: [
        {
          question:
            '关于 FlashAttention 的加速机制与数学性质，以下哪项描述是**完全正确**的？',
          options: [
            'FlashAttention 通过低秩近似把时间复杂度从 $O(N^2)$ 降到了 $O(N)$',
            'FlashAttention 是数学上完全精确（Exact）的注意力实现，其提速与 $O(N)$ 显存占用源于 SRAM 分块与 Online Softmax 避免了 $N \\times N$ 矩阵在 HBM 中的物化与往返读写',
            'FlashAttention 反向传播因为省掉了所有计算所以比前向还快',
            'FlashAttention 仅在 Causal Mask 关闭时成立',
          ],
          answerIndex: 1,
          explanation:
            'FlashAttention 的浮点计算量（FLOPs）甚至略高于标准实现（反向需重算注意力分数），但由于彻底消除了瓶颈项 $O(N^2)$ HBM 访存，端到端反而快数倍且显存从 $O(N^2)$ 降至 $O(N)$。',
        },
        {
          question:
            'FlashAttention 反向传播需要用到前向的注意力概率矩阵 $P \\in \\mathbb{R}^{N\\times N}$，但它并没有把 $P$ 存入 HBM，而是仅保存了 $O$ 和每行一个标量 $L_i = m_i + \\log \\ell_i$。它是如何完成精确反向求导的？',
          options: [
            '用随机矩阵近似替代 $P$',
            '在反向传播分块扫描时，利用保存的 $Q, K$ 与标量 $L_i$ 在片上 SRAM 中即时重算 $P_{ij} = \\exp(S_{ij} - L_i)$，用极小的片上重算代价换取 $O(N^2)$ 显存清零',
            '把 $P$ 压缩后卸载到硬盘再读回来',
            '仅训练 $V$ 的梯度，不更新 $Q, K$',
          ],
          answerIndex: 1,
          explanation:
            '这正是经典的 Activation Checkpointing 思想在算子级的极致体现：保存 $L_i = m_i + \\log \\ell_i$ 仅需 $O(N)$ 显存，反向时只需一次片上指数运算即可精确恢复任意分块的 $P_{ij}$。',
        },
        {
          question:
            '为什么 FlashAttention-4（Blackwell, 2026）专门采用软件多项式近似模拟 `exp` 并引入条件跳过 Rescaling？',
          options: [
            '因为 Blackwell GPU 移除了硬件指数指令',
            '因为 Blackwell 的 Tensor Core 算力翻倍而 SFU 指数单元吞吐未同比翻倍，通过软件模拟 `exp` 把部分指数计算分流到闲置 FMA 单元，消除 SFU 流水线堵塞',
            '因为多项式近似可以把注意力变成线性复杂度',
            '为了兼容不支持浮点的 CPU',
          ],
          answerIndex: 1,
          explanation:
            '在非对称硬件扩展下，SFU 成为 Softmax 吞吐短板；利用多余的普通 FMA 算术流水线分担指数计算，并跳过最大值几乎未变时的重缩放，才能让 2.25 PFLOPS 的 Tensor Core 持续饱和运转。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'flash-attention-3-4',
          sourceTitle: 'Dao-AILab FlashAttention-2 / 3 / 4 论文与源码库',
          location: 'FlashAttention-2/3 Hopper & FlashAttention-4 (2026-03) CuTe-DSL',
          note: '追踪 IO-Aware 注意力算子如何随 Ampere → Hopper → Blackwell 持续重塑的必读一手文献。',
          url: 'https://github.com/Dao-AILab/flash-attention',
        },
        {
          sourceId: 'stanford-cs336',
          sourceTitle: 'Stanford CS336: Language Modeling from Scratch',
          location: 'Assignment 2 (`assignment2-systems`) · Triton FlashAttention-2',
          note: '要求学生手写完整前反向 FlashAttention-2 Triton 内核并跑通全部数值与性能测试。',
          url: 'https://cs336.stanford.edu/',
        },
        {
          sourceId: 'flashinfer',
          sourceTitle: 'FlashInfer：现代 LLM 推理统一内核库',
          location: 'Paged/Ragged Attention & SM90/SM100 MLA Kernels',
          note: '展示如何把 FlashAttention 思想泛化到推理场景的变长批处理与分页 KV 缓存。',
          url: 'https://github.com/flashinfer-ai/flashinfer',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering',
          location: 'Ch 10 & Ch 14 · Kernel Fusion & Attention Tiling',
          note: '深入结合 Nsight Compute 指标剖析 FlashAttention 的带宽与指令吞吐瓶颈。',
          url: 'https://aispe.notlate.cn/',
        },
      ],
    },

    // =========================================================================
    // Lesson 2.3: Fusion, Triton, torch.compile & CUDA Graph
    // =========================================================================
    {
      id: 'mod2-triton-compile-cudagraph',
      moduleId: 'mod2',
      number: '2.3',
      title: '算子融合、Triton 开发、torch.compile 与 CUDA Graph',
      subtitle: '为什么小 Batch Decode 败给 Python 调度开销，以及现代三层执行优化工具链',
      readingMinutes: 17,
      difficulty: '进阶',
      tags: ['Kernel Fusion', 'OpenAI Triton', 'torch.compile', 'Inductor', 'CUDA Graph'],
      summary:
        '即使单个 GEMM 写得再快，真实大模型推理（尤其是小 Batch Decode）依然可能被两只隐形猛兽拖垮：**未融合 Elementwise 算子的反复 HBM 读写**，以及 **CPU Python 逐算子派发的微秒级 Launch Overhead**。本课打通手写 Triton 块级内核、`torch.compile` 编译器栈与 CUDA Graph 零开销静态图回放三大现代利器。',
      oldVsNew: {
        oldTitle: '旧式执行模式：Eager PyTorch 逐行解释执行 + 仅靠 C++ 手写 CUDA',
        oldDesc:
          '每条 `x = x + res; x = rms_norm(x)` 都触发独立 Python 调度与独立 HBM 往返；手写 CUDA 需手动管理线程索引、Shared Memory 同步与 Bank Conflict，研发周期漫长。',
        newTitle: '2025–2026 现代执行栈：`torch.compile` 自动融合 + Triton 定制核 + CUDA Graph 静态回放',
        newDesc:
          '80% 常规融合交给 `torch.compile`/Inductor 自动生成 Triton；核心定制算子用 Python 级 Triton 块编程快速逼近硬件极限；Decode 阶段用 CUDA Graph 将上百次 Launch 压缩为单次 GPU 回放。',
        whyChanged:
          '小 Batch Decode 单层算子在 RTX PRO 6000 / H100 上执行仅需数微秒，远小于 Python 派发单个 Kernel 的 5–15 μs 开销，不消除 CPU 调度瓶颈 GPU 就会大面积空转！',
      },
      sections: [
        {
          id: 'python-dispatch-and-fusion',
          heading: '小 Batch Decode 的双重死穴：未融合访存与 CPU Launch 墙',
          paragraphs: [
            '把一次 Nsight Systems Timeline 放大到微秒级，你会在 Eager PyTorch 的 Decode 阶段看到触目惊心的一幕：GPU 计算轨上满是密密麻麻的**空白气泡（Idle Gaps）**，而 CPU 主线程却在 100% 满载狂奔！这是因为 CPU 每执行一行 Python 张量操作，都要经过 Python 解释器 → PyTorch Dispatcher → 形状校验 → CUDA Driver 入队，单次 **Kernel Launch Overhead** 约耗时 $5\\text{–}15\\text{ }\\mu\\text{s}$。',
            '当你在 RTX PRO 6000 上以 `Batch=1` 解码一个小尺寸模块时，一个 RMSNorm 或 RoPE 算子在 GPU 上真实运行可能只花 $3\\text{ }\\mu\\text{s}$——CPU 派发一个算子的时间竟然比 GPU 算完它还要长 3 倍！更糟糕的是，一个 80 层大模型单步 Decode 涉及上千次小算子调用，仅 CPU 派发延迟就能白白吃掉 $5\\text{–}15\\text{ ms}$，直接毁掉低延迟推理体验。',
            '与此同时，未融合的 Elementwise 算子链（如 `x.pow(2).mean().rsqrt() * x * weight`）会在 PyTorch Eager 中拆成 5 个独立 Kernel，把同一份激活张量反复从 HBM 读出、写回 5 轮，令本就紧缺的显存带宽凭空浪费 4–5 倍！',
          ],
          callout: {
            type: 'insight',
            title: '现代算子优化三段论：选对工具，不做无用功',
            body: '面对性能瓶颈时按成本从低到高依次出牌：**第 1 招 `torch.compile`**：一行装饰器解决绝大多数垂直/水平融合与自动 Triton 代码生成；**第 2 招 CUDA Graph**：彻底消除小 Batch Decode 的 CPU Launch 气泡；**第 3 招手写 Triton / CuTe**：仅针对编译器难以自动推导的复杂算法（如 FlashAttention、PagedAttention、块量化 FP8 GEMM）精准攻坚。',
          },
        },
        {
          id: 'triton-spmd-model',
          heading: 'OpenAI Triton：把 GPU 编程从「线程级」升维到「分块级 SPMD」',
          paragraphs: [
            '传统 CUDA C++ 要求程序员站在单个线程的微观视角编写代码，手动控制 `__syncthreads()`、Shared Memory 数组布局、内存合并与 Bank Conflict 消除。**OpenAI Triton** 的革命性突破在于**块级 SPMD（Blocked Single Program, Multiple Data）抽象**：每个 Triton Program 实例不再对应单个标量线程，而是直接对应一块连续子张量（如一行 RMSNorm 向量或一块 $128 \\times 128$ 矩阵 Tile）。',
            '在 Triton 内核中，你只需用类似 NumPy 的向量化语法计算块内指针偏移 `offs = tl.arange(0, BLOCK_SIZE)`，用带边界保护的 `tl.load(ptr + offs, mask=mask, other=0.0)` 一次把整块数据拉进片上 SRAM，完成全部乘加与规约后再 `tl.store` 写回 HBM。背后的 **Triton 编译器（TTIR → TTGIR → LLVM/PTX）** 自动帮你完成 Warp 内线程映射、向量化合并访存、Shared Memory 无冲突排布与软件流水线优化！',
            '对初学者还有一个极友好的秘密武器：设置环境变量 `TRITON_INTERPRET=1` 后，Triton 可以在 **Mac 本地纯 CPU 解释器模式**下逐行调试逻辑并运行 `Triton-Puzzles-Lite`，彻底打破「没 NVIDIA 显卡就学不了 Triton」的门槛。',
          ],
        },
        {
          id: 'compile-and-cudagraph',
          heading: 'torch.compile 编译栈与 CUDA Graph 静态图捕获',
          paragraphs: [
            '**`torch.compile`** 由三大核心组件协同运转：(1) **TorchDynamo** 拦截 Python 字节码帧，将无副作用的 PyTorch 计算捕获为干净的 FX 计算图（遇到无法追踪的动态 Python 分支或 `tensor.item()` 会触发 **Graph Break**，将图切碎导致融合失效，工程上应通过 `TORCH_LOGS="graph_breaks"` 排查消除）；(2) **AOTAutograd** 提前联合追踪前向与反向图；(3) **TorchInductor** 作为后端代码生成器，自动将可融合的 Elementwise 与 Reduction 子图编译成高效的 **Triton 内核**。',
            '而 **CUDA Graph（`torch.cuda.CUDAGraph`）** 则专治 CPU Launch Overhead：在预热阶段录制整段前向传播触发的所有 GPU Kernel 及其流依赖，封装成一个驻留在 GPU 驱动侧的静态执行 DAG；推理运行时，CPU 只需将新 Token 拷贝进**固定的静态输入缓冲（Static Buffer）**，调用一次 `graph.replay()`（仅耗时数微秒），即可瞬间激发整条数百个算子的 GPU 链条，彻底抹平 GPU 计算轨上的调度气泡！',
            '使用 CUDA Graph 必须牢记两大铁律：(1) **禁止图内动态内存分配与 CPU-GPU 同步**（如 `.item()` 或动态形状分支），输入输出指针地址必须在录制与回放间严格恒定；(2) **应对变长 Batch Size 的工程解法**——生产推理引擎（vLLM V1 / SGLang）会预先为一组离散 Batch 档位（如 `[1, 2, 4, 8, 16, 32, 64, 128]`）分别录制 CUDA Graph，运行期将当前批次向上 Padding 到最近档位回放；vLLM V1 甚至引入了 **Piecewise CUDA Graph**，将变长 Attention 切在图外、把其余全部线性层与 Norm 封装进静态图，兼得灵活调度与零派发延迟！',
          ],
          table: {
            headers: ['执行优化技术', '解决的核心瓶颈', '对动态 Shape 的兼容性', '工程接入成本', '典型 AI Infra 应用场景'],
            rows: [
              ['Eager PyTorch', '无（基线）', '完全灵活', '零成本', '算法原型验证与调试'],
              ['`torch.compile` (Inductor)', '自动算子融合（省 HBM IO）', '支持 `dynamic=True`，防 Graph Break', '极低（1 行代码）', '训练全流程（TorchTitan）、模型常规子模块融合'],
              ['CUDA Graph / `reduce-overhead`', '彻底消除 CPU Kernel Launch 气泡', '仅支持固定地址/离散档位 Padding', '低–中', '小 Batch Decode 推理引擎（vLLM V1 / SGLang 标配）'],
              ['手写 Triton / CuTe 内核', '算法级分块与片上复用极限压榨', '完全可控（传入运行时 stride/shape）', '中–高', 'FlashAttention、PagedAttention、Fused MoE、FP8/FP4 量化'],
            ],
          },
        },
        {
          id: 'triton-and-graph-code',
          heading: '实战代码：Triton Fused RMSNorm 与 CUDA Graph 录制回放范式',
          paragraphs: [
            '以下精炼代码同时展示了单次 HBM 往返的 Triton 融合 RMSNorm 核，以及消除小 Batch Decode CPU 瓶颈的显式 `CUDAGraph` 标准录制与回放套路（完整压测脚本见 `lab2_2` 与 `lab2_3`）：',
          ],
          code: {
            lang: 'python',
            filename: 'triton_rmsnorm_and_cudagraph.py',
            caption: '左侧为块级单程融合 Triton RMSNorm，右侧为静态缓冲 CUDA Graph 零开销回放',
            content: `import torch
import triton
import triton.language as tl

@triton.jit
def fused_rmsnorm_kernel(X_ptr, W_ptr, Y_ptr, stride_row, N_cols, eps, BLOCK_SIZE: tl.constexpr):
    row_id = tl.program_id(0)                              # 每个 Program 实例负责整行
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_cols
    x = tl.load(X_ptr + row_id * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / N_cols + eps)
    y = (x * inv_rms) * w
    tl.store(Y_ptr + row_id * stride_row + cols, y, mask=mask)

def capture_decode_graph(model: torch.nn.Module, sample_x: torch.Tensor):
    static_x = sample_x.clone()                            # 1. 分配固定地址的静态输入缓冲
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):                                 # 2. Warmup 触发分配器与缓存初始化
            static_y = model(static_x)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):                              # 3. 录制整段前向 DAG（无真实执行耗时）
        static_y = model(static_x)

    def run(new_x: torch.Tensor) -> torch.Tensor:
        static_x.copy_(new_x)                              # 4. 仅原地拷贝数据 + 单次 replay!
        g.replay()
        return static_y
    return run`,
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 2.2: torch.compile 与 CUDA Graph 消灭小 Batch Decode Launch 气泡',
          notebookPath: 'labs/notebooks/02_2_torch_compile_and_cuda_graph.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_2_torch_compile_and_cuda_graph.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_2_torch_compile_and_cuda_graph.ipynb',
          filePath: 'labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py',
          command: 'labs/.venv/bin/python labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py --cpu-demo',
          goal: '用 `torch.profiler` 抓出 16 层 Decode 单步触发的底层 ATen 算子发射风暴，对比 Eager、`torch.compile(mode="reduce-overhead")` 与显式 `torch.cuda.CUDAGraph` 静态图重放延迟，并绘制 Launch-Bubble 瀑布图。',
          expectedSignal:
            '实测 `torch.profiler` 捕获单步 **912 次 ATen 算子调用**（16 层）；`Batch=1` Decode 相对加速比达 **9.98×**，随批次增大至 `Batch=64` 收敛为 **6.55×**，7 项 `assert` 全绿！',
          keyHighlights: [
            '实测 `torch.profiler` 揭示 16 层 Decode 单步竟发射 **912 次 ATen 算子**，直观定位 CPU Launch 墙',
            '同台对比 Eager、`torch.compile(reduce-overhead)` 与显式 `CUDAGraph` 三大静态缓冲铁律',
            '量化 `B=1`（**9.98×**）vs `B=64`（**6.55×**）调度开销摊薄效应，附 Launch-Bubble 瀑布四联图',
          ],
          ablationTip:
            '调节 `#@param FOCUS_BATCH`（1/4/16/64）、`NUM_LAYERS`（8/16/32）与关闭 `ENABLE_CUDA_GRAPH=False`，观察小 Batch 下 GPU 空转气泡如何瞬间吞噬大半步时！',
        },
        {
          tier: 'colab',
          title: 'Lab 2.2: Triton Fused RMSNorm、Softmax 与 FlashAttn-2 CLI 压测',
          filePath: 'labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py',
          command: 'python labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py --benchmark',
          goal: '在 Colab T4/L4 或 RTX PRO 6000 终端直接对比 Eager PyTorch 与手写 Triton 融合内核的延迟与有效显存带宽（GB/s）。',
          expectedSignal: 'Triton 融合算子在数值精确对齐前提下，显著超越未融合 PyTorch 实现并给出真实 GB/s 带宽读数。',
        },
        {
          tier: 'gpu96',
          title: 'Lab 2.3: RTX PRO 6000 (96GB) 显式 CUDA Graph 终端微秒基准',
          filePath: 'labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py',
          command: 'python labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py --batch-size 1 --layers 16',
          goal: '在 RTX PRO 6000 96GB Blackwell 服务器命令行快速复现 `Batch=1` vs `Batch=64` 的微秒级 Decode 延迟差距。',
          expectedSignal: 'CUDA Graph 将小 Batch 多层 Decode 延迟压缩数倍，消除 Python 解释器逐算子派发延迟。',
          hardwareNote: '建议同时对比 `--batch-size 1` 与 `--batch-size 64`，验证静态图收益随单算子 GPU 执行时间拉长而收敛。',
        },
      ],
      quiz: [
        {
          question:
            '在单卡 GPU 上运行小 Batch（如 `B=1`）多层 LLM Decode 时，使用 CUDA Graph 相比 Eager PyTorch 往往能获得数倍加速，最根本的原因是什么？',
          options: [
            'CUDA Graph 自动把所有矩阵乘法转换成了 INT4 量化',
            '小 Batch 下单算子 GPU 执行时间极短，CPU 逐算子 Python 派发（Launch Overhead）成为主要瓶颈；CUDA Graph 将整段算子链预录制为静态图，通过单次 `replay()` 彻底抹平 CPU 派发气泡',
            'CUDA Graph 可以扩大 GPU 的物理 HBM 显存带宽',
            'CUDA Graph 会自动跳过 RMSNorm 和 RoPE 计算',
          ],
          answerIndex: 1,
          explanation:
            'CUDA Graph 并不改变单个 GPU 内核本身的计算量或显存带宽，它消除的是 CPU 到 GPU 指令队列之间的密集发射延迟与同步空隙；因此 Batch 越小、层数越深，CUDA Graph 收益越惊人。',
        },
        {
          question:
            '以下哪项操作放在 `with torch.cuda.graph(g):` 录制块内部会导致 CUDA Graph 录制失败或运行时报错？',
          options: [
            '执行纯 GPU 上的矩阵乘法与融合 RMSNorm',
            '调用 `loss.item()` 或依据 GPU 张量数值做动态 Python `if` 分支，从而触发 CPU-GPU 同步与动态控制流',
            '使用预先分配好的静态输入张量缓冲',
            '调用已编译好的 Triton 内核',
          ],
          answerIndex: 1,
          explanation:
            'CUDA Graph 要求整个执行拓扑与所有张量内存指针地址在录制期完全静态确定；任何需要把 GPU 数值回传 CPU 决定控制流的操作（如 `.item()`、`.nonzero()`）都会破坏静态捕获约束。',
        },
        {
          question:
            '与经典 CUDA C++ 相比，OpenAI Triton 编程模型的核心生产力优势来源于什么？',
          options: [
            'Triton 直接把代码编译到 CPU 上执行',
            'Triton 采用块级 SPMD 抽象，开发者仅需操作逻辑张量块与掩码加载，由编译器自动完成 Warp 内线程映射、合并访存与片上共享内存排布',
            'Triton 不需要 GPU 也能跑出 H100 峰值性能',
            'Triton 只能用于编写 Softmax，不能编写矩阵乘法',
          ],
          answerIndex: 1,
          explanation:
            '把开发者的心智负担从「单线程同步与共享内存 Bank 冲突」上移到「分块数据流与算术强度」，让算法与系统工程师能用几十行 Python 写出接近 CUTLASS 性能的高效 GPU 内核。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering (Chris Fregly)',
          location: 'Ch 11, 13–14 · CUDA Graphs, PyTorch Profiling, torch.compile & Triton',
          note: '系统覆盖 Nsight Systems/HTA 定位调度气泡、torch.compile 调优与 Triton 实战。',
          url: 'https://aispe.notlate.cn/',
        },
        {
          sourceId: 'hugging-infra',
          sourceTitle: 'Hugging-Infra 模型之下（Datawhale）',
          location: 'Part 03 (`03_Triton_Kernels`) & Part 04 (`18_CUDA_vs_Triton_vs_PyTorch`)',
          note: '最贴合中文开发者的 Triton 刷题实战营，涵盖 Fused SwiGLU、PagedAttention 与编译产物剖析。',
          url: 'https://github.com/datawhalechina/hugging-infra',
        },
        {
          sourceId: 'gpu-mode-and-triton-puzzles',
          sourceTitle: 'GPU MODE Lectures & Triton-Puzzles-Lite',
          location: 'Triton-Puzzles-Lite (12 关支持 Mac CPU 解释器) & PyTorch Compiler 讲座',
          note: '零显卡即可通关 12 道渐进式 Triton 块级编程题，并跟进 PyTorch 核心开发者一线剖析。',
          url: 'https://github.com/gpu-mode/lectures',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 5 章 · 算子分块、融合、编译栈与 CUDA Graph',
          note: '从延迟账本视角量化融合收益与 CUDA Graph 静态图分段捕获机制。',
        },
      ],
    },
  ],
};

export default MOD2;
