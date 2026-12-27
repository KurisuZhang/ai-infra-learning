import type { ModuleDef } from '../../types/curriculum';

export const MOD2: ModuleDef = {
  id: 'mod2',
  number: '02',
  title: 'GPU 微架构与算子编译执行',
  subtitle: '存储层次与 Tensor Core · FlashAttention-2/3/4 · Triton · torch.compile & CUDA Graph',
  estimatedHours: 7,
  accent: 'cyan',
  description:
    '拆开 GPU 芯片看 SM、Warp、SRAM 与 HBM 的速度落差，搞懂为什么「少搬数据比少算 FLOPs 更值钱」，并上手 FlashAttention-2/3/4、Triton 内核、`torch.compile` 与 CUDA Graph。',
  lessons: [
    // =========================================================================
    // Lesson 2.1: GPU Memory Hierarchy, Tensor Core & Data Movement
    // =========================================================================
    {
      id: 'mod2-gpu-microarch',
      moduleId: 'mod2',
      number: '2.1',
      title: 'GPU 存储层次、Tensor Core 与数据搬移第一性原理',
      subtitle: '同样是 $4096 \\times 4096$ 矩阵乘，总 FLOPs 一模一样，为什么耗时能差出十几倍？',
      readingMinutes: 12,
      difficulty: '进阶',
      tags: ['SM & Warp', 'HBM vs SRAM', 'Tensor Core', 'TMA', 'Blackwell SM120'],
      summary:
        '同样做一次 $4096 \\times 4096$ 矩阵乘，朴素写法和分块写法的总浮点运算量一模一样，在 H100 上耗时却能差出十几倍。差别全在存储金字塔：片上 SRAM 带宽比 HBM 高出一个数量级以上。本课梳理 SM/Warp 调度、Ampere → Hopper → Blackwell 硬件演变，以及 Tiling 和合并访存如何把数据留在片上反复利用。',
      oldVsNew: {
        oldTitle: '旧直觉：把 GPU 当平坦的大并行 CPU，只关心怎么减少运算量',
        oldDesc:
          '以为算子丢给 GPU 就会自动跑满，忽略主显存（HBM）和片上共享内存（SRAM）之间超过 10 倍的带宽与延迟差距。',
        newTitle: '现代 GPU 工程观：一切优化围绕「少碰 HBM + 多在 SRAM 里复用」',
        newDesc:
          '用分块（Tiling）把热数据钉在片上 SRAM/Register 反复喂给 Tensor Core，并用 Hopper TMA / Blackwell 异步拷贝硬件把搬运藏在计算后面。',
        whyChanged:
          '一次 FP16 乘加的能耗和延迟已经低到可以忽略，从 HBM 读 1 字节的代价高出两个数量级；到了 Blackwell，数据搬移和 SFU 特殊函数单元成了新的卡点。',
      },
      sections: [
        {
          id: 'sm-warp-memory-hierarchy',
          heading: 'SM、Warp 与四级存储金字塔',
          paragraphs: [
            'CPU 靠大缓存和分支预测压低单线程延迟，GPU 则把晶体管几乎全堆进上百个 **SM（流多处理器）** 和 Tensor Core，靠成千上万个活跃线程的零开销切换来掩盖访存等待。执行上按 Grid → Thread Block（CTA）→ **Warp（32 线程锁步）** 分层调度。',
            '硬件存储严格分成四级：SM 内单周期 Register（~256 KB/SM，单线程吃太多会压低 Occupancy）→ **Shared Memory / L1 SRAM**（164–256 KB/SM，全卡聚合带宽 20–50+ TB/s，是分块协作主战场）→ 全芯片 L2 Cache（40–128 MB）→ **主显存 HBM / GDDR7**（16–192 GB，带宽仅 0.3–8.0 TB/s，延迟数百周期）。铁律只有一句：能留在 SRAM 里算完的中间结果，绝不要写回 HBM 再读回来。',
          ],
          callout: {
            type: 'quant',
            title: '片上 SRAM vs 主显存：十倍以上的速度落差',
            body: 'H100 的 HBM3 带宽是 $3.35\\text{ TB/s}$，132 个 SM 的片上 SRAM 聚合带宽超过 $30\\text{ TB/s}$（总容量只有 ~30 MB）；RTX PRO 6000（SM120）的 GDDR7 带宽 $1.792\\text{ TB/s}$，188 个 SM 的片上 SRAM 同样快出一个数量级。算子优化本质就是拿这几十 MB 极快的 SRAM 当工作台。',
          },
        },
        {
          id: 'hopper-to-blackwell',
          heading: 'Ampere (SM80) → Hopper (SM90) → Blackwell (SM100 / SM120)',
          paragraphs: [
            'Ampere（A100）引入 `cp.async` 与 BF16 Tensor Core，撑起了 FlashAttention-1/2。到了 Hopper（H100），NVIDIA 加入专用硬件 DMA 引擎 **TMA（Tensor Memory Accelerator）** 和 WGMMA：过去需要大量线程手算地址搬数据，现在 1 个线程发一条描述符就能让 TMA 异步把整块 Tile 搬进 SRAM，由此催生了 **Warp Specialization**（专门派几组 Producer Warp 搬砖，Consumer Warpgroup 专心喂 Tensor Core），同时带来原生 FP8。',
            '到了 Blackwell，第 5 代 Tensor Core 新增原生 FP4（NVFP4 / MXFP4）。数据中心版 B200（SM100）配备 8 TB/s HBM3e、专用片上 TMEM 和双 CTA `tcgen05.mma`；工作站主力 **RTX PRO 6000（SM120）** 配 96GB ECC GDDR7（1792 GB/s）和 188 SM，同样支持原生 BF16/FP8/NVFP4，成为单卡测 70B 推理和现代算子的高性价比平台。',
          ],
          callout: {
            type: 'warning',
            title: 'Blackwell 的新卡点：非对称硬件扩展（Asymmetric Scaling）',
            body: '从 Hopper 到 Blackwell，Tensor Core 矩阵算力又翻了一倍，但负责 `exp`/`rsqrt` 的 **SFU 特殊函数单元**和 Shared Memory 带宽几乎没跟着翻倍。结果过去不起眼的 Softmax 指数计算突然成了拖慢 Tensor Core 的短板——这就是后面 FlashAttention-4 要用软件多项式模拟 `exp` 的直接原因。',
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
          heading: 'Elementwise 与分块 GEMM：Tiling 怎么把算术强度拉高几十倍',
          paragraphs: [
            '向量加、SiLU、RMSNorm 这类 Elementwise 算子读 1 个数、算 1 次、立刻写回 HBM，算术强度锁死在 $\\le 1\\text{ FLOP/Byte}$，再强的 Tensor Core 都帮不上忙，唯一办法是**算子融合**，让多个连续操作共用同一趟 HBM 读写。',
            '矩阵乘 $C = AB$ 如果朴素逐元素直接从 HBM 读，算术强度同样跌破 $1\\text{ FLOP/Byte}$。改用 **2D SRAM 分块**后，每个 CTA 把 $B_M \\times B_K$ 的 $A$ 块和 $B_K \\times B_N$ 的 $B$ 块拉进片上，一口气算完 $2 B_M B_N B_K$ 次乘加，每个字节在片上被复用 $T$ 次，算术强度立刻冲破 Roofline 拐点：',
          ],
          formula: {
            latex: '\\text{AI}_{\\text{tiled-GEMM}} = \\frac{2 B_M B_N B_K}{b \\cdot (B_M B_K + B_K B_N)} = \\frac{2}{b} \\cdot \\frac{B_M B_N}{B_M + B_N} \\xrightarrow{B_M = B_N = T} \\frac{T}{b}',
            caption: '2D Tiling 算术强度增益：取 $T=128$、BF16 ($b=2$)，片上复用直接把算术强度拉高 64 倍。',
          },
        },
        {
          id: 'coalescing-and-tiling-code',
          heading: '合并访存与有效带宽检查',
          paragraphs: [
            '写内核除了分块，还要盯紧两条工程底线：一是**合并访存（Memory Coalescing）**——同 Warp 的 32 个相邻线程必须访问连续对齐地址，让单次 128-Byte Cache Line 事务服务全 Warp；二是评估 Memory-Bound 算子别只看毫秒数，直接算它跑出了硬件峰值带宽的百分之几，超过 75%–85% 才算接近物理上限。',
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
            'TMA 接管了繁琐的多维坐标越界检查与异步拷贝，使 Producer Warp 专职发起数据预取、Consumer Warpgroup 专职吃满 WGMMA Tensor Core，实现数据搬移与计算流水重叠。',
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
            '当矩阵乘越来越快、而指数 `exp` 与 Shared Memory 读写速度相对滞后时，FlashAttention 等算子中占比原本很小的非矩阵乘（Non-MatMul）指令就会变成拖累 Tensor Core 利用率的主因。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 60–61 讲 · GPU 架构与存储层级（HBM / L2 / SRAM / Register）",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/60",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 18,
          isUserSource: true,
          prerequisite: "具备计算机组成原理 Cache 与内存层次基础",
          readGuide: "连续读完第 60 讲 GPU 架构与第 61 讲存储层级，记牢 Register → Shared Memory(SRAM) → L2 → HBM 之间每跨一级约 10× 的带宽/容量落差。",
          note: "最快的中文 GPU 硬件心智模型入门入口。",
        },
        {
          sourceId: "gpu-mode-and-triton-puzzles",
          sourceTitle: "Modal GPU Glossary（权威硬件术语图谱）",
          location: "Streaming Multiprocessor (SM) & Tensor Core 架构词条",
          url: "https://modal.com/gpu-glossary/device-hardware/streaming-multiprocessor",
          level: "L1",
          format: "article",
          qualityScore: 4.7,
          estimatedMinutes: 12,
          isUserSource: false,
          prerequisite: "无额外前置",
          readGuide: "配合 `tensor-core` 词条速览 SM 内 Warp Scheduler、Register File、Shared Memory 与 Tensor Core 的物理布局关系。",
          note: "遇到陌生 NVIDIA 硬件缩写（SM/Warp/TMA/Register Spill）时最干净的英文速查字典。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 4.1–4.4 节 · 加速器架构、计算单元、存储层次与数据搬移（PDF 第 118–146 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=118",
          pdfPage: 118,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 40,
          isUserSource: true,
          prerequisite: "已理解 SM/Warp/SRAM/HBM 基本角色",
          readGuide: "重点读第 4.2 节 Tensor Core 矩阵计算密度、第 4.3 节片上 SRAM 容量限制（p.134）与第 4.4 节 TMA 异步数据搬移（p.139），理解为什么 H100/Blackwell 的核心矛盾是「喂饱张量核」。",
          note: "从模型算力需求反推 GPU 硬件演进，覆盖 Hopper 到 Blackwell 架构差异。",
        },
        {
          sourceId: "aispe",
          sourceTitle: "AI Systems Performance Engineering（双语站 · 你的原资料）",
          location: "第 6–7 章 · GPU 架构、占用率与显存访问模式调优",
          url: "https://aispe.notlate.cn/chapters/ch06/",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: true,
          prerequisite: "了解 C/C++ 数组内存布局",
          readGuide: "重点读第 6 章线程层次与第 7 章（`chapters/ch07/`）合并访存（Coalescing）、Shared Memory Bank Conflict 与向量化加载（float4）。",
          note: "工业界 GPU 性能工程视角，直击 Hopper/Blackwell 实战调优。",
        },
        {
          sourceId: "jax-scaling-book",
          sourceTitle: "How to Scale Your Model（Google DeepMind Scaling Book）",
          location: "How to Think About GPUs（NVIDIA GPU 架构定量解析）",
          url: "https://jax-ml.github.io/scaling-book/gpus/",
          level: "L2",
          format: "article",
          qualityScore: 4.9,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "完成 Mod 1 Roofline 章节",
          readGuide: "重点看 H100/B200 芯片内部 SM 数量、Tensor Core 吞吐、HBM 带宽与 NVLink 带宽的一图流定量换算。",
          note: "用极度凝练的系统视角统一理解 GPU 单卡与多卡硬件上限。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · Stanford CS336 Spring 2025（中字）",
          location: "Lecture 05: GPUs（74 分钟完整单讲，系统梳理 GPU 硬件与性能瓶颈）",
          url: "https://www.bilibili.com/video/BV1emVhzZEwZ",
          level: "L3",
          format: "video",
          qualityScore: 5,
          estimatedMinutes: 74,
          isUserSource: false,
          prerequisite: "已读 L1/L2 GPU 存储层次基础",
          readGuide: "前半段看 GPU 执行模型与 Memory Coalescing/Control Divergence，后半段重点看 Tiling 矩阵乘与 Tensor Core 算术强度分析；时间紧可 1.5× 速观看。",
          note: "斯坦福 CS336 2025 春季原版 GPU 系统课单集，也可先花 10 分钟看 Cishoon 的 Tensor Core 科普（BV1dJ1Cz7Eo9）热身。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "04_CUDA_and_System_Optimization / 02_CUDA_Global_Memory_Coalescing.ipynb",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/04_CUDA_and_System_Optimization/02_CUDA_Global_Memory_Coalescing.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.6,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: "具备基本 CUDA 核函数语法认知",
          readGuide: "对比跨步访问与连续合并访问在 GPU 上的真实带宽差距，再顺手看同目录 `07_Tensor_Core_MMA_Programming.ipynb`。",
          note: "亲眼看到访存模式如何让同一张卡带宽差出 5–10 倍。",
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
      subtitle: '最终输出 $O$ 只有 2 MB，标准 Attention 却先在显存开辟 34 GB 中间矩阵',
      readingMinutes: 13,
      difficulty: '硬核',
      tags: ['FlashAttention-2', 'Online Softmax', 'Causal Block Skip', 'FA3 TMA/FP8', 'FA4 CuTe-DSL'],
      summary:
        '16K 序列长度、32 个注意力头的单层 Attention，最终输出 $O$ 只有 2 MB，朴素 PyTorch 实现却要在 HBM 里物化出 34.4 GB 的中间矩阵 $S$ 和 $P$。FlashAttention 不做任何数学近似，单靠片上分块 + Online Softmax + 反向重计算，就把显存压到 $O(N)$ 且提速数倍。本课推导分块递推公式，并跟进 Hopper FA3 与 Blackwell FA4。',
      oldVsNew: {
        oldTitle: '旧思路：觉得减少 FLOPs 才能提速，去搞各种稀疏/线性近似注意力',
        oldDesc:
          '标准写法分步跑 `Q@K.T` → `Mask` → `softmax` → `P@V`，每步把 $N \\times N$ 中间张量写回 HBM 再读出，长序列直接 OOM 且算力空转。',
        newTitle: 'IO-Aware 范式：精算不掉精度，用片上 SRAM 分块 + Online Softmax + 重计算换零物化',
        newDesc:
          '宁可反向多算一点点重计算 FLOPs，也绝不把 $N \\times N$ 矩阵落盘到 HBM；到 FA3/FA4 再针对 Hopper/Blackwell 加入异步流水、FP8 Hadamard 旋转与软件模拟 `exp`。',
        whyChanged:
          '长序列 Attention 的真正瓶颈是 $O(N^2)$ HBM IO 而不是浮点计算；只要全程留在 SRAM 里算完，精确注意力跑得比很多近似方法还快。',
      },
      sections: [
        {
          id: 'standard-attn-io-bottleneck',
          heading: '标准注意力的 O(N²) HBM 灾难',
          paragraphs: [
            '单头 $Q, K, V \\in \\mathbb{R}^{N \\times d}$ 的朴素实现要先把 $S = QK^\\top \\in \\mathbb{R}^{N\\times N}$ 写回 HBM，Softmax Kernel 再读回来写出 $P \\in \\mathbb{R}^{N\\times N}$，最后第二次 GEMM 再把 $P$ 读回乘 $V$。',
            '代入 $N=16384$、32 头、BF16 算一笔账：单层中间矩阵 $S, P$ 就要占掉 **34.4 GB 显存**和近百 GB 的无效 HBM 往返，而最后要保留的输出 $O$ 只有区区 2 MB。既然 $S$ 和 $P$ 只是过客，能不能按块留在片上 SRAM 里边算 Softmax 边累加 $O$？',
          ],
        },
        {
          id: 'online-softmax-math',
          heading: '从 3-Pass Softmax 到 FlashAttention-2 单循环递推',
          paragraphs: [
            '分块最大的障碍在于 Softmax 分母需要整行的全局最大值 $m$，扫到第 $j$ 块时根本不知道后面会不会冒出更大的数。**Online Softmax** 用一个很干净的代数修正绕开了它：寄存器里动态保存当前最大值 $m_i$、指数和 $\\ell_i$ 和未除以分母的累加输出 $\\tilde{O}_i$。一旦新块带来更大的 $m_i^{\\text{new}}$，把旧累加值整体乘上 $\\alpha = e^{m_i^{\\text{old}} - m_i^{\\text{new}}} \\le 1$ 就能精确对齐，等全部 $K_j, V_j$ 扫完后只在末尾除一次 $\\ell_i$。',
            '**FlashAttention-2** 把外循环改成 $Q$ 块（各 CTA 互不冲突），内循环扫 $K/V$ 块。遇到自回归的 Causal Mask 时，列起点大于行终点的上三角整块直接跳过（Causal Block Skipping），立省近一半算力和访存；反向传播也只存 $O$ 和每行标量 $L_i = m_i + \\log \\ell_i$，按需片上重算 $P_{ij}$，显存直接从 $O(N^2)$ 降到 $O(N)$。',
          ],
          formula: {
            latex: 'm_i^{\\text{new}} = \\max(m_i,\\, \\tilde{m}_{ij}), \\quad \\alpha = e^{m_i - m_i^{\\text{new}}}, \\quad \\ell_i^{\\text{new}} = \\alpha \\ell_i + \\text{rowsum}(\\tilde{P}_{ij}), \\quad \\tilde{O}_i^{\\text{new}} = \\text{diag}(\\alpha)\\tilde{O}_i + \\tilde{P}_{ij} V_j',
            caption: 'FlashAttention-2 核心分块递推（$\\tilde{P}_{ij} = \\exp(S_{ij} - m_i^{\\text{new}})$）；全部 $K_j, V_j$ 扫完后只在末尾执行一次 $O_i = \\text{diag}(\\ell_i)^{-1} \\tilde{O}_i$。',
          },
          callout: {
            type: 'quant',
            title: 'IO 复杂度证明与 lab2_1 真实测量数字',
            body: '设片上 SRAM 容量为 $M$，标准注意力 HBM 访问量是 $\\Theta(Nd + N^2)$，FlashAttention 降为 $\\Theta(N^2 d^2 / M)$。在 `lab2_1`（$H=8, d=64$ Causal）实测中：$N=1024$ 下 HBM IO 从 **68.00 MB 降到 19.03 MB（3.57×）**，有效 Tile 因 Causal Skip 从 256 减到 136，与 PyTorch SDPA 最大误差仅 $4.77 \\times 10^{-7}$。',
          },
        },
        {
          id: 'fa2-fa3-fa4-evolution',
          heading: '硬件换代倒逼算法改写：FA2 → FA3 (Hopper) → FA4 (Blackwell)',
          paragraphs: [
            '把 Ampere 时代的 FA2 直接搬到 H100 上，连一半峰值算力都跑不满。**FA3（Hopper）** 利用 TMA + WGMMA 做了 Producer-Consumer Warp Specialization 和两阶段 Ping-Pong 调度——一个 Warpgroup 算慢速 Softmax 的同时，另一个在 Tensor Core 上算下一块 GEMM，把 Softmax 藏进矩阵乘；同时用块量化 + 随机 Hadamard 旋转打散异常值，让 FP8 注意力误差降了 2.6 倍。',
            '2026 年的 **FA4（Blackwell SM100）** 则直面 2.1 课提到的非对称硬件扩展：用软件多项式模拟 `exp` 把指数计算分流到闲置 FMA 单元绕开 SFU 拥堵，最大值几乎不变时跳过冗余 Rescaling，借助 2-CTA MMA + TMEM 共享操作数，并用 Python **CuTe-DSL** 替代笨重 C++ 模板，把编译提速 20–30 倍的同时突破 1600+ TFLOPS。',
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
          heading: '35 行 PyTorch 读懂分块 FlashAttention-2',
          paragraphs: [
            '把下面的分块双循环和上面的递推式逐行对照（完整含 IO 统计见 `lab2_1_online_softmax_flash_attn.py`），再在下方模拟器里单步点几下，Online Softmax 的修正过程就会一清二楚。',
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
          '打开 Causal Mask 开关并点击「步进」或「播放」，观察上三角块如何被整体跳过、重缩放系数 α = exp(m_old - m_new) 如何实时修正累加输出，以及右侧 HBM IO 字节的悬殊差距。',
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
            'Online Softmax `+1000` 极端平移误差仅 `2.91e-11`；FlashAttn-2 ($N=137$) 与 SDPA 误差 `5.36e-07`；$N=512$ 下 HBM IO 削减 **3.26×**、峰值显存从 `8.50 MB` 骤降至 `0.52 MB`，10 项 `assert` 全绿。',
          keyHighlights: [
            'Online Softmax `+1000` 数值溢出平移测试误差 `2.91e-11`，FlashAttn-2 非整除长度 $N=137$ 误差 `5.36e-07`',
            '外循环 $Q$ 块 + Causal Tile Skip + 延迟归一化：$N=512$ 下削减 **3.26×** HBM IO，峰值显存 `8.50 -> 0.52 MB`',
            'Colab L4/A100 上同步编译运行真实 Triton 融合核与 `torch.profiler` 吞吐/显存四联图',
          ],
          ablationTip:
            '在 `#@param` 控制台将 `SEQ_LEN` 升至 1024、关闭 `ENABLE_CAUSAL_SKIP=False` 或勾选 `DISABLE_TILING_COMPARE=True`，亲眼见证上三角冗余算力与 $O(N^2)$ HBM 读写的爆炸差异。',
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
          question: '关于 FlashAttention 的加速机制与数学性质，以下哪项描述是**完全正确**的？',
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
            '这是 Activation Checkpointing 思想在算子级的直接应用：保存 $L_i = m_i + \\log \\ell_i$ 只需 $O(N)$ 显存，反向时只需一次片上指数运算即可精确恢复任意分块的 $P_{ij}$。',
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
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 84 讲 · FlashAttention（HBM 访存瓶颈与分块图解）",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/84",
          level: "L1",
          format: "article",
          qualityScore: 4.9,
          estimatedMinutes: 18,
          isUserSource: true,
          prerequisite: "理解 GPU HBM 慢、SRAM 快，且知道标准 Softmax 需要先求全局 max",
          readGuide: "先看标准 Attention 把 N×N 矩阵写回 HBM 的 IO 浪费，再看 Online Softmax 如何只扫描一遍就维持数值等价。",
          note: "最容易建立「为什么计算量略增但速度暴涨 3×」直觉的中文入门讲。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · RethinkFun",
          location: "Flash Attention 为什么那么快？原理讲解（18 分钟 · 11.8 万播放）",
          url: "https://www.bilibili.com/video/BV1UT421k7rA",
          level: "L1",
          format: "video",
          qualityScore: 4.8,
          estimatedMinutes: 18,
          isUserSource: false,
          prerequisite: "熟悉矩阵分块乘法与 Softmax 公式",
          readGuide: "重点看 08:00 之后 Online Softmax 的分块修正因子 alpha = exp(m_old - m_new) 逐步演示。",
          note: "高口碑中文动画讲解，看完后操作本站 FlashAttentionTiling 模拟器会立刻豁然开朗。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 5.2–5.3 节 · 算子分块、实际访存与融合流水执行（PDF 第 179–193 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=179",
          pdfPage: 179,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: "理解 Online Softmax 基本递推式",
          readGuide: "精读第 5.2 节分块大小受限于 SRAM 容量 M 的定量推导，以及第 5.3 节算子融合如何消除中间张量往返 HBM。",
          note: "从通用算子分块与融合原理高度把 FlashAttention 纳入系统设计框架。",
        },
        {
          sourceId: "aispe",
          sourceTitle: "AI Systems Performance Engineering（双语站 · 你的原资料）",
          location: "第 9–10 章 · 算术强度、Micro-Tiling 与 Warp Specialization 流水线",
          url: "https://aispe.notlate.cn/chapters/ch10/",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: true,
          prerequisite: "了解 Hopper GPU 的 TMA 与 Warp 概念",
          readGuide: "重点读第 10 章 Producer-Consumer 异步流水与 Warp Specialization——这正是 FlashAttention-3 在 Hopper 上压榨出 75% Tensor Core 利用率的核心武器。",
          note: "打通从 FA2 算法分块到 FA3/FA4 硬件异步流水线的关键桥梁。",
        },
        {
          sourceId: "hf-ultrascale-playbook",
          sourceTitle: "The Ultra-Scale Playbook（Hugging Face）",
          location: "Flash Attention 1–3 核心演进对比节选",
          url: "https://nanotron-ultrascale-playbook.static.hf.space/index.html#flash_attention_1-3",
          level: "L2",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 15,
          isUserSource: false,
          prerequisite: "已理解 FA1/FA2 分块思想",
          readGuide: "快速对比 FA1（外循环 KV）→ FA2（外循环 Q 减少非 MatMul 比例与提升序列并行）→ FA3（Hopper TMA + FP8 非相干处理）的三代跃迁。",
          note: "一页纵览三代 FlashAttention 演进逻辑，图表极其清晰。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "03_Triton_Kernels / 11_Triton_Flash_Attention.ipynb（Triton 手写 FA2）",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/03_Triton_Kernels/11_Triton_Flash_Attention.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.9,
          estimatedMinutes: 40,
          isUserSource: true,
          prerequisite: "具备基本 Triton `tl.load`/`tl.dot` 语法知识",
          readGuide: "逐行对照内核里的 `m_i`、`l_i`、`acc` 三个片上寄存器变量更新顺序，特别注意 FA2 把除以 `l_i` 推迟到循环结束的写法。",
          note: "配合 Stanford CS336 Assignment 2 手写一遍 Triton FA2，即可真正吃透在线 Softmax。",
        },
        {
          sourceId: "flash-attention-3-4",
          sourceTitle: "原始论文 · FlashAttention-2 & FlashAttention-3（Tri Dao）",
          location: "arXiv:2307.08691 (FA2) & arXiv:2407.08608 (FA3 Hopper 异步/FP8)",
          url: "https://arxiv.org/abs/2407.08608",
          level: "L4",
          format: "paper",
          qualityScore: 5,
          estimatedMinutes: 40,
          isUserSource: false,
          prerequisite: "已跑通 lab2_1 或 Triton FA2 实现，理解 TMA/WGMMA 与 FP8 基本格式",
          readGuide: "先跳过证明，重点精读 Section 3.1（Ping-Pong Warp-Specialization 流水线图 Fig. 1–2）与 Section 3.3（FP8 Block Quantization + Incoherent Hadamard 处理如何压低量化误差）。Blackwell FA4 可进一步延伸至 Dao-AILab/flash-attention 仓库。",
          note: "2025–2026 GPU 算子软硬件协同设计的最高水准论文之一。",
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
      subtitle: 'Batch=1 跑 16 层解码，为什么 GPU 轨满是空白缝隙，CPU 却 100% 满载？',
      readingMinutes: 12,
      difficulty: '进阶',
      tags: ['Kernel Fusion', 'OpenAI Triton', 'torch.compile', 'Inductor', 'CUDA Graph'],
      summary:
        '在 GPU 上用 Eager PyTorch 跑 Batch=1 的 16 层解码，抓 Profiler 会看到单步居然触发了 912 次底层 ATen 算子调用：CPU 派发一个算子要花 5–15 μs，比小算子在 GPU 上真跑的时间还长。本课理清手写 Triton、`torch.compile` 与 CUDA Graph 的分工边界，消灭访存浪费和调度气泡。',
      oldVsNew: {
        oldTitle: '旧做法：Eager PyTorch 逐行解释执行，性能不够就从头啃 C++ CUDA',
        oldDesc:
          '每条小运算都触发独立 Python 调度和一趟 HBM 往返；手写 CUDA C++ 又要操心线程索引、同步屏障和 Bank Conflict，开发周期长。',
        newTitle: '现代三层执行栈：`torch.compile` 自动融合 + Triton 定制核 + CUDA Graph 静态回放',
        newDesc:
          '常规融合交给 `torch.compile`/Inductor 自动生成 Triton；复杂分块算子用 Triton 块编程快速实现；小 Batch Decode 用 CUDA Graph 把几百次派发压成一次回放。',
        whyChanged:
          '现代 GPU 单算子执行快到几微秒，不消掉 Python Dispatch 墙和未融合的 HBM 往返，再强的卡在小 Batch 场景也跑不出速度。',
      },
      sections: [
        {
          id: 'python-dispatch-and-fusion',
          heading: '小 Batch Decode 的两个真实拖累：CPU 派发墙与未融合访存',
          paragraphs: [
            'Python 每执行一行张量操作，都要经过解释器、PyTorch Dispatcher、形状检查再入 CUDA 队列，单次 **Kernel Launch Overhead** 约 $5\\text{–}15\\text{ }\\mu\\text{s}$。在 RTX PRO 6000 上以 `Batch=1` 解码时，RMSNorm 或 RoPE 在 GPU 上真跑只要 $3\\text{ }\\mu\\text{s}$——CPU 派活的时间竟然比 GPU 干活还长，80 层模型单步上千次派发能白丢 5–15 ms。',
            '另一个浪费是未融合的 Elementwise 链：比如 `x.pow(2).mean().rsqrt() * x * weight` 在 Eager 下会拆成 5 个独立 Kernel，把同一份激活从 HBM 来回读写 5 趟，带宽白白损失四五倍。',
          ],
          callout: {
            type: 'insight',
            title: '按工程成本排序的优化三步法',
            body: '先上 `torch.compile`（1 行代码解决大部分自动算子融合）；再上 CUDA Graph（专治小 Batch Decode 的 CPU 派发气泡）；只有编译器推不出来的分块算法（FlashAttention、PagedAttention、块量化 FP8 GEMM）才自己写 Triton 或下沉 CuTe。',
          },
        },
        {
          id: 'triton-spmd-model',
          heading: 'OpenAI Triton：把 GPU 编程从「单线程」拉高到「张量块」',
          paragraphs: [
            '写 CUDA C++ 时你得站在单个线程视角操心 `__syncthreads()` 和共享内存 Bank 冲突。**Triton** 把编程粒度抬高到张量块（Blocked SPMD）：每个 Program 实例直接处理一整行或一块 $128 \\times 128$ Tile，你只需用类似 NumPy 的偏移量写 `tl.load(ptr + offs, mask=mask)` 和块内规约，底层编译器（TTIR → TTGIR → PTX）自动帮你做好线程映射、合并访存和软件流水。',
            '没有 NVIDIA 显卡也能练手：在 Mac 本地设 `TRITON_INTERPRET=1` 就能用纯 CPU 解释器跑通 `Triton-Puzzles-Lite` 全部 12 关，先把分块与掩码边界逻辑写对，再上 Colab GPU 看实测带宽和 PTX。',
          ],
        },
        {
          id: 'compile-and-cudagraph',
          heading: 'torch.compile 编译栈与 CUDA Graph 静态图捕获',
          paragraphs: [
            '**`torch.compile`** 由三段接力：TorchDynamo 拦截 Python 字节码抽成 FX 图（遇到 `tensor.item()` 或动态 Python 分支会触发 Graph Break 切碎图，需用 `TORCH_LOGS="graph_breaks"` 排查），AOTAutograd 联合追踪前反向，最后 TorchInductor 自动把融合子图编译成 Triton 内核。',
            '**CUDA Graph** 则直接把整段前向算子 DAG 录进 GPU 驱动：运行时只需把新数据拷进固定地址的静态输入缓冲，调用一次 `graph.replay()` 就能一口气拉起几百个内核，派发开销几乎归零。面对推理中不断变化的 Batch Size，vLLM V1 和 SGLang 会预先按离散档位（如 `[1, 2, 4, 8, 16, 32...]`）桶化录制；vLLM V1 更进一步用 **Piecewise CUDA Graph** 把变长 Attention 切在图外、把其余线性层和 Norm 全装进静态图。',
          ],
          table: {
            headers: ['执行优化技术', '解决的核心瓶颈', '对动态 Shape 的兼容性', '工程接入成本', '典型 AI Infra 应用场景'],
            rows: [
              ['Eager PyTorch', '无（基线）', '完全灵活', '零成本', '算法原型验证与调试'],
              ['`torch.compile` (Inductor)', '自动算子融合（省 HBM IO）', '支持 `dynamic=True`，防 Graph Break', '极低（1 行代码）', '训练全流程（TorchTitan）、模型常规子模块融合'],
              ['CUDA Graph / `reduce-overhead`', '彻底消除 CPU Kernel Launch 气泡', '仅支持固定地址/离散档位 Padding', '低–中', '小 Batch Decode 推理引擎（vLLM V1 / SGLang 标配）'],
              ['手写 Triton / CuTe 内核', '算法级分块与片上复用压榨硬件', '完全可控（传入运行时 stride/shape）', '中–高', 'FlashAttention、PagedAttention、Fused MoE、FP8/FP4 量化'],
            ],
          },
        },
        {
          id: 'triton-and-graph-code',
          heading: 'Triton 单遍融合 RMSNorm 与 CUDA Graph 录制模板',
          paragraphs: [
            '左边是单趟 HBM 读写的 Triton RMSNorm，右边是带预热与静态输入缓冲的 CUDA Graph 录制回放写法（完整计时对比见 `lab2_2` 和 `lab2_3`）。记住静态输入必须原地 `.copy_()`，绝不能重新赋值改掉显存指针。',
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
            '实测 `torch.profiler` 捕获单步 **912 次 ATen 算子调用**（16 层）；`Batch=1` Decode 相对加速比达 **9.98×**，随批次增大至 `Batch=64` 收敛为 **6.55×**，7 项 `assert` 全绿。',
          keyHighlights: [
            '实测 `torch.profiler` 揭示 16 层 Decode 单步发射 **912 次 ATen 算子**，直观定位 CPU Launch 墙',
            '同台对比 Eager、`torch.compile(reduce-overhead)` 与显式 `CUDAGraph` 三大静态缓冲铁律',
            '量化 `B=1`（**9.98×**）vs `B=64`（**6.55×**）调度开销摊薄效应，附 Launch-Bubble 瀑布四联图',
          ],
          ablationTip:
            '调节 `#@param FOCUS_BATCH`（1/4/16/64）、`NUM_LAYERS`（8/16/32）与关闭 `ENABLE_CUDA_GRAPH=False`，观察小 Batch 下 GPU 空转气泡如何吞噬大半步时。',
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
            '小 Batch 下单算子 GPU 执行时间极短，CPU 逐算子 Python 派发（Launch Overhead）成为主要瓶颈；CUDA Graph 将整段算子链预录制为静态图，通过单次 `replay()` 抹平 CPU 派发气泡',
            'CUDA Graph 可以扩大 GPU 的物理 HBM 显存带宽',
            'CUDA Graph 会自动跳过 RMSNorm 和 RoPE 计算',
          ],
          answerIndex: 1,
          explanation:
            'CUDA Graph 并不改变单个 GPU 内核本身的计算量或显存带宽，它消除的是 CPU 到 GPU 指令队列之间的密集发射延迟与同步空隙；因此 Batch 越小、层数越深，CUDA Graph 收益越明显。',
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
            '把开发者的心智负担从「单线程同步与共享内存 Bank 冲突」上移到「分块数据流与算术强度」，让工程师能用几十行 Python 写出接近 CUTLASS 性能的高效 GPU 内核。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 88–89 讲 · Triton 入门与 CUDA Graph（为什么小 Batch 需要图捕获）",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/88",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "写过 PyTorch 模型前向代码",
          readGuide: "连读第 88 讲（Triton 以 Block 为编程单位如何告别手动线程同步）与第 89 讲（CUDA Graph 如何把数百次 CPU Launch 打包成一次提交）。",
          note: "快速建立 Triton 与 CUDA Graph 分别解决「访存墙」与「CPU 调度墙」的清晰边界。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 5.4–5.5 节 · 编译器变换与运行时图重放/动态形状（PDF 第 194–210 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=194",
          pdfPage: 194,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: true,
          prerequisite: "已了解算子融合与 GPU Kernel Launch 延迟",
          readGuide: "重点读第 5.4 节编译器 IR 与融合选择（p.194）及第 5.5 节 CUDA Graph 在动态 Batch Size 下的桶化捕获（Bucketed / Piecewise Capture，p.202）。",
          note: "系统讲清推理引擎为何必须同时结合 `torch.compile` 与分段 CUDA Graph。",
        },
        {
          sourceId: "aispe",
          sourceTitle: "AI Systems Performance Engineering（双语站 · 你的原资料）",
          location: "第 12 & 14 章 · CUDA Graphs、PyTorch 编译器与 OpenAI Triton",
          url: "https://aispe.notlate.cn/chapters/ch14/",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 40,
          isUserSource: true,
          prerequisite: "熟悉 PyTorch Eager 执行流程",
          readGuide: "先看第 12 章（`chapters/ch12/`）CUDA Graph 静态显存地址约束，再精读第 14 章 TorchDynamo + TorchInductor 代码生成与自定义 Triton Kernel 集成。",
          note: "涵盖 PyTorch 2.x 编译栈到 Triton 调优最详尽的实战章节。",
        },
        {
          sourceId: "vllm-sglang-tech-blogs",
          sourceTitle: "vLLM 官方技术博客（2025）",
          location: "Introduction to torch.compile and How It Works with vLLM",
          url: "https://blog.vllm.ai/blog/2025-08-20-torch-compile",
          level: "L2",
          format: "article",
          qualityScore: 4.9,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "了解 CUDA Graph 无法捕获动态控制流的限制",
          readGuide: "重点看 vLLM V1 如何把计算图按 Attention 切分成多段 Piecewise CUDA Graph，从而绕开变长 KV Cache Attention 不能静态捕获的难题。",
          note: "真实生产推理引擎融合 `torch.compile` 与 CUDA Graph 的一手工程拆解。",
        },
        {
          sourceId: "gpu-mode-and-triton-puzzles",
          sourceTitle: "Triton-Puzzles-Lite（Mac 零显卡可跑 12 关算子闯关）",
          location: "GitHub 仓库 · 12 道渐进式 Triton 算子练习（支持 TRITON_INTERPRET=1）",
          url: "https://github.com/SiriusNEO/Triton-Puzzles-Lite",
          level: "L3",
          format: "code",
          qualityScore: 5,
          estimatedMinutes: 60,
          isUserSource: false,
          prerequisite: "熟悉 NumPy 广播与索引切片",
          readGuide: "直接在本地 Mac 设置 `TRITON_INTERPRET=1` 从 Puzzle 1 做到 Puzzle 12，重点攻克 2D Tiling、Masked Load/Store 与 Fused Softmax。",
          note: "不需要 NVIDIA 显卡就能掌握 Triton SPMD 编程思维的最高效练习。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · Cishoon（torch 编译器系列）",
          location: "vLLM 请求数一直在变，CUDA Graphs 还怎么用？（12 分钟 · 配套第 11/12 期）",
          url: "https://www.bilibili.com/video/BV1WTJ26XEoB",
          level: "L3",
          format: "video",
          qualityScore: 4.8,
          estimatedMinutes: 12,
          isUserSource: false,
          prerequisite: "知道 CUDA Graph 基本录制与重放概念",
          readGuide: "12 分钟直击动态 Batch 下 Padding 桶化捕获与 Piecewise Capture 原理；如需理清 Triton/CUTLASS/CuTe-DSL 关系，可加看同作者 BV1w7p56qES3（39 分钟）。",
          note: "中文 B 站少有的深度编译器与推理图捕获单集好课。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "03_Triton_Kernels / 18_Triton_Compilation_Artifacts_and_Execution.ipynb",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/03_Triton_Kernels/18_Triton_Compilation_Artifacts_and_Execution.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.7,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: "已写过至少 1 个 Triton Kernel",
          readGuide: "打开 Triton 编译中间产物（TTIR → TTGIR → LLIR → PTX），理解 `@triton.autotune` 的 `num_warps` 与 `num_stages` 如何影响寄存器溢出与软件流水。",
          note: "同目录 `21_Torch_Compile_Graph_Reuse.ipynb` 与 `04_CUDA.../11_CUDA_Graph_and_JIT_Compile.ipynb` 可一并动手复现。",
        },
      ],
    },
  ],
};

export default MOD2;
