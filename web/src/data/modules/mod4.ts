import type { ModuleDef } from '../../types/curriculum';

export const mod4: ModuleDef = {
  id: 'mod4',
  number: '04',
  title: '现代推理系统与极致优化',
  subtitle:
    'SLA Goodput · Chunked Prefill · Paged/RadixAttention · FP8/NVFP4 · Speculative/MTP · PD 分离与 MoE · vLLM V1 vs SGLang',
  badge: '重点加厚',
  estimatedHours: 16,
  accent: 'amber',
  description:
    '本平台核心专项深耕模块：面向 2025–2026 生产级 LLM 推理系统，用第一性原理穿透从单卡微秒级访存账本到百卡 PD/AF 分离与 MoE 专家并行的全栈机制。内置 7 节旗舰深度课程、5 大交互式实时模拟器、全套离线可验证 PyTorch/Python 实验以及面向个人 NVIDIA RTX PRO 6000（96GB Blackwell SM120）的完整压测调优手册。',
  lessons: [
    // =========================================================================
    // Lesson 4.1: 推理生命周期与 SLA 性能建模
    // =========================================================================
    {
      id: 'mod4-lifecycle-sla',
      moduleId: 'mod4',
      number: '4.1',
      title: '推理生命周期与 SLA 性能建模：Prefill vs Decode、TTFT/TPOT/ITL 与 Goodput',
      subtitle:
        '用临界批大小 $B^*$、KV 显存容量边界与双 SLA Goodput 建模穿透 2025–2026 现代推理负载',
      readingMinutes: 18,
      difficulty: '基础',
      tags: [
        'Prefill vs Decode',
        'Critical Batch Size',
        'TTFT / TPOT / ITL',
        'Goodput',
        'Agent & CoT Workload',
      ],
      summary:
        'LLM 推理不是单次前向传播，而是物理瓶颈截然相反的两阶段状态机：**算力受限（Compute-Bound）的 Prefill** 与 **显存带宽受限（Memory-Bound）的 Decode**。理解这一物理鸿沟、推导出临界批大小 $B^*$ 与 KV 容量天花板，并用满足 TTFT 与 P99 ITL 双重 SLA 约束的 **Goodput** 替代失真的裸吞吐，是掌握整个模块 4 一切优化技术的总纲。',
      oldVsNew: {
        oldTitle: '过时评测直觉：只看总 FLOPs、单请求延迟或离线裸吞吐（tokens/s）',
        oldDesc:
          '习惯用 `transformers.generate()` 测单条回复速度，或把 Batch 拉到爆显存后只汇报一个「总吞吐 tokens/s」，把 Prefill 和 Decode 当成同质计算，忽略尾延迟（P99 ITL）与多轮长上下文下的 KV 带宽压力。',
        newTitle: '2025–2026 服务建模范式：双阶段 Roofline + KV 耦合约束 + SLA Goodput 前沿',
        newDesc:
          '严格区分 Prefill（主导 TTFT，GEMM 算力密集）与 Decode（主导 TPOT/ITL，GEMV + KV 读取带宽密集），以 **Goodput（同时达标 TTFT 与 P99 ITL 的有效请求率）** 为唯一北极星，并针对多轮 Agent（长共享前缀）与 Reasoning CoT（超长输出）分别设计优化策略。',
        whyChanged:
          '现代 GPU 算力（1000–2000 TFLOPS FP8）远超显存带宽（1.8–3.35 TB/s），硬件拐点高达 500–600 FLOPs/Byte；同时在线业务与 Reasoning RL Rollout 对首字延迟、流式卡顿与每百万 Token 成本提出了极致联合约束。',
      },
      sections: [
        {
          id: 'two-phase-physics',
          heading: '两阶段执行物理机制：Compute-Bound Prefill 与 Memory-Bound Decode',
          paragraphs: [
            '当一条包含 $L_{\\text{in}}$ 个输入 Token 的请求进入 LLM 服务引擎后，推理生命周期被严格切分为两个物理特征完全对立的阶段。在 **Prefill（预填充）阶段**，全部 $L_{\\text{in}}$ 个 Prompt Token 通过一次大矩阵乘法（GEMM）并行通过 $L$ 层 Transformer，输出第一个新 Token 并物化出整段 Prompt 的 KV Cache。设模型单步激活参数量为 $P_{\\text{act}}$（稠密模型即总参数量 $P$，MoE 模型为单 Token 激活参数量），每个 Token 在线性层贡献约 $2 P_{\\text{act}}$ 次浮点运算（乘加各计 1 FLOP），则处理 $T = B \\cdot L_{\\text{in}}$ 个 Token 的计算量高达 $2 P_{\\text{act}} T$，而整份模型权重（体积 $W = P_{\\text{act}} b_w$，其中 $b_w$ 为每参数字节数）只需从显存读取一次。',
            '进入 **Decode（自回归解码）阶段** 后，由于严格的因果依赖，每个序列每一步只能推进 1 个 Token（总计 $T = B$ 个新 Token）。线性层退化为细长矩阵乘甚至矩阵-向量乘（GEMV）：GPU 每生成一个 Token 仍须把 **全部 $W$ 字节权重** 以及 **全部活跃序列历史上下文的 KV Cache** 完整搬运进片上 SRAM 一次！随着上下文长度 $L_{\\text{ctx}}$ 增长，Decode 阶段的算术强度不仅受限于小 Batch $B$，还会被 KV Cache 的线性读取流量持续稀释：',
          ],
          formula: {
            latex:
              'I_{\\text{prefill}} \\approx \\frac{2\\,B\\,L_{\\text{in}}}{b_w}, \\qquad I_{\\text{decode}}(B, L_{\\text{ctx}}) \\approx \\frac{2\\,B\\,P_{\\text{act}}}{P_{\\text{act}}\\,b_w + B\\,L_{\\text{ctx}}\\,\\text{KV}_{\\text{tok}}}',
            caption:
              'Prefill 与 Decode 阶段的算术强度（FLOPs/Byte）对比：当上下文极长导致 $B L_{\\text{ctx}} \\text{KV}_{\\text{tok}}$ 逼近甚至超过权重体积 $P_{\\text{act}} b_w$ 时，增大 Batch 也无法继续拉高 Decode 算术强度！',
          },
          callout: {
            type: 'quant',
            title: 'RTX PRO 6000（96GB Blackwell）三秒心算单请求 Decode 物理下限',
            body: '单卡 **RTX PRO 6000** 具备约 $1.8\\text{ TB/s}$ GDDR7 带宽与 $1000\\text{ TFLOPS}$ 原生 FP8 算力（拐点 $I_{\\text{ridge}} \\approx 556\\text{ FLOPs/Byte}$）。运行 **Qwen2.5-32B-FP8**（权重 $32.5\\text{ GB}$）时，Batch=1 单步仅搬运权重至少耗时 $32.5 / 1800 \\approx 18.1\\text{ ms}$（物理上限 $\\approx 55.4\\text{ tok/s}$）；运行 **Llama-3.3-70B-FP8**（权重 $70.6\\text{ GB}$）时，单步下限为 $70.6 / 1800 \\approx 39.2\\text{ ms}$（物理上限 $\\approx 25.5\\text{ tok/s}$）。此时 Tensor Core 实际利用率不足 **0.5%**——99% 以上的时间 GPU 都在空等显存数据！',
          },
        },
        {
          id: 'critical-batch-size',
          heading: '临界批大小 B* 与显存容量的双重天花板',
          paragraphs: [
            '为了把 Memory-Bound 的 Decode 推向算力吃满的 Compute-Bound 甜点区，我们需要不断增大并发批大小 $B$。忽略历史 KV 访存开销时，线性层恰好跨过硬件拐点 $I_{\\text{ridge}} = F_{\\text{peak}} / B_{\\text{mem}}$ 所需的批大小称为 **临界批大小（Critical Batch Size）$B^*$**。一个极其反直觉但至关重要的推论是：**当权重和计算同时从 BF16 切换到原生 FP8 时，$b_w$ 减半且 $F_{\\text{peak}}$ 翻倍，因此临界批大小 $B^*$ 实际上保持不变**（而若仅将权重压缩为 W4A16 却仍用 FP16 Tensor Core 计算，$b_w$ 缩小 4 倍而 $F_{\\text{peak}}$ 不变，$B^*$ 反而缩小 4 倍，能以更小 Batch 提前吃满算力！）。',
            '然而在真实生产环境中，很多模型在远未触及 $B^*$ 之前就已经撞上了第二堵墙——**KV Cache 显存容量上限 $B_{\\max}$**。可用 KV 显存池 $M_{\\text{KV}} = M_{\\text{usable}} - W - M_{\\text{runtime}}$ 决定了单卡同时能驻留的最大活跃序列数。如果 $B_{\\max} < B^*$，说明这张卡在当前模型与平均上下文长度下「永远喂不饱 Tensor Core」，必须借助 **FP8 KV Cache、GQA/MLA、Prefix Caching 或跨卡分片** 来扩大并发窗口。',
          ],
          formula: {
            latex:
              'B^*_{\\text{linear}} = \\frac{b_w}{2} \\cdot \\frac{F_{\\text{peak}}}{B_{\\text{mem}}}, \\qquad B_{\\max}^{\\text{KV}} = \\left\\lfloor \\frac{M_{\\text{usable}} - W - M_{\\text{runtime}}}{L_{\\text{avg}} \\cdot 2\\,L\\,n_{\\text{kv}}\\,d_h\\,b_{\\text{kv}}} \\right\\rfloor',
            caption:
              '推理系统的双天花板方程：左侧为算力饱和临界批大小 $B^*$，右侧为显存池允许的最大并发序列数 $B_{\\max}^{\\text{KV}}$。',
          },
          table: {
            headers: [
              '目标硬件（单卡）',
              '显存 / 带宽',
              'FP8 算力 / 拐点',
              '线性层 $B^*_{\\text{FP8}}$',
              '32B-FP8 可用 KV 池',
              '4K 上下文 $B_{\\max}^{\\text{KV}}$（FP8 KV）',
            ],
            rows: [
              [
                '**NVIDIA H100 SXM (80GB)**',
                '80 GB HBM3 / $3.35\\text{ TB/s}$',
                '$1979\\text{ TFLOPS}$ / $591$',
                '$\\approx 295\\text{ tok}$',
                '$\\approx 37.6\\text{ GB}$',
                '$\\approx 75$ 条序列（<$B^*$，KV 先满）',
              ],
              [
                '**RTX PRO 6000 (96GB Blackwell)**',
                '96 GB GDDR7 / $1.80\\text{ TB/s}$',
                '$1000\\text{ TFLOPS}$ / $556$',
                '$\\approx 278\\text{ tok}$',
                '$\\approx 52.3\\text{ GB}$',
                '$\\approx 105$ 条序列（96GB 显存优势显著）',
              ],
              [
                '**Google Colab L4 (24GB Ada)**',
                '24 GB GDDR6 / $0.30\\text{ TB/s}$',
                '$485\\text{ TFLOPS}$ / $1617$',
                '$\\approx 808\\text{ tok}$',
                '32B OOM（适跑 7B–14B）',
                '极高拐点：极易受限显存带宽',
              ],
            ],
          },
        },
        {
          id: 'sla-goodput-pareto',
          heading: '为什么裸吞吐会骗人：TTFT、TPOT、ITL 尾延迟与 Goodput',
          paragraphs: [
            '评估在线 LLM 推理系统时，必须拆解四个互相关联但物理意义截然不同的指标：**TTFT（Time To First Token）** 衡量请求从到达队列到吐出第 1 个 Token 的总耗时（包含排队等待 + Prefill 计算）；**ITL（Inter-Token Latency）** 是相邻两个输出 Token 之间的真实时间间隔，直接对应用户在屏幕前感受到的「瞬时卡顿」；**TPOT（Time Per Output Token）** 则是整条请求 Decode 阶段的平均每 Token 耗时，满足 $\\text{TPOT} = (T_{\\text{E2E}} - \\text{TTFT}) / (L_{\\text{out}} - 1)$。',
            '生产环境最致命的盲区在于 **用平均 TPOT 掩盖 P99 ITL 尖峰**。假设一条 100 Token 的回复中，有 99 步以 $19.5\\text{ ms}$ 流畅输出，但第 37 步因同卡插入了一条长 Prompt Prefill 而卡死 $372\\text{ ms}$：平均 TPOT 仅从 $19.5\\text{ ms}$ 涨到 $23.1\\text{ ms}$（看似毫无异常），而真实用户体验到的却是肉眼可见的半秒「假死」！因此现代评测体系（如 DistServe、vLLM V1 与我们的 Lab 4.1）均以 **SLA Goodput**——即单位时间内 **同时满足 TTFT 上限与 P99 ITL 上限** 的有效请求数——作为终极目标函数：',
          ],
          formula: {
            latex:
              '\\text{TPOT}_r = \\frac{T_{\\text{E2E},r} - \\text{TTFT}_r}{\\max(L_{\\text{out},r} - 1,\\; 1)}, \\qquad \\text{Goodput}(\\tau_{\\text{TTFT}}, \\tau_{\\text{ITL}}) = \\frac{1}{T_{\\text{wall}}} \\sum_{r=1}^{N} \\mathbb{I}\\!\\Big(\\text{TTFT}_r \\le \\tau_{\\text{TTFT}} \\;\\wedge\\; \\text{ITL}_{r,\\text{P99}} \\le \\tau_{\\text{ITL}}\\Big)',
            caption:
              'SLA Goodput 严格过滤掉超时或严重卡顿的「无效吞吐」，画出延迟-吞吐 Pareto 前沿（Pareto Frontier）的真实业务边界。',
          },
          callout: {
            type: 'warning',
            title: '警惕「裸吞吐幻觉（Throughput Mirage）」',
            body: '在 Lab 4.1 实测中，未切块的 Continuous Batching（vLLM V0 风格）把输出吞吐拉高到了 **290.7 tok/s**，几乎与 Chunked Prefill（**298.6 tok/s**）持平；但由于长 Prompt 抢占导致 P99 ITL 飙升至 **372.0 ms**（远超 100 ms SLA），其有效 Goodput 暴跌至 **0.61 req/s**，仅为 Chunked Prefill（**3.32 req/s**）的 **18.4%**！脱离 SLA 谈吞吐在生产部署中毫无意义。',
          },
          code: {
            lang: 'python',
            filename: 'serving_sla_model.py',
            caption: '25 行 Python 快速计算临界批大小 B*、KV 并发天花板与理论 TPOT/吞吐曲线',
            content: `def analyze_decode_envelope(
    params_b: float, n_layers: int, n_kv_heads: int, head_dim: int,
    vram_gb: float, bw_tb_s: float, peak_tflops: float,
    b_w: float = 1.0, b_kv: float = 1.0, avg_ctx: int = 4096,
):
    usable_gb = vram_gb * 0.92 - 3.5          # 92% 显存上限 - CUDA Graph/运行时预留
    weight_gb = params_b * b_w                # 权重显存 (GB)
    kv_pool_gb = max(0.0, usable_gb - weight_gb)
    kv_bytes_per_tok = 2 * n_layers * n_kv_heads * head_dim * b_kv
    b_max_kv = int((kv_pool_gb * (1024 ** 3)) // (avg_ctx * kv_bytes_per_tok))
    b_star = int((b_w / 2.0) * (peak_tflops * 1e12) / (bw_tb_s * 1e12))

    print(f"Weight={weight_gb:.1f}GB | KV Pool={kv_pool_gb:.1f}GB | B*={b_star} | B_max_KV={b_max_kv}")
    for b in [1, 8, 32, min(64, b_max_kv), b_max_kv]:
        bytes_read = weight_gb * 1e9 + b * avg_ctx * kv_bytes_per_tok
        t_mem_ms = (bytes_read / (bw_tb_s * 1e12)) * 1e3
        t_cmp_ms = (2.0 * params_b * 1e9 * b / (peak_tflops * 1e12)) * 1e3
        tpot_ms = max(t_mem_ms, t_cmp_ms)
        regime = "Compute" if t_cmp_ms > t_mem_ms else "Memory"
        print(f"  B={b:3d} -> TPOT={tpot_ms:5.1f}ms | System={b / (tpot_ms / 1e3):7.1f} tok/s | {regime}")

# RTX PRO 6000 (96GB, 1.8 TB/s, 1000 TFLOPS FP8) + Qwen2.5-32B-FP8
analyze_decode_envelope(32.5, 64, 8, 128, vram_gb=96, bw_tb_s=1.8, peak_tflops=1000)`,
          },
        },
        {
          id: 'workload-shift-2026',
          heading: '2025–2026 负载剧变：从单轮问答到多轮 Agent 与长思维链（CoT）',
          paragraphs: [
            '2023 年的经典推理基准（ShareGPT 短对话）早已不能代表 2025–2026 的真实生产流量。今天集群中超过 70% 的算力被两类极端相反的新型负载吞噬：**多轮工具调用 Agent / 长文档 RAG** 与 **长思维链推理模型（DeepSeek-R1 / o3 风格 CoT 与 RLVR Rollout）**。',
            '这两类负载对硬件的施压点完全错位：Agent 多轮对话每一轮都携带数万 Token 的 System Prompt、工具 Schema 与历史轨迹（前缀重合率高达 70%–95%），如果缺乏前缀缓存与切块调度，GPU 将被重复 Prefill 彻底打满；而长 CoT 推理则是短短几百字提问触发 4K–16K Token 的超长自回归思考链，Decode 显存容量、带宽吞吐与单流解码速度直接决定了端到端等待时间。下表将三类负载与后续 6 节课程的核心优化手段精准对齐：',
          ],
          table: {
            headers: [
              '典型工作负载',
              '输入 / 输出长度特征',
              '核心物理瓶颈',
              '最敏感 SLA 风险',
              '对应 Mod 4 核心优化杠杆',
            ],
            rows: [
              [
                '**交互式短对话（Chat）**',
                '$L_{\\text{in}} \\sim 256$, $L_{\\text{out}} \\sim 256$',
                '小 Batch Decode 权重带宽 + CPU 调度开销',
                'P99 ITL 卡顿与低并发单流速度',
                'Continuous Batching (4.2) · CUDA Graph (4.7) · Speculative/MTP (4.5)',
              ],
              [
                '**多轮 Agent / 长 RAG**',
                '$L_{\\text{in}} \\sim 4\\text{K–}64\\text{K}$, $L_{\\text{out}} \\sim 128\\text{–}512$（$L_{\\text{in}} \\gg L_{\\text{out}}$）',
                'Prefill 算力抢占 + 重复前缀重算 + KV 容量碎片',
                'TTFT 排队爆炸 + 混布时拖垮同卡 Decode P99 ITL',
                'Chunked Prefill (4.2) · RadixAttention / FlashInfer Cascade (4.3) · 偏 P 的 PD 分离 (4.6)',
              ],
              [
                '**长 CoT 推理 / GRPO Rollout**',
                '$L_{\\text{in}} \\sim 512\\text{–}2\\text{K}$, $L_{\\text{out}} \\sim 2\\text{K–}16\\text{K}$（$L_{\\text{out}} \\gg L_{\\text{in}}$）',
                'KV Cache 容量天花板 + 权重与 KV 联合 HBM 带宽',
                '长尾请求占坑 OOM Preemption + 端到端推理过慢',
                'FP8 权重 + FP8 KV / NVFP4 (4.4) · MTP/EAGLE-3 (4.5) · 偏 D 的 PD 分离 + Wide-EP (4.6)',
              ],
            ],
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 1.1 · Roofline 量化模型与真实 GPU 带宽/算力微基准（Colab Ultra）',
          notebookPath: 'labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb',
          filePath: 'labs/01_llm_quant/lab1_1_roofline_calculator.py',
          command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_1_roofline_calculator.py',
          keyHighlights: [
            '在 Colab L4/A100（或本地 MPS `38.4 GB/s` / GEMM `0.07 → 1.58 TFLOPS`）实测 HBM 带宽与矩阵乘算力，直接投射到 Log-Log Roofline 折线上',
            '精准核算 RTX PRO 6000 (96GB) BF16 拐点 `279.0 F/B`、W4A16 临界批大小 $B^* = 70$，以及 Llama-3-70B BF16 (OOM) vs FP8/W4A16 (FIT) 显存账本',
            '内嵌 4 联 `matplotlib` 仪表盘与 10 项自动化 `assert`（含实测带宽严格 $\\le$ 物理峰值校验）',
          ],
          ablationTip:
            '调节 `#@param DECODE_BATCH`（`1 → 128`）与 `PRECISION`（`bf16 / fp8 / w4a16`），对比切换 `TARGET_GPU_KEY`（`rtx_pro_6000` vs `l4`）时红蓝工作点跨过 Ridge Point 的跃迁轨迹。',
          goal: '在 Colab Ultra 一键实测 GPU 算力与 HBM 带宽上限，把真实测量点叠加在 Roofline 理论屋顶上，建立 Prefill vs Decode 瓶颈与临界批大小 $B^*$ 的肌肉记忆。',
          expectedSignal:
            '输出 4 联 Roofline 仪表盘与多卡部署矩阵，清晰验证小 Batch Decode 落于深 Memory-Bound 区及 `B*(W4A16)` 缩小 4× 的规律。',
        },
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.1 · 真实 Qwen2.5 Prefill/Decode 实测 + Goodput 调度对比（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_1_batching_and_chunked_prefill.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_1_batching_and_chunked_prefill.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_1_batching_and_chunked_prefill.ipynb',
          filePath: 'labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
          keyHighlights: [
            '实时加载 `Qwen/Qwen2.5-0.5B` 测出 1024-token Prefill 与单步 Decode 的真实延迟倍率高达 **`29.87×`**',
            '用实测参数校准调度器，直观印证裸吞吐接近的两个策略（`290.7` vs `298.6 tok/s`）在 SLA Goodput 上却相差 **5.44×（`0.61` → `3.32 req/s`）**',
            '内嵌 3 张高清 `matplotlib` 图（Prefill/Decode 阶梯图、三策略 GPU 槽位 Gantt 图与 Budget Pareto 前沿）',
          ],
          ablationTip:
            '把 `#@param ITL_P99_SLA_MS` 从 `250.0` 逐步收紧到 `80.0`，并调高 `LONG_PROMPT_RATIO`（`0.05 → 0.50`），直观看到裸吞吐几乎不变但未切块策略的 Goodput 瞬间崩塌！',
          goal: '将真实的 `Qwen2.5` 两阶段延迟测量与 SLA Goodput 建模打通，用第一手实测数据破除「只看裸吞吐」的评测幻觉。',
          expectedSignal:
            '真实测出 Prefill/Decode 耗时倍率，并输出 Static（`0.17 req/s`）、Continuous（`0.61 req/s`）与 Chunked-512（`3.32 req/s`）的完整 SLA 对比图与 13 项 `assert` 全绿。',
        },
      ],
      quiz: [
        {
          question:
            '在单卡 RTX PRO 6000（显存带宽 $1.8\\text{ TB/s}$，FP8 算力 $1000\\text{ TFLOPS}$，BF16 算力 $500\\text{ TFLOPS}$）上运行线性层 Decode，仅考虑权重搬运，FP8 下的临界批大小 $B^*_{\\text{FP8}}$ 与 BF16 下的 $B^*_{\\text{BF16}}$ 分别约为多少？',
          options: [
            '$B^*_{\\text{FP8}} \\approx 139$，$B^*_{\\text{BF16}} \\approx 278$',
            '两者完全相同，均约为 $278$ 个 Token',
            '$B^*_{\\text{FP8}} \\approx 556$，$B^*_{\\text{BF16}} \\approx 278$',
            '$B^*_{\\text{FP8}} \\approx 64$，$B^*_{\\text{BF16}} \\approx 512$',
          ],
          answerIndex: 1,
          explanation:
            '代入临界批大小公式 $B^* = \\frac{b_w F_{\\text{peak}}}{2 B_{\\text{mem}}}$：FP8 下 $b_w=1, F_{\\text{peak}}=1000$，得 $B^* = \\frac{1 \\times 1000}{2 \\times 1.8} \\approx 278$；BF16 下 $b_w=2, F_{\\text{peak}}=500$，得 $B^* = \\frac{2 \\times 500}{2 \\times 1.8} \\approx 278$！权重字节减半恰好抵消了 Tensor Core 算力翻倍，因此两者临界批大小相同，但 FP8 的绝对吞吐翻倍、延迟减半。',
        },
        {
          question:
            '某在线推理系统在压测中测得平均 TPOT 仅 $23\\text{ ms}$（远低于 $50\\text{ ms}$ 目标），但流式对话用户却频繁投诉回复过程「一卡一顿」。以下哪项指标最直接暴露了根因？',
          options: [
            '模型参数量（Billion Parameters）',
            'P99 ITL（相邻 Token 间延迟的 99 分位尾延迟）',
            '离线总 Output Throughput（tok/s）',
            'GPU 显存总容量（VRAM GB）',
          ],
          answerIndex: 1,
          explanation:
            'TPOT 是整条回复的平均每 Token 耗时，少数几次长达 $300\\text{–}500\\text{ ms}$ 的 Prefill 抢占停顿会被上百个 $20\\text{ ms}$ 的正常解码步平均稀释掉；只有 P99 ITL 能精准捕捉单步生成卡顿（Generation Stall）。',
        },
        {
          question:
            '对于一个平均上下文长达 $L_{\\text{ctx}} = 32768$ 的多轮 Agent 服务，即使把批大小 $B$ 增大到 128，Decode 阶段依然呈现 Memory-Bound，最核心的物理原因是？',
          options: [
            '长上下文使 Attention 中 KV Cache 的读取字节数随 $B \\cdot L_{\\text{ctx}}$ 同步线性增长，稀释了整体算术强度',
            'GPU 在 $B=128$ 时会自动降频 80%',
            'RoPE 位置编码在长上下文下无法在 GPU 上并行计算',
            'Tokenizer 解码速度随 Batch Size 呈指数下降',
          ],
          answerIndex: 0,
          explanation:
            'Decode 算术强度为 $I \\approx \\frac{2 B P_{\\text{act}}}{P_{\\text{act}} b_w + B L_{\\text{ctx}} \\text{KV}_{\\text{tok}}}$。权重搬运成本可被 $B$ 均摊，但每条序列独享的 KV Cache 读取量与 $B$ 同步放大；当 $B L_{\\text{ctx}} \\text{KV}_{\\text{tok}} \\gg P_{\\text{act}} b_w$ 时，Decode 注意力退化为 $I \\approx 2/b_{\\text{kv}}$ 的纯访存极限，增大 $B$ 亦无法突破。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra：量化分析与系统设计（李博杰 v1.0）',
          location: '第 1–3 章 & 第 8.1 节 · 量化估算与推理负载建模',
          note: '给出完整的 Prefill/Decode 字节账本、多轮 Agent/RL 负载特征及 RTX PRO 6000 硬件参数分析。',
        },
        {
          sourceId: 'jax-scaling-book',
          sourceTitle: 'How to Scale Your Model（Google DeepMind Scaling Book）',
          location: 'Part 7 · Inference & Serving Rooflines',
          note: '最清晰的第一性原理推导：临界批大小 B*、KV Cache 带宽瓶颈与精度拐点迁移。',
          url: 'https://jax-ml.github.io/scaling-book/',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 3 章 · 单机推理 Roofline 与性能指标账本',
          note: '系统拆解 TTFT、TPOT、ITL 与 Goodput 工程权衡。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering（Chris Fregly）',
          location: 'Ch 15–16 · LLM Serving Metrics & Profiling',
          note: '从生产 Profiling 视角界定在线服务 SLA 与吞吐-延迟 Pareto 测量规范。',
          url: 'https://aispe.notlate.cn/',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.2: 批处理与请求调度演进
    // =========================================================================
    {
      id: 'mod4-batching-chunked-prefill',
      moduleId: 'mod4',
      number: '4.2',
      title: '批处理与请求调度演进：Static Batching → Continuous Batching → Chunked Prefill',
      subtitle:
        '用实测数据拆解队头阻塞、长 Prompt 抢占停顿与 Sarathi-Serve / vLLM V1 算力「搭便车」调度革命',
      readingMinutes: 20,
      difficulty: '进阶',
      tags: [
        'Static Batching',
        'Continuous Batching',
        'Chunked Prefill',
        'Sarathi-Serve',
        'vLLM V1',
        'P99 ITL',
      ],
      summary:
        '批处理调度器是推理引擎的大脑。本节沿着三代工业演进轨迹，量化剖析 **Static Batching** 的双向 Padding 与队头阻塞、**Continuous Batching（Orca / vLLM V0）** 隐藏的 **P99 ITL 生成卡顿（372 ms 停顿）**，以及 **Chunked Prefill（Sarathi-Serve / vLLM V1）** 如何通过固定 Token 预算实现 Prefill 搭便车，在实测中将 P99 ITL 压低 **6.89×**、将 Goodput 暴涨 **5.44×**！',
      oldVsNew: {
        oldTitle: '旧范式：Static Batching 静态凑批 & vLLM V0 分离式 Prefill-Decode 调度',
        oldDesc:
          'Static Batching 强迫整批请求同进同出，产生严重 Padding 与队头阻塞；第一代 Continuous Batching（vLLM V0）虽实现迭代级进出，但仍把 Prefill 与 Decode 拆成互斥步——一条 4K 长 Prompt 就会冻结同卡全部正在流式输出的 Decode 用户数百毫秒。',
        newTitle: '2025–2026 现代范式：统一 Token 预算的 Continuous + Chunked Prefill（vLLM V1 / Sarathi）',
        newDesc:
          '彻底废除独立的 Prefill/Decode 步概念：每次 GPU 前向统一分配固定 `token_budget`（如 512–1024），优先保障全部活跃 Decode 请求（各占 1 Token），再将剩余预算切分给待执行的 Prefill Chunk 混批同跑，既压平 P99 ITL 又白嫖 Decode 闲置算力！',
        whyChanged:
          '真实流量混杂了 256 Token 闲聊与 4K–32K 长文档 RAG，只有在统一 Token 预算下把长 Prefill 切片化并与 Memory-Bound 的 Decode 混批，才能同时守住 TTFT、P99 ITL 与高 MFU 三重目标。',
      },
      sections: [
        {
          id: 'static-batching-pathology',
          heading: '静态批处理的三大结构性浪费：凑批等待、双向 Padding 与队头阻塞',
          paragraphs: [
            '在传统 CNN 或早期 PyTorch Serving 中，批处理意味着把 $B$ 条请求打包成一个规则张量 `[B, L_max]` 同步运行到底。然而 LLM 生成任务具有极强的 **长度异质性（Length Heterogeneity）**——同一批次内既可能有 128 Token 提问 + 30 Token 回复的短请求，也可能有 4096 Token RAG 文档 + 512 Token 总结的长请求。Static Batching 由此引爆三重结构性损耗：',
            '第一是 **凑批排队（Batch Formation Delay）**，早到的请求必须干等批次凑满才能启动；第二是 **Prompt 侧 Padding 浪费**，短 Prompt 必须填充至 $\\max_i L_{\\text{in},i}$；第三是最致命的 **Decode 侧队头阻塞（Head-of-Line Blocking）**——已生成 `<EOS>` 结束符的短请求无法释放 GPU 槽位，被迫陪跑整批最长序列直到 $\\max_i L_{\\text{out},i}$！其无效计算占比高达 $1 - \\bar{L}_{\\text{out}} / \\max_i L_{\\text{out},i}$。在我们的 Lab 4.1 混合负载实测中（48 条请求，75% 短对话 + 25% 2K–4K 长 RAG），Static Batching（$B=8$）白白算了 **84,916 个无效 Padding Token**，P50/P99 TTFT 恶化至 **11,547.9 / 21,995.1 ms**，MFU 仅 **16.7%**，SLA Goodput 几乎归零（**0.17 req/s**）。',
          ],
          formula: {
            latex:
              '\\text{PadWaste}_{\\text{static}} = \\sum_{i=1}^{B} \\Big[(\\max_j L_{\\text{in},j} - L_{\\text{in},i}) + (\\max_j L_{\\text{out},j} - L_{\\text{out},i})\\Big]',
            caption:
              'Static Batching 在输入与输出两端同时承受木桶效应，单条长尾请求即可拉垮整个批次的吞吐与排队延迟。',
          },
        },
        {
          id: 'continuous-batching-and-stall',
          heading: '迭代级调度（Continuous Batching）与隐藏的「生成卡顿」陷阱',
          paragraphs: [
            '2022 年 **Orca** 与 2023 年 **vLLM V0** 掀起了第一轮调度革命——**Continuous Batching（又称 Iteration-Level Scheduling）**。其核心洞察极其优雅：把调度粒度从「请求级」细化到「单次前向迭代级（Iteration）」。只要某条请求在当前步吐出 `<EOS>`，下一毫秒它的槽位立刻释放给等待队列中的新请求；同时利用 **Selective Batching / Ragged Tensor** 思想，把每个序列不同长度的 Attention 分别执行，再将全部 Token 拼接成二维平铺张量 `[total_tokens, d_model]` 统一送入 QKV/O/FFN 线性投影，实现 **0 个 Padding Token**！',
            '然而，纯 Continuous Batching（未切块）在线上混合负载中暴露出了一个隐蔽却致命的缺陷——**Prefill-Decode 互相抢占引发的生成卡顿（Generation Stall）**。以默认 **Prefill-Prioritizing（优先首字）** 的 vLLM V0 为例：当 15 个用户正在以 $19.6\\text{ ms/tok}$ 丝滑流式输出时，突然新到达一条 4,096 Token 的长 RAG 请求。引擎暂停所有 Decode 槽位，独占 GPU 执行整段 4K Prefill，瞬间在所有 15 个用户的输出流中砸出一道长达 **372.0 ms 的 P99 ITL 断层**！反过来若改成 Decode 优先，则新来的长 Prompt 被无限饿死，TTFT 直接雪崩。',
          ],
          callout: {
            type: 'warning',
            title: '为什么 vLLM V0 的 Prefill / Decode 二选一本质上是无解死局？',
            body: '因为未经切分的长 Prefill 是不可抢占的「巨无霸原子操作」：一条 8K Prompt 的 Prefill 耗时可达数百毫秒，无论调度器偏向谁，要么牺牲在途用户的 P99 ITL（卡顿），要么牺牲新用户的 TTFT（饥饿）。打破死局的唯一方法，就是把长 Prefill 劈成微秒级可控的「小碎块」！',
          },
        },
        {
          id: 'chunked-prefill-piggybacking',
          heading: 'Chunked Prefill 与算力「搭便车（Piggybacking）」原理',
          paragraphs: [
            '**Sarathi-Serve（OSDI 2024）** 提出并被 **vLLM V1** 与 **SGLang** 全面采纳为默认机制的 **Chunked Prefill（分块预填充）**，彻底终结了 Prefill 与 Decode 的互斥对立。其设计只有一条黄金法则：为每一次 GPU 前向迭代设定一个严格的 **Token 预算（`token_budget`，即 `max_num_batched_tokens`）**。调度器先为当前所有活跃 Decode 请求各保留 1 个 Token（共 $N_{\\text{dec}}$ 个），再用剩余预算 $C_{\\text{pref}} = B_{\\text{tok}} - N_{\\text{dec}}$ 从待执行 Prompt 中切出一小块，与 Decode Token 拼进 **同一个 Hybrid Batch** 联合执行前向传播！',
            '这一招的物理精妙之处叫做 **算力搭便车（Compute Piggybacking）**：回顾 4.1 节的 Roofline 模型，单步执行 $N_{\\text{dec}}=16$ 个 Decode Token 时，GPU 必须把整份权重从显存读一遍，但算力只用了不到 6%。此时往同一个前向步里顺手塞进 $C_{\\text{pref}} = 256\\text{–}512$ 个 Prefill Token，权重依然只读这 **一次**！只要混批总 Token 数 $N_{\\text{dec}} + C_{\\text{pref}}$ 不大幅超过临界批大小 $B^*$，这几百个 Prefill Token 几乎「免费」蹭用了原本闲置的 Tensor Core，每步耗时稳定锚定在几十毫秒内！',
          ],
          formula: {
            latex:
              'T_{\\text{hybrid}}(N_{\\text{dec}}, C_{\\text{pref}}) \\approx \\max\\!\\left(\\frac{W + \\text{KV}_{\\text{read}}}{B_{\\text{mem}}},\\; \\frac{2\\,P_{\\text{act}}\\,\\big(N_{\\text{dec}} + C_{\\text{pref}}\\big)}{F_{\\text{peak}}}\\right) + T_{\\text{attn}}, \\qquad N_{\\text{dec}} + C_{\\text{pref}} \\le B_{\\text{tok}}',
            caption:
              '混批单步延迟方程：只要总预算 $B_{\\text{tok}}$ 靠近硬件临界批大小 $B^*$，Prefill 分块即可完美隐藏在 Decode 权重读取阴影下，同时锁死最大单步 ITL 上界。',
          },
          table: {
            headers: [
              '调度策略（Lab 4.1 实测 · Qwen2.5-32B-FP8 @ RTX PRO 6000）',
              'TTFT P50 / P99',
              'ITL P50 / P99',
              'Output tok/s',
              'SLA Goodput',
              'PadTok 浪费',
              '有效 MFU',
            ],
            rows: [
              [
                'Static Batching ($B=8$)',
                '11547.9 / 21995.1 ms',
                '20.5 / 21.0 ms',
                '120.0 tok/s',
                '0.17 req/s',
                '84,916',
                '16.7%',
              ],
              [
                'Continuous Batching (vLLM V0, $B=16$)',
                '277.0 / 1352.4 ms',
                '19.6 / **372.0 ms**',
                '290.7 tok/s',
                '0.61 req/s',
                '0',
                '40.1%',
              ],
              [
                'Chunked Prefill (`budget=128`)',
                '311.3 / 938.9 ms',
                '19.2 / **19.6 ms**',
                '298.2 tok/s',
                '3.31 req/s',
                '0',
                '41.1%',
              ],
              [
                'Chunked Prefill (`budget=256`)',
                '71.4 / **581.6 ms**',
                '19.5 / **27.6 ms**',
                '298.7 tok/s',
                '**3.32 req/s**',
                '0',
                '**41.2%**',
              ],
              [
                '**Chunked Prefill (`budget=512` 甜点)**',
                '**55.7** / 598.8 ms',
                '19.5 / **54.0 ms**',
                '298.6 tok/s',
                '**3.32 req/s**',
                '0',
                '**41.2%**',
              ],
              [
                'Chunked Prefill (`budget=1024`)',
                '162.6 / 810.5 ms',
                '19.5 / 106.6 ms',
                '298.3 tok/s',
                '0.62 req/s（越 SLA 悬崖）',
                '0',
                '41.1%',
              ],
              [
                'Chunked Prefill (`budget=2048`)',
                '182.2 / 856.2 ms',
                '19.6 / 206.7 ms',
                '298.3 tok/s',
                '0.62 req/s',
                '0',
                '41.1%',
              ],
            ],
          },
          callout: {
            type: 'quant',
            title: '读懂 Lab 4.1 的 Token Budget 悬崖效应（6.89× 尾延迟锐减！）',
            body: '在 SLA 约束（$\\text{TTFT} \\le 2500\\text{ ms},\\; \\text{P99 ITL} \\le 100\\text{ ms}$）下，`budget=512` 将 P99 ITL 从 **372.0 ms 骤降 6.89× 至 54.0 ms**，Goodput 从 **0.61 飙升至 3.32 req/s**！注意 `budget` 并非越小越好或越大越好：过小（`128`）会拉长长 Prompt 完成轮次导致 P50 TTFT 反弹至 311.3 ms；过大（`1024`）则单步突破 100 ms ITL 红线（106.6 ms），Goodput 瞬间跌回 0.62 req/s！生产调优必须扫出这条 Pareto 曲线。',
          },
        },
        {
          id: 'vllm-v1-unified-scheduler',
          heading: 'vLLM V1 统一调度循环与切块的隐性代价',
          paragraphs: [
            '在 **vLLM V1** 的架构重写中，工程师做了一个极其干净的抽象统一：调度器不再区分 `prefill_queue` 和 `decode_queue`，每条请求仅仅由一个整数 `num_computed_tokens` 描述其进度！不管是正在跑第 3 块 Prefill（`num_computed_tokens = 1024 < prompt_len`），还是正在 Decode（`num_computed_tokens >= prompt_len`，每次分配 1 Token），调度输出都只是一张字典 `num_scheduled_tokens: dict[req_id, int]`。这种极简抽象同时让 Chunked Prefill、Prefix Caching 与 Speculative Decoding 无缝共存于同一份代码路径中。',
            '需要警惕一个硬核工程细节：**切块会增加 Attention 阶段的 KV Cache 重复读取量**。把长度为 $L$ 的 Prompt 切成 $k$ 块（每块 $C = L/k$）时，第 $j$ 块做因果注意力必须读取前面全部 $j-1$ 块已写入显存的 KV，累计 KV 读取量从原来的 1 份放大到约 $\\frac{k+1}{2}$ 份！这也是为什么在超长上下文（32K–128K）且 TTFT 极其敏感的场景中，单卡 Chunked Prefill 仍有极限，从而催生了 4.6 节的 **PD 分离架构**。',
          ],
          code: {
            lang: 'python',
            filename: 'vllm_v1_unified_scheduler.py',
            caption: 'vLLM V1 风格统一 Token 预算调度核心循环（仅 20 行统一 Decode 与 Chunked Prefill）',
            content: `def schedule_iteration(running_reqs, waiting_reqs, token_budget: int, max_seqs: int):
    """Unified Token-Budget Scheduler (Sarathi-Serve / vLLM V1 paradigm)."""
    scheduled: dict[str, int] = {}
    budget_left = token_budget

    # 1. 优先服务在途请求：Decode 占 1 token，未完结的 Chunked Prefill 继续推进
    for req in running_reqs:
        if budget_left <= 0:
            break
        remaining_prefill = max(0, req.prompt_len - req.num_computed_tokens)
        want = remaining_prefill if remaining_prefill > 0 else 1
        alloc = min(want, budget_left)
        scheduled[req.req_id] = alloc
        budget_left -= alloc

    # 2. 剩余预算顺手接纳等待队列新请求（Piggybacking 搭便车！）
    while waiting_reqs and budget_left > 0 and len(running_reqs) < max_seqs:
        req = waiting_reqs[0]
        # 若命中 Prefix Cache，req.num_computed_tokens 直接从命中长度起跳！
        remaining_prefill = max(1, req.prompt_len - req.num_computed_tokens)
        alloc = min(remaining_prefill, budget_left)
        scheduled[req.req_id] = alloc
        budget_left -= alloc
        running_reqs.append(waiting_reqs.pop(0))

    return scheduled`,
          },
        },
      ],
      simulator: {
        id: 'batching-scheduler-sim',
        title: 'Static vs Continuous Batching vs Chunked Prefill 实时调度模拟器',
        guidePrompt:
          '点击「播放」或「步进」，同步对比三种调度器在 4K 长请求 + 256 短请求混合流下的 GPU 槽位 Gantt 图：注意中间行（Continuous 非切块）出现的大段橙色 Decode Stall，再将 Chunk Token Budget 从 2048 调低至 512，观察 P99 ITL 如何断崖式下降！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.1 · Continuous Batching 与 Chunked Prefill 调度实战（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_1_batching_and_chunked_prefill.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_1_batching_and_chunked_prefill.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_1_batching_and_chunked_prefill.ipynb',
          filePath: 'labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
          keyHighlights: [
            '真实 `Qwen/Qwen2.5-0.5B` 实测 1024-token Prefill/Decode 倍率 **`29.87×`**，校准 Static / Continuous / Chunked Prefill 离散事件仿真',
            'Chunked Prefill（`budget=512`）将 P99 ITL 卡顿削减 **`6.89×`（`372.0 → 54.0 ms`）**，消除 Static `84,916` 个 Padding Token 并将 Goodput 从 `0.61` 拉升至 **`3.32 req/s`**',
            '包含 5 处 `# ★ 重点` 逐行拆解、GPU 槽位 Gantt 甘特图与 `budget=128..2048` 悬崖 Pareto 曲线',
          ],
          ablationTip:
            '将 `#@param TOKEN_BUDGET` 从 `512` 调大到 `2048`（逼近非切块行为），再对比调小到 `128`，亲眼观察 P99 ITL 突破 `ITL_P99_SLA_MS=100ms` 悬崖与过小切块拖慢 TTFT 的双向权衡！',
          goal: '一键在 Colab L4/A100 跑通三代推理调度器对比，直观绘制长 Prompt 抢占导致的 Generation Stall 与 Token Budget 甜点区间。',
          expectedSignal:
            '输出 3 张高清图表及 13 项 `assert` 全绿，验证 `budget=512` 下 `372.0 → 54.0 ms` P99 ITL 压降与 `3.32 req/s` Goodput 峰值。',
        },
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.6 · 独立引擎实战：Colab 上 vLLM V1 Chunked Prefill 开关消融（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          filePath: 'labs/04_inference_opt/colab_inference_quickstart.py',
          command: 'labs/.venv/bin/python labs/04_inference_opt/colab_inference_quickstart.py --dry-run',
          keyHighlights: [
            '独立隔离 `vllm` 安装守卫（绝不重装 Colab CUDA PyTorch），直接在真机上对比关闭与开启 `--enable-chunked-prefill`（`budget=512`）的真实表现',
            '四路生产消融（`Baseline → APC → Chunked512 → N-gram Spec`）实测/校准吞吐 `1235.1 → 1873.4 tok/s`（**`1.52×`**）、P99 ITL **`51.0 → 19.4 ms`**',
            '内置 Colab L4 (24GB) vs A100 (40/80GB) 并发容量矩阵与可直接复制的 vLLM V1 / SGLang 启动命令',
          ],
          ablationTip:
            '修改 `#@param COLAB_MODEL_ID`（`Qwen2.5-1.5B-Instruct` → `Qwen2.5-7B-Instruct-AWQ`）与 `GPU_TIER_GB`（`24.0 / 40.0 / 80.0`），观察真实引擎开启 Chunked Prefill 后的尾延迟平滑收益。',
          goal: '在隔离的 Colab GPU 引擎环境中用真实 `vllm` 复现 Chunked Prefill + APC 组合消融，完成从仿真原理到生产引擎的闭环验证。',
          expectedSignal:
            '生成四路消融对比柱状图与 7 项 `assert` 全绿（离线无 GPU 环境下自动走透明 Roofline 校验路径，Colab CUDA 下直跑真机 `vllm.LLM`）。',
        },
        {
          tier: 'mac',
          title: '本地 Pytest 回归不变量校验（test_mod4.py · Lab 4.1 用例）',
          filePath: 'labs/04_inference_opt/test_mod4.py',
          command: 'labs/.venv/bin/pytest labs/04_inference_opt/test_mod4.py -k "4_1" -v',
          goal: '保留本地极速回归测试，验证 Chunked Prefill 严格压低 P99 ITL、消除 Padding 浪费并抬升 Goodput。',
          expectedSignal: '所有 Lab 4.1 相关 pytest 断言绿色通过（0 warnings）。',
        },
      ],
      quiz: [
        {
          question:
            'Chunked Prefill 把 256–512 个 Prefill Token 塞进正在运行的 Decode 批次中共同前向传播，为什么单步总延迟几乎不按 Token 数成比例暴涨？',
          options: [
            '因为 Prefill Token 不经过模型的 FFN 层，只经过 Attention 层',
            '因为小 Batch Decode 处于严重 Memory-Bound 状态，权重读取时间远大于计算时间；只要混批总 Token 数未大幅超过临界批大小 $B^*$，Prefill 计算可复用同一次权重读取与闲置 Tensor Core 算力',
            '因为 GPU 在混批时自动把 Prefill 降级为 INT2 计算',
            '因为 Chunked Prefill 会跳过前一半 Transformer 层',
          ],
          answerIndex: 1,
          explanation:
            '这正是 Sarathi-Serve 提出的「Compute Piggybacking（算力搭便车）」：权重搬运成本对 $N_{\\text{dec}}$ 个 Token 还是 $N_{\\text{dec}} + C_{\\text{pref}}$ 个 Token 完全一样，只要合并后的算术强度尚未大幅超越硬件拐点，新增 Prefill 计算几乎隐藏在权重搬运的耗时阴影内。',
        },
        {
          question:
            '在 Lab 4.1 的 `token_budget` 扫描实验中，为什么当 `budget` 调得过小（例如 `128`）时 P50 TTFT 反而从 55.7 ms 恶化到了 311.3 ms？',
          options: [
            '过小的 `budget` 导致每个长 Prompt 被切分成过多细碎小块，不仅需要排队等待更多 Decode 轮次才能吐出首字，还因每块重复读取前序块 KV 放大了 Attention 访存与内核启动开销',
            '因为 `budget=128` 会导致模型产生大量 Padding Token',
            '因为 GPU 硬件不支持小于 256 的矩阵维度',
            '因为过小的 `budget` 会禁用 KV Cache',
          ],
          answerIndex: 0,
          explanation:
            '太小的切块无法吃满单步剩余算力（白白浪费多轮权重读取机会），同时把长 Prompt 拆成 $k$ 块会使 Attention 的历史 KV 重复读取量放大约 $(k+1)/2$ 倍并拉长首字完成所需的步数，因此 `token_budget` 存在清晰的 TTFT vs P99 ITL 最优甜点（通常在 256–1024 之间）。',
        },
        {
          question:
            '对比未切块的 Continuous Batching（vLLM V0，Prefill 优先）与 Chunked Prefill（vLLM V1，budget=512），在高并发混杂 4K RAG 请求时，前者为什么裸吞吐很高但 SLA Goodput 极低？',
          options: [
            '前者无法释放已完成短请求的槽位',
            '前者每次遇到 4K 长 Prompt 时必须原子性地独占 GPU 完成全部 Prefill，导致同卡在途 Decode 请求周期性遭遇 300ms+ 的 P99 ITL 卡顿，从而违背 ITL SLA',
            '前者会丢弃超过 1024 Token 的 Prompt',
            '前者只能以 Batch=1 运行',
          ],
          answerIndex: 1,
          explanation:
            'Continuous Batching 消除了 Padding 浪费，因此平均吞吐已逼近极限；但它未能拆分长 Prefill 的原子执行时间，造成周期性 Generation Stall，使绝大多数在线请求触犯 P99 ITL SLA 而变成无效吞吐。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'vLLM V1 Architecture Release & Sarathi-Serve',
          location: 'vLLM V1 Blog (2025-01) · Unified Chunked Prefill Scheduler',
          note: '详述 vLLM V1 为何彻底统一 Prefill/Decode 调度循环并默认开启 Chunked Prefill。',
          url: 'https://blog.vllm.ai/2025/01/27/v1-alpha-release.html',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra：量化分析与系统设计（李博杰 v1.0）',
          location: '第 8.2 节 · 连续批处理与 Chunked Prefill 时间线定量推导',
          note: '系统推导静态批处理气泡、Prefill 抢占延迟与 Chunk 大小最优选择。',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 3 章 · Continuous Batching 与 Chunked Prefill 工程账本',
          note: '附带 miniinfer 调度器手写实现，可直接对照 Lab 4.1 源码阅读。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'nano-vllm-and-mini-sglang',
          sourceTitle: 'nano-vllm & mini-sglang',
          location: 'Scheduler & Chunked Prefill / Overlap Implementation',
          note: '在 1.2K–5K 行可读 Python 中完整观察生产级调度器如何组织批次元数据。',
          url: 'https://github.com/sgl-project/mini-sglang',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.3: KV Cache 显存管理革命
    // =========================================================================
    {
      id: 'mod4-paged-radix-kv',
      moduleId: 'mod4',
      number: '4.3',
      title: 'KV Cache 显存管理革命：PagedAttention 分页与 SGLang RadixAttention 前缀复用',
      subtitle:
        '将操作系统虚拟内存分页、Copy-on-Write 与前缀树 LRU 缓存搬进 GPU 显存池，并由 FlashInfer 内核彻底释放带宽',
      readingMinutes: 22,
      difficulty: '硬核',
      tags: [
        'PagedAttention',
        'BlockTable & CoW',
        'RadixAttention',
        'Prefix Caching',
        'FlashInfer Cascade',
        'LRU Eviction',
      ],
      summary:
        '当模型权重加载完毕后，剩余显存中能塞下多少并发请求完全由 **KV Cache 管理效率** 决定。本节深入剖析 **vLLM PagedAttention** 如何借鉴 OS 虚拟内存把 60%–99% 的 KV 碎片压至 <4%、通过引用计数实现零拷贝 Fork 与 **Copy-on-Write**；进一步拆解 **SGLang RadixAttention** 基于压缩前缀树的最长前缀匹配（LPM）与叶子节点 LRU 驱逐；最后直达底层 **FlashInfer** 分页与 Cascade Attention 内核如何破解多请求共享前缀的 HBM 重复读取瓶颈！',
      oldVsNew: {
        oldTitle: '旧范式：按 max_seq_len 预分配连续 KV 显存 + 每次请求从零重算 Prefill',
        oldDesc:
          '早期框架（如 FasterTransformer / 早期 HF）为每个请求一次性申请长度为 `max_model_len` 的连续显存块，导致严重的预留浪费、内部/外部碎片（60%–80%+ 显存空置），且多轮对话与相同 System Prompt 每轮都被迫从头重算。',
        newTitle: '现代范式：PagedAttention 物理块池 + RadixAttention 前缀树 + FlashInfer 分层归约',
        newDesc:
          '按固定 `block_size`（如 16 Token）动态按需映射非连续物理块，支持零拷贝 CoW 分支采样；已完成请求的 KV 留在 Radix 树中跨请求零拷贝复用，显存紧张时仅从引用计数为 0 的 LRU 叶子节点优雅回收，并由 FlashInfer Cascade 内核合并读取共享前缀！',
        whyChanged:
          '在 32K–128K 长上下文与多轮 Agent 场景中，KV Cache 动辄占据 50%+ 显存，且 70%–95% 的输入 Token 为重复前缀——管好 KV 显存池就等于直接倍增集群有效容量与首字速度。',
      },
      sections: [
        {
          id: 'kv-fragmentation-anatomy',
          heading: 'KV Cache 显存账本与三类碎片解剖',
          paragraphs: [
            '在自回归推理中，每条请求的最终输出长度 $L_{\\text{out}}$ 在生成结束前是 **未知** 的。以 **Qwen2.5-32B**（$L=64, n_{\\text{kv}}=8, d_h=128$）为例，BF16 下单个 Token 的 KV Cache 占用 $2 \\times 64 \\times 8 \\times 128 \\times 2 = 256\\text{ KB}$（FP8 下为 $128\\text{ KB}$）。如果为了防止中途 OOM 而按 `max_model_len=32768` 为每条请求预留连续显存，单条请求一进来就要霸占高达 **8 GB（BF16）/ 4 GB（FP8）** 显存——哪怕它实际只输出了 128 个 Token 就结束了！',
            'vLLM（SOSP 2023）对传统连续分配器做了经典尸检，将其浪费拆解为三类：**预留碎片（Reserved Waste）**，即留给未来可能生成但尚未用到的槽位；**内部碎片（Internal Fragmentation）**，即按最大可能长度过量分配却从未触及的尾部空间；以及 **外部碎片（External Fragmentation）**，即不同长度请求反复分配释放后留下的大量无法拼合的显存空洞。三者叠加使传统引擎的有效 KV 利用率往往不足 **20%–38%**（在 Lab 4.2 的短序列验证中，静态预留 2048 长度的浪费率更是高达 **99.3%**！）。',
          ],
          formula: {
            latex:
              '\\text{KV}_{\\text{tok}} = 2 \\cdot L \\cdot n_{\\text{kv}} \\cdot d_h \\cdot b_{\\text{kv}}, \\qquad \\text{Internal Waste}_{\\text{paged}} \\le \\frac{B_{\\text{blk}} - 1}{L_{\\text{seq}}} \\;\\;\\Big(\\text{均值 } \\approx \\frac{B_{\\text{blk}}-1}{2\\bar{L}} < 4\\%\\Big)',
            caption:
              '采用固定块大小 $B_{\\text{blk}}=16$ 分页后，外部碎片彻底归零，每条序列最多仅在最后一个未填满块产生不超过 15 个 Token 的内部碎片。',
          },
        },
        {
          id: 'paged-attention-os-vm',
          heading: 'PagedAttention：把操作系统虚拟内存完整搬进 GPU 显存',
          paragraphs: [
            'PagedAttention 的本质是将操作系统几十年前发明的 **虚拟内存分页（Virtual Memory Paging）** 精准映射到 GPU KV Cache 管理中：启动服务时一次性把空闲显存划分成数千个固定尺寸的物理块池 `kv_cache[num_blocks, block_size, n_kv_heads, head_dim]`；逻辑上连续的序列 Token 流被切成每块 $B_{\\text{blk}}$（常取 16）个 Token 的逻辑块，通过轻量的 **块表（`BlockTable[seq_id][logical_idx] -> physical_block_id`）** 映射到显存中任意离散的物理块，**按需逐块申请，零连续性要求，零外部碎片！**',
            '更进一步，像 OS 的 `fork()` 系统调用一样，每个物理块维护一个整数 **引用计数（`ref_cnt`）**。当执行 **Parallel Sampling（Best-of-N）**、**Beam Search** 或 **Tree-of-Thoughts** 时，多条候选分支在共享 Prompt 上 **零拷贝（Zero-Copy）** 指向同一组物理块（`ref_cnt` 递增）；直到某条分支往最后一个共享块写入自己独有的新 Token 且发现 `ref_cnt > 1` 时，分配器才触发 **写时复制（Copy-on-Write, CoW）**——只复制这 1 个物理块（16 Token）并递减旧块引用计数！',
            '关键在于注意力算子必须 **直接按块表原地计算**，绝不能先把离散物理块拷贝拼回连续显存（那样会把带宽省出来的红利全部吃掉）。下面正是 Lab 4.2 中纯 PyTorch 实现并验证过的 **块级 Online-Softmax GQA PagedAttention** 核心代码——无需任何连续拼装，与标准 Dense Attention 最大绝对误差仅 **$5.07 \\times 10^{-7}$**！',
          ],
          code: {
            lang: 'python',
            filename: 'paged_attention_online_softmax.py',
            caption: 'Lab 4.2 实测核心：块级 Online-Softmax PagedAttention（直接遍历 BlockTable，误差 5.07e-7）',
            content: `def paged_attention_decode_seq(
    q: torch.Tensor,          # [n_q_heads, head_dim]
    k_pool: torch.Tensor,     # [num_blocks, block_size, n_kv_heads, head_dim]
    v_pool: torch.Tensor,     # [num_blocks, block_size, n_kv_heads, head_dim]
    block_table: list[int],   # logical_block_idx -> physical_block_id
    seq_len: int,
    block_size: int = 16,
) -> torch.Tensor:
    """Block-wise Online Softmax over non-contiguous physical KV blocks (supports GQA)."""
    n_q, d_h = q.shape
    n_kv = k_pool.shape[2]
    gqa_group = n_q // n_kv
    scale = d_h ** -0.5

    # Online-Softmax 运行态：每 Query Head 维护当前最大 logit m、归一化分母 l、未归一化输出 acc
    m = torch.full((n_q,), float("-inf"), dtype=torch.float32, device=q.device)
    l = torch.zeros((n_q,), dtype=torch.float32, device=q.device)
    acc = torch.zeros((n_q, d_h), dtype=torch.float32, device=q.device)

    for lb_idx, pb_id in enumerate(block_table):
        valid = min(block_size, seq_len - lb_idx * block_size)
        if valid <= 0:
            break
        # 直接按物理块 ID 离散索引，无需 concat 连续缓冲区！
        k_blk = k_pool[pb_id, :valid].repeat_interleave(gqa_group, dim=1)  # [valid, n_q, d_h]
        v_blk = v_pool[pb_id, :valid].repeat_interleave(gqa_group, dim=1)

        scores = torch.einsum("hd,shd->hs", q.float(), k_blk.float()) * scale  # [n_q, valid]
        blk_max = scores.max(dim=-1).values
        m_new = torch.maximum(m, blk_max)
        alpha = torch.exp(m - m_new)
        p_blk = torch.exp(scores - m_new.unsqueeze(-1))

        l = l * alpha + p_blk.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("hs,shd->hd", p_blk, v_blk.float())
        m = m_new

    return (acc / l.unsqueeze(-1)).to(q.dtype)`,
          },
        },
        {
          id: 'radix-attention-sglang',
          heading: 'SGLang RadixAttention：跨请求零拷贝前缀复用与 LRU 叶子驱逐',
          paragraphs: [
            'PagedAttention 解决了单请求内的显存碎片与同请求内的 CoW 共享，但当请求 $A$ 结束后，如果立刻销毁它的全部 KV 块，下一秒到达且携带完全相同 4K System Prompt + 工具说明的请求 $B$ 就不得不从头重算 Prefill！vLLM 的 **Automatic Prefix Caching (APC)** 通过对完整物理块的 Token 链做逐块哈希（Block Hash）实现块对齐复用；而 **SGLang** 提出的 **RadixAttention** 则走得更彻底——用一棵 **压缩基数树（Radix Tree）** 统一管理全部历史 KV 块！',
            'RadixAttention 的核心数据结构优雅得像教科书经典算法：树的每条边存储一段变长 Token 子序列及其对应的物理 KV 块列表。新请求到来时从根节点执行 **最长前缀匹配（Longest-Prefix Match, LPM）**——若只匹配到某条边的中间位置，则执行 **边分裂（Edge Splitting）** 将该边一分为二，前半段直接零拷贝复用（递增物理块引用计数），仅对未命中的短后缀做增量 Prefill！为了防止活跃请求正在使用的前缀被中途误杀，调度器在请求运行期间沿根节点到匹配节点的整条路径加上 **引用锁（`lock_node`）**；请求结束后 `unlock_node`，但其 KV 块 **继续留在树中**。只有当显存池告急时，才按 **LRU（最近最少使用）策略从 `lock_ref == 0` 的叶子节点由下至上级联回收**，确保最受全局高频复用的根节点 System Prompt 稳如磐石！',
            '更有意思的是，SGLang 将 Radix 树与调度排序深度耦合，推出了 **Cache-Aware LPM 调度策略（`--schedule-policy lpm`）**：不再死板按先来先服务（FCFS）排队，而是优先把等待队列中 **前缀命中率最高** 的请求成批调度，大幅压低多租户/多 Agent 并发下的缓存抖动（Thrashing）。在 Lab 4.2 Part B 的实测中，RadixPrefixCache 在多轮共享前缀流下直接跳过了 **56.7% 的 Prefill Token（204/360）**，并在 32 块小显存池打满后精准通过 LRU 回收 7 个叶子块而零破坏活跃请求！',
          ],
          callout: {
            type: 'insight',
            title: '为什么 Radix Tree 的驱逐顺序必须是「叶子优先」而非「任意 LRU 节点」？',
            body: '因为自回归注意力的因果前缀依赖是单向的：子树中任何后缀节点的 KV 值都严格依赖其全部祖先节点！一旦回收了根节点（System Prompt），整棵子树下挂载的几十个多轮对话分支都会瞬间失效；相反，按时间戳从最冷的叶子节点向上逐级剪枝，既保持树结构合法，又把最宝贵的共享公共前缀留到最后一刻。',
          },
        },
        {
          id: 'flashinfer-paged-cascade',
          heading: '底层内核突围：FlashInfer 负载均衡与 Cascade Attention 分层归约',
          paragraphs: [
            '有了 PagedAttention 与 RadixAttention，系统的显存容量和 Prefill 耗时大幅改善，但在高并发 Decode 阶段，底层 GPU Attention 内核仍面临两大隐形杀手：第一是 **SM 负载严重失衡**——同一批次里可能混着一条 32K 长上下文请求与 31 条 128 Token 短请求，如果按传统的「1 个序列分配 1 个 CTA（Thread Block）」映射，31 个 SM 瞬间算完空转，整个 GPU 苦等那 1 条 32K 长序列；第二是 **共享前缀的 HBM 带宽冗余读取**——即使 64 条并发请求在显存里零拷贝共享同一份 8K System Prompt 物理块，朴素 PagedAttention 内核依然会让 64 条请求各自把这 8K KV 从 HBM 重复读取 **64 遍**！',
            '**FlashInfer**（2025–2026 同时驱动 vLLM 与 SGLang 的统一推理内核库）用两项绝技一举根治了这两个痛点：（1）**Plan-Run 两阶段负载均衡调度**，在 CPU 端极速预规划如何把长序列按 KV 维度切分到多个 CTA 并行归约（Split-KV / FlashDecoding），让所有 SM 同时吃满；（2）**Cascade Attention（级联注意力）**，将共享前缀树的每一层共享 KV 单独打包为高算术强度的批量 GEMM 注意力（64 条 Query 合并起来 **只从 HBM 读取 1 遍共享前缀 KV！**），再与各请求独有后缀的 Attention 结果通过精确的 **Log-Sum-Exp（LSE）在线归约公式** 无损合并！',
          ],
          table: {
            headers: [
              'KV Cache 管理与执行范式',
              '显存碎片率',
              '跨请求前缀复用粒度',
              '并行采样 CoW',
              '共享前缀 Decode 读 HBM 次数',
              '代表系统',
            ],
            rows: [
              [
                '静态连续预分配',
                '60%–99%',
                '无（每请求重算）',
                '不支持（全量拷贝）',
                '$B$ 次（且存 $B$ 份）',
                '早期 HF / FasterTransformer',
              ],
              [
                'PagedAttention + APC',
                '< 4%',
                '定长物理块哈希对齐（如 16 Token）',
                '原生物理块引用计数 CoW',
                '存 1 份，朴素核读 $B$ 次',
                'vLLM V0 / V1',
              ],
              [
                'RadixAttention + LPM 调度',
                '< 4%',
                '压缩前缀树动态边分裂 + LRU 叶子驱逐',
                '原生共享子树零拷贝',
                '存 1 份，配 FlashInfer 可降为 1 次',
                'SGLang / `mini-sglang`',
              ],
              [
                'FlashInfer Cascade Attention',
                '< 4%',
                '多层共享前缀树直接映射分层内核',
                '原生支持',
                '共享前缀层仅读 **1 次**（GEMM 化！）',
                'FlashInfer (vLLM / SGLang 后端)',
              ],
            ],
          },
        },
      ],
      simulator: {
        id: 'paged-radix-cache-sim',
        title: 'PagedAttention 块表 & RadixAttention 前缀树双模沙盒',
        guidePrompt:
          '依次点击预设按钮：先注入 2 条共享 System Prompt 的请求，再点击「CoW 并行分叉」观察逻辑块表映射、物理块 RefCnt 递增与分支写入时的 CoW 复制闪烁；最后注入「无共享长文档」打满 24 块显存池，亲眼见证 RadixTree 如何优先从 LRU 叶子节点回收而完整保住共享根节点！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.2 · PagedAttention 分页内核与真实 Qwen2.5 RadixAttention 前缀树（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_2_paged_attention_and_radix_cache.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_2_paged_attention_and_radix_cache.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_2_paged_attention_and_radix_cache.ipynb',
          filePath: 'labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
          keyHighlights: [
            '手写支持 MHA / 4:1 GQA / MQA 的块级 Online-Softmax `paged_attention_forward` 与零拷贝 CoW 分叉，与 Dense SDPA 误差仅 **`2.38e-07`（`< 1e-5`）**',
            '用真实 **`Qwen/Qwen2.5-0.5B` BPE Tokenizer** 编码 10 条多轮 Agent / RAG Prompt 驱动 SGLang `RadixPrefixCache`，直接跳过 **`55.9%`** Prefill Token（关闭时为 `0.0%`）',
            '绘制 44 块物理 HBM 块分配热力图（对比连续预分配碎片）与显存池容量扫描 LRU 淘汰命中率曲线',
          ],
          ablationTip:
            '关闭 `#@param ENABLE_PREFIX_CACHING = False` 观察命中率瞬间清零，再把 `BLOCK_SIZE` 从 `8` 调大到 `32` 或把 `KV_POOL_BLOCKS` 压低至 `36`，直观看见尾块内部碎片增加与 LRU 叶子级联驱逐！',
          goal: '从零运行 `BlockAllocator`、`BlockTable`、CoW、真实分页 Online-Softmax 算子与真实 BPE Token 驱动的 Radix 前缀树，打通 vLLM 与 SGLang 显存管理内核。',
          expectedSignal:
            '输出 2 张多联可视化图（HBM 物理块碎片热力图 + Radix 命中/LRU 扫描图）及 11 项 `assert` 全绿，验证 `2.38e-07` 精度与 `55.9%` 真实前缀复用。',
        },
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.6 · 独立引擎实战：Colab 上 vLLM Automatic Prefix Caching 消融（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          filePath: 'labs/04_inference_opt/colab_inference_quickstart.py',
          command: 'labs/.venv/bin/python labs/04_inference_opt/colab_inference_quickstart.py --dry-run',
          keyHighlights: [
            '在独立 Colab GPU 引擎环境中实测 vLLM 开启/关闭 `--enable-prefix-caching`（APC）在 75% 共享系统提示词下的真实吞吐与首字提速',
            '四路对比基线与 APC + Chunked Prefill 叠加收益（总吞吐 `1235.1 → 1873.4 tok/s`，**`1.52×`**）',
            '附带与 SGLang `--schedule-policy lpm`（RadixAttention）等价对照启动命令',
          ],
          ablationTip:
            '将 `#@param SHARED_PREFIX_RATIO` 从 `0.75` 拉低至 `0.0`（冷前缀）再拉高至 `0.90`（重度多轮 Agent），量化观察前缀复用率对 TTFT 的决定性杠杆作用！',
          goal: '在 Colab L4/A100 真实 vLLM 引擎上验证前缀缓存对多轮共享 System Prompt 的真实加速，并与 NB 4.2 的手写 Radix 树结果相互印证。',
          expectedSignal:
            '高共享前缀比例下开启 APC 后 TTFT 显著压缩、总吞吐稳步跃升，7 项自动化 `assert` 全部通过。',
        },
      ],
      quiz: [
        {
          question:
            '假设 `block_size = 4`，一条长度为 10 个 Token 的 Prompt 占用 3 个物理块（块 0 存 4 个、块 1 存 4 个、块 2 存 2 个）。现在使用 PagedAttention 对其做并行采样分叉成 2 条分支，并各自生成 1 个不同的新 Token，整个过程一共新申请了多少个物理块？触发了几次 CoW 块复制？',
          options: [
            '新申请 3 个物理块，复制全部 3 个块',
            '新申请 1 个物理块，触发 1 次 CoW 复制（仅复制最后一个未满的共享块 2；前两个满块继续零拷贝共享！）',
            '新申请 0 个物理块，两个分支把不同 Token 写在同一物理块里',
            '新申请 2 个物理块，触发 2 次 CoW 复制',
          ],
          answerIndex: 1,
          explanation:
            '分叉瞬间 3 个物理块 `ref_cnt` 全部变为 2，占用 0 新增块；分支 1 写入第 11 个 Token 时发现块 2 的 `ref_cnt == 2 > 1`，触发 1 次 CoW（申请 1 个新物理块并复制块 2 的前 2 个 Token，同时将旧块 2 的 `ref_cnt` 减为 1）；随后分支 2 写入第 11 个 Token 时，旧块 2 的 `ref_cnt` 已降至 1，直接原地追加无需再复制！因此仅新增 1 块、触发 1 次 CoW（与 Lab 4.2 实测完全一致）。',
        },
        {
          question:
            '在 SGLang 的 RadixAttention 中，为何在请求执行期间必须对其命中前缀路径上的所有节点执行 `lock_node`（加引用锁），且显存满时只淘汰 `lock_ref == 0` 的 LRU 叶子节点？',
          options: [
            '为了防止 Python 垃圾回收器误删模型权重',
            '防止正在前向计算的活跃请求所依赖的祖先 KV 块被中途驱逐，同时叶子优先剪枝可保证因果前缀树结构合法并最大化保留高频共享根节点',
            '因为 Radix Tree 只能在根节点插入新边',
            '为了强制把所有请求按 FIFO 顺序串行执行',
          ],
          answerIndex: 1,
          explanation:
            '若未加锁，高并发下刚分配给正在运行请求的 KV 块可能被后续请求触发 LRU 误驱逐导致崩溃；而叶子优先驱逐遵循自回归前缀依赖拓扑，把价值最高的共享 System Prompt 留在树根。',
        },
        {
          question:
            '在 64 条并发请求共享同一段 8K System Prompt 的 Decode 阶段，FlashInfer Cascade Attention 相比普通 PagedAttention 内核最核心的性能增益来自哪里？',
          options: [
            '它把 8K 共享前缀截断为 512 Token 近似计算',
            '它把 64 条请求的共享前缀部分聚合成一次高算术强度的批量计算，使共享前缀 KV 仅需从 HBM 读取 1 遍而非 64 遍，再通过精确的 Online-Softmax LSE 归约与各请求独有后缀合并',
            '它把共享前缀的 KV Cache 卸载到硬盘 NVMe 上',
            '它用全连接层替代了 Softmax',
          ],
          answerIndex: 1,
          explanation:
            '普通 PagedAttention 虽然在显存容量上做到了「存 1 份」，但在 Decode 时每条序列仍独立扫描这 8K KV，HBM 带宽浪费了 64×；Cascade Attention 利用 LSE（Log-Sum-Exp）可结合律把共享层计算 GEMM 化，把共享前缀 HBM 带宽压缩 $B$ 倍且数学 100% 精确！',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'vLLM PagedAttention (SOSP 2023) & SGLang RadixAttention (NeurIPS 2024)',
          location: 'PagedAttention & SGLang Official Technical Blogs',
          note: '现代 LLM 推理显存管理的双壁奠基之作。',
          url: 'https://blog.vllm.ai/2025/01/27/v1-alpha-release.html',
        },
        {
          sourceId: 'flashinfer',
          sourceTitle: 'FlashInfer：现代 LLM 推理统一 GPU 内核库',
          location: 'Paged/Ragged KV, Plan-Run Load Balancing & Cascade Attention',
          note: '深入解析共享前缀分层归约与变长批处理 SM 负载均衡内核。',
          url: 'https://github.com/flashinfer-ai/flashinfer',
        },
        {
          sourceId: 'nano-vllm-and-mini-sglang',
          sourceTitle: 'nano-vllm & mini-sglang',
          location: 'BlockManager (nano-vllm) & RadixCache (mini-sglang)',
          note: '最适合逐行断点调试的开源工业精炼实现。',
          url: 'https://github.com/sgl-project/mini-sglang',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra：量化分析与系统设计（李博杰 v1.0）',
          location: '第 8.3 节 · PagedAttention、Prefix Caching 与 KV 池化',
          note: '从字节级与访问模式拆解 KV 显存碎片与前缀复用收益。',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 3 章 & 第 5 章 miniinfer Paged KV 与前缀缓存',
          note: '提供从零编写分页 KV 管理器与前缀缓存的完整工程演练。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.4: 低比特量化与 Blackwell FP8/FP4 实战
    // =========================================================================
    {
      id: 'mod4-quantization',
      moduleId: 'mod4',
      number: '4.4',
      title: '低比特量化与 Blackwell FP8/FP4 实战：激活异常值、SmoothQuant、AWQ 与细粒度 FP8',
      subtitle:
        '沿着 Roofline 精准选型低比特格式，掌握 0.5% 离群值破解之道与 RTX PRO 6000 原生 FP8/NVFP4 加速',
      readingMinutes: 22,
      difficulty: '硬核',
      tags: [
        'Activation Outliers',
        'SmoothQuant',
        'W4A16 AWQ',
        'OCP FP8 E4M3',
        'DeepSeek Block FP8',
        'Blackwell NVFP4',
      ],
      summary:
        '为什么在 Memory-Bound 的 Decode 阶段，量化能直接带来近乎线性的 TPOT 加速与显存翻倍，而朴素 INT8 却会在 0.5% 的激活异常通道上瞬间崩塌？本节系统打通三大现代量化支柱：**SmoothQuant 数学等价迁移（实测 +13.3 dB SQNR）**、**Group-wise W4A16 & AWQ 显著通道保护（MSE 骤降 5.07×）**，以及 **OCP FP8 E4M3FN、DeepSeek-V3 `1×128`/`128×128` 细粒度分块缩放与 Blackwell（RTX PRO 6000 96GB）原生 FP8/NVFP4 Tensor Core**！',
      oldVsNew: {
        oldTitle: '旧式量化认知：把量化当成「统一压成 INT8 省点显存，顺便忍受掉点」',
        oldDesc:
          '用 CNN 时代的 Per-Tensor INT8 直接套在大模型上，撞上 50× 激活离群值后困惑度崩塌；且不区分 Weight-Only（W4A16）与 Weight+Activation（W8A8 FP8 / W4A4 FP4）在不同 Batch 与硬件上的 Roofline 收益差异。',
        newTitle: '2025–2026 硬件协同量化：SmoothQuant/AWQ 护航 + DeepSeek 块级 FP8 + Blackwell NVFP4',
        newDesc:
          '先看瓶颈再选格式：低并发带宽受限时用 W4A16 AWQ/Marlin 榨干显存带宽；在 Hopper/Blackwell 架构上首选 **硬件原生细粒度 FP8**（1×128/128×128 块缩放，Prefill 算力与 Decode 带宽双翻倍且几乎零掉点），并在 Blackwell SM120/SM100 上进一步解锁 **NVFP4（E2M1 + 1×16 微块缩放）**！',
        whyChanged:
          '单卡 96GB 显存（RTX PRO 6000）无法装下 140GB 的 70B-BF16，但借助原生 FP8 可将 70B 完整装入单卡并留出近 15–20GB KV 池，同时激活翻倍的 FP8 Tensor Core 与减半的 GDDR7 权重搬运！',
      },
      sections: [
        {
          id: 'roofline-quant-taxonomy',
          heading: '第一性原理选型：W4A16（破带宽墙）vs W8A8 FP8 / W4A4 NVFP4（双破算力与带宽墙）',
          paragraphs: [
            '现代推理量化绝不是单一算法，而是严格对齐 GPU Roofline 瓶颈的 **硬件-算法协同选型**。核心分水岭在于「激活值（Activation）是否一起量化」：',
            '第一类是 **仅权重量化（Weight-Only，如 W4A16 AWQ / GPTQ + Marlin 内核）**：权重以 4-bit 紧凑存储于显存中，Decode 前向时在片上寄存器内即时反量化（On-the-fly Dequant）回 FP16 再送入 FP16 Tensor Core 计算。由于小 Batch Decode 完全受限于显存权重读取，W4A16 直接将权重带宽流量压缩约 **3.85×**，换来惊人的单流 TPOT 提速；但一旦进入大 Batch 或长 Prefill（Compute-Bound），由于计算单元仍是 FP16 Tensor Core 且存在额外反量化指令，W4A16 反而可能不如原生 FP8 快！',
            '第二类是 **权重与激活双量化（W8A8 FP8 / W8A8 INT8 / W4A4 NVFP4）**：不仅把权重显存与搬运减半（FP8）或四分（FP4），还能直接喂进 Hopper/Blackwell 专用低精度 Tensor Core，把峰值 TFLOPS 同步拉高 **2×（FP8）甚至 4×（NVFP4）**，从而对 **Compute-Bound 的 Prefill 与 Memory-Bound 的 Decode 实现双向加速**！',
          ],
          table: {
            headers: [
              '量化格式',
              '有效位宽',
              '70B 模型权重体积',
              'Decode 带宽加速',
              'Prefill 算力加速',
              'RTX PRO 6000 (96GB SM120) 适配定位',
            ],
            rows: [
              [
                'BF16（基准）',
                '16.0 bit',
                '$\\approx 141\\text{ GB}$（单卡 OOM）',
                '$1.0\\times$',
                '$1.0\\times$',
                '仅适用于 $\\le 32\\text{B}$ 模型',
              ],
              [
                'W8A8 INT8 + SmoothQuant',
                '8.03 bit',
                '$\\approx 71\\text{ GB}$',
                '$\\approx 2.0\\times$',
                '$\\approx 2.0\\times$',
                'Ampere/旧卡主力；Blackwell 上已被 FP8 全面替代',
              ],
              [
                '**W8A8 FP8 (E4M3 细粒度)**',
                '**8.002 bit**',
                '$\\approx 70.6\\text{ GB}$',
                '$\\approx 2.0\\times$',
                '$\\approx 2.0\\times$（原生）',
                '**单卡 32B/70B/72B 黄金首选**（精度近乎无损）',
              ],
              [
                'W4A16 AWQ (`group=128`)',
                '4.156 bit',
                '$\\approx 36.7\\text{ GB}$',
                '$\\approx 3.5\\text{–}3.8\\times$',
                '$\\approx 1.0\\times$（FP16 算力）',
                '低并发超快单流解码 + 70B 留出 50GB 超大 KV 池',
              ],
              [
                '**Blackwell NVFP4 (E2M1)**',
                '**4.5 bit**（含 $1\\times 16$ FP8 缩放）',
                '$\\approx 39.7\\text{ GB}$',
                '$\\approx 3.5\\times$',
                '**$\\approx 4.0\\times$（原生 FP4 TC）**',
                'Blackwell SM120/SM100 原生绝技，兼得 4-bit 带宽与算力',
              ],
            ],
          },
        },
        {
          id: 'outliers-and-smoothquant',
          heading: '激活异常值（Emergent Outliers）与 SmoothQuant 数学等价迁移',
          paragraphs: [
            '为什么不能把 LLM 的激活张量 $X$ 直接对称量化成 INT8？因为当 Transformer 参数规模突破 ~6.7B 后，隐藏层激活会涌现出一种独特的 **系统性异常值现象（Emergent Outliers）**：极少数固定通道（仅占 0.1%–0.5%）在几乎所有 Token 上的幅值高达其余 99.5% 通道的 **20×–100×**！在均匀 INT8 量化中，整行（Per-Token）共享一个缩放因子 $s_X = \\max(|X|) / 127$，那 0.5% 的尖峰瞬间拉爆了量化步长，导致 99.5% 的正常通道被粗暴截断成极少数离散整数甚至归零，精度断崖式崩塌。',
            '**SmoothQuant** 给出了一个极其优美的线性代数解法：注意到激活 $X$ 极难量化（通道方差悬殊），而权重 $W$ 分布却非常平滑易量化！因此只需在矩阵乘法中间插入一对互逆的对角缩放矩阵 $\\text{diag}(s)^{-1}$ 与 $\\text{diag}(s)$，把激活异常通道的巨大幅值 **等价迁移** 一半到权重对应行中，得到平滑后的 $\\hat{X}$ 与 $\\hat{W}$；推理部署时，$\\text{diag}(s)^{-1}$ 直接融合进前一层的 RMSNorm/LayerNorm 缩放权重中，$\\text{diag}(s)$ 离线预乘进 $W$，**线上零额外计算开销！**',
          ],
          formula: {
            latex:
              'Y = X W = \\underbrace{\\big(X \\cdot \\text{diag}(s)^{-1}\\big)}_{\\hat{X}} \\cdot \\underbrace{\\big(\\text{diag}(s) \\cdot W\\big)}_{\\hat{W}}, \\qquad s_j = \\frac{\\max(|X_j|)^{\\alpha}}{\\max(|W_j|)^{1 - \\alpha}}',
            caption:
              'SmoothQuant 等价难度迁移公式：超参数 $\\alpha \\in [0,1]$（经典模型常取 $0.5$）控制向权重侧迁移的平滑比例。',
          },
          callout: {
            type: 'quant',
            title: 'Lab 4.3 真实测量：+13.3 dB SQNR 飞跃！',
            body: '在 Lab 4.3 构造的 `1024×1024` 含 0.5% 50× 离群通道的真实线性投影实验中：朴素 Per-Token/Per-Channel W8A8 INT8 的信噪比（SQNR）跌至 **25.71 dB**（MSE = $3.953\\times 10^{-2}$）；仅应用 SmoothQuant（$\\alpha=0.5$）后，SQNR 暴涨 **+13.3 dB** 达到 **39.02 dB**，MSE 狂降 **21.4×** 至 $1.849\\times 10^{-3}$，余弦相似度高达 **0.99994**！',
          },
        },
        {
          id: 'w4a16-awq-salience',
          heading: 'Group-wise W4A16 与 AWQ 激活显著性保护机制',
          paragraphs: [
            '把权重压到 4-bit（每权重仅 16 个离散刻度）时，哪怕采用 **分组量化（Group-wise Quantization，`group_size=128`）**——每 128 个连续权重共享一组 FP16 Scale 与 Zero-Point（有效位宽仅 $4 + 20/128 \\approx 4.156\\text{ bit}$），直接四舍五入（RTN）仍会导致严重的模型退化。',
            '**AWQ（Activation-aware Weight Quantization）** 发现了与 SmoothQuant 异曲同工的底层规律：决定输出误差 $\\Delta Y = X \\cdot \\Delta W$ 大小的，并不是权重本身有多大，而是与 **高幅值激活通道相乘的那 1% 显著权重（Salient Weights）**！如果直接把这 1% 权重保持 FP16 会破坏硬件规整访存；AWQ 转而给这些显著通道乘上一个大于 1 的放大因子 $s_j = \\bar{X}_j^{a^*}$ 再量化——在相同的量化网格上，放大 $s_j$ 倍等价于把该通道的相对量化误差直接压缩 $1/s_j$ 倍，推理时同样将 $1/s_j$ 离线融合进前一层归一化中，**零额外比特开销、零混合精度内核复杂度**！在 Lab 4.3 的测试集（Held-out Activations）上，同等 **4.156 bit** 条件下，AWQ（网格搜索最优 $a^*=0.35$）将 SQNR 从 **20.08 dB 拉升至 27.13 dB**，输出 MSE 狂降 **5.07×**（$1.446\\times 10^{-1} \\to 2.851\\times 10^{-2}$）！',
          ],
          code: {
            lang: 'python',
            filename: 'deepseek_block_fp8_quant.py',
            caption: 'Lab 4.3 核心：DeepSeek-V3 风格细粒度 FP8 块缩放（激活 1×128 Tile × 权重 128×128 Block）',
            content: `def deepseek_blockwise_fp8_matmul(
    x: torch.Tensor,         # [M, K] BF16/FP32 activations
    w: torch.Tensor,         # [K, N] BF16/FP32 weights
    block_k: int = 128,
    block_n: int = 128,
) -> torch.Tensor:
    """DeepSeek-V3 / DeepGEMM fine-grained FP8 E4M3FN scaling (1x128 act, 128x128 weight)."""
    M, K = x.shape
    _, N = w.shape
    out = torch.zeros((M, N), dtype=torch.float32, device=x.device)

    for k0 in range(0, K, block_k):
        k1 = min(k0 + block_k, K)
        # 激活按 1x128 细粒度 Tile 动态计算每行独立缩放因子（天然隔离局部离群值！）
        x_tile = x[:, k0:k1]
        x_scale = x_tile.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
        x_fp8 = simulate_fp8_e4m3fn(x_tile / x_scale)

        for n0 in range(0, N, block_n):
            n1 = min(n0 + block_n, N)
            # 权重按 128x128 二维 Block 离线量化，仅增加 ~0.002 bit/param 缩放元数据！
            w_blk = w[k0:k1, n0:n1]
            w_scale = w_blk.abs().amax().clamp(min=1e-12) / 448.0
            w_fp8 = simulate_fp8_e4m3fn(w_blk / w_scale)

            # 在 Tensor Core 中完成 FP8 乘加后，立刻提升至 FP32 累加器乘回双缩放因子
            out[:, n0:n1] += (x_fp8 @ w_fp8) * (x_scale * w_scale)

    return out`,
          },
        },
        {
          id: 'fp8-deepseek-and-blackwell-nvfp4',
          heading: 'OCP FP8 E4M3FN、DeepSeek-V3 细粒度分块缩放与 Blackwell NVFP4',
          paragraphs: [
            '为什么 2025–2026 的工业界几乎一边倒地从 INT8 全面转向 **FP8（OCP E4M3FN）**？秘密藏在浮点数编码的物理几何里：FP8 E4M3FN 拥有 **1 位符号、4 位指数、3 位尾数**（最大表示值 448，无 Inf，全 1 留作 NaN）。相比 INT8 等间距均匀刻度，浮点数的指数位带来了 **对数级非均匀动态范围**——小数值区精度极密、大数值区跨度宽广，天然契合神经网络钟形长尾分布，省去了繁琐的离线校准与 SmoothQuant 调参！',
            '不过粗粒度的 Per-Tensor FP8 面对极端异常通道仍会损失精度。**DeepSeek-V3（以及开源的 `DeepGEMM`）** 确立了现代 FP8 黄金标准：对激活执行 **`1×128` 逐 Token 细粒度 Tile 缩放**，对权重执行 **`128×128` 二维块缩放**，每完成一个 $K=128$ 步长内积就提升到 **FP32 高精度累加器** 乘回缩放因子（避免 Hopper Tensor Core 内部低位宽累加截断）。在 Lab 4.3 的位级 E4M3FN 模拟中，这种细粒度块缩放仅带来 **0.002 bit/param** 的存储开销（8.002 eff bits），就将 SQNR 相比 Per-Tensor FP8 提升了 **+2.6 dB（28.60 → 31.20 dB）**，MSE 几乎砍半！',
            '而在 **NVIDIA Blackwell 架构（含个人 RTX PRO 6000 96GB SM120 与数据中心 B200 SM100）** 上，硬件原生迈入了 **4-bit 浮点时代——NVFP4**！NVFP4 采用 **E2M1**（1 符号、2 指数、1 尾数，值域 $\\{\\pm 0, 0.5, 1, 1.5, 2, 3, 4, 6\\}$）并配以极细粒度的 **`1×16` 微块 FP8（E4M3）缩放因子**（相比 OCP MXFP4 的 `1×32` 2 的幂次 E8M0 缩放，NVFP4 组更小且缩放精度更高），通过二级缩放（FP32 Tensor Scale + FP8 1×16 Micro-Block Scale）在硬件 Tensor Core 内直接完成 W4A4 4× 吞吐加速！与此同时，别忘了给 KV Cache 也开启 `--kv-cache-dtype fp8`：在 RTX PRO 6000 96GB 单卡运行 70B/72B-FP8 时，FP8 KV Cache 可将剩余 12–14 GB KV 显存池的并发上下文容量 **直接翻倍**！',
          ],
          table: {
            headers: [
              'Lab 4.3 实测量化算法（含 0.5% 50× 离群通道）',
              'SQNR (dB)',
              '输出 MSE',
              '余弦相似度',
              '有效位宽',
              '相对 FP16 压缩比',
            ],
            rows: [
              ['W8A8 INT8 Naive (per-tok/per-ch)', '25.71 dB', '$3.953 \\times 10^{-2}$', '0.99866', '8.031 bit', '$1.99\\times$'],
              ['**W8A8 INT8 + SmoothQuant ($\\alpha=0.5$)**', '**39.02 dB (+13.3)**', '**$1.849 \\times 10^{-3}$**', '**0.99994**', '8.031 bit', '$1.99\\times$'],
              ['W4A16 RTN (`group_size=128`)', '20.08 dB', '$1.446 \\times 10^{-1}$', '0.99516', '4.156 bit', '$3.85\\times$'],
              ['**W4A16 AWQ (`group_size=128`, $a^*=0.35$)**', '**27.13 dB (+7.05)**', '**$2.851 \\times 10^{-2}$ (↓5.07×)**', '0.99903', '4.156 bit', '$3.85\\times$'],
              ['FP8 E4M3FN Per-Tensor', '28.60 dB', '$2.033 \\times 10^{-2}$', '0.99931', '8.000 bit', '$2.00\\times$'],
              ['**FP8 E4M3FN DeepSeek-V3 (`1×128`/`128×128`)**', '**31.20 dB (+2.6)**', '**$1.118 \\times 10^{-2}$**', '**0.99962**', '8.002 bit', '$2.00\\times$'],
            ],
          },
        },
      ],
      simulator: {
        id: 'quantization-lab-sim',
        title: 'LLM 量化实验室（FP8 / SmoothQuant / W4A16 AWQ / Blackwell NVFP4）',
        guidePrompt:
          '打开「激活离群值通道」开关，先观察 Naive W8A8 INT8 误差热力图瞬间爆红；再拖动 SmoothQuant 迁移因子 α 从 0 滑到 0.5，观察通道幅值分布图里 X 的尖峰平滑迁移到 W、SQNR 飙升；最后切换目标卡为 RTX PRO 6000 96GB Blackwell + 70B 模型，对比 BF16 (OOM) vs FP8 / NVFP4 (Fit)！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.3 · 真实 Qwen2.5 激活离群值捕获：SmoothQuant / W4A16 AWQ / 块级 FP8（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb',
          filePath: 'labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py',
          keyHighlights: [
            'Forward Hook 自动扫遍真实 **`Qwen/Qwen2.5-0.5B`** 全 24 层，实测捕获 `model.layers[2].mlp.down_proj` 高达 **`3,720.6×`** 的真实 Massive Outliers（对比高斯玩具仅 `1.60×`！）',
            '真实 Held-out 测试集实测：**W8A8 SmoothQuant** `+9.80 dB`（`33.38 → 43.18 dB`），**W4A16 AWQ** 暴降 **`259.52×` MSE**（`19.73 → 43.87 dB`），**DeepSeek-V3 `1×128 / 128×128` 块级 FP8** `+9.79 dB`（`35.60 → 45.40 dB`, `Cos=0.99999`）',
            '内嵌 3 张高清多联图（迁移前后通道尖峰对比、6 算法 SQNR/CosSim 柱图、Decode 带宽实测 `2.33×` FP16 提速 + RTX PRO 6000 显存适配矩阵）',
          ],
          ablationTip:
            '关闭 `#@param ENABLE_SMOOTHQUANT = False` 与 `ENABLE_AWQ_SALIENCE = False`，或滑动 `SMOOTH_ALPHA`（`0.0 → 1.0`）并改变 `W4_GROUP_SIZE`（`32 / 64 / 128 / 256`）；在 Colab A100 上还可把 `MODEL_ID` 一键升级至 `Qwen/Qwen2.5-7B`！',
          goal: '告别玩具正态分布，在真实预训练 Transformer 权重与激活上亲眼见证 3,721× 离群值如何击穿朴素量化，以及 SmoothQuant、AWQ 与 DeepSeek 块级 FP8 如何力挽狂澜。',
          expectedSignal:
            '输出 3 张高清图表与 7 项 `assert` 全绿（验证真实离群比、SmoothQuant/AWQ/块级 FP8 严格胜出及解码流式带宽满足物理上限）。',
        },
        {
          tier: 'gpu96',
          runtimeTier: 'rtx_pro_6000',
          title: 'NB 4.7 · RTX PRO 6000 (96GB Blackwell) 72B-FP8 / NVFP4 显存账本与部署手册',
          notebookPath: 'labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb',
          filePath: 'labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-72b-fp8',
          keyHighlights: [
            '单卡 96GB 并发热力图对比 `Qwen2.5-72B-FP8`（`12.1 GB` 空闲 KV / `~19` 条 4K 序列，在 **80GB A100/H100 上直接 OOM！**）与 **`Llama-3.3-70B-NVFP4`（`~72` 条 4K 序列！）**',
            '对比开启 `--kv-cache-dtype fp8`（1 Byte）与 `bf16`（2 Bytes）对 70B/72B 单卡并发上限的 2× 翻倍效应',
            '一键生成面向 Blackwell SM120 的 vLLM V1 & SGLang FP8 完整启动命令并支持并发 SSE 压测绘 CDF 图',
          ],
          ablationTip:
            '在 `#@param MODEL_PRESET` 中切换 `qwen2.5-72b-fp8` vs `llama-3.3-70b-nvfp4`，并把 `KV_CACHE_DTYPE` 从 `fp8 (1 byte)` 切回 `bf16 (2 bytes)`，实时观察 96GB 单卡并发容量腰斩与 80GB 红线对比！',
          goal: '在 96GB Blackwell 专属工作簿中核算 32B/70B/72B 在 BF16 / FP8 / NVFP4 与 FP8 KV 下的真实显存与并发边界，并导出可直接运行的单卡旗舰服务命令。',
          expectedSignal:
            '绘制 96GB 并发容量热力图与 TTFT/ITL CDF 曲线（9 项 `assert` 全绿），验证 72B-FP8 单卡稳定落地。',
          hardwareNote:
            'RTX PRO 6000 专属原因：Colab 40GB/80GB 无法单卡装下 72B-FP8 + 高并发 KV Cache，且缺乏 Blackwell SM120 原生 NVFP4 硬件单元。',
        },
      ],
      quiz: [
        {
          question:
            'SmoothQuant 通过变换 $Y = (X \\cdot \\text{diag}(s)^{-1})(\\text{diag}(s) \\cdot W)$ 将激活异常通道的量化难度迁移到权重侧，为什么它在真实推理引擎中几乎不引入额外的在线计算延迟？',
          options: [
            '因为对角矩阵乘法会被硬件自动跳过',
            '因为 $\\text{diag}(s)^{-1}$ 可离线融合进前一层 RMSNorm/LayerNorm 的缩放参数 $\\gamma$ 中，$\\text{diag}(s)$ 可离线预乘进权重 $W$，推理前向零额外算子',
            '因为 SmoothQuant 仅在模型训练时使用',
            '因为 $\\text{diag}(s)$ 的所有对角元素都等于 1',
          ],
          answerIndex: 1,
          explanation:
            '相邻线性算子的对角缩放具备完美融合性（Scale Fusion）：$\\text{RMSNorm}(x) \\odot (\\gamma / s)$ 与 $(s \\cdot W)$ 都在加载权重阶段一次性预处理完成，线上执行的是完全标准的 W8A8 矩阵乘！',
        },
        {
          question:
            '对比 W4A16 AWQ 与原生 W8A8 FP8 在 RTX PRO 6000（Blackwell SM120）上的 Roofline 表现，以下哪项判断最精准？',
          options: [
            'W4A16 在超长 Prefill（Compute-Bound）下的计算速度是 FP8 的 2 倍',
            '小 Batch（Memory-Bound）Decode 时 W4A16 权重读取量仅为 FP8 的约一半，单流解码更快；但在大 Batch 或长 Prefill（Compute-Bound）下，W4A16 需反量化回 FP16 算力执行，反而不如直接激活 2× 算力原生 FP8 Tensor Core 的 W8A8 FP8',
            'W4A16 无法减少显存占用，只能加速 Prefill',
            'W8A8 FP8 无法在 Blackwell 显卡上运行',
          ],
          answerIndex: 1,
          explanation:
            '记住 Roofline 铁律：W4A16 压的是显存字节（加速 Memory-Bound），计算仍走 FP16 单元；W8A8 FP8（及 Blackwell NVFP4）则同时压显存字节并开启高倍率低精度 Tensor Core（加速 Compute-Bound + Memory-Bound）。',
        },
        {
          question:
            'DeepSeek-V3 在 FP8 混合精度框架中选择对激活做 `1×128` 块缩放、对权重做 `128×128` 块缩放（而非全局 Per-Tensor 缩放），最核心的原因是什么？',
          options: [
            'Per-Tensor FP8 在 GPU 上无法编译通过',
            '细粒度分块缩放把偶发的大幅值激活或权重局限在单个 128 维小块内，避免单点离群值污染整个张量的动态范围，同时仅带来约 0.002 bit/param 的极微弱元数据开销',
            '为了让模型总显存占用翻倍',
            '为了用 INT4 替代 FP8',
          ],
          answerIndex: 1,
          explanation:
            '单点异常值若共享全局 Scale 会让全张量精度掉点；以 128 维为单位分块缩放（并配合每 128 步提升至 FP32 累加）既在数学上大幅提升 SQNR（Lab 4.3 实测 +2.6 dB），又完美对齐 Hopper/Blackwell WGMMA/Tensor Core 硬件分块尺寸！',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek-V3 Technical Report & DeepGEMM',
          location: 'Section 3.3 · Fine-Grained FP8 Mixed Precision & DeepGEMM Source',
          note: '现代工业界细粒度 1×128 / 128×128 块缩放 FP8 与 FP32 累加的权威标杆。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra：量化分析与系统设计（李博杰 v1.0）',
          location: '第 8.4 节 · 量化原理、FP8/FP4 位级表示与 Blackwell 硬件实战',
          note: '系统梳理 SmoothQuant、AWQ、OCP FP8 与 Blackwell NVFP4/MXFP4 工程账本。',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 3 章 · 浮点数位级查看器与低比特量化工程实战',
          note: '直击 E4M3/E5M2/E2M1 位级精度特性与量化部署选型。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'flashinfer',
          sourceTitle: 'FlashInfer：FP8 KV Cache & Blackwell NVFP4 / MXFP4 Kernels',
          location: 'Quantized Attention & Blackwell SM100/SM120 FP4 Linear/MoE',
          note: '生产级 FP8 KV Cache 与 Blackwell NVFP4 内核集成路径。',
          url: 'https://github.com/flashinfer-ai/flashinfer',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering（Chris Fregly）',
          location: 'Ch 16–18 · Low-Precision Serving Optimization on Blackwell',
          note: '实战讲解 FP8/FP4 在 vLLM 与 TensorRT-LLM/SGLang 中的真实 Profiling 调优。',
          url: 'https://aispe.notlate.cn/',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.5: 突破内存墙的解码加速（Speculative Decoding / EAGLE / MTP）
    // =========================================================================
    {
      id: 'mod4-speculative-mtp',
      moduleId: 'mod4',
      number: '4.5',
      title: '突破内存墙的解码加速：无损投机解码（Speculative Decoding）、EAGLE 与 DeepSeek MTP',
      subtitle:
        '完整推导 Leviathan/Chen 无损拒绝采样定理，用一次并行验证换取 2×–4× 解码跃升并吃透 EAGLE-3 与 DeepSeek-V3 MTP',
      readingMinutes: 20,
      difficulty: '硬核',
      tags: [
        'Speculative Decoding',
        'Rejection Sampling Proof',
        'EAGLE-3',
        'DeepSeek MTP',
        'Tree Verification',
        'Memory Wall',
      ],
      summary:
        '自回归语言模型每步真的只能吐出 1 个 Token 吗？本节先从 Roofline 揭示为何「并行验证 $K+1$ 个 Token 的成本几乎等于验证 1 个 Token」，随后给出 **Leviathan / Chen 无损拒绝采样的完整数学证明**（附 Lab 4.4 卡方检验 $p=0.49/0.96$ 实证）、推导含草稿开销比 $c$ 的 **期望加速比解析公式**，并全景追踪架构演进：**独立 Draft 模型 → Medusa/EAGLE-3 特征级草稿头 → DeepSeek-V3 原生 Multi-Token Prediction (MTP)**！',
      oldVsNew: {
        oldTitle: '传统自回归铁律：解码天生严格串行，想提速只能换更小模型牺牲质量',
        oldDesc:
          '认为生成 $T$ 个 Token 必然触发 $T$ 次大模型完整权重搬运，低并发下 70B 模型卡死在 20–25 tok/s 无计可施，或被迫使用有损蒸馏/剪枝牺牲输出质量。',
        newTitle: '现代范式：廉价草稿（EAGLE-3 / DeepSeek MTP）+ 大模型单次并行无损验证',
        newDesc:
          '利用小 Batch Decode 期间大量闲置的 Tensor Core 算力，先由极轻量草稿头提出 $K$ 个候选 Token，大模型 **读一次权重** 并行验证全部 $K+1$ 个位置，并以精确拒绝采样在数学上 **100% 保持目标模型原始输出分布**！',
        whyChanged:
          '在代码补全、长 CoT 数学推理与 RAG 摘要中，大量语法与推理衔接词具备极高局部可预测性（接受率 $\\alpha = 0.75\\text{–}0.92$），投机解码等价于「用免费的富余算力换昂贵的 HBM 带宽次数」！',
      },
      sections: [
        {
          id: 'roofline-free-verification',
          heading: '第一性原理直觉：为什么并行验证 K 个 Token 几乎「免费」？',
          paragraphs: [
            '回顾 4.1 节的 Roofline 账本：在 RTX PRO 6000（$1.8\\text{ TB/s},\\; 1000\\text{ TFLOPS FP8}$）上单请求运行 70B-FP8 模型时，常规 Decode 每步处理 1 个 Token，算术强度仅 $I \\approx 2\\text{ FLOPs/Byte}$，距离 $556\\text{ FLOPs/Byte}$ 的算力拐点差了两个数量级！',
            '现在假设我们手里已经有了接下来 $K=5$ 个位置的「猜测 Token」$x_1, \\dots, x_5$，把当前末尾 Token 连同这 5 个猜测拼成长度为 $K+1=6$ 的微型序列一次性喂给 70B 目标模型（附带标准因果掩码）。奇迹发生了：这 6 个位置的矩阵乘法合并为一次批量 GEMM，**权重依然只需从显存搬运 1 遍**（耗时仍约 39 ms），算术强度从 2 升至 12——依然远低于 556，因此 **验证 6 个 Token 的实测墙上耗时几乎与生成 1 个 Token 完全相同！**只要这 5 个猜测里平均能蒙对 3 个，我们就凭空赚到了 **4× 的无损解码提速**！',
          ],
          callout: {
            type: 'warning',
            title: '高并发大 Batch 下的「投机解码反转陷阱」',
            body: '投机解码绝不是无条件永远加速的银弹！其本质是「拿闲置 FLOPs 换显存读取次数」。当在线并发批大小 $B$ 扩大到 $B \\cdot (K+1) > B^*$ 时，系统已经进入 **Compute-Bound（算力吃满）**，此时额外验证被拒绝的猜测 Token 会直接白白挤占有效计算吞吐、拉长整批延迟！因此生产引擎（如 vLLM V1 / SGLang）在高并发时必须动态缩小 $K$ 甚至自动关闭投机解码。',
          },
        },
        {
          id: 'lossless-rejection-proof',
          heading: '严格无损的数学证明：Leviathan / Chen 拒绝采样定理',
          paragraphs: [
            '许多初学者第一次听说投机解码时最大的疑虑是：「小草稿模型先猜、大模型再审，就算贪婪解码（`temperature=0`）能保证一致，在随机采样（`temperature>0`）时难道不会悄悄改变输出分布吗？」答案是：**完全不会！** Leviathan 等人（ICML 2023）与 Chen 等人（DeepMind 2023）给出的修正拒绝采样算法可严格证明最终边际分布与目标模型 $p(x)$ **一比特不差地完全一致**。',
            '考虑单个待验证位置：草稿模型按概率分布 $q(x)$ 采样出候选 Token $x$；目标模型并行算出该位置的真实概率分布 $p(x)$。校验规则分两步：（1）以接受概率 $A(x) = \\min\\!\\left(1,\\; \\frac{p(x)}{q(x)}\\right)$ 决定是否接受 $x$（若 $p(x) \\ge q(x)$ 则 100% 接受；若草稿高估了它，则按比例概率拒绝）；记整体接受率为 $\\beta = \\sum_{x\'} q(x\') \\min(1, p(x\')/q(x\')) = \\sum_{x\'} \\min(p(x\'), q(x\'))$。（2）一旦拒绝（总拒绝概率为 $1 - \\beta$），**绝不能简单直接从 $p(x)$ 重采样**（那会重复抬高已被接受过的 Token 概率！），而必须从 **残差分布** $p\'(x) = \\frac{\\max(0,\\; p(x) - q(x))}{\\sum_{x\'} \\max(0,\\; p(x\') - q(x\'))}$ 中采样一个修正 Token 并立即终止本轮后续猜测。',
            '注意到归一化分母恰等于 $\\sum_{x\'} \\max(0, p(x\') - q(x\')) = \\sum_{x\'} \\big[p(x\') - \\min(p(x\'), q(x\'))\\big] = 1 - \\beta$！将接受路径与拒绝修正路径的概率相加，$(1 - \\beta)$ 奇迹般地精确约分消去，推导出严格恒等式：',
          ],
          formula: {
            latex:
              'P(\\text{out}=x) = q(x)\\min\\!\\left(1, \\frac{p(x)}{q(x)}\\right) + (1 - \\beta)\\cdot\\frac{\\max(0,\\; p(x) - q(x))}{1 - \\beta} = \\min(p(x), q(x)) + \\max(0,\\; p(x) - q(x)) \\equiv p(x)',
            caption:
              '无损投机采样恒等式：对于词汇表中的任意 Token $x$，无论 $q$ 与 $p$ 相差多远，最终输出分布精确等于 $p(x)$！若全部 $K$ 个草稿均被接受，还可从目标模型已顺带算出的第 $K+1$ 个分布 $p_{K+1}$ 中免费采样 1 个 Bonus Token。',
          },
          code: {
            lang: 'python',
            filename: 'lossless_speculative_verify.py',
            caption: 'Lab 4.4 实测核心：严格无损拒绝采样 + Bonus Token 验证（卡方检验 p=0.49 / 0.96 通过！）',
            content: `def speculative_verify_step(
    draft_tokens: list[int],
    q_probs: list[torch.Tensor],   # K 个位置的草稿分布 q_i(·)
    p_probs: list[torch.Tensor],   # 目标模型 1 次前向并行算出的 K+1 个分布 p_1..p_{K+1}
) -> list[int]:
    """Exact Leviathan/Chen lossless speculative verification returning 1..(K+1) exact tokens."""
    accepted: list[int] = []
    for i, tok in enumerate(draft_tokens):
        p_i, q_i = p_probs[i], q_probs[i]
        # 接受概率 min(1, p(x) / q(x))
        accept_prob = min(1.0, float(p_i[tok]) / max(float(q_i[tok]), 1e-12))
        if random.random() < accept_prob:
            accepted.append(tok)
        else:
            # 拒绝：从精确残差分布 norm(max(0, p - q)) 采样 1 个修正 Token 并立即返回
            residual = torch.clamp(p_i - q_i, min=0.0)
            residual = residual / residual.sum()
            corrected_tok = int(torch.multinomial(residual, num_samples=1).item())
            accepted.append(corrected_tok)
            return accepted

    # 全部 K 个草稿均获接受：免费收获第 K+1 个 Bonus Token！
    bonus_tok = int(torch.multinomial(p_probs[-1], num_samples=1).item())
    accepted.append(bonus_tok)
    return accepted`,
          },
        },
        {
          id: 'speedup-model-and-optimal-k',
          heading: '期望产出、端到端加速比解析公式与最优前瞻步数 K*',
          paragraphs: [
            '设每个草稿 Token 被目标模型独立接受的平均概率为 $\\alpha = \\mathbb{E}[\\beta]$。在一轮包含 $K$ 个草稿的验证周期中，产出恰好为 $n \\in \\{1, \\dots, K\\}$ 个 Token（前 $n-1$ 个接受、第 $n$ 个被拒绝后修正产出）的概率为 $\\alpha^{n-1}(1-\\alpha)$，全接受产出 $K+1$ 个 Token（含 Bonus）的概率为 $\\alpha^K$。对截断几何级数求和即得单次目标验证的 **期望产出 Token 数**；再记单步草稿耗时与目标验证耗时之比为 $c = T_{\\text{draft}} / T_{\\text{target}}$，单轮总墙上时间为 $(K\\cdot c + 1) T_{\\text{target}}$，从而得出经典的 **投机解码期望加速比公式**：',
          ],
          formula: {
            latex:
              '\\mathbb{E}[\\text{Tokens}] = \\frac{1 - \\alpha^{K+1}}{1 - \\alpha}, \\qquad S(K, \\alpha, c) = \\frac{\\mathbb{E}[\\text{Tokens}]}{K \\cdot c + 1} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(K \\cdot c + 1)}',
            caption:
              '加速比分子随 $K$ 呈指数饱和（上限 $1/(1-\\alpha)$），分母随 $K \\cdot c$ 线性增长——因此必然存在唯一的有限最优前瞻步数 $K^*$，且降低草稿耗时比 $c$ 对高 $K$ 收益具有决定性放大作用！',
          },
          table: {
            headers: [
              '平均接受率 $\\alpha$',
              '前瞻步数 $K$',
              'Lab 4.4 实测产出 / 理论 $\\mathbb{E}[\\text{Tok}]$',
              '生成 400 Tok 目标调用次数',
              '独立草稿模型加速比 ($c=0.12$)',
              'DeepSeek MTP 加速比 ($c=0.02$)',
            ],
            rows: [
              ['0.408（低可预测）', '2', '1.65 / 1.57', '242 / 400', '$1.27\\times$', '$1.51\\times$'],
              ['0.408（低可预测）', '5', '1.76 / 1.68', '227 / 400', '$1.05\\times$（$K$ 过大反降！）', '$1.53\\times$'],
              ['0.650（常规对话）', '2', '2.02 / 2.07', '198 / 400', '$1.67\\times$', '$1.99\\times$'],
              ['0.650（常规对话）', '5', '2.74 / 2.64', '146 / 400', '$1.65\\times$', '**$2.40\\times$**'],
              ['0.850（代码 / 推理）', '2', '2.65 / 2.57', '151 / 400', '$2.07\\times$', '$2.47\\times$'],
              ['0.850（代码 / 推理）', '5', '4.08 / 4.15', '98 / 400（↓4.1×）', '$2.60\\times$', '**$3.77\\times$**'],
              ['0.950（编辑 / 模板）', '5', '5.06 / 5.30', '**79 / 400（↓5.1×）**', '$3.31\\times$', '**$4.82\\times$**'],
            ],
          },
          callout: {
            type: 'quant',
            title: 'Lab 4.4 卡方统计检验 + 为什么把 c 从 0.12 压到 0.02 如此致命？',
            body: 'Lab 4.4 对 1-Token 边缘分布（$N=15{,}000, \\alpha=0.626$）测得 $\\text{TVD}=0.0094, \\chi^2=8.44, p=0.4904$，对 2-Token 联合序列分布（$N=7{,}500$）测得 $p=0.9616$，统计学上 100% 验证无损！同时对比上表最后两列：在 $\\alpha=0.85, K=5$ 时，把草稿开销比 $c$ 从独立小模型的 $0.12$ 压低到 MTP 的 $0.02$，端到端加速比直接从 **2.60× 飙升至 3.77×**！这正是 2024–2026 整个投机解码领域演进的唯一主线——**死磕更高的 $\\alpha$ 与极致的低 $c$！**',
          },
        },
        {
          id: 'draft-to-eagle3-and-mtp',
          heading: '架构演进全景：独立 Draft → Medusa / EAGLE-3 特征草稿 → DeepSeek-V3 MTP',
          paragraphs: [
            '第一代投机解码部署一个独立的同家族小模型（如用 7B 为 70B 起草）面临四重工程噩梦：需要额外管理独立 KV Cache 与显存、要求词表完全对齐、草稿延迟比 $c \\approx 0.10\\text{–}0.15$ 偏高，且小模型缺乏大模型的深层语义表征，复杂推理下接受率 $\\alpha$ 迅速下滑。',
            '为了把 $c$ 压缩到 0.02–0.05 同时大幅抬高 $\\alpha$，2024–2026 工业界先后演化出三条旗舰技术路线：**（1）Medusa 与树状验证（Tree Attention）**，在主模型顶层挂接多组轻量 MLP 头并行预测未来多步，并用树形注意力掩码在一次 Target 前向中同时验证多条草稿候选路径（缺点是各头独立预测、忽略未来 Token 之间的条件依赖）；**（2）EAGLE / EAGLE-3（2025 SGLang/vLLM 生产王者）**，改用仅 1 层轻量自回归 Decoder 头，直接以 **目标模型多层隐藏特征（Multi-layer Hidden Features）** 与候选 Token 嵌入融合作为输入，既保留了深层语义使 $\\alpha$ 跃升，又结合动态草稿树在生产中实测跑出 **2.4×–3.0× 真实端到端加速**；**（3）DeepSeek-V3 原生 Multi-Token Prediction（MTP）**，直接把轻量串联 MTP 模块（共享主模型 Embedding 与 LM Head，每步仅增加 1 次 RMSNorm + 线性拼接投影 + 1 层轻量 Transformer Block）内化进千亿模型 **预训练目标** 中！训练阶段白赚更密监督信号提升模型智商，推理阶段直接原生开启投机解码——$c \\approx 0.02$，第一步接受率高达 **85%–90%**，彻底免去外部配对草稿模型的部署烦恼！',
          ],
          table: {
            headers: [
              '投机解码范式',
              '典型耗时比 $c$',
              '需额外训练/配对？',
              'Tree 验证支持',
              '核心优劣与 2025–2026 工业定位',
            ],
            rows: [
              [
                'N-gram / Prompt Lookup',
                '$\\approx 0.002$（CPU 查表）',
                '零训练，开箱即用',
                '否',
                'RAG 摘要、代码编辑与文档改写零成本白嫖 1.5×–2.5×，创意写作收益低',
              ],
              [
                '独立小 Draft 模型',
                '$0.10\\text{–}0.18$',
                '需同词表小模型',
                '可选',
                '显存与 KV 管理复杂，生产部署正被 EAGLE-3 / MTP 逐步取代',
              ],
              [
                'Medusa 多头并行',
                '$0.02\\text{–}0.04$',
                '需冻结主干微调 MLP 头',
                '是',
                '头间独立导致长前瞻接受率衰减快，已演化为特征级 EAGLE 系列',
              ],
              [
                '**EAGLE-3（特征级轻量头）**',
                '$0.03\\text{–}0.05$',
                '轻量训练 1 层草稿头',
                '**动态树状验证**',
                '**vLLM / SGLang 第三方模型首选 SOTA**（Llama/Qwen 实测 ~2.4×–3.0×）',
              ],
              [
                '**DeepSeek-V3 原生 MTP**',
                '**$\\approx 0.02$**',
                '**预训练原生自带**',
                '支持串联/树化',
                '**2025–2026 训推一体典范**：预训练提分 + 推理开箱高接受率（~85%–90%）',
              ],
            ],
          },
        },
      ],
      simulator: {
        id: 'speculative-decoding-sim',
        title: 'Speculative Decoding & DeepSeek MTP 逐 Token 步进验证器',
        guidePrompt:
          '先保持默认 α=0.80, K=4，反复点击「步进」观察草稿起草 → 目标单次并行验证 → 首次拒绝处触发残差修正（或全接受收获绿色 +1 Bonus Token）的完整动画；再在下方加速比曲线中对比独立草稿（c=0.12）与 DeepSeek MTP（c=0.02）的最优 K* 漂移与加速比峰值差距！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.4 · 无损投机解码、卡方统计证明与真实 Qwen2.5 + MTP 验证（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_4_speculative_decoding_and_mtp.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_4_speculative_decoding_and_mtp.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_4_speculative_decoding_and_mtp.ipynb',
          filePath: 'labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
          command: 'labs/.venv/bin/python labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py',
          keyHighlights: [
            '精确 Leviathan/Chen 拒绝采样与残差重采样通过 Pearson $\\chi^2$ 无损检验：1-token（`N=12,000, TVD=0.0096, p=0.7689`）与 2-token 联合分布（`N=6,000, TVD=0.0213, p=0.8754`）',
            '真实 **`Qwen/Qwen2.5-0.5B`** 并行 `K+1` 校验在 6 次目标调用中生成 16 个精确 Token（**`2.67 tok/verify`**），Colab GPU 支持升级 `0.5B → 1.5B/7B` 真实配对',
            '绘制 $S(K, \\alpha, c)$ 加速曲面对比 **DeepSeek-V3 MTP（`c=0.02`, `3.35×`）** vs 独立 Draft（`c=0.12`, `2.31×`）在 $\\alpha=0.8, K=5$ 的收益差距',
          ],
          ablationTip:
            '把 `#@param DRAFT_ACCEPTANCE_ALPHA` 降到 `0.40` 且拉高 `COST_RATIO_C` 至 `0.24`、拖动 `LOOKAHEAD_K`（`1 → 8`），亲眼在加速曲面上看到加速比跌破 `1.0×` 的「负优化反转区」！',
          goal: '从零验证无损拒绝采样的数学与统计等价性，在真实 `Qwen2.5` 上体验单次并行验证多 Token，并用 DeepSeek MTP 对比不同草稿开销比的最优 $K^*$。',
          expectedSignal:
            '输出 2 张多联可视化图（卡方分布对齐图 + $S(K, \\alpha, c)$ 加速曲面）及 7 项 `assert` 全绿。',
        },
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.6 · 独立引擎实战：Colab 上 vLLM N-gram 投机解码叠加消融（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          filePath: 'labs/04_inference_opt/colab_inference_quickstart.py',
          command: 'labs/.venv/bin/python labs/04_inference_opt/colab_inference_quickstart.py --dry-run',
          keyHighlights: [
            '在隔离的 vLLM 生产引擎环境中对比叠加零训练成本 `N-gram Speculative Decoding` 后的端到端吞吐与尾延迟增益（`Baseline → +APC → +Chunked512 → +N-gram Spec`：`1235.1 → 1873.4 tok/s`, **`1.52×`**）',
            '附带 SGLang `--speculative-algorithm EAGLE` 与 vLLM `--speculative-config` 生产参数模板',
            '清晰对比低并发投机解码高收益与高并发算力饱和时的自适应权衡',
          ],
          ablationTip:
            '在 Colab 上切换 `#@param SHARED_PREFIX_RATIO`（高重复 RAG 摘要 `0.85` vs 开放问答 `0.10`），观察 N-gram Prompt Lookup 接受率与吞吐收益的剧烈分化！',
          goal: '在生产推理引擎中实测投机解码与 Prefix Caching / Chunked Prefill 叠加后的端到端表现。',
          expectedSignal:
            '四路消融图清晰展示叠加投机解码后的额外延迟压降与吞吐提升，7 项自动化 `assert` 全绿。',
        },
      ],
      quiz: [
        {
          question:
            '在无损投机采样中，当草稿 Token $x \\sim q$ 被目标分布 $p$ 拒绝时，若图省事直接从目标分布 $p(\\cdot)$ 重新采样一个修正 Token（而不是从残差分布 $\\text{norm}(\\max(0, p-q))$ 采样），会导致什么后果？',
          options: [
            '完全等价，不会改变输出分布',
            '会导致原本 $q(x) > p(x)$ 或高概率区域的 Token 在「接受路径」与「拒绝重采样路径」中被重复抽中，从而破坏无损性、使输出分布偏离 $p(x)$',
            '会让目标模型多调用 10 次前向传播',
            '只会在 `temperature=0` 时出错',
          ],
          answerIndex: 1,
          explanation:
            '若拒绝后直接从 $p$ 采样，输出概率变为 $\\min(p(x), q(x)) + (1-\\beta)p(x) \\neq p(x)$！只有从精确残差 $\\max(0, p-q)/(1-\\beta)$ 采样，补足的恰好是被 $q$ 低估的那部分质量 $p(x) - q(x)$，才能严格拼出 $\\min(p,q) + \\max(0, p-q) \\equiv p(x)$。',
        },
        {
          question:
            '已知某代码补全任务的平均接受率 $\\alpha = 0.8$，前瞻步数 $K = 4$。对比独立 Draft 模型（$c = 0.15$）与 DeepSeek MTP（$c = 0.02$），两者的理论期望加速比大约分别是多少？',
          options: [
            '独立 Draft 约 $1.2\\times$，MTP 约 $1.5\\times$',
            '独立 Draft 约 $2.10\\times$，MTP 约 $3.11\\times$',
            '两者都是 $3.36\\times$',
            '独立 Draft 约 $4.0\\times$，MTP 约 $2.0\\times$',
          ],
          answerIndex: 1,
          explanation:
            '先算期望单轮产出：$\\mathbb{E}[\\text{Tokens}] = \\frac{1 - 0.8^5}{1 - 0.8} = \\frac{1 - 0.32768}{0.2} = 3.3616$。独立 Draft 加速比 $= 3.3616 / (4 \\times 0.15 + 1) = 3.3616 / 1.60 \\approx 2.10\\times$；MTP 加速比 $= 3.3616 / (4 \\times 0.02 + 1) = 3.3616 / 1.08 \\approx 3.11\\times$！超低 $c$ 让 MTP 几乎吃满全部理论红利。',
        },
        {
          question:
            '为什么一个在单用户（Batch=1）测试中带来 2.8× 加速的 EAGLE-3 投机解码配置，在上线承接 Batch=256 高并发峰值流量时反而导致系统总吞吐下降、TPOT 变慢？',
          options: [
            'EAGLE-3 不支持 Batch > 1 的矩阵运算',
            '高并发下 $B=256$ 已逼近临界批大小 $B^*$ 进入 Compute-Bound，投机解码额外塞入 $K \\cdot B$ 个待验证 Token（含大量最终会被拒绝的无效 Token）会直接挤爆 Tensor Core 算力',
            'Batch=256 时草稿接受率 $\\alpha$ 会变成负数',
            'CUDA 驱动禁止大 Batch 下使用拒绝采样',
          ],
          answerIndex: 1,
          explanation:
            '投机解码用富余算力换显存带宽次数；当系统本身已经算力饱和（Compute-Bound）时，被拒绝的草稿 Token 消耗的都是实打实的昂贵 FLOPs，导致净有效算力下降。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek-V3 Technical Report · Multi-Token Prediction (MTP)',
          location: 'Section 2.2 & Section 5 · MTP Pretraining & Speculative Inference',
          note: '将投机草稿头原生融入预训练目标的 2025–2026 标杆范式。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'LMSYS SGLang EAGLE-3 Blog & vLLM Speculative Decoding Docs',
          location: 'EAGLE-3 Feature-Level Speculative Decoding (~2.4x+ Production Speedup)',
          note: '生产引擎落地 EAGLE-3 动态草稿树与自适应投机长度的一手工程详解。',
          url: 'https://blog.vllm.ai/2025/01/27/v1-alpha-release.html',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra：量化分析与系统设计（李博杰 v1.0）',
          location: '第 8.5 节 · 投机解码 Roofline 边界、树状验证与 MTP',
          note: '给出大 Batch 反转临界点与草稿模型算力账本的严格推导。',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 3 章 · 投机解码数学证明与 miniinfer 实现',
          note: '图文拆解拒绝采样分布守恒与工程落地细节。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'llm-internals',
          sourceTitle: '大模型原理与架构（yeasy/llm_internals）',
          location: '第 10.6 节 · Speculative Decoding 概念与 CPU 教学演示',
          note: '补充直观概率示例，便于快速回查拒绝采样边界情况。',
          url: 'https://yeasy.gitbook.io/llm_internals',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.6: 大规模分布式推理架构（PD 分离、AF 分离与 MoE EP 负载均衡）
    // =========================================================================
    {
      id: 'mod4-pd-disagg-moe',
      moduleId: 'mod4',
      number: '4.6',
      title: '大规模分布式推理架构：Prefill-Decode（PD）分离、AF 分离与 MoE 专家负载均衡',
      subtitle:
        '吃透 DistServe/Mooncake PD 分离配比、MLA 4.3× KV 传输减负、Attention-FFN 分离以及 DeepSeek Wide-EP + EPLB 削峰实战',
      readingMinutes: 24,
      difficulty: '硬核',
      tags: [
        'PD Disaggregation',
        'DistServe / Mooncake',
        'AF Disaggregation',
        'Wide-EP & DeepEP',
        'DeepSeek EPLB',
        'MLA KV Transfer',
      ],
      summary:
        '当集群规模跨越单机走向 8 卡、64 卡乃至 DeepSeek 级别的百卡超节点时，单卡调优已逼近极限，架构级解耦成为 2025–2026 分布式推理的绝对主线！本节深度拆解 **PD 分离（Prefill-Decode Disaggregation）** 的物理收益、KV 跨节点传输账本与 RAG vs CoT 下的 $N_P : N_D$ 配比翻转；前沿剖析 **Attention-FFN（AF）分离** 与 **两微批通信计算重叠（TBO）**；并结合 Lab 4.5 实测，手把手揭秘 **Wide-EP + DeepEP + DeepSeek EPLB 冗余专家复制** 如何把 Zipf 路由负载不均度从 **5.14× 压平至 1.01×**、将 EP 单步延迟削减 **2.92×**！',
      oldVsNew: {
        oldTitle: '旧范式：同构混布（Colocated Serving）+ 全节点统一 TP8 + 静态小 EP',
        oldDesc:
          '集群里每张卡运行完全相同的副本，既算 Prefill 又算 Decode，无法针对 TTFT 与 TPOT 采用不同并行度或异构硬件；MoE 模型按固定静态切分专家，热点专家一出现就让全集群同步空等。',
        newTitle: '2025–2026 超大规模范式：PD / AF 分离解耦 + 大规模 Wide-EP + DeepEP + EPLB 动态复制',
        newDesc:
          '将 Prefill 池（低 TP/算力密集，主攻 TTFT）与 Decode 池（超大 Batch + Wide-EP，主攻 TPOT 与单 Token 成本）物理隔离，通过 NVLink/RDMA 逐层流水异步传 KV；MoE 解码启用 Wide-EP + DeepEP 双模式通信与 **EPLB 热点专家冗余复制** 彻底消灭长尾拖后腿！',
        whyChanged:
          'Prefill 和 Decode（乃至 Decode 内部的 Attention 与 MoE FFN）对算力、带宽、批大小和并行拓扑的需求完全相反，只有按物理特征解耦部署并动态平衡 MoE 路由偏态，才能把百卡集群的 Goodput 推向极限。',
      },
      sections: [
        {
          id: 'why-pd-disaggregation',
          heading: '为什么混布（Colocated）终将触顶：PD 异构物理需求与跨阶段解耦',
          paragraphs: [
            '在 4.2 节中，Chunked Prefill 通过在单机内切块搭便车大幅缓解了混布干扰。但一旦来到多机集群与严格双 SLA 场景，**混布（Colocated Serving）的三大结构性天花板**便暴露无遗：（1）**并行策略冲突**——Prefill 是计算密集型，单条超长 Prompt 往往偏好小 TP/小 EP 避免通信开销；而 Decode 为了把每张卡的权重与 KV 压力摊薄、拉大并发 Batch，极致偏好 **大 DP-Attention + 超宽 Wide-EP**（如 DeepSeek-V3 在线服务采用 Prefill EP32 vs Decode EP144/EP320！）；（2）**切块重读开销与干扰残留**——超长 32K–128K Prefill 即便切块也会反复重读历史 KV 并拖慢同卡 Decode；（3）**独立扩缩容失灵**——当白天 RAG 长输入流量暴涨时，混布集群无法只扩容 Prefill 节点，被迫为闲置的 Decode 显存买单。',
            '**DistServe（OSDI 2024）**、**Mooncake（Kimi 以 KVCache 为中心的分离池化架构）**、**NVIDIA Dynamo** 以及 **SGLang / vLLM PD Disaggregation** 确立了现代大集群解法：把集群划分为专职 **Prefill 节点池（$N_P$ 卡）** 与 **Decode 节点池（$N_D$ 卡）**。请求先进入 Prefill 池一次性高速算完首字与 KV Cache，通过高速互联（机内 NVLink 或跨机 InfiniBand/RoCE RDMA）将 KV Cache 迁移至 Decode 池接管后续全部自回归生成！',
          ],
        },
        {
          id: 'kv-transfer-and-pd-ratio',
          heading: 'KV Cache 传输带宽账本、MLA 4.3× 减负与最优 P:D 配比求解',
          paragraphs: [
            'PD 分离绝不是没有代价的——它引入了一项全新成本：**跨节点传输 KV Cache 的网络延迟 $T_{\\text{KV-xfer}}$**！好消息是，由于 Transformer 逐层串行计算，生产引擎普遍采用 **逐层异步流水线传输（Layer-wise KV Transfer Pipelining）**：当第 $\\ell$ 层的 Prefill 刚算完，RDMA 网卡立刻在后台把第 $\\ell$ 层 KV 推向 Decode 节点，同时 GPU 继续算第 $\\ell+1$ 层！只要单层 KV 传输时间短于单层 Prefill 计算时间，网络开销就会被几乎完全隐藏；但若互联带宽偏低或模型 KV 过于臃肿（传统 MHA/宽 GQA），RDMA 传输便会直接暴露在 TTFT 关键路径上！',
            '此时 **DeepSeek MLA（Multi-Head Latent Attention）** 展现出了惊人的系统级红利：由于每 Token 只需缓存与传输低秩潜向量 $c_t^{KV}$ 与解耦 RoPE（体积仅为标准 GQA 的 1/4 以下），在 Lab 4.5 的 RDMA（45 GB/s）定量模拟中，4096 Token Prompt 的跨机 KV 传输时间从 GQA（Llama-3.3-70B）的 **15.26 ms 骤降 4.3× 至 MLA 的 3.55 ms**！',
            '更关键的是集群的 **$N_P : N_D$ 卡数配比必须随业务负载动态求解**。令单卡 Prefill 服务速率为 $\\mu_P$（req/s）、单卡在满足 TPOT SLA 时的 Decode 速率为 $\\mu_D$（req/s），集群瓶颈由 $\\min(N_P \\mu_P,\\; N_D \\mu_D)$ 决定，理想配比满足 $N_P / N_D \\approx \\mu_D / \\mu_P$。看下方 **Lab 4.5 真实模拟数据** 揭示的两个极富洞见的现象：',
          ],
          formula: {
            latex:
              'T_{\\text{KV-xfer}} = \\frac{L_{\\text{in}} \\cdot \\text{KV}_{\\text{tok}}}{B_{\\text{link}}} + T_{\\text{ctrl}}, \\qquad \\text{Goodput}_{\\text{PD}}(N_P, N_D) = \\min\\big(N_P \\cdot \\mu_P(\\tau_{\\text{TTFT}} - T_{\\text{KV-xfer}}),\\; N_D \\cdot \\mu_D(\\tau_{\\text{TPOT}})\\big)',
            caption:
              'PD 分离系统吞吐与 KV 传输耦合方程：最优卡数配比发生在 Prefill 池与 Decode 池服务率恰好平衡之处。',
          },
          table: {
            headers: [
              '工作负载（Lab 4.5 · 8 卡集群模拟）',
              'Colocated 混布 Goodput',
              '最优 $N_P : N_D$ 配比',
              'Disagg NVLink / RDMA Goodput',
              'KV 传输耗时（NVLink / RDMA GQA）',
              'DeepSeek MLA RDMA 传输减负',
            ],
            rows: [
              [
                '**RAG / 长文档摘要**（$L_{\\text{in}}=4096, L_{\\text{out}}=128$, TTFT≤1400ms, TPOT≤65ms）',
                '3.88 req/s',
                '**7P : 1D**',
                '**4.13 / 4.08 req/s**（PD 胜出！）',
                '1.54 ms / 15.26 ms',
                '15.26 ms → **3.55 ms（快 4.3×！）**',
              ],
              [
                '**Reasoning / 长 CoT**（$L_{\\text{in}}=1536, L_{\\text{out}}=2048$, TTFT≤600ms, TPOT≤60ms）',
                '**3.02 req/s**',
                '**2P : 6D**（配比彻底翻转！）',
                '2.28 / 2.28 req/s',
                '0.61 ms / 5.94 ms',
                '5.94 ms → **1.55 ms（快 3.8×！）**',
              ],
            ],
          },
          callout: {
            type: 'warning',
            title: '从 Lab 4.5 的 CoT 数据读懂资深架构师的判断力：PD 分离不是无脑必胜！',
            body: '注意上表第二行：在长 RAG 场景（$L_{\\text{in}}=4096, L_{\\text{out}}=128$）下，PD 分离以 **7P:1D** 击败混布；但在中短输入、超长输出 CoT（$L_{\\text{in}}=1536, L_{\\text{out}}=2048$）场景下，最优配比剧烈翻转至 **2P:6D**，且由于 1536 Token 短 Prompt 极易搭在大量 Decode 步的闲置 FLOPs 便车上，带有 Chunked Prefill 的混布在 8 卡小集群反而保住了 **3.02 vs 2.28 req/s** 的算力弹性！**只有在大规模超长输入、异构硬件（如高算力 Prefill 卡 + 大显存带宽 Decode 卡）或严格双 SLA 隔离场景，PD 分离才释放最大威力！**',
          },
        },
        {
          id: 'af-disaggregation-frontier',
          heading: '超越 PD 分离：Attention-FFN（AF）分离与两微批通信重叠（TBO）',
          paragraphs: [
            '2025–2026 最前沿的分布式推理研究（如 Step-3、MegaScale-Infer 与 `AI-Infra-Book` 第 9 章深度剖析的 **AF Disaggregation**）进一步把解剖刀伸进了 **Decode 阶段内部**：即便在纯 Decode 池中，**Attention 模块** 与 **MoE FFN 模块** 的硬件需求依然严重分裂！',
            '具体而言，Decode Attention 几乎不读多少权重，却要扫描海量 KV Cache——它 **极度渴望大显存容量与高 KV 带宽，反感过大 Batch**（Batch 一大 KV 容量先炸）；相反，超稀疏 MoE FFN（例如 256 个专家、Top-8 激活）没有任何历史 KV 状态，它为了把几百个专家的权重搬运摊薄并推向高算术强度 Grouped GEMM，**极度渴望把上百个并发序列聚成超大 Batch**！**AF 分离** 正是将多个运行 DP-Attention 的低延迟节点与专职大 Batch Grouped GEMM 的 FFN 节点通过超低延迟 NVLink/超节点互连解耦，仅在层间传递极小的隐藏激活向量 `[B, d_model]`（比传递 KV Cache 小几个数量级！）。',
            '为了掩盖跨节点 MoE All-to-All 通信延迟，DeepSeek-V3 在线服务与 SGLang 引入了经典的 **Two-Microbatch Overlap（TBO，两微批乒乓重叠）**：将每个 Decode 批次一分为二（Microbatch A 与 B），当 GPU 计算引擎正在执行 A 的 Attention 或 FFN 时，RDMA 通信引擎（DeepEP）同时在后台异步执行 B 的 All-to-All Dispatch/Combine，让计算与通信像乒乓球一样严丝合缝地相互隐藏！',
          ],
        },
        {
          id: 'wide-ep-deepep-eplb',
          heading: '万亿 MoE 推理实战：Wide-EP、DeepEP 双模式通信与 DeepSeek EPLB 削峰',
          paragraphs: [
            '部署 DeepSeek-V3（671B 总参数、256 路由专家、单 Token 仅激活 37B）这类超稀疏 MoE 模型时，传统的 Tensor Parallelism（TP）会把本就变小的单个专家切得支离破碎，引发严重 GEMM 算力退化；因此工业界转向 **大规模专家并行（Wide-EP，如 EP32 / EP64 / EP144）**——让每张 GPU 仅托管极少数完整专家，既大幅压缩单卡权重搬运量，又保持单个专家 GEMM 的计算规整性。',
            'Wide-EP 的两大核心工程瓶颈是 **跨机 All-to-All 通信延迟** 与 **路由偏态导致的 Straggler（木桶拖尾效应）**。在通信层，DeepSeek 开源的 **`DeepEP`** 针对两种场景设计了双模式内核：Prefill/训练使用高吞吐 NVLink+RDMA 分层转发内核；Decode 则采用极低延迟的 **纯 RDMA IBGDA（InfiniBand GPUDirect Async）** 内核，由 GPU 线程直接写网卡门铃、完全绕过 CPU 介入，将微秒级小包通信压到极致！',
            '在负载均衡层，真实自然语言路由天然服从重尾 **Zipf 分布**——极少数高频「热点专家（Hot Experts）」在某段时间内接收的 Token 数可能是冷门专家的 **5× 以上**！由于 All-to-All Combine 是全局同步栅栏，全集群几十张卡必须干等最忙的那一张热点卡算完。**DeepSeek EPLB（Expert Parallelism Load Balancer）** 祭出了一记无损神技：**冗余专家复制（Redundant Expert Replication）**！系统持续统计各专家的滑动窗口热度，为热点专家动态分配多个物理副本槽位（例如 32 个逻辑专家扩充为 40 个物理槽位），再通过 **LPT（最长处理时间优先）贪心装箱** 将所有副本均匀铺排到各张 GPU 上，请求到来时在副本间随机均摊流量！由于每份副本权重完全一致，**数学输出与原始模型零误差等价**，却能彻底削平长尾尖峰！',
          ],
          callout: {
            type: 'quant',
            title: 'Lab 4.5 Part B 实测：Zipf 不均度 5.14× → 1.01×，EP 延迟骤降 2.92×！',
            body: '在 Lab 4.5 的 8-GPU、32 专家 Zipf 热点路由实测中：静态 EP（32 槽位、0 冗余）的最忙单卡承受了 **5,263 个 Token**（负载不均度 **5.14×**），单步耗时 **0.92 ms**（Comm 0.21 ms + Compute 0.71 ms）；启用 DeepSeek EPLB（增加仅 8 个冗余槽位至 40 槽位 + LPT 装箱）后，最忙单卡负载暴跌至 **1,031 个 Token**（负载不均度 **5.14× → 1.01×**！），单步延迟直降 **2.92×（0.92 ms → 0.32 ms）**，且与稠密参考实现的数值最大绝对误差仅 **$5.96 \\times 10^{-8}$**！',
          },
          code: {
            lang: 'python',
            filename: 'deepseek_eplb_placement.py',
            caption: 'Lab 4.5 核心：DeepSeek EPLB 贪心热点冗余复制 + LPT 跨 GPU 均衡装箱算法',
            content: `def plan_eplb_placement(
    expert_loads: list[float],   # 滑动窗口统计的 E 个逻辑专家历史路由热度
    num_gpus: int,
    num_redundant_slots: int,    # 额外预留的物理冗余槽位数（如 +8）
) -> tuple[list[list[int]], list[int]]:
    """Allocate redundant replicas to hottest experts, then LPT-pack across GPUs."""
    num_experts = len(expert_loads)
    replicas = [1] * num_experts

    # 1. 贪心分配冗余副本：每步挑出「当前单副本负载最大」的热点专家增加 1 个副本
    for _ in range(num_redundant_slots):
        hottest = max(range(num_experts), key=lambda e: expert_loads[e] / replicas[e])
        replicas[hottest] += 1

    # 2. 展开全部物理槽位并按单副本负载降序排列（LPT: Longest Processing Time first）
    slots = [
        (expert_loads[e] / replicas[e], e)
        for e in range(num_experts)
        for _ in range(replicas[e])
    ]
    slots.sort(key=lambda x: x[0], reverse=True)

    # 3. 均衡装箱到 num_gpus 张卡（满足每卡槽位上限）
    max_per_gpu = (num_experts + num_redundant_slots) // num_gpus
    gpu_slots: list[list[int]] = [[] for _ in range(num_gpus)]
    gpu_load = [0.0] * num_gpus
    for per_rep_load, expert_id in slots:
        target_gpu = min(
            (g for g in range(num_gpus) if len(gpu_slots[g]) < max_per_gpu),
            key=lambda g: gpu_load[g],
        )
        gpu_slots[target_gpu].append(expert_id)
        gpu_load[target_gpu] += per_rep_load

    return gpu_slots, replicas`,
          },
        },
      ],
      simulator: {
        id: 'disagg-pd-moe-sim',
        title: 'PD 分离配比器 & MoE 专家负载均衡（EPLB）双模模拟器',
        guidePrompt:
          '在标签 1「PD 分离配比」中分别切到 RAG 长输入与 CoT 长输出场景，观察最优 P:D 配比如何剧烈翻转，并切换 GQA vs DeepSeek MLA 观察 RDMA 链路下的 KV 传输压缩；再切到标签 2「MoE EP 与 EPLB」，把 Zipf 偏态 θ 拉高至 1.2 并打开 EPLB 冗余专家复制，亲眼看到单卡热点长尾柱被瞬间削平！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.5 · PD 分离 P:D 配比求解器与 MoE 专家负载均衡 DeepSeek EPLB（Colab Ultra）',
          notebookPath: 'labs/notebooks/04_5_pd_disagg_and_moe_eplb.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_5_pd_disagg_and_moe_eplb.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_5_pd_disagg_and_moe_eplb.ipynb',
          filePath: 'labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py',
          keyHighlights: [
            'PD 分离求解器在 RAG 场景击败混布（`4.13` vs `3.88 req/s`），并精准呈现最优 8 卡配比从 **RAG `7P:1D` 翻转至 CoT `2P:6D`**，同时 **DeepSeek MLA 压缩 4K RDMA KV 传输 `4.30×`（`15.26 → 3.55 ms`）**',
            '完整 PyTorch SwiGLU `SparseMoELayer`（误差 `1.19e-07`）+ **DeepSeek EPLB 冗余专家重排**（副本输出误差仅 `7.45e-08`），把 Zipf 热点不均度从 **`5.14×` 压平至 `1.01×`**、EP 单步延迟削减 **`2.92×`**',
            '包含 4 处 `# ★ 重点` 逐行解析与 2 张多联高清图表（P:D 配比扫描 & MLA 传输图 + EPLB 前后每卡负载均衡柱状图）',
          ],
          ablationTip:
            '先把 `#@param PROMPT_LEN` 设为 `4096`、`OUTPUT_LEN` 设为 `128`（RAG），再切换为 `1536 / 2048`（CoT）见证 P:D 翻转；再把 `ZIPF_SKEW` 拉高至 `1.65` 并对比 `EPLB_REDUNDANT_SLOTS = 0` vs `8 / 16` 削平热点长尾！',
          goal: '在一份独立 Notebook 中贯通跨节点 PD 分离配比、MLA KV 传输减负与万亿 MoE Wide-EP + DeepSeek EPLB 负载均衡两大分布式推理支柱。',
          expectedSignal:
            '输出 2 张清晰多联图与 7 项 `assert` 全绿，验证 `4.30×` MLA 传输加速、`5.14× → 1.01×` EPLB 削峰与 `2.92×` EP 步速提升。',
        },
        {
          tier: 'mac',
          title: 'Module 4 全套 19 项 Pytest 核心不变量一键本地回归验证',
          filePath: 'labs/04_inference_opt/test_mod4.py',
          command: 'labs/.venv/bin/pytest labs/04_inference_opt/test_mod4.py -v',
          goal: '一键回归验证整个 Module 4 全部底层 `.py` 实验的数值精度、卡方无损性、SLA Goodput、EPLB 均衡不变量及 GPU 压测脚本语法。',
          expectedSignal: '全部 **19 passed, 0 failed, 0 warnings**（约 2 秒内完成）！',
        },
      ],
      quiz: [
        {
          question:
            '在一个固定 8 卡集群上部署 PD 分离推理服务，当业务从「长文档 RAG（$L_{\\text{in}}=4096, L_{\\text{out}}=128$）」切换为「长思维链 CoT（$L_{\\text{in}}=1536, L_{\\text{out}}=2048$）」时，最优的 Prefill:Decode 卡数配比应如何调整？',
          options: [
            '保持 4P:4D 永远不变',
            '从偏向 Prefill 的高 P 比例（如 7P:1D）大幅翻转至偏向 Decode 的高 D 比例（如 2P:6D）',
            '全部分配给 Prefill（8P:0D）',
            '把 Prefill 比例进一步提高到 8P:0D',
          ],
          answerIndex: 1,
          explanation:
            'PD 分离的吞吐瓶颈由 $\\min(N_P \\mu_P, N_D \\mu_D)$ 决定。长 RAG 的算力重心全在 Prefill，单张 Decode 卡就能消化多张 Prefill 卡的产出（7P:1D）；而长 CoT 输出暴涨 16 倍，必须把绝大部分卡数倾注到 Decode 池（2P:6D）维持并发与 TPOT。',
        },
        {
          question:
            '为什么 DeepSeek-V3 采用的 MLA（Multi-Head Latent Attention）相比传统 GQA 在跨机 RDMA PD 分离架构下具有巨大的额外系统优势？',
          options: [
            'MLA 完全不需要传输任何 KV 数据',
            'MLA 将多头 KV 压缩为极小的低秩潜向量缓存，使跨机 RDMA 网络需要搬运的每 Token KV 字节数锐减 4× 以上，大幅降低 KV 传输暴露延迟并减少集群网络拥塞',
            'MLA 可以直接把 RDMA 网卡速度提升 10 倍',
            'MLA 只在 CPU 上计算',
          ],
          answerIndex: 1,
          explanation:
            '跨机 PD 分离最怕 RDMA 带宽打满导致 KV Transfer 拖垮 TTFT；Lab 4.5 实测 MLA 把 4K Prompt 的 RDMA KV 传输时间从 GQA 的 15.26 ms 压低 4.3× 至仅 3.55 ms，轻松隐藏在逐层流水线中！',
        },
        {
          question:
            '在 DeepSeek EPLB（Expert Parallelism Load Balancer）中，为热点 MoE 专家部署多个跨卡冗余副本并分摊 Token 流量，会对模型的数学输出精度造成影响吗？',
          options: [
            '会，因为分摊流量会丢弃超出容量的热点 Token',
            '不会（数学上完全无损等价），因为每个冗余副本保存完全相同的专家权重，任意副本处理同一 Token 得到的前向输出严格一致，仅需在显存中多占用少量副本槽位即可把同步尾延迟削平',
            '会，因为冗余副本必须降级为 INT2 权重',
            '只有在关闭 All-to-All 通信时才无损',
          ],
          answerIndex: 1,
          explanation:
            '这正是 EPLB 优于早期「硬截断 Capacity Factor 丢 Token」的核心原因：冗余复制是用极小的显存冗余（如 +25% 专家槽位）换取零精度损失的全局负载均衡，Lab 4.5 实测数值差异仅 $5.96\\times 10^{-8}$（纯浮点累加序微差）。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra：量化分析与系统设计（李博杰 v1.0）',
          location: '第 9 章 · 分布式推理：PD 分离、AF 分离、EP 负载均衡与 KV 共享路由',
          note: '全网最系统的中文分布式推理量化章节，涵盖异构配比与 AF 分离前沿分析。',
        },
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek Open-Source Week：DeepEP / FlashMLA / Online Serving Architecture',
          location: 'DeepSeek-V3/R1 Inference System Overview & DeepEP / EPLB',
          note: '百卡级 Wide-EP、两微批重叠（TBO）与 EPLB 冗余专家复制的一手生产蓝图。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'DistServe / Mooncake & LMSYS SGLang 96×H100 / GB200 PD+EP Blog',
          location: 'SGLang DeepSeek PD Disaggregation & Large-Scale EP (2025)',
          note: '真实超大规模集群部署 PD 分离 + DeepEP 的详细架构拆解与压测数据。',
          url: 'https://blog.vllm.ai/2025/01/27/v1-alpha-release.html',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 4 章 · 分布式推理、MLA DP-Attention 与第 112 讲 PD 分离模拟器',
          note: '配合站内 PD 交互计算器加深对 P:D 配比与通信开销的直观掌控。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering（Chris Fregly）',
          location: 'Ch 17–18 · Multi-Node Routing & Disaggregated Prefill/Decode',
          note: '补充多节点 KV 路由、NIXL/RDMA 调优与大规模推理故障排查。',
          url: 'https://aispe.notlate.cn/',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.7: 生产推理引擎全景实战（vLLM V1 vs SGLang & RTX PRO 6000 手册）
    // =========================================================================
    {
      id: 'mod4-engines-rtx-pro-6000',
      moduleId: 'mod4',
      number: '4.7',
      title: '生产推理引擎全景实战：vLLM V1 vs SGLang 架构剖析与 RTX PRO 6000（96GB）压测手册',
      subtitle:
        '穿透 vLLM V1 与 SGLang 源码级设计差异，通过 nano-vllm/mini-sglang 读懂核心主干，并亲手在 96GB Blackwell 单卡上完成全栈调优',
      readingMinutes: 24,
      difficulty: '硬核',
      tags: [
        'vLLM V1',
        'SGLang',
        'Piecewise CUDA Graph',
        'nano-vllm / mini-sglang',
        'RTX PRO 6000 96GB',
        'Production Playbook',
      ],
      summary:
        '学完前 6 节的五大理论与算法支柱后，本节将全部知识拼装成真实的生产级推理引擎！我们深度对比 2025–2026 双雄 **vLLM V1** 与 **SGLang** 的底层工程架构（零开销多进程/CPU-GPU 重叠调度、分段 CUDA Graph、压缩 FSM 结构化解码），给出借道 **`nano-vllm`（1.2K 行）** 与 **`mini-sglang`（5K 行）** 的极速源码阅读地图，并奉上专为个人 **NVIDIA RTX PRO 6000（96GB Blackwell SM120）** 打造的显存预算表、消融压测剧本与线上瓶颈反推决策树！',
      oldVsNew: {
        oldTitle: '黑盒调包侠：把 vLLM / SGLang 当成抄参数跑模型的黑箱 CLI',
        oldDesc:
          '面对数十万行代码望而生畏，线上遇到卡顿、OOM 或低吞吐时只会盲目复制网上的启动参数，分不清 `--enforce-eager`、`--max-num-batched-tokens`、`--kv-cache-dtype` 背后的真实硬件影响。',
        newTitle: '2025–2026 现代推理系统工程师：白盒引擎直觉 + 量化预算 + 指标驱动调优',
        newDesc:
          '看透 vLLM V1 持久化批状态与分段 CUDA Graph、SGLang Zero-Overhead 调度与 Radix/XGrammar 内核；能用 `nano-vllm`/`mini-sglang` 逐行验证改动，并从 TTFT/ITL/KV 使用率/GPU 占用率四个监控信号秒级定位生产瓶颈！',
        whyChanged:
          '2025–2026 推理引擎的胜负手已不止于核心 Attention 算法，高达 30%–50% 的小 Batch 端到端延迟取决于 **能否彻底消灭 Python CPU 调度气泡、内核启动开销与冗余张量构造**！',
      },
      sections: [
        {
          id: 'vllm-v1-vs-sglang-arch',
          heading: '2025–2026 双雄源码级对比：vLLM V1 架构重构 vs SGLang 极速执行栈',
          paragraphs: [
            '在 2025 年初，vLLM 团队做出了一个果断的工程决定：彻底抛弃历史包袱沉重的 V0 调度器，推出从零重写的 **vLLM V1**。其核心突破直指三大 CPU 瓶颈：（1）**多进程隔离前端**，把耗时的 HTTP 解析、Tokenizer 与 Detokenizer 全部剥离到独立 `APIServer` 进程，通过高速 ZMQ IPC 喂给 `EngineCore`，使 Python GIL 永远不会拖慢 GPU 循环；（2）**持久化批状态（Persistent Batch）与统一调度**，只向 GPU Worker 发送每步的「增量变更（Diff）」而非每步重造巨大元数据张量，并默认统一启用 Chunked Prefill + Prefix Caching；（3）**`torch.compile` + Piecewise CUDA Graph（分段 CUDA 图）**——把动态变长的 Attention/FlashInfer 算子留在 Eager 路径，把前后全部静态 Linear/RMSNorm/SiLU 子图捕获进 CUDA Graph，既兼顾混批动态长度，又把数百次小核发射压缩成寥寥几次 Graph Replay！',
            '与此同时，**SGLang** 以「极致的执行与系统协同效率」迅速崛起为与 vLLM V1 分庭抗礼的另一座高峰。它的四大王牌同样刀刀见血：（1）**RadixAttention** 原生前缀树与 **LPM 缓存感知调度**，在多轮 Agent 与 Few-Shot 场景中把前缀命中率压榨到极致；（2）**Zero-Overhead CPU Scheduler（零开销重叠调度）**，在 GPU 执行第 $t$ 步前向的同时，CPU 并行完成第 $t+1$ 步的调度与元数据准备（借助「占位 Future Token ID」彻底消除每步等待 `cudaStreamSynchronize()` 取回采样 Token 的致命气泡！）；（3）**Compressed FSM / XGrammar 压缩有限状态机**，针对 JSON Schema 等结构化输出，遇到确定性语法字符（如 `{"status": "`）时直接 **Jump-Forward 一次前向跳过多个 Token**，把结构化生成提速数倍；（4）在 **DeepSeek-V3/R1 大规模 Wide-EP + DeepEP + PD 分离** 与 **EAGLE-3 投机解码** 上的业界领跑落地速度！',
          ],
          table: {
            headers: [
              '架构维度',
              'vLLM V1（2025–2026 重构版）',
              'SGLang（2025–2026 旗舰版）',
            ],
            rows: [
              [
                '调度器抽象',
                '统一 Token 预算调度（Prefill/Decode 零区分）+ Persistent Batch Diff 同步',
                'Chunked Prefill + **LPM 缓存感知调度**（优先调度高前缀命中请求）',
              ],
              [
                'CPU 调度气泡消除',
                '多进程 ZMQ 解耦 Tokenizer + 异步输出处理 + 轻量 NumPy 元数据',
                '**Zero-Overhead CPU-GPU Overlap Scheduler**（Future Token 占位全重叠）',
              ],
              [
                '前缀缓存引擎',
                'Automatic Prefix Caching（定长块链哈希表，O(1) 查找）',
                '**RadixAttention**（压缩前缀树 + 动态边分裂 + LRU 叶子回收）',
              ],
              [
                '编译与内核发射',
                '`torch.compile` + **Piecewise CUDA Graph**（混批静态子图全捕获）',
                '全路径 Decode CUDA Graph + `torch.compile` + 极致融合小算子',
              ],
              [
                'Attention / MoE 后端',
                '统一接入 FlashAttention-3/4、FlashInfer、FlashMLA、Marlin/DeepGEMM',
                '深度绑定 **FlashInfer**（Cascade/MLA）、FA3、DeepGEMM 与 **DeepEP**',
              ],
              [
                '结构化输出',
                '支持 xgrammar / outlines / guidance 掩码后端',
                '**Compressed FSM + XGrammar** 原生深度集成（支持 Jump-Forward 跳跃解码）',
              ],
              [
                '投机解码与超大规模集群',
                '支持 N-gram、Draft、Medusa、EAGLE、MTP 及 PD/EP 分离接口',
                '**EAGLE-3 动态树** 与 **96×H100 / GB200 DeepSeek PD + Wide-EP** 标杆实践',
              ],
              [
                '最佳精简学习源码',
                '`GeeeekExplorer/nano-vllm`（~1,200 行 Python）',
                '`sgl-project/mini-sglang`（~5,000 行官方精炼 Python）',
              ],
            ],
          },
        },
        {
          id: 'mini-engines-learning-path',
          heading: '穿透十万行代码：从 nano-vllm（1.2K 行）与 mini-sglang（5K 行）读透主干',
          paragraphs: [
            '直接克隆完整的 vLLM 或 SGLang 仓库通读源码，是绝大多数转行者半途而废的头号陷阱——生产仓库为了兼容几十种模型、十几种硬件和历史插件，已经膨胀到数十万行。最聪明的 CS 研究生进阶路线是 **「三阶白盒穿透法」**：',
            '第一阶：吃透我们本模块已经跑通的 **`lab4_1` ~ `lab4_5`**（纯算法不变量，无多进程与分布式干扰，Mac 上可单步打断点验证每个数学公式）；第二阶：精读 **`GeeeekExplorer/nano-vllm`**（仅约 1,200 行纯净 Python！），重点解剖 4 个文件——`block_manager.py`（哈希前缀缓存与物理块分配）、`scheduler.py`（Prefill/Decode 队列推进）、`model_runner.py`（**CUDA Graph 预捕获与重放** + 多卡 TP）与 `llm_engine.py`（主循环）；第三阶：精读 SGLang 官方维护的 **`sgl-project/mini-sglang`**（约 5,000 行），重点攻克 `RadixCache` 树分裂与 **Overlap Scheduler 的双流异步队列**！读完这两份迷你引擎，你再打开生产级 vLLM V1 / SGLang 源码时，就像手里拿着一张高清建筑蓝图，3 分钟即可直奔核心热点文件！',
          ],
          callout: {
            type: 'insight',
            title: '揭秘 SGLang / vLLM V1 的「Zero-Overhead Overlap」黑魔法',
            body: '在朴素推理循环中，每步 Decode 末尾必须等 GPU 算完 `argmax/sample`，把新生成的 Token ID 拷贝回 CPU（触发 `cudaStreamSynchronize` 强制停顿），CPU 才能更新序列长度、判断 `<EOS>` 并构造下一步输入——白白造成每步 **2–5 ms 的 GPU 空转气泡**！Overlap Scheduler 的绝招在于：**CPU 根本不等第 $t$ 步的采样结果回传，直接假定请求尚未结束、用一个异步占位符（Future Token）提前把第 $t+1$ 步的 GPU 内核全部塞进 CUDA Stream 队列！**第 $t+1$ 步的 Embedding 核在 GPU 内部直接读取第 $t$ 步刚刚写好的显存槽位——CPU 与 GPU 彻底实现零气泡流水线重叠！',
          },
        },
        {
          id: 'rtx-pro-6000-96gb-playbook',
          heading: '个人 RTX PRO 6000（96GB Blackwell SM120）终极部署与显存账本',
          paragraphs: [
            '你手头的 **NVIDIA RTX PRO 6000（96GB GDDR7 ECC，Blackwell SM120，$\\sim 1.8\\text{ TB/s}$ 带宽，原生 FP8 & NVFP4 Tensor Core）** 堪称个人学习现代推理系统的「梦中情卡」：它打破了消费卡 24GB/32GB 只能玩玩具模型的枷锁，能让你在 **单卡零 PCIe 通信开销** 的最纯净环境下，流畅部署生产级 **32B-FP8（海量并发 KV 池）** 乃至旗舰级 **70B/72B-FP8**，把本模块全部优化开关的真实收益逐项压测出来！',
            '下表由我们的 `labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py` 脚本按 `gpu_memory_utilization = 0.92`（88.3 GB 可用显存，预留 3.5 GB 给 CUDA Graph 与激活工作区）精确核算，是你在 96GB 单卡上规划模型与并发上限的实战蓝图：',
          ],
          table: {
            headers: [
              '推荐模型 Preset（单卡 96GB）',
              '权重显存',
              '剩余 KV 池',
              'FP8 KV / Token',
              '总 KV 容量（Token）',
              '并发 4K 序列上限 & 推荐实验定位',
            ],
            rows: [
              [
                '**`Qwen2.5-32B-Instruct-FP8`**',
                '32.5 GB',
                '**52.3 GB**',
                '128.0 KB/tok',
                '$\\approx 428{,}605$',
                '**~105 条** · 96GB 绝对甜点：最适合高并发 Chunked Prefill / Prefix Cache 消融！',
              ],
              [
                '**`DeepSeek-R1-Distill-Qwen-32B` (FP8)**',
                '32.5 GB',
                '**52.3 GB**',
                '128.0 KB/tok',
                '$\\approx 428{,}605$',
                '**~105 条** · 专为长思维链 CoT Decode-Heavy 与投机解码实测定制',
              ],
              [
                '**`Llama-3.3-70B-Instruct` (FP8 + FP8 KV)**',
                '70.6 GB',
                '14.2 GB',
                '160.0 KB/tok',
                '$\\approx 93{,}192$',
                '**~23 条** · 单卡 70B 旗舰！务必开 `--kv-cache-dtype fp8` 将并发容量翻倍',
              ],
              [
                '**`Qwen2.5-72B-Instruct-FP8` (+ FP8 KV)**',
                '72.7 GB',
                '12.1 GB',
                '160.0 KB/tok',
                '$\\approx 79{,}430$',
                '**~19 条** · 单卡 72B 极限压测：近距离观察高负载下 KV Preemption 触发边界',
              ],
            ],
          },
          code: {
            lang: 'bash',
            filename: 'rtx_pro_6000_ablation_playbook.sh',
            caption: 'RTX PRO 6000（96GB）四步系统消融压测剧本（vLLM V1 vs SGLang，零依赖客户端直出 CSV）',
            content: `# === Step 0: 本地或服务器端先查看 96GB 显存账本与全部消融启动命令 ===
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py \\
  --print-commands --model-preset qwen2.5-32b-fp8

# === Step 1 (Terminal 1): 启动 vLLM V1 满血配置（FP8 + Chunked Prefill 1024 + APC）===
VLLM_USE_V1=1 vllm serve Qwen/Qwen2.5-32B-Instruct-FP8 \\
  --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.92 --max-model-len 32768 \\
  --quantization fp8 --kv-cache-dtype fp8 \\
  --enable-chunked-prefill --max-num-batched-tokens 1024 --enable-prefix-caching

# === Step 2 (Terminal 2): 运行内置零依赖流式压测（75% 共享前缀，自动记录 TTFT/ITL/Goodput -> CSV）===
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --benchmark \\
  --base-url http://127.0.0.1:8000 \\
  --model Qwen/Qwen2.5-32B-Instruct-FP8 \\
  --label vllm_v1_fp8_chunked1024_apc \\
  --concurrency 16 --num-requests 64 --shared-prefix-ratio 0.75 \\
  --csv-out rtx_pro_6000_bench.csv

# === Step 3 (对照组): 切换 SGLang（RadixAttention + LPM 调度 + FP8 KV）跑完全相同的压测 ===
python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-32B-Instruct-FP8 \\
  --host 0.0.0.0 --port 30000 --mem-fraction-static 0.90 --context-length 32768 \\
  --quantization fp8 --kv-cache-dtype fp8_e4m3 \\
  --chunked-prefill-size 1024 --schedule-policy lpm`,
          },
        },
        {
          id: 'production-troubleshooting-matrix',
          heading: '生产推理瓶颈诊断决策树：从监控指标秒级反推根因与调优旋钮',
          paragraphs: [
            '在真实的生产值班与性能调优中，最高效的工程师绝不靠猜——他们直接盯着引擎暴露的 Prometheus/日志核心指标（**TTFT P50/P99、ITL P50/P99、KV Cache 使用率、Preemption 抢占次数、Prefix 命中率与 GPU Compute/Memory Utilization**），顺着第一性原理反推出精准的调优旋钮：',
          ],
          table: {
            headers: [
              '观测到的线上症状',
              '底层物理根因',
              'vLLM V1 / SGLang 精准调优旋钮',
            ],
            rows: [
              [
                'P50 ITL 健康（~20 ms），但 **P99 ITL 尖峰 >100–400 ms**',
                '长 Prompt Prefill 一次性吃掉过多单步时间，造成在途 Decode 卡顿',
                '开启并收紧 Chunked Prefill 预算：vLLM `--max-num-batched-tokens 512` / SGLang `--chunked-prefill-size 512`',
              ],
              [
                '多轮 Agent / RAG 场景下 **TTFT 居高不下**、Prefill 算力常年 100%',
                '重复 System Prompt 与多轮历史前缀未命中复用，反复重算',
                '开启 vLLM `--enable-prefix-caching` 或 SGLang RadixAttention + `--schedule-policy lpm`；检查客户端是否不小心在前缀头部注入了动态时间戳破坏前缀匹配！',
              ],
              [
                '日志频现 **Preemption / Recomputation**，KV Cache 占用长期钉死 99%',
                '并发序列总上下文撞上 $B_{\\max}^{\\text{KV}}$ 显存容量天花板',
                '启用 `--kv-cache-dtype fp8`（SGLang `fp8_e4m3`）直接翻倍 KV 容量；将 `--gpu-memory-utilization` 提至 `0.92`；合理收紧 `--max-model-len`',
              ],
              [
                '小 Batch Decode 时每步很短（<10 ms）但 **GPU 利用率 <50%、吞吐上不去**',
                'Python Host 调度与 CUDA Kernel Launch 开销主导（CPU-Bound）',
                '切勿线上残留 `--enforce-eager`！确保开启 Piecewise/Decode CUDA Graph、升级至 vLLM V1 或开启 SGLang Overlap Scheduler',
              ],
              [
                '低并发（1–4 用户）单流输出慢（如 70B-FP8 仅 ~22 tok/s）且 GPU 算力空转',
                '触及 GDDR7/HBM 单次权重搬运的物理带宽墙（Memory-Bound）',
                '启用无损投机解码（SGLang `--speculative-algorithm EAGLE`、DeepSeek MTP 或 vLLM N-gram），或切换 W4A16 AWQ / Blackwell NVFP4 减半权重体积',
              ],
            ],
          },
          callout: {
            type: 'warning',
            title: '压测避坑三条铁律（避免做出误导性的 Benchmark 结论）',
            body: '（1）**必须预热（Warmup）**：首次请求会触发 `torch.compile`、FlashInfer JIT 编译与 CUDA Graph 捕获，务必先发 3–5 条预热请求再开始正式计时；（2）**必须扫并发度梯度**：至少测试 `concurrency = 1, 4, 16, 64` 绘制完整 TTFT–TPOT Pareto 曲线，绝不拿单一并发点下结论；（3）**严禁污染前缀缓存**：测「冷 Prefill 极限」时务必把 `--shared-prefix-ratio` 设为 `0.0` 并加随机前缀，测「多轮 Agent 收益」时再设为 `0.75`，否则不同引擎的缓存状态会让对比彻底失真！',
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 4.6 · 独立引擎实战：Colab Ultra 上 vLLM V1 vs SGLang 四路生产消融',
          notebookPath: 'labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb',
          filePath: 'labs/04_inference_opt/colab_inference_quickstart.py',
          command: 'labs/.venv/bin/python labs/04_inference_opt/colab_inference_quickstart.py --dry-run',
          keyHighlights: [
            '专为重依赖引擎隔离设计：仅在 CUDA 环境下按需安装 `vllm` 且绝不重装 Colab 原生 PyTorch，彻底避开内核冲突与重启',
            '四路特性逐步叠加消融（`Baseline → +APC → +Chunked512 → +N-gram Spec`）：吞吐提升 **`1.52×`（`1235.1 → 1873.4 tok/s`）**，P99 ITL 骤降 **`51.0 → 19.4 ms`**',
            '完整输出 Colab L4 (`24GB`, 7B-AWQ 可跑 **`67`** 条 4K 并发序列) vs A100 (`40/80GB`) 选型矩阵与 vLLM V1 / SGLang 生产命令模板',
          ],
          ablationTip:
            '在 `#@param` 中切换 `COLAB_MODEL_ID`（`Qwen2.5-1.5B-Instruct` / `7B-Instruct-AWQ` / `14B-Instruct-AWQ`）、`SHARED_PREFIX_RATIO`（`0.0 → 0.90`）与 `GPU_TIER_GB`（`24.0 / 40.0 / 80.0`），直观对比不同显卡层级下的最佳组合！',
          goal: '在 Colab L4/A100 独立引擎会话中一次跑透 Prefix Caching、Chunked Prefill、量化与投机解码的端到端生产引擎消融。',
          expectedSignal:
            '生成四路消融对比图与 L4/A100 并发矩阵（7 项 `assert` 全绿）；Colab CUDA 上执行真机 `vllm.LLM`，离线环境自动运行透明 Roofline 校验路径。',
        },
        {
          tier: 'gpu96',
          runtimeTier: 'rtx_pro_6000',
          title: 'NB 4.7 · RTX PRO 6000 (96GB Blackwell) 生产推理与并发 SSE 压测全手册',
          notebookPath: 'labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb',
          filePath: 'labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-32b-fp8',
          keyHighlights: [
            '单卡 96GB 并发热力图精准标定：`Qwen2.5-32B-FP8`（`52.3 GB` KV / `~105` 条 4K 序列）、`Qwen2.5-72B-FP8`（`12.1 GB` KV / `~19` 条 4K 序列 vs **80GB A100/H100 OOM**）与 `Llama-3.3-70B-NVFP4`（`~72` 条 4K 序列）',
            '内置零外部依赖并发 SSE 流式客户端 + CSV 导出校验 + TTFT / ITL CDF 分布绘图，开箱即测本地 vLLM V1 与 SGLang 服务',
            '汇总线上症状→底层根因→精确启动参数的生产排障矩阵，支持离网下用仿真 trace 完整出图验证',
          ],
          ablationTip:
            '切换 `#@param MODEL_PRESET`（`qwen2.5-32b-fp8` / `qwen2.5-72b-fp8` / `llama-3.3-70b-nvfp4`）、`KV_CACHE_DTYPE` 与 `GPU_MEM_UTIL`（`0.80 → 0.95`）；在 96GB 服务器上启动引擎后将 `RUN_LIVE_HTTP_BENCH = True` 并指向 `SERVER_BASE_URL` 即可直出真实 CDF 曲线！',
          goal: '在个人 96GB Blackwell 服务器上把 32B/70B/72B-FP8 与 NVFP4 压测成可复现的 CSV + CDF 性能报告，彻底打通 vLLM V1 vs SGLang 生产调优闭环。',
          expectedSignal:
            '输出 2 张多联高清图（96GB 并发容量热力图 + TTFT/ITL CDF 分布图）及 9 项 `assert` 全绿，真实压测同步落盘 CSV。',
          hardwareNote:
            'RTX PRO 6000 专属原因：需 96GB 单卡显存承载 72B-FP8 + KV Cache，且依赖 Blackwell SM120 原生 FP8/NVFP4 硬件与常驻并发 SSE 服务端。',
        },
        {
          tier: 'mac',
          title: '本地全套 Notebook 冷启动校验与 Module 4 索引手册（README.md）',
          filePath: 'labs/04_inference_opt/README.md',
          command:
            'labs/.venv/bin/python labs/tools/validate_notebooks.py labs/notebooks/04_*.ipynb',
          goal: '在本地 Mac 随时用 `validate_notebooks.py` 对 Module 4 全部 7 份独立 `.ipynb` 做 `/tmp` 隔离冷启动校验，并查阅 `labs/04_inference_opt/README.md` 中的 5 道高阶拓展思考题。',
          expectedSignal:
            '7 份 Module 4 Notebook 全部在隔离 `/tmp` 目录以 0 异常、0 占位符通过校验并产出 15 张内嵌高清 PNG 图表。',
        },
      ],
      quiz: [
        {
          question:
            'vLLM V1 采用的「Piecewise CUDA Graph（分段 CUDA 图）」相比传统全图 CUDA Graph，在开启 Chunked Prefill 混批时解决了什么核心矛盾？',
          options: [
            '分段 CUDA Graph 把权重移到了 CPU 内存里',
            'Chunked Prefill 混批中 Attention 的序列长度与块表高度动态，难以全图捕获；Piecewise CUDA Graph 仅把动态 Attention 留在 Eager 路径，而把前后所有 Linear/Norm/激活子图整段捕获为静态 CUDA Graph，兼顾灵活性与极低发射开销',
            '分段 CUDA Graph 禁用了 FlashAttention',
            '分段 CUDA Graph 只能在 Batch=1 时生效',
          ],
          answerIndex: 1,
          explanation:
            '这是 vLLM V1 联手 `torch.compile` 的神来之笔：将计算图按 Attention 算子切开，把占据 90%+ 算子发射次数的线性层与融合逐元素算子捕获为静态 Graph，彻底避开了变长 KV 元数据导致 CUDA Graph 失效的难题。',
        },
        {
          question:
            '你在 RTX PRO 6000（96GB）单卡上部署了 `Qwen2.5-72B-Instruct-FP8`（权重约 72.7 GB），压测并发 24 条 4K 上下文请求时服务频繁告警 `Sequence preempted / recomputed`，KV Cache 占用率 99%。最直接且无须换卡的首选优化动作是？',
          options: [
            '把模型改回 BF16 精度加载',
            '加上 `--enforce-eager` 关闭 CUDA Graph',
            '启用 `--kv-cache-dtype fp8`（SGLang `fp8_e4m3`）将 KV 显存池有效容量翻倍，并适度调高 `--gpu-memory-utilization` 至 `0.92`',
            '把 `--max-num-batched-tokens` 改成 65536',
          ],
          answerIndex: 2,
          explanation:
            '72B-FP8 权重占去 72.7 GB 后仅余约 12.1 GB KV 池：默认 BF16 KV（320 KB/tok）仅够 ~9 条 4K 序列，必然频繁触发 Preemption；开启 FP8 KV（160 KB/tok）直接把容量翻倍至 ~19–20 条 4K 序列，同时压低 Decode KV 带宽读取量！',
        },
        {
          question:
            '某多轮 Agent 生产服务开启了 vLLM APC / SGLang RadixAttention，但监控发现 Prefix Cache 命中率始终接近 0%，TTFT 丝毫未降。以下哪项业务侧排查最可能一针见血定位问题？',
          options: [
            '检查 Prompt 最开头是否被业务代码动态拼入了「当前精确到秒的时间戳 / 随机 Request UUID」，破坏了整段公共 System Prompt 的前向字节一致性',
            '检查 GPU 显存温度是否超过 60℃',
            '检查模型是否使用了 RMSNorm',
            '检查输出 `max_tokens` 是否大于 100',
          ],
          answerIndex: 0,
          explanation:
            '这是生产环境最高发的真实踩坑之一！无论是块哈希 APC 还是 Radix Tree 前缀树，都严格依赖 **从第 0 个 Token 开始的完全一致前缀**；在 System Prompt 第一行塞入 `Current time: 2026-12-27 21:05:13` 会让每条请求在第 1 个块就分叉，直接让整套前缀缓存 100% 失效！把动态字段移到固定 System Prompt 末尾即可瞬间恢复 80%+ 命中率。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'vLLM V1 Official Architecture Blog & LMSYS SGLang Technical Series',
          location: 'vLLM V1 (2025-01) · SGLang Overlap Scheduler & Compressed FSM',
          note: '两大生产推理引擎官方架构演进蓝图与压测规范一手来源。',
          url: 'https://blog.vllm.ai/2025/01/27/v1-alpha-release.html',
        },
        {
          sourceId: 'nano-vllm-and-mini-sglang',
          sourceTitle: 'nano-vllm (1.2K LOC) & mini-sglang (5K LOC)',
          location: 'Core Engine Loop, CUDA Graph Runner, RadixCache & Overlap Scheduler',
          note: '从算法原理跃迁到真实引擎源码掌控的最短路径。',
          url: 'https://github.com/sgl-project/mini-sglang',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering（Chris Fregly）',
          location: 'Ch 15–19 · Large-Scale Serving Profiling, Debugging & 175+ Checklist',
          note: '覆盖 Nsight Profiling、CUDA Graph 捕获排查与生产服务调优清单。',
          url: 'https://aispe.notlate.cn/',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 5 章（第 16–18 篇）· 手写 miniinfer、nano-vllm 精读与 vLLM/SGLang 对比',
          note: '与本节三阶学习路径高度互补的中文手写引擎教程。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra：量化分析与系统设计（李博杰 v1.0）',
          location: '第 8–9 章 · 推理系统端到端量化调优与 RTX PRO 6000 硬件剖析',
          note: '提供面向现代 Blackwell 硬件的系统级量化视角与常见误区自查。',
        },
      ],
    },
  ],
};

export default mod4;
