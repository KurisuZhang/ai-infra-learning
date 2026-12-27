import type { ModuleDef } from '../../types/curriculum';

export const mod4: ModuleDef = {
  id: 'mod4',
  number: '04',
  title: '现代推理系统与工程优化',
  subtitle:
    'SLA Goodput · Chunked Prefill · Paged/RadixAttention · FP8/NVFP4 · Speculative/MTP · PD 分离与 MoE · vLLM V1 vs SGLang',
  badge: '重点加厚',
  estimatedHours: 16,
  accent: 'amber',
  description:
    '面向 2025–2026 生产级 LLM 推理系统的 7 节核心专题课：从单卡显存带宽账本一路讲到多机 PD/AF 分离与 MoE 专家并行。每节配套交互式实时模拟器、Colab Ultra / RTX PRO 6000（96GB）可运行 Notebook，以及精确到章节与 PDF 页码的一手资料索引。',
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
        '从临界批大小 $B^*$ 与 KV 容量天花板出发，搞懂为什么在线服务不能只看裸吞吐',
      readingMinutes: 15,
      difficulty: '基础',
      tags: [
        'Prefill vs Decode',
        'Critical Batch Size',
        'TTFT / TPOT / ITL',
        'Goodput',
        'Agent & CoT Workload',
      ],
      summary:
        '把 Qwen2.5-32B-FP8 放进 96GB RTX PRO 6000，显存还空着一大半，为什么单条输出依然只有 55 tok/s？平均 TPOT 看着只有 23 ms，为什么用户还是投诉回答一卡一顿？这节课把 Prefill 与 Decode 的物理瓶颈、临界批大小 $B^*$ 和 SLA Goodput 全部用具体数字算清楚。',
      oldVsNew: {
        oldTitle: '旧习惯：把推理当成单次前向，只汇报总 FLOPs 或离线 tok/s',
        oldDesc:
          '习惯用 `transformers.generate()` 测单条回复耗时，或者把 Batch 拉满后只看一个总吞吐数，把 Prefill 和 Decode 混为一谈，忽略流式卡顿（P99 ITL）和长上下文下的 KV 带宽压力。',
        newTitle: '现代推理建模：两阶段 Roofline + KV 容量上限 + 双 SLA Goodput',
        newDesc:
          '明确拆分算力受限的 Prefill（决定 TTFT）与带宽受限的 Decode（决定 TPOT/ITL），以同时满足 TTFT 和 P99 ITL 约束的 **Goodput** 作为核心目标，再按 Agent 长前缀与 CoT 长输出分别选优化手段。',
        whyChanged:
          '现代 GPU 算力（1000–2000 TFLOPS FP8）远超显存带宽（1.8–3.35 TB/s），硬件拐点被拉高到 500–600 FLOPs/Byte；离线总吞吐再高，只要尾延迟超标，在线业务依然不可用。',
      },
      sections: [
        {
          id: 'two-phase-physics',
          heading: '两阶段执行差异：Prefill 吃算力，Decode 吃显存带宽',
          paragraphs: [
            '先看一组实际数字：RTX PRO 6000（96GB）显存带宽约 $1.8\\text{ TB/s}$，FP8 算力约 $1000\\text{ TFLOPS}$，拐点 $I_{\\text{ridge}} \\approx 556\\text{ FLOPs/Byte}$。跑 Qwen2.5-32B-FP8（权重 $32.5\\text{ GB}$）时，**Prefill 阶段**一次并行吞下 $L_{\\text{in}}$ 个输入 Token，矩阵乘规模大、权重只读一遍，算术强度迅速越过 556，卡在算力上限上。',
            '到了 **Decode 阶段**，每步只能按顺序吐 1 个新 Token，却照样要把 $32.5\\text{ GB}$ 权重和历史 KV Cache 完整搬进片上 SRAM 一遍。Batch=1 时仅读权重就要 $32.5 / 1800 \\approx 18.1\\text{ ms}$（约 55 tok/s），Tensor Core 利用率不到 0.5%；随着上下文 $L_{\\text{ctx}}$ 变长，KV 读取流量还会进一步拉低 Decode 的算术强度：',
          ],
          formula: {
            latex:
              'I_{\\text{prefill}} \\approx \\frac{2\\,B\\,L_{\\text{in}}}{b_w}, \\qquad I_{\\text{decode}}(B, L_{\\text{ctx}}) \\approx \\frac{2\\,B\\,P_{\\text{act}}}{P_{\\text{act}}\\,b_w + B\\,L_{\\text{ctx}}\\,\\text{KV}_{\\text{tok}}}',
            caption:
              'Prefill 与 Decode 的算术强度（FLOPs/Byte）：当长上下文使 $B L_{\\text{ctx}} \\text{KV}_{\\text{tok}}$ 逼近权重体积 $P_{\\text{act}} b_w$ 时，盲目加大 Batch 也拉不高 Decode 的算术强度。',
          },
          callout: {
            type: 'quant',
            title: '白板心算 70B-FP8 单条输出速度上限',
            body: 'Llama-3.3-70B-FP8 权重约 $70.6\\text{ GB}$。在带宽 $1.8\\text{ TB/s}$ 的 RTX PRO 6000 上，Batch=1 每步仅搬运权重至少耗时 $70.6 / 1800 \\approx 39.2\\text{ ms}$，算上 KV 读取和调度开销，单条流式速度天然封顶在 **22–25 tok/s**。想突破这个物理天花板，只能靠减权重体积（W4A16/NVFP4）或一次读权重验证多 Token（投机解码）。',
          },
        },
        {
          id: 'critical-batch-size',
          heading: '两道上限：临界批大小 B* 与 KV 显存容量天花板',
          paragraphs: [
            '为了把 Decode 推到算力饱和区，需要加大批大小 $B$ 直到跨过 **临界批大小 $B^*$**。有一个很实用、但新手常算错的结论：权重和算力同步从 BF16 换到原生 FP8 时，$b_w$ 减半、$F_{\\text{peak}}$ 翻倍，$B^*$ 其实不变（都在 278 左右）；而只把权重压成 W4A16、仍用 FP16 Tensor Core 算时，$B^*$ 会缩小 4 倍到约 70，小 Batch 就能提前吃满算力。',
            '现实里系统往往还没凑到 $B^*$，就先撞上第二道墙——**KV 显存容量上限 $B_{\\max}^{\\text{KV}}$**。单卡扣除权重和运行时开销后剩下的显存决定了能同时驻留多少条上下文；如果 $B_{\\max}^{\\text{KV}} < B^*$，说明这张卡在当前上下文长度下永远喂不饱 Tensor Core，必须靠 FP8 KV、GQA/MLA 或前缀复用把并发窗口撑大。',
          ],
          formula: {
            latex:
              'B^*_{\\text{linear}} = \\frac{b_w}{2} \\cdot \\frac{F_{\\text{peak}}}{B_{\\text{mem}}}, \\qquad B_{\\max}^{\\text{KV}} = \\left\\lfloor \\frac{M_{\\text{usable}} - W - M_{\\text{runtime}}}{L_{\\text{avg}} \\cdot 2\\,L\\,n_{\\text{kv}}\\,d_h\\,b_{\\text{kv}}} \\right\\rfloor',
            caption:
              '左式给出线性层吃满算力所需的临界批大小 $B^*$，右式给出显存池允许的最大并发序列数 $B_{\\max}^{\\text{KV}}$。',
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
                '$\\approx 105$ 条序列（96GB 显存余量更大）',
              ],
              [
                '**Google Colab L4 (24GB Ada)**',
                '24 GB GDDR6 / $0.30\\text{ TB/s}$',
                '$485\\text{ TFLOPS}$ / $1617$',
                '$\\approx 808\\text{ tok}$',
                '32B OOM（适跑 7B–14B）',
                '高拐点卡：极易受限显存带宽',
              ],
            ],
          },
        },
        {
          id: 'sla-goodput-pareto',
          heading: '为什么裸吞吐会骗人：TTFT、TPOT、P99 ITL 与 Goodput',
          paragraphs: [
            '线上服务要拆开看四个指标：TTFT 是首字等待时间（排队 + Prefill）；**ITL** 是相邻两个输出 Token 之间的真实间隔；**TPOT** 是 Decode 阶段平均每 Token 耗时。问题在于平均 TPOT 很容易藏住卡顿：100 个 Token 里只要有 99 步是 19.5 ms、第 37 步被长 Prefill 卡住 372 ms，平均 TPOT 才 23.1 ms，但用户在屏幕上看到的是实打实的半秒停顿。',
            '因此在线评测必须用 **Goodput** 替代裸吞吐——只统计那些同时满足 TTFT 上限和 P99 ITL 上限的有效请求数。把批大小盲目拉高确实能让 `tok/s` 很好看，可一旦排队拉爆 TTFT 或卡顿拉爆 P99 ITL，Goodput 会直接掉回个位数。',
          ],
          formula: {
            latex:
              '\\text{TPOT}_r = \\frac{T_{\\text{E2E},r} - \\text{TTFT}_r}{\\max(L_{\\text{out},r} - 1,\\; 1)}, \\qquad \\text{Goodput}(\\tau_{\\text{TTFT}}, \\tau_{\\text{ITL}}) = \\frac{1}{T_{\\text{wall}}} \\sum_{r=1}^{N} \\mathbb{I}\\!\\Big(\\text{TTFT}_r \\le \\tau_{\\text{TTFT}} \\;\\wedge\\; \\text{ITL}_{r,\\text{P99}} \\le \\tau_{\\text{ITL}}\\Big)',
            caption:
              'SLA Goodput 过滤掉超时和严重卡顿的无效吞吐，用来衡量系统在延迟约束下的真实服务能力。',
          },
          callout: {
            type: 'warning',
            title: '实测案例：同样 290+ tok/s，为什么有效服务能力差了 5 倍？',
            body: '在 Lab 4.1 的混合负载里，未切块的 Continuous Batching 跑出了 **290.7 tok/s**，和 Chunked Prefill（**298.6 tok/s**）几乎没差别；但它被长 Prompt 抢占拖出 **372.0 ms** 的 P99 ITL（超出 100 ms SLA），导致 Goodput 跌到 **0.61 req/s**，只有 Chunked Prefill（**3.32 req/s**）的不到五分之一。',
          },
          code: {
            lang: 'python',
            filename: 'serving_sla_model.py',
            caption: '25 行 Python 估算临界批大小 B*、KV 并发上限与不同 Batch 下的理论 TPOT',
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
          heading: '三类真实线上负载：短对话、多轮 Agent 与长 CoT 推理',
          paragraphs: [
            '早期评测只用 ShareGPT 那种几百字的短对话，放到今天会严重失真。现在线上流量大头集中在两类相反的负载：**多轮工具调用 Agent / 长文档 RAG**（输入几万字、前缀重合率 70%–95%，只吐一两百字）和 **DeepSeek-R1 这类长 CoT 推理**（输入几百字，一口气吐出 4K–16K 思维链）。',
            '这两类负载打在 GPU 上的位置完全不同：Agent 容易被重复 Prefill 打爆 TTFT 并拖垮同卡 Decode，长 CoT 则会把 KV 显存池撑满并受困于 Decode 带宽。后面 6 节课的优化技术，本质上就是分别针对下表里的瓶颈对症下药：',
          ],
          table: {
            headers: [
              '典型工作负载',
              '输入 / 输出长度特征',
              '主要物理瓶颈',
              '最敏感 SLA 风险',
              '对应 Mod 4 优化手段',
            ],
            rows: [
              [
                '**交互式短对话（Chat）**',
                '$L_{\\text{in}} \\sim 256$, $L_{\\text{out}} \\sim 256$',
                '小 Batch Decode 权重带宽 + CPU 调度开销',
                'P99 ITL 卡顿与单流速度慢',
                'Continuous Batching (4.2) · CUDA Graph (4.7) · Speculative/MTP (4.5)',
              ],
              [
                '**多轮 Agent / 长 RAG**',
                '$L_{\\text{in}} \\sim 4\\text{K–}64\\text{K}$, $L_{\\text{out}} \\sim 128\\text{–}512$（$L_{\\text{in}} \\gg L_{\\text{out}}$）',
                'Prefill 算力抢占 + 重复前缀重算 + KV 碎片',
                'TTFT 排队飙升 + 混布拖垮 Decode P99 ITL',
                'Chunked Prefill (4.2) · RadixAttention / FlashInfer Cascade (4.3) · 偏 P 的 PD 分离 (4.6)',
              ],
              [
                '**长 CoT 推理 / GRPO Rollout**',
                '$L_{\\text{in}} \\sim 512\\text{–}2\\text{K}$, $L_{\\text{out}} \\sim 2\\text{K–}16\\text{K}$（$L_{\\text{out}} \\gg L_{\\text{in}}$）',
                'KV Cache 容量上限 + 权重与 KV 联合 HBM 带宽',
                '长尾请求占坑触发 Preemption + 端到端等待久',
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
            '核算 RTX PRO 6000 (96GB) BF16 拐点 `279.0 F/B`、W4A16 临界批大小 $B^* = 70$，以及 Llama-3-70B BF16 (OOM) vs FP8/W4A16 (FIT) 显存账本',
            '内嵌 4 联 `matplotlib` 仪表盘与 10 项自动化 `assert`（含实测带宽严格 $\\le$ 物理峰值校验）',
          ],
          ablationTip:
            '调节 `#@param DECODE_BATCH`（`1 → 128`）与 `PRECISION`（`bf16 / fp8 / w4a16`），对比切换 `TARGET_GPU_KEY`（`rtx_pro_6000` vs `l4`）时红蓝工作点跨过 Ridge Point 的位置变化。',
          goal: '在 Colab Ultra 一键实测 GPU 算力与 HBM 带宽上限，把实测点叠加在 Roofline 理论折线上，建立 Prefill vs Decode 瓶颈与临界批大小 $B^*$ 的直观数值感。',
          expectedSignal:
            '输出 4 联 Roofline 仪表盘与多卡部署矩阵，验证小 Batch Decode 落于深 Memory-Bound 区及 `B*(W4A16)` 缩小 4× 的规律。',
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
            '实时加载 `Qwen/Qwen2.5-0.5B` 测出 1024-token Prefill 与单步 Decode 的真实延迟倍率达 **`29.87×`**',
            '用实测参数校准调度器，印证裸吞吐接近的两个策略（`290.7` vs `298.6 tok/s`）在 SLA Goodput 上相差 **5.44×（`0.61` → `3.32 req/s`）**',
            '内嵌 3 张 `matplotlib` 图（Prefill/Decode 阶梯图、三策略 GPU 槽位 Gantt 图与 Budget Pareto 前沿）',
          ],
          ablationTip:
            '把 `#@param ITL_P99_SLA_MS` 从 `250.0` 逐步收紧到 `80.0`，并调高 `LONG_PROMPT_RATIO`（`0.05 → 0.50`），观察裸吞吐几乎不变但未切块策略的 Goodput 迅速跌落。',
          goal: '将真实的 `Qwen2.5` 两阶段延迟测量与 SLA Goodput 建模打通，用实测数据破除「只看裸吞吐」的误区。',
          expectedSignal:
            '测出 Prefill/Decode 耗时倍率，并输出 Static（`0.17 req/s`）、Continuous（`0.61 req/s`）与 Chunked-512（`3.32 req/s`）的 SLA 对比图与 13 项 `assert` 全绿。',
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
            '代入 $B^* = \\frac{b_w F_{\\text{peak}}}{2 B_{\\text{mem}}}$：FP8 下 $b_w=1, F_{\\text{peak}}=1000$，得 $B^* \\approx 278$；BF16 下 $b_w=2, F_{\\text{peak}}=500$，同样得 $B^* \\approx 278$。权重减半正好抵消了 Tensor Core 算力翻倍，不过 FP8 的单步延迟减半、绝对吞吐翻倍。',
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
            'TPOT 是整条回复的平均每 Token 耗时，几次长达 $300\\text{–}500\\text{ ms}$ 的 Prefill 抢占会被上百个 $20\\text{ ms}$ 正常步平均稀释掉；只有 P99 ITL 能直接暴露单步卡顿（Generation Stall）。',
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
            '权重搬运成本可以靠增大 $B$ 均摊，但每条序列独享的 KV Cache 读取量随 $B$ 同步放大。当 $B L_{\\text{ctx}} \\text{KV}_{\\text{tok}} \\gg P_{\\text{act}} b_w$ 时，Attention 退化为 $I \\approx 2/b_{\\text{kv}}$ 的纯访存瓶颈，继续增大 $B$ 也没法跨过拐点。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook（你的原资料）',
          location: '第 68 & 70 讲 · Prefill 与 Decode 差异、TTFT / TPOT 与吞吐 SLA',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68',
          level: 'L1',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 18,
          isUserSource: true,
          prerequisite: '已完成 Mod 1 Roofline 与 KV Cache 概念',
          readGuide: '连读第 68 讲（两阶段物理本质差异）与第 70 讲（TTFT、ITL/TPOT、总吞吐与 Goodput 指标定义），重点看单请求延迟与系统总吞吐的天然张力。',
          note: '进入 Mod 4 推理优化主战场最清晰的第一块敲门砖。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 单集精讲 · ZOMI酱',
          location: '大模型推理 Prefill 和 Decode 阶段详解（19 分钟 · 5.9 万播放）',
          url: 'https://www.bilibili.com/video/BV1nHqgYFEcq',
          level: 'L1',
          format: 'video',
          qualityScore: 4.8,
          estimatedMinutes: 19,
          isUserSource: false,
          prerequisite: '了解自回归逐 token 生成过程',
          readGuide: '重点看 Prefill（GEMM 计算受限）与 Decode（GEMV 显存带宽受限）的矩阵形状可视化，可加看同 UP 主显存账单单集（BV1Rc411S7jj）。',
          note: '节奏明快、画面直观，19 分钟把推理两阶段刻进直觉。',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra（本地 PDF · 你的原资料）',
          location: '第 3.1–3.2 & 8.1 节 · 持续到达负载、Agent 多轮特征与推理执行账本（PDF 第 84 & 327 页）',
          url: '/local-pdfs/AI-Infra-Book.pdf#page=327',
          pdfPage: 327,
          level: 'L2',
          format: 'pdf',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: true,
          prerequisite: '已理解 TTFT / TPOT 基本定义',
          readGuide: '先读第 8.1 节（p.327）单请求与批处理 Roofline 边界，再回看第 3.1–3.2 节（p.84–96）排队论效应与多轮 Agent/长思考链（CoT）如何彻底改写输入输出比。',
          note: '2026 推理负载建模的定量标杆章节，深刻揭示「脱离 SLA 谈吞吐毫无意义」。',
        },
        {
          sourceId: 'jax-scaling-book',
          sourceTitle: 'How to Scale Your Model（Google DeepMind Scaling Book）',
          location: 'All About Transformer Inference（推理 Roofline、KV 带宽与延迟-吞吐 Pareto）',
          url: 'https://jax-ml.github.io/scaling-book/inference/',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: '完成 Scaling Book Roofline 章节',
          readGuide: '精读 Prefill 与 Decode 各自的 T_math vs T_comms 推导、Batch Size 增大后延迟-吞吐拐点图，以及为何长上下文最终会从权重带宽受限转向 KV 带宽受限。',
          note: '英文世界推理第一性原理数学模型写得最透彻的一章。',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering（双语站 · 你的原资料）',
          location: '第 16 章 · 大规模推理的性能分析、调试与调优',
          url: 'https://aispe.notlate.cn/chapters/ch16/',
          level: 'L2',
          format: 'article',
          qualityScore: 4.9,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: '了解 TTFT/TPOT/P99 尾延迟概念',
          readGuide: '重点看真实线上推理的 SLA Goodput 指标定义、P99 尾延迟归因方法以及推理 Profiling 诊断流程。',
          note: '把理论 SLA 指标衔接到生产环境可观测性与排障实战。',
        },
        {
          sourceId: 'ai-infra-guide',
          sourceTitle: 'AIInfraGuide（你的原资料）',
          location: '模块四 · 第 1.1 节 LLM 推理基础（核心指标与面试高频速查）',
          url: 'https://caomaolufei.github.io/AIInfraGuide/inference/%E6%A8%A1%E5%9D%97%E5%9B%9B-%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96/%E7%AC%AC1%E7%AB%A0-llm%E6%8E%A8%E7%90%86%E5%9F%BA%E7%A1%80/11-llm%E6%8E%A8%E7%90%86%E5%9F%BA%E7%A1%80',
          level: 'L3',
          format: 'article',
          qualityScore: 4.3,
          estimatedMinutes: 15,
          isUserSource: true,
          prerequisite: '已读完 L2 定量章节',
          readGuide: '作为复盘 Checklist 快速自检是否能脱口而出 TTFT/TPOT/ITL/Goodput 的计算口径与优化抓手。',
          note: '适合学完一课后快速对齐大厂 AI Infra 岗位考察重点。',
        },
        {
          sourceId: 'paper-arxiv',
          sourceTitle: '原始论文 · DistServe Goodput 定义（Zhong et al., OSDI 2024）',
          location: 'arXiv:2401.09670 · Section 2（为何传统吞吐指标会掩盖 SLA 违约）',
          url: 'https://arxiv.org/abs/2401.09670',
          level: 'L4',
          format: 'paper',
          qualityScore: 4.9,
          estimatedMinutes: 20,
          isUserSource: false,
          prerequisite: '已理解 TTFT 与 TPOT 的冲突关系',
          readGuide: '本课只需跳读 Section 2（Goodput 形式化定义与 Figure 1–3），把 PD 分离的完整设计留到第 4.6 课再精读。',
          note: '将 Goodput（同时满足 TTFT 与 TPOT SLA 的有效请求速率）确立为行业统一评估标准的代表作。',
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
        '解决队头阻塞与长 Prompt 抢占停顿：拆解 Sarathi-Serve 与 vLLM V1 的统一 Token 预算调度',
      readingMinutes: 16,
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
        '15 个用户正在以 20 ms/tok 顺滑看流式输出，第 16 个用户发来一段 4K 字 RAG 文档，结果所有人屏幕同时卡住将近 0.4 秒——这就是很多团队刚上线 Continuous Batching 时踩到的第一个坑。这节课按 Static → Continuous → Chunked Prefill 的演进拆清楚原因，并用 Lab 4.1 实测展示如何把 P99 ITL 从 372 ms 压到 54 ms。',
      oldVsNew: {
        oldTitle: '旧做法：Static Batching 静态凑批，以及 vLLM V0 的非切块迭代调度',
        oldDesc:
          'Static Batching 强迫整批请求同进同出，产生大量 Padding 和队头阻塞；第一代 Continuous Batching（vLLM V0）虽能迭代级进出，但仍把 Prefill 和 Decode 分成互斥步，一条 4K 长 Prompt 就会把在途 Decode 用户整体冻结数百毫秒。',
        newTitle: '现代做法：统一 Token 预算的 Continuous + Chunked Prefill（Sarathi / vLLM V1）',
        newDesc:
          '不再区分独立的 Prefill/Decode 步：每次前向固定一个 `token_budget`（如 512），优先给活跃 Decode 各留 1 个 Token，剩余预算切给待执行的 Prefill Chunk 混批同跑，同时稳住 P99 ITL 和吞吐。',
        whyChanged:
          '线上流量混杂了 256 字闲聊和 4K–32K 长文档 RAG，只有把长 Prefill 切片化并塞进 Memory-Bound 的 Decode 步里同跑，才能同时守住 TTFT、P99 ITL 与高算力利用率。',
      },
      sections: [
        {
          id: 'static-batching-pathology',
          heading: 'Static Batching 的三重浪费：凑批等待、双向 Padding 与队头阻塞',
          paragraphs: [
            '早期推理把 $B$ 条请求塞成规则张量 `[B, L_max]` 同步跑到结束。但 LLM 请求长度差异极大——同一批里既有 128 字提问 + 30 字回复，也有 4096 字 RAG + 512 字总结。早到的请求要干等凑批，短 Prompt 要补左/右 Padding，更糟的是已经吐出 `<EOS>` 的短请求释放不了槽位，被迫陪着最长序列一直空转（**队头阻塞**）。',
            '在 Lab 4.1 的 48 条混合负载（75% 短对话 + 25% 2K–4K RAG）里，Static Batching（$B=8$）白算了 **84,916 个无效 Padding Token**，P50/P99 TTFT 拖到 11.5 s / 22.0 s，MFU 只有 16.7%，SLA Goodput 低到 **0.17 req/s**。',
          ],
          formula: {
            latex:
              '\\text{PadWaste}_{\\text{static}} = \\sum_{i=1}^{B} \\Big[(\\max_j L_{\\text{in},j} - L_{\\text{in},i}) + (\\max_j L_{\\text{out},j} - L_{\\text{out},i})\\Big]',
            caption:
              'Static Batching 在输入和输出两端同时受木桶效应拖累，单条长尾请求就会拖垮整个批次的槽位效率。',
          },
        },
        {
          id: 'continuous-batching-and-stall',
          heading: 'Continuous Batching 消除了 Padding，但引入了「生成卡顿」',
          paragraphs: [
            '**Continuous Batching（Orca / vLLM V0）** 把调度粒度从请求级细化到单步迭代级：哪条请求吐出 `<EOS>`，下一步立刻腾槽位给等待队列的新请求；同时把所有活跃 Token 拼成平铺张量 `[total_tokens, d_model]` 送入线性层，仅在 Attention 处按各自长度计算，直接把 Padding 清零。',
            '但未切块的 Continuous Batching 在混合负载下有个棘手毛病：默认 Prefill 优先时，一旦进来一条 4K 长 RAG，引擎必须停掉所有在途 Decode 独占 GPU 算完整个 Prefill。在 Lab 4.1 中，这一脚刹车直接把 15 个在途用户的 **P99 ITL 砸到 372.0 ms**，Goodput 掉回 **0.61 req/s**；反过来若改 Decode 优先，新请求又会被长久饿死。',
          ],
          callout: {
            type: 'warning',
            title: '为什么 Prefill 优先 vs Decode 优先在 vLLM V0 里怎么调都两难？',
            body: '因为一整段 4K–16K Prefill 是不可打断的原子操作，耗时动辄几百毫秒。只要不把它切小，调度器无论偏向哪边，要么牺牲在途用户的流式流畅度，要么牺牲新用户的首字响应。',
          },
        },
        {
          id: 'chunked-prefill-piggybacking',
          heading: 'Chunked Prefill：让长 Prompt 搭 Decode 的算力便车',
          paragraphs: [
            'Sarathi-Serve 和 **vLLM V1** 的解法非常干脆：每次 GPU 前向设一个固定的 `token_budget`（例如 512）。调度器先给所有在途 Decode 请求各留 1 个 Token（共 $N_{\\text{dec}}$ 个），再把剩余预算 $C_{\\text{pref}} = B_{\\text{tok}} - N_{\\text{dec}}$ 分给待计算的 Prefill 切块，两者拼进同一个 **Hybrid Batch** 一起前向。',
            '这里妙在 **算力搭便车（Piggybacking）**：小 Batch Decode 本来就要把整份模型权重从显存读一遍，算力几乎闲着；往这步里顺手塞进几百个 Prefill Token，权重依然只读这一遍。只要 $N_{\\text{dec}} + C_{\\text{pref}}$ 没大幅越过临界批大小 $B^*$，单步耗时基本稳在几十毫秒内，既吃满了闲置算力又锁死了 ITL 上界。',
          ],
          formula: {
            latex:
              'T_{\\text{hybrid}}(N_{\\text{dec}}, C_{\\text{pref}}) \\approx \\max\\!\\left(\\frac{W + \\text{KV}_{\\text{read}}}{B_{\\text{mem}}},\\; \\frac{2\\,P_{\\text{act}}\\,\\big(N_{\\text{dec}} + C_{\\text{pref}}\\big)}{F_{\\text{peak}}}\\right) + T_{\\text{attn}}, \\qquad N_{\\text{dec}} + C_{\\text{pref}} \\le B_{\\text{tok}}',
            caption:
              '混批单步延迟模型：把总预算 $B_{\\text{tok}}$ 控制在临界批大小 $B^*$ 附近，Prefill 切块的计算就能隐藏在 Decode 读权重的耗时里。',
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
            title: '看懂 Token Budget 的双向悬崖',
            body: '在 SLA 约束（$\\text{TTFT} \\le 2500\\text{ ms},\\; \\text{P99 ITL} \\le 100\\text{ ms}$）下，`budget=512` 将 P99 ITL 压低 **6.89×（372.0 → 54.0 ms）**，Goodput 升到 **3.32 req/s**。但预算不能乱调：设太小（`128`）会拖慢长 Prompt 进度让 P50 TTFT 反弹到 311.3 ms；设太大（`1024`）又让单步踩过 100 ms 红线（106.6 ms），Goodput 立刻跌回 0.62 req/s。',
          },
        },
        {
          id: 'vllm-v1-unified-scheduler',
          heading: 'vLLM V1 统一调度循环，以及切块的隐性代价',
          paragraphs: [
            'vLLM V1 重写调度器时做了一个很干净的抽象：不再维护两套 `prefill_queue` 和 `decode_queue`，每条请求只用整数 `num_computed_tokens` 记进度，每步调度输出就是一张字典 `num_scheduled_tokens[req_id]`。这样 Chunked Prefill、Prefix Caching 和 Speculative Decoding 全都落在同一条代码路径上。',
            '切块也有真实代价——**Attention 阶段会重复读取前序块的 KV**。一段长度为 $L$ 的 Prompt 切成 $k$ 块后，第 $j$ 块做因果注意力必须把前面 $j-1$ 块的 KV 全读一遍，累计 KV 读取量放大到约 $(k+1)/2$ 倍。遇到 32K–128K 超长 Prompt 且严控 TTFT 时，单卡切块会碰到瓶颈，这就引出了 4.6 节的 PD 分离架构。',
          ],
          code: {
            lang: 'python',
            filename: 'vllm_v1_unified_scheduler.py',
            caption: 'vLLM V1 统一 Token 预算调度核心循环（20 行代码统一 Decode 与 Chunked Prefill）',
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

    # 2. 剩余预算顺手接纳等待队列新请求（Piggybacking 搭便车）
    while waiting_reqs and budget_left > 0 and len(running_reqs) < max_seqs:
        req = waiting_reqs[0]
        # 若命中 Prefix Cache，req.num_computed_tokens 直接从命中长度起跳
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
          '点击「播放」或「步进」，对比三种调度器在 4K 长请求 + 256 短请求混合流下的 GPU 槽位 Gantt 图：注意中间行（Continuous 非切块）出现的大段橙色 Decode Stall，再把 Chunk Token Budget 从 2048 调低到 512，观察 P99 ITL 如何快速压平。',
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
            'Chunked Prefill（`budget=512`）将 P99 ITL 卡顿削减 **`6.89×`（`372.0 → 54.0 ms`）**，消除 Static `84,916` 个 Padding Token 并将 Goodput 从 `0.61` 提升至 **`3.32 req/s`**',
            '包含 5 处 `# ★ 重点` 逐行拆解、GPU 槽位 Gantt 甘特图与 `budget=128..2048` 悬崖 Pareto 曲线',
          ],
          ablationTip:
            '将 `#@param TOKEN_BUDGET` 从 `512` 调大到 `2048`（逼近非切块行为），再对比调小到 `128`，观察 P99 ITL 突破 `ITL_P99_SLA_MS=100ms` 红线与过小切块拖慢 TTFT 的双向权衡。',
          goal: '一键在 Colab L4/A100 跑通三代推理调度器对比，直观绘制长 Prompt 抢占导致的 Generation Stall 与 Token Budget 甜点区间。',
          expectedSignal:
            '输出 3 张图表及 13 项 `assert` 全绿，验证 `budget=512` 下 `372.0 → 54.0 ms` P99 ITL 压降与 `3.32 req/s` Goodput 峰值。',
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
            '独立隔离 `vllm` 安装守卫（不重装 Colab 原生 PyTorch），在真机上对比关闭与开启 `--enable-chunked-prefill`（`budget=512`）的延迟表现',
            '四路消融（`Baseline → APC → Chunked512 → N-gram Spec`）吞吐 `1235.1 → 1873.4 tok/s`（**`1.52×`**）、P99 ITL **`51.0 → 19.4 ms`**',
            '内置 Colab L4 (24GB) vs A100 (40/80GB) 并发容量矩阵与可直接复制的 vLLM V1 / SGLang 启动命令',
          ],
          ablationTip:
            '修改 `#@param COLAB_MODEL_ID`（`Qwen2.5-1.5B-Instruct` → `Qwen2.5-7B-Instruct-AWQ`）与 `GPU_TIER_GB`（`24.0 / 40.0 / 80.0`），观察真实引擎开启 Chunked Prefill 后的尾延迟变化。',
          goal: '在隔离的 Colab GPU 引擎环境中用真实 `vllm` 复现 Chunked Prefill + APC 组合消融，对照验证仿真结论。',
          expectedSignal:
            '生成四路消融对比柱状图与 7 项 `assert` 全绿（无 GPU 环境下自动走透明 Roofline 校验路径，Colab CUDA 下直跑 `vllm.LLM`）。',
        },
        {
          tier: 'mac',
          title: '本地 Pytest 回归不变量校验（test_mod4.py · Lab 4.1 用例）',
          filePath: 'labs/04_inference_opt/test_mod4.py',
          command: 'labs/.venv/bin/pytest labs/04_inference_opt/test_mod4.py -k "4_1" -v',
          goal: '保留本地快速回归测试，验证 Chunked Prefill 严格压低 P99 ITL、消除 Padding 浪费并抬升 Goodput。',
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
            '这就是算力搭便车（Compute Piggybacking）：读一次权重服务 $N_{\\text{dec}}$ 个 Token 还是 $N_{\\text{dec}} + C_{\\text{pref}}$ 个 Token，权重搬运耗时是一样的。只要总 Token 数没明显越过硬件拐点，新增计算几乎被读权重时间盖住。',
        },
        {
          question:
            '在 Lab 4.1 的 `token_budget` 扫描实验中，为什么当 `budget` 调得过小（例如 `128`）时 P50 TTFT 反而从 55.7 ms 恶化到了 311.3 ms？',
          options: [
            '过小的 `budget` 导致每个长 Prompt 被切分成过多细碎小块，不仅需要排队等待更多 Decode 轮次才能吐出首字，还因每块重复读取前序块 KV 放大了 Attention 访存与内核启动开销',
            '因为 `budget=128` 会导致模型产生大量 Padding Token',
            '因为 GPU 硬件不支持小于 256 的矩阵尺寸',
            '因为过小的 `budget` 会禁用 KV Cache',
          ],
          answerIndex: 0,
          explanation:
            '切得太碎既吃不满单步剩余算力，又会把长 Prompt 拆成过多轮次拉长首字时间，同时 Attention 重复读历史 KV 放大约 $(k+1)/2$ 倍，所以 `token_budget` 通常要落在 256–1024 的平衡区。',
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
            'Continuous Batching 消除了 Padding 浪费，所以平均吞吐已很高；但它没拆小长 Prefill，周期性卡顿导致多数请求违背 P99 ITL SLA，算进 Goodput 时大多被判无效。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook（你的原资料）',
          location: '第 74 & 77 讲 · Continuous Batching 与 Chunked Prefill 原理',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/74',
          level: 'L1',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: '理解静态批处理的 Padding 浪费与木桶效应',
          readGuide: '连读第 74 讲（Iteration-level 调度插队）与第 77 讲（Chunked Prefill 把长 Prompt 切块搭便车，消除 Decode 抖动）。',
          note: '配合本站 BatchingSchedulerSim 同步拖拽 Chunk Budget，15 分钟吃透调度演进。',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra（本地 PDF · 你的原资料）',
          location: '第 8.2 节 · 批处理与请求调度（PDF 第 330–337 页）',
          url: '/local-pdfs/AI-Infra-Book.pdf#page=330',
          pdfPage: 330,
          level: 'L2',
          format: 'pdf',
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: '已读 L1 连续批处理与分块预填充概念',
          readGuide: '精读第 330–337 页的四请求时间线推导，并完成第 337 页的「练习 8-2：由输出间隔限制（ITL SLA）反推最大 Prefill 分块大小」。',
          note: '少有的给出 Chunked Prefill 精确时间线与分块上限推导的量化教材。',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'vLLM 官方技术博客（2025）',
          location: 'vLLM V1: A Major Upgrade to vLLM\'s Core Architecture（统一分块调度器）',
          url: 'https://blog.vllm.ai/2025/01/27/v1-alpha-release.html',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: '了解 Continuous Batching 与 Chunked Prefill 基本原理',
          readGuide: '重点读「Simple, Modular Scheduler」一节：vLLM V1 彻底取消了 Prefill Batch 和 Decode Batch 的二分法，改用统一的 `num_scheduled_tokens` 字典对所有请求一视同仁。',
          note: '掌握 2025–2026 现代推理调度器最核心的架构范式转变。',
        },
        {
          sourceId: 'ai-infra-guide',
          sourceTitle: 'AIInfraGuide（你的原资料）',
          location: '模块四 · 第 2.4 节 Chunked Prefill 与统一调度',
          url: 'https://caomaolufei.github.io/AIInfraGuide/inference/%E6%A8%A1%E5%9D%97%E5%9B%9B-%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96/%E7%AC%AC2%E7%AB%A0-%E6%8E%A8%E7%90%86%E5%BC%95%E6%93%8E%E6%A0%B8%E5%BF%83%E6%8A%80%E6%9C%AF/24-chunked-prefill-%E4%B8%8E%E7%BB%9F%E4%B8%80%E8%B0%83%E5%BA%A6',
          level: 'L2',
          format: 'article',
          qualityScore: 4.4,
          estimatedMinutes: 15,
          isUserSource: true,
          prerequisite: '了解 Continuous Batching',
          readGuide: '重点看 `max_num_batched_tokens` 与 `max_num_seqs` 在 vLLM 线上配置里的协同制约关系。',
          note: '简明扼要的中文工程调参补充读物。',
        },
        {
          sourceId: 'nano-vllm-and-mini-sglang',
          sourceTitle: 'mini-sglang & nano-vllm 调度器核心源码',
          location: 'sgl-project/mini-sglang · python/minisgl/scheduler/scheduler.py',
          url: 'https://github.com/sgl-project/mini-sglang/blob/main/python/minisgl/scheduler/scheduler.py',
          level: 'L3',
          format: 'code',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: '已运行本站 lab4_1_continuous_batching_chunked_prefill.py',
          readGuide: '逐行精读 `mini-sglang` 的 `scheduler.py` 与 `prefill.py`（chunk 切分逻辑），对比 `GeeeekExplorer/nano-vllm` 的 `nanovllm/engine/scheduler.py`（约 80 行核心代码），体会生产级 Overlap 调度循环。',
          note: '不到 300 行真代码看清现代推理引擎调度器全貌。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 单集精讲 · NVIDIA 英伟达官方技术分享',
          location: 'KV Cache Reuse 和 Chunked Prefill 在 MLA 上的实现与优化（46 分钟）',
          url: 'https://www.bilibili.com/video/BV1yQGx62EfN',
          level: 'L3',
          format: 'video',
          qualityScore: 4.9,
          estimatedMinutes: 46,
          isUserSource: false,
          prerequisite: '已理解 Chunked Prefill 基本原理与 MLA 架构',
          readGuide: '前半段看 Chunked Prefill 如何用混合批处理同时稳住 ITL 与拉满计算单元，后半段看 MLA 场景下分块计算与缓存复用的工程细节；想先 15 分钟速通连续批处理可先看 BV1gEVdzRETm。',
          note: 'NVIDIA 一线工程团队的中文深度单集。',
        },
        {
          sourceId: 'paper-arxiv',
          sourceTitle: '原始论文 · Sarathi-Serve（Agrawal et al., OSDI 2024）',
          location: 'arXiv:2403.02310 · Taming Throughput-Latency Tradeoff with Sarathi-Serve',
          url: 'https://arxiv.org/abs/2403.02310',
          level: 'L4',
          format: 'paper',
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: '已完成 lab4_1 对比实验，理解为何 vLLM V0 的 Prefill 抢占会拉爆 P99 ITL',
          readGuide: '精读 Section 3（Generation Stall 实测归因）与 Section 4（Chunked-Prefills + Stall-Free Scheduling 搭便车原理及 Figure 5–6），跳过集群基线细节。',
          note: 'Chunked Prefill 成为 vLLM V1 与 SGLang 默认标配的奠基论文。',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.3: KV Cache 显存管理
    // =========================================================================
    {
      id: 'mod4-paged-radix-kv',
      moduleId: 'mod4',
      number: '4.3',
      title: 'KV Cache 显存管理：PagedAttention 分页与 SGLang RadixAttention 前缀复用',
      subtitle:
        '用操作系统虚拟内存分页、Copy-on-Write 与前缀树 LRU 缓存压平碎片，再用 FlashInfer 消掉共享前缀的重复读取',
      readingMinutes: 18,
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
        '算完权重发现 96GB 卡明明还剩 50 多 GB 显存，为什么并发刚拉到 20 就报 OOM？多轮 Agent 对话每轮都带着同一份 4K System Prompt，为什么首字延迟还要每次重算？这节课从 PagedAttention 块表与 CoW 讲到 SGLang Radix 树和 FlashInfer Cascade Attention。',
      oldVsNew: {
        oldTitle: '旧做法：按 max_seq_len 预分配连续 KV 显存，每条请求重算全部前缀',
        oldDesc:
          '早期引擎一收到请求就按 `max_model_len` 预留连续显存，60%–80% 以上空间被内部和外部碎片吃掉；请求结束立刻丢弃 KV，下一条带相同 System Prompt 的请求只能从头重算。',
        newTitle: '现代做法：PagedAttention 物理块池 + RadixAttention 前缀树 + FlashInfer 分层归约',
        newDesc:
          '按 16 Token 固定块动态映射到非连续物理显存，并行采样靠 `ref_cnt` 做 Copy-on-Write；结束后的 KV 留在 Radix 树里供后续请求零拷贝复用，缺显存时只淘汰无活跃引用的 LRU 叶子节点。',
        whyChanged:
          '32K–128K 长上下文和多轮 Agent 场景里，KV Cache 常常比权重更占显存，而且 70%–95% 输入前缀是重复的——管好 KV 块池相当于直接放大可用显存并砍掉大部分 Prefill。',
      },
      sections: [
        {
          id: 'kv-fragmentation-anatomy',
          heading: 'KV 显存是怎么被碎片吃光的？',
          paragraphs: [
            '先算笔账：Qwen2.5-32B（64 层、8 KV Head、$d_h=128$）在 BF16 下每 Token 的 KV Cache 是 $2 \\times 64 \\times 8 \\times 128 \\times 2 = 256\\text{ KB}$。如果因为不知道用户最终要生成多长，就按 `max_model_len=32768` 预留连续显存，单条请求一进来就要锁死 **8 GB**——哪怕它只吐 128 个词就结束。',
            'vLLM（SOSP 2023）把这类浪费分成三种：预留碎片（留给未来还没生成的槽位）、**内部碎片**（按上限多申请的尾巴）和 **外部碎片**（变长请求释放后拼不起来的显存空洞）。三者加起来让早期引擎实际 KV 利用率只有 20%–38%（Lab 4.2 里短序列静态预留 2048 长度时浪费率高达 99.3%）。',
          ],
          formula: {
            latex:
              '\\text{KV}_{\\text{tok}} = 2 \\cdot L \\cdot n_{\\text{kv}} \\cdot d_h \\cdot b_{\\text{kv}}, \\qquad \\text{Internal Waste}_{\\text{paged}} \\le \\frac{B_{\\text{blk}} - 1}{L_{\\text{seq}}} \\;\\;\\Big(\\text{均值 } \\approx \\frac{B_{\\text{blk}}-1}{2\\bar{L}} < 4\\%\\Big)',
            caption:
              '按固定块大小 $B_{\\text{blk}}=16$ 分页后，外部碎片归零，每条序列最多只浪费最后一个未满块里不到 15 个 Token。',
          },
        },
        {
          id: 'paged-attention-os-vm',
          heading: 'PagedAttention：块表、引用计数与写时复制（CoW）',
          paragraphs: [
            'PagedAttention 直接借用了操作系统的虚拟内存分页：启动时把空闲显存划成统一物理块池 `[num_blocks, block_size, n_kv_heads, head_dim]`，每条序列维护一张轻量的 `BlockTable`，把逻辑块按需映射到任意物理块。并行采样（Best-of-N）或 Beam Search 分叉时，多条分支只递增共享块的 `ref_cnt`，直到某条分支往未满的共享块写入不同 Token 且发现 `ref_cnt > 1` 时，才触发 **Copy-on-Write** 复制那单个块。',
            '关键在于算子层不能先把离散块拷贝回连续显存再算——那样会把省下的带宽全吐回去。下面这段是 Lab 4.2 的块级 Online-Softmax GQA 注意力实现，直接顺着 `block_table` 原地累加，与 Dense 参考实现的最大绝对误差只有 **$5.07 \\times 10^{-7}$**（NB 4.2 中为 `2.38e-07`）：',
          ],
          code: {
            lang: 'python',
            filename: 'paged_attention_online_softmax.py',
            caption: 'Lab 4.2 核心代码：直接按 BlockTable 原地计算块级 Online-Softmax GQA 注意力',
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
        # 直接按物理块 ID 离散索引，无需 concat 连续缓冲区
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
          heading: 'SGLang RadixAttention：压缩前缀树与 LRU 叶子回收',
          paragraphs: [
            'vLLM 的 Automatic Prefix Caching（APC）对完整物理块链做哈希实现块对齐复用；SGLang 的 **RadixAttention** 更进一步，用一棵压缩基数树（Radix Tree）把所有历史 KV 块串起来。新请求进来做最长前缀匹配，匹配到边中间就做边分裂，前半段零拷贝复用，只给未命中的短后缀跑增量 Prefill；请求运行期间给路径上的节点加锁（`lock_node`）防止被误驱逐，结束后解锁但保留 KV 块。',
            '显存池满时，只按 LRU 顺序从 `lock_ref == 0` 的**叶子节点**自底向上回收，确保树根处高频共享的 System Prompt 留到最后。配套 SGLang 的 **LPM 调度策略**（`--schedule-policy lpm`）优先把命中同一前缀的等待请求聚在一起发车，在 NB 4.2 用真实 `Qwen2.5-0.5B` BPE Tokenizer 跑 10 条多轮 Agent Prompt 时，直接跳过了 55.9% 的 Prefill Token。',
          ],
          callout: {
            type: 'insight',
            title: '为什么驱逐时必须「叶子优先」，不能随便踢任意最老的节点？',
            body: '自回归注意力的因果前缀依赖是单向的：子树里每个后缀节点的 KV 都依赖上面全部祖先节点。一旦删掉根节点，整棵子树几十条对话分支全都会失效；从最冷的叶子往上剪，才能既保持树结构合法，又把复用价值最高的公共前缀留在显存里。',
          },
        },
        {
          id: 'flashinfer-paged-cascade',
          heading: '内核层最后一公里：FlashInfer 负载均衡与 Cascade Attention',
          paragraphs: [
            '有了 PagedAttention 和 RadixAttention，高并发 Decode 在内核层仍有两个麻烦：一是同批里混着 32K 长序列和 128 短序列时，按「1 序列 1 CTA」分配会让 31 个 SM 干等那 1 条长序列；二是哪怕 64 条请求在显存里只存了 **1 份** 8K System Prompt KV，普通分页内核依然会让 64 条请求各自把这段 8K KV 从 HBM 重复读 **64 遍**。',
            'FlashInfer（vLLM 与 SGLang 共同的底层注意力库）用两招解决这两个问题：先用 **Plan-Run 两阶段调度** 把长序列按 KV 拆到多个 CTA 并行归约（Split-KV）打平 SM 负载；再用 **Cascade Attention** 把 64 条请求的共享前缀部分打包成高算术强度的批量计算——共享前缀只从 HBM 读 1 遍，再和各请求独有后缀的结果用精确的 Log-Sum-Exp（LSE）在线合并。',
          ],
          table: {
            headers: [
              'KV Cache 管理与执行方案',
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
                '共享前缀层仅读 **1 次**（GEMM 化）',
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
          '先点击预设注入 2 条共享 System Prompt 的请求，再点「CoW 并行分叉」观察逻辑块表映射、物理块 RefCnt 递增与分支写入时的 CoW 复制；最后注入「无共享长文档」打满 24 块显存池，看 RadixTree 如何从 LRU 叶子节点回收同时保住共享根节点。',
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
            '用真实 **`Qwen/Qwen2.5-0.5B` BPE Tokenizer** 编码 10 条多轮 Agent / RAG Prompt 驱动 SGLang `RadixPrefixCache`，跳过 **`55.9%`** Prefill Token（关闭时为 `0.0%`）',
            '绘制 44 块物理 HBM 块分配热力图（对比连续预分配碎片）与显存池容量扫描 LRU 淘汰命中率曲线',
          ],
          ablationTip:
            '关闭 `#@param ENABLE_PREFIX_CACHING = False` 看命中率清零，再把 `BLOCK_SIZE` 从 `8` 调大到 `32` 或把 `KV_POOL_BLOCKS` 压低到 `36`，观察尾块内部碎片增加与 LRU 叶子级联驱逐。',
          goal: '从零运行 `BlockAllocator`、`BlockTable`、CoW、分页 Online-Softmax 算子与真实 BPE Token 驱动的 Radix 前缀树，打通 vLLM 与 SGLang 的 KV 显存管理实现。',
          expectedSignal:
            '输出 2 张图表（HBM 物理块碎片热力图 + Radix 命中/LRU 扫描图）及 11 项 `assert` 全绿，验证 `2.38e-07` 精度与 `55.9%` 真实前缀复用。',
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
            '在独立 Colab GPU 引擎环境中实测 vLLM 开启/关闭 `--enable-prefix-caching`（APC）在 75% 共享系统提示词下的吞吐与首字收益',
            '四路对比基线与 APC + Chunked Prefill 叠加收益（总吞吐 `1235.1 → 1873.4 tok/s`，**`1.52×`**）',
            '附带与 SGLang `--schedule-policy lpm`（RadixAttention）等价对照启动命令',
          ],
          ablationTip:
            '将 `#@param SHARED_PREFIX_RATIO` 从 `0.75` 拉低到 `0.0`（冷前缀）再拉高到 `0.90`（重度多轮 Agent），量化观察前缀复用率对 TTFT 的杠杆作用。',
          goal: '在 Colab L4/A100 真实 vLLM 引擎上验证前缀缓存对多轮共享 System Prompt 的加速效果，与 NB 4.2 手写 Radix 树相互印证。',
          expectedSignal:
            '高共享前缀比例下开启 APC 后 TTFT 明显下降、总吞吐稳步上升，7 项自动化 `assert` 全部通过。',
        },
      ],
      quiz: [
        {
          question:
            '假设 `block_size = 4`，一条长度为 10 个 Token 的 Prompt 占用 3 个物理块（块 0 存 4 个、块 1 存 4 个、块 2 存 2 个）。现在使用 PagedAttention 对其做并行采样分叉成 2 条分支，并各自生成 1 个不同的新 Token，整个过程一共新申请了多少个物理块？触发了几次 CoW 块复制？',
          options: [
            '新申请 3 个物理块，复制全部 3 个块',
            '新申请 1 个物理块，触发 1 次 CoW 复制（仅复制最后一个未满的共享块 2；前两个满块继续零拷贝共享）',
            '新申请 0 个物理块，两个分支把不同 Token 写在同一物理块里',
            '新申请 2 个物理块，触发 2 次 CoW 复制',
          ],
          answerIndex: 1,
          explanation:
            '分叉瞬间 3 个物理块 `ref_cnt` 全部变为 2，占用 0 新增块；分支 1 写入第 11 个 Token 时发现块 2 的 `ref_cnt == 2 > 1`，触发 1 次 CoW（申请 1 个新块并拷贝前 2 个 Token，同时把旧块 2 的 `ref_cnt` 减为 1）；分支 2 再写时旧块 2 的 `ref_cnt` 已为 1，直接原地追加无需再复制。',
        },
        {
          question:
            '在 SGLang 的 RadixAttention 中，为何在请求执行期间必须对其命中前缀路径上的所有节点执行 `lock_node`（加引用锁），且显存满时只淘汰 `lock_ref == 0` 的 LRU 叶子节点？',
          options: [
            '为了防止 Python 垃圾回收器误删模型权重',
            '防止正在前向计算的活跃请求所依赖的祖先 KV 块被中途驱逐，同时叶子优先剪枝可保证因果前缀树结构合法并保留高频共享根节点',
            '因为 Radix Tree 只能在根节点插入新边',
            '为了强制把所有请求按 FIFO 顺序串行执行',
          ],
          answerIndex: 1,
          explanation:
            '不加锁的话，高并发下活跃请求正在用的 KV 块可能被后续请求触发 LRU 回收导致出错；叶子优先则遵循自回归因果依赖，把复用率最高的公共 System Prompt 留在树根。',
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
            '普通 PagedAttention 显存里确实只存 1 份，但 Decode 时 64 条请求还是各自读了一遍，带宽白费 64×；Cascade Attention 用 LSE 可结合律把共享前缀算成批量 GEMM，带宽压缩 $B$ 倍且数学精确。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook（你的原资料）',
          location: '第 75–76 讲 · PagedAttention 与 Prefix Cache（含第 127–128 讲手写实现）',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/75',
          level: 'L1',
          format: 'article',
          qualityScore: 4.9,
          estimatedMinutes: 22,
          isUserSource: true,
          prerequisite: '知道 KV Cache 按 token 追加增长',
          readGuide: '连读第 75 讲 PagedAttention 与第 76 讲 Prefix Cache，特别关注块哈希匹配（vLLM APC）与前缀树匹配（SGLang RadixAttention）的设计差异。',
          note: '把分页显存管理与前缀复用串成一条连贯的演进线。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 单集精讲 · RethinkFun',
          location: '10 分钟学懂 vLLM 内部原理：KV Cache 与 PagedAttention（12 分钟 · 14.8 万播放）',
          url: 'https://www.bilibili.com/video/BV1kx4y1x7bu',
          level: 'L1',
          format: 'video',
          qualityScore: 4.9,
          estimatedMinutes: 12,
          isUserSource: false,
          prerequisite: '具备操作系统虚拟内存分页（Page Table）常识',
          readGuide: '12 分钟一口气看懂静态预留显存的内部/外部碎片浪费，以及 Logical Block → Physical Block 映射与 Copy-on-Write 并行采样共享。',
          note: 'B 站播放量最高的 PagedAttention 零门槛入门单集。',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra（本地 PDF · 你的原资料）',
          location: '第 8.3 节 · KV 缓存的分配、复用与释放（PDF 第 337–345 页）',
          url: '/local-pdfs/AI-Infra-Book.pdf#page=337',
          pdfPage: 337,
          level: 'L2',
          format: 'pdf',
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: '已完成 L1 分页与前缀树概念入门',
          readGuide: '精读第 337–345 页：分析 Block Size 选小（碎片少、寻址开销大）与选大（相反）的量化权衡，以及前缀缓存命中率对长系统提示词和多轮 Agent 的真实算力节省账。',
          note: '把显存分页、CoW、Prefix Caching 与抢占驱逐（Preemption/Swap/Recompute）放进同一本系统账。',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'LMSYS SGLang 官方博客 & vLLM V1 前缀缓存设计文档',
          location: 'Fast and Expressive LLM Inference with RadixAttention and SGLang',
          url: 'https://lmsys.org/blog/2024-01-17-sglang/',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 20,
          isUserSource: false,
          prerequisite: '了解前缀树（Trie / Radix Tree）数据结构',
          readGuide: '重点看 RadixAttention 的树边分裂（Edge Splitting）、活跃请求引用计数加锁（Pin）与叶节点 LRU 驱逐动图；随后可对照阅读 `docs.vllm.ai/en/latest/design/v1/prefix_caching.html`。',
          note: 'RadixAttention 原始官方博客，图解简洁精准。',
        },
        {
          sourceId: 'flashinfer',
          sourceTitle: 'FlashInfer 官方技术博客',
          location: 'Cascade Inference: Memory Bandwidth Efficient Shared Prefix Batch Decoding',
          url: 'https://flashinfer.ai/2024/02/02/cascade-inference.html',
          level: 'L2',
          format: 'article',
          qualityScore: 4.9,
          estimatedMinutes: 20,
          isUserSource: false,
          prerequisite: '理解 FlashAttention 在线归并（merge two attention states）与共享系统前缀',
          readGuide: '看懂为什么即使开启了 Prefix Cache 省掉显存，Decode 阶段多个请求仍会重复读取同一份共享 KV；Cascade Attention 如何把它拆成「共享段批量 GEMM + 私有段 Paged Decode」再做 LSE 精确合并。',
          note: '把前缀复用优化从「省容量/省 Prefill」推进到「连 Decode HBM 带宽都一起省」。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 官方单集 · SGLang_Official',
          location: '《从零手搓 SGLang》第二部分：KV Cache、连续批处理、RadixAttention 一次讲透（36 分钟）',
          url: 'https://www.bilibili.com/video/BV1Wd486hEnn',
          level: 'L3',
          format: 'video',
          qualityScore: 5,
          estimatedMinutes: 36,
          isUserSource: false,
          prerequisite: '了解基本 PyTorch 与推理流程',
          readGuide: '重点跟读 SGLang 官方团队拆解 RadixCache 的 insert / match_prefix / evict 三大核心函数，直接对应 `mini-sglang` 真实代码。',
          note: 'SGLang 官方账号亲授的中文源码级视频。',
        },
        {
          sourceId: 'nano-vllm-and-mini-sglang',
          sourceTitle: 'mini-sglang & nano-vllm KV 管理源码',
          location: 'sgl-project/mini-sglang · python/minisgl/kvcache/radix_cache.py',
          url: 'https://github.com/sgl-project/mini-sglang/blob/main/python/minisgl/kvcache/radix_cache.py',
          level: 'L3',
          format: 'code',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: '已跑通本站 lab4_2_paged_attention_radix_cache.py',
          readGuide: '精读 `radix_cache.py` 的前缀匹配与锁引用机制，再并排打开 `GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py` 对比基于块哈希的 vLLM 风格前缀缓存。',
          note: '亲手对照两大主流前缀复用实现的工业精炼版源码。',
        },
        {
          sourceId: 'paper-arxiv',
          sourceTitle: '原始论文 · vLLM PagedAttention（Kwon et al., SOSP 2023）& SGLang（Zheng et al., NeurIPS 2024）',
          location: 'arXiv:2309.06180（PagedAttention）& arXiv:2312.07104（SGLang RadixAttention）',
          url: 'https://arxiv.org/abs/2309.06180',
          level: 'L4',
          format: 'paper',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: '已完成 lab4_2 分页块表与在线 Softmax 注意力前向实验',
          readGuide: '精读 arXiv:2309.06180 的 Section 4（PagedAttention 块表、CoW 与抢占恢复策略）及 Figure 1/4/6；RadixAttention 跳读 arXiv:2312.07104 的 Section 3.1 与 Figure 3 即可。',
          note: '现代推理引擎 KV Cache 显存革命的两篇里程碑论文。',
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
        '为什么高斯玩具测不出真实模型的离群值崩塌，以及如何按 Roofline 选 W4A16、块级 FP8 与 Blackwell NVFP4',
      readingMinutes: 18,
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
        '拿 `torch.randn` 测试 INT8 量化几乎零掉点，一换到真实 `Qwen2.5` 权重和激活，SQNR 立马崩盘——罪魁祸首就藏在不到 0.5% 的隐藏通道里，峰值能冲到中位数的 3,700 倍。这节课把量化选型的 Roofline 逻辑、SmoothQuant、AWQ、DeepSeek 块级 FP8 和 Blackwell NVFP4 一次理清。',
      oldVsNew: {
        oldTitle: '旧直觉：把量化当成统一压成 INT8 省点显存，顺便忍受掉点',
        oldDesc:
          '拿 CNN 时代的 Per-Tensor INT8 直接套在大模型上，撞上几十到几千倍的激活离群通道后精度崩塌；也不区分 Weight-Only（W4A16）和 W8A8 FP8 在 Prefill 与 Decode 上的不同收益。',
        newTitle: '现代硬件协同量化：SmoothQuant/AWQ + DeepSeek 块级 FP8 + Blackwell NVFP4',
        newDesc:
          '小 Batch 带宽受限时用 W4A16 AWQ 压权重流量；Hopper/Blackwell 上首选 **细粒度 FP8**（1×128 / 128×128 块缩放，Prefill 算力与 Decode 带宽同时翻倍），Blackwell SM120 还能进一步上 **NVFP4**。',
        whyChanged:
          '单卡 96GB（RTX PRO 6000）放不下 141 GB 的 70B-BF16；换成原生 FP8 后权重压到 70.6 GB，不仅单卡能稳跑 70B 并留出十多 GB KV 池，还把 Decode 带宽速度和 Prefill 算力一起翻倍。',
      },
      sections: [
        {
          id: 'roofline-quant-taxonomy',
          heading: '按 Roofline 选格式：W4A16 解带宽墙，FP8 / NVFP4 双解算力与带宽墙',
          paragraphs: [
            '量化选型的核心分水岭只有一句话：**激活值（Activation）要不要一起量化**。**Weight-Only（W4A16 AWQ / GPTQ）** 只把权重压到 4-bit 存在显存里，计算前在寄存器里即时反量化回 FP16。小 Batch Decode 完全受限读权重带宽，它能直接提速 ~3.5–3.8×；可一旦进到大 Batch 或长 Prefill（Compute-Bound），计算走的还是 FP16 Tensor Core，反而可能不如原生 FP8 快。',
            '**W8A8 FP8 和 W4A4 NVFP4** 则是权重与激活双量化：既把显存搬运量减半或砍到四分之一，又直接触发 Hopper/Blackwell 专用低精度 Tensor Core（算力翻 2× 或 4×），Prefill 和 Decode 一起提速。下表对照 5 种常见格式在 RTX PRO 6000（96GB）上的实际落点：',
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
                'Ampere/旧卡主力；Blackwell 上优先用 FP8',
              ],
              [
                '**W8A8 FP8 (E4M3 细粒度)**',
                '**8.002 bit**',
                '$\\approx 70.6\\text{ GB}$',
                '$\\approx 2.0\\times$',
                '$\\approx 2.0\\times$（原生）',
                '**单卡 32B/70B/72B 默认首选**（精度近乎无损）',
              ],
              [
                'W4A16 AWQ (`group=128`)',
                '4.156 bit',
                '$\\approx 36.7\\text{ GB}$',
                '$\\approx 3.5\\text{–}3.8\\times$',
                '$\\approx 1.0\\times$（FP16 算力）',
                '低并发快解码 + 70B 留出 ~50 GB 大 KV 池',
              ],
              [
                '**Blackwell NVFP4 (E2M1)**',
                '**4.5 bit**（含 $1\\times 16$ FP8 缩放）',
                '$\\approx 39.7\\text{ GB}$',
                '$\\approx 3.5\\times$',
                '**$\\approx 4.0\\times$（原生 FP4 TC）**',
                'Blackwell SM120/SM100 原生特性，4-bit 带宽与算力兼得',
              ],
            ],
          },
        },
        {
          id: 'outliers-and-smoothquant',
          heading: '激活异常值（Emergent Outliers）与 SmoothQuant 迁移',
          paragraphs: [
            '真实 Transformer 激活里，极少数固定隐藏通道（0.1%–0.5%）在所有 Token 上都会冒出几十到上千倍的尖峰——我们在 NB 4.3 扫描真实 `Qwen/Qwen2.5-0.5B` 全部 24 层时，就在 `layers[2].mlp.down_proj` 抓到了 **3,720.6×** 的峰值/中位数比。均匀 INT8 量化按整行最大值定步长，这一两个尖峰直接把剩下 99.5% 的正常通道压扁成零。',
            '**SmoothQuant** 的想法非常直接：激活 $X$ 尖峰突出难量化，权重 $W$ 分布却很平滑；只要在矩阵乘中间塞一对互逆的对角缩放 $\\text{diag}(s)^{-1}$ 和 $\\text{diag}(s)$，把激活的幅值难度匀一半到权重侧即可。部署时 $\\text{diag}(s)^{-1}$ 直接吸收到前一层 RMSNorm 参数里，线上零额外算子开销。',
          ],
          formula: {
            latex:
              'Y = X W = \\underbrace{\\big(X \\cdot \\text{diag}(s)^{-1}\\big)}_{\\hat{X}} \\cdot \\underbrace{\\big(\\text{diag}(s) \\cdot W\\big)}_{\\hat{W}}, \\qquad s_j = \\frac{\\max(|X_j|)^{\\alpha}}{\\max(|W_j|)^{1 - \\alpha}}',
            caption:
              'SmoothQuant 难度迁移公式：$\\alpha \\in [0,1]$（常取 $0.5$）控制向权重侧分摊多少动态范围。',
          },
          callout: {
            type: 'quant',
            title: '两组实测对照：合成离群值 vs 真实 Qwen2.5-0.5B',
            body: '在 Lab 4.3 的 0.5% 50× 离群值测试里，SmoothQuant（$\\alpha=0.5$）把 W8A8 SQNR 从 **25.71 dB 提到 39.02 dB（+13.3 dB）**；换成 NB 4.3 真实 `Qwen2.5-0.5B` `layers[2].mlp.down_proj` 的测试集后，SmoothQuant 依然净赚 **+9.80 dB（33.38 → 43.18 dB）**，而换成高斯玩具 `torch.randn` 时增益甚至是负的（-0.18 dB）——验证量化算法一定要用真模型激活。',
          },
        },
        {
          id: 'w4a16-awq-salience',
          heading: 'Group-wise W4A16 与 AWQ 显著通道保护',
          paragraphs: [
            '把权重压到 4-bit（每 128 个权重共享一组 FP16 Scale+Zero，有效位宽 4.156 bit）时，直接四舍五入（RTN）掉点很明显。**AWQ** 指出真正决定输出误差 $\\Delta Y = X \\Delta W$ 的，是与高幅值激活相乘的那 ~1% 显著权重通道。',
            '把这 1% 权重单独留成 FP16 会打乱 GPU 访存对齐，AWQ 改用数学等价缩放：量化前把显著权重通道乘上 $s_j = \\bar{X}_j^{a^*} > 1$（等价把该通道的相对量化误差缩小 $1/s_j$），再把 $1/s_j$ 离线融进前一层归一化里。在真实 `Qwen2.5-0.5B` 上，同等 4.156 bit 下 AWQ 把 W4A16 SQNR 从 **19.73 dB 拉到 43.87 dB（MSE 降 259.52×）**。',
          ],
          code: {
            lang: 'python',
            filename: 'deepseek_block_fp8_quant.py',
            caption: 'Lab 4.3 核心：DeepSeek-V3 细粒度 FP8 块缩放（激活 1×128 Tile × 权重 128×128 Block）',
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
        # 激活按 1x128 细粒度 Tile 动态算每行缩放因子，把离群值隔离在局部块内
        x_tile = x[:, k0:k1]
        x_scale = x_tile.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
        x_fp8 = simulate_fp8_e4m3fn(x_tile / x_scale)

        for n0 in range(0, N, block_n):
            n1 = min(n0 + block_n, N)
            # 权重按 128x128 二维 Block 离线量化，仅增加 ~0.002 bit/param 缩放元数据
            w_blk = w[k0:k1, n0:n1]
            w_scale = w_blk.abs().amax().clamp(min=1e-12) / 448.0
            w_fp8 = simulate_fp8_e4m3fn(w_blk / w_scale)

            # Tensor Core 完成 FP8 乘加后，提升到 FP32 累加器乘回双缩放因子
            out[:, n0:n1] += (x_fp8 @ w_fp8) * (x_scale * w_scale)

    return out`,
          },
        },
        {
          id: 'fp8-deepseek-and-blackwell-nvfp4',
          heading: 'OCP FP8 E4M3FN、DeepSeek-V3 分块缩放与 Blackwell NVFP4',
          paragraphs: [
            '工业界现在普遍用 **FP8 E4M3FN**（1 符号、4 指数、3 尾数，最大 448）替代 INT8，原因是浮点数的对数刻度在小值区密、大值区宽，天然贴合神经网络的长尾分布。DeepSeek-V3 更进一步，把激活做成 `1×128` 逐 Token Tile 缩放、权重做成 `128×128` 块缩放并周期性提升到 FP32 累加，只多了 0.002 bit/param 元数据，就把真实 `Qwen2.5-0.5B` 上的 FP8 SQNR 相比 Per-Tensor 抬高了 **+9.79 dB（35.60 → 45.40 dB）**。',
            '在 Blackwell（RTX PRO 6000 96GB SM120 / B200）上，硬件原生支持 **NVFP4**——4-bit 浮点 E2M1 配 **`1×16` 微块 FP8 缩放因子**（比 OCP MXFP4 的 `1×32` 2 的幂次缩放更细、精度更高），让 70B 权重压缩到 ~40 GB 还能跑 4× 算力。另外别忘了开 `--kv-cache-dtype fp8`：单卡 96GB 跑 70B/72B-FP8 时，FP8 KV 能把剩余 12–14 GB KV 池的并发上下文直接翻倍。',
          ],
          table: {
            headers: [
              'Lab 4.3 合成离群测试 vs NB 4.3 真实 Qwen2.5-0.5B',
              'Lab 4.3 SQNR / MSE',
              '真实 Qwen2.5 SQNR（Held-out）',
              '有效位宽',
              '相对 FP16 压缩比',
            ],
            rows: [
              ['W8A8 INT8 Naive (per-tok/per-ch)', '25.71 dB / $3.95\\times 10^{-2}$', '33.38 dB', '8.031 bit', '$1.99\\times$'],
              ['**W8A8 INT8 + SmoothQuant ($\\alpha=0.5$)**', '**39.02 dB (+13.3)**', '**43.18 dB (+9.80 dB)**', '8.031 bit', '$1.99\\times$'],
              ['W4A16 RTN (`group_size=128`)', '20.08 dB / $1.45\\times 10^{-1}$', '19.73 dB', '4.156 bit', '$3.85\\times$'],
              ['**W4A16 AWQ (`group_size=128`)**', '**27.13 dB (MSE ↓5.07×)**', '**43.87 dB (MSE ↓259.5×)**', '4.156 bit', '$3.85\\times$'],
              ['FP8 E4M3FN Per-Tensor', '28.60 dB / $2.03\\times 10^{-2}$', '35.60 dB', '8.000 bit', '$2.00\\times$'],
              ['**FP8 E4M3FN DeepSeek-V3 (`1×128`/`128×128`)**', '**31.20 dB (+2.6)**', '**45.40 dB (+9.79 dB)**', '8.002 bit', '$2.00\\times$'],
            ],
          },
        },
      ],
      simulator: {
        id: 'quantization-lab-sim',
        title: 'LLM 量化实验室（FP8 / SmoothQuant / W4A16 AWQ / Blackwell NVFP4）',
        guidePrompt:
          '打开「激活离群值通道」开关，先看 Naive W8A8 INT8 误差热力图变红；再把 SmoothQuant 迁移因子 α 从 0 滑到 0.5，观察 X 的尖峰匀给 W 后 SQNR 怎么回升；最后把目标卡切到 RTX PRO 6000 96GB + 70B，对比 BF16 (OOM) 与 FP8 / NVFP4 (Fit)。',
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
            'Forward Hook 自动扫遍真实 **`Qwen/Qwen2.5-0.5B`** 全 24 层，捕获 `model.layers[2].mlp.down_proj` 高达 **`3,720.6×`** 的真实 Massive Outliers（对比高斯玩具仅 `1.60×`）',
            '真实 Held-out 测试集实测：**W8A8 SmoothQuant** `+9.80 dB`（`33.38 → 43.18 dB`），**W4A16 AWQ** 降 **`259.52×` MSE**（`19.73 → 43.87 dB`），**DeepSeek-V3 `1×128 / 128×128` 块级 FP8** `+9.79 dB`（`35.60 → 45.40 dB`, `Cos=0.99999`）',
            '内嵌 3 张多联图（迁移前后通道尖峰对比、6 算法 SQNR/CosSim 柱图、Decode 带宽实测 `2.33×` FP16 提速 + RTX PRO 6000 显存适配矩阵）',
          ],
          ablationTip:
            '关闭 `#@param ENABLE_SMOOTHQUANT = False` 与 `ENABLE_AWQ_SALIENCE = False`，或滑动 `SMOOTH_ALPHA`（`0.0 → 1.0`）并改变 `W4_GROUP_SIZE`（`32 / 64 / 128 / 256`）；在 Colab A100 上还可把 `MODEL_ID` 一键升级至 `Qwen/Qwen2.5-7B`。',
          goal: '在真实预训练 Transformer 权重与激活上亲眼看到 3,721× 离群值如何击穿朴素量化，以及 SmoothQuant、AWQ 与 DeepSeek 块级 FP8 如何救回精度。',
          expectedSignal:
            '输出 3 张图表与 7 项 `assert` 全绿（验证真实离群比、SmoothQuant/AWQ/块级 FP8 严格胜出及解码带宽满足物理上限）。',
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
            '单卡 96GB 并发热力图对比 `Qwen2.5-72B-FP8`（`12.1 GB` 空闲 KV / `~19` 条 4K 序列，在 **80GB A100/H100 上直接 OOM**）与 **`Llama-3.3-70B-NVFP4`（`~72` 条 4K 序列）**',
            '对比开启 `--kv-cache-dtype fp8`（1 Byte）与 `bf16`（2 Bytes）对 70B/72B 单卡并发上限的 2× 翻倍效应',
            '生成面向 Blackwell SM120 的 vLLM V1 & SGLang FP8 启动命令，并支持并发 SSE 压测绘 CDF 图',
          ],
          ablationTip:
            '在 `#@param MODEL_PRESET` 中切换 `qwen2.5-72b-fp8` vs `llama-3.3-70b-nvfp4`，并把 `KV_CACHE_DTYPE` 从 `fp8 (1 byte)` 切回 `bf16 (2 bytes)`，对比 96GB 单卡并发容量腰斩与 80GB 红线。',
          goal: '在 96GB Blackwell 专属工作簿中核算 32B/70B/72B 在 BF16 / FP8 / NVFP4 与 FP8 KV 下的显存与并发边界，导出单卡部署命令。',
          expectedSignal:
            '绘制 96GB 并发容量热力图与 TTFT/ITL CDF 曲线（9 项 `assert` 全绿），验证 72B-FP8 单卡落地条件。',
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
            '相邻线性算子的对角缩放可以完全离线合并：$\\text{RMSNorm}(x) \\odot (\\gamma / s)$ 与 $(s \\cdot W)$ 在权重加载时一次算完，线上跑的是标准 W8A8 矩阵乘。',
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
            'W4A16 压缩的是显存搬运字节（帮 Memory-Bound 加速），算力依然走 FP16；W8A8 FP8（及 Blackwell NVFP4）则同时压字节并启用高倍率低精度 Tensor Core。',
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
            '全局共用一个 Scale 时，单点异常值会拖垮整张矩阵的精度；按 128 长度分块并周期性提升到 FP32 累加，既把真实 Qwen2.5 SQNR 拉高了 +9.79 dB，又正好对齐 Tensor Core 硬件分块。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook（你的原资料）',
          location: '第 90–93 讲 · 量化基础、AWQ、SmoothQuant 与 FP8/FP4 位级剖析',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/90',
          level: 'L1',
          format: 'article',
          qualityScore: 4.9,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: '了解 IEEE 754 浮点数符号/指数/尾数基本概念',
          readGuide: '依次速览第 90 讲（对称/非对称量化）、第 91 讲（W4A16 AWQ）、第 92 讲（W8A8 SmoothQuant 迁移激活异常值）与第 93 讲（FP8 E4M3 / Blackwell NVFP4）。',
          note: '把所有主流推理量化路线放进「省带宽 vs 省算力」的统一坐标系。',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra（本地 PDF · 你的原资料）',
          location: '第 8.4 节 · 推理压缩、量化与卸载（PDF 第 346–351 页）',
          url: '/local-pdfs/AI-Infra-Book.pdf#page=346',
          pdfPage: 346,
          level: 'L2',
          format: 'pdf',
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: '理解 Decode 是带宽受限、Prefill 是算力受限',
          readGuide: '重点看第 346–351 页关于权重量化、KV Cache 量化（FP8/FP4）如何同时放大最大并发 Batch 并降低 Decode 每步读取字节，以及反量化开销何时会抵消收益。',
          note: '从系统吞吐与显存总账审视量化的真实收益边界。',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'vLLM 官方技术博客（2026）',
          location: 'The State of FP8 KV-Cache and Attention Quantization in vLLM',
          url: 'https://blog.vllm.ai/blog/2026-04-22-fp8-kvcache',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 20,
          isUserSource: false,
          prerequisite: '了解 KV Cache 与 FP8 格式',
          readGuide: '重点看生产环境中 `--kv-cache-dtype fp8` 如何把 70B 模型在 96GB 卡上的并发容量接近翻倍，以及静态/动态 KV 缩放因子的精度取舍。',
          note: '2026 年在 96GB Blackwell / H100 上部署 70B 模型最实用的调优文章。',
        },
        {
          sourceId: 'ai-infra-guide',
          sourceTitle: 'AIInfraGuide（你的原资料）',
          location: '模块四 · 第 4.5 节 FP8 与 NVFP4 / MXFP4（含 4.2 SmoothQuant 与 4.3 W4A16）',
          url: 'https://caomaolufei.github.io/AIInfraGuide/inference/%E6%A8%A1%E5%9D%97%E5%9B%9B-%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96/%E7%AC%AC4%E7%AB%A0-%E9%87%8F%E5%8C%96/45-fp8%E4%B8%8Envfp4-mxfp4',
          level: 'L2',
          format: 'article',
          qualityScore: 4.6,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: '了解 INT8 与 FP8 E4M3FN 基本差异',
          readGuide: '重点读 DeepSeek-V3 的 1×128 / 128×128 细粒度块缩放 FP8，以及 NVIDIA Blackwell 原生 NVFP4（每 16 个 E2M1 元素共享一个 FP8 E4M3 缩放因子）的硬件微缩放设计。',
          note: '紧跟 2025–2026 Blackwell NVFP4 / MXFP4 标准的极佳中文解析。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 单集精讲 · MIT 6.5940 高效 AI 课程（中字）',
          location: '12.3 LLM 的量化：SmoothQuant 与 AWQ 深度原理（46 分钟）',
          url: 'https://www.bilibili.com/video/BV1RT421C7we',
          level: 'L3',
          format: 'video',
          qualityScore: 5,
          estimatedMinutes: 46,
          isUserSource: false,
          prerequisite: '知道均匀对称量化公式 q = round(x/s)',
          readGuide: '作者韩松团队亲授 SmoothQuant 与 AWQ！重点看为何 0.5% 的激活异常值通道会毁掉整张矩阵的动态范围，以及 AWQ 只靠 1% 显著权重缩放即可避免二阶海森矩阵过拟合。',
          note: '由 SmoothQuant 与 AWQ 原论文团队主讲的 MIT 课程单集，权威度拉满；英文基础量化代码可加看 Umar Jamil（youtube.com/watch?v=0VdNflU08yA）。',
        },
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: '前沿内核源码 · DeepSeek DeepGEMM（JIT FP8 细粒度缩放矩阵乘）',
          location: 'github.com/deepseek-ai/DeepGEMM · 数千行干净 FP8 Dense & MoE GEMM 源码',
          url: 'https://github.com/deepseek-ai/DeepGEMM',
          level: 'L3',
          format: 'code',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: '已跑通本站 lab4_3_quantization_fp8_w4a16_awq.py',
          readGuide: '先看 README 解释为何 Hopper Tensor Core 的 FP8 累加精度不足需要两级累加（CUDA Core promotion），再浏览其细粒度 `1×128` 块缩放实现与 `hugging-infra/03_Triton_Kernels/14_Triton_Quantization.ipynb`。',
          note: '2025–2026 工业界最干净可读的 FP8 GEMM 实战代码库。',
        },
        {
          sourceId: 'paper-arxiv',
          sourceTitle: '原始论文 · SmoothQuant（Xiao et al., 2022）& AWQ（Lin et al., MLSys 2024）',
          location: 'arXiv:2211.10438（SmoothQuant）& arXiv:2306.00978（AWQ）',
          url: 'https://arxiv.org/abs/2306.00978',
          level: 'L4',
          format: 'paper',
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: '已通过 QuantizationLabSim 与 lab4_3 验证 SQNR 与 MSE 收益',
          readGuide: 'AWQ 重点读 Section 3.1–3.2（Figure 2–3：为何保护 1% 激活显著通道并乘以等价缩放因子 s 就能保住 W4A16 精度）；SmoothQuant 跳读 arXiv:2211.10438 的 Figure 2 与 Eq. 4（迁移因子 α=0.5）。',
          note: 'W8A8 与 W4A16 两条量化主线的必知源头论文。',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.5: 无损投机解码、EAGLE 与 DeepSeek MTP
    // =========================================================================
    {
      id: 'mod4-speculative-mtp',
      moduleId: 'mod4',
      number: '4.5',
      title: '突破内存墙的解码加速：无损投机解码（Speculative Decoding）、EAGLE 与 DeepSeek MTP',
      subtitle:
        '读一次权重并行验证 K+1 个 Token：无损拒绝采样证明、加速比公式与 EAGLE-3 / DeepSeek MTP 演进',
      readingMinutes: 17,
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
        '在 96GB 卡上跑 70B-FP8，Batch=1 每吐 1 个词都要把 70 GB 权重从显存搬一遍（约 39 ms），Tensor Core 却闲着 99% 以上。既然读一次权重算 1 个 Token 和算 6 个 Token 耗时几乎一样，为什么不让轻量草稿头先猜 5 个，大模型一次审完？这节课讲透它的无损数学证明、大 Batch 反转边界与 EAGLE-3 / MTP 实现。',
      oldVsNew: {
        oldTitle: '旧观念：自回归解码天生串行，想提速只能换小模型牺牲质量',
        oldDesc:
          '认为吐出 $T$ 个 Token 必然触发 $T$ 次大模型完整权重搬运，低并发下 70B 只能停在 20–25 tok/s，想更快就只能做有损剪枝或蒸馏。',
        newTitle: '现代做法：轻量草稿（EAGLE-3 / DeepSeek MTP）+ 大模型单次并行无损验证',
        newDesc:
          '用轻量草稿头提出 $K$ 个候选 Token，大模型读一次权重并行算出全部 $K+1$ 个位置的真实分布，靠精确拒绝采样在数学上 **100% 保持目标模型原始输出分布**。',
        whyChanged:
          '代码补全、数学 CoT 推导和文档摘要里，局部接受率常高达 $\\alpha = 0.75\\text{–}0.92$，投机解码实质上是用闲置 FLOPs 换昂贵的显存读取次数。',
      },
      sections: [
        {
          id: 'roofline-free-verification',
          heading: '为什么并行验证 K 个 Token 几乎不加耗时？',
          paragraphs: [
            '回到 4.1 节的账本：RTX PRO 6000 跑 70B-FP8，Batch=1 时每步算术强度只有 $I \\approx 2$，离 $556$ 的拐点差了两个数量级。现在如果手里已有 $K=5$ 个草稿 Token，连同当前末尾 Token 拼成长为 $K+1=6$ 的序列（配因果掩码）一次性喂给 70B 目标模型，矩阵乘只把权重从显存搬 **1 遍**，算术强度涨到 12，仍远低于 556——所以验证 6 个 Token 和生成 1 个 Token 的耗时几乎一样。',
            '这门生意有个明确的失效边界：一旦在线并发 $B$ 增长到 $B \\cdot (K+1) > B^*$ 进入 **Compute-Bound**，额外验证被拒绝的猜测 Token 就会直接挤占宝贵的 Tensor Core 算力，反而把系统拖慢。所以生产引擎在高并发时会自动缩小 $K$ 或关闭投机解码。',
          ],
          callout: {
            type: 'warning',
            title: '别在压满算力的大 Batch 下硬开投机解码',
            body: '投机解码只赚「闲置算力换带宽」的差价。低并发（如 1–8 路）延迟敏感场景里收益可观；当集群处于高并发 Compute-Bound 峰值时，打开投机解码反而会导致净吞吐下降。',
          },
        },
        {
          id: 'lossless-rejection-proof',
          heading: '为什么 random sampling 下也能严格无损？三行拒绝采样证明',
          paragraphs: [
            '贪婪解码容易核对，但 `temperature > 0` 随机采样时怎么保证分布不跑偏？假设某位置草稿分布是 $q(x)$、目标分布是 $p(x)$：我们先按概率 $A(x) = \\min(1, p(x)/q(x))$ 接受草稿 $x \\sim q$（总接受率 $\\beta = \\sum_{x\'} \\min(p(x\'), q(x\'))$）。一旦拒绝，**绝不能直接从 $p(x)$ 重采样**（那样会重复抽中前面已接受的高概率词），而是必须从残差分布 $p\'(x) = \\max(0, p(x) - q(x)) / (1 - \\beta)$ 里抽一个修正 Token 并结束本轮。',
            '把接受与拒绝两条路径的概率加起来，分母 $(1-\\beta)$ 恰好约掉，对词表里任意词 $x$ 都精确等于 $p(x)$！若 $K$ 个草稿全过关，还能白拿目标模型顺手算出来的第 $K+1$ 个 Bonus Token。在 NB 4.4 里，我们用大样本 Pearson $\\chi^2$ 检验实测 1-token 边缘分布（`p=0.7689`）和 2-token 联合分布（`p=0.8754`），与纯目标模型采样统计上完全不可区分。',
          ],
          formula: {
            latex:
              'P(\\text{out}=x) = q(x)\\min\\!\\left(1, \\frac{p(x)}{q(x)}\\right) + (1 - \\beta)\\cdot\\frac{\\max(0,\\; p(x) - q(x))}{1 - \\beta} = \\min(p(x), q(x)) + \\max(0,\\; p(x) - q(x)) \\equiv p(x)',
            caption:
              'Leviathan / Chen 无损投机采样恒等式：不管 $q$ 和 $p$ 差多远，最终输出分布严格等于 $p(x)$。',
          },
          code: {
            lang: 'python',
            filename: 'lossless_speculative_verify.py',
            caption: 'Lab 4.4 核心：无损拒绝采样 + 残差修正 + 全接受 Bonus Token',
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
            # 拒绝：从残差分布 norm(max(0, p - q)) 采样 1 个修正 Token 并立即返回
            residual = torch.clamp(p_i - q_i, min=0.0)
            residual = residual / residual.sum()
            corrected_tok = int(torch.multinomial(residual, num_samples=1).item())
            accepted.append(corrected_tok)
            return accepted

    # 全部 K 个草稿均获接受：再收下第 K+1 个 Bonus Token
    bonus_tok = int(torch.multinomial(p_probs[-1], num_samples=1).item())
    accepted.append(bonus_tok)
    return accepted`,
          },
        },
        {
          id: 'speedup-model-and-optimal-k',
          heading: '期望加速比公式与草稿耗时比 c 的影响',
          paragraphs: [
            '记平均单步接受率为 $\\alpha$、单步草稿与目标验证的耗时比为 $c = T_{\\text{draft}} / T_{\\text{target}}$。每轮验证的期望产出是一个截断几何级数 $\\frac{1 - \\alpha^{K+1}}{1 - \\alpha}$，总墙上时间是 $(K \\cdot c + 1) T_{\\text{target}}$。分子随 $K$ 饱和、分母随 $K \\cdot c$ 线性增长，所以存在唯一的最优前瞻步数 $K^*$。',
            '看下表 Lab 4.4 实测就能一眼看出为什么业界拼命把 $c$ 往下压：同样 $\\alpha = 0.85, K = 5$，独立小草稿模型（$c=0.12$）只有 **2.60×** 加速，换成 DeepSeek MTP（$c=0.02$）直接跳到 **3.77×**；而 $\\alpha=0.41$ 时，把 $K$ 从 2 盲目拉到 5 反而让独立草稿加速比从 1.27× 掉到 1.05×。',
          ],
          formula: {
            latex:
              '\\mathbb{E}[\\text{Tokens}] = \\frac{1 - \\alpha^{K+1}}{1 - \\alpha}, \\qquad S(K, \\alpha, c) = \\frac{\\mathbb{E}[\\text{Tokens}]}{K \\cdot c + 1} = \\frac{1 - \\alpha^{K+1}}{(1 - \\alpha)(K \\cdot c + 1)}',
            caption:
              '投机解码期望加速比：提高接受率 $\\alpha$ 和压低草稿耗时比 $c$ 共同决定了能开多大的 $K^*$。',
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
              ['0.408（低可预测）', '5', '1.76 / 1.68', '227 / 400', '$1.05\\times$（$K$ 过大反降）', '$1.53\\times$'],
              ['0.650（常规对话）', '2', '2.02 / 2.07', '198 / 400', '$1.67\\times$', '$1.99\\times$'],
              ['0.650（常规对话）', '5', '2.74 / 2.64', '146 / 400', '$1.65\\times$', '**$2.40\\times$**'],
              ['0.850（代码 / 推理）', '2', '2.65 / 2.57', '151 / 400', '$2.07\\times$', '$2.47\\times$'],
              ['0.850（代码 / 推理）', '5', '4.08 / 4.15', '98 / 400（↓4.1×）', '$2.60\\times$', '**$3.77\\times$**'],
              ['0.950（编辑 / 模板）', '5', '5.06 / 5.30', '**79 / 400（↓5.1×）**', '$3.31\\times$', '**$4.82\\times$**'],
            ],
          },
        },
        {
          id: 'draft-to-eagle3-and-mtp',
          heading: '草稿器演进：独立小模型 → EAGLE-3 特征头 → DeepSeek-V3 原生 MTP',
          paragraphs: [
            '早期给 70B 配一个独立 7B 草稿模型很麻烦：要维护两份 KV Cache、严对齐词表，而且 $c \\approx 0.12\\text{–}0.18$ 偏高。后来的 **Medusa** 改在主模型顶层挂多个 MLP 并行预测并用树状掩码一次验证多分支，但各头之间互不通信，稍远几步接受率就掉得很快。',
            '2025–2026 的两条主流解法把 $c$ 压到了 0.02–0.05：**EAGLE-3** 用单层自回归草稿头直接读取主模型多层隐藏特征（加上动态草稿树），在 SGLang/vLLM 里对 Llama/Qwen 实测能跑出 2.4×–3.0× 加速；**DeepSeek-V3 MTP** 则把轻量串联预测模块（共享 Embedding 和 LM Head，每步只多 1 个 Transformer Block）直接放进预训练目标里，推理端开箱即用，第一步接受率常在 85%–90%。',
          ],
          table: {
            headers: [
              '投机解码方案',
              '典型耗时比 $c$',
              '需额外训练/配对？',
              'Tree 验证支持',
              '核心特点与适用场景',
            ],
            rows: [
              [
                'N-gram / Prompt Lookup',
                '$\\approx 0.002$（CPU 查表）',
                '零训练，开箱即用',
                '否',
                'RAG 摘要、代码改写零成本提速 1.5×–2.5×，创意写作收益低',
              ],
              [
                '独立小 Draft 模型',
                '$0.10\\text{–}0.18$',
                '需同词表小模型',
                '可选',
                '显存与 KV 管理繁琐，正被 EAGLE-3 / MTP 替代',
              ],
              [
                'Medusa 多头并行',
                '$0.02\\text{–}0.04$',
                '需冻结主干微调 MLP 头',
                '是',
                '头间独立导致远步接受率衰减快，已演化为特征级 EAGLE',
              ],
              [
                '**EAGLE-3（特征级轻量头）**',
                '$0.03\\text{–}0.05$',
                '轻量训练 1 层草稿头',
                '**动态树状验证**',
                '**vLLM / SGLang 第三方模型首选**（实测 ~2.4×–3.0×）',
              ],
              [
                '**DeepSeek-V3 原生 MTP**',
                '**$\\approx 0.02$**',
                '**预训练原生自带**',
                '支持串联/树化',
                '预训练阶段顺带增强表征，推理端免配对开箱高接受率（~85%–90%）',
              ],
            ],
          },
        },
      ],
      simulator: {
        id: 'speculative-decoding-sim',
        title: 'Speculative Decoding & DeepSeek MTP 逐 Token 步进验证器',
        guidePrompt:
          '保持默认 α=0.80, K=4，点击「步进」观察草稿起草 → 目标单次并行验证 → 首次拒绝处残差修正（或全接受收获绿色 +1 Bonus Token）的完整流程；再在下方曲线中对比独立草稿（c=0.12）与 DeepSeek MTP（c=0.02）的最优 K* 差异。',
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
            '把 `#@param DRAFT_ACCEPTANCE_ALPHA` 降到 `0.40` 且拉高 `COST_RATIO_C` 至 `0.24`、拖动 `LOOKAHEAD_K`（`1 → 8`），在加速曲面上直接定位加速比跌破 `1.0×` 的反转区。',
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
            '在隔离的 vLLM 生产引擎环境中对比叠加零训练成本 `N-gram Speculative Decoding` 后的吞吐与尾延迟增益（`Baseline → +APC → +Chunked512 → +N-gram Spec`：`1235.1 → 1873.4 tok/s`, **`1.52×`**）',
            '附带 SGLang `--speculative-algorithm EAGLE` 与 vLLM `--speculative-config` 生产参数模板',
            '对比低并发投机高收益与高并发算力饱和时的自适应权衡',
          ],
          ablationTip:
            '在 Colab 上切换 `#@param SHARED_PREFIX_RATIO`（高重复 RAG 摘要 `0.85` vs 开放问答 `0.10`），观察 N-gram Prompt Lookup 接受率与吞吐收益的分化。',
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
            '直接从 $p$ 重采样会让最终分布变成 $\\min(p(x), q(x)) + (1-\\beta)p(x) \\neq p(x)$。必须从残差分布 $\\max(0, p-q)/(1-\\beta)$ 采样，补足恰好被 $q$ 低估的那份质量，才能严格还原出 $p(x)$。',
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
            '单轮期望产出 $\\mathbb{E}[\\text{Tokens}] = (1 - 0.8^5)/(1 - 0.8) = 3.3616$。独立 Draft 加速比 $= 3.3616 / (4 \\times 0.15 + 1) \\approx 2.10\\times$；MTP 加速比 $= 3.3616 / (4 \\times 0.02 + 1) \\approx 3.11\\times$。',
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
            '系统算力饱和后，被拒绝的草稿 Token 消耗的都是实打实的 FLOPs，净有效算力反而变低。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook（你的原资料）',
          location: '第 96–97 讲 · 投机解码原理与 EAGLE / Medusa 演进',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96',
          level: 'L1',
          format: 'article',
          qualityScore: 4.9,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: '理解单 token Decode 算术强度极低、并行验证 K 个 token 几乎免费',
          readGuide: '连读第 96 讲（为什么小模型猜 + 大模型一次并行验能在数学上做到「绝对无损」）与第 97 讲（为何现代引擎纷纷放弃独立小草稿模型，转向 EAGLE/MTP）。',
          note: '配合本站 SpeculativeDecodingSim 逐步演练拒绝采样与 Bonus Token，直觉极佳。',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra（本地 PDF · 你的原资料）',
          location: '第 8.5 节 · 推测解码（加速条件、大 Batch 反转与算力边界，PDF 第 352–356 页）',
          url: '/local-pdfs/AI-Infra-Book.pdf#page=352',
          pdfPage: 352,
          level: 'L2',
          format: 'pdf',
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: '了解 Roofline 临界批大小 B*',
          readGuide: '精读第 352–356 页：重点把握期望接受长度与草稿开销比 c 的加速比公式，以及「当在线并发 Batch 已经逼近算力屋顶时，投机解码反而会因额外验证 FLOPs 导致减速」的工程反转条件。',
          note: '帮你避开「不管什么并发都盲开投机解码」的线上经典踩坑。',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'LMSYS SGLang & vLLM 官方 EAGLE-3 实战博客（2025–2026）',
          location: 'Accelerate OSS LLM with EAGLE-3（LMSYS 2025-12）& vLLM EAGLE 3.1（2026-05）',
          url: 'https://lmsys.org/blog/2025-12-01-eagle3-vertex/',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 20,
          isUserSource: false,
          prerequisite: '理解 Draft + Verify 基本循环',
          readGuide: '重点看 EAGLE-3 如何直接复用目标模型多层 Hidden States 特征、仅用 2–5% 参数量的单层 Draft Head 实现 2–3× 端到端提速；延伸可看 `blog.vllm.ai/blog/2026-05-26-eagle-3-1`。',
          note: '2025–2026 生产级投机解码从论文走向大规模上线的真实工程数据。',
        },
        {
          sourceId: 'hugging-infra',
          sourceTitle: 'Hugging-Infra 模型之下（你的原资料）',
          location: '02_PyTorch_Algorithms / 23_Speculative_Decoding.ipynb',
          url: 'https://github.com/datawhalechina/hugging-infra/blob/main/02_PyTorch_Algorithms/23_Speculative_Decoding.ipynb',
          level: 'L3',
          format: 'code',
          qualityScore: 4.7,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: '熟悉 PyTorch 概率采样（torch.multinomial）',
          readGuide: '逐行核对拒绝采样概率 min(1, p/q)、残差分布 norm(max(0, p-q)) 与全部接受时的 Bonus Token 采样实现，并与本站 `lab4_4_speculative_decoding_mtp.py` 的卡方检验互相验证。',
          note: '亲手跑过代码后，再也不会怀疑投机解码为什么严格等价于目标分布。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 单集精讲 · 图明讲算法',
          location: '大模型推理加速：投机解码 MTP / EAGLE / DFlash 原理与代码实现（17 分钟）',
          url: 'https://www.bilibili.com/video/BV11aG66dEau',
          level: 'L3',
          format: 'video',
          qualityScore: 4.7,
          estimatedMinutes: 17,
          isUserSource: false,
          prerequisite: '了解自回归采样与概率分布基本概念',
          readGuide: '重点对比传统独立草稿模型、DeepSeek-V3 训练期原生 Multi-Token Prediction（MTP）模块与 EAGLE-3 树状验证的架构取舍。',
          note: '覆盖 2025–2026 最新 MTP 与 EAGLE 家族演进的精炼中文单集。',
        },
        {
          sourceId: 'paper-arxiv',
          sourceTitle: '原始论文 · Speculative Decoding（Leviathan et al., ICML 2023）& EAGLE-3（2025）',
          location: 'arXiv:2211.17192（无损数学证明）& arXiv:2503.01840（EAGLE-3）',
          url: 'https://arxiv.org/abs/2503.01840',
          level: 'L4',
          format: 'paper',
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: '已跑通 lab4_4 的拒绝采样与 MTP Head 代码',
          readGuide: '想看严谨无损证明请只读 arXiv:2211.17192 的 Appendix A.1（1 页纸完成全分布等价证明）与 Section 3.3 加速公式；EAGLE-3（arXiv:2503.01840）重点读 Section 3（多层特征融合与 Training-Time Test）。',
          note: '一古一今两篇论文，串起无损采样理论到 2026 年最快生产投机方案。',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.6: 大规模分布式推理架构（PD 分离、AF 分离与 MoE EP）
    // =========================================================================
    {
      id: 'mod4-pd-disagg-moe',
      moduleId: 'mod4',
      number: '4.6',
      title: '大规模分布式推理架构：Prefill-Decode（PD）分离、AF 分离与 MoE 专家负载均衡',
      subtitle:
        'PD 分离什么时候赢、为什么 RAG 与 CoT 的 P:D 配比彻底翻转，以及 DeepSeek EPLB 怎么拉平 MoE 热点长尾',
      readingMinutes: 19,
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
        '单卡调优做到头以后，多机集群会撞上两堵墙：Prefill 想要小 TP 抢 TTFT，Decode 想要大 Batch 和宽 EP 压成本；MoE 一开多卡专家并行，热点专家又把全集群拖慢两三倍。这节课拆清 PD 分离、AF 分离和 DeepSeek Wide-EP + EPLB 的工程账本。',
      oldVsNew: {
        oldTitle: '旧做法：同构混布（Colocated）+ 全集群统一 TP8 + 静态小 EP',
        oldDesc:
          '每张卡跑一模一样的副本，同时扛 Prefill 和 Decode，既没法独立扩缩容也没法各选最优并行策略；MoE 专家固定静态分片，一遇热点专家全集群一起同步空等。',
        newTitle: '现代大规模推理：PD / AF 分离解耦 + Wide-EP + DeepEP + EPLB 冗余复制',
        newDesc:
          'Prefill 池和 Decode 池物理拆分，通过 NVLink/RDMA 逐层流水异步传 KV；Decode 侧按需扩大 EP 并借助 **EPLB 热点专家冗余复制** 在零精度损失下把长尾拉平。',
        whyChanged:
          'Prefill 与 Decode（以及 Decode 里的 Attention 与 MoE FFN）对算力、显存带宽和批大小的需求方向相反；按物理特征解耦并动态拉平 MoE 路由偏态，才能把多机集群吞吐和 SLA 同时撑起来。',
      },
      sections: [
        {
          id: 'why-pd-disaggregation',
          heading: '混布的极限：为什么大集群要把 Prefill 和 Decode 拆开？',
          paragraphs: [
            '单机内 Chunked Prefill 已经很好用，但到了多机集群，**混布（Colocated）** 会暴露出三个硬伤：第一，两者最优并行拓扑冲突——比如 DeepSeek-V3 在线服务 Prefill 偏好小 EP（EP32），Decode 却要拉到超宽 Wide-EP（EP144/EP320）来压低单卡权重读取；第二，32K+ 超长输入即便切块也会重复读 KV 并拖慢同卡 Decode；第三，白天 RAG 输入突增时，混布没法只扩 Prefill 节点。',
            '**DistServe、Mooncake、NVIDIA Dynamo** 以及 **SGLang/vLLM PD 分离** 把集群拆成专职 Prefill 池（$N_P$ 卡）和 Decode 池（$N_D$ 卡）：Prefill 池算完首字和 KV 后，通过 NVLink 或 RDMA 把 KV 传给 Decode 池继续吐词，两边各自用最适合的并行度、批大小甚至异构卡型。',
          ],
        },
        {
          id: 'kv-transfer-and-pd-ratio',
          heading: 'KV 传输账本、MLA 4.3× 减负，以及 P:D 配比何时翻转',
          paragraphs: [
            'PD 分离多出来的开销是跨节点传 KV 的网络延迟 $T_{\\text{KV-xfer}}$。工程上会用 **逐层异步流水线** 把第 $\\ell$ 层的 KV 传输藏在第 $\\ell+1$ 层的 Prefill 计算后面，但若模型 KV 太胖，RDMA 带宽照样会被打穿。这时 **DeepSeek MLA** 的压缩红利非常直接：Lab 4.5 实测 4096 Token Prompt 走 400G RDMA（45 GB/s）时，MLA 把 KV 传输从 GQA 的 15.26 ms 压到 3.55 ms（快 4.30×）。',
            '集群的 **$N_P : N_D$ 卡数配比**完全跟着业务输入/输出比例走，瓶颈是 $\\min(N_P \\mu_P,\\; N_D \\mu_D)$。看下方 Lab 4.5 的 8 卡模拟结果：长 RAG 场景 PD 分离以 7P:1D 胜过混布；但换到短输入长 CoT 场景，配比直接翻转成 **2P:6D**，而且此时短 Prompt 刚好能搭 Decode 的算力便车，Chunked Prefill 混布反而更有弹性——做架构决策一定要先算账，不能盲目上 PD。',
          ],
          formula: {
            latex:
              'T_{\\text{KV-xfer}} = \\frac{L_{\\text{in}} \\cdot \\text{KV}_{\\text{tok}}}{B_{\\text{link}}} + T_{\\text{ctrl}}, \\qquad \\text{Goodput}_{\\text{PD}}(N_P, N_D) = \\min\\big(N_P \\cdot \\mu_P(\\tau_{\\text{TTFT}} - T_{\\text{KV-xfer}}),\\; N_D \\cdot \\mu_D(\\tau_{\\text{TPOT}})\\big)',
            caption:
              'PD 分离有效吞吐由 Prefill 池与 Decode 池中较慢的一侧决定，最优卡数配比落在两边服务率刚好对齐的位置。',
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
                '**4.13 / 4.08 req/s**（PD 胜出）',
                '1.54 ms / 15.26 ms',
                '15.26 ms → **3.55 ms（快 4.30×）**',
              ],
              [
                '**Reasoning / 长 CoT**（$L_{\\text{in}}=1536, L_{\\text{out}}=2048$, TTFT≤600ms, TPOT≤60ms）',
                '**3.02 req/s**',
                '**2P : 6D**（配比翻转）',
                '2.28 / 2.28 req/s',
                '0.61 ms / 5.94 ms',
                '5.94 ms → **1.55 ms（快 3.8×）**',
              ],
            ],
          },
          callout: {
            type: 'warning',
            title: 'PD 分离不是无条件必胜',
            body: '8 卡短输入长 CoT 里，带 Chunked Prefill 的混布反而拿到 `3.02` vs `2.28 req/s`，因为短 Prompt 切块后正好白用了 Decode 的空闲算力，而静态切出 2 张 Prefill 卡在输入不够满时会闲置。PD 分离的主战场是大集群、超长输入、异构卡配比和严格双 SLA 隔离。',
          },
        },
        {
          id: 'af-disaggregation-frontier',
          heading: '再往深拆一层：Attention-FFN（AF）分离与两微批重叠（TBO）',
          paragraphs: [
            '把镜头拉近到纯 Decode 阶段内部，Attention 和 MoE FFN 也在打架：Attention 几乎不读权重，主要扫海量 KV Cache，Batch 一大显存先爆；256 专家的稀疏 MoE FFN 却没有历史 KV，极度渴望聚成一个超大 Batch 来摊薄读专家权重的带宽。**AF 分离**（Step-3 / MegaScale-Infer）把 DP-Attention 节点和专职 Grouped GEMM 的 FFN 节点通过超节点高速互连拆开，层间只传很小的激活 `[B, d_model]`。',
            '为了盖住跨卡 MoE All-to-All 通信，DeepSeek-V3 和 SGLang 普遍采用 **Two-Microbatch Overlap（TBO）**：把当前批次切成 A、B 两半，GPU 算 A 的 Attention/FFN 时，网卡后台并行跑 B 的 All-to-All Dispatch/Combine，像乒乓球一样把通信时间藏进计算里。',
          ],
        },
        {
          id: 'wide-ep-deepep-eplb',
          heading: 'MoE 推理核心难点：Wide-EP、DeepEP 与 DeepSeek EPLB 削峰',
          paragraphs: [
            '部署 DeepSeek-V3（671B 总参、256 路由专家、每步激活 37B）这类细粒度 MoE 时，传统 TP 会把单个小专家切得太细导致 GEMM 效率骤降，所以主流改用 **Wide-EP**，每张卡托管少量完整专家。通信层用 `DeepEP` 做双模式切换：Prefill 走高吞吐 NVLink+RDMA 转发，Decode 走 GPU 线程直接按网卡门铃的 **IBGDA** 低延迟内核，省去 CPU 介入。',
            'Wide-EP 最头疼的是 Zipf 路由倾斜：自然语言里少数高频热点专家拿到的 Token 往往是平均值的 5 倍，All-to-All Combine 全局同步时所有卡只能干等最忙那张卡。**DeepSeek EPLB** 的办法很巧妙——给热点专家在多张卡上放 **冗余副本**，再用 LPT 装箱把所有物理槽位均匀铺开，流量在副本间随机分摊。因为副本权重完全一样，数学结果零误差，却能直接砍掉长尾。',
          ],
          callout: {
            type: 'quant',
            title: 'Lab 4.5 实测：不均度 5.14× → 1.01×，EP 延迟降 2.92×',
            body: '8 卡 32 专家 Zipf 热点路由下，静态 EP 最忙单卡扛了 **5,263 个 Token**（不均度 **5.14×**，单步 0.92 ms）；启用 EPLB 仅增加 8 个冗余槽位（共 40 槽）后，最忙单卡降到 **1,031 个 Token**（不均度 **1.01×**），单步时间从 **0.92 ms 降到 0.32 ms（快 2.92×）**，和稠密参考实现的最大数值差仅 **$5.96 \\times 10^{-8}$**（NB 4.5 副本差 `7.45e-08`）。',
          },
          code: {
            lang: 'python',
            filename: 'deepseek_eplb_placement.py',
            caption: 'Lab 4.5 核心：DeepSeek EPLB 贪心热点冗余复制 + LPT 跨 GPU 均衡装箱',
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
          '在标签 1「PD 分离配比」中切换 RAG 长输入与 CoT 长输出，观察最优 P:D 配比翻转以及 GQA vs MLA 的 RDMA 传输差距；再切到标签 2「MoE EP 与 EPLB」，把 Zipf 偏态 θ 拉到 1.2 并开启 EPLB 冗余复制，看热点卡柱子被迅速拉平。',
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
            'PD 分离求解器在 RAG 场景击败混布（`4.13` vs `3.88 req/s`），最优 8 卡配比从 **RAG `7P:1D` 翻转至 CoT `2P:6D`**，**DeepSeek MLA 压缩 4K RDMA KV 传输 `4.30×`（`15.26 → 3.55 ms`）**',
            '完整 PyTorch SwiGLU `SparseMoELayer`（误差 `1.19e-07`）+ **DeepSeek EPLB 冗余专家重排**（副本误差 `7.45e-08`），把 Zipf 热点不均度从 **`5.14×` 压平到 `1.01×`**、EP 单步延迟削减 **`2.92×`**',
            '包含 4 处 `# ★ 重点` 逐行解析与 2 张多联图表（P:D 配比扫描 & MLA 传输图 + EPLB 前后每卡负载均衡柱状图）',
          ],
          ablationTip:
            '先把 `#@param PROMPT_LEN` 设为 `4096`、`OUTPUT_LEN` 设为 `128`（RAG），再切换为 `1536 / 2048`（CoT）观察 P:D 翻转；再把 `ZIPF_SKEW` 拉高到 `1.65` 并对比 `EPLB_REDUNDANT_SLOTS = 0` vs `8 / 16` 削平热点长尾。',
          goal: '在一份独立 Notebook 中贯通跨节点 PD 分离配比、MLA KV 传输减负与 MoE Wide-EP + DeepSeek EPLB 负载均衡。',
          expectedSignal:
            '输出 2 张清晰多联图与 7 项 `assert` 全绿，验证 `4.30×` MLA 传输加速、`5.14× → 1.01×` EPLB 削峰与 `2.92×` EP 步速提升。',
        },
        {
          tier: 'mac',
          title: 'Module 4 全套 19 项 Pytest 核心不变量一键本地回归验证',
          filePath: 'labs/04_inference_opt/test_mod4.py',
          command: 'labs/.venv/bin/pytest labs/04_inference_opt/test_mod4.py -v',
          goal: '一键回归验证整个 Module 4 全部底层 `.py` 实验的数值精度、卡方无损性、SLA Goodput、EPLB 均衡不变量及 GPU 压测脚本语法。',
          expectedSignal: '全部 **19 passed, 0 failed, 0 warnings**（约 2 秒内完成）。',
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
            'PD 分离的吞吐瓶颈由 $\\min(N_P \\mu_P, N_D \\mu_D)$ 决定。长 RAG 算力重心在 Prefill（7P:1D）；长 CoT 输出翻了 16 倍，必须把多数卡数划给 Decode 池（2P:6D）。',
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
            'Lab 4.5 实测 MLA 把 4K Prompt 的 400G RDMA KV 传输时间从 GQA 的 15.26 ms 压低 4.30× 到 3.55 ms，非常容易藏进逐层流水线里。',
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
            '相比早期硬截断 Capacity Factor 丢 Token，冗余复制是用少量显存槽位换零精度损失的负载均衡，Lab 4.5 实测数值差异仅 $5.96\\times 10^{-8}$（纯浮点累加序微差）。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook（你的原资料）',
          location: '第 111–112 讲 · MoE 大规模专家并行推理与 PD 分离（含交互配比模拟器）',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/112',
          level: 'L1',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 22,
          isUserSource: true,
          prerequisite: '已理解 Chunked Prefill 仍有跨阶段资源配比妥协，且知道 MoE 专家稀疏激活',
          readGuide: '重点玩转第 112 讲内嵌的 PD 分离配比模拟器（1P3D vs 2P2D），再回看第 111 讲理解 DeepSeek MLA 为什么用 DP-Attention + Wide-EP 替代传统 TP。',
          note: '直观建立「为什么 Prefill 池与 Decode 池需要独立硬件形态和不同并行度」的系统观。',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra（本地 PDF · 你的原资料）',
          location: '第 9.2–9.5 节 · PD 分离配比、AF 分离、MoE 专家复制负载均衡与 KV 路由（PDF 第 368–395 页）',
          url: '/local-pdfs/AI-Infra-Book.pdf#page=368',
          pdfPage: 368,
          level: 'L2',
          format: 'pdf',
          qualityScore: 5,
          estimatedMinutes: 45,
          isUserSource: true,
          prerequisite: '已完成第 8 章单机推理与第 7 章 RDMA 网络基础',
          readGuide: '分四段精读：p.368（9.2 异构卡 4×A100 P 池 + 4×H20 D 池配比与 KV 传输时间核算）、p.375（9.3 Attention-FFN 分离）、p.382（9.4 热点专家冗余复制 EPLB）、p.390（9.5 KV 感知路由）。',
          note: '全书最硬核、最具 2026 前瞻性的分布式推理系统设计核心章节。',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering（双语站 · 你的原资料）',
          location: '第 17–18 章 · 扩展分离式 PD 推理与高级 KV 缓存调优',
          url: 'https://aispe.notlate.cn/chapters/ch17/',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: true,
          prerequisite: '理解 GPUDirect RDMA 与 KV Cache 传输瓶颈',
          readGuide: '精读第 17 章 PD 分离的 KV 逐层流式传输（Layer-wise Transfer）与 NIXL/Mooncake 连接器设计，再浏览第 18 章（`chapters/ch18/`）多级 KV 缓存池化。',
          note: '与 `AI-Infra-Book` 第 9 章完美互补，侧重 NVIDIA Dynamo / NIXL 工程落地。',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'LMSYS SGLang & vLLM 官方 PD + Wide-EP 实战博客（2025–2026）',
          location: 'Deploying DeepSeek with PD Disaggregation & Large-Scale EP on 96 H100 GPUs',
          url: 'https://lmsys.org/blog/2025-05-05-large-scale-ep/',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: '了解 DeepSeek MLA + MoE 架构与 RDMA 通信',
          readGuide: '重点看 96×H100 上如何用 DP-Attention + DeepEP + Two-Batch Overlap（TBO）复现 DeepSeek 官方线上吞吐；延伸可读 `lmsys.org/blog/2025-06-16-gb200-part-1/` 与 `blog.vllm.ai/blog/2026-09-29-disaggregated-serving-guide`。',
          note: '2025–2026 大规模 MoE 分布式推理的工业界公开教科书级复盘。',
        },
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek 官方在线推理系统架构总览（Open-Infra-Index）',
          location: 'github.com/deepseek-ai/open-infra-index · DeepSeek-V3/R1 Inference System Overview',
          url: 'https://github.com/deepseek-ai/open-infra-index',
          level: 'L3',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: '了解 EP、MLA 与 KV Cache 磁盘命中',
          readGuide: '直奔仓库 README 中的「Day 6: One More Thing — DeepSeek-V3/R1 Inference System Overview」，重点看 Prefill EP32 vs Decode EP144、双微批通信计算重叠（TBO）以及 56.3% 磁盘 KV 缓存命中率带来的真实成本账。',
          note: '直接公开世界顶级推理集群真实日均吞吐、配比与成本结构的罕见一手资料。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 官方单集 · NVIDIA 英伟达',
          location: '大规模 EP 优化：PD 分离 MoE 并行方式（42 分钟 · 1.1 万播放）',
          url: 'https://www.bilibili.com/video/BV16meGzBEnp',
          level: 'L3',
          format: 'video',
          qualityScore: 4.9,
          estimatedMinutes: 42,
          isUserSource: false,
          prerequisite: '已了解 PD 分离与 MoE Expert Parallelism 基本概念',
          readGuide: '重点听 NVIDIA 架构师拆解 Decode 阶段为什么要用超大 EP（如 EP32/EP72）把每个专家的批大小攒大、以及热点专家负载均衡（EPLB）如何消除慢卡木桶效应。',
          note: '紧贴 GB200 NVL72 / H100 真实集群架构的高质量中文官方单集；如需 PD 分离通俗导读可先看 BV1ZTWAzmEEc。',
        },
        {
          sourceId: 'paper-arxiv',
          sourceTitle: '原始论文 · DistServe（OSDI 2024）& Mooncake（FAST 2025）',
          location: 'arXiv:2401.09670（DistServe）& arXiv:2407.00079（Mooncake KVCache-centric PD 分离）',
          url: 'https://arxiv.org/abs/2407.00079',
          level: 'L4',
          format: 'paper',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: '已完成 lab4_5 的 PD 配比求解与 EPLB 负载均衡模拟',
          readGuide: 'Mooncake（arXiv:2407.00079）重点精读 Section 3（以全局 KVCache 池为中心的 Conductor 调度器、Figure 3 与早期拒绝预测机制）；DistServe 精读 Section 4 的跨节点与机内并行度联合搜索算法。',
          note: 'Kimi 月之暗面 Mooncake 与 DistServe 共同定义了当前工业界 PD 分离与全局 KV 池化架构。',
        },
      ],
    },

    // =========================================================================
    // Lesson 4.7: 生产推理引擎架构对比与 RTX PRO 6000（96GB）压测手册
    // =========================================================================
    {
      id: 'mod4-engines-rtx-pro-6000',
      moduleId: 'mod4',
      number: '4.7',
      title: '生产推理引擎架构对比与调优手册：vLLM V1 vs SGLang 与 RTX PRO 6000（96GB）压测',
      subtitle:
        '看清 vLLM V1 与 SGLang 的核心工程取舍，借道 nano-vllm / mini-sglang 读通源码，并在 96GB 单卡上完成实测排障',
      readingMinutes: 19,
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
        '真正上线 vLLM V1 或 SGLang 时，面对几十万行代码很容易迷路。这节课把两套引擎最关键的工程取舍摊在白板上，给出一份读 `nano-vllm` 和 `mini-sglang` 的精简源码地图，再附上一套可以直接照着跑的 RTX PRO 6000（96GB）显存账本与排障对照表。',
      oldVsNew: {
        oldTitle: '黑盒调参：把 vLLM / SGLang 当成抄参数的黑箱命令行',
        oldDesc:
          '线上遇到卡顿、OOM 或 GPU 利用率偏低时，只能靠网上搜参数盲试，不清楚 `--enforce-eager`、`--max-num-batched-tokens`、`--kv-cache-dtype` 各自对应哪一层硬件瓶颈。',
        newTitle: '白盒工程直觉：看透 CPU-GPU 重叠与分段图 + 指标反推排障',
        newDesc:
          '清楚 vLLM V1 持久化批状态与分段 CUDA Graph、SGLang Zero-Overhead 调度和 XGrammar 的工作原理；能拿监控里的 TTFT、P99 ITL、KV 占用率和 GPU 利用率直接反推出该改哪个开关。',
        whyChanged:
          '小 Batch Decode 时 GPU 算一步常常只要几毫秒，高达 30%–50% 的端到端时间其实耗在 Python 调度、Tokenizer 和 CUDA 内核发射上——省出 CPU 气泡和写好 Attention 同样重要。',
      },
      sections: [
        {
          id: 'vllm-v1-vs-sglang-arch',
          heading: 'vLLM V1 vs SGLang：两套引擎各自的工程取舍',
          paragraphs: [
            '**vLLM V1** 是 2025 年推倒 V0 重写的架构：把 HTTP、Tokenizer 和 Detokenizer 拆到独立 `APIServer` 进程走 ZMQ 喂给 `EngineCore`，彻底避开 Python GIL；调度器用 Persistent Batch 每步只同步增量 Diff，不再重建大张量；计算侧靠 `torch.compile` + **Piecewise CUDA Graph** 把变长 Attention 留在 Eager、把前后线性与归一化子图整段捕获为静态图，兼顾混批灵活度和低发射开销。',
            '**SGLang** 则把几个高频场景打磨得非常薄：RadixAttention + LPM 缓存感知调度让多轮 Agent 命中率很高；**Zero-Overhead CPU Scheduler** 用占位 Future Token 把第 $t+1$ 步的 CPU 调度完全藏进第 $t$ 步的 GPU 执行里；遇到 JSON Schema 这类结构化输出，Compressed FSM / XGrammar 能直接把固定语法字符一次跳过；而在 DeepSeek Wide-EP、DeepEP 和 EAGLE-3 上落地节奏也一直靠前。',
          ],
          table: {
            headers: [
              '架构对比项',
              'vLLM V1（2025–2026 重写版）',
              'SGLang（2025–2026 主线版）',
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
                '全路径 Decode CUDA Graph + `torch.compile` + 融合小算子',
              ],
              [
                'Attention / MoE 后端',
                '统一接入 FlashAttention-3/4、FlashInfer、FlashMLA、Marlin/DeepGEMM',
                '深度绑定 **FlashInfer**（Cascade/MLA）、FA3、DeepGEMM 与 **DeepEP**',
              ],
              [
                '结构化输出',
                '支持 xgrammar / outlines / guidance 掩码后端',
                '**Compressed FSM + XGrammar** 原生集成（支持 Jump-Forward 跳跃解码）',
              ],
              [
                '投机解码与集群并行',
                '支持 N-gram、Draft、Medusa、EAGLE、MTP 及 PD/EP 分离接口',
                '**EAGLE-3 动态树** 与 **96×H100 / GB200 DeepSeek PD + Wide-EP** 生产实践',
              ],
              [
                '推荐精读迷你源码',
                '`GeeeekExplorer/nano-vllm`（~1,200 行 Python）',
                '`sgl-project/mini-sglang`（~5,000 行官方精炼 Python）',
              ],
            ],
          },
        },
        {
          id: 'mini-engines-learning-path',
          heading: '别硬啃三十万行主仓：借 nano-vllm 与 mini-sglang 读通骨架',
          paragraphs: [
            '直接克隆完整的 vLLM 或 SGLang 从头通读，很容易卡死在各种模型兼容和插件胶水里。更省时间的办法是分三步走：先跑通本模块 `lab4_1`–`lab4_5` 把单个算法不变量验清楚；接着花一个下午读完 **`GeeeekExplorer/nano-vllm`**（约 1,200 行），盯紧 `block_manager.py`、`scheduler.py`、`model_runner.py`（CUDA Graph 捕获与重放）和 `llm_engine.py` 这 4 个文件。',
            '最后再看 SGLang 官方维护的 **`sgl-project/mini-sglang`**（约 5,000 行），重点细读 `radix_cache.py` 的树边分裂和 `scheduler.py` 的异步重叠调度队列。把这两份小引擎在脑子里走通一遍，再翻生产主仓就能几分钟直接定位热点代码。',
          ],
          callout: {
            type: 'insight',
            title: 'Zero-Overhead Overlap 究竟省掉了哪几毫秒？',
            body: '朴素循环里，每步 Decode 算完 `sample` 后 CPU 都要等 `cudaStreamSynchronize` 把新 Token ID 拷回来，才能判断 `<EOS>` 并提交下一步——每步凭空多出 **2–5 ms 的 GPU 空窗**。Overlap Scheduler 的做法是不等回传，先假设请求没结束、放一个占位符（Future Token）提前把第 $t+1$ 步的 GPU 核排进 Stream，让 GPU 内部直接读第 $t$ 步刚写好的显存槽位，彻底藏掉 CPU 调度时间。',
          },
        },
        {
          id: 'rtx-pro-6000-96gb-playbook',
          heading: '个人 RTX PRO 6000（96GB Blackwell）显存账本与实测剧本',
          paragraphs: [
            '单卡 **RTX PRO 6000（96GB GDDR7，~1.8 TB/s，Blackwell SM120）** 最大的好处是摆脱了 24GB 消费卡只能测小模型的限制，又不需要折腾多卡 PCIe/TP 通信：既能单卡高并发跑 32B-FP8，也能单卡塞下 70B/72B-FP8 做真实压测。',
            '下表由 `rtx_pro_6000_vllm_sglang_bench.py` 按 `gpu_memory_utilization = 0.92`（88.3 GB 可用显存，扣 3.5 GB 给 CUDA Graph 与激活工作区）算出，可直接拿来对照规划单卡并发：',
          ],
          table: {
            headers: [
              '推荐模型 Preset（单卡 96GB）',
              '权重显存',
              '剩余 KV 池',
              'FP8 KV / Token',
              '总 KV 容量（Token）',
              '并发 4K 序列上限 & 实验定位',
            ],
            rows: [
              [
                '**`Qwen2.5-32B-Instruct-FP8`**',
                '32.5 GB',
                '**52.3 GB**',
                '128.0 KB/tok',
                '$\\approx 428{,}605$',
                '**~105 条** · 96GB 甜点：最适合高并发 Chunked Prefill / Prefix Cache 消融',
              ],
              [
                '**`DeepSeek-R1-Distill-Qwen-32B` (FP8)**',
                '32.5 GB',
                '**52.3 GB**',
                '128.0 KB/tok',
                '$\\approx 428{,}605$',
                '**~105 条** · 适合长思维链 CoT Decode-Heavy 与投机解码实测',
              ],
              [
                '**`Llama-3.3-70B-Instruct` (FP8 + FP8 KV)**',
                '70.6 GB',
                '14.2 GB',
                '160.0 KB/tok',
                '$\\approx 93{,}192$',
                '**~23 条** · 单卡 70B：务必开 `--kv-cache-dtype fp8` 把并发容量翻倍',
              ],
              [
                '**`Qwen2.5-72B-Instruct-FP8` (+ FP8 KV)**',
                '72.7 GB',
                '12.1 GB',
                '160.0 KB/tok',
                '$\\approx 79{,}430$',
                '**~19 条** · 80GB 卡会 OOM，96GB 单卡可稳跑并观测 KV Preemption 边界',
              ],
            ],
          },
          code: {
            lang: 'bash',
            filename: 'rtx_pro_6000_ablation_playbook.sh',
            caption: 'RTX PRO 6000（96GB）四步压测命令（vLLM V1 vs SGLang，零依赖客户端直出 CSV）',
            content: `# === Step 0: 本地或服务器端先查看 96GB 显存账本与全部消融启动命令 ===
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py \\
  --print-commands --model-preset qwen2.5-32b-fp8

# === Step 1 (Terminal 1): 启动 vLLM V1 配置（FP8 + Chunked Prefill 1024 + APC）===
VLLM_USE_V1=1 vllm serve Qwen/Qwen2.5-32B-Instruct-FP8 \\
  --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.92 --max-model-len 32768 \\
  --quantization fp8 --kv-cache-dtype fp8 \\
  --enable-chunked-prefill --max-num-batched-tokens 1024 --enable-prefix-caching

# === Step 2 (Terminal 2): 运行内置零依赖流式压测（75% 共享前缀，导出 TTFT/ITL/Goodput CSV）===
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --benchmark \\
  --base-url http://127.0.0.1:8000 \\
  --model Qwen/Qwen2.5-32B-Instruct-FP8 \\
  --label vllm_v1_fp8_chunked1024_apc \\
  --concurrency 16 --num-requests 64 --shared-prefix-ratio 0.75 \\
  --csv-out rtx_pro_6000_bench.csv

# === Step 3 (对照组): 切换 SGLang（RadixAttention + LPM 调度 + FP8 KV）跑相同压测 ===
python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-32B-Instruct-FP8 \\
  --host 0.0.0.0 --port 30000 --mem-fraction-static 0.90 --context-length 32768 \\
  --quantization fp8 --kv-cache-dtype fp8_e4m3 \\
  --chunked-prefill-size 1024 --schedule-policy lpm`,
          },
        },
        {
          id: 'production-troubleshooting-matrix',
          heading: '线上排障速查表：盯住四个指标直接反推该改什么参数',
          paragraphs: [
            '线上值班调性能最忌讳盲目乱试参数。先把引擎暴露的 **TTFT P50/P99、ITL P50/P99、KV Cache 占用与 Preemption 次数、GPU 利用率** 这四组曲线拉出来，基本一眼就能对上根因：',
            '顺手记住三条压测规矩：先发 3–5 条热身请求过掉 `torch.compile` 和 CUDA Graph 捕获再计时；至少扫 `concurrency = 1, 4, 16, 64` 画出完整延迟-吞吐曲线；测冷 Prefill 时务必关掉共享前缀或加随机盐，别被上次压测留下的 Prefix Cache 骗了。',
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
                '长 Prompt Prefill 一次性吃掉过多单步时间，拖卡在途 Decode',
                '开启并收紧 Chunked Prefill 预算：vLLM `--max-num-batched-tokens 512` / SGLang `--chunked-prefill-size 512`',
              ],
              [
                '多轮 Agent / RAG 场景下 **TTFT 居高不下**、Prefill 算力常年 100%',
                '重复 System Prompt 与多轮历史前缀未命中复用，反复重算',
                '开启 vLLM `--enable-prefix-caching` 或 SGLang RadixAttention + `--schedule-policy lpm`；排查业务侧是否在开头拼入了动态时间戳破坏前缀匹配',
              ],
              [
                '日志频现 **Preemption / Recomputation**，KV Cache 占用长期钉死 99%',
                '并发序列总上下文撞上 $B_{\\max}^{\\text{KV}}$ 显存容量天花板',
                '启用 `--kv-cache-dtype fp8`（SGLang `fp8_e4m3`）直接翻倍 KV 容量；将 `--gpu-memory-utilization` 提至 `0.92`；合理收紧 `--max-model-len`',
              ],
              [
                '小 Batch Decode 时每步很短（<10 ms）但 **GPU 利用率 <50%、吞吐上不去**',
                'Python Host 调度与 CUDA Kernel Launch 开销主导（CPU-Bound）',
                '不要在线上残留 `--enforce-eager`；确保开启 Piecewise/Decode CUDA Graph，升级至 vLLM V1 或开启 SGLang Overlap Scheduler',
              ],
              [
                '低并发（1–4 用户）单流输出慢（如 70B-FP8 仅 ~22 tok/s）且 GPU 算力空转',
                '触及 GDDR7/HBM 单次权重搬运的物理带宽墙（Memory-Bound）',
                '启用无损投机解码（SGLang `--speculative-algorithm EAGLE`、DeepSeek MTP 或 vLLM N-gram），或切换 W4A16 AWQ / Blackwell NVFP4 减半权重体积',
              ],
            ],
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
            '独立隔离重依赖引擎安装：仅在 CUDA 环境下按需安装 `vllm` 且不重装 Colab 原生 PyTorch，避开内核冲突与重启',
            '四路特性逐步叠加消融（`Baseline → +APC → +Chunked512 → +N-gram Spec`）：吞吐提升 **`1.52×`（`1235.1 → 1873.4 tok/s`）**，P99 ITL 降至 **`19.4 ms`（基线 `51.0 ms`）**',
            '完整输出 Colab L4 (`24GB`, 7B-AWQ 可跑 **`67`** 条 4K 并发序列) vs A100 (`40/80GB`) 选型矩阵与 vLLM V1 / SGLang 生产命令模板',
          ],
          ablationTip:
            '在 `#@param` 中切换 `COLAB_MODEL_ID`（`Qwen2.5-1.5B-Instruct` / `7B-Instruct-AWQ` / `14B-Instruct-AWQ`）、`SHARED_PREFIX_RATIO`（`0.0 → 0.90`）与 `GPU_TIER_GB`（`24.0 / 40.0 / 80.0`），对比不同显卡层级下的最佳组合。',
          goal: '在 Colab L4/A100 独立引擎会话中一次跑透 Prefix Caching、Chunked Prefill、量化与投机解码的端到端生产引擎消融。',
          expectedSignal:
            '生成四路消融对比图与 L4/A100 并发矩阵（7 项 `assert` 全绿）；Colab CUDA 上执行真机 `vllm.LLM`，离线环境自动运行透明 Roofline 校验路径。',
        },
        {
          tier: 'gpu96',
          runtimeTier: 'rtx_pro_6000',
          title: 'NB 4.7 · RTX PRO 6000 (96GB Blackwell) 生产推理与并发 SSE 压测手册',
          notebookPath: 'labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb',
          filePath: 'labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py',
          command:
            'labs/.venv/bin/python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-32b-fp8',
          keyHighlights: [
            '单卡 96GB 并发热力图标定：`Qwen2.5-32B-FP8`（`52.3 GB` KV / `~105` 条 4K 序列）、`Qwen2.5-72B-FP8`（`12.1 GB` KV / `~19` 条 4K 序列 vs **80GB A100/H100 OOM**）与 `Llama-3.3-70B-NVFP4`（`~72` 条 4K 序列）',
            '内置零外部依赖并发 SSE 流式客户端 + CSV 导出校验 + TTFT / ITL CDF 分布绘图，开箱即测本地 vLLM V1 与 SGLang 服务',
            '汇总线上症状→底层根因→精确启动参数的生产排障矩阵，离线时用仿真 trace 同样完整出图验证',
          ],
          ablationTip:
            '切换 `#@param MODEL_PRESET`（`qwen2.5-32b-fp8` / `qwen2.5-72b-fp8` / `llama-3.3-70b-nvfp4`）、`KV_CACHE_DTYPE` 与 `GPU_MEM_UTIL`（`0.80 → 0.95`）；在 96GB 服务器上启动引擎后将 `RUN_LIVE_HTTP_BENCH = True` 并指向 `SERVER_BASE_URL` 即可直出真实 CDF 曲线。',
          goal: '在个人 96GB Blackwell 服务器上把 32B/70B/72B-FP8 与 NVFP4 压测成可复现的 CSV + CDF 性能报告，完成 vLLM V1 vs SGLang 实测调优。',
          expectedSignal:
            '输出 2 张多联图（96GB 并发容量热力图 + TTFT/ITL CDF 分布图）及 9 项 `assert` 全绿，真实压测同步落盘 CSV。',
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
            '7 份 Module 4 Notebook 全部在隔离 `/tmp` 目录以 0 异常、0 占位符通过校验并产出 15 张内嵌 PNG 图表。',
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
            '按 Attention 算子切开计算图后，占 90% 以上发射次数的线性层和融合逐元素算子都能进静态 Graph，同时又不会因为变长 KV 元数据导致捕获失败。',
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
            '72B-FP8 权重占去 72.7 GB 后只剩约 12.1 GB KV 池：默认 BF16 KV（320 KB/tok）只够约 9 条 4K 序列，开启 FP8 KV（160 KB/tok）直接翻倍到 ~19–20 条并减半 KV 读取带宽。',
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
            '块哈希 APC 和 Radix Tree 都依赖从第 0 个 Token 起完全一致的前缀；在 System Prompt 第一行塞入动态时间戳或 UUID 会让每条请求在第 1 个块就分叉，把动态字段挪到固定 System Prompt 后面就能立刻恢复命中率。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook（你的原资料）',
          location: '第 132–140 讲 · nano-vllm 源码拆解、vLLM / SGLang 架构与主流引擎选型对比',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/135',
          level: 'L1',
          format: 'article',
          qualityScore: 4.9,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: '已完成 Mod 4.1–4.6 各项推理核心技术',
          readGuide: '连读第 135 讲（vLLM 架构）、第 137 讲（SGLang 架构）与第 140 讲（选型对比）；如需从零串起引擎组件，回看第 123–131 讲手写 `miniinfer`。',
          note: '最快建立 vLLM vs SGLang 模块映射图谱的中文导读。',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '深入理解 AI Infra（本地 PDF · 你的原资料）',
          location: '第 8.6 节 · 请求负载下的性能曲线与硬件配置选择（PDF 第 357–363 页）',
          url: '/local-pdfs/AI-Infra-Book.pdf#page=357',
          pdfPage: 357,
          level: 'L2',
          format: 'pdf',
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: '已完成第 8 章前五节',
          readGuide: '重点看第 357–363 页在真实 RTX PRO 6000 Blackwell 96GB / H20 / A100 上跑 vLLM 压测时的配置选型决策方法——直接对应你自己的 96GB 服务器压测实验。',
          note: '用真实实测数据教你如何把 96GB 单卡压测报告写成可信的工程结论。',
        },
        {
          sourceId: 'vllm-sglang-tech-blogs',
          sourceTitle: 'vLLM 官方解剖长文 & SGLang v1.0 官方里程碑博客（2025–2026）',
          location: 'Inside vLLM: Anatomy of a High-Throughput LLM Inference System（2025-09）',
          url: 'https://blog.vllm.ai/blog/2025-09-05-anatomy-of-vllm',
          level: 'L2',
          format: 'article',
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: '理解 Continuous Batching、PagedAttention 与 CUDA Graph',
          readGuide: '精读 vLLM V1 完整的 API Server ↔ ZMQ ↔ EngineCore ↔ Worker 多进程无锁解耦架构与 Persistent Batch 设计；随后速览 `lmsys.org/blog/2026-12-04-sglang-v1/` 了解 SGLang v1.0 生产演进。',
          note: '读懂生产级推理引擎软件工程架构的必读一手官方长文。',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering（双语站 · 你的原资料）',
          location: '第 19 章 · 动态与自适应推理引擎优化（含调优 Checklist）',
          url: 'https://aispe.notlate.cn/chapters/ch19/',
          level: 'L2',
          format: 'article',
          qualityScore: 4.9,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: '已了解 vLLM/SGLang 主要启动参数',
          readGuide: '重点看动态批大小调整、KV Cache 水位监控与显存溢出（Preemption）诊断，把书中检查项转化为自己的 RTX PRO 6000 压测排障手册。',
          note: '面向生产级 SLO 调优的系统检查清单。',
        },
        {
          sourceId: 'video-bilibili',
          sourceTitle: 'Bilibili 官方单集 · SGLang_Official & vllm_project',
          location: '《从零手搓 SGLang》第一部分（17 分钟）& vLLM 小课堂：拆解 DeepSeek 生产推理架构（69 分钟）',
          url: 'https://www.bilibili.com/video/BV1yd486hE3X',
          level: 'L3',
          format: 'video',
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: '了解推理引擎核心模块划分',
          readGuide: '先用 17 分钟看 SGLang 官方拆解请求从 HTTP 到 GPU Kernel 的全链路，进阶压测与 DeepSeek 生产级调优再看 vLLM 官方中文小课堂 `BV1cgHP6BEp1`。',
          note: '两大主流推理引擎官方团队在 B 站的中文一手工程分享。',
        },
        {
          sourceId: 'nano-vllm-and-mini-sglang',
          sourceTitle: 'nano-vllm（1200 行）& mini-sglang（5000 行）完整引擎仓库',
          location: 'GeeeekExplorer/nano-vllm · nanovllm/engine/model_runner.py',
          url: 'https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py',
          level: 'L3',
          format: 'code',
          qualityScore: 5,
          estimatedMinutes: 45,
          isUserSource: false,
          prerequisite: '能独立运行 PyTorch 推理脚本',
          readGuide: '按顺序精读 `nano-vllm` 的 4 个核心文件：`llm_engine.py` → `scheduler.py` → `block_manager.py` → `model_runner.py`（含 CUDA Graph 捕获与 TP），再用本站 `rtx_pro_6000_vllm_sglang_bench.py` 在 96GB 卡上做真机消融压测。',
          note: '花一个周末读透 `nano-vllm` 再过渡到 `mini-sglang`，胜过盲目啃十万行大仓库一个月。',
        },
        {
          sourceId: 'flashinfer',
          sourceTitle: '原始论文 · FlashInfer（Ye et al., MLSys 2025 Best Paper）',
          location: 'arXiv:2501.01005 · FlashInfer: Efficient and Customizable Attention Engine for LLM Serving',
          url: 'https://arxiv.org/abs/2501.01005',
          level: 'L4',
          format: 'paper',
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: '已理解 PagedAttention、RadixAttention 与 FlashAttention 分块机制',
          readGuide: '精读 Section 3（BSR 稀疏块抽象如何统一 Paged/Ragged/Radix KV 存储）与 Section 4（Plan-Run 两阶段负载均衡如何解决变长序列 Warp 负载不均），跳过汇编微调细节。',
          note: 'vLLM 与 SGLang 共同依赖的 2025–2026 推理 Attention 内核引擎底座论文。',
        },
      ],
    },
  ],
};

export default mod4;
