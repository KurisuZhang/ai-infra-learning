import type { ModuleDef } from '../../types/curriculum';

export const MOD1: ModuleDef = {
  id: 'mod1',
  number: '01',
  title: '现代 LLM 架构与量化估算地基',
  subtitle: 'Roofline 第一性原理 · RMSNorm/SwiGLU/RoPE/MoE · KV Cache 墙与 DeepSeek MLA',
  estimatedHours: 6,
  accent: 'indigo',
  description:
    '面向具备经典 CS 与深度学习基础的学习者，建立 2025–2026 现代 AI Infra 的定量思维底座：用算术强度与 Roofline 穿透算力/带宽迷雾，并从字节级账本理解现代 Transformer 骨干与 MLA/MoE 架构演进。',
  lessons: [
    // =========================================================================
    // Lesson 1.1: Roofline & Quantitative Estimation
    // =========================================================================
    {
      id: 'mod1-roofline',
      moduleId: 'mod1',
      number: '1.1',
      title: '编程抽象上移与 Roofline 量化估算',
      subtitle: '用三行第一性原理方程穿透算力与带宽迷雾，精准计算 $B^*$、TTFT 与 TPOT',
      readingMinutes: 16,
      difficulty: '基础',
      tags: ['Roofline', 'Arithmetic Intensity', 'Critical Batch Size', 'Prefill vs Decode', 'RTX PRO 6000'],
      summary:
        '传统深度学习习惯用 FLOPs 和参数量估算模型快慢，但在现代大模型系统中，数据从 HBM/GDDR7 搬运到计算单元的字节成本往往比浮点计算本身高出两个数量级。本课建立 Roofline 量化账本，推导出硬件拐点 $I_{\\text{ridge}}$ 与临界批大小 $B^*$，并量化剖析 RTX PRO 6000 96GB / H100 / A100 上的 Prefill 与 Decode 性能上限。',
      oldVsNew: {
        oldTitle: '经典 DL 习惯：只看参数量与总 FLOPs，以为「算力翻倍 = 速度翻倍」',
        oldDesc:
          '在 CNN 与早期小模型训练时代，卷积权重被整张特征图高频复用，算子默认处于 Compute-Bound 区域；开发者习惯把 PyTorch 模型当黑盒，用 FLOPs 直接替代真实延迟。',
        newTitle: '2025–2026 AI Infra 范式：算术强度（FLOPs/Byte）与显存带宽墙主导系统设计',
        newDesc:
          '自回归 Decode 每生成 1 个 Token 都要把整份权重从显存完整扫过一遍，单请求算术强度低至 $1\\text{–}4\\text{ FLOPs/Byte}$，超过 99% 的时间耗费在显存搬运（Memory-Bound）而非 Tensor Core 计算。',
        whyChanged:
          '近十年 GPU Tensor Core 峰值算力（TFLOPS）暴涨数十倍，而显存带宽（TB/s）仅提升数倍，硬件拐点被推高至 $150\\text{–}600\\text{ FLOPs/Byte}$，系统瓶颈彻底从「算不过来」转向「喂不饱算力」。',
      },
      sections: [
        {
          id: 'abstraction-shift',
          heading: '从算法黑盒到字节账本：AI Infra 的编程抽象上移',
          paragraphs: [
            '在经典深度学习课程里，我们关心的核心对象是**损失函数、梯度流与参数量**；然而当你把一个 32B 或 70B 参数的模型放进真实 GPU 时，决定它每秒吐出 12 个 Token 还是 1200 个 Token 的，不再是模型表达能力，而是**数据在芯片存储层次之间流动的物理速度**。',
            '任何一次神经网络前向传播，本质上都由两项不可压缩的物理时间决定：在计算单元（CUDA Core / Tensor Core）执行浮点乘加的时间 $T_{\\text{math}}$，以及把权重、激活和 KV Cache 从主显存（HBM3 / HBM3e / GDDR7）搬运到片上计算单元的时间 $T_{\\text{mem}}$。在最乐观的完全流水重叠假设下，算子执行时间受限于二者的较大值：$T_{\\text{total}} \\approx \\max(T_{\\text{math}},\\, T_{\\text{mem}})$。',
            '为了脱离具体算子大小、直接刻画计算与访存的相对密度，体系结构领域引入了**算术强度（Arithmetic Intensity, AI）**——即平均每从主显存搬运 1 字节数据，能够执行多少次浮点运算。这一无量纲比率是贯通本课程全部五大模块（架构、内核、分布式、推理、训练）的第一把标尺。',
          ],
          formula: {
            latex: '\\text{AI} = \\frac{\\text{FLOPs}}{\\text{Memory Bytes}}, \\qquad T_{\\text{math}} = \\frac{\\text{FLOPs}}{F_{\\text{peak}}}, \\qquad T_{\\text{mem}} = \\frac{\\text{Bytes}}{B_{\\text{mem}}}',
            caption: '算术强度与执行时间下界：实际 GPU 耗时由计算时间与访存时间中的短板决定。',
          },
          callout: {
            type: 'insight',
            title: '为什么量化估算必须先用 Dense 算力，而非厂商宣传的 2:4 稀疏峰值？',
            body: 'GPU 规格表常标出带有「2:4 Structured Sparsity」的翻倍算力（例如 RTX PRO 6000 宣传 4000 FP4 AI TOPS，实则 Dense 峰值为 $2000\\text{ TFLOPS}$；H100 宣传 1979 BF16 TFLOPS，Dense 峰值为 $989\\text{ TFLOPS}$）。由于主流 LLM 权重极少满足硬件 2:4 稀疏约束，工程 Roofline 建模**必须一律采用 Dense Tensor Core 峰值**，否则拐点估算会直接偏差 2 倍。',
          },
        },
        {
          id: 'ridge-point-and-bstar',
          heading: '硬件拐点 Ridge Point 与临界批大小 B* 的精确推导',
          paragraphs: [
            '令计算时间等于访存时间 $T_{\\text{math}} = T_{\\text{mem}}$，便可得到每张 GPU 在特定精度下的**硬件拐点（Ridge Point）** $I_{\\text{ridge}} = F_{\\text{peak}} / B_{\\text{mem}}$（单位：FLOPs/Byte）。只有当算子的算术强度 $\\text{AI} \\ge I_{\\text{ridge}}$ 时，GPU 才进入算力打满的 **Compute-Bound** 区间；否则无论 Tensor Core 多强，有效算力都被死死钉在 $\\text{AI} \\cdot B_{\\text{mem}}$ 的斜坡上（**Memory-Bound**）。',
            '现在对 LLM 中占 90%+ 算力的线性层投影 $Y = X W$ 做一次精确推导：设输入矩阵 $X \\in \\mathbb{R}^{B \\times d_{\\text{in}}}$（批大小含 $B$ 个 Token），权重 $W \\in \\mathbb{R}^{d_{\\text{in}} \\times d_{\\text{out}}}$，每参数占 $b_w$ 字节（BF16 为 2B，FP8 为 1B，W4A16 为 0.5B）。当 $B \\ll d_{\\text{in}}, d_{\\text{out}}$（典型 Decode 阶段）时，读写激活体积远小于读取权重，总乘加计算量为 $2 B d_{\\text{in}} d_{\\text{out}}$ FLOPs，主显存访存量约为 $b_w d_{\\text{in}} d_{\\text{out}}$ Bytes，于是得到极其简洁的线性层 Decode 算术强度与**临界批大小（Critical Batch Size）** $B^*$：',
          ],
          formula: {
            latex: 'I_{\\text{ridge}} = \\frac{F_{\\text{peak}}}{B_{\\text{mem}}}, \\qquad \\text{AI}_{\\text{linear}}(B) \\approx \\frac{2B}{b_w}, \\qquad B^* = \\frac{b_w}{2} \\cdot I_{\\text{ridge}}',
            caption: '临界批大小 $B^*$ 公式：Decode 批大小只有超过 $B^*$ 才能跨过带宽墙、吃满 Tensor Core。',
          },
          callout: {
            type: 'quant',
            title: '反直觉的量化红利：为什么 W4A16 把 B* 压低 4 倍，而 FP8 的 B* 不变？',
            body: '在 **RTX PRO 6000 (96GB, $1792\\text{ GB/s}$)** 上：BF16 Dense 峰值 $500\\text{ TFLOPS}$，拐点 $I_{\\text{ridge}}(\\text{BF16}) = 279.0$，因 $b_w=2$ 故 $B^*(\\text{BF16}) = 279$。切换至 **FP8**（$b_w=1$）时，显存权重减半的同时 Blackwell FP8 Tensor Core 峰值也翻倍至 $1000\\text{ TFLOPS}$，拐点翻倍到 $558.0$，所以 $B^*(\\text{FP8}) = \\frac{1}{2}\\times 558 = 279$（吞吐上限翻倍，但打满算力仍需 $B \\approx 279$）。而切换到 **W4A16**（$b_w=0.5$，计算仍走 BF16 单元）时，访存缩减 4 倍而算力顶棚仍是 $500\\text{ TFLOPS}$，临界批大小骤降至 $B^*(\\text{W4A16}) = \\frac{0.5}{2}\\times 279 \\approx 70$！',
          },
          table: {
            headers: ['GPU 硬件型号', '显存容量', '显存带宽', 'Dense BF16 / FP8 / FP4', 'Ridge (BF16)', '$B^*$ (BF16 / FP8)', '$B^*$ (W4A16)'],
            rows: [
              ['NVIDIA T4 (Colab Free)', '16 GB', '320 GB/s', '65 / N/A / N/A TFLOPS', '203.1 F/B', '203 / —', '51'],
              ['NVIDIA L4 (Colab Pro)', '24 GB', '300 GB/s', '121 / 242 / N/A TFLOPS', '403.3 F/B', '403 / 403', '101'],
              ['NVIDIA A100 SXM4', '80 GB', '2039 GB/s', '312 / N/A / N/A TFLOPS', '153.0 F/B', '153 / —', '38'],
              ['**RTX PRO 6000 Blackwell**', '**96 GB**', '**1792 GB/s**', '**500 / 1000 / 2000 TFLOPS**', '**279.0 F/B**', '**279 / 279**', '**70**'],
              ['NVIDIA H100 SXM5', '80 GB', '3350 GB/s', '989 / 1979 / N/A TFLOPS', '295.2 F/B', '295 / 295', '74'],
              ['NVIDIA B200 SXM', '192 GB', '8000 GB/s', '2250 / 4500 / 9000 TFLOPS', '281.2 F/B', '281 / 281', '70'],
            ],
          },
        },
        {
          id: 'prefill-decode-reality',
          heading: 'Prefill 与 Decode 的物理鸿沟，以及 96GB 单卡的现实约束',
          paragraphs: [
            '大模型推理被天然撕裂为两个物理特性截然相反的阶段：**Prefill（预填充）** 一次性并行处理长度为 $S$ 的整个 Prompt，等价于让有效批大小瞬间放大为 $B \\cdot S$（例如单请求 $S=2048 \\gg B^*=279$），因此 Prefill 绝大多数时间是典型的 **Compute-Bound**，其首字延迟 **TTFT** 近似正比于 $2 N_{\\text{active}} S / F_{\\text{peak}}$（加上长上下文的 $O(S^2)$ 注意力项）。',
            '进入 **Decode（逐词解码）** 后，每步仅新生成 1 个 Token，矩阵-矩阵乘（GEMM）退化为矩阵-向量乘（GEMV）。此时单步延迟 **TPOT（Time Per Output Token）** 由搬运整份活跃权重加全部历史 KV Cache 的显存时间主宰：$T_{\\text{TPOT}} \\approx (W_{\\text{bytes}} + \\text{KV}_{\\text{bytes}}) / B_{\\text{mem}}$。',
            '在单卡 **RTX PRO 6000 (96GB GDDR7 ECC)** 上运行 **Llama-3-70B** 的定量账本极具启发性：BF16 权重高达 141 GB（直接 OOM）；量化到 **FP8** 后权重仅 70.6 GB（总计 72.9 GB 轻松装入 96 GB，而 80 GB H100 仅剩 ~7 GB 捉襟见肘！）。此时在 `ctx=2048` 下增大 Batch Size，Batch 从 1 扩到 64 时 TPOT 仅从 $39.56\\text{ ms}$ 微增至 $51.36\\text{ ms}$，而总吞吐却从 $25\\text{ tok/s}$ 飙升 **50 倍**至 $1246\\text{ tok/s}$！但注意：**在 Batch 远未达到算力拐点 $B^*=279$ 之前，Batch=128 的 KV Cache 已膨胀至 40 GB，叠加 70.6 GB 权重率先触发 96GB 显存容量 OOM**——这正是为什么现代推理系统把「KV Cache 压缩与分页管理」视为生死线的第一性原因。',
          ],
          table: {
            headers: ['RTX PRO 6000 (96GB) 部署组合', '单卡装机状态', '理想 TTFT ($S=2048$)', '理想 TPOT ($B=1$)', '单流解码速率', 'Decode AI / Ridge'],
            rows: [
              ['Llama-3-8B · BF16', 'YES (18.0 / 96 GB)', '68.0 ms (Compute)', '9.11 ms (Memory)', '109.7 tok/s', '1.0 / 279'],
              ['Qwen2.5-32B · BF16', 'YES (68.2 / 96 GB)', '273.9 ms (Compute)', '36.87 ms (Memory)', '27.1 tok/s', '1.0 / 279'],
              ['Qwen2.5-32B · FP8', 'YES (34.8 / 96 GB)', '136.9 ms (Compute)', '18.43 ms (Memory)', '54.3 tok/s', '2.1 / 558'],
              ['Llama-3-70B · BF16', 'OOM (144.4 / 96 GB)', '589.0 ms (Compute)', '79.12 ms (Memory)', '12.6 tok/s', '1.0 / 279'],
              ['**Llama-3-70B · FP8**', '**YES (72.9 / 96 GB)**', '**294.5 ms (Compute)**', '**39.56 ms (Memory)**', '**25.3 tok/s**', '**2.1 / 558**'],
              ['**Llama-3-70B · W4A16**', '**YES (37.9 / 96 GB)**', '**589.0 ms (Compute)**', '**20.06 ms (Memory)**', '**49.8 tok/s**', '**4.1 / 279**'],
            ],
          },
        },
        {
          id: 'roofline-code',
          heading: '手写 20 行 Roofline 执行估算核心逻辑',
          paragraphs: [
            '不要依赖模糊的直觉判断瓶颈，养成「先算字节账、再写代码」的习惯。下面这段精简逻辑（完整版见 `lab1_1_roofline_calculator.py`）只需输入活跃参数量、KV 体积与硬件参数，即可精确给出每步 Decode 的计算时间、显存时间、算术强度与实际瓶颈判定：',
          ],
          code: {
            lang: 'python',
            filename: 'roofline_decode_estimator.py',
            caption: '结合权重搬运与 KV Cache 读取的精确 Decode Roofline 估算函数（包含 $B^*$ 临界点计算）',
            content: `def analyze_decode_step(
    active_params_b: float,
    kv_bytes_per_tok: float,
    weight_bytes_per_param: float,
    mem_bw_gb_s: float,
    peak_tflops: float,
    batch_size: int,
    ctx_len: int,
) -> dict:
    # 1. 线性层 FLOPs (2 * N_active * B)，长序列下叠加 Attention 点积
    flops = 2.0 * active_params_b * 1e9 * batch_size
    # 2. HBM 访存字节 = 整份活跃权重 + B 个请求的全部历史 KV Cache
    weight_bytes = active_params_b * 1e9 * weight_bytes_per_param
    kv_bytes = batch_size * ctx_len * kv_bytes_per_tok
    total_bytes = weight_bytes + kv_bytes

    ai = flops / total_bytes
    ridge = (peak_tflops * 1e3) / mem_bw_gb_s
    t_math_ms = (flops / (peak_tflops * 1e12)) * 1e3
    t_mem_ms = (total_bytes / (mem_bw_gb_s * 1e9)) * 1e3
    tpot_ms = max(t_math_ms, t_mem_ms)

    return {
        "ai_flops_per_byte": round(ai, 2),
        "ridge_point": round(ridge, 1),
        "critical_batch_b_star": round((weight_bytes_per_param / 2.0) * ridge),
        "bottleneck": "Compute-Bound" if t_math_ms >= t_mem_ms else "Memory-Bound",
        "ideal_tpot_ms": round(tpot_ms, 2),
        "total_tok_s": round(batch_size / (tpot_ms / 1e3), 1),
    }

# 单卡 RTX PRO 6000 (96GB, 1792 GB/s, 1000 TFLOPS FP8) 运行 Llama-3-70B FP8
print(analyze_decode_step(70.55, 320 * 1024, 1.0, 1792.0, 1000.0, batch_size=1, ctx_len=2048))
print(analyze_decode_step(70.55, 320 * 1024, 1.0, 1792.0, 1000.0, batch_size=64, ctx_len=2048))`,
          },
        },
      ],
      simulator: {
        id: 'roofline-estimator',
        title: '交互式 Roofline 模型与大模型执行估算器',
        guidePrompt:
          '选择 RTX PRO 6000 96GB 与 Llama3-70B，先对比 BF16 vs FP8 vs W4A16 显存拆解与 OOM 状态，再拖动 Batch Size 滑块观察 Decode 红点向硬件拐点爬升的过程！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 1.1: Roofline 量化模型与真实 GPU 带宽/算力微基准',
          notebookPath: 'labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb',
          filePath: 'labs/01_llm_quant/lab1_1_roofline_calculator.py',
          command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_1_roofline_calculator.py',
          goal: '在 Colab L4/A100（或本地 Mac）上实测真实 Streaming 显存带宽与多尺寸 GEMM 算力爬坡曲线并直接绘入 Log-Log Roofline，同时生成 T4/L4/A100/H100/RTX PRO 6000 (96GB) 部署矩阵。',
          expectedSignal:
            '实测流带宽（本地 MPS `38.4 GB/s` @ 201 MB）与 GEMM 爬坡（`0.07 -> 1.58 TFLOPS`）落于物理 Roofline 包络内；RTX PRO 6000 96GB BF16 Ridge=`279.0 F/B`、$B^*(\\text{W4A16})=70$，Llama-3-70B BF16=OOM 而 FP8/W4A16=FIT，10 项 `assert` 全过。',
          keyHighlights: [
            '实测真实显存流带宽（Memory-Bound）与 GEMM 规模爬坡（Compute-Bound）并叠加在理论 Roofline 折线上',
            '定量剖析 RTX PRO 6000 (96GB) 上 Llama-3-70B：BF16 OOM vs FP8/W4A16 FIT，以及 W4A16 将 $B^*$ 压低 4× 至 70 的机理',
            '纳入 DeepSeek-V3 MoE 专家激活概率模型，区分总参数显存与单步活跃权重访存',
          ],
          ablationTip:
            '调整 `#@param TARGET_GPU_KEY`（`rtx_pro_6000`/`h100_sxm`/`a100_40g`/`l4`）、`PRECISION`（`bf16`/`fp8`/`w4a16`）与 `DECODE_BATCH`（1 → 128），直观看见 Decode 点逼近拐点却先触发 KV Cache 显存 OOM。',
        },
        {
          tier: 'mac',
          title: 'Mod 1 自动化单元测试套件（10 项定量断言）',
          filePath: 'labs/01_llm_quant/test_mod1.py',
          command: 'labs/.venv/bin/pytest labs/01_llm_quant/test_mod1.py -v',
          goal: '自动校验硬件 Roofline 方程、显存账本与现代 Transformer 模块数值精度断言。',
          expectedSignal: '终端显示 `10 passed`，耗时约 0.3s，无任何 Warning。',
        },
      ],
      quiz: [
        {
          question:
            '在单卡 RTX PRO 6000（96GB GDDR7，带宽 $1792\\text{ GB/s}$，Dense BF16 $500\\text{ TFLOPS}$，Dense FP8 $1000\\text{ TFLOPS}$）上以 Batch=1 运行 Llama-3-70B FP8 Decode，首要瓶颈与理想 TPOT 下限约为多少？',
          options: [
            '受限于 FP8 Tensor Core 算力，TPOT 约 $0.15\\text{ ms}$',
            '受限于 GDDR7 显存带宽（Memory-Bound），仅搬运权重即需 $\\approx 39.5\\text{ ms}$（理论上限 ~25 tok/s）',
            '受限于 PCIe Gen5 主机通信带宽，TPOT 约 $550\\text{ ms}$',
            '由于 FP8 算力高达 1000 TFLOPS，Batch=1 已处于 Compute-Bound 区域',
          ],
          answerIndex: 1,
          explanation:
            'Llama-3-70B FP8 权重约 70.6 GB，Batch=1 时搬运权重耗时 $70.6\\text{ GB} / 1792\\text{ GB/s} \\approx 39.4\\text{ ms}$（计入少量 KV Cache 约 39.56 ms）；此时算术强度仅约 2.1 FLOPs/Byte，远低于 FP8 拐点 558 FLOPs/Byte，99.6% 的时间处于 Memory-Bound。',
        },
        {
          question:
            '在同一张 RTX PRO 6000 上，为何将权重精度从 BF16 改为 W4A16 后，线性层 Decode 临界批大小 $B^*$ 从 279 骤降至 70，而改为原生 FP8 后 $B^*$ 仍保持在 279？',
          options: [
            '因为 W4A16 跳过了所有 Attention 层计算',
            '因为 W4A16 令权重访存缩小 4 倍但计算仍在 BF16 单元（峰值不变），所以 $B^* = \\frac{0.5}{2} I_{\\text{ridge}}(\\text{BF16}) \\approx 70$；而原生 FP8 令权重访存减半的同时计算峰值也翻倍，二者抵消使 $B^*$ 不变',
            '因为 FP8 在 Blackwell 上不支持批处理',
            '因为 W4A16 的反量化必须由 CPU 完成',
          ],
          answerIndex: 1,
          explanation:
            '由公式 $B^* = \\frac{b_w}{2} \\cdot \\frac{F_{\\text{peak}}}{B_{\\text{mem}}}$ 可直接看出：FP8 让 $b_w$ 减半、$F_{\\text{peak}}$ 翻倍，乘积不变（绝对延迟减半且总吞吐顶棚翻倍）；而 W4A16 只把 $b_w$ 压到 0.5 字节、$F_{\\text{peak}}$ 维持 BF16，因此更小的 Batch 就能吃满算力。',
        },
        {
          question:
            '在单卡 96GB GPU 上部署 Llama-3-70B FP8（`ctx=2048`）时，为什么很难靠单纯增大 Batch Size 达到 $B^*=279$ 的 Compute-Bound 理想区？',
          options: [
            '因为 PyTorch 限制最大 Batch Size 不超过 64',
            '因为 KV Cache 显存随 Batch 线性增长，在 Batch=128 时 KV Cache 就达到 40 GB，叠加 70.6 GB 权重先于算力拐点触发显存容量 OOM',
            '因为 Batch 增大后显存带宽会线性下降',
            '因为 Decode 阶段永远不需要读取 KV Cache',
          ],
          answerIndex: 1,
          explanation:
            '这正是大模型推理的「容量墙先于算力拐点到来」现象：权重占掉 70.6 GB 后仅剩 ~25 GB 空间，单请求 2K 上下文 KV 约 0.31 GB，因此最大并发在 Batch≈64–80 即逼近显存上限，必须结合 KV 量化、GQA/MLA 或多卡并行才能继续推高并发。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 1–2 章 · 量化分析方法论与 Roofline 模型',
          note: '系统建立字节级与微秒级账本分析框架，涵盖 RTX PRO 6000 / H100 / GB200 真实参数对比。',
        },
        {
          sourceId: 'jax-scaling-book',
          sourceTitle: 'How to Scale Your Model (DeepMind / JAX Scaling Book)',
          location: 'Part 1 & Part 7 · Rooflines & Inference Critical Batch Size',
          note: '最清晰的第一性原理推导，涵盖计算/HBM/互联三大屋顶与临界批大小解析式。',
          url: 'https://jax-ml.github.io/scaling-book/',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 3 章 · 硬件 Roofline 与单机推理性能账本',
          note: '面向推理视角的中文工程拆解，直观连接理论拐点与真实引擎吞吐。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'stanford-cs336',
          sourceTitle: 'Stanford CS336: Language Modeling from Scratch',
          location: 'Lecture 2 & Assignment 1 · Resource Accounting',
          note: '要求学习者手算每层矩阵乘法 FLOPs 与显存占用，建立严格的资源会计习惯。',
          url: 'https://cs336.stanford.edu/',
        },
      ],
    },

    // =========================================================================
    // Lesson 1.2: Modern LLM Backbone Evolution
    // =========================================================================
    {
      id: 'mod1-modern-backbone',
      moduleId: 'mod1',
      number: '1.2',
      title: '现代 LLM 骨干演进：RMSNorm、SwiGLU、RoPE 与 MoE',
      subtitle: '为什么 2025–2026 模型集体告别 Post-LN、GELU、绝对位置编码与纯稠密 MLP',
      readingMinutes: 16,
      difficulty: '基础',
      tags: ['RMSNorm', 'SwiGLU', 'RoPE', 'Fine-Grained MoE', 'DeepSeek-V3'],
      summary:
        '从系统与硬件视角重审现代 Transformer 骨干的四大进化：Pre-RMSNorm 为何比 LayerNorm 更适合片上融合、SwiGLU 的 $8/3\\,d$ 维度对齐秘密、RoPE 复数旋转如何保证相对位置内积不变性，以及细粒度 MoE 如何将「知识容量」与「单步算力」彻底解耦。',
      oldVsNew: {
        oldTitle: '2017–2021 经典 Transformer：Post-LN + ReLU/GELU + 绝对位置编码 + Dense FFN',
        oldDesc:
          '每层归一化需计算均值和方差两次规约，FNN 为 2 矩阵固定 $4d$ 扩张，位置编码固化最大长度，模型参数规模与每 Token 推理计算量 $2N$ 死死绑定。',
        newTitle: '2025–2026 现代标准：Pre-RMSNorm + SwiGLU + RoPE + 细粒度 MoE',
        newDesc:
          'RMSNorm 消除均值规约以利融合；SwiGLU 以 3 矩阵提升表达力；RoPE 通过复平面旋转实现相对位置外推；细粒度 MoE（如 DeepSeek-V3 671B/37B）实现容量与算力解耦。',
        whyChanged:
          '当模型迈向百亿至万亿参数与 128K+ 上下文后，训练稳定性、Elementwise 访存带宽、长序列外推与单 Token 推理成本共同逼迫架构向硬件友好形态收敛。',
      },
      sections: [
        {
          id: 'pre-rmsnorm-swiglu',
          heading: 'Pre-RMSNorm 与 SwiGLU：稳定性与访存效率的双赢',
          paragraphs: [
            '现代开源旗舰（Llama-3、Qwen2.5/Qwen3、DeepSeek-V3）全部采用 **Pre-Norm**（将归一化放在 Attention/FFN 子层之前，保持残差主干为干净恒等映射，消除深层梯度爆炸并大幅减少 Warmup 依赖），并将经典 LayerNorm 替换为 **RMSNorm（Root Mean Square Normalization）**。',
            'LayerNorm 需要先全行规约求均值 $\\mu$，再中心化求方差 $\\sigma^2$；而 RMSNorm 实证表明「重中心化」对大模型收敛几乎无贡献，真正关键的是「重缩放」。去掉均值减法后，单次核函数少了一次归约与偏置参数读取，在 Memory-Bound 的 Elementwise 阶段可提速 10%–30%，极易与前置 Residual Add 融合成单个 Triton/CUDA 内核。',
            '在 FFN 层，经典 2 矩阵结构 $\\text{GELU}(x W_1) W_2$（中间维 $4d$，参数量 $8d^2$）已被 **SwiGLU** 取代。SwiGLU 引入门控分支共需 **3 个矩阵**（$W_{\\text{gate}}, W_{\\text{up}}, W_{\\text{down}}$）；为与经典 FFN 保持相同参数量与 FLOPs，中间维度设为 $d_{\\text{ff}} \\approx \\frac{8}{3} d$，并**向上取整为 128 或 256 的整数倍**（如 Llama-3-8B 中 $d=4096$，$d_{\\text{ff}}=14336 = 112 \\times 128$），以确保 GEMM 维度完美匹配 GPU Tensor Core 的 Tile 切块与 128-bit 向量化对齐！',
          ],
          formula: {
            latex: '\\text{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^{d} x_i^2 + \\epsilon}} \\odot \\gamma, \\qquad \\text{SwiGLU}(x) = \\Big(\\text{SiLU}(x W_{\\text{gate}}) \\odot (x W_{\\text{up}})\\Big) W_{\\text{down}}',
            caption: 'Pre-RMSNorm 消除均值规约；SwiGLU 在工程中常将 $W_{\\text{gate}}$ 与 $W_{\\text{up}}$ 合并为一次大 GEMM 提升算术强度。',
          },
          callout: {
            type: 'insight',
            title: '工业推理引擎的隐形优化：Gate + Up 权重矩阵垂直拼接',
            body: '在 vLLM / SGLang 与 Megatron-LM 中，几乎从不分别执行 `x @ W_gate` 和 `x @ W_up` 两次小 GEMM，而是预先把两者拼接成 $W_{\\text{gate\\_up}} \\in \\mathbb{R}^{d \\times 2 d_{\\text{ff}}}$，一次 GEMM 读完输入 $x$ 后再在片上融合 `SiLU(a) * b`，直接省掉一次输入激活访存并减少 1 次 Kernel Launch！',
          },
        },
        {
          id: 'rope-geometry',
          heading: 'RoPE 旋转位置编码：复平面几何与相对位置不变性',
          paragraphs: [
            '早期 Sinusoidal 或可学习绝对位置编码把位置向量直接**加**在词嵌入上，不仅难以泛化到训练长度之外，还混杂了语义与位置信息。**RoPE（Rotary Position Embedding）** 换了一条极其优雅的几何路径：把每个注意力头 $d_h$ 维的 $q, k$ 向量两两配对视为 $d_h/2$ 个二维复数，对处于位置 $m$ 的向量按角频率 $\\theta_i = b^{-2i/d_h}$ 旋转角度 $m \\theta_i$。',
            '旋转矩阵具有正交性 $R_m^\\top R_n = R_{n-m}$。因此，位置 $m$ 的 Query 与位置 $n$ 的 Key 做内积时，绝对位置 $m, n$ 自动相消，内积**严格只依赖于相对距离 $n - m$**！这一数学性质在 `lab1_2` 中被精确验证：$\\langle R_5 q, R_{17} k \\rangle$ 与 $\\langle R_{45} q, R_{57} k \\rangle$ 的误差仅 $9.54 \\times 10^{-7}$（纯 FP32 舍入误差）。',
            '在长上下文（128K–1M）工程中，只需调大基频 $b$（如 Llama-3 将 $b$ 从 $10{,}000$ 升至 $500{,}000$）或采用 **YaRN / NTK-Aware** 分频缩放，即可让低频维度覆盖更长跨度。系统层面还需牢记：**RoPE 作用于写入 KV Cache 之前的 $K$ 向量**，一旦 $K$ 旋转完毕存入缓存，历史 Token 的位置便被「焊死」，这为后续学习 Prefix Caching 与 DeepSeek MLA 解耦 RoPE 埋下关键伏笔。',
          ],
          formula: {
            latex: '\\langle R_m q,\\, R_n k \\rangle = q^\\top R_m^\\top R_n k = q^\\top R_{n-m} k, \\qquad \\theta_i = b^{-\\frac{2i}{d_h}},\\; i \\in \\{0, 1, \\dots, \\tfrac{d_h}{2}-1\\}',
            caption: 'RoPE 旋转正交恒等式：绝对位置在注意力分数点积中严格化约为相对位移 $n-m$。',
          },
        },
        {
          id: 'moe-decoupling',
          heading: '细粒度 MoE：解耦显存容量（总参数）与单步算力（激活参数）',
          paragraphs: [
            '稠密模型（Dense）面临一道死锁：想要更强的知识容量就必须堆参数，但每增加 1 倍参数，单 Token 前向算力 $2N$ 与训练算力 $6N$ 也严格翻倍。**稀疏混合专家模型（Mixture of Experts, MoE）** 将 FFN 替换为大量小型专家网络，每个 Token 通过轻量路由器（Router）仅激活其中 Top-$k$ 个专家，从而把**总参数量 $N_{\\text{total}}$** 与**单 Token 激活参数量 $N_{\\text{active}}$** 彻底解耦。',
            '2025–2026 的架构趋势是从早期粗粒度 MoE（如 Mixtral 8 选 2）全面转向**细粒度 MoE + 共享专家（Fine-Grained + Shared Experts）**。以 **DeepSeek-V3** 为例：全模型 61 层（前 3 层为 Dense 层稳定早期特征，后 58 层为 MoE 层），每层包含 **256 个细粒度路由专家**（每次激活 Top-8）外加 **1 个常驻共享专家**（吸收通用语法与高频知识），总参数高达 **671.03B**，而每 Token 激活参数仅 **37.55B**（仅为总参的 5.6%！）。',
            '但 MoE 绝非没有代价——对 AI Infra 工程师而言，MoE 把压力精准转移到了**显存容量、小 Batch 算术强度与跨卡通信**三处：静态显存仍按全部 671B 总参数计费；而在小 Batch Decode 时，若 Batch=8 恰好触发了 64 个不同专家，每个专家平均只分到 1 个 Token，读取的权重字节数暴涨而算术强度依然极低；此外跨机 **Expert Parallelism (EP)** 必须引入高并发 **All-to-All** 通信与热点专家负载均衡（将在 Mod 3/4 深入攻克）。',
          ],
          table: {
            headers: ['架构组件', '经典 Transformer (2017–2021)', '2025–2026 现代标准', '对 AI Infra 系统的直接影响'],
            rows: [
              ['归一化层', 'Post-LayerNorm（需算均值+方差）', 'Pre-RMSNorm（仅算均方根）', '残差路径梯度稳定；少一次归约，极易与 Residual Add 融合'],
              ['前馈网络 (FFN)', '2 矩阵 Dense MLP ($4d$, ReLU/GELU)', '3 矩阵 SwiGLU ($\\approx \\frac{8}{3}d$, 128 对齐)', 'Gate/Up 可拼为单次 GEMM；128 对齐避免 Tensor Core 尾块浪费'],
              ['位置编码', '绝对 Sinusoidal / 可学习编码', 'RoPE（高频基 $b=500\\text{k}+$, YaRN）', '相对位置内积不变性支持长上下文外推，但会影响 KV 前缀重定位'],
              ['模型容量扩展', '纯 Dense（算力随总参线性暴涨）', '细粒度 MoE + 共享专家（如 256 选 8）', '单步 FLOPs 降一个量级，但静态显存按总参计且新增 EP All-to-All 通信'],
            ],
          },
        },
        {
          id: 'modern-blocks-code',
          heading: '从零实现 RMSNorm、SwiGLU 与 RoPE 关键代码',
          paragraphs: [
            '下面展示了现代 LLM 最核心的三个基础构建块实现（完整含 GQA 与 MLA 见 `lab1_2_modern_transformer_blocks.py`）。注意 RMSNorm 中必须先转换到 `float32` 计算平方均值再转回原精度，这是防止 BF16/FP16 下溢或方差失真的工业标准写法：',
          ],
          code: {
            lang: 'python',
            filename: 'modern_blocks_core.py',
            caption: '工业级精度安全的 RMSNorm、SwiGLU 与复数视图 RoPE 参考实现',
            content: `import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 必须在 FP32 中做平方归约，避免 BF16 累加精度漂移
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).type_as(x) * self.weight

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # 工程引擎常把 w_gate 和 w_up 合并为 Linear(d_model, 2 * d_ff)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, head_dim], cos/sin: [1, 1, S, head_dim // 2]
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)`,
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 1.2: 现代 LLM 核心积木、RoPE 与 Qwen2.5 真实权重剖析',
          notebookPath: 'labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb',
          filePath: 'labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
          command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
          goal: '直连检查真实 `Qwen/Qwen2.5-0.5B` 架构配置（7:1 GQA、`rope_theta=1e6`），并从零手写验证 RMSNorm、SwiGLU、`rotate_half` 布局 RoPE 相对位置不变性与 GQA 增量 KV Cache 精确等价。',
          expectedSignal:
            '输出 4 联架构诊断图与 7 项 `assert` 全绿：`RMSNorm` 误差 `0.00e+00`、`RoPE +40` 平移内积误差 `7.63e-06`、`GQA` 增量缓存误差 `8.94e-08`。',
          keyHighlights: [
            '在线拉取并解剖 `Qwen/Qwen2.5-0.5B` 真实配置：7:1 GQA 头数比与百万级 `rope_theta=1e6`',
            '实现与 HuggingFace Llama/Qwen 严格对齐的 `rotate_half` RoPE，实证 `+40` 同步平移内积误差 `7.63e-06`',
            '手写 FP32 归约安全 `RMSNorm`（`0.00e+00` 误差）与增量 GQA KV Cache（`8.94e-08` 误差）',
          ],
          ablationTip:
            '拖动 `#@param ROPE_SHIFT_DELTA`（1 → 100 滑块）并切换 `CONTEXT_LEN_K`（4 → 128），验证任意绝对平移下 RoPE 相对位置不变性并观察 KV 显存随上下文攀升。',
        },
        {
          tier: 'mac',
          title: 'Mod 1 自动化单元测试套件',
          filePath: 'labs/01_llm_quant/test_mod1.py',
          command: 'labs/.venv/bin/pytest labs/01_llm_quant/test_mod1.py -v',
          goal: '覆盖 RMSNorm、SwiGLU 参数量、RoPE 相对位置不变性与 GQA/MLA 的全部数值断言。',
          expectedSignal: '`10 passed`，所有手写模块数值误差均严格低于 $10^{-5}$。',
        },
      ],
      quiz: [
        {
          question: '为什么 SwiGLU 相比经典 2 矩阵 FFN（隐藏维 $4d$）通常把中间维度设为 $d_{\\text{ff}} \\approx \\frac{8}{3} d$ 并向上对齐到 128 或 256 的倍数？',
          options: [
            '因为 SiLU 激活函数在维度超过 $3d$ 时会梯度消失',
            '因为 SwiGLU 包含 $W_{\\text{gate}}, W_{\\text{up}}, W_{\\text{down}}$ 三个矩阵，$3 \\times \\frac{8}{3}d^2 = 8d^2$ 恰好与经典 2 矩阵 $4d$ FFN 参数量相等；128/256 对齐则确保 Tensor Core GEMM 高效向量化访存',
            '因为 PyTorch 的 Linear 层强制要求输入维度是 128 的倍数',
            '为了把参数量减少到经典 FFN 的一半',
          ],
          answerIndex: 1,
          explanation:
            'SwiGLU 每层参数为 $3 d d_{\\text{ff}}$，令其等于经典 FFN 的 $2 d (4d) = 8 d^2$ 即得 $d_{\\text{ff}} = \\frac{8}{3}d$；而按 128/256 取整则是为了让 GPU Tensor Core 的 MMA Tile 切分与 16-byte 显存对齐不产生低效尾块。',
        },
        {
          question: '对于 DeepSeek-V3（671B 总参数 / 37.55B 激活参数）这类细粒度 MoE 模型，单机多卡部署时以下哪项判断是正确的？',
          options: [
            '只需按 37.55B 激活参数准备 GPU 显存容量即可装下模型',
            'GPU 显存容量必须按全部 671B 总参数准备（FP8 需 ~671 GB+），而单 Token 理论前向计算 FLOPs 仅按 37.55B 激活参数计',
            'Batch=1 解码时 MoE 算术强度远高于同规模 Dense 模型',
            'MoE 模型不需要 KV Cache',
          ],
          answerIndex: 1,
          explanation:
            '路由器无法提前知道下一 Token 会选中 256 个专家中的哪 8 个，所有专家权重都必须常驻显存（故显存看总参 671B）；但单个 Token 只执行被路由到的 8+1 个专家（故单 Token FLOPs 看激活参 37.55B）。',
        },
        {
          question: '为何现代 LLM 普遍在 RMSNorm 中把输入激活临时转为 FP32 计算均方根后再转回 BF16？',
          options: [
            '因为 NVIDIA GPU 不支持在 BF16 上做乘法',
            '因为 BF16 仅 7 位尾数，长向量（如 $d=8192$）平方累加时容易产生严重舍入误差与下溢，FP32 规约几乎无额外带宽开销（均在片上寄存器完成）',
            '因为 FP32 显存带宽是 BF16 的两倍',
            '因为 PyTorch Autograd 不支持 BF16 反向传播',
          ],
          answerIndex: 1,
          explanation:
            '归约求和是在片上寄存器/SRAM 内完成的，临时升到 FP32 并不增加 HBM 显存读写字节数，却能彻底消除 BF16 累加精度漂移，是典型的零 IO 代价高收益数值技巧。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 2–3 章 · 现代 LLM 架构、MoE 与算力显存账本',
          note: '详细对比 Qwen3 与 DeepSeek-V3 的张量维度、激活参数与 MoE 路由访存账本。',
        },
        {
          sourceId: 'stanford-cs336',
          sourceTitle: 'Stanford CS336: Language Modeling from Scratch',
          location: 'Assignment 1 (`assignment1-basics`) · Modern Transformer Blocks',
          note: '要求完全不调高层库从零实现 RMSNorm、SwiGLU、RoPE 并通过全部 pytest 数值检验。',
          url: 'https://cs336.stanford.edu/',
        },
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek-V3 Technical Report & Open-Infra Index',
          location: 'Section 2 · Auxiliary-Loss-Free Load Balancing & Fine-Grained MoE',
          note: '256 路由专家 + 1 共享专家的细粒度 MoE 架构标杆及训练/推理系统协同设计。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 2 章（第 36–44 讲）· RoPE / SwiGLU / MoE 工程账本',
          note: '直观解析每一项现代架构改动如何传导到推理显存与延迟。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
      ],
    },

    // =========================================================================
    // Lesson 1.3: KV Cache Wall & Attention Evolution (MHA -> GQA -> MLA)
    // =========================================================================
    {
      id: 'mod1-kv-attention-evolution',
      moduleId: 'mod1',
      number: '1.3',
      title: 'KV Cache 内存墙与 Attention 演化：MHA → GQA → DeepSeek MLA',
      subtitle: '拆解 56.89× 极限 KV 压缩与 Weight Absorption（矩阵吸收）的代数魔法',
      readingMinutes: 18,
      difficulty: '进阶',
      tags: ['KV Cache', 'MHA vs GQA', 'DeepSeek MLA', 'Weight Absorption', 'Decoupled RoPE'],
      summary:
        '当上下文长度拉升至 32K–128K 且服务高并发用户时，KV Cache 会迅速反超模型权重成为显存容量与 Decode 带宽的第一大杀手。本课定量对比 MHA、GQA 与 DeepSeek MLA，并严格推导 MLA 如何在不展开完整多头 K/V 矩阵的前提下通过「解耦 RoPE + 矩阵吸收」将 KV 缓存压缩 56.89 倍。',
      oldVsNew: {
        oldTitle: '早期 Transformer 注意力：全量 MHA，每个 Query Head 独占完整 K/V 缓存',
        oldDesc:
          '每层每个 Token 缓存 $2 \\cdot n_h \\cdot d_h$ 维向量；在 61 层 128 头模型下，单条 32K 上下文请求的 KV Cache 就高达 **122 GB**，连单张 H100/RTX PRO 6000 都装不下 1 个并发！',
        newTitle: '2025–2026 现代标准：GQA（8×–16× 压缩）与 DeepSeek MLA（56.89× 低秩潜空间压缩）',
        newDesc:
          'GQA 通过分组共享 KV Head 兼顾质量与缓存体积；DeepSeek MLA 则把全部头的 KV 联合投影到低秩潜向量 $c_t^{KV}$ 并配合矩阵吸收，仅缓存 576 维向量即保留满秩多头表达力。',
        whyChanged:
          '自回归 Decode 中每步不仅要读权重，还要把整个 Batch 的历史 KV Cache 完整扫描一遍；压缩 KV Cache 同时放大了最大并发批大小并成倍降低了 Attention Decode 带宽消耗。',
      },
      sections: [
        {
          id: 'kv-cache-wall',
          heading: 'KV Cache 显存墙：为什么长上下文下它比权重更致命？',
          paragraphs: [
            '在自回归生成第 $t$ 个 Token 时，新生成的 Query $q_t$ 需要与此前全部历史位置 $1, \\dots, t$ 的 Key/Value 做注意力交互。为了避免每步都把前 $t-1$ 个 Token 从头重算一遍（把 $O(T^2)$ 复杂度恶化成 $O(T^3)$），推理引擎将每层算出的 $K, V$ 张量常驻显存，这就是 **KV Cache**。',
            '但 KV Cache 是一头随**层数 $L$、批大小 $B$、序列长度 $S$ 同步线性膨胀**的显存巨兽。以标准 MHA 为例，若模型拥有 61 层、128 个头、每头维度 $d_h = 128$（BF16 占 2 Bytes），单个 Token 仅 KV Cache 就占 $61 \\times 2 \\times 128 \\times 128 \\times 2 \\approx \\mathbf{3.81\\text{ MB}}$！一条 32K 长上下文请求的 KV 缓存即达 **122.00 GB**——单卡显存甚至无法支撑 1 个用户的长对话，更遑论通过大 Batch 摊薄权重访存以突破 Roofline 带宽墙。',
          ],
          formula: {
            latex: '\\text{KV Bytes}_{\\text{MHA/GQA}} = B \\cdot S \\cdot L \\cdot 2 \\cdot n_{kv} \\cdot d_h \\cdot b_{\\text{kv}}, \\qquad \\text{KV Bytes}_{\\text{MLA}} = B \\cdot S \\cdot L \\cdot (d_c + d_R) \\cdot b_{\\text{kv}}',
            caption: 'KV Cache 字节账本：减少 $n_{kv}$（GQA）或直接压缩总维度至 $d_c + d_R$（MLA）是打破容量与带宽双墙的根本途径。',
          },
        },
        {
          id: 'mha-to-gqa',
          heading: 'MHA → MQA → GQA：表达力与显存带宽的经典折中',
          paragraphs: [
            '最直接的压缩思路是共享 KV 投影头：**MQA（Multi-Query Attention）** 令所有 Query Head 共享同一组 Key 和 Value Head（$n_{kv}=1$），虽然把 KV 缩小了 $n_h$ 倍，但在大模型上容易造成注意力坍塌与微调不稳定。',
            '**GQA（Grouped-Query Attention）** 取其帕累托最优点：将 $n_q$ 个 Query Head 划分为 $n_{kv}$ 个组，每组 $g = n_q / n_{kv}$ 个 Query Head 共享 1 组 KV Head（如 Llama-3-70B 为 64:8 实现 8× 压缩，Qwen2.5-32B 为 40:8 实现 5× 压缩）。GQA 在几乎零精度损失的同时，不仅把 KV 容量缩小 $g$ 倍，还让 Decode 阶段 Attention 算子的**算术强度直接提升 $g$ 倍**——因为从 HBM 读出 1 份共享的 $K, V$ 块，可以同时喂给同组的 $g$ 个 Query Head 做矩阵乘！',
            '不过 GQA 仍有天花板：在张量并行（TP）下，当 $TP > n_{kv}$（如 $n_{kv}=8$ 却用 $TP=16$）时，多张卡不得不冗余复制同一份 KV Head，限制了进一步压缩的空间。',
          ],
        },
        {
          id: 'deepseek-mla-absorption',
          heading: 'DeepSeek MLA：联合低秩压缩、解耦 RoPE 与矩阵吸收（Weight Absorption）',
          paragraphs: [
            'DeepSeek-V2/V3 提出的 **MLA（Multi-Head Latent Attention）** 跳出了「删减 KV 头数」的旧框架，转而利用**低秩联合投影**压缩特征空间：对输入隐状态 $h_t \\in \\mathbb{R}^d$，MLA 用降维矩阵 $W^{DKV}$ 将其压成一个极窄的联合潜向量 $c_t^{KV} \\in \\mathbb{R}^{d_c}$（DeepSeek-V3 取 $d_c = 512$），再由各头专属的升维矩阵 $W^{UK}, W^{UV}$ 映射出 128 个满秩表达力的注意力头。推理时**绝不缓存还原后的多头 $K, V$，只缓存压缩态潜向量 $c_t^{KV}$**！',
            '然而此处藏着一个致命的代数陷阱：**如果直接对升维后的 Key 施加 RoPE 旋转矩阵 $R_s$，注意力点积将变成 $(q_t)^\\top R_t^\\top R_s W^{UK} c_s^{KV}$**。由于位置相关的旋转矩阵 $R_{s-t}$ 夹在 $q_t$ 与 $W^{UK}$ 之间，无法用矩阵乘法结合律把 $W^{UK}$ 合并到 Query 侧，导致每步 Decode 仍必须把全部历史 $c_s^{KV}$ 还原成庞大的多头 $K_s$ 矩阵！',
            'DeepSeek 用**解耦 RoPE（Decoupled RoPE）** 一招破局：把 Query 和 Key 拆分为「不含位置编码的内容子空间（NoPE）」与「极窄的独立位置编码子空间（RoPE，维度仅 $d_R = 64$，且所有头共享同一份 $k_t^R$）」。这样一来，内容通道彻底没有旋转矩阵阻隔，在 Decode 阶段可以通过**矩阵吸收（Weight Absorption）** 把升维权重 $W^{UK}$ 预先吸收到 Query 侧、把 $W^{UV}$ 吸收到输出投影 $W^O$ 侧——直接拿吸收后的 Query 与显存中的紧凑潜向量 $c_s^{KV}$ 做点积！',
          ],
          formula: {
            latex: '(q_t^C)^\\top (W^{UK} c_s^{KV}) = \\underbrace{\\big((W^{UK})^\\top q_t^C\\big)^\\top}_{\\tilde{q}_t^C \\text{（权重吸收至 Q 侧）}} c_s^{KV}, \\qquad \\text{Score}_{t,s} = \\frac{(\\tilde{q}_t^C)^\\top c_s^{KV} + (q_t^R)^\\top k_s^R}{\\sqrt{d_{\\text{nope}} + d_R}}',
            caption: 'MLA 矩阵吸收恒等式：无需在显存中物化展开任何多头 $K, V$，每层每 Token 仅缓存 $c_t^{KV}$ (512 维) 与 $k_t^R$ (64 维)。',
          },
          callout: {
            type: 'quant',
            title: '56.89× 压缩账本（61 层、128 头、head_dim=128、BF16 实测）',
            body: '在 `lab1_2` 复现的 DeepSeek-V3 同规格对比中：MHA 每 Token 需 $2 \\times 128 \\times 128 = 32{,}768$ 元素（$3.81\\text{ MB/tok}$，32K 占 **122.00 GB**）；8 头 GQA 需 $2{,}048$ 元素（$244\\text{ KB/tok}$，32K 占 **7.62 GB**，16× 压缩）；而 MLA 仅需缓存 $512 + 64 = 576$ 元素（**$68.62\\text{ KB/tok}$**，32K 仅占 **2.14 GB**），压缩率高达 $32{,}768 / 576 = \\mathbf{56.89\\times}$！且 `lab1_2` 实测标准路径与矩阵吸收路径最大绝对误差仅 $7.15 \\times 10^{-7}$。',
          },
          table: {
            headers: ['注意力机制（61 层, 128 头, $d_h=128$）', '单层缓存元素 / Token', 'KV / Token (BF16)', 'KV @ 32K 上下文', '相对 MHA 压缩比', 'Decode 核心工程特性'],
            rows: [
              ['MHA (128 KV heads)', '32,768', '3.81 MB', '122.00 GB', '1.00×', '表达力满格，但长上下文迅速 OOM 且带宽崩塌'],
              ['GQA (8 KV heads)', '2,048', '244.00 KB', '7.62 GB', '16.00×', '结构简单易部署；TP > 8 时产生 KV 头冗余复制'],
              ['**DeepSeek MLA ($d_c=512, d_R=64$)**', '**576**', '**68.62 KB**', '**2.14 GB**', '**56.89×**', '矩阵吸收零展开；配 FlashMLA + DP-Attention 吞吐封神'],
            ],
          },
        },
        {
          id: 'mla-absorption-code',
          heading: 'MLA 矩阵吸收（Weight Absorption）PyTorch 等价验证',
          paragraphs: [
            '以下核心代码直观展示了如何利用 `torch.einsum` 将 $W^{UK}$ 吸收至 $q_{\\text{nope}}$、将 $W^{UV}$ 吸收至输出端，全程只与缓存张量 `c_kv` 和 `k_rope` 交互（完整可运行模块见 `lab1_2_modern_transformer_blocks.py`）：',
          ],
          code: {
            lang: 'python',
            filename: 'mla_weight_absorption.py',
            caption: 'DeepSeek MLA 推理 Decode 阶段矩阵吸收核心逻辑（全程无需展开全量 K/V）',
            content: `import math
import torch
import torch.nn.functional as F

def mla_decode_absorbed(
    q_nope: torch.Tensor,   # [B, H, T_q, d_nope]
    q_rope: torch.Tensor,   # [B, H, T_q, d_rope]
    c_kv: torch.Tensor,     # [B, T_kv, d_c]        <- 显存中仅缓存压缩潜向量!
    k_rope: torch.Tensor,   # [B, 1, T_kv, d_rope]  <- 所有头共享解耦 RoPE 键!
    w_uk: torch.Tensor,     # [H, d_nope, d_c]      <- 从 W_kv_b 拆出的升维 K 权重
    w_uv: torch.Tensor,     # [H, d_v, d_c]         <- 从 W_kv_b 拆出的升维 V 权重
    w_o: torch.Tensor,      # [d_model, H * d_v]
) -> torch.Tensor:
    # 1. 将 W_UK 吸收到 Q 侧: [B, H, T_q, d_nope] x [H, d_nope, d_c] -> [B, H, T_q, d_c]
    q_absorbed = torch.einsum("bhtn,hnc->bhtc", q_nope, w_uk)

    # 2. 直接在压缩潜空间计算内容分数 + 解耦 RoPE 位置分数
    scale = 1.0 / math.sqrt(q_nope.shape[-1] + q_rope.shape[-1])
    scores = (
        torch.einsum("bhtc,bsc->bhts", q_absorbed, c_kv)
        + torch.einsum("bhtr,b1sr->bhts", q_rope, k_rope)
    ) * scale
    attn_probs = F.softmax(scores, dim=-1)

    # 3. 先在潜空间聚合 c_kv: [B, H, T_q, d_c]，再经 W_UV 投影回 d_v 并经 W_O 输出
    latent_out = torch.einsum("bhts,bsc->bhtc", attn_probs, c_kv)
    v_out = torch.einsum("bhtc,hvc->bhtv", latent_out, w_uv)
    return F.linear(v_out.transpose(1, 2).flatten(-2), w_o)`,
          },
        },
      ],
      simulator: {
        id: 'attention-kv-comparator',
        title: 'MHA vs GQA vs DeepSeek MLA & RoPE 交互对比器',
        guidePrompt:
          '将上下文长度拖至 128K，对比 MHA、GQA 与 DeepSeek MLA 的 KV Cache 显存占用与 Decode 带宽加速比，并拨动 RoPE 2D 相位转盘验证 +4 同步位移下的内积不变性！',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 1.2: DeepSeek MLA 矩阵吸收等价验证与 56.89× KV 压缩实验',
          notebookPath: 'labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb',
          filePath: 'labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
          command: 'labs/.venv/bin/python labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
          goal: '在 Colab/Mac 上完整复现 DeepSeek-V3 MLA 单次下投影（低秩潜向量 $c_t^{KV}$ + 全头共享解耦 $k_t^R$）与 Decode 阶段矩阵吸收（Weight Absorption），并绘制 4K–128K MHA/GQA/MLA KV 显存对比四联图。',
          expectedSignal:
            'MLA 矩阵吸收相对标准展开路径误差仅 `5.96e-07`（`< 1e-5`）；61 层 128 头模型 KV Cache 压低至 `68.6 KB/tok`（32K 仅 2.14 GB vs MHA 122.00 GB），精确实现 **56.89×** 压缩！',
          keyHighlights: [
            '手写 DeepSeek MLA 下投影产出压缩潜向量 $c_t^{KV}$ 与解耦 RoPE 键 $k_t^R$，Decode 零解压直接做注意力',
            '严格数值实证：Weight Absorption 与完整展开路径最大误差仅 `5.96e-07`，7 项 `assert` 全绿',
            '四联图定量呈现 MHA (122 GB) → GQA (7.62 GB) → MLA (2.14 GB) 的 **56.89×** KV 显存悬崖',
          ],
          ablationTip:
            '修改 `#@param CONTEXT_LEN_K`（4 → 128）、`MLA_KV_LORA_RANK`（128/256/512/1024）与 `KV_DTYPE`（`bf16`/`fp8`），实时观察 128K 长上下文下各机制的显存与并发上限变化。',
        },
        {
          tier: 'mac',
          title: 'Mod 1 自动化单元测试套件',
          filePath: 'labs/01_llm_quant/test_mod1.py',
          command: 'labs/.venv/bin/pytest labs/01_llm_quant/test_mod1.py -v',
          goal: '以自动化断言验证 MLA 压缩比、权重吸收误差与增量 KV 缓存正确性。',
          expectedSignal: '`10 passed`，确认 MLA Weight Absorption 数值误差严格小于 $10^{-6}$。',
        },
      ],
      quiz: [
        {
          question:
            '在 DeepSeek MLA 设计中，为什么必须引入「解耦 RoPE（Decoupled RoPE）」将位置编码放在独立的 64 维子空间 $k_t^R$ 中，而不是直接对低秩还原后的完整 Key 施加 RoPE？',
          options: [
            '因为 RoPE 不能应用于维度大于 64 的向量',
            '因为如果直接对还原后的 Key 施加 RoPE，位置相关的旋转矩阵 $R_{s-t}$ 会夹在 $W^{UQ}$ 和 $W^{UK}$ 之间破坏矩阵乘法结合律，导致推理 Decode 时无法做矩阵吸收而必须把完整多头 $K$ 重新展开到显存',
            '因为解耦 RoPE 可以省去 Softmax 计算',
            '因为 PyTorch 无法同时对两个张量做 einsum',
          ],
          answerIndex: 1,
          explanation:
            '矩阵吸收成立的前提是 $W^{UK}$ 能与 $q_t^C$ 先行相乘并合并成静态融合投影；若中间插入了依赖历史位置 $s$ 的旋转矩阵 $R_s$，就必须针对每个历史 Token 分别还原 $W^{UK} c_s^{KV}$，彻底丧失 MLA 低带宽优势。',
        },
        {
          question:
            '在 61 层、128 头、$d_h=128$ 的模型上，DeepSeek MLA（$d_c=512, d_R=64$）相对标准 MHA 的理论 KV Cache 压缩比为何恰好是 56.89×？',
          options: [
            '因为 $128 / 2.25 = 56.89$',
            '因为 MHA 每层每 Token 缓存 $2 \\times 128 \\times 128 = 32{,}768$ 个元素，而 MLA 仅缓存 $512 + 64 = 576$ 个元素，$32{,}768 / 576 \\approx 56.89$',
            '因为 MLA 把 BF16 强制量化成了 INT1',
            '因为 MLA 丢弃了前 56 层历史缓存',
          ],
          answerIndex: 1,
          explanation:
            '标准 MHA 需要同时存 K 和 V（系数 2），共 $2 \\cdot n_h \\cdot d_h = 32{,}768$ 维；MLA 把 K 和 V 联合压缩在同一份 $c_t^{KV}$（512 维）中，再加全头共享的一份 $k_t^R$（64 维），总计 576 维，比值精确为 $32768 / 576 = 56.888\\dots$。',
        },
        {
          question:
            '在推理 Prefill 阶段（大序列长度 $S$，Compute-Bound）与 Decode 阶段（单 Token，Memory-Bound），MLA 通常如何选择是否启用矩阵吸收？',
          options: [
            'Prefill 和 Decode 都必须强制使用矩阵吸收以减少 FLOPs',
            'Decode 阶段启用矩阵吸收以极致压低 HBM 访存带宽；而 Prefill 阶段往往反过来直接展开 $K, V$ 走常规高算术强度 FlashAttention GEMM，因为吸收模式在多头共享 $c^{KV}$ 上会带来更高的计算 FLOPs',
            'Prefill 阶段不需要计算注意力分数',
            '矩阵吸收仅在 CPU 推理上有效',
          ],
          answerIndex: 1,
          explanation:
            '这是极重要的生产级工程洞察：在矩阵吸收路径中，点积维度从 $d_{\\text{nope}}=128$ 扩大到了 $d_c=512$（FLOPs 增大约 4 倍）。Decode 阶段严重 Memory-Bound，多花点闲置算力换 56.89× 访存缩减血赚；但 Compute-Bound 的 Prefill 阶段直接从 $c^{KV}$ 临时投影出多头 $K, V$ 喂给 FlashAttention 反而更快！',
        },
      ],
      sourceAnchors: [
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeek-V2 / V3 Technical Report & FlashMLA',
          location: 'Section 2.1 · Multi-Head Latent Attention & FlashMLA Kernel',
          note: 'MLA 低秩联合压缩、解耦 RoPE 与矩阵吸收的一手权威数学与生产内核来源。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 2 章 & 第 9 章 · MLA 显存/带宽账本与 DP-Attention',
          note: '深入分析 MLA 在 Prefill vs Decode 的不同执行路径及大规模推理经济账。',
        },
        {
          sourceId: 'ai-infra-handbook',
          sourceTitle: 'AI-Infra-Handbook：从大模型到推理优化',
          location: '第 2 章（第 40–42 讲）· GQA 与 MLA 工程推导',
          note: '配图清晰的张量维度拆解与 MLA 显存收益账本。',
          url: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
        },
        {
          sourceId: 'llm-internals',
          sourceTitle: '大模型原理与架构 / How LLMs Work',
          location: '第 10.2 节 · GQA/MLA KV Cache 压缩数学推导',
          note: '对 MLA 吸收矩阵维度变换给出了步骤清晰的代数展开。',
          url: 'https://yeasy.gitbook.io/llm_internals',
        },
      ],
    },
  ],
};

export default MOD1;
