import type { ModuleDef } from '../../types/curriculum';

export const MOD1: ModuleDef = {
  id: 'mod1',
  number: '01',
  title: '现代 LLM 架构与量化估算地基',
  subtitle: 'Roofline 第一性原理 · RMSNorm/SwiGLU/RoPE/MoE · KV Cache 墙与 DeepSeek MLA',
  estimatedHours: 6,
  accent: 'indigo',
  description:
    '从单步访存字节与硬件带宽出发，建立大模型系统估算方法：算出 Roofline 拐点与临界批大小，再拆解 RMSNorm、SwiGLU、RoPE、MoE 与 DeepSeek MLA 背后的显存和算力账本。',
  lessons: [
    // =========================================================================
    // Lesson 1.1: Roofline & Quantitative Estimation
    // =========================================================================
    {
      id: 'mod1-roofline',
      moduleId: 'mod1',
      number: '1.1',
      title: '编程抽象上移与 Roofline 量化估算',
      subtitle: '显卡标称 1000 TFLOPS，为什么单条 70B 推理每秒只能吐出 25 个词？',
      readingMinutes: 12,
      difficulty: '基础',
      tags: ['Roofline', 'Arithmetic Intensity', 'Critical Batch Size', 'Prefill vs Decode', 'RTX PRO 6000'],
      summary:
        '一块 RTX PRO 6000（96GB）标称 FP8 Dense 算力 1000 TFLOPS，跑单条 Llama-3-70B FP8 解码时算力利用率却不到 0.5%，每秒最多约 25 个 token。根因不在计算单元，而在 1792 GB/s 的显存带宽墙。本课用三行 Roofline 方程推导出硬件拐点 $I_{\\text{ridge}}$ 与临界批大小 $B^*$，让你上卡前就能手算出 TTFT、TPOT 与 OOM 边界。',
      oldVsNew: {
        oldTitle: '旧习惯：只看参数量与 FLOPs，默认算力翻倍就能提速一倍',
        oldDesc:
          '在 CNN 和大 Batch 训练里，权重被高频复用，算子大多跑在 Compute-Bound 区间，看总 FLOPs 估算耗时通常八九不离十。',
        newTitle: '现代 AI Infra 做法：先算算术强度（FLOPs/Byte），先查显存带宽再查算力',
        newDesc:
          '自回归 Decode 每生成一个 token 都要把整份权重从显存读一遍，单请求算术强度只有 $1\\text{–}4\\text{ FLOPs/Byte}$，99% 以上时间耗在数据搬运（Memory-Bound）。',
        whyChanged:
          '过去十年 GPU 峰值算力涨了数十倍，显存带宽只涨了数倍，硬件拐点被拉高到 $150\\text{–}600\\text{ FLOPs/Byte}$，系统短板从「算不过来」变成了「数据喂不饱」。',
      },
      sections: [
        {
          id: 'abstraction-shift',
          heading: '先算字节账，再跑代码',
          paragraphs: [
            '把一个 70B 模型搬上真卡，决定它每秒吐出 25 个词还是 1200 个词的，往往不是模型结构本身，而是数据在主显存（HBM3 / GDDR7）和计算单元之间流动的速度。每次前向执行至少需要两段物理时间：浮点乘加耗时 $T_{\\text{math}}$ 和搬运权重/激活耗时 $T_{\\text{mem}}$，最理想的重叠情况下耗时下界为 $\\max(T_{\\text{math}},\\, T_{\\text{mem}})$。',
            '把计算量除以访存字节数，就得到无量纲的**算术强度（Arithmetic Intensity, AI）**——平均每从主显存搬 1 字节数据能做几次浮点运算。后面的算子融合、量化、连续批处理和分布式并行，本质上都在围绕这个比值做文章。',
          ],
          formula: {
            latex: '\\text{AI} = \\frac{\\text{FLOPs}}{\\text{Memory Bytes}}, \\qquad T_{\\text{math}} = \\frac{\\text{FLOPs}}{F_{\\text{peak}}}, \\qquad T_{\\text{mem}} = \\frac{\\text{Bytes}}{B_{\\text{mem}}}',
            caption: '算术强度与执行时间下界：实际耗时受限于计算时间和访存时间里的较慢项。',
          },
          callout: {
            type: 'insight',
            title: '估算一律用 Dense 算力，别用 2:4 稀疏标称值',
            body: '规格表常把带 2:4 Structured Sparsity 的翻倍数字印在最前面（比如 RTX PRO 6000 标 4000 FP4 TOPS，Dense 实际是 $2000\\text{ TFLOPS}$；H100 BF16 Dense 实际是 $989\\text{ TFLOPS}$）。常规 LLM 权重极少满足硬件 2:4 稀疏，手算 Roofline 必须统一用 Dense 峰值，否则拐点直接偏一倍。',
          },
        },
        {
          id: 'ridge-point-and-bstar',
          heading: '硬件拐点 Ridge Point 与临界批大小 B* 的精确推导',
          paragraphs: [
            '令 $T_{\\text{math}} = T_{\\text{mem}}$，就得到 GPU 在某精度下的**硬件拐点** $I_{\\text{ridge}} = F_{\\text{peak}} / B_{\\text{mem}}$。算子的 $\\text{AI} \\ge I_{\\text{ridge}}$ 时才能打满 Tensor Core（Compute-Bound）；低于拐点时，有效算力会被死死按在 $\\text{AI} \\cdot B_{\\text{mem}}$ 的斜坡上（Memory-Bound）。',
            '拿占 LLM 九成以上算力的线性层 $Y = XW$ 来算：批内有 $B$ 个 token，权重每参数占 $b_w$ 字节（BF16 为 2B，FP8 为 1B，W4A16 为 0.5B）。小 Batch 下读写激活远小于读权重，于是乘加量为 $2 B d_{\\text{in}} d_{\\text{out}}$，读权重为 $b_w d_{\\text{in}} d_{\\text{out}}$，分子分母的矩阵尺寸直接约掉，立刻得到线性层 Decode 算术强度与**临界批大小 $B^*$**：',
          ],
          formula: {
            latex: 'I_{\\text{ridge}} = \\frac{F_{\\text{peak}}}{B_{\\text{mem}}}, \\qquad \\text{AI}_{\\text{linear}}(B) \\approx \\frac{2B}{b_w}, \\qquad B^* = \\frac{b_w}{2} \\cdot I_{\\text{ridge}}',
            caption: '临界批大小 $B^*$：Decode 批大小只有超过 $B^*$ 才能跨过带宽墙、吃满算力。',
          },
          callout: {
            type: 'quant',
            title: '为什么 W4A16 把 B* 压低 4 倍，而 FP8 的 B* 不变？',
            body: '在 RTX PRO 6000（$1792\\text{ GB/s}$）上：BF16 Dense 算力 $500\\text{ TFLOPS}$，拐点 $279.0$，$b_w=2 \\Rightarrow B^*=279$。切到原生 FP8（$b_w=1$）时，权重搬运减半，算力顶棚也翻倍到 $1000\\text{ TFLOPS}$（拐点 $558$），两者抵消 $B^*$ 还是 $279$（单步延迟减半且峰值吞吐翻倍）。切到 W4A16（$b_w=0.5$，计算仍走 BF16）时，访存降到 $1/4$ 而算力顶棚不变，所以 $B^* = \\frac{0.5}{2} \\times 279 \\approx 70$！',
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
          heading: 'Prefill 与 Decode 为什么像两个不同负载，以及 96GB 单卡现实账本',
          paragraphs: [
            '**Prefill** 一次并行吃进长度为 $S$ 的完整 Prompt，有效批大小瞬间变成 $B \\cdot S$（单条 $S=2048$ 就远超 $B^*=279$），直接打满算力（Compute-Bound），首字延迟 TTFT 主要由 $2 N_{\\text{active}} S / F_{\\text{peak}}$ 决定。到了 **Decode**，每步只新算 1 个 token，GEMM 退化成 GEMV，单步延迟 TPOT 几乎等于「整份活跃权重 + 历史 KV Cache」除以显存带宽。',
            '拿单卡 RTX PRO 6000（96GB）跑 Llama-3-70B 算一笔现实账：BF16 权重 141 GB 直接 OOM；压成 FP8 后权重 70.6 GB 稳稳装进 96GB（80GB H100 反倒只剩 ~7 GB 余量）。在 `ctx=2048` 下把 Batch 从 1 拉到 64，TPOT 只从 $39.56\\text{ ms}$ 涨到 $51.36\\text{ ms}$，总吞吐却从 $25$ 冲到 $1246\\text{ tok/s}$；但还没摸到 $B^*=279$ 的算力拐点，**Batch=128 时 40 GB 的 KV Cache 就先一步把 96GB 显存撑爆了**。',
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
          heading: '20 行 Python 跑通 Decode Roofline 估算',
          paragraphs: [
            '把上面的手算公式固化成一个短函数（完整脚本见 `lab1_1_roofline_calculator.py`），每次拿到新模型或新卡，3 秒就能确认瓶颈在算力还是带宽，再对照下方 L1/L2 原文与 Notebook 在真卡上实测验证。',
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
          '选择 RTX PRO 6000 96GB 与 Llama3-70B，先对比 BF16 vs FP8 vs W4A16 显存拆解与 OOM 状态，再拖动 Batch Size 滑块观察 Decode 红点向硬件拐点爬升的过程。',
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
            '由公式 $B^* = \\frac{b_w}{2} \\cdot \\frac{F_{\\text{peak}}}{B_{\\text{mem}}}$ 可以看出：FP8 让 $b_w$ 减半、$F_{\\text{peak}}$ 翻倍，乘积不变（绝对延迟减半且总吞吐顶棚翻倍）；而 W4A16 只把 $b_w$ 压到 0.5 字节、$F_{\\text{peak}}$ 维持 BF16，因此更小的 Batch 就能吃满算力。',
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
            '权重占掉 70.6 GB 后只剩 ~25 GB 空余，单请求 2K 上下文 KV 约 0.31 GB，因此并发涨到 Batch≈64–80 就会撞上容量墙，必须靠 KV 量化、GQA/MLA 或多卡并行才能继续推高并发。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "blog-horace-he",
          sourceTitle: "Making Deep Learning Go Brrrr From First Principles（Horace He）",
          location: "GPU 算力/带宽/框架开销三瓶颈第一性原理图解",
          url: "https://horace.io/brrr_intro.html",
          level: "L1",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 20,
          isUserSource: false,
          prerequisite: "零硬件前置，只需了解基本矩阵乘法",
          readGuide: "重点读「Compute / Memory Bandwidth / Overhead」三类瓶颈的厨师与仓库类比，以及算子融合如何直接提升算术强度。",
          note: "建立 GPU 性能直觉最经典的一篇英文短文，先读它再算 Roofline 公式就不会迷失在符号里。",
        },
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 62 讲 · Roofline 模型",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/62",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 15,
          isUserSource: true,
          prerequisite: "了解 FLOPs 与字节换算即可",
          readGuide: "看懂斜坡段（访存受限）与水平段（算力受限）的交点即 Ridge Point，顺手用文中例子验算单 token Decode 的算术强度。",
          note: "中文图文直觉最顺滑的 Roofline 单讲，附带交互式算力/带宽对比账本。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 1.2–1.3 节 · 系统设计的关键数字与估算模型执行（PDF 第 17–21 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=17",
          pdfPage: 17,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: "看完 L1 Roofline 直觉，会做字节与 FLOPs 单位换算",
          readGuide: "从第 17 页的硬件关键数字表读到第 21 页的容量不等式 M_W + M_state + M_work <= M_cap，亲手在纸上复算一次 Qwen3-8B 的显存与时延账。",
          note: "直接把抽象的 Roofline 落到真实 GPU 规格与模型参数表上，建立「先手算再上卡」的习惯。",
        },
        {
          sourceId: "jax-scaling-book",
          sourceTitle: "How to Scale Your Model（Google DeepMind Scaling Book）",
          location: "Part 1 · All About Rooflines（Roofline 完整数学推导）",
          url: "https://jax-ml.github.io/scaling-book/roofline/",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "完成 AI-Infra-Book 第 1.3 节基础估算",
          readGuide: "重点看矩阵乘法 B×D×F 的算术强度推导，以及临界批大小 B* 等于硬件 Ridge Point 的简洁结论。",
          note: "DeepMind 官方公开的定量分析标杆章节，公式极其干净，与本地 PDF 互为对照。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · 五道口纳什",
          location: "算力密度与 Roofline Model：对比 5090 / M5 Max 与 Qwen3-8B 算力访存（28 分钟）",
          url: "https://www.bilibili.com/video/BV1rRYM65ENj",
          level: "L3",
          format: "video",
          qualityScore: 4.7,
          estimatedMinutes: 28,
          isUserSource: false,
          prerequisite: "已读完 L2 Roofline 概念与临界批大小定义",
          readGuide: "重点跟算 Qwen3-8B 在不同消费卡/工作站卡上的算术强度落点，观察权重读取字节如何主导 Decode 速度。",
          note: "结合真实 2025–2026 模型与硬件参数的硬核中文单集推演。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "01_Hardware_Math_and_Systems / 02_LLM_Params_and_FLOPs.ipynb",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.6,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: "熟悉 PyTorch 张量维度与基本 Python",
          readGuide: "直接核对 Notebook 中 Attention 线性投影、SwiGLU FFN 与 LM Head 的精确参数量与 2N/6N FLOPs 计算代码。",
          note: "用可运行的 Jupyter Notebook 验证每一层的 FLOPs 与字节账本。",
        },
        {
          sourceId: "paper-arxiv",
          sourceTitle: "原始论文 · Chinchilla Scaling Laws（Hoffmann et al., 2022）",
          location: "arXiv:2203.15556 · Training Compute-Optimal Large Language Models",
          url: "https://arxiv.org/abs/2203.15556",
          level: "L4",
          format: "paper",
          qualityScore: 4.8,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: "理解 FLOPs ≈ 6ND 估算并完成本课 Roofline 模拟器练习",
          readGuide: "无需通读附录，只需精读 Section 3（三种 IsoFLOPs 拟合方法）与 Table 3，理解现代模型为何常「超训（over-train）」以换取推理期更低成本。",
          note: "理解训练期算力最优与推理期总拥有成本（TCO）权衡的源头论文。",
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
      subtitle: '把 2017 原版 Transformer 拉到 70B，为什么必须换成这四件套？',
      readingMinutes: 12,
      difficulty: '基础',
      tags: ['RMSNorm', 'SwiGLU', 'RoPE', 'Fine-Grained MoE', 'DeepSeek-V3'],
      summary:
        '把 2017 年经典 Transformer 直接放大到 70B 参数和 128K 上下文，会依次撞上三堵墙：深层梯度发散、位置编码外推崩塌、知识容量与单步 FLOPs 死死绑在一起。本课直接从访存和硬件账本拆解 Pre-RMSNorm、SwiGLU、RoPE 与细粒度 MoE 四项改动。',
      oldVsNew: {
        oldTitle: '2017 经典 Transformer：Post-LN + GELU + 绝对位置编码 + Dense FFN',
        oldDesc:
          'LayerNorm 要做均值和方差两次归约，FFN 是 2 矩阵 $4d$，位置编码锁死最大长度，参数翻一倍推理算力 $2N$ 也必须跟着翻一倍。',
        newTitle: '现代主流配方：Pre-RMSNorm + SwiGLU + RoPE + 细粒度 MoE',
        newDesc:
          'RMSNorm 省掉均值归约方便融合；SwiGLU 用 3 矩阵且对齐 128 倍数；RoPE 通过复数旋转实现相对位置内积；细粒度 MoE（如 DeepSeek-V3 671B/37B）把显存容量与单步算力拆开。',
        whyChanged:
          '百亿以上参数和超长上下文下，训练稳定性、Elementwise 访存带宽、长度外推以及单 token 成本共同迫使架构向硬件友好形态收敛。',
      },
      sections: [
        {
          id: 'pre-rmsnorm-swiglu',
          heading: 'Pre-RMSNorm 与 SwiGLU：少一次归约，多一份对齐',
          paragraphs: [
            'Llama-3、Qwen2.5/Qwen3 与 DeepSeek-V3 统一采用 **Pre-RMSNorm**：把归一化移到子层之前保留干净的残差通道，同时砍掉 LayerNorm 里的均值减法。实验证明重中心化对大模型收敛几乎没有收益，砍掉之后少做一次全行归约和偏置读取，在 Memory-Bound 区间提速 10%–30%，也更方便和前一个 Residual Add 融合成单个内核。',
            'FFN 则从 2 矩阵 $4d$（参数 $8d^2$）换成 3 矩阵 **SwiGLU**（$W_{\\text{gate}}, W_{\\text{up}}, W_{\\text{down}}$）。为了保持总参数量持平，中间隐藏宽度取 $d_{\\text{ff}} \\approx \\frac{8}{3}d$，并刻意向上取整到 128 或 256 的倍数（如 Llama-3-8B 中 $d_{\\text{ff}}=14336 = 112 \\times 128$），避免 Tensor Core 的 GEMM 切块出现低效尾块。',
          ],
          formula: {
            latex: '\\text{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^{d} x_i^2 + \\epsilon}} \\odot \\gamma, \\qquad \\text{SwiGLU}(x) = \\Big(\\text{SiLU}(x W_{\\text{gate}}) \\odot (x W_{\\text{up}})\\Big) W_{\\text{down}}',
            caption: 'Pre-RMSNorm 省去均值归约；SwiGLU 在推理引擎中常把 $W_{\\text{gate}}$ 和 $W_{\\text{up}}$ 合并成一次大 GEMM。',
          },
          callout: {
            type: 'insight',
            title: '推理引擎常见合并：把 Gate 和 Up 拼成一个大矩阵',
            body: 'vLLM 和 SGLang 里几乎不分别算 `x @ W_gate` 与 `x @ W_up`，而是预先把两个权重拼成 $[d, 2d_{\\text{ff}}]$，一次 GEMM 读完输入 $x$，再在片上把 `SiLU(a) * b` 融合算完，少读一遍输入激活还少一次 Kernel Launch。',
          },
        },
        {
          id: 'rope-geometry',
          heading: 'RoPE：把位置变成复平面上的旋转角度',
          paragraphs: [
            '早期位置编码直接把位置向量加到词嵌入里，既容易超出训练长度失效，又把语义和位置搅在一起。**RoPE** 换了个思路：把 $d_h$ 长的 $q, k$ 两两配成复数，第 $m$ 个位置按频率 $\\theta_i = b^{-2i/d_h}$ 旋转 $m\\theta_i$。因为旋转矩阵正交（$R_m^\\top R_n = R_{n-m}$），点积算注意力分数时绝对位置自动相消，结果严格只取决于相对距离 $n-m$（`lab1_2` 实测平移 40 位误差仅 $9.54 \\times 10^{-7}$）。',
            '要拉长上下文到 128K–1M，只需调大基频 $b$（如 Llama-3 升至 $500{,}000$，Qwen2.5 升至 $1{,}000{,}000$）或配合 YaRN 分频缩放。系统层面只需记住一点：**RoPE 在写进 KV Cache 之前施加到 $K$ 上**，一旦缓存落盘位置就被固定，这对后面讲 Prefix Caching 和 MLA 解耦 RoPE 非常关键。',
          ],
          formula: {
            latex: '\\langle R_m q,\\, R_n k \\rangle = q^\\top R_m^\\top R_n k = q^\\top R_{n-m} k, \\qquad \\theta_i = b^{-\\frac{2i}{d_h}},\\; i \\in \\{0, 1, \\dots, \\tfrac{d_h}{2}-1\\}',
            caption: 'RoPE 正交恒等式：绝对位置在点积中严格消去，只保留相对距离 $n-m$。',
          },
        },
        {
          id: 'moe-decoupling',
          heading: '细粒度 MoE：把「显存容量」和「每步算力」拆开',
          paragraphs: [
            '稠密模型里知识容量和推理算力绑死：参数翻倍，每 token 计算量 $2N$ 就翻倍。**细粒度 MoE + 共享专家**把 FFN 拆成几百个小专家，路由器每次只唤醒 Top-$k$ 个。以 DeepSeek-V3 为例：61 层（前 3 层保持 Dense），每层 256 个路由专家选 8 个加 1 个常驻共享专家，总参数高达 671B，单 token 激活参数却只有 37.55B（仅占 5.6%）。',
            '但 MoE 只是把账单挪了位置：**显存依然按全部 671B 总参数算**（因为不知道下一词会命中哪个专家，所有专家必须常驻显存）；小 Batch 解码时不同请求可能分散命中几十个专家，导致单个专家分到的 token 很少、算术强度依然很低，跨机还要处理 Expert Parallelism 的 All-to-All 通信与热点不均。',
          ],
          table: {
            headers: ['架构组件', '经典 Transformer (2017–2021)', '2025–2026 现代标准', '对 AI Infra 系统的直接影响'],
            rows: [
              ['归一化层', 'Post-LayerNorm（需算均值+方差）', 'Pre-RMSNorm（仅算均方根）', '残差路径梯度稳定；少一次归约，易与 Residual Add 融合'],
              ['前馈网络 (FFN)', '2 矩阵 Dense MLP ($4d$, ReLU/GELU)', '3 矩阵 SwiGLU ($\\approx \\frac{8}{3}d$, 128 对齐)', 'Gate/Up 可拼为单次 GEMM；128 对齐避免 Tensor Core 尾块浪费'],
              ['位置编码', '绝对 Sinusoidal / 可学习编码', 'RoPE（高基频 $b=500\\text{k}+$, YaRN）', '相对位置不变性支持长上下文外推，但影响 KV 前缀重定位'],
              ['模型容量扩展', '纯 Dense（算力随总参线性暴涨）', '细粒度 MoE + 共享专家（如 256 选 8）', '单步 FLOPs 降一个量级，但静态显存按总参计且新增 EP All-to-All'],
            ],
          },
        },
        {
          id: 'modern-blocks-code',
          heading: '手写 RMSNorm、SwiGLU 与 RoPE 关键代码',
          paragraphs: [
            '下面给出三个现代骨干组件的最小参考写法（完整含 GQA 与 MLA 见 `lab1_2_modern_transformer_blocks.py`）。注意 RMSNorm 里先转 `float32` 算平方均值再转回原精度——规约在片上寄存器完成不加 HBM 流量，却能避免 BF16 累加下溢。',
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
          question: '为什么 SwiGLU 相比经典 2 矩阵 FFN（隐藏宽度 $4d$）通常把中间宽度设为 $d_{\\text{ff}} \\approx \\frac{8}{3} d$ 并向上对齐到 128 或 256 的倍数？',
          options: [
            '因为 SiLU 激活函数在宽度超过 $3d$ 时会梯度消失',
            '因为 SwiGLU 包含 $W_{\\text{gate}}, W_{\\text{up}}, W_{\\text{down}}$ 三个矩阵，$3 \\times \\frac{8}{3}d^2 = 8d^2$ 恰好与经典 2 矩阵 $4d$ FFN 参数量相等；128/256 对齐则确保 Tensor Core GEMM 高效向量化访存',
            '因为 PyTorch 的 Linear 层强制要求输入宽度是 128 的倍数',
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
            '归约求和是在片上寄存器/SRAM 内完成的，临时升到 FP32 并不增加 HBM 显存读写字节数，却能彻底消除 BF16 累加精度漂移，是典型的零 IO 代价数值技巧。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 36–38 & 41 讲 · Pre-RMSNorm、RoPE、SwiGLU 与 MoE",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/37",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "知道基础 LayerNorm 与位置编码概念",
          readGuide: "从第 37 讲 RoPE 顺读到第 38 讲 SwiGLU 与第 41 讲 MoE，重点看每个改动省了哪些访存或改变了哪部分显存账。",
          note: "把现代骨干组件直接翻译成系统视角的参数量、激活显存与访存开销。",
        },
        {
          sourceId: "hands-on-llms-pdf",
          sourceTitle: "图解大模型（本地 PDF · 仅取第 3.2 节图解）",
          location: "第 3.2.2–3.2.3 节 · RMSNorm、SwiGLU 与 RoPE 直观图解（PDF 第 115–118 页）",
          url: "/local-pdfs/hands-on-llms.pdf#page=115",
          pdfPage: 115,
          level: "L1",
          format: "pdf",
          qualityScore: 4.5,
          estimatedMinutes: 10,
          isUserSource: true,
          prerequisite: "了解标准 Transformer Encoder/Decoder 结构",
          readGuide: "只看第 115–118 页的图 3-29、图 3-30（2017 vs 现代 Transformer Block 对照）和图 3-32（RoPE 注入位置），10 分钟建立直观画面后立刻切到 L2。",
          note: "全书仅精选极少量高价值图解页，跳过第 4–11 章所有传统 NLP 应用内容。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 2.4 节 · 条件计算与 MoE 专家权重复用（PDF 第 57–61 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=57",
          pdfPage: 57,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: "熟悉 Dense FFN 参数量计算",
          readGuide: "重点理解 MoE 如何把「决定显存容量的总参数量」与「决定每 token FLOPs 的激活参数量」解耦，以及专家激活批大小对算术强度的影响。",
          note: "定量讲清 Qwen3-235B-A22B、DeepSeek-V3 等细粒度 MoE 在系统层的真实资源特征。",
        },
        {
          sourceId: "llm-internals",
          sourceTitle: "大模型原理与架构（yeasy · 你的原资料）",
          location: "第 14.2 节 · 混合专家模型 MoE 张量形状与路由剖析",
          url: "https://yeasy.gitbook.io/llm_internals/di-si-bu-fen-mo-xing-yu-qian-yan-pian/14_future_trends/14.2_moe",
          level: "L2",
          format: "article",
          qualityScore: 4.4,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "了解标准 MLP 维度变换",
          readGuide: "重点看 Fine-Grained MoE（细粒度专家切分 + 共享专家）以及无辅助损失负载均衡（Aux-Loss-Free Balancing）的设计动机。",
          note: "补足 MoE 路由与 DeepSeekMoE 架构演进的清晰数学推导。",
        },
        {
          sourceId: "video-youtube",
          sourceTitle: "YouTube 单集精讲 · Umar Jamil",
          location: "LLaMA Explained: KV-Cache, RoPE, RMSNorm, GQA, SwiGLU（英文逐项推导）",
          url: "https://www.youtube.com/watch?v=Mn_9W1nCFLo",
          level: "L3",
          format: "video",
          qualityScore: 5,
          estimatedMinutes: 45,
          isUserSource: false,
          prerequisite: "熟悉线性代数与矩阵旋转",
          readGuide: "按时间轴重点看 RoPE 复数旋转相对位置证明、RMSNorm 去掉均值平移的原因，以及 SwiGLU 三矩阵 8/3d 维度对齐。",
          note: "YouTube 播放量最高、手推公式最扎实的现代 LLaMA 骨干单集视频。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · RethinkFun",
          location: "DeepSeek-MoE 原理讲解（18 分钟 · 5.3 万播放）",
          url: "https://www.bilibili.com/video/BV1uUPieDEK1",
          level: "L3",
          format: "video",
          qualityScore: 4.7,
          estimatedMinutes: 18,
          isUserSource: false,
          prerequisite: "了解普通 FFN 层结构",
          readGuide: "重点看「为什么要把大专家拆成细粒度小专家 + 共享专家」，对比传统 Mixtral 8x7B 与 DeepSeek-V3 256 专家的路由组合爆炸优势。",
          note: "18 分钟干净讲透细粒度 MoE 架构，适合搭配本地 lab1_2 代码同步观看。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "02_PyTorch_Algorithms / 03_RoPE_Tutorial.ipynb（RoPE 手写实现）",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/02_PyTorch_Algorithms/03_RoPE_Tutorial.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.6,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "熟悉 PyTorch 复数张量或相邻维切分",
          readGuide: "运行 Notebook 对比旋转矩阵形式与半维拼接（rotate_half）两种等价实现，验证不同绝对位置但相同相对距离下的点积不变性。",
          note: "同目录下还配有 01_RMSNorm、02_SwiGLU 和 06_MoE_Router 可一站式验证。",
        },
        {
          sourceId: "paper-arxiv",
          sourceTitle: "原始论文 · RoFormer（Su et al., 2021）",
          location: "arXiv:2104.09864 · Enhanced Transformer with Rotary Position Embedding",
          url: "https://arxiv.org/abs/2104.09864",
          level: "L4",
          format: "paper",
          qualityScore: 4.8,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "已通过视频或代码看懂二维平面向量旋转与复数乘法",
          readGuide: "重点只读 Section 3.2（Eq. 11–16 二维与多维旋转矩阵构造）和 Section 3.4.3（远程衰减特性），跳过实验表格细节。",
          note: "现代几乎所有开源 LLM（Llama/Qwen/DeepSeek）的统一位置编码理论源头。",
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
      subtitle: '128 头 MHA 跑 32K 上下文要吃 122 GB，DeepSeek MLA 如何压到 2.14 GB？',
      readingMinutes: 13,
      difficulty: '进阶',
      tags: ['KV Cache', 'MHA vs GQA', 'DeepSeek MLA', 'Weight Absorption', 'Decoupled RoPE'],
      summary:
        '61 层 128 头的标准 MHA 模型在 32K 上下文下，仅 1 个用户的 KV Cache 就占 122 GB——单张 96GB RTX PRO 6000 或 80GB H100 连 1 条长对话都装不下。本课拆解 MHA → GQA → DeepSeek MLA 的演进，并推导 MLA 如何通过「解耦 RoPE + 矩阵吸收」做到 56.89× 压缩且 Decode 阶段零解压。',
      oldVsNew: {
        oldTitle: '旧式多头注意力（MHA）：每个 Query 头独占一份 K/V 缓存',
        oldDesc:
          '每层每 token 存 $2 \\cdot n_h \\cdot d_h$ 个数；61 层 128 头模型下，单条 32K 请求光 KV Cache 就高达 122 GB，直接把单卡撑爆。',
        newTitle: '现代注意力方案：GQA（8×–16× 压缩）与 DeepSeek MLA（56.89× 低秩压缩）',
        newDesc:
          'GQA 让每组 Query 头共享 1 组 KV 头；DeepSeek MLA 把全部头的 KV 压进低秩潜向量 $c_t^{KV}$ 并在 Decode 时把升维矩阵吸收进 Query 权重，只存 576 个数就保留 128 头表达力。',
        whyChanged:
          'Decode 每步都要把全 Batch 的历史 KV Cache 从 HBM 扫一遍；压低 KV 体积既能放进更多并发请求，也能成倍减少 Attention 显存带宽消耗。',
      },
      sections: [
        {
          id: 'kv-cache-wall',
          heading: '算一笔 KV Cache 显存账：为什么它比权重更早撞墙',
          paragraphs: [
            '生成第 $t$ 个 token 时，$q_t$ 要和前面全部 $1 \\dots t$ 步的 Key/Value 做内积。为了不每步重算历史前缀，引擎把所有历史 $K, V$ 缓存在显存里，但这份缓存随层数 $L$、批大小 $B$ 和序列长度 $S$ 线性暴涨。',
            '直接代入 61 层、128 头、$d_h=128$（BF16 占 2B）算一遍：单个 token 占 $61 \\times 2 \\times 128 \\times 128 \\times 2 \\approx 3.81\\text{ MB}$，32K 长度单请求就是 **122.00 GB**。并发根本拉不起来，Batch 上不去，前面 1.1 课讲的 Roofline 带宽墙也永远跨不过去。',
          ],
          formula: {
            latex: '\\text{KV Bytes}_{\\text{MHA/GQA}} = B \\cdot S \\cdot L \\cdot 2 \\cdot n_{kv} \\cdot d_h \\cdot b_{\\text{kv}}, \\qquad \\text{KV Bytes}_{\\text{MLA}} = B \\cdot S \\cdot L \\cdot (d_c + d_R) \\cdot b_{\\text{kv}}',
            caption: 'KV Cache 字节账本：压低 $n_{kv}$（GQA）或直接压缩到 $d_c + d_R$（MLA）决定了最大并发天花板。',
          },
        },
        {
          id: 'mha-to-gqa',
          heading: 'MHA → MQA → GQA：分组共享 KV 头的甜点',
          paragraphs: [
            '最直白的省显存做法是让所有 Query 头共用 1 组 KV 头（MQA），但大模型上容易掉点。**GQA** 折中取甜点：每 $g = n_q / n_{kv}$ 个 Query 头共享 1 组 KV 头（Llama-3-70B 是 64:8 压缩 8×，Qwen2.5-32B 是 40:8 压缩 5×）。',
            'GQA 还有个顺带好处：从 HBM 读进来 1 份共享 $K, V$，可以直接喂给同组 $g$ 个 Query 头复用，Attention Decode 的算术强度同步放大 $g$ 倍。不过它有个天花板——当张量并行 $TP > n_{kv}$（如 $n_{kv}=8$ 却开 $TP=16$）时，多余的卡不得不重复拷贝同一份 KV 头。',
          ],
        },
        {
          id: 'deepseek-mla-absorption',
          heading: 'DeepSeek MLA：低秩压缩、解耦 RoPE 与矩阵吸收',
          paragraphs: [
            '**MLA（Multi-Head Latent Attention）** 换了个彻底不同的思路：不用删 KV 头，而是把输入 $h_t$ 先压成一个窄潜向量 $c_t^{KV} \\in \\mathbb{R}^{512}$ 存进 KV Cache，推理需要多头时再由各头升维矩阵 $W^{UK}, W^{UV}$ 还原。但这里有个代数卡点——如果直接对还原后的 Key 乘上 RoPE 旋转矩阵 $R_s$，旋转矩阵就会夹在 $q_t$ 和 $W^{UK}$ 中间，破坏矩阵乘法结合律，导致每步 Decode 还得把全部历史 $c_s^{KV}$ 解压回庞大的多头 $K$。',
            'DeepSeek 用**解耦 RoPE（Decoupled RoPE）** 绕开了这个卡点：把注意力的内容通道（NoPE）和位置通道（RoPE，仅 64 宽且全头共享一份 $k_t^R$）拆开。内容通道里没有旋转矩阵挡路，Decode 时就可以利用结合律把 $W^{UK}$ 预先吸收到 $Q$ 侧、把 $W^{UV}$ 吸收到 $W^O$ 侧，直接拿吸收后的 Query 跟紧凑缓存 $c_s^{KV}$ 做点积——全程零解压！',
          ],
          formula: {
            latex: '(q_t^C)^\\top (W^{UK} c_s^{KV}) = \\underbrace{\\big((W^{UK})^\\top q_t^C\\big)^\\top}_{\\tilde{q}_t^C \\text{（权重吸收至 Q 侧）}} c_s^{KV}, \\qquad \\text{Score}_{t,s} = \\frac{(\\tilde{q}_t^C)^\\top c_s^{KV} + (q_t^R)^\\top k_s^R}{\\sqrt{d_{\\text{nope}} + d_R}}',
            caption: 'MLA 矩阵吸收恒等式：每层每 token 只需缓存 $c_t^{KV}$ (512) 与 $k_t^R$ (64)，推理无需展开多头 $K, V$。',
          },
          callout: {
            type: 'quant',
            title: '56.89× 压缩账本（61 层、128 头、head_dim=128、BF16 实测）',
            body: 'MHA 每层每 token 存 $2 \\times 128 \\times 128 = 32{,}768$ 个数（32K 占 **122.00 GB**）；8 头 GQA 存 $2{,}048$ 个数（32K 占 **7.62 GB**，16×）；MLA 只存 $512 + 64 = 576$ 个数（**$68.62\\text{ KB/tok}$**，32K 仅 **2.14 GB**），精确压缩 $32{,}768 / 576 = \\mathbf{56.89\\times}$。`lab1_2` 验证标准路径与矩阵吸收路径最大误差仅 $7.15 \\times 10^{-7}$。',
          },
          table: {
            headers: ['注意力机制（61 层, 128 头, $d_h=128$）', '单层缓存元素 / Token', 'KV / Token (BF16)', 'KV @ 32K 上下文', '相对 MHA 压缩比', 'Decode 核心工程特性'],
            rows: [
              ['MHA (128 KV heads)', '32,768', '3.81 MB', '122.00 GB', '1.00×', '表达力满格，但长上下文迅速 OOM 且带宽崩塌'],
              ['GQA (8 KV heads)', '2,048', '244.00 KB', '7.62 GB', '16.00×', '结构简单易部署；TP > 8 时产生 KV 头冗余复制'],
              ['**DeepSeek MLA ($d_c=512, d_R=64$)**', '**576**', '**68.62 KB**', '**2.14 GB**', '**56.89×**', '矩阵吸收零展开；配 FlashMLA + DP-Attention 高吞吐'],
            ],
          },
        },
        {
          id: 'mla-absorption-code',
          heading: 'MLA 矩阵吸收 PyTorch 等价验证',
          paragraphs: [
            '下面用 15 行 `einsum` 把 $W^{UK}$ 吸收到 `q_nope` 里，全程只读缓存里的 `c_kv` 和 `k_rope`（完整对照脚本见 `lab1_2_modern_transformer_blocks.py`），跑一遍就能确认它和展开完整 K/V 的输出在 FP32 下误差小于 $10^{-6}$。',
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
          '将上下文长度拖至 128K，对比 MHA、GQA 与 DeepSeek MLA 的 KV Cache 显存占用与 Decode 带宽加速比，并拨动 RoPE 2D 相位转盘验证 +4 同步位移下的内积不变性。',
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
            'MLA 矩阵吸收相对标准展开路径误差仅 `5.96e-07`（`< 1e-5`）；61 层 128 头模型 KV Cache 压低至 `68.6 KB/tok`（32K 仅 2.14 GB vs MHA 122.00 GB），精确实现 **56.89×** 压缩。',
          keyHighlights: [
            '手写 DeepSeek MLA 下投影产出压缩潜向量 $c_t^{KV}$ 与解耦 RoPE 键 $k_t^R$，Decode 零解压直接做注意力',
            '严格数值实证：Weight Absorption 与完整展开路径最大误差仅 `5.96e-07`，7 项 `assert` 全绿',
            '四联图定量呈现 MHA (122 GB) → GQA (7.62 GB) → MLA (2.14 GB) 的 **56.89×** KV 显存落差',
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
            '因为 RoPE 不能应用于长度大于 64 的向量',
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
            '标准 MHA 需要同时存 K 和 V（系数 2），共 $2 \\cdot n_h \\cdot d_h = 32{,}768$ 个数；MLA 把 K 和 V 联合压缩在同一份 $c_t^{KV}$（512）中，再加全头共享的一份 $k_t^R$（64），总计 576，比值精确为 $32768 / 576 = 56.888\\dots$。',
        },
        {
          question:
            '在推理 Prefill 阶段（大序列长度 $S$，Compute-Bound）与 Decode 阶段（单 Token，Memory-Bound），MLA 通常如何选择是否启用矩阵吸收？',
          options: [
            'Prefill 和 Decode 都必须强制使用矩阵吸收以减少 FLOPs',
            'Decode 阶段启用矩阵吸收以压低 HBM 访存带宽；而 Prefill 阶段往往反过来直接展开 $K, V$ 走常规高算术强度 FlashAttention GEMM，因为吸收模式在多头共享 $c^{KV}$ 上会带来更高的计算 FLOPs',
            'Prefill 阶段不需要计算注意力分数',
            '矩阵吸收仅在 CPU 推理上有效',
          ],
          answerIndex: 1,
          explanation:
            '矩阵吸收路径里点积内积长度从 $d_{\\text{nope}}=128$ 放大到了 $d_c=512$（FLOPs 多约 4 倍）。Decode 严重受限于显存带宽，拿富余算力换 56.89× 访存缩减非常划算；但 Compute-Bound 的 Prefill 阶段临时投影出多头 $K, V$ 走常规 FlashAttention 反而更快。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 40 讲 · MLA 多头潜在注意力（含 KV 账本对比）",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/40",
          level: "L1",
          format: "article",
          qualityScore: 4.9,
          estimatedMinutes: 18,
          isUserSource: true,
          prerequisite: "了解 GQA 概念与矩阵低秩分解直觉",
          readGuide: "重点看「为什么要把 K/V 联合压缩成单个潜向量 c_KV」以及「为什么 RoPE 会破坏矩阵吸收，从而引出 Decoupled RoPE」。",
          note: "中文讲解 DeepSeek MLA 动机与工程账本最清晰的一讲。",
        },
        {
          sourceId: "hands-on-llms-pdf",
          sourceTitle: "图解大模型（本地 PDF · 仅取第 3.2.1 节图解）",
          location: "第 3.2.1 节 · MHA → MQA → GQA 共享 KV 头图解（PDF 第 113–115 页）",
          url: "/local-pdfs/hands-on-llms.pdf#page=113",
          pdfPage: 113,
          level: "L1",
          format: "pdf",
          qualityScore: 4.5,
          estimatedMinutes: 8,
          isUserSource: true,
          prerequisite: "熟悉多头自注意力 Q/K/V 概念",
          readGuide: "快速看懂第 113–115 页的图 3-25 至图 3-28，一眼明白 GQA 如何按组共享 K/V 投影矩阵来缩小 KV Cache。",
          note: "零公式、8 分钟建立 MHA→GQA→MQA 的空间结构直觉。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 2.2–2.3 节 · 自回归 KV 消耗与上下文状态表示（PDF 第 41–56 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=44",
          pdfPage: 44,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: true,
          prerequisite: "看完 L1 GQA 与 MLA 概念",
          readGuide: "从第 44 页读起，重点比对 Qwen3-8B（GQA，144 KiB/token）与 DeepSeek-V3（MLA，~68.6 KiB/token）的精确每 token KV 字节数，以及长上下文下 KV 显存何时超过权重本身。",
          note: "把 KV Cache 内存墙与 MLA 压缩收益用统一字节公式算得明明白白。",
        },
        {
          sourceId: "llm-internals",
          sourceTitle: "大模型原理与架构（yeasy · 你的原资料）",
          location: "第 10.2 节 · KV Cache 与 MLA 低秩投影及矩阵吸收推导",
          url: "https://yeasy.gitbook.io/llm_internals/di-san-bu-fen-tui-li-yu-bu-shu-pian/10_inference_optimization/10.2_kv_cache",
          level: "L2",
          format: "article",
          qualityScore: 4.6,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "熟悉矩阵乘法结合律 (AB)C = A(BC)",
          readGuide: "重点跟随文中公式一步步把 W_UK 吸收进 W_Q、把 W_UV 吸收进 W_O，确认推理 Decode 阶段根本不需要显式还原完整 K/V 矩阵。",
          note: "矩阵吸收（Weight Absorption）代数推导非常工整，适合对照 lab1_2 验算。",
        },
        {
          sourceId: "video-youtube",
          sourceTitle: "YouTube 单集精讲 · Welch Labs",
          location: "How DeepSeek Rewrote the Transformer [MLA]（动画视觉深潜）",
          url: "https://www.youtube.com/watch?v=0VLAoVGf_74",
          level: "L3",
          format: "video",
          qualityScore: 5,
          estimatedMinutes: 22,
          isUserSource: false,
          prerequisite: "已了解 MHA 与 KV Cache 基本概念",
          readGuide: "重点看 3D 矩阵动画演示 MLA 潜空间压缩与 Weight Absorption 融合过程，直观感受为何能在保持多头表达力的同时大幅削减 KV 带宽。",
          note: "全网公认可视化水平最高的 DeepSeek MLA 单集英文视频。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · RethinkFun",
          location: "DeepSeek-V2 MLA 原理讲解（17 分钟 · 4.1 万播放）",
          url: "https://www.bilibili.com/video/BV1BYXRYWEMj",
          level: "L3",
          format: "video",
          qualityScore: 4.8,
          estimatedMinutes: 17,
          isUserSource: false,
          prerequisite: "知道 GQA 与 RoPE 的基本作用",
          readGuide: "顺着视频手画一遍 c_KV、k_R 解耦支路与矩阵吸收公式，再回到本站 AttentionKvComparator 模拟器验证 56.89× 压缩比。",
          note: "中文节奏紧凑、直奔 MLA 核心难点的单集讲解。",
        },
        {
          sourceId: "deepseek-open-infra",
          sourceTitle: "原始论文 · DeepSeek-V2（MLA 提出论文）",
          location: "arXiv:2405.04434 · DeepSeek-V2: Strong, Economical, and Efficient MoE",
          url: "https://arxiv.org/abs/2405.04434",
          level: "L4",
          format: "paper",
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: "已通过 L2/L3 理解矩阵吸收与 Decoupled RoPE",
          readGuide: "只需精读 Section 2.1（Figure 2 的 MHA/GQA/MQA/MLA 对比图与 Eq. 1–19），以及 Table 1 的 KV Cache 每 token 占用对比表，跳过训练数据与评测章节。",
          note: "MLA 原始设计蓝图，读完这 4 页即可掌握 2025–2026 长上下文推理最重要的架构创新。",
        },
      ],
    },
  ],
};

export default MOD1;
