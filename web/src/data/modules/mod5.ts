import type { ModuleDef } from '../../types/curriculum';

export const MOD5: ModuleDef = {
  id: 'mod5',
  number: '05',
  title: '现代训练系统与后训练 / RL Infra',
  subtitle: '混合精度 16Ψ 显存与重计算 · LoRA/QLoRA 与 FSDP2 · DeepSeek GRPO 与 verl 训推协同',
  estimatedHours: 7,
  accent: 'violet',
  description:
    '把大模型训练和后训练的显存、时间与容错账本彻底算清楚：从 $16\\Psi$ 混合精度和选择性重计算，到单卡 96GB 微调（LoRA/QLoRA）与 FSDP2 异步存盘，再到 DeepSeek GRPO 和 `verl` 训推协同架构。',
  lessons: [
    // =========================================================================
    // Lesson 5.1: Mixed-Precision 16Ψ Ledger, Checkpointing & Overlap
    // =========================================================================
    {
      id: 'mod5-training-memory-overlap',
      moduleId: 'mod5',
      number: '5.1',
      title: '混合精度训练显存账本、Activation Checkpointing 与通信计算重叠',
      subtitle: '7B 模型 BF16 权重只有 14 GB，放进 96GB 显卡全参训练为什么第一步就 OOM？',
      readingMinutes: 12,
      difficulty: '进阶',
      tags: ['16Ψ Mixed Precision', 'Activation Checkpointing', 'Selective Recomp', 'Fused Cross-Entropy', 'Comm Overlap'],
      summary:
        '7B 模型 BF16 权重明明只有 14 GB，放进 96GB RTX PRO 6000 开全参训练却会在第一步直接 OOM——光静态状态就要 112 GB，还没算上激活和 152K 大词表的 10 GB logits 尖峰。本课拆清混合精度 $16\\Psi$ 账本、Full vs Selective Checkpointing 以及大词表与通信重叠里的隐藏峰值。',
      oldVsNew: {
        oldTitle: '旧直觉：以为训练显存只是「权重 × 2」，一 OOM 就硬把 Batch 缩成 1',
        oldDesc:
          '忽视 FP32 Master Weights、AdamW 一二阶矩和大词表 logits 的隐形峰值，爆显存后只会暴力开 Full Checkpointing 拖垮吞吐。',
        newTitle: '现代训练显存治理：双账本精准拆解 + Selective Checkpointing + Fused Cross-Entropy + 异步重叠',
        newDesc:
          '只重算显存大、算力轻的非线性层，用分块交叉熵消灭词表 logits 尖峰，并用 FSDP2 Prefetch / 梯分桶把通信藏进反向计算里。',
        whyChanged:
          '现代模型词表扩到 128K–152K、上下文拉到 32K–128K，激活显存和瞬时尖峰经常超过静态状态数倍，必须按生命周期精确控峰。',
      },
      sections: [
        {
          id: 'mixed-precision-16psi',
          heading: '混合精度训练静态显存 16Ψ 的第一性推导',
          paragraphs: [
            '既然前反向 GEMM 全走 BF16，为什么不能干脆丢掉 FP32？因为 BF16 只有 7 位尾数（分辨率约 $0.0078$）：当 $w=1.0$、单步更新量 $\\eta g = 5 \\times 10^{-5}$ 直接加到 BF16 权重上时会被直接舍入吞掉（**Swamping**），模型原地停滞不学。',
            '所以标准混合精度训练必须给每个参数留四份状态：BF16 权重 ($2\\Psi$) + BF16 梯度 ($2\\Psi$) + 专司精准累加的 **FP32 Master Weights** ($4\\Psi$) + AdamW 一二阶矩 ($8\\Psi$) = **$16\\Psi$**（若用 FP32 梯度累加则是 $18\\Psi$）。每 1B 参数固定吃 16 GB，7B 全参光静态就是 112 GB，单卡 96GB 必然 OOM。',
          ],
          formula: {
            latex: 'M_{\\text{static}} = \\underbrace{2\\Psi}_{\\text{BF16 权重}} + \\underbrace{2\\Psi}_{\\text{BF16 梯度}} + \\underbrace{4\\Psi}_{\\text{FP32 主权重}} + \\underbrace{8\\Psi}_{\\text{AdamW }(m,v)} = 16\\Psi \\text{ Bytes}',
            caption: '标准 BF16 + FP32 AdamW 静态显存公式（换用 8-bit AdamW 可把优化器 $8\\Psi$ 压到 $2\\Psi$，总计降至 $10\\Psi$）。',
          },
          callout: {
            type: 'quant',
            title: 'Hopper / Blackwell 的新省法：FP8 训练与低比特优化器',
            body: 'DeepSeek-V3 和 TorchTitan 已将线性层前反向推进到细粒度块缩放 **FP8 GEMM**；显存紧张的微调场景则常用 8-bit Paged AdamW 或 BF16 Stochastic Rounding（随机舍入）把 $12\\Psi$ 的 FP32 状态压薄。',
          },
        },
        {
          id: 'activation-checkpointing',
          heading: '动态激活显存与 Full vs Selective Checkpointing',
          paragraphs: [
            '反向算权重梯度 $\\nabla_W = X^\\top \\nabla_Y$ 必须留着前向输入激活，哪怕开了 FlashAttention 和 SP，单层仍需约 $s \\cdot b \\cdot h \\cdot (34/TP)$ 字节，80 层长文本轻松突破 60 GB。**Full Checkpointing** 每层只留 1 份输入、反向时整层重跑前向：代价是多算 ~33% FLOPs（$6N \\to 8N$），`lab5_1` 实测把 8 层激活从 **18.25 MB 砍到 2.25 MB（省 8.11×）** 且梯度误差严格为 `0.00e+00`。',
            '大规模预训练更偏好 **Selective Activation Checkpointing**：RMSNorm、Dropout、SwiGLU 激活和 Softmax 吃掉了 70%+ 激活显存，算力却不到 10%；专门只重算这些「显存肥、算力瘦」的层、留住昂贵 GEMM 输出，花不到 10% 的额外算力就能省回 70%+ 激活显存。',
          ],
          table: {
            headers: ['训练显存优化技术', '作用对象', '典型显存节省幅度', '计算 / 通信额外代价', '2025–2026 工业推荐度'],
            rows: [
              ['Full Activation Checkpointing', '全部层内中间激活', '70%–90%（`lab5_1` 实测 8.11×）', '+33% FLOPs（$6N \\to 8N$）', '显存极度吃紧（单卡微调大模型）必开'],
              ['**Selective Checkpointing**', '仅重算 Norm/SwiGLU/Attn', '60%–75% 激活显存', '**仅 +5%–10% FLOPs**', '**大规模预训练首选标配**'],
              ['**Fused / Chunked Cross-Entropy**', '输出层 `[B*S, Vocab]` Logits', '单步立省 **4–16 GB 瞬时峰值**', '近乎零开销（融合 Triton 核）', '**128K+ 大词表模型必开！**'],
              ['8-bit / Paged AdamW', 'AdamW 一二阶矩状态', '静态显存 $16\\Psi \\to 10\\Psi$ (-37.5%)', '极轻微量化/分页开销', '单卡/小集群微调强烈推荐'],
            ],
          },
        },
        {
          id: 'hidden-peak-and-overlap',
          heading: '两个常被漏算的瞬时峰值：152K 大词表 Logits 与 Prefetch 堆积',
          paragraphs: [
            '算完静态和激活明明才 75 GB，96GB 卡却在算 loss 时瞬间 OOM，十有八九栽在大词表上：Qwen2.5 词表有 152,064 个词，在 $B \\cdot S = 8192$ 时如果先物化完整 FP32 logits `[8192, 152064]`，单这一张张量就要 **4.98 GB**，叠加反向梯度直接冲破 **10 GB**！用 Liger-Kernel / Cut Cross-Entropy 按 token 分块融合投影与交叉熵，全程不物化完整 logits，立省 10+ GB。',
            '通信重叠里也藏着峰值权衡：DDP 靠 **Gradient Bucketing** 把顶层先算出的梯度按 25MB 分桶立刻异步 AllReduce；FSDP2 靠算第 $l$ 层时异步 Prefetch 第 $l+1$ 层权重。但如果把 Prefetch 深度拉得太大，多层未释放权重叠在一起反而会把瞬时显存顶破上限。',
          ],
          callout: {
            type: 'warning',
            title: '排 OOM 别靠猜，抓一份 PyTorch Memory Snapshot',
            body: '调 `torch.cuda.memory._record_memory_history()` 导出内存生命周期轨迹，丢进 `pytorch.org/memory_viz` 一眼就能分清究竟是稳态激活、大词表 logits 尖峰、FSDP 预取堆积还是分配器碎片。',
          },
        },
        {
          id: 'ckpt-verify-code',
          heading: '用 saved_tensors_hooks 精确审计重计算显存节省',
          paragraphs: [
            'PyTorch 原生 `saved_tensors_hooks` 能逐字节拦截反向传播真正保存的中间激活，下面这段钩子摘自 `lab5_1_lora_qlora_and_ckpt.py`，直接量化出 8.11× 激活节省。',
          ],
          code: {
            lang: 'python',
            filename: 'measure_checkpoint_memory.py',
            caption: '利用 PyTorch `saved_tensors_hooks` 精确测量 Activation Checkpointing 的激活字节数',
            content: `import torch
from torch.utils.checkpoint import checkpoint

def measure_saved_activation_bytes(blocks, x: torch.Tensor, use_ckpt: bool) -> int:
    saved_bytes = 0
    seen_ptrs = set()

    def pack_hook(t: torch.Tensor):
        nonlocal saved_bytes
        ptr = t.data_ptr()
        if ptr not in seen_ptrs and not t.is_leaf:      # 排除模型参数叶子，仅统计中间激活
            seen_ptrs.add(ptr)
            saved_bytes += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
        h = x
        for blk in blocks:
            h = checkpoint(blk, h, use_reentrant=False) if use_ckpt else blk(h)
        h.pow(2).mean().backward()
    return saved_bytes`,
          },
        },
      ],
      simulator: {
        id: 'training-memory-planner',
        title: '训练与后训练（Full / LoRA / QLoRA / GRPO）显存规划器',
        guidePrompt:
          '将目标显卡设为 RTX PRO 6000 96GB，先选择 32B 模型查看 Full SFT 如何 OOM，再依次开启 Selective/Full Checkpointing、切换 LoRA 与 QLoRA，观察静态权重、优化器、激活与余量的实时变化。',
      },
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 5.1: Activation Checkpointing 显存瀑布图与混合精度训练实验',
          notebookPath: 'labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          filePath: 'labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py',
          command: 'labs/.venv/bin/python labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py',
          goal: '在 Colab L4/A100（或本地 Mac）中利用 `torch.autograd.graph.saved_tensors_hooks` 逐字节计量 Activation Checkpointing 显存瀑布图，同步对比全参 $16\\Psi$ 与 LoRA/QLoRA 显存账本。',
          expectedSignal:
            '实测 Activation Checkpointing 将保存的中间激活从 `18.25 MB` 压低至 `2.25 MB`（**8.11× 节省**），且反向梯度与标准反传误差严格为 **`0.00e+00`**，14 项 `assert` 全绿。',
          keyHighlights: [
            '使用 `saved_tensors_hooks` 精确拦截反向保存的中间激活，实证 **8.11×** 显存削减（`18.25 -> 2.25 MB`）',
            '严格校验开启重计算前后梯度数值误差为 **`0.00e+00`**，量化 1.33× 计算换显存权衡',
            '四联仪表盘并排对比静态 $16\\Psi$、重计算动态激活与 LoRA/QLoRA 显存拆解',
          ],
          ablationTip:
            '在 `#@param` 区域调节 `LORA_RANK`（4/8/16/32）与 `NF4_BLOCK_SIZE`（32/64/128），对比基座压缩与激活重计算对训练总显存峰值的联合压降效果。',
        },
        {
          tier: 'mac',
          title: 'Mod 5 自动化单元测试套件（8 项微调、重计算与 GRPO 断言）',
          filePath: 'labs/05_training_rl/test_mod5.py',
          command: 'labs/.venv/bin/pytest labs/05_training_rl/test_mod5.py -v',
          goal: '自动验证 LoRA 合并、NF4 量化精度、Activation Checkpointing 梯度等价与 GRPO 优势/KL 数学性质。',
          expectedSignal: '`8 passed`，零 Warning。',
        },
      ],
      quiz: [
        {
          question:
            '标准 BF16 + FP32 AdamW 混合精度训练需要高达 $16\\Psi$ 字节的静态显存，其中为什么必须保留 $4\\Psi$ 的 FP32 Master Weights 副本，而不能直接把梯度累加到 BF16 权重上？',
          options: [
            '因为 NVIDIA GPU 无法执行 BF16 加法指令',
            '因为 BF16 仅 7 位尾数，极小的学习率更新量 $\\eta g$ 直接加到大数量级 BF16 权重上会被舍入吞没（Swamping），导致权重长期无法更新、训练停滞',
            '因为 PyTorch 禁止对 BF16 参数设置 `requires_grad=True`',
            '因为 FP32 Master Weights 可以减少 50% 的反向计算量',
          ],
          answerIndex: 1,
          explanation:
            'BF16 动态范围与 FP32 相同（8 位指数），但尾数精度粗疏（仅 7 位）；维护 FP32 主权重承接细小更新、前反向再截断回 BF16 喂给 Tensor Core，是混合精度训练收敛性的根基。',
        },
        {
          question:
            '在现代大规模 LLM 预训练中，为什么 **Selective Activation Checkpointing** 相比 Full Checkpointing 拥有显著更高的吞吐/显存性价比？',
          options: [
            '因为 Selective Checkpointing 跳过了所有反向传播梯度计算',
            '因为 RMSNorm、SwiGLU 激活与 Softmax 等操作占用了绝大多数激活显存却只消耗极少 FLOPs，仅重算这些高显存/低算力操作即可用 <10% 额外算力省掉 >70% 激活显存',
            '因为 Full Checkpointing 会引入不可忽视的梯度数值误差',
            '因为 Selective Checkpointing 不需要 GPU 支持',
          ],
          answerIndex: 1,
          explanation:
            '重计算的本质是用多余的 FLOPs 换稀缺的 VRAM；避开算力最贵的矩阵乘法投影、专挑「显存肥、算力瘦」的逐元素与注意力激活重算，能够把单位算力换回的显存收益最大化。',
        },
        {
          question:
            '训练 152K 超大词表模型（如 Qwen2.5/Qwen3）时，如果发现显存峰值远超 $16\\Psi$ 与常规激活估算，最常见却最容易被忽视的「隐形峰值杀手」是什么？',
          options: [
            'RMSNorm 的 1D 缩放向量 $\\gamma$',
            '输出层 LM Head 物化出的完整 FP32 Logits 矩阵 $[B\\cdot S, V]$ 及其梯度（单步可瞬时暴涨 10+ GB），必须通过 Chunked / Fused Cross-Entropy 消除物化',
            'RoPE 的一维余弦查找表',
            'Python 解释器本身占用的 50 MB 内存',
          ],
          answerIndex: 1,
          explanation:
            '词表扩大到 152K 后，$[B \\cdot S, V]$ 的元素数量与整层中间激活量级相当甚至更大，将其分块在片上融合计算 Cross-Entropy 损失与梯度是现代训练引擎的标准优化。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 104 讲 · 混合精度训练与激活重计算（显存四座大山入门）",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/104",
          level: "L1",
          format: "article",
          qualityScore: 4.8,
          estimatedMinutes: 18,
          isUserSource: true,
          prerequisite: "了解标准反向传播与 AdamW 优化器",
          readGuide: "记住 BF16 参数（2Ψ）+ BF16 梯度（2Ψ）+ FP32 Master/Momentum/Variance（12Ψ）= 16Ψ 静态基线，再看 Activation Checkpointing 如何用 ~33% 重算换取数倍激活显存下降。",
          note: "快速建立训练态显存远超推理态的定量直觉。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · 算法魔法师",
          location: "同样是大模型，显存为啥能差一倍？FP32 / FP16 / BF16 讲透（8 分钟 · 3.5 万播放）",
          url: "https://www.bilibili.com/video/BV1zPQGBfEHu",
          level: "L1",
          format: "video",
          qualityScore: 4.6,
          estimatedMinutes: 8,
          isUserSource: false,
          prerequisite: "无额外前置",
          readGuide: "8 分钟看清 FP16 为什么容易下溢需要 Loss Scaling，而 BF16 靠与 FP32 相同的 8 位指数位成为现代预训练默认标配。",
          note: "极短高效的数值精度入门单集。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 10.1–10.2 节 · 训练容量与时间估算、状态分片与重计算（PDF 第 410–424 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=410",
          pdfPage: 410,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: true,
          prerequisite: "已理解 16Ψ 静态训练状态公式",
          readGuide: "精读第 410–424 页：重点关注「张量生命周期峰值」（为什么分片数翻倍但执行期临时缓冲与大词表 Logits 峰值并不会同步减半）以及 Selective vs Full Checkpointing 的计算-显存权衡。",
          note: "直破「只算静态状态、忽略执行期瞬时峰值而 OOM」的工程盲区。",
        },
        {
          sourceId: "hf-ultrascale-playbook",
          sourceTitle: "The Ultra-Scale Playbook（Hugging Face）",
          location: "Memory Usage in Transformers & Mixed Precision Training 专题",
          url: "https://nanotron-ultrascale-playbook.static.hf.space/index.html#memory_usage_in_transformers",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "熟悉 Transformer 层维度",
          readGuide: "重点看激活显存随序列长度和 Batch Size 的精确曲线、大词表 Cross-Entropy Logits 瞬时显存尖峰，以及 `#mixed_precision_training` 中 FP8 块缩放训练的引入。",
          note: "图表直观展示每一类张量在训练步不同时刻的显存占比。",
        },
        {
          sourceId: "aispe",
          sourceTitle: "AI Systems Performance Engineering（双语站 · 你的原资料）",
          location: "第 13 章 · PyTorch 性能分析、显存快照与多卡 HTA 调优",
          url: "https://aispe.notlate.cn/chapters/ch13/",
          level: "L2",
          format: "article",
          qualityScore: 4.9,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: "写过 PyTorch 训练循环",
          readGuide: "重点学习用 PyTorch Memory Snapshot 定位激活峰值、用 NVTX + Nsight Systems / HTA 诊断通信与计算是否真正重叠（Overlap）。",
          note: "把显存和重叠分析转化为可实操的 Profiling 手段。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "02_PyTorch_Algorithms / 19_Activation_Checkpointing.ipynb",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/02_PyTorch_Algorithms/19_Activation_Checkpointing.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.7,
          estimatedMinutes: 25,
          isUserSource: true,
          prerequisite: "了解 PyTorch autograd 自定义前反向钩子",
          readGuide: "运行 Notebook 实测开启激活重计算前后的显存峰值变化与耗时增加比例，再对照本站 `lab5_1_lora_qlora_and_ckpt.py` 的 `saved_tensors_hooks` 验证梯度零误差。",
          note: "同仓库 `04_CUDA.../15_Communication_Computation_Overlap_Advanced_Scheduling.ipynb` 可延伸练习通信重叠。",
        },
        {
          sourceId: "deepseek-open-infra",
          sourceTitle: "原始论文 · DeepSeek-V3 FP8 混合精度训练技术报告（2024-12）",
          location: "arXiv:2412.19437 · Section 3.3（细粒度块缩放 FP8 训练与高精度累加）",
          url: "https://arxiv.org/abs/2412.19437",
          level: "L4",
          format: "paper",
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "已掌握 BF16 混合精度训练与量化缩放因子概念",
          readGuide: "只精读 Section 3.3（Figure 6–7：激活 1×128 Tile 缩放、权重 128×128 Block 缩放与 WGMMA 定期提升至 FP32 累加），理解 2025–2026 如何突破纯 BF16 迈向大规模 FP8 原生预训练。",
          note: "现代大规模 FP8 训练的工业标杆设计蓝图。",
        },
      ],
    },

    // =========================================================================
    // Lesson 5.2: LoRA, QLoRA, FSDP2 & Fault-Tolerant Checkpointing
    // =========================================================================
    {
      id: 'mod5-peft-fsdp2-ckpt',
      moduleId: 'mod5',
      number: '5.2',
      title: '参数高效微调与现代 FSDP2 工程实战：LoRA、QLoRA 与容错 Checkpoint',
      subtitle: '如何把 1.1 TB 的 70B 微调压进单张 96GB 卡，以及 FSDP2 为什么取代了旧 FSDP1？',
      readingMinutes: 13,
      difficulty: '进阶',
      tags: ['LoRA Zero-Init', 'QLoRA NF4', 'PyTorch FSDP2', 'DTensor', 'Async Checkpointing'],
      summary:
        '全参微调 70B 需要 1.1 TB 静态显存，而 LoRA 砍掉 $14\\Psi$ 梯度和优化器状态、QLoRA 再把冻结基座压成 4-bit NF4（~0.55 B/param），直接让单卡 RTX PRO 6000（96GB）跑通 70B 微调且部署零额外延迟。扩展到多卡和千卡集群时，本课解释为何 PyTorch FSDP2（`DTensor`）取代了旧 FSDP1，以及异步 Checkpoint 如何把存盘停机时间从分钟压到秒级。',
      oldVsNew: {
        oldTitle: '旧工程栈：多机全参微调 + 旧版 FSDP1 (`FlatParameter`) + 同步阻塞存盘',
        oldDesc:
          'FSDP1 把整层参数揉进 1D `FlatParameter`，和 `torch.compile`、Float8 缩放及 LoRA 冻结参数冲突不断；每次存 Checkpoint 都要停训几分钟。',
        newTitle: '现代训练栈：LoRA/QLoRA (NF4 双量化) + FSDP2 (`DTensor` 逐参数切分) + 异步 DCP',
        newDesc:
          'QLoRA 把 70B 静态显存压到 ~44 GB 且推理期无损合并；FSDP2 原生无缝叠加 `torch.compile` + Float8 + TP；异步主机内存快照让 GPU 几秒后就恢复训练。',
        whyChanged:
          '单卡 96GB 大显存普及和千卡硬件故障常态化并行，训练工程同时要求单卡高性价比微调和多卡零阻力组合扩展。',
      },
      sections: [
        {
          id: 'lora-qlora-math',
          heading: 'LoRA 无损合并与 QLoRA (NF4) 的显存账本',
          paragraphs: [
            '**LoRA** 冻结预训练基座 $W_0$，只在旁路挂一对低秩矩阵 $\\Delta W = \\frac{\\alpha}{r} B A$（$A$ 随机初始化，**$B$ 全零初始化**保证第 0 步输出和原模型严格一致）。基座冻结直接省掉 $14\\Psi$ 的梯度与优化器显存，静态显存降到 $2\\Psi + 16\\Psi_{\\text{LoRA}}$；训完直接合并回 $W_0 + \\frac{\\alpha}{r}BA$，推理部署零额外延迟（`lab5_1` 合并误差仅 $3.22 \\times 10^{-6}$）。',
            '但 70B 的 BF16 冻结基座 $2\\Psi$ 仍有 141 GB。**QLoRA** 针对正态分布权重设计了 16 级分位点码本 NF4，再把每 64 个权重的缩放因子做二次 FP8 量化（Double Quantization），把冻结基座压到每参数 ~0.55 B（真实 `Qwen2.5` 权重余弦相似度达 0.9953，较 FP32 缩 7.53×），于是 70B 静态总显存落到 **~44 GB**，单张 RTX PRO 6000（96GB）游刃有余。',
          ],
          formula: {
            latex: 'h = W_0 x + \\frac{\\alpha}{r} B A x \\xrightarrow{\\text{推理期无损合并}} \\left(W_0 + \\frac{\\alpha}{r} B A\\right) x, \\qquad M_{\\text{QLoRA}} \\approx 0.55\\,\\Psi + 16\\,\\Psi_{\\text{LoRA}}',
            caption: 'LoRA 低秩旁路无损合并与 QLoRA 静态显存账本：把 70B 全参 1.1 TB 压进单卡 96GB。',
          },
          table: {
            headers: ['RTX PRO 6000 (96GB) 微调配方', '推荐基座模型', '精度与优化策略', '静态显存', '激活 + 缓冲', '总估算显存（96GB 余量）'],
            rows: [
              ['黄金单卡 SFT / GRPO', 'Qwen2.5-7B / 14B', 'BF16 + LoRA ($r=32$) + Act Ckpt', '~18–33 GB', '~26–30 GB', '**~45–63 GB（余 33–51 GB）**'],
              ['大尺寸单卡推理微调', 'Qwen2.5-32B / R1-Distill-32B', 'QLoRA (NF4 + BF16 LoRA $r=32$) + Ckpt', '~25.5 GB', '~32 GB', '**~57.5 GB（余 38.5 GB）**'],
              ['**超大规模单卡 SFT**', '**Llama-3.3-70B / Qwen2.5-72B**', '**QLoRA (NF4 + Double Quant) + 8-bit Paged AdamW**', '**~44 GB**', '**~24 GB**', '**~68 GB（余 28 GB）**'],
              ['双卡全参微调 / GRPO', 'Qwen2.5-14B (2× GPU)', 'PyTorch FSDP2 (`fully_shard`) + 8-bit AdamW', '~58.8 GB/卡', '~22 GB/卡', '**~80.8 GB/卡（余 ~15 GB）**'],
            ],
          },
        },
        {
          id: 'fsdp2-modern-stack',
          heading: '从旧版 FSDP1 / 朴素 ZeRO 迁移到 PyTorch FSDP2 (fully_shard)',
          paragraphs: [
            '旧版 FSDP1 把整个模块的所有参数拍扁拼接成一整块 1D `FlatParameter` 再切分，结果一旦遇到部分参数冻结（LoRA）、`torch.compile` 追踪、按参数粒度做 Float8 缩放或叠加 TP 2D 并行，就到处打架。',
            '**PyTorch FSDP2（`fully_shard`）** 彻底砍掉 `FlatParameter`，改用原生 **`DTensor` 逐参数沿第 0 维切分**。每个参数保持自己的独立形状和元数据，既能无缝组合 `torch.compile`、Float8 All-Gather（再省一半通信量）与 `DeviceMesh` 2D/3D 并行，也让分布式 Checkpoint 读写变得直截了当。',
          ],
          callout: {
            type: 'insight',
            title: '避坑指南：FSDP2 混合精度配置与 fully_shard 调用顺序',
            body: '务必**先逐层对每个 Transformer Block 调用 `fully_shard(block, mp_policy=...)`，最后再对顶层 `model` 调用 `fully_shard(model)`**。如果只包顶层，FSDP2 会把全模型当成一块一次性 AllGather，完全丧失按层释放显存的效果。',
          },
        },
        {
          id: 'fault-tolerant-async-ckpt',
          heading: '集群容错数学与异步分布式 Checkpoint（Async DCP）',
          paragraphs: [
            '千卡连续训练数周时，单卡故障率叠加会把整群平均无故障时间（MTBF, $M$）拉短到几小时。存盘太勤浪费算力，存盘太稀故障回滚损失大，**Young/Daly 公式**给出了最优存盘间隔 $T_{\\text{opt}} \\approx \\sqrt{2 C M}$（$C$ 为单次存盘阻塞训练的时间）。',
            '同步落盘写几 TB 到远端存储往往阻塞几分钟；**PyTorch Async DCP** 则先花 1–5 秒把各卡分片经 PCIe 拷进主机 CPU Pinned RAM，GPU 立刻恢复训练，后台线程慢慢异步刷盘。阻塞时长 $C$ 缩小几十倍后，千卡有效训练占比（Goodput）直接从不到 85% 拉升到 **97%+**。',
          ],
          formula: {
            latex: 'T_{\\text{opt}} \\approx \\sqrt{2 \\cdot C \\cdot M}, \\qquad \\text{Goodput}_{\\text{ckpt}} \\approx 1 - \\sqrt{\\frac{2C}{M}}',
            caption: 'Young/Daly 最优存盘周期：用主机内存异步快照把阻塞时间 $C$ 压到秒级，是千卡高 Goodput 的关键。',
          },
        },
        {
          id: 'lora-fsdp2-code',
          heading: '实战代码：LoRA 无损合并与 PyTorch FSDP2 (fully_shard) 最小脚手架',
          paragraphs: [
            '下面把 `LoRALinear` 零初始化/无损合并和 PyTorch 2.5+ 原生 `fully_shard` 放进同一份参考模板（完整实验与 96GB 配方见 `lab5_1` 和 `train_fsdp2_grpo_gpu.py`）。',
          ],
          code: {
            lang: 'python',
            filename: 'lora_and_fsdp2_modern.py',
            caption: 'LoRA 零初始化无损合并模块 + PyTorch 原生 FSDP2 (`fully_shard`) 逐层切分写法',
            content: `import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)             # 冻结基座：省去 14Ψ 优化器与梯度显存!
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))  # B 严格全零初始化!
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out

    @torch.no_grad()
    def merge_weights(self):
        if not self.merged:
            self.base.weight.add_((self.lora_B @ self.lora_A) * self.scale)
            self.merged = True                             # 推理期零额外延迟!

# PyTorch 原生 FSDP2 现代配置 (需 torch>=2.5 + 分布式环境)
def apply_fsdp2(model: nn.Module):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.layers:                             # 1. 先逐层切分每个 Transformer Block
        fully_shard(layer, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy)                # 2. 最后切分顶层模块
    return model`,
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 5.1: 真实 Qwen2.5 LoRA 无损合并与 QLoRA NF4 双量化实验',
          notebookPath: 'labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          filePath: 'labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py',
          command: 'labs/.venv/bin/python labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py',
          goal: '直接在真实 `Qwen/Qwen2.5-0.5B` 权重 `layers[0].self_attn.q_proj` `(896, 896)` 上手写验证 LoRA 零初始化、推理无损合并，以及 16 级 NormalFloat4 (NF4) 分块量化精度与压缩比。',
          expectedSignal:
            '真实 `Qwen2.5` 权重上 LoRA 第 0 步误差 `0.00e+00`、合并误差 `3.81e-05`；QLoRA NF4 重建余弦相似度 **`0.995341`** 且相对 FP32 压缩 **`7.53×`**，14 项 `assert` 全绿。',
          keyHighlights: [
            '真实 `Qwen/Qwen2.5-0.5B` `q_proj (896×896)` 实测：LoRA 零初始化 `0.00e+00`、无损合并误差 `3.81e-05`',
            '手写 Dettmers 16 级信息论最优 NF4 码本：真实权重余弦相似度 **`0.995341`**、相对 FP32 压缩 **`7.53×`**',
            '完整覆盖 Colab L4/A100 秒级实跑，附 4 联微调/量化/重计算可视化仪表盘',
          ],
          ablationTip:
            '切换 `#@param LORA_RANK`（4/8/16/32）与 `NF4_BLOCK_SIZE`（32/64/128），观察更细量化分组如何推高 NF4 余弦相似度与压缩权衡。',
        },
        {
          tier: 'gpu96',
          runtimeTier: 'rtx_pro_6000',
          title: 'NB 5.2: RTX PRO 6000 (96GB) FSDP2 逐层分片与 32B QLoRA 实战',
          notebookPath: 'labs/notebooks/05_2_fsdp2_grpo_verl_rtx6000.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_2_fsdp2_grpo_verl_rtx6000.ipynb',
          filePath: 'labs/05_training_rl/train_fsdp2_grpo_gpu.py',
          command:
            'torchrun --nproc_per_node=1 labs/05_training_rl/train_fsdp2_grpo_gpu.py --preset rtx_pro_6000_96gb_bf16_7b',
          goal: '实检 PyTorch 2.x 原生 FSDP2 (`fully_shard` + `DTensor`) 逐层切分范式，用 96GB 容量规划器覆盖 `7.6B / 14.7B / 32.5B / 70.6B` 三种微调路线，并直接输出 SM120 可执行配方。',
          expectedSignal:
            '实时校验 `HAS_FSDP2=True` 并运行 FSDP2/GRPO 步，4 联显存规划图精准标出 Colab 40GB OOM 红线与 RTX PRO 6000 96GB 安全甜点，6 项 `assert` 全绿。',
          keyHighlights: [
            '实证 PyTorch 2.x 原生 FSDP2 (`fully_shard` + `DTensor`) 逐层分片接口与混合精度策略',
            '覆盖 `7.6B` → `70.6B` 在 `QLoRA_NF4` / `LoRA_BF16` / `Full_BF16_FSDP2` 下的精确单卡/多卡容量预算',
            '直连 `lab5_3_rtx_pro_6000_training_recipe.md` 中的 SM120 CUDA 12.8+ 复制即跑配方',
          ],
          ablationTip:
            '在 `#@param` 中切换 `TRAIN_METHOD`（`QLoRA_NF4`/`LoRA_BF16`/`Full_BF16_FSDP2`）、`MODEL_SIZE_B`（7.6 → 70.6）与 `NUM_GPUS`（1/2/4），定位单卡 96GB 与双卡 FSDP2 的真实扩容拐点。',
          hardwareNote:
            '为何为 RTX PRO 6000 专属：32B/70B QLoRA 及多卡全参 FSDP2 远超 Colab 40GB 显存边界；无 96GB 卡时仍可本地运行规划仪表盘与 `cpu_smoke` 冒烟验证。',
        },
        {
          tier: 'colab',
          title: 'Lab 5.3 (Colab T4 预算核查): 16GB GPU QLoRA 1.5B CLI 配方',
          filePath: 'labs/05_training_rl/lab5_3_rtx_pro_6000_training_recipe.md',
          command:
            'python labs/05_training_rl/train_fsdp2_grpo_gpu.py --preset colab_t4_16gb_qlora_1_5b --dry-run',
          goal: '查阅 Colab Free T4 (16GB, SM75) 与 RTX PRO 6000 (96GB, SM120) 完整复制即用训练命令手册。',
          expectedSignal: '输出 T4 16GB 上 Qwen2.5-1.5B QLoRA 显存拆解（~10.7 GB VRAM），规避 T4 不支持 BF16 的常见报错。',
          hardwareNote: 'T4 不支持原生 BF16 与 FlashAttention-2，必须显式使用 `--fp16 true` 与 `--attn_implementation sdpa`。',
        },
      ],
      quiz: [
        {
          question:
            '在 LoRA 旁路 $\\Delta W = \\frac{\\alpha}{r} B A$ 中，为什么必须将矩阵 $B$ 初始化为全零矩阵（而非像 $A$ 一样随机高斯初始化），且部署推理时为何能做到「零延迟开销」？',
          options: [
            '因为全零初始化可以避免矩阵乘法计算',
            '将 $B$ 全零初始化保证训练第 0 步 $\\Delta W = 0$（模型起点与原预训练权重完全一致，不破坏先验）；推理前可直接执行离线线性合并 $W_{\\text{merged}} = W_0 + \\frac{\\alpha}{r} B A$，前向只需一次原尺寸矩阵乘',
            '因为 PyTorch 优化器无法更新非零初始化的矩阵',
            '因为全零矩阵在反向传播时梯度也为零，永远不会被更新',
          ],
          answerIndex: 1,
          explanation:
            '注意为什么不能把 $A$ 和 $B$ **同时**初始化为零：如果二者全零，反向梯度 $\\nabla_A \\propto B^\\top$ 和 $\\nabla_B \\propto A^\\top$ 全为零会陷入对称死锁；仅将 $B$ 置零、$A$ 随机初始化，既保证初值 $\\Delta W = 0$，又保证第一步 $\\nabla_B \\ne 0$ 正常启动梯度流。',
        },
        {
          question: 'PyTorch FSDP2 (`fully_shard`) 相比旧版 FSDP1 (`FlatParameter`) 最大的底层架构变革是什么？',
          options: [
            'FSDP2 放弃了参数切分，退回到了 DDP',
            'FSDP2 废弃了把所有参数揉成一维数组的 `FlatParameter`，改用基于 `DTensor` 的逐参数切分（Per-Parameter Sharding），从而原生兼容 `torch.compile`、Float8 缩放、LoRA 冻结参数与 2D/3D 并行组合',
            'FSDP2 只能在单卡 CPU 上运行',
            'FSDP2 把全部优化器状态强行放进了硬盘',
          ],
          answerIndex: 1,
          explanation:
            '基于 `DTensor` 的逐参数切分保留了每个参数的独立元数据与类型信息，是 2025–2026 PyTorch 生态实现编译、低精度通信与多维并行自由组合的架构基石。',
        },
        {
          question: '在千卡大模型预训练中，PyTorch 异步分布式 Checkpoint（Async DCP）是如何大幅拉升集群有效训练时间（Goodput）的？',
          options: [
            '彻底不保存任何 Checkpoint 避免花时间',
            'GPU 仅花数秒把本卡分片张量异步 D2H 拷贝至 CPU Pinned RAM 即立刻恢复训练，由后台线程慢速写入远端存储，将 Young/Daly 公式中的阻塞停机时间 $C$ 压低一个数量级以上',
            '把模型权重压缩成 1-bit 再存盘',
            '要求所有 GPU 把参数先 AllGather 到 Rank 0 再由 Rank 0 单独写入硬盘',
          ],
          answerIndex: 1,
          explanation:
            '由 $\\text{Goodput} \\approx 1 - \\sqrt{2C/M}$ 可知，只要通过主机内存异步中转把训练阻塞时长 $C$ 从 5 分钟压到 3 秒，即可在高频存盘（降低故障回滚损失）的同时将存盘开销压至 1% 以内。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "ai-infra-handbook",
          sourceTitle: "AI-Infra-Handbook（你的原资料）",
          location: "第 50 讲 · LoRA 参数高效微调（含显存账本对比）",
          url: "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/50",
          level: "L1",
          format: "article",
          qualityScore: 4.7,
          estimatedMinutes: 15,
          isUserSource: true,
          prerequisite: "已了解全参训练 16Ψ 显存占用",
          readGuide: "重点算清楚 LoRA 为什么只省下了优化器状态与梯度显存（14Ψ→几乎归零），而基座权重与激活显存仍占大头，从而理解 QLoRA 量化基座权重的必要性。",
          note: "一针见血厘清 LoRA 到底省了哪部分显存。",
        },
        {
          sourceId: "hands-on-llms-pdf",
          sourceTitle: "图解大模型（本地 PDF · 仅取第 12.2–12.3 节图解）",
          location: "第 12.2–12.3 节 · LoRA 与 QLoRA 原理图解（PDF 第 340–353 页）",
          url: "/local-pdfs/hands-on-llms.pdf#page=340",
          pdfPage: 340,
          level: "L1",
          format: "pdf",
          qualityScore: 4.5,
          estimatedMinutes: 15,
          isUserSource: true,
          prerequisite: "了解矩阵低秩分解直觉",
          readGuide: "快速浏览第 340–353 页的 LoRA 旁路适配图、权重零成本合并（W + BA）以及 QLoRA NF4 双重量化示意图，不必抄写旧版 TinyLlama 调包脚本。",
          note: "仅精选本书第 12 章的视觉化图解热身，随即转入 L2/L3 系统工程。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 10.4 节 · 数据输入、异步 Checkpoint 与故障恢复数学模型（PDF 第 436–443 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=436",
          pdfPage: 436,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: true,
          prerequisite: "了解基本故障率（MTBF）与期望概念",
          readGuide: "精读第 436–443 页：重点看 Young/Daly 最优保存周期公式 τ* = sqrt(2c / (λ_hw + λ_spike))、Loss Spike 回滚代价、以及为何异步保存返回并不等于可恢复点已提交。",
          note: "万卡集群训练容错与异步 Checkpoint 的定量必修课。",
        },
        {
          sourceId: "verl-and-torchtitan",
          sourceTitle: "PyTorch TorchTitan 官方现代训练栈（FSDP2 + Float8 + Async DCP）",
          location: "github.com/pytorch/torchtitan · Llama 3 现代 4D 并行与 FSDP2 配方",
          url: "https://github.com/pytorch/torchtitan/tree/main/torchtitan/models/llama3",
          level: "L2",
          format: "code",
          qualityScore: 5,
          estimatedMinutes: 30,
          isUserSource: false,
          prerequisite: "理解 ZeRO-3 原理与 PyTorch `torch.distributed`",
          readGuide: "精读 TorchTitan 如何用 PyTorch 原生 **FSDP2（per-parameter DTensor `fully_shard`）** 替代老旧 FSDP1 FlatParameter，并与 `torch.compile`、Float8 All-Gather 和异步分布式 Checkpoint（DCP）无缝组合。",
          note: "2025–2026 PyTorch 官方定义的现代分布式训练参考架构。",
        },
        {
          sourceId: "hugging-infra",
          sourceTitle: "Hugging-Infra 模型之下（你的原资料）",
          location: "02_PyTorch_Algorithms / 14_LoRA_Tutorial.ipynb（从零手写 LoRA）",
          url: "https://github.com/datawhalechina/hugging-infra/blob/main/02_PyTorch_Algorithms/14_LoRA_Tutorial.ipynb",
          level: "L3",
          format: "code",
          qualityScore: 4.7,
          estimatedMinutes: 20,
          isUserSource: true,
          prerequisite: "熟悉 `nn.Linear` 封装与权重初始化",
          readGuide: "核对为何 B 矩阵必须全零初始化、A 矩阵 Kaiming 初始化，以及推理部署前 `W_merged = W + (alpha/r) * B @ A` 的零延迟无损合并。",
          note: "配合本站 `lab5_1_lora_qlora_and_ckpt.py` 一并验证 NF4 反量化余弦相似度。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · ZOMI酱 & 作者武辰",
          location: "PyTorch DP/DDP/FSDP 数据并行原理（14 分钟 · 2.2 万播放）& QLoRA NF4 量化（BV1gALNzDEK8）",
          url: "https://www.bilibili.com/video/BV1JK411S7gL",
          level: "L3",
          format: "video",
          qualityScore: 4.7,
          estimatedMinutes: 28,
          isUserSource: false,
          prerequisite: "了解数据并行梯度同步流程",
          readGuide: "先用 14 分钟理清 PyTorch FSDP 全分片工作流，再花 14 分钟看 `BV1gALNzDEK8`（QLoRA 与 NF4 信息论最优分位点量化），最后回到本站 `lab5_1` 与 `train_fsdp2_grpo_gpu.py` 动手实操。",
          note: "两支精悍单集分别打通 FSDP 与 QLoRA NF4 底层原理。",
        },
        {
          sourceId: "paper-arxiv",
          sourceTitle: "原始论文 · LoRA（Hu et al., 2021）& QLoRA（Dettmers et al., NeurIPS 2023）",
          location: "arXiv:2106.09685（LoRA）& arXiv:2305.14314（QLoRA: NF4 + Double Quant + Paged Optimizers）",
          url: "https://arxiv.org/abs/2305.14314",
          level: "L4",
          format: "paper",
          qualityScore: 4.9,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "已跑通 lab5_1 的 LoRA 合并与 NF4 码本实验",
          readGuide: "只需精读 QLoRA Section 2（4-bit NormalFloat 为什么基于正态分布分位点、Double Quantization 如何把每个参数的缩放因子开销从 0.5 bit 压到 0.127 bit、Paged Optimizers 防 OOM 机制）。",
          note: "单张消费卡/96GB 工作站卡微调 32B–70B 大模型的核心工程论文。",
        },
      ],
    },

    // =========================================================================
    // Lesson 5.3: RL Post-Training Infra (DeepSeek GRPO, HybridEngine & verl)
    // =========================================================================
    {
      id: 'mod5-grpo-rl-infra',
      moduleId: 'mod5',
      number: '5.3',
      title: 'RL 后训练基础设施：DeepSeek GRPO、训推协同 HybridEngine 与 verl 架构',
      subtitle: '传统 PPO 四个模型吃掉 252 GB，且 80% 时间卡在采样——GRPO 与 verl 怎么破局？',
      readingMinutes: 13,
      difficulty: '硬核',
      tags: ['DeepSeek GRPO', 'RLVR', 'verl HybridEngine', 'Weight Resharding', 'Train-Infer Consistency'],
      summary:
        '传统 7B PPO 要把 Actor、Critic、Reference、Reward 四个大模型同时塞进显存（静态 252 GB），而且 70%–85% 的时间耗在慢吞吞的长思维链采样上。本课拆解 DeepSeek GRPO 如何砍掉 Critic 让显存腰斩，以及 `verl` HybridEngine 如何把 vLLM/SGLang 推理引擎与 FSDP2 训练引擎揉在同一批 GPU 上高效协同。',
      oldVsNew: {
        oldTitle: '旧式 RLHF PPO：4 个大模型同驻显存 + 训练框架硬扛自回归采样',
        oldDesc:
          '7B 模型静态显存冲到 252 GB；用训练框架原生 `generate()` 采长思维链，吞吐极低且 Critic 估值在长 CoT 上极不稳定。',
        newTitle: '现代 Reasoning RL：无 Critic GRPO + 规则验证 RLVR + `verl` 训推一体 HybridEngine',
        newDesc:
          '同一 Prompt 采 $G$ 条轨迹做组内归一化算优势，直接砍掉 Critic 和 RM；Rollout 交给 vLLM/SGLang 跑，Update 切回 FSDP2，靠 Sleep Mode 与毫秒级权重重排无缝衔接。',
        whyChanged:
          '长思维链（4K–32K CoT）采样吃掉 RL 单步 70%–85% 的时间，Mod 4 的所有推理优化技术反过来成了决定强化学习迭代成本的第一瓶颈。',
      },
      sections: [
        {
          id: 'ppo-to-grpo-math',
          heading: '从 4 模型 PPO 到无 Critic 的 DeepSeek GRPO',
          paragraphs: [
            '7B 全参 PPO 要同时养 Actor ($112\\text{ GB}$) + Critic ($112\\text{ GB}$) + Reference ($14\\text{ GB}$) + Reward ($14\\text{ GB}$) = **252 GB**。**DeepSeek GRPO** 搭配数学/代码规则验证（RLVR）直接砍掉 Critic 和 Reward Model：对同一道题采样 $G$ 条完整回答，直接用组内奖励的均值和标准差归一化当优势 $\\hat{A}_i$，静态显存立刻腰斩到 126 GB。',
            'KL 惩罚项则采用 **Schulman K3 估计器**直接加进 loss：因为恒有 $u - \\log u - 1 \\ge 0$（当且仅当两分布重合时取 0），任意单条轨迹上的 KL 惩罚都严格非负且方差极低。在单卡 RTX PRO 6000（96GB）上用 LoRA 训 GRPO 时还有一招零拷贝技巧：算 $\\pi_{\\text{ref}}$ 时调 `with model.disable_adapter():` 复用同一份冻结基座，连 14–65 GB 的 Reference 模型都省了。',
          ],
          formula: {
            latex: '\\hat{A}_i = \\frac{r_i - \\text{mean}(\\{r_1, \\dots, r_G\\})}{\\text{std}(\\{r_1, \\dots, r_G\\}) + \\epsilon}, \\qquad \\mathbb{D}_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}}) = \\frac{\\pi_{\\text{ref}}(o_{i,t})}{\\pi_\\theta(o_{i,t})} - \\log \\frac{\\pi_{\\text{ref}}(o_{i,t})}{\\pi_\\theta(o_{i,t})} - 1 \\ge 0',
            caption: 'DeepSeek GRPO 核心方程：组内相对优势取代 Critic，Schulman K3 保证逐 token KL 严格非负。',
          },
          callout: {
            type: 'quant',
            title: '96GB 单卡跑通 32B QLoRA GRPO 的显存账',
            body: '在 `NB 5.2` 的四阶段时序建模中，32B QLoRA GRPO 朴素同驻峰值高达 **87.5 GB**；同时开启 `vLLM Sleep Mode` 与 LoRA `disable_adapter()` 零拷贝 Ref 后，峰值一口气降掉 **46.6 GB** 来到 **40.9 GB**——刚好越过 Colab 40GB 红线，却在单卡 96GB 上留出超过一半余量。',
          },
        },
        {
          id: 'rollout-bottleneck-and-verl',
          heading: '训推协同：为什么 Rollout 吞掉 80% 时间与 verl HybridEngine 架构',
          paragraphs: [
            '真跑起 Reasoning RL 后，FSDP2 算反向更新只占单步 15%–25% 的时间，**自回归生成 $G$ 条长思维链（Rollout）吃掉 70%–85%**。因此现代 RL 框架（如 ByteDance `verl` 和 `OpenRLHF`）都采用 **HybridEngine**：同一批卡在 Rollout 阶段拉起 vLLM/SGLang（吃满 PagedAttention、Prefix Caching 复用同组 $G$ 条轨迹共享 Prompt、FP8 量化），采样完立刻释放 KV Cache 切回 FSDP2/Megatron 做梯度更新。',
            '每次梯度更新完，系统不能走慢速磁盘 Checkpoint 传权重，而是通过 `verl` 的 **3D-HybridEngine** 在同一设备网格上直接用 NVLink/NCCL 子组通信完成「训练并行布局 → 推理并行布局」的原位重排（Weight Resharding），70B 同步压进秒级。',
          ],
          table: {
            headers: ['系统特征', '传统 4 模型 PPO (2023)', '单卡 GRPO + LoRA (RTX PRO 6000)', '集群 `verl` HybridEngine GRPO (2026)'],
            rows: [
              ['常驻模型数量', '4 个（Actor/Critic/Ref/RM）', '1 份冻结基座 + LoRA（`disable_adapter` 当 Ref）', 'Actor + Ref（无 Critic，规则/异步 RM）'],
              ['7B 全参静态显存', '252 GB（单卡严重 OOM）', 'LoRA BF16 仅 ~18–20 GB（余量充沛）', '126 GB（FSDP2 跨多卡轻松分摊）'],
              ['Rollout 采样引擎', '训练框架原生 `generate()`（极慢）', 'Colocated vLLM + Sleep Mode', 'vLLM / SGLang 集群（Paged/Radix/FP8）'],
              ['训推权重同步方式', '慢速磁盘 Checkpoint 中转', '同进程显存直连或 LoRA 增量同步', '3D-HybridEngine NVLink/NCCL 亚秒级原位重排'],
              ['核心系统瓶颈', 'Critic 显存墙 + 极慢采样', '96GB 内 Rollout KV 与训练激活错峰调度', '长尾 CoT 气泡（Straggler）与训推数值一致性'],
            ],
          },
        },
        {
          id: 'verl-hard-problems',
          heading: '大规模 RL Infra 的三个深水坑：切换峰值、长尾气泡与训推一致性',
          paragraphs: [
            '第一是**切换顺序决定生死**：共置卡上若先分配推理 KV 再释放训练优化器，峰值瞬间叠加 OOM；必须严格执行「vLLM `sleep(level=1)` 卸载 KV → 唤醒优化器算 FSDP2 Update → 卸载优化器再流式灌入新权重」。第二是**长尾 CoT 气泡**：一批 512 条轨迹里 511 条在 2K 结束、1 条吐到 32K，同步屏障下全群傻等，前沿方案用解耦异步 RL 池并严控策略滞后步数（Off-Policy Staleness）。',
            '第三是最隐蔽的**训推数值一致性（Train-Inference Consistency）**：FP8 推理核与 BF16 训练核的微小浮点误差会让重要性采样比 $\\rho_t = \\pi_\\theta / \\pi_{\\text{old}}$ 抖动；在 MoE 模型上更致命——微小 logits 差异就能把同一个 token 在 Rollout 时路由进专家 #12、训练反传时路由进专家 #47，直接炸掉梯度。工程解法是 **MoE Routing Replay（R3）**：采样时记下每个 token 的 Top-$k$ 路由索引，训练前向强制回放同一组专家。',
          ],
          callout: {
            type: 'warning',
            title: '把 Mod 1 到 Mod 5 串成一整张图',
            body: '到了 Reasoning RL 时代，训练和推理的边界彻底消失了：单步 80% 耗时靠 Mod 4 推理引擎压榨，20% 更新靠 Mod 3/5 分布式 FSDP2 与显存治理，底下全都站在 Mod 1 Roofline 和 Mod 2 内核的地基上。',
          },
        },
        {
          id: 'grpo-code',
          heading: '25 行 PyTorch 写出 DeepSeek GRPO 损失函数',
          paragraphs: [
            '下面给出组内相对优势、PPO-Clip 与 Schulman K3 非负 KL 的核心实现（完整端到端算术 RL 训练见 `lab5_2_grpo_rl_post_training.py`，本地几秒即可看到平均奖励从 `0.153` 涨到 `0.847`）。',
          ],
          code: {
            lang: 'python',
            filename: 'grpo_loss_core.py',
            caption: 'DeepSeek GRPO 组内相对优势、Clipped Surrogate 与 Schulman K3 非负 KL 核心实现',
            content: `import torch

def compute_grpo_group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """rewards: [num_prompts, group_size G] -> 零均值单位方差的组内相对优势"""
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps)

def grpo_loss(
    new_logps: torch.Tensor,     # [B*G, T] 当前策略 pi_theta 的逐 token log_prob
    old_logps: torch.Tensor,     # [B*G, T] Rollout 策略 pi_old 的逐 token log_prob
    ref_logps: torch.Tensor,     # [B*G, T] 冻结参考策略 pi_ref 的逐 token log_prob
    advantages: torch.Tensor,    # [B*G, 1] 组内广播优势 A_hat_i
    mask: torch.Tensor,          # [B*G, T] 仅对有效生成 completion token 计损
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> torch.Tensor:
    # 1. 重要性采样比 rho_t = pi_theta / pi_old 与 PPO-Clip 代理目标
    ratio = torch.exp(new_logps - old_logps)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    pg_loss = -torch.minimum(surr1, surr2)

    # 2. Schulman K3 无偏低方差非负 KL 估计器: exp(log_ref - log_new) - (log_ref - log_new) - 1 >= 0
    log_ref_over_new = ref_logps - new_logps
    kl_per_tok = torch.exp(log_ref_over_new) - log_ref_over_new - 1.0

    per_tok_loss = pg_loss + kl_beta * kl_per_tok
    return (per_tok_loss * mask).sum() / mask.sum().clamp_min(1.0)`,
          },
        },
      ],
      labs: [
        {
          tier: 'colab',
          runtimeTier: 'colab_ultra',
          title: 'NB 5.1: 从零实现 DeepSeek GRPO 可验证奖励 RL 实战（Colab 一键运行）',
          notebookPath: 'labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          filePath: 'labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
          command: 'labs/.venv/bin/python labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
          goal: '在 Colab L4/A100（或本地 Mac）几秒内跑通完整无 Critic 的 DeepSeek GRPO 强化学习循环：验证组内相对优势、PPO-Clip 与 Schulman K3 非负 KL，并绘制 Reward 攀升与 KL 演化曲线。',
          expectedSignal:
            '7B 显存账本对比 PPO `252 GB` vs GRPO `126 GB`；实时训练曲线呈现平均奖励从 **`0.153 -> 0.847 (+0.694)`** 稳定收敛，14 项 `assert` 全绿。',
          keyHighlights: [
            '手写 GRPO 数学三件套（无 Critic 组内相对优势 + PPO-Clip + 非负 Schulman K3 KL），直观拆解每行梯度流',
            '端到端可验证奖励 RL 实测：35 步内平均奖励从 **`0.153` 飙升至 `0.847`（`+0.694`）**',
            '同本串联真实 `Qwen/Qwen2.5-0.5B` LoRA 无损合并、NF4 量化与 8.11× 重计算全流程',
          ],
          ablationTip:
            '拖动 `#@param GRPO_BETA_KL`（0.0 → 0.1 滑块）并修改 `GRPO_GROUP_SIZE`（4/8/16）与 `GRPO_STEPS`（20/35/50），观察关闭 KL 约束时的策略漂移与小组大小引发的优势方差抖动。',
        },
        {
          tier: 'gpu96',
          runtimeTier: 'rtx_pro_6000',
          title: 'NB 5.2: RTX PRO 6000 (96GB) 32B QLoRA GRPO 与 verl HybridEngine 训推协同',
          notebookPath: 'labs/notebooks/05_2_fsdp2_grpo_verl_rtx6000.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_2_fsdp2_grpo_verl_rtx6000.ipynb',
          filePath: 'labs/05_training_rl/train_fsdp2_grpo_gpu.py',
          command: 'labs/.venv/bin/python labs/05_training_rl/train_fsdp2_grpo_gpu.py --preset cpu_smoke',
          goal: '解剖 32B QLoRA GRPO 在 Rollout ↔ Policy Update 切换瞬间的四阶段显存瀑布图，量化 `vLLM Sleep Mode` 与 `Zero-Copy Ref` 省下 **46.6 GB** 峰值的机理，并生成 SM120 可一键运行的 TRL / `verl` 配方。',
          expectedSignal:
            '四阶段 HybridEngine 显存时序图清晰展示 32B QLoRA GRPO 峰值从朴素 **`87.5 GB`** 压降至优化后 **`40.9 GB`**（立省 **46.6 GB**，仍超 Colab 40GB 红线而完美契合 96GB 单卡），6 项 `assert` 全绿。',
          keyHighlights: [
            '四阶段 HybridEngine 显存时序图定量解释为何 32B QLoRA GRPO 在 Colab 40GB 上直接 OOM（最优仍需 **`40.9 GB`**）',
            '实证 **`vLLM Sleep Mode` + `Zero-Copy Ref` (`disable_adapter()`)** 联合压降峰值 **`46.6 GB`**（`87.5 -> 40.9 GB`）',
            '内置 `HAS_FSDP2=True` 实时验证、可运行 GRPO 更新步与完整的 TRL / ByteDance `verl` SM120 启动命令',
          ],
          ablationTip:
            '在 `#@param` 控制台将 `ENABLE_VLLM_SLEEP=False` 或 `ENABLE_ZERO_COPY_REF=False`，亲眼看 32B QLoRA GRPO 显存峰值瞬间从 40.9 GB 飙破 87.5 GB 逼近 96GB 极限。',
          hardwareNote:
            '为何为 RTX PRO 6000 专属：32B 推理 RL 的 Rollout KV Cache + 策略更新训推共置峰值超过 Colab 40GB 上限；完整复制即用手册另见 `labs/05_training_rl/lab5_3_rtx_pro_6000_training_recipe.md`。',
        },
      ],
      quiz: [
        {
          question:
            'DeepSeek GRPO 相比经典 RLHF PPO 之所以能将 7B 全参静态显存从 252 GB 直接腰斩至 126 GB 并大幅提升长 CoT 稳定性，最根本的算法变革是什么？',
          options: [
            'GRPO 不再更新 Actor 策略模型的任何参数',
            'GRPO 对同一 Prompt 采样一组 $G$ 条轨迹，直接以组内相对归一化奖励估计优势 $\\hat{A}_i$，彻底移除了与 Actor 等大的 Critic 价值模型（配合规则验证进一步省去 Reward Model）',
            'GRPO 把 AdamW 换成了不存任何状态的随机猜数',
            'GRPO 仅计算每条轨迹最后一个 Token 的梯度',
          ],
          answerIndex: 1,
          explanation:
            'PPO 中 Critic 网络自身就需要完整的 $16\\Psi$（7B 下 112 GB）显存且极难拟合长思维链的价值函数；GRPO 用蒙特卡洛组内相对基线替代 Critic，既解放了近半静态显存，又天生契合数学/代码等可验证终局奖励任务。',
        },
        {
          question:
            '为什么在 2025–2026 的 Reasoning RL（如 `verl` + GRPO）系统中，必须采用「vLLM/SGLang 负责 Rollout + FSDP2/Megatron 负责 Update」的 HybridEngine 架构，而不是直接用训练引擎完成全流程？',
          options: [
            '因为 FSDP2 无法计算前向传播',
            '因为长 CoT 自回归采样（Rollout）占据 RL 单步 70%–85% 的端到端墙钟时间；接入具备 PagedAttention、Continuous Batching、Prefix Caching 与 FP8 能力的专用推理引擎，再通过快速权重重排同步，才能成倍压缩整体 RL 训练成本',
            '因为 vLLM 可以直接执行分布式 AdamW 反向传播',
            '因为 GRPO 要求 Rollout 必须在 CPU 上运行',
          ],
          answerIndex: 1,
          explanation:
            'Rollout 是典型的 Memory-Bound 变长自回归推理负载，且同组 $G$ 条轨迹天然共享同一个 Prompt 前缀（Prefix Caching 命中率很高）；只有结合专业推理引擎 + 秒级权重同步，才能打破 RL 后训练的吞吐天花板。',
        },
        {
          question:
            '在 DeepSeek-V3 类大型 MoE 模型上执行 GRPO 训推协同后训练时，为何引入「MoE Routing Replay」机制来缓解训推数值一致性问题？',
          options: [
            '为了把 MoE 模型转换成 Dense 模型',
            '因为推理端（如 FP8）与训练端（如 BF16）的微小浮点误差会导致路由器在两次前向中把同一 Token 派发给不同的专家，进而使重要性采样比 $\\pi_\\theta / \\pi_{\\text{old}}$ 剧烈震荡甚至引发训练崩溃；记录并回放 Rollout 路由索引可确保训推专家严格一致',
            '为了减少 Rollout 生成的 Token 长度',
            '为了跳过 KL 散度正则项计算',
          ],
          answerIndex: 1,
          explanation:
            'MoE 的 Top-$k$ 路由是一个高度非连续的离散阶跃操作，微小的浮点差异一旦跨过路由边界就会导致完全不同的专家子网络被激活，因此 Routing Replay 是大规模 MoE RL 稳定收敛的关键基础设施手段。',
        },
      ],
      sourceAnchors: [
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集精讲 · RethinkFun",
          location: "DeepSeek-GRPO 原理解析（18 分钟 · 4.1 万播放）",
          url: "https://www.bilibili.com/video/BV1enQLYKEA5",
          level: "L1",
          format: "video",
          qualityScore: 4.9,
          estimatedMinutes: 18,
          isUserSource: false,
          prerequisite: "了解 PPO 策略梯度直觉",
          readGuide: "18 分钟看清 GRPO 如何通过「同一 Prompt 采样 G 条轨迹、组内奖励归一化算 Advantage」彻底砍掉与 Actor 等大的 Critic 价值网络，直接省去近一半显存。",
          note: "入门 GRPO 数学与显存优势最清晰高效的中文单集。",
        },
        {
          sourceId: "hands-on-llms-pdf",
          sourceTitle: "图解大模型（本地 PDF · 仅取中文版附录 A）",
          location: "附录 A · 图解 DeepSeek-R1（冷启动、规则验证 RL 与蒸馏流程，PDF 第 370–380 页）",
          url: "/local-pdfs/hands-on-llms.pdf#page=370",
          pdfPage: 370,
          level: "L1",
          format: "pdf",
          qualityScore: 4.7,
          estimatedMinutes: 15,
          isUserSource: true,
          prerequisite: "了解 SFT 与基本奖励反馈概念",
          readGuide: "精读第 370–380 页图 A-6 至图 A-16，零公式看清 DeepSeek-R1-Zero 如何用可自动验证的数学/代码规则奖励替代昂贵人工标注与 Reward Model。",
          note: "中文版译者李博杰特别补充的 R1 图解附录，是全书最值得读的 10 页之一。",
        },
        {
          sourceId: "ai-infra-book",
          sourceTitle: "深入理解 AI Infra（本地 PDF · 你的原资料）",
          location: "第 10.5 节 · 强化学习训练系统（verl 共置显存峰值、异步过期率与 MoE 路由重放，PDF 第 443–450 页）",
          url: "/local-pdfs/AI-Infra-Book.pdf#page=443",
          pdfPage: 443,
          level: "L2",
          format: "pdf",
          qualityScore: 5,
          estimatedMinutes: 40,
          isUserSource: true,
          prerequisite: "已理解 GRPO 算法与 vLLM/FSDP2 基本分工",
          readGuide: "整节逐字精读（2026 最前沿 RL Infra 量化分析！）：重点看 p.445 共置卡先释训练状态再分配 KV 把峰值从 83.3 GiB 压到 59.3 GiB、p.448 异步过期率阈值 q > 44/60，以及 p.449 训推 logprob 漂移与 MoE Routing Replay（R3）。",
          note: "几乎是当前公开中文教材中唯一把 RL 训练系统工程问题算到字节与毫秒级的一章。",
        },
        {
          sourceId: "vllm-sglang-tech-blogs",
          sourceTitle: "vLLM & FlashInfer 训推一致性与 Sleep Mode 官方博客（2025–2026）",
          location: "Zero-Reload Model Switching with vLLM Sleep Mode & Bitwise Consistent Train-Inference",
          url: "https://blog.vllm.ai/blog/2025-10-26-sleep-mode",
          level: "L2",
          format: "article",
          qualityScore: 5,
          estimatedMinutes: 25,
          isUserSource: false,
          prerequisite: "理解 RL 训练需在同一组 GPU 上交替运行 Rollout 推理与策略训练",
          readGuide: "先读 Sleep Mode 如何把推理引擎 KV 池和权重零重载卸载/唤醒以实现共置不 OOM，再读 `blog.vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference` 与 `flashinfer.ai/2026/11/17/rl-ready-kernels.html` 了解为何批量归约次序差异会导致 RL 崩溃。",
          note: "直击 2025–2026 RL 后训练基础设施最棘手的两大生产难题：显存切换与训推一致性。",
        },
        {
          sourceId: "verl-and-torchtitan",
          sourceTitle: "verl 官方 GRPO 实战配方 & Hugging-Infra GRPO Loss",
          location: "verl-project/verl · examples/grpo_trainer/ & hugging-infra 18_GRPO_Loss_Tutorial.ipynb",
          url: "https://github.com/verl-project/verl/tree/main/examples/grpo_trainer",
          level: "L3",
          format: "code",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: "已跑通本站 lab5_2_grpo_rl_post_training.py",
          readGuide: "先看 `hugging-infra/blob/main/02_PyTorch_Algorithms/18_GRPO_Loss_Tutorial.ipynb` 核对 Schulman K3 非负 KL 散度与 Clip Loss，再读 `verl` `examples/grpo_trainer/` 生产级启动脚本中的 Rollout TP 与 FSDP2 参数切分配置。",
          note: "连接玩具级 GRPO 闭环到真实多卡生产级 RL 集群的直接桥梁。",
        },
        {
          sourceId: "video-bilibili",
          sourceTitle: "Bilibili 单集实战 · 偷星九月333 & 五道口纳什",
          location: "教你如何使用 verl 框架进行强化学习（17 分钟 · 3.7 万播放，附算法对比 BV1d4Yvz4EXA）",
          url: "https://www.bilibili.com/video/BV14PuRzrEoE",
          level: "L3",
          format: "video",
          qualityScore: 4.8,
          estimatedMinutes: 17,
          isUserSource: false,
          prerequisite: "已理解 GRPO 流程",
          readGuide: "跟着视频走通 verl 的数据格式、自定义 Reward Function、关键超参与 FSDP+vLLM 显存分配参数，再对照 `labs/05_training_rl/lab5_3_rtx_pro_6000_training_recipe.md` 上卡运行。",
          note: "上手 verl 工业 RL 框架最接地气的中文实操单集。",
        },
        {
          sourceId: "paper-arxiv",
          sourceTitle: "原始论文 · HybridFlow / verl（EuroSys 2025）& DeepSeek-R1（2025-01）",
          location: "arXiv:2409.19256（HybridFlow/verl 架构）& arXiv:2501.12948（DeepSeek-R1）",
          url: "https://arxiv.org/abs/2409.19256",
          level: "L4",
          format: "paper",
          qualityScore: 5,
          estimatedMinutes: 35,
          isUserSource: false,
          prerequisite: "已理解为何 RL 系统 70–80% 耗时在 Rollout 生成阶段以及权重重分片通信开销",
          readGuide: "精读 HybridFlow（arXiv:2409.19256）的 Section 3（Single-Controller + Multi-Controller 混合编程模型）与 Section 4（3D-HybridEngine 如何消除训练态到推理态切换的冗余显存与通信）；DeepSeek-R1（arXiv:2501.12948）跳读 Section 2.2 的 GRPO 目标函数与冷启动多阶段训练即可。",
          note: "2025–2026 推理大模型强化学习基础设施（RL Infra）最具代表性的系统架构论文。",
        },
      ],
    },
  ],
};

export default MOD5;
