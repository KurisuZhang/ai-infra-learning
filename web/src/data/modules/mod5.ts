import type { ModuleDef } from '../../types/curriculum';

export const MOD5: ModuleDef = {
  id: 'mod5',
  number: '05',
  title: '现代训练系统与后训练 / RL Infra',
  subtitle: '混合精度 16Ψ 显存与重计算 · LoRA/QLoRA 与 FSDP2 · DeepSeek GRPO 与 verl 训推协同',
  estimatedHours: 7,
  accent: 'violet',
  description:
    '打通 2025–2026 大模型预训练、参数高效微调与最炙手可热的强化学习后训练（Reasoning RL）系统全栈：精确拆解训练显存峰值、掌握 LoRA/QLoRA 与 PyTorch FSDP2 容错工程，并深度剖析 DeepSeek GRPO 与 `verl` 训推一体 HybridEngine 架构。',
  lessons: [
    // =========================================================================
    // Lesson 5.1: Mixed-Precision 16Ψ Ledger, Checkpointing & Overlap
    // =========================================================================
    {
      id: 'mod5-training-memory-overlap',
      moduleId: 'mod5',
      number: '5.1',
      title: '混合精度训练显存账本、Activation Checkpointing 与通信计算重叠',
      subtitle: '拆解 $16\\Psi$ 静态账本与动态激活爆炸，掌握选择性重计算与隐藏显存峰值杀手',
      readingMinutes: 17,
      difficulty: '进阶',
      tags: ['16Ψ Mixed Precision', 'Activation Checkpointing', 'Selective Recomp', 'Fused Cross-Entropy', 'Comm Overlap'],
      summary:
        '为什么一个权重仅 14 GB 的 7B 模型，全参数训练时放到 96GB RTX PRO 6000 上依然会瞬间 OOM？本课精确拆解混合精度训练的静态显存（$16\\Psi$）与动态激活显存两本账，深入对比 Full vs Selective Activation Checkpointing，并揭示大词表 Cross-Entropy 峰值与通信计算重叠的工程真相。',
      oldVsNew: {
        oldTitle: '经典 DL 直觉：以为训练显存只是「模型权重 × 2」，OOM 了就盲目缩小 Batch Size',
        oldDesc:
          '忽视 FP32 Master Weights、AdamW 一二阶矩状态以及长序列激活的恐怖体量，一旦爆显存只会暴力开启 Full Checkpointing 或把微批次缩到 1 导致 GPU 算力空转。',
        newTitle: '2025–2026 现代训练系统：精确静态/动态双账本 + Selective Checkpointing + Fused Cross-Entropy + 异步重叠',
        newDesc:
          '只重算显存大/算力轻的非线性层（Selective Recomp），用分块融合交叉熵消灭词表 logits 尖峰，并以 FSDP2 Prefetch / FP8 训练把显存效率与 MFU 同时推向极限。',
        whyChanged:
          '2025–2026 大模型词表普遍扩至 128K–152K、训练上下文拉长至 32K–128K，激活显存与瞬时 logits 尖峰常常超过模型权重本身数倍，必须按生命周期做字节级显存编排。',
      },
      sections: [
        {
          id: 'mixed-precision-16psi',
          heading: '混合精度训练静态显存 16Ψ 的第一性推导',
          paragraphs: [
            '许多初学者疑惑：既然现代 GPU（A100/H100/RTX PRO 6000）全线采用 **BF16** 执行前反向矩阵乘法，为什么训练显存不是 $2\\Psi$（权重）+ $2\\Psi$（梯度）= $4\\Psi$，而是暴涨 4 倍的 **$16\\Psi$**？',
            '根本原因在于 **BF16 的数值精度（仅 7 位尾数，相对分辨率约 $2^{-7} \\approx 0.0078$）无法承接微小的梯度更新**！设权重 $w = 1.0$、学习率 $\\eta = 10^{-4}$、梯度 $g = 0.5$，单步更新量 $\\eta g = 5 \\times 10^{-5}$ 直接加到 BF16 权重上时，由于小于最低有效位一半会被直接舍入归零（**Swamping 现象**），模型彻底停止学习！',
            '因此工业界标准混合精度训练（Mixed Precision Training）必须为每个参数维护四份状态：1) **BF16 前反向计算权重**：$2\\Psi$；2) **BF16 梯度**（若采用 FP32 梯度累加缓冲则占 $4\\Psi$，合计 $18\\Psi$）：$2\\Psi$；3) **FP32 Master Weights（主权重副本，专司精准累加更新）**：$4\\Psi$；4) **AdamW 优化器状态**（FP32 一阶动量 $m$ 与二阶方差 $v$）：$4\\Psi + 4\\Psi = 8\\Psi$。合计每 10 亿参数需要 **16 GB** 静态显存——这直接解释了为什么 7B 模型全参 BF16 训练光静态显存就需要 **112 GB**，在单卡 96GB 上必然 OOM！',
          ],
          formula: {
            latex: 'M_{\\text{static}} = \\underbrace{2\\Psi}_{\\text{BF16 权重}} + \\underbrace{2\\Psi}_{\\text{BF16 梯度}} + \\underbrace{4\\Psi}_{\\text{FP32 主权重}} + \\underbrace{8\\Psi}_{\\text{AdamW }(m,v)} = 16\\Psi \\text{ Bytes}',
            caption: '标准 BF16 + FP32 AdamW 混合精度静态显存公式（若使用 8-bit AdamW 可将优化器 $8\\Psi$ 压缩至 $2\\Psi$，总计降至 $10\\Psi$）。',
          },
          callout: {
            type: 'quant',
            title: '2025–2026 前沿压缩：FP8 混合精度训练与低比特优化器',
            body: '在 Hopper/Blackwell 集群（如 DeepSeek-V3 与 PyTorch TorchTitan）中，线性层前反向进一步下沉至 **FP8 GEMM**（算力相对 BF16 翻倍）配细粒度块缩放；单机或显存受限场景则广泛采用 **8-bit Paged AdamW** 或 **BF16 Stochastic Rounding（随机舍入）** 来大幅削减优化器与主权重占用的 $12\\Psi$ 巨额静态空间。',
          },
        },
        {
          id: 'activation-checkpointing',
          heading: '动态激活显存与 Full vs Selective Activation Checkpointing',
          paragraphs: [
            '静态显存只与参数量有关，而**动态激活显存（Activation Memory）**随微批大小 $b$、序列长度 $s$、层数 $L$ 同步暴涨。反向传播链式法则要求计算线性层权重梯度 $\\nabla_W = X^\\top \\nabla_Y$ 与非线性导数时，必须读取前向留存的输入激活 $X$。在开启 FlashAttention 与 Sequence Parallelism 后，单层 Transformer 仍需保存约 $s \\cdot b \\cdot h \\cdot (34 / TP)$ 字节激活（不含 Attention 内部 $O(s^2)$ 矩阵）——对于 80 层 70B 模型在 $s=8192$ 下，单卡激活显存动辄突破 60–100 GB！',
            '**Activation Checkpointing（梯度检查点 / 重计算）** 用「算力换显存」破局：',
            '- **Full Checkpointing（整层重算）**：前向时每层 Transformer Block 只保存**进入该层的 1 份输入张量**，丢弃层内全部中间激活；反向传播到达该层时再临时重跑一遍前向恢复激活。代价是多付出约 **33%** 的总计算量（总训练 FLOPs 从 $6N$ 变为 $8N$），却能把激活显存压低一个数量级！在 `lab5_1_lora_qlora_and_ckpt.py` 实测中，8 层网络开启检查点后，保存的激活显存从 **18.25 MB 骤降至 2.25 MB（节省 8.11×）**，前向调用次数翻倍（8 → 16），而反向梯度误差严格为 **`0.00e+00`**！',
            '- **Selective Activation Checkpointing（选择性重计算，现代标配）**：仔细审查每层算子的「显存占用 / 计算耗时比」你会发现巨大失衡——**RMSNorm、Dropout、SwiGLU 激活与 Softmax 占用了 70% 以上的激活显存，但计算量不到整层的 10%**；而真正吃算力的投影 GEMM 激活占比反而很小！因此现代框架（Megatron-Core / TorchTitan）只对高显存/低算力的轻算子重计算、保留昂贵 GEMM 输出，用 **< 10% 的额外算力换取 > 70% 的激活显存削减**，是极致的帕累托最优解！',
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
          heading: '隐形 OOM 杀手（大词表 Logits 尖峰）与通信-计算重叠工程',
          paragraphs: [
            '许多工程师按公式算下来静态+激活总共才 75 GB，放到 96GB 显卡上却依然在第一步反向前瞬间 OOM——罪魁祸首往往藏在两个被经典公式忽略的**瞬时生命周期峰值**里：',
            '1) **大词表 Cross-Entropy Logits 尖峰**：Llama-3 词表 $V=128{,}256$、Qwen2.5/Qwen3 词表高达 $V=152{,}064$！在 $B \\cdot S = 8192$ 时，如果按传统 PyTorch 写法先算出完整的 FP32 logits 张量 `[8192, 152064]` 再丢进 `F.cross_entropy`，单这一个中间张量就瞬间吃掉 **$8192 \\times 152064 \\times 4\\text{ B} \\approx 4.98\\text{ GB}$**（反向求导时再叠加一份梯度瞬间冲破 **10 GB**！）。现代训练引擎（Liger-Kernel / Cut Cross-Entropy / TorchTitan）将 LM Head 投影与在线 Softmax 交叉熵按 Token 分块融合，**全程不物化完整 logits 矩阵**，立省 10+ GB 峰值显存！',
            '2) **通信-计算重叠（Compute-Comm Overlap）与内存碎片**：在 DDP 中，若等整张反向图全部算完再对所有梯度做一次巨大 AllReduce，GPU 算力会大段闲置；**Gradient Bucketing（梯度分桶）** 将反向最先算出的顶层梯度攒满 25MB 桶就立刻通过独立 CUDA Stream 发起异步 AllReduce，与底层反向计算并行重叠！同理，FSDP2 在前向算第 $l$ 层时异步 **Prefetch AllGather** 第 $l+1$ 层权重、在反向同步 **ReduceScatter** 上一层梯度，并必须严格控制 Prefetch 深度（通常为 1 层），否则提前预取多层未释放权重会反过来引发显存生命周期尖峰！',
          ],
          callout: {
            type: 'warning',
            title: '显存监控排错第一铁律：看 PyTorch Memory Snapshot，不要瞎猜！',
            body: '遇到非预期 OOM 时，调用 `torch.cuda.memory._record_memory_history()` 导出内存生命周期火焰图（可在 `pytorch.org/memory_viz` 交互查看）。你会一眼分辨出究竟是「稳态激活过高」、「词表 logits 尖峰」、「FSDP 预取堆积」还是「CUDA Caching Allocator 碎片化」。',
          },
        },
        {
          id: 'ckpt-verify-code',
          heading: '用 saved_tensors_hooks 精确审计重计算显存节省',
          paragraphs: [
            '不必盲信理论估算——PyTorch 原生提供了 `torch.autograd.graph.saved_tensors_hooks`，可以逐字节截获并统计反向传播真正留存的所有激活张量大小。以下代码摘自 `lab5_1_lora_qlora_and_ckpt.py`，实测验证 8.11× 激活节省与零梯度误差：',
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
          '将目标显卡设为 RTX PRO 6000 96GB，先选择 32B 模型查看 Full SFT 如何 OOM，再依次开启 Selective/Full Checkpointing、切换 LoRA 与 QLoRA，观察静态权重、优化器、激活与余量的实时变化！',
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
            '实测 Activation Checkpointing 将保存的中间激活从 `18.25 MB` 压低至 `2.25 MB`（**8.11× 节省**），且反向梯度与标准反传误差严格为 **`0.00e+00`**，14 项 `assert` 全绿！',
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
            '重计算的本质是用多余的 FLOPs 换稀缺的 VRAM；避开算力最贵的矩阵乘法投影、专挑「显存肥、算力瘦」的逐元素与注意力激活重算，能够将单位算力换回的显存收益最大化。',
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
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 10 章 · 混合精度显存生命周期峰值与通信重叠',
          note: '系统剖析稳态显存与瞬时生命周期尖峰差异，覆盖大词表与异步重叠账本。',
        },
        {
          sourceId: 'hf-ultrascale-playbook',
          sourceTitle: 'The Ultra-Scale Playbook (Hugging Face)',
          location: 'Memory Optimization: Selective Recomputation & Overlap Profiling',
          note: '给出真实集群下 Selective vs Full Checkpointing 的 MFU 与显存实测曲线。',
          url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
        },
        {
          sourceId: 'stanford-cs336',
          sourceTitle: 'Stanford CS336: Language Modeling from Scratch',
          location: 'Assignment 2 (`assignment2-systems`) · Memory Profiling & DDP Overlap',
          note: '要求学生亲手使用 PyTorch Memory Profiler 抓显存峰值并手写 Gradient Bucketing 重叠。',
          url: 'https://cs336.stanford.edu/',
        },
        {
          sourceId: 'aispe',
          sourceTitle: 'AI Systems Performance Engineering',
          location: 'Ch 13 · PyTorch Profiling, Memory Snapshots & Overlap Tuning',
          note: '实战指导如何读懂 CUDA Memory Timeline 与 Nsight Trace 排查隐形 OOM。',
          url: 'https://aispe.notlate.cn/',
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
      subtitle: '单卡 RTX PRO 6000 96GB 微调 32B/70B 的数学底座，与 PyTorch FSDP2 + 异步容错演进',
      readingMinutes: 17,
      difficulty: '进阶',
      tags: ['LoRA Zero-Init', 'QLoRA NF4', 'PyTorch FSDP2', 'DTensor', 'Async Checkpointing'],
      summary:
        '如何把需要 1.1 TB 静态显存的 70B 大模型塞进个人单卡 **RTX PRO 6000 (96GB)** 完成高质量微调？当扩展到多卡乃至千卡训练时，为什么 2025–2026 工业界全面抛弃旧版 FSDP1 拥抱基于 `DTensor` 的 **PyTorch FSDP2 (`fully_shard`)** 与 **异步分布式 Checkpoint**？本课给出从公式到实战配方的完整答案。',
      oldVsNew: {
        oldTitle: '旧式微调与训练框架：全参微调 + 旧版 FSDP1 (`FlatParameter`) + 同步阻塞落盘',
        oldDesc:
          '微调 70B 动辄需要 2 机 16 卡；FSDP1 强行把参数拍平成一维 `FlatParameter`，与 `torch.compile`、Float8 缩放及 LoRA 冻结参数冲突频发；存一次 Checkpoint 停机数分钟。',
        newTitle: '2025–2026 现代工程标准：LoRA/QLoRA (NF4 双量化) + FSDP2 (`DTensor` 逐参数切分) + 异步 DCP 落盘',
        newDesc:
          'QLoRA 将 70B 冻结基座压缩至 ~38 GB，单卡 96GB 轻松完成微调且推理零延迟合并；FSDP2 原生无缝组合 `torch.compile` + Float8 + TP；异步主机内存快照让存盘停机时间降至秒级。',
        whyChanged:
          '单卡显存跃升至 96GB 与千卡集群故障常态化并存，现代训练基础设施同时追求「单卡极致性价比微调」与「多卡原生可组合高可用扩展」。',
      },
      sections: [
        {
          id: 'lora-qlora-math',
          heading: 'LoRA 无损合并与 QLoRA (NF4 双量化) 的显存账本',
          paragraphs: [
            '**LoRA（Low-Rank Adaptation）** 基于「微调过程中的权重增量 $\\Delta W$ 具有极低内在秩（Intrinsic Rank）」的洞察，冻结庞大的预训练基座权重 $W_0 \\in \\mathbb{R}^{d_{\\text{out}} \\times d_{\\text{in}}}$，仅在其旁路注入一对极瘦的低秩可训练矩阵 $A \\in \\mathbb{R}^{r \\times d_{\\text{in}}}$ 与 $B \\in \\mathbb{R}^{d_{\\text{out}} \\times r}$（通常 $r \\in [8, 64] \\ll d$）：',
            '- **零初始化不变性**：初始化时 $A \\sim \\mathcal{N}(0, \\sigma^2)$、**$B = \\mathbf{0}$**，确保训练第 0 步时 $\\Delta W = \\frac{\\alpha}{r} B A \\equiv \\mathbf{0}$，模型输出与原预训练基座严格一致，绝不破坏初始先验！',
            '- **显存剧减与零推理开销合并**：由于基座权重冻结无需保存梯度、FP32 主权重与 AdamW 动量（省去整整 $14\\Psi$！），静态显存骤降至 $2\\Psi + 16\\Psi_{\\text{LoRA}}$；训练完成后可直接把低秩旁路永久加回基座 $W_{\\text{merged}} = W_0 + \\frac{\\alpha}{r} B A$，部署推理时**零额外参数、零额外延迟**（`lab5_1` 实测可训练参数仅 3.03%，合并前后数值误差 $3.22 \\times 10^{-6}$）！',
            '- **QLoRA（4-bit NF4 + Double Quantization + Paged Optimizers）**：LoRA 的静态显存瓶颈只剩下 $2\\Psi$ 的 BF16 冻结基座（70B 仍需 ~141 GB）。QLoRA 利用神经网络权重近似服从零均值正态分布的特性，设计了信息论最优的分位数量化码本 **NormalFloat4（NF4）**（在 0 附近分配更密刻度、尾部更疏），并对每 64 个权重产生的 FP32 缩放因子再执行一次 FP8 **二次量化（Double Quantization）**，将冻结基座压低至每参数 **~0.55 Bytes**（`lab5_1` 实测重建余弦相似度达 **0.9959**，体积缩小 **6.74×**），配合反向时动态反量化回 BF16 计算——至此 **70B 模型静态总显存仅 ~44 GB，单卡 RTX PRO 6000 (96GB) 游刃有余！**',
          ],
          formula: {
            latex: 'h = W_0 x + \\frac{\\alpha}{r} B A x \\xrightarrow{\\text{推理期无损合并}} \\left(W_0 + \\frac{\\alpha}{r} B A\\right) x, \\qquad M_{\\text{QLoRA}} \\approx 0.55\\,\\Psi + 16\\,\\Psi_{\\text{LoRA}}',
            caption: 'LoRA 低秩旁路无损合并公式与 QLoRA 静态显存账本：把 70B 全参 1.1 TB 显存压至 ~44 GB。',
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
            '许多 2023–2024 年的教程仍停留在 `FullyShardedDataParallel`（简称 FSDP1）或旧版 DeepSpeed 配置文件上，但在 2025–2026 的 PyTorch 生态（代表标杆：**TorchTitan** 与 **`verl`**）中，**FSDP2 (`torch.distributed.fsdp.fully_shard`)** 已全面接棒成为现代分布式训练的默认标准。',
            '二者的根本架构分水岭在于底层张量表示：旧版 FSDP1 把整个模块里的所有参数拼接揉成一块巨大的 1D 扁平缓冲 `FlatParameter` 再切分——这一设计看似省事，却引发了一连串工程噩梦：无法自然表达「部分参数冻结 + 部分参数可训练」（如 LoRA）、难以与 `torch.compile` 追踪交互、无法灵活实现 `torchao` Float8 按参数粒度的动态缩放，且与 Tensor Parallelism 组合 2D 并行时极度笨重！',
            '**FSDP2** 彻底废除了 `FlatParameter`，转而基于 PyTorch 原生 **`DTensor`（Distributed Tensor）** 实施 **Per-Parameter Sharding（逐参数沿第 0 维切分）**。每个模型参数在切分后依然保持自己独立的逻辑形状与名称，带来了三大革命性收益：1) **原生无痛组合 2D/3D 并行**：直接在 `DeviceMesh` 上叠加 TP + FSDP2 + CP；2) **零阻抗拥抱 `torch.compile` 与 Float8 All-Gather**：在通信前将权重转为 FP8 再执行 AllGather，直接把 FSDP 通信量再砍一半！3) **无通信分布式权重操作**：保存/加载分片权重与访问单个参数梯度（如梯度裁剪、LoRA 冻结）变得干净直观。',
          ],
          callout: {
            type: 'insight',
            title: '避坑指南：FSDP2 混合精度配置与 fully_shard 调用顺序',
            body: '使用 FSDP2 时，务必**先逐层对每个 Transformer Block 调用 `fully_shard(block, mp_policy=...)`，最后再对顶层 `model` 调用 `fully_shard(model)`**！如果只包裹顶层 `model`，FSDP2 将把整张网络当成单个通信单元一次性 AllGather 全部权重，彻底丧失按层分片释放激活的显存优势！',
          },
        },
        {
          id: 'fault-tolerant-async-ckpt',
          heading: '大规模集群容错数学与异步分布式 Checkpoint（Async DCP）',
          paragraphs: [
            '在单卡上训练一晚上极少遇到硬件故障，但当你在 1024 张或 8192 张 GPU 上连续预训练数周时，单卡年故障率叠加后，整个集群的**平均无故障时间（MTBF, $M$）**往往会骤缩至**数小时甚至几十分钟**！一旦某一张卡发生 HBM ECC 不可纠正错误或光模块掉线，整个训练作业就会中断并回滚到上一次保存的 Checkpoint。',
            '存盘太频繁会白白消耗大量训练时间，存盘太稀疏则故障回滚丢弃巨额算力——经典的 **Young/Daly 最优 Checkpoint 周期公式** 给出了精确的数学平衡点：$T_{\\text{opt}} \\approx \\sqrt{2 \\cdot C \\cdot M}$，其中 $C$ 为单次存盘阻塞训练的耗时，$M$ 为集群 MTBF。',
            '现代训练系统打破这一权衡的终极武器是 **PyTorch Distributed Checkpoint (DCP) + 异步主机内存快照（Async Checkpointing）**：过去同步存盘要把数 TB 状态阻塞写入远端并行文件系统（$C$ 长达数分钟）；而异步 DCP 利用高速 PCIe 带宽，仅用 **1–5 秒**就把每张 GPU 上的 FSDP2 分片张量 D2H 拷贝至 CPU Pinned RAM（阻塞时间 $C$ 骤降 50 倍！），随后 GPU 立刻恢复训练，由后台线程异步将主机内存快照刷入远端存储！这一改动直接将千卡集群有效训练时间占比（Goodput）从 <85% 拉升至 **97%+**。',
          ],
          formula: {
            latex: 'T_{\\text{opt}} \\approx \\sqrt{2 \\cdot C \\cdot M}, \\qquad \\text{Goodput}_{\\text{ckpt}} \\approx 1 - \\sqrt{\\frac{2C}{M}}',
            caption: 'Young/Daly 容错最优存盘周期公式：通过异步 D2H 快照把阻塞时间 $C$ 从分钟级压至秒级，是千卡高 Goodput 的关键。',
          },
        },
        {
          id: 'lora-fsdp2-code',
          heading: '实战代码：LoRA 无损合并与 PyTorch FSDP2 (fully_shard) 最小脚手架',
          paragraphs: [
            '以下代码展示了工业标准的 LoRA 零初始化/无损合并接口，以及 PyTorch 2.5+ 原生 FSDP2 的现代配置范式（完整脚本见 `lab5_1_lora_qlora_and_ckpt.py` 与 `train_fsdp2_grpo_gpu.py`）：',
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
            '真实 `Qwen2.5` 权重上 LoRA 第 0 步误差 `0.00e+00`、合并误差 `3.81e-05`；QLoRA NF4 重建余弦相似度 **`0.995341`** 且相对 FP32 压缩 **`7.53×`**，14 项 `assert` 全绿！',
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
            '实时校验 `HAS_FSDP2=True` 并运行 FSDP2/GRPO 步，4 联显存规划图精准标出 Colab 40GB OOM 红线与 RTX PRO 6000 96GB 安全甜点，6 项 `assert` 全绿！',
          keyHighlights: [
            '实证 PyTorch 2.x 原生 FSDP2 (`fully_shard` + `DTensor`) 逐层分片接口与混合精度策略',
            '覆盖 `7.6B` → `70.6B` 在 `QLoRA_NF4` / `LoRA_BF16` / `Full_BF16_FSDP2` 下的精确单卡/多卡容量预算',
            '直连 `lab5_3_rtx_pro_6000_training_recipe.md` 中的 SM120 CUDA 12.8+ 复制即跑配方',
          ],
          ablationTip:
            '在 `#@param` 中切换 `TRAIN_METHOD`（`QLoRA_NF4`/`LoRA_BF16`/`Full_BF16_FSDP2`）、`MODEL_SIZE_B`（7.6 → 70.6）与 `NUM_GPUS`（1/2/4），定位单卡 96GB 与双卡 FSDP2 的真实扩容拐点！',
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
            '注意为什么不能把 $A$ 和 $B$ **同时**初始化为零：如果二者全零，反向梯度 $\\nabla_A \\propto B^\\top$ 和 $\\nabla_B \\propto A^\\top$ 全为零会陷入对称死锁；仅将 $B$ 置零、$A$ 随机初始化，既保证初值 $\\Delta W = 0$，又保证第一步 $\\nabla_B \\ne 0$ 正常启动梯度流！',
        },
        {
          question:
            'PyTorch FSDP2 (`fully_shard`) 相比旧版 FSDP1 (`FlatParameter`) 最大的底层架构变革是什么？',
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
          question:
            '在千卡大模型预训练中，PyTorch 异步分布式 Checkpoint（Async DCP）是如何大幅拉升集群有效训练时间（Goodput）的？',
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
          sourceId: 'verl-and-torchtitan',
          sourceTitle: 'PyTorch TorchTitan (FSDP2 + Float8 + Async DCP)',
          location: '`pytorch/torchtitan` · FSDP2 Per-Parameter Sharding & Distributed Checkpointing',
          note: 'PyTorch 官方标杆仓库，展示 FSDP2、torch.compile、Float8 与异步 DCP 的最佳工程实践。',
          url: 'https://github.com/pytorch/torchtitan',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 10 章 · 容错 Checkpoint 数学模型与微调显存账本',
          note: '严谨推导了集群 MTBF 与异步存盘对大规模预训练 Goodput 的定量影响。',
        },
        {
          sourceId: 'hf-ultrascale-playbook',
          sourceTitle: 'The Ultra-Scale Playbook (Hugging Face)',
          location: 'FSDP / ZeRO-3 & Cluster Fault Tolerance',
          note: '从集群运维与框架演进视角总结大规模训练的容错与恢复机制。',
          url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
        },
        {
          sourceId: 'hugging-infra',
          sourceTitle: 'Hugging-Infra 模型之下（Datawhale）',
          location: 'Part 02 · LoRA / QLoRA 手写微调与显存验证实验',
          note: '提供清晰的 PyTorch LoRA/QLoRA 算法级代码复现与单元测试。',
          url: 'https://github.com/datawhalechina/hugging-infra',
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
      subtitle: '为什么 Reasoning RL 演变成了「推理引擎 + 训练引擎」的终极系统协同战',
      readingMinutes: 18,
      difficulty: '硬核',
      tags: ['DeepSeek GRPO', 'RLVR', 'verl HybridEngine', 'Weight Resharding', 'Train-Infer Consistency'],
      summary:
        'DeepSeek-R1 引爆的推理强化学习（Reasoning RL / RLVR）彻底改写了 2025–2026 的后训练基础设施版图。本课从显存与时间账本剖析 GRPO 为何砍掉 Critic 模型、为何推理 Rollout 取代训练反客为主成为 70%–85% 的第一瓶颈，并深度拆解 `verl` HybridFlow 架构中的显存共置、极速权重同步与训推数值一致性难题。',
      oldVsNew: {
        oldTitle: '2023–2024 传统 RLHF PPO：4 个大模型同驻显存 + 慢速训练框架串行采样',
        oldDesc:
          '同时加载 Actor、Critic、Reference 与 Reward Model 四份权重（7B 模型静态显存高达 252 GB）；且直接用训练框架做自回归采样，长思维链生成慢如蜗牛。',
        newTitle: '2025–2026 现代 Reasoning RL Infra：无 Critic 的 GRPO + 规则验证 RLVR + `verl` 训推一体 HybridEngine',
        newDesc:
          'GRPO 用组内相对奖励取代与 Actor 等大的 Critic，规则验证取代 Reward Model，静态显存直接腰斩；Rollout 阶段交由 vLLM/SGLang 极速采样，Update 阶段原位切换至 FSDP2/Megatron！',
        whyChanged:
          '长思维链（4K–32K CoT）采样占据 RL 单步 70%–85% 的墙钟时间——推理优化（Mod 4 全部技术！）反过来成为了决定大模型强化学习迭代速度的生命线！',
      },
      sections: [
        {
          id: 'ppo-to-grpo-math',
          heading: '从 4 模型 PPO 到无 Critic 的 DeepSeek GRPO：显存腰斩与非负 KL',
          paragraphs: [
            '在经典 RLHF **PPO** 架构中，你必须同时把四个等体量大模型塞进显存：**Actor（策略模型，$16\\Psi$）** + **Critic（价值估计模型，独立反向更新，$16\\Psi$）** + **Reference（防偏移参考模型，冻结推理 $2\\Psi$）** + **Reward Model（打分模型，冻结推理 $2\\Psi$）**。以 7B 全参 BF16 为例，光静态显存就高达 **$112 + 112 + 14 + 14 = 252\\text{ GB}$**——直接把单卡 96GB 和双卡 80GB 统统撑爆！而且在长达数千 Token 的数学/代码推理链（CoT）上，让 Critic 精准预测每个中间 Token 的长期价值几乎是极不稳定的难题。',
            '**DeepSeek GRPO（Group Relative Policy Optimization）** 配合物理可验证奖励（**RLVR**，即数学答案比对或代码单元测试沙箱，无需神经网络 Reward Model）完成了一次极其凌厉的系统减法：对同一个 Prompt $q$，用旧策略 $\\pi_{\\theta_{\\text{old}}}$ 采样一组 $G$ 条完整输出轨迹 $\\{o_1, \\dots, o_G\\}$（如 $G=8$ 或 $16$），获得对应标量奖励 $\\{r_1, \\dots, r_G\\}$，直接用**组内均值与标准差归一化**作为每条轨迹的相对优势 $\\hat{A}_i$——**彻底消灭了占 112 GB 显存的 Critic 网络与 14 GB 的 Reward Model！**',
            '在损失函数设计上，GRPO 沿用 PPO-Clip 防止单步策略步幅过大，并摒弃把 KL 揉进奖励项的旧做法，而是采用 **Schulman K3 无偏低方差非负 KL 估计器**直接作为损失正则项：由于恒有不等式 $u - \\log u - 1 \\ge 0$（仅在 $u=1$ 即两分布完全重合时取 0），确保了任意单条轨迹上的 KL 惩罚严格非负且方差极低！',
          ],
          formula: {
            latex: '\\hat{A}_i = \\frac{r_i - \\text{mean}(\\{r_1, \\dots, r_G\\})}{\\text{std}(\\{r_1, \\dots, r_G\\}) + \\epsilon}, \\qquad \\mathbb{D}_{\\text{KL}}(\\pi_\\theta \\parallel \\pi_{\\text{ref}}) = \\frac{\\pi_{\\text{ref}}(o_{i,t})}{\\pi_\\theta(o_{i,t})} - \\log \\frac{\\pi_{\\text{ref}}(o_{i,t})}{\\pi_\\theta(o_{i,t})} - 1 \\ge 0',
            caption: 'DeepSeek GRPO 核心方程：组内相对优势取代 Critic 网络，Schulman K3 估计器保证逐 Token KL 严格非负。',
          },
          callout: {
            type: 'quant',
            title: 'Single-GPU 96GB 跑通 32B GRPO 的秘密：LoRA 零拷贝 Reference Model',
            body: '如 `lab5_2` 显存表所示，7B 全参 GRPO 相比 PPO 已将静态显存从 **252 GB 腰斩至 126 GB**。在个人 **RTX PRO 6000 (96GB)** 上采用 LoRA / QLoRA 训练 GRPO 时还有一招杀手锏：**计算 $\\pi_{\\text{ref}}$ 对数概率完全无需再加载一份基座模型！**只需调用 `with model.disable_adapter():` 暂时屏蔽低秩旁路，即可零显存拷贝复用同一份冻结基座，立省 14–65 GB VRAM，单卡流畅跑起 **Qwen2.5-32B QLoRA GRPO**！',
          },
        },
        {
          id: 'rollout-bottleneck-and-verl',
          heading: '训推协同革命：为什么 Rollout 吞掉 80% 时间与 verl HybridEngine 架构',
          paragraphs: [
            '把 GRPO 跑上真实集群后，绝大多数来自传统预训练背景的工程师都会大吃一惊：在每个 RL Iteration 中，真正执行 FSDP2 梯度前反向更新（Policy Update）可能只花了 15%–25% 的时间，而**自回归生成 $G$ 条长思维链轨迹（Actor Rollout）竟然吞噬了 70%–85% 的总墙钟时间！** 换句话说，**Mod 4 的现代推理优化（PagedAttention、Continuous Batching、Prefix Caching、FP8 量化、投机解码）直接决定了 RL 后训练的吞吐与成本！**',
            '这直接催生了 2025–2026 最核心的后训练系统范式——以 **ByteDance `verl`（HybridFlow）** 与 **`OpenRLHF`** 为代表的**训推一体协同引擎（HybridEngine）**。同一批 GPU 节点在一个训练步内经历严谨的四阶段流水循环：',
            '1) **Actor Rollout（推理态）**：拉起 **vLLM / SGLang** 推理引擎（采用低延迟优化的推理并行布局，如小 TP + 大 DP + Prefix Caching 复用同组 $G$ 条轨迹共享的 Prompt 前缀！）批量生成 CoT 轨迹；',
            '2) **Reward Verification（验证态）**：将生成轨迹异步送往沙箱/规则验证器评分并计算组内优势 $\\hat{A}_i$；',
            '3) **Policy Update（训练态）**：推理引擎释放或卸载 KV Cache 显存（**vLLM Sleep Mode**），同一批 GPU 原位切换至 **FSDP2 / Megatron-Core** 训练引擎执行反向梯度更新；',
            '4) **Weight Resharding & Sync（权重同步态）**：将训练引擎刚刚更新的权重，在毫秒–亚秒级内通过 NVLink/NCCL 原地重排并同步到推理引擎显存中，无缝开启下一轮 Rollout！',
          ],
          table: {
            headers: ['系统维度', '传统 4 模型 PPO (2023)', '单卡 GRPO + LoRA (RTX PRO 6000)', '集群 `verl` HybridEngine GRPO (2026)'],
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
          heading: '2026 前沿深水区：显存切换峰值、长尾气泡与训推数值一致性',
          paragraphs: [
            '真正把大规模 Reasoning RL 跑稳、跑满 MFU，必须攻克四大极具系统含金量的硬骨头：',
            '- **1. Colocation 显存共置与切换峰值排序**：训练与推理共享同一批 GPU 时，最怕在切换瞬间「推理 KV Cache + 训练 AdamW 状态 + 权重重排临时缓冲」三峰叠加引发 OOM。工业界严格编排**显存卸载时序**：Rollout 结束先调用 vLLM `sleep(level=1)` 释放 KV Cache 与推理权重视图 → 从主机内存唤醒优化器状态执行 FSDP2 Update → 卸载优化器后再通过分桶流式 Broadcast/AllGather 将新权重原地写入推理引擎！',
            '- **2. 3D-HybridEngine 极速权重重排（Weight Resharding）**：训练常采用高维并行（如 FSDP2 + PP + TP），而推理为了低延迟偏好低 TP + 高 DP。`verl` 的 3D-HybridEngine 在同一集群内绕过中心节点瓶颈，利用设备网格映射直接执行点对点/子组 AllGather，将 70B 模型跨引擎权重同步压缩到秒级以内。',
            '- **3. 长尾 CoT 气泡（Straggler Problem）与异步 RL**：在一个 Batch 的 512 条轨迹中，511 条在 2K Token 结束，却有 1 条陷入死循环吐到了 32K Token——同步 RL 下全集群 GPU 只能傻等这 1 条长尾！2025–2026 前沿转向**解耦异步流水 RL**（独立 Rollout 池持续生产轨迹，训练池消费完即异步推送新权重），但必须严格监控策略滞后步数（Off-Policy Staleness），防止过旧轨迹拉爆重要性采样方差！',
            '- **4. 训推数值一致性（Train-Inference Consistency）与 MoE Routing Replay**：推理端常用 FP8/FlashInfer 核，训练端常用 BF16/FSDP2 核，二者的微小浮点差异会导致重要性采样比率 $\\rho_t = \\frac{\\pi_\\theta(a_t)}{\\pi_{\\text{old}}(a_t)}$ 偏离 1.0；在 **DeepSeek-V3 类 MoE 模型**上这一问题更加致命——微小 logits 抖动可能让同一 Token 在 Rollout 时路由进专家 #12、训练反传时却路由进专家 #47，直接导致 RL 梯度崩塌！工业界前沿解法是 **MoE Routing Replay**（Rollout 时记录每个 Token 的 Top-$k$ 路由索引，训练前向强行回放同一组专家路由，锁定训推严格一致）！',
          ],
          callout: {
            type: 'warning',
            title: '把 Mod 1 到 Mod 5 串成闭环的终极洞见',
            body: '在 2026 年的 AI Infra 版图中，**训练（Training）与推理（Inference）的界限已经彻底消融**：预训练看 5D 并行与算子内核，线上服务看 Paged/Radix/FP8/PD 分离，而后训练 Reasoning RL 则要求你同时驾驭 vLLM/SGLang 推理引擎与 FSDP2/Megatron 训练引擎的毫秒级协同——这也是本平台坚持「夯实全栈底座 + 重点深耕推理优化」路线设计的根本用意！',
          },
        },
        {
          id: 'grpo-code',
          heading: '从零实现 DeepSeek GRPO 核心目标函数与非负 KL',
          paragraphs: [
            '以下干净简短的 PyTorch 代码完整实现了 GRPO 组内相对优势、PPO Clipped Surrogate 与 Schulman 非负 KL 损失（完整端到端可验证算术 RL 闭环见 `lab5_2_grpo_rl_post_training.py`，运行数秒即可亲眼看到平均奖励从 **0.1484 飙升至 0.8031**）：',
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
          title: 'NB 5.1: 从零实现 DeepSeek GRPO 可验证奖励 RL 闭环（Colab 一键运行）',
          notebookPath: 'labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          colabUrl:
            'https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          githubUrl:
            'https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb',
          filePath: 'labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
          command: 'labs/.venv/bin/python labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
          goal: '在 Colab L4/A100（或本地 Mac）几秒内跑通完整无 Critic 的 DeepSeek GRPO 强化学习循环：验证组内相对优势、PPO-Clip 与 Schulman K3 非负 KL，并绘制 Reward 攀升与 KL 演化曲线。',
          expectedSignal:
            '7B 显存账本对比 PPO `252 GB` vs GRPO `126 GB`；实时训练曲线呈现平均奖励从 **`0.153 -> 0.847 (+0.694)`** 稳定收敛，14 项 `assert` 全绿！',
          keyHighlights: [
            '手写 GRPO 数学三件套（无 Critic 组内相对优势 + PPO-Clip + 非负 Schulman K3 KL），直观拆解每行梯度流',
            '端到端可验证奖励 RL 实测：35 步内平均奖励从 **`0.153` 飙升至 `0.847`（`+0.694`）**',
            '同本串联真实 `Qwen/Qwen2.5-0.5B` LoRA 无损合并、NF4 量化与 8.11× 重计算全流程',
          ],
          ablationTip:
            '拖动 `#@param GRPO_BETA_KL`（0.0 → 0.1 滑块）并修改 `GRPO_GROUP_SIZE`（4/8/16）与 `GRPO_STEPS`（20/35/50），观察关闭 KL 约束时的策略漂移与小组大小引发的优势方差抖动！',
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
            '四阶段 HybridEngine 显存时序图清晰展示 32B QLoRA GRPO 峰值从朴素 **`87.5 GB`** 压降至优化后 **`40.9 GB`**（立省 **46.6 GB**，仍超 Colab 40GB 红线而完美契合 96GB 单卡！），6 项 `assert` 全绿！',
          keyHighlights: [
            '四阶段 HybridEngine 显存时序图定量解释为何 32B QLoRA GRPO 在 Colab 40GB 上直接 OOM（最优仍需 **`40.9 GB`**）',
            '实证 **`vLLM Sleep Mode` + `Zero-Copy Ref` (`disable_adapter()`)** 联合压降峰值 **`46.6 GB`**（`87.5 -> 40.9 GB`）',
            '内置 `HAS_FSDP2=True` 实时验证、可运行 GRPO 更新步与完整的 TRL / ByteDance `verl` SM120 启动命令',
          ],
          ablationTip:
            '在 `#@param` 控制台将 `ENABLE_VLLM_SLEEP=False` 或 `ENABLE_ZERO_COPY_REF=False`，亲眼看 32B QLoRA GRPO 显存峰值瞬间从 40.9 GB 飙破 87.5 GB 逼近 96GB 极限！',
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
            '因为长 CoT 自回归采样（Rollout）占据 RL 单步 70%–85% 的端到端墙钟时间；接入具备 PagedAttention、Continuous Batching、Prefix Caching 与 FP8 能力的专用推理引擎，再通过极速权重重排同步，才能成倍压缩整体 RL 训练成本',
            '因为 vLLM 可以直接执行分布式 AdamW 反向传播',
            '因为 GRPO 要求 Rollout 必须在 CPU 上运行',
          ],
          answerIndex: 1,
          explanation:
            'Rollout 是典型的 Memory-Bound 变长自回归推理负载，且同组 $G$ 条轨迹天然共享同一个 Prompt 前缀（Prefix Caching 命中率极高）；只有结合专业推理引擎 + 毫秒级权重同步，才能打破 RL 后训练的吞吐天花板。',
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
          sourceId: 'verl-and-torchtitan',
          sourceTitle: 'verl（HybridFlow RL Infra）& OpenRLHF',
          location: '`verl-project/verl` · HybridFlow Control Flow & 3D-HybridEngine Weight Sync',
          note: '2025–2026 工业界 GRPO/RLVR 后训练事实标准框架，深度示范 FSDP2 + vLLM/SGLang 训推一体。',
          url: 'https://github.com/verl-project/verl',
        },
        {
          sourceId: 'ai-infra-book',
          sourceTitle: '《深入理解 AI Infra：量化分析与系统设计》',
          location: '第 10.5 节 · RL 后训练反馈循环、共享显存切换峰值与 MoE 路由重放',
          note: '极度前沿地定量剖析了 RL 异步过期率、Colocation 切换峰值排序与训推一致性工程。',
        },
        {
          sourceId: 'stanford-cs336',
          sourceTitle: 'Stanford CS336: Language Modeling from Scratch',
          location: 'Assignment 5 (`assignment5-alignment`) · Math Verifiable GRPO',
          note: '要求学生从零手写可验证数学奖励 GRPO 与推理 RL 闭环，极佳的学术实操对照。',
          url: 'https://cs336.stanford.edu/',
        },
        {
          sourceId: 'deepseek-open-infra',
          sourceTitle: 'DeepSeekMath / DeepSeek-R1 Technical Report',
          location: 'GRPO Algorithm & R1-Zero Verifiable Reward RL Pipeline',
          note: 'GRPO 算法、Schulman 非负 KL 与规则验证 Reasoning RL 范式的一手源头文献。',
          url: 'https://github.com/deepseek-ai/open-infra-index',
        },
      ],
    },
  ],
};

export default MOD5;
