import liveAuditData from 'virtual:source-audit';
import type { SourceAuditDataset } from '../types/curriculum';

const FALLBACK_AUDIT_DATASET: SourceAuditDataset = {
  generatedAt: '2026-12-27',
  methodology:
    '基于 2025–2026 现代 AI Infra 工业标准，从时效性（Freshness）、工程深度（Engineering Depth）、理论严谨性（Theory Rigor）与可复现性（Reproducibility）四个维度对用户提供的 8 份原始资料与最新开源标杆资料进行系统甄别与重组。',
  items: [
    {
      id: 'ai-infra-book',
      title: '《深入理解 AI Infra：量化分析与系统设计》 (AI-Infra-Book.pdf)',
      urlOrPath: 'AI-Infra-Book.pdf',
      origin: 'user_provided',
      year: '2026',
      verdict: 'keep_core',
      verdictLabel: '精选主干',
      scores: { freshness: 5, engineeringDepth: 5, theoryRigor: 5, reproducibility: 4 },
      modules: ['mod1', 'mod2', 'mod3', 'mod4', 'mod5'],
      summary:
        '李博杰编著（536页），以「第一性原理 + 量化估算 + 硬件 Roofline」贯通架构、GPU 微架构、互联网络、分布式训练与推理系统，是整套课程最核心的中文主干教材。',
      keepParts: [
        'Roofline 与 Prefill/Decode 算术强度量化分析',
        'GPU Tensor Core、HBM/SRAM 分层存储与 FlashAttention IO 模型',
        'NVLink/InfiniBand 集合通信建模与 3D 并行 + MoE EP 系统设计',
        '现代推理引擎调度、PagedAttention、FP8 量化与 PD 分离剖析',
      ],
      dropOrCautionParts: [
        '部分超大规模万卡集群运维细节可在单机阶段略读，待多节点实验时回查',
      ],
      bestForLabs: ['Roofline 计算器与硬件瓶颈建模', 'TP/PP/ZeRO 通信与显存定量校验'],
    },
    {
      id: 'aispe',
      title: 'AI Systems Performance Engineering (aispe)',
      urlOrPath: 'https://aispe.notlate.cn/',
      origin: 'user_provided',
      year: '2025–2026',
      verdict: 'keep_core',
      verdictLabel: '精选主干',
      scores: { freshness: 5, engineeringDepth: 5, theoryRigor: 4, reproducibility: 5 },
      modules: ['mod2', 'mod3', 'mod4', 'mod5'],
      summary:
        '高度贴近现代 GPU 性能工程实战（Blackwell/Hopper 特性、CUDA/Triton 算子融合、torch.compile、推理吞吐与延迟 Profiling），与理论教材形成完美互补。',
      keepParts: [
        'GPU Occupancy、Warp Divergence、Bank Conflict 与 Memory Coalescing 剖析',
        'torch.compile + CUDA Graph 消除 Decode Python Dispatch 开销',
        '推理引擎 Profiling（TTFT/TPOT/ITL 分解与 Nsight Systems 读图）',
      ],
      dropOrCautionParts: ['跳过早期纯手工 PTX 调优细节，优先掌握 Triton + Profiling 方法论'],
      bestForLabs: ['Triton Fused RMSNorm/Softmax 基准测试', 'CUDA Graph Decode 延迟实测'],
    },
    {
      id: 'llm-internals',
      title: '大模型原理与架构 (llm_internals)',
      urlOrPath: 'https://yeasy.gitbook.io/llm_internals',
      origin: 'user_provided',
      year: '2025',
      verdict: 'selective',
      verdictLabel: '局部精读',
      scores: { freshness: 4, engineeringDepth: 3, theoryRigor: 4, reproducibility: 3 },
      modules: ['mod1', 'mod4', 'mod5'],
      summary:
        '体系化的 LLM 内部原理中文开源书，对 RoPE、GQA、KV Cache、MoE 和主流模型结构演进梳理清晰，适合作为 Mod1 快速建立全局心智模型的辅读。',
      keepParts: ['现代 Decoder-Only 组件（RMSNorm、SwiGLU、RoPE、GQA/MLA）演进对比', 'MoE 路由与负载均衡概念'],
      dropOrCautionParts: ['跳过 2022–2023 年早期模型（OPT/BLOOM/早期 Bloom 架构）对比与偏概念综述章节'],
      bestForLabs: ['从零手写 RMSNorm + SwiGLU + RoPE + GQA + MLA'],
    },
    {
      id: 'llm-algo-leetcode',
      title: 'Datawhale llm-algo-leetcode',
      urlOrPath: 'https://datawhalechina.github.io/llm-algo-leetcode/',
      origin: 'user_provided',
      year: '2025',
      verdict: 'selective',
      verdictLabel: '局部精读',
      scores: { freshness: 4, engineeringDepth: 3, theoryRigor: 4, reproducibility: 5 },
      modules: ['mod1', 'mod2', 'mod4'],
      summary:
        '以「手撕核心算法代码」为特色，极适合做白板级 PyTorch 肌肉记忆训练（MHA/GQA、RoPE、KV Cache、Online Softmax、LoRA、Sampling）。',
      keepParts: ['手写 GQA/RoPE/KV Cache 推理循环', '手写 Online Softmax 与 Beam/Top-p 采样'],
      dropOrCautionParts: ['部分题目仍停留在教学级 Dense MHA 实现，需结合 Mod2/Mod4 升级到 PagedAttention 与 FlashAttention 视角'],
      bestForLabs: ['Mac 本地纯 PyTorch 算法手撕与单元测试'],
    },
    {
      id: 'ai-infra-handbook',
      title: 'AI Infra Handbook',
      urlOrPath: 'https://ai-infra-handbook.sunxiaohui2022.workers.dev/',
      origin: 'user_provided',
      year: '2025',
      verdict: 'selective',
      verdictLabel: '局部精读',
      scores: { freshness: 4, engineeringDepth: 4, theoryRigor: 3, reproducibility: 3 },
      modules: ['mod3', 'mod4', 'mod5'],
      summary:
        '偏工程索引与系统实战笔记，对集群网络、训练框架选型与推理部署踩坑经验有不错覆盖，适合作为工具书与面试/架构复盘查漏补缺。',
      keepParts: ['分布式集群网络拓扑与 NCCL 调优 checklist', 'vLLM / SGLang 生产参数调优经验'],
      dropOrCautionParts: ['跳过早期 FasterTransformer / Triton Inference Server 旧部署栈内容'],
      bestForLabs: ['RTX PRO 6000 单机 vLLM/SGLang 参数压测'],
    },
    {
      id: 'ai-infra-guide',
      title: 'AIInfraGuide 学习路线',
      urlOrPath: 'https://caomaolufei.github.io/AIInfraGuide/guides/ai-infra%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF/',
      origin: 'user_provided',
      year: '2025',
      verdict: 'selective',
      verdictLabel: '局部精读',
      scores: { freshness: 3, engineeringDepth: 3, theoryRigor: 3, reproducibility: 3 },
      modules: ['mod2', 'mod3', 'mod4'],
      summary:
        '偏向宏观路线图与资料聚合导航，适合用于核对知识图谱完整性，但本身缺少一线源码剖析与量化计算推导。',
      keepParts: ['学习阶段划分与岗位技能树对照'],
      dropOrCautionParts: ['切忌将其作为主教材逐篇泛读；旧链接中关于早期 TensorRT-LLM 旧 API 的内容可跳过'],
      bestForLabs: ['作为个人阶段自检清单'],
    },
    {
      id: 'hugging-infra',
      title: 'Datawhale hugging-infra',
      urlOrPath: 'https://github.com/datawhalechina/hugging-infra',
      origin: 'user_provided',
      year: '2025',
      verdict: 'selective',
      verdictLabel: '局部精读',
      scores: { freshness: 4, engineeringDepth: 3, theoryRigor: 3, reproducibility: 4 },
      modules: ['mod3', 'mod4', 'mod5'],
      summary:
        '中文社区共建的 AI Infra 开源项目，涵盖训练框架、推理部署和工程实践，适合作为开源实战参考与工具链速查。',
      keepParts: ['vLLM / SGLang 推理部署实践', '后训练微调与集群工具链上手'],
      dropOrCautionParts: ['章节深浅不一，理论推导与底层硬件原理请以 AI-Infra-Book 与 CS336 为准'],
      bestForLabs: ['Colab/GPU 推理服务一键部署对比'],
    },
    {
      id: 'hands-on-llms-pdf',
      title: '《图解大模型：生成式 AI 原理与实战》 (Hands-On LLMs PDF)',
      urlOrPath: '图解大模型_生成式AI原理与实战_Jay_Alammar,_Maartey.pdf',
      origin: 'user_provided',
      year: '2025',
      verdict: 'outdated_or_offtopic',
      verdictLabel: '过时/偏应用剔除',
      scores: { freshness: 3, engineeringDepth: 2, theoryRigor: 3, reproducibility: 4 },
      modules: ['mod1', 'mod5'],
      summary:
        'Jay Alammar 经典图解风格，视觉直觉极佳，但全书约 70%（Ch 4–11）聚焦 NLP 文本分类、RAG、语义检索与 Prompt 应用层，不属于 AI Infra 核心。',
      keepParts: ['仅精选 Ch 1–3（Tokenizer / Transformer 前向视觉直觉）、Ch 12（微调与对齐概览）与 DeepSeek-R1 附录'],
      dropOrCautionParts: ['果断跳过 Ch 4–11（主题建模、BERT 分类、LangChain/RAG 应用编排），避免偏离底层系统学习主线'],
      bestForLabs: ['仅用于初看 Transformer/KV 流动的直觉辅助图'],
    },
    {
      id: 'stanford-cs336',
      title: 'Stanford CS336: Language Modeling from Scratch (2025)',
      urlOrPath: 'https://stanford-cs336.github.io/spring2025/',
      origin: 'newly_discovered',
      year: '2025',
      verdict: 'recommended_addition',
      verdictLabel: '重磅补充',
      scores: { freshness: 5, engineeringDepth: 5, theoryRigor: 5, reproducibility: 5 },
      modules: ['mod1', 'mod2', 'mod3', 'mod5'],
      summary:
        '目前全球最硬核的现代 LLM Infra 课程之一，涵盖从零实现 BPE/Transformer、Triton FlashAttention-2、DDP/ZeRO 分布式训练与 Scaling Laws/RL 后训练全套作业。',
      keepParts: ['Assignment 1–2：Systems Profiling、Triton FlashAttention-2 与分布式 ZeRO/DDP', 'Scaling Laws 与计算最优配比实验'],
      dropOrCautionParts: ['作业硬件要求偏高，本平台已将核心实验拆解为 Mac / Colab / RTX PRO 6000 三级复现方案'],
      bestForLabs: ['CS336 Assignment 2 Systems & Parallelism'],
    },
    {
      id: 'hf-ultra-scale-playbook',
      title: 'Hugging Face: The Ultra-Scale Playbook',
      urlOrPath: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook',
      origin: 'newly_discovered',
      year: '2025',
      verdict: 'recommended_addition',
      verdictLabel: '重磅补充',
      scores: { freshness: 5, engineeringDepth: 5, theoryRigor: 5, reproducibility: 5 },
      modules: ['mod3', 'mod5'],
      summary:
        'Hugging Face 出品的交互式 5D 并行圣经（DP/ZeRO/FSDP、TP/SP、PP 1F1B/DualPipe、CP RingAttention、EP），配海量真实集群实验曲线。',
      keepParts: ['5D 并行组合显存与通信量公式', '通信-计算重叠（Overlap）实测剖析'],
      dropOrCautionParts: ['聚焦训练并行，推理侧优化需配合 vLLM/SGLang 专项资料'],
      bestForLabs: ['分布式并行显存与通信定量建模'],
    },
    {
      id: 'jax-scaling-book',
      title: 'Google DeepMind / JAX: How to Scale Your Model',
      urlOrPath: 'https://jax-ml.github.io/scaling-book/',
      origin: 'newly_discovered',
      year: '2025',
      verdict: 'recommended_addition',
      verdictLabel: '重磅补充',
      scores: { freshness: 5, engineeringDepth: 5, theoryRigor: 5, reproducibility: 4 },
      modules: ['mod1', 'mod3', 'mod4'],
      summary:
        '全网最严谨的「Roofline + 通信代价 + 推理批大小临界点」量化圣经，虽然硬件案例侧重 TPU，但所有数学模型完全通用于 NVIDIA Blackwell/Hopper GPU！',
      keepParts: ['Ch 1–2 Roofline 与算术强度临界批大小推导', 'Ch 7 推理 Prefill/Decode 延迟与吞吐量化剖析'],
      dropOrCautionParts: ['TPU ICI 拓扑细节可映射类比为 GPU NVLink + InfiniBand'],
      bestForLabs: ['Roofline 临界 Batch Size 推导与 GPU 验证'],
    },
    {
      id: 'vllm-sglang-blogs',
      title: 'vLLM V1 & SGLang (RadixAttention / PD Disagg) 官方技术博客',
      urlOrPath: 'https://blog.vllm.ai/',
      origin: 'newly_discovered',
      year: '2025–2026',
      verdict: 'recommended_addition',
      verdictLabel: '重磅补充',
      scores: { freshness: 5, engineeringDepth: 5, theoryRigor: 4, reproducibility: 5 },
      modules: ['mod4'],
      summary:
        '2025–2026 现代 LLM 推理优化的绝对前沿一手源：覆盖 vLLM V1 零开销调度、Chunked Prefill、Prefix Caching、SGLang RadixAttention、FP8/FP4 与 PD 分离架构。',
      keepParts: ['vLLM V1 架构重构与 Chunked Prefill 调度', 'SGLang RadixAttention 前缀复用与 Structured Decoding'],
      dropOrCautionParts: ['API 变更极快，实践时以最新版 CLI 参数与本平台 RTX PRO 6000 脚本为准'],
      bestForLabs: ['RTX PRO 6000 96GB vLLM V1 / SGLang 压测脚本'],
    },
    {
      id: 'deepseek-open-infra',
      title: 'DeepSeek-V3/R1 & Open Infra Week (FlashMLA / DeepEP / DualPipe / DeepGEMM)',
      urlOrPath: 'https://github.com/deepseek-ai',
      origin: 'newly_discovered',
      year: '2025',
      verdict: 'recommended_addition',
      verdictLabel: '重磅补充',
      scores: { freshness: 5, engineeringDepth: 5, theoryRigor: 5, reproducibility: 5 },
      modules: ['mod1', 'mod2', 'mod3', 'mod4', 'mod5'],
      summary:
        '重新定义 2025–2026 大模型软硬协同标准的里程碑系列：MLA 低秩 KV 压缩、FP8 细粒度块量化、MTP 多 Token 预测、DeepEP MoE 通信与 GRPO 强化学习后训练。',
      keepParts: ['DeepSeek-V3 Technical Report 系统设计章节', 'MLA + MTP + FP8 Block Scaling + GRPO 核心机制'],
      dropOrCautionParts: ['DeepGEMM/FlashMLA 底层 Hopper PTX 面向资深内核工程师，先用本平台 PyTorch/Triton 抽象吃透原理'],
      bestForLabs: ['MLA KV 压缩实验、FP8 块量化实验与 GRPO 后训练实验'],
    },
  ],
  topicRecommendations: [
    {
      moduleId: 'mod1',
      moduleTitle: 'Mod 1 · 现代 LLM 架构与量化估算',
      primarySources: ['ai-infra-book', 'jax-scaling-book', 'llm-internals'],
      topLabs: [
        {
          name: 'Roofline & TTFT/TPOT 定量计算器 (Lab 1.1)',
          url: 'labs/01_llm_quant/lab1_1_roofline_calculator.py',
          tier: 'mac',
          note: '本地 Mac 毫秒级运行，直接对比 RTX PRO 6000 / H100 / T4 瓶颈',
        },
        {
          name: '手写 RMSNorm / SwiGLU / RoPE / GQA / MLA (Lab 1.2)',
          url: 'labs/01_llm_quant/lab1_2_modern_transformer_blocks.py',
          tier: 'mac',
          note: '逐行验证 MLA 相比 MHA 90%+ KV Cache 压缩比',
        },
      ],
      outdatedTraps: [
        '只算参数量不看 KV Cache 与算术强度（Arithmetic Intensity）',
        '仍用绝对位置编码、LayerNorm、ReLU 与标准 MHA 估算现代模型',
      ],
    },
    {
      moduleId: 'mod2',
      moduleTitle: 'Mod 2 · GPU 微架构与算子编译执行',
      primarySources: ['aispe', 'ai-infra-book', 'stanford-cs336'],
      topLabs: [
        {
          name: '手写分块 FlashAttention-2 与 Online Softmax (Lab 2.1)',
          url: 'labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py',
          tier: 'mac',
          note: '数值精度 < 1e-5 对齐 SDPA，并实时统计 HBM IO 削减倍率',
        },
        {
          name: 'Triton Fused RMSNorm & CUDA Graph 实测 (Lab 2.2 / 2.3)',
          url: 'labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py',
          tier: 'gpu96',
          note: '在 Colab T4/L4 或 RTX PRO 6000 实测融合算子与 Launch 开销消除',
        },
      ],
      outdatedTraps: [
        '认为算子快慢只取决于 FLOPs，忽略 HBM 带宽墙与 Kernel Launch 开销',
        '以为写高性能算子必须先啃半年原生 CUDA C++，忽视 Triton + torch.compile',
      ],
    },
    {
      moduleId: 'mod3',
      moduleTitle: 'Mod 3 · 分布式并行与高速互联网络',
      primarySources: ['hf-ultra-scale-playbook', 'ai-infra-book', 'jax-scaling-book'],
      topLabs: [
        {
          name: 'Megatron TP/SP 数值等价与通信量验证 (Lab 3.1)',
          url: 'labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py',
          tier: 'mac',
          note: '本地验证 ColumnParallel/RowParallel 精确等价与 SP 激活显存节省',
        },
        {
          name: '1F1B 流水线与 ZeRO-1/2/3 分片模拟 (Lab 3.2)',
          url: 'labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py',
          tier: 'mac',
          note: '定量验证 Pipeline Bubble 与 ZeRO 三阶段显存-通信权衡',
        },
      ],
      outdatedTraps: [
        '把老式 PyTorch DataParallel (DP) 当分布式训练，不懂 FSDP2 / ZeRO 与 5D 并行',
        '忽略跨机通信带宽（RDMA vs NVLink）导致 TP 跨节点性能雪崩',
      ],
    },
    {
      moduleId: 'mod4',
      moduleTitle: 'Mod 4 · 现代推理系统与极致优化 [核心专项]',
      primarySources: ['vllm-sglang-blogs', 'ai-infra-book', 'aispe', 'deepseek-open-infra'],
      topLabs: [
        {
          name: 'Continuous Batching + Chunked Prefill 调度器 (Lab 4.1)',
          url: 'labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py',
          tier: 'mac',
          note: '实证 Chunked Prefill 如何将长 Prompt 引发的 P99 ITL 卡顿削减一个数量级',
        },
        {
          name: 'PagedAttention + RadixAttention 前缀缓存 (Lab 4.2)',
          url: 'labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py',
          tier: 'mac',
          note: '真实 PyTorch 分页注意力等价校验 + SGLang Radix Tree 零拷贝复用',
        },
        {
          name: 'RTX PRO 6000 96GB vLLM V1 / SGLang 生产压测',
          url: 'labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py',
          tier: 'gpu96',
          note: '单卡 96GB 跑 32B/70B FP8 全参数压测（Prefix Cache / Chunked Prefill / Speculative）',
        },
      ],
      outdatedTraps: [
        '用 HuggingFace `model.generate()` 静态批处理衡量生产推理性能',
        '只看总吞吐不区分 TTFT 与 TPOT/ITL，忽视长 Prefill 对 Decode 尾延迟的阻塞',
        '混淆 W4A16（解带宽瓶颈）与 W8A8/FP8（解算力+带宽双瓶颈）的适用场景',
      ],
    },
    {
      moduleId: 'mod5',
      moduleTitle: 'Mod 5 · 现代训练系统与后训练/RL Infra',
      primarySources: ['stanford-cs336', 'deepseek-open-infra', 'hf-ultra-scale-playbook'],
      topLabs: [
        {
          name: 'LoRA 权重合并等价与 Activation Checkpointing (Lab 5.1)',
          url: 'labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py',
          tier: 'mac',
          note: '验证 LoRA 无损推理合并与重计算显存-时间权衡',
        },
        {
          name: 'DeepSeek GRPO 组内相对优势后训练实现 (Lab 5.2)',
          url: 'labs/05_training_rl/lab5_2_grpo_rl_post_training.py',
          tier: 'mac',
          note: '理解为何 2025–2026 后训练架构演进为「推理引擎 Rollout + 训练引擎异步更新」',
        },
      ],
      outdatedTraps: [
        '认为训练显存主要由模型权重决定，忽视 FP32 Optimizer States 与长序列激活显存',
        '仍停留在老式 4 模型同步 PPO 视角，不了解 GRPO 去掉 Critic 与 verl/OpenRLHF 训推一体架构',
      ],
    },
  ],
};

export const isLiveAuditDataset = Boolean(liveAuditData && Array.isArray(liveAuditData.items) && liveAuditData.items.length > 0);

export const SOURCE_AUDIT_DATA: SourceAuditDataset = isLiveAuditDataset
  ? (liveAuditData as SourceAuditDataset)
  : FALLBACK_AUDIT_DATASET;

export function getAuditItemById(id: string) {
  return SOURCE_AUDIT_DATA.items.find((item) => item.id === id);
}
