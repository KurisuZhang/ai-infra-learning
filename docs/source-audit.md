# AI Infra 2025–2026 资料全景审计与选课路线报告

> **审计日期**：2026-12-27  
> **目标学习者画像**：具备扎实 CS / ML / DL 基础的计算机本硕学习者，目标是从传统深度学习（2018–2023 范式）高效跃迁至 **2025–2026 通用主流 AI Infra 体系**，并**重点深耕现代推理系统优化（Inference Optimization）**。  
> **配套结构化数据**：[source-audit.json](file:///Users/lin/Desktop/ai-infra/docs/source-audit.json) ｜ **19 课逐节深链接与精确 PDF 页码清单**：[deep-links-verified.json](file:///Users/lin/Desktop/ai-infra/docs/deep-links-verified.json)

---

## 0. 「难易度 × 质量」二维阅读总览（Phase 3 精读直达体系）

针对日常学习中最常见的两类痛点——「只给首页找不到对应章节」以及「零前置被甩进 40 页原始论文」——我们在 Phase 3 对全部 18 份资料建立了 **难易度（L1–L4）× 综合质量排序（Rank #1–#18）** 二维坐标系，并将 19 节课程的参考资料全部校准为 **具体章节 URL / 本地 PDF 物理页码 `#page=N` / 核验过的单集视频（Bilibili BV / YouTube） / 带跳读指南的可选论文**（详见 [deep-links-verified.json](file:///Users/lin/Desktop/ai-infra/docs/deep-links-verified.json)）。

| 难度阶梯 | 定位与前置要求 | 精选推荐资料（按综合质量 Rank 排序，已剔除 2 份过时/重复源） |
| :--- | :--- | :--- |
| **L1 入门直觉** | 零底层硬件前置，10–20 分钟先建立画面感与工程账本直觉 | `#3` [AI-Infra-Handbook](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/62)（你的原资料，`/l/1`–`/l/160` 逐讲直达） · `#14` [yeasy/llm_internals](https://yeasy.gitbook.io/llm_internals/di-san-bu-fen-tui-li-yu-bu-shu-pian/10_inference_optimization/10.2_kv_cache) · `#15` [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/inference/%E6%A8%A1%E5%9D%97%E5%9B%9B-%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96/%E7%AC%AC2%E7%AB%A0-%E6%8E%A8%E7%90%86%E5%BC%95%E6%93%8E%E6%A0%B8%E5%BF%83%E6%8A%80%E6%9C%AF/21-pagedattention) · 另搭配 [Horace He GPU Brrr](https://horace.io/brrr_intro.html) 与 [图解大模型 PDF](file:///Users/lin/Desktop/ai-infra/%E5%9B%BE%E8%A7%A3%E5%A4%A7%E6%A8%A1%E5%9E%8B_%E7%94%9F%E6%88%90%E5%BC%8FAI%E5%8E%9F%E7%90%86%E4%B8%8E%E5%AE%9E%E6%88%98_Jay_Alammar,_Maartey.pdf) 仅 3 处图解页（`#page=113`/`340`/`370`） |
| **L2 系统教材与深度文档** | 读完 L1 后切入，系统掌握定量 Roofline、显存账本与架构设计 | `#1` [AI-Infra-Book.pdf](file:///Users/lin/Desktop/ai-infra/AI-Infra-Book.pdf)（你的原资料，本地 `#page=N` 精确到节） · `#4` [JAX Scaling Book](https://jax-ml.github.io/scaling-book/roofline/)（`/roofline/` `/gpus/` `/sharding/` `/inference/`） · `#5` [vLLM V1 & SGLang 官方博客](https://blog.vllm.ai/blog/2025-09-05-anatomy-of-vllm) · `#6` [HF Ultra-Scale Playbook](https://nanotron-ultrascale-playbook.static.hf.space/index.html#5d_parallelism_in_a_nutshell) |
| **L3 源码实战与工程基准** | 配套单集精讲视频、Notebook、极简推理引擎源码与真实 Benchmark | `#2` [AISPE 双语站](https://aispe.notlate.cn/chapters/ch06/) + `cfregly/ai-performance-engineering` · `#7` [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py) & [mini-sglang](https://github.com/sgl-project/mini-sglang/blob/main/python/minisgl/kvcache/radix_cache.py) · `#8` [Stanford CS336 作业](https://github.com/stanford-cs336/assignment2-systems) · `#9` [hugging-infra](https://github.com/datawhalechina/hugging-infra/blob/main/03_Triton_Kernels/11_Triton_Flash_Attention.ipynb)（你的原资料） · `#10` [verl & TorchTitan](https://github.com/verl-project/verl/tree/main/examples/grpo_trainer) · `#12` [Triton-Puzzles-Lite & GPU MODE](https://github.com/SiriusNEO/Triton-Puzzles-Lite) |
| **L4 前沿内核与集群参考** | 进阶选读（课程中默认折叠，均附前置条件与只读指定章节建议） | `#11` [DeepSeek Open-Infra](https://github.com/deepseek-ai/open-infra-index)（FlashMLA/DeepEP/DeepGEMM/DualPipe） · `#13` [FlashInfer](https://flashinfer.ai/2024/02/02/cascade-inference.html) · `#16` [FlashAttention-3/4](https://github.com/Dao-AILab/flash-attention) · 各课精选 arXiv 原始论文（均附精确节号/图表跳读指南） |
| **已剔除/归档（2 份）** | 不再出现在每日课程推荐列表中 | `#17` `llm-algo-leetcode`（旧链重名，已完全迁移至 `hugging-infra`） · `#18` `图解大模型 PDF` 整体（Ch4–11 共 70% 为传统 NLP/应用层，仅保留 3 处视觉页作 L1 辅助） |

### 本地 PDF 物理页码校准速查（避免印刷页码与 PDF 物理页码偏差）
- **AI-Infra-Book.pdf**（前言罗马页占 10 页，物理页 = 印刷页 + 10）：`1.2` p.17 · `1.3` p.21 · `2.3` KV/GQA/MLA p.44 · `2.4` MoE p.57 · `4.1` 加速器架构 p.118 · `5.2` 算子分块 p.179 · `5.4` 编译器 p.194 · `6.2` 六种并行 p.222 · `6.4` 集合通信 p.238 · `7.1` 数据中心网络 p.271 · `8.1` 推理执行 p.327 · `8.2` 批处理 p.330 · `8.3` KV 缓存 p.337 · `8.4` 量化压缩 p.346 · `8.5` 推测解码 p.352 · `8.6` 配置选型 p.357 · `9.2` PD 分离 p.368 · `9.3` AF 分离 p.375 · `9.4` MoE 专家均衡 p.382 · `9.5` KV 路由 p.390 · `10.1` 训练估算 p.410 · `10.2` 分片重计算 p.416 · `10.3` 流水重叠 p.425 · `10.4` 容错 Checkpoint p.436 · `10.5` RL 训练系统 p.443。
- **图解大模型 PDF**（扉页与译者序占 32 页，物理页 = 印刷页 + 32）：`3.2.1` GQA/MQA p.113 · `3.2.2–3.2.3` RMSNorm/SwiGLU/RoPE p.115–118 · `12.2–12.3` LoRA/QLoRA p.340–353 · `附录 A` 图解 DeepSeek-R1 p.370。

---

## 1. 审计方法与评分标准

本次审计覆盖用户提供的全部 **8 份资料**（含 2 份本地 PDF 实体书原文目录/核心章审读，以及 6 份在线文档站/GitHub 仓库目录与更新状态核验），并围绕五大技术模块（`mod1`–`mod5`）主动检索、交叉验证了 **10 份 2025–2026 国际一线开源教材、技术博客与可运行实验库**，共计 **18 份资料**。

### 四维量化评分标准（1–5 分）
| 维度 | 评估焦点 | 5 分标杆 |
| :--- | :--- | :--- |
| **前沿度 (`freshness`)** | 是否覆盖 2025–2026 事实标准（MLA/MoE、FP8/FP4、Hopper/Blackwell、vLLM V1/SGLang、PD 分离、FSDP2、GRPO/verl） | 完整落地 2025–2026 架构与生产系统 |
| **工程深度 (`engineeringDepth`)** | 是否深入 HBM/SRAM 访存、Kernel/Warp/TMA、CUDA Graph、NCCL/RDMA 拓扑与真实 Profiling | 直达底层硬件约束与生产级系统实测 |
| **理论严谨度 (`theoryRigor`)** | 是否具备 Roofline、字节/带宽账本、通信体积、延迟与容错数学推导 | 第一性原理定量公式 + 实测交叉验证 |
| **可复现与实验价值 (`reproducibility`)** | 是否配套单元测试、Notebook、Benchmark 套件或极简可改写的推理/训练源码 | 开箱可跑、对照清晰、可二次改造 |

### 四档裁决定义
- **精选主干 (`keep_core`)**：体系核心必读/必做，构成学习骨架。
- **局部精读 (`selective`)**：有明确亮点（如架构速通、面试查漏），但深度或实操有限，仅按指定章节精准提取。
- **重磅补充 (`recommended_addition`)**：本次主动挖掘的 2025–2026 顶级开源资源与实验库，精准补齐现代算子、千行推理引擎、工业博客与 RL Infra 断层。
- **过时/偏应用剔除 (`outdated_or_offtopic`)**：与 AI Infra 核心脱节、技术栈滞后或属于重复旧入口，建议直接剔除或仅做极短速览。

---

## 2. 核心发现与全景决策总表

> [!IMPORTANT]
> **两大高价值避坑/去重发现**：
> 1. **重复旧入口去重**：用户清单中的 `llm-algo-leetcode`（`datawhalechina.github.io/llm-algo-leetcode/`）已正式**更名并升级迁移为清单中的另一仓库 `datawhalechina/hugging-infra`**。直接以新版 `hugging-infra` 为准，剔除旧链接，避免目录错乱与重复刷题。
> 2. **大比例偏应用过滤**：本地 PDF [图解大模型](file:///Users/lin/Desktop/ai-infra/%E5%9B%BE%E8%A7%A3%E5%A4%A7%E6%A8%A1%E5%9E%8B_%E7%94%9F%E6%88%90%E5%BC%8FAI%E5%8E%9F%E7%90%86%E4%B8%8E%E5%AE%9E%E6%88%98_Jay_Alammar,_Maartey.pdf)（英文原版 2024，中文版 2025-05）共 12 章，其中 **第 4–11 章（占比近 70%）完全属于传统 NLP 与应用层**（T5 分类、BERTopic、Prompt、旧版 LangChain、RAG、CLIP/BLIP-2、SBERT、BERT/SetFit NER），对 AI Infra 零核心增益；仅需 1–2 小时速览第 3 章、第 12 章及附录 A「图解 DeepSeek-R1」，其余整块剔除。

### 2.1 用户提供 8 份资料审计总表

| ID | 资料名称 | 年份 | 裁决 | 前沿 | 工程 | 理论 | 实验 | 适用模块 | 一句话定位 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `ai-infra-book` | [AI-Infra-Book.pdf](file:///Users/lin/Desktop/ai-infra/AI-Infra-Book.pdf)（李博杰 v1.0） | 2026 | **精选主干** | 5 | 5 | 5 | 4 | `mod1–5` | 量化 AI Infra 圣经，全栈 Roofline/PD-AF 分离/RL 训推一致性第一主干 |
| `aispe` | [AI Systems Performance Engineering](https://aispe.notlate.cn/) | 2025–2026 | **精选主干** | 5 | 5 | 4 | 5 | `mod2–5` | O'Reilly 千页 GPU/CUDA/Triton/推理性能调优宝典 + 官方 Benchmark CLI |
| `ai-infra-handbook` | [AI-Infra-Handbook](https://ai-infra-handbook.sunxiaohui2022.workers.dev/) | 2025–2026 | **精选主干** | 5 | 4 | 4 | 5 | `mod1–4` | 推理优化专项神书：交互工程账本 + 手写 `miniinfer` + `nano-vllm` 精读 |
| `hugging-infra` | [datawhalechina/hugging-infra](https://github.com/datawhalechina/hugging-infra) | 2025–2026 | **精选主干** | 4 | 4 | 4 | 5 | `mod1,2,4,5` | 中文刷题式 Notebook 实战库：Part 03 Triton 与 Part 04 CUDA 必做 |
| `llm-internals` | [yeasy/llm_internals](https://yeasy.gitbook.io/llm_internals) | 2025–2026 | **局部精读** | 4 | 3 | 4 | 3 | `mod1,4,5` | 架构与服务概念清晰（含 MLA/受限解码/MoE），但实验限于 CPU 演示 |
| `ai-infra-guide` | [AIInfraGuide](https://caomaolufei.github.io/AIInfraGuide/guides/ai-infra%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF/) | 2025–2026 | **局部精读** | 4 | 3 | 3 | 2 | `mod2–4` | 180+ 场大厂 AI Infra 面试真题与白话导图，适合查漏与求职自检 |
| `llm-algo-leetcode` | [llm-algo-leetcode 旧站](https://datawhalechina.github.io/llm-algo-leetcode/) | 2025 | **过时/偏应用剔除** | 3 | 3 | 3 | 3 | `mod1,2,4` | **重复旧入口**：已更名并升级为 `hugging-infra`，直接剔除旧链 |
| `hands-on-llms-pdf` | [图解大模型 PDF](file:///Users/lin/Desktop/ai-infra/%E5%9B%BE%E8%A7%A3%E5%A4%A7%E6%A8%A1%E5%9E%8B_%E7%94%9F%E6%88%90%E5%BC%8FAI%E5%8E%9F%E7%90%86%E4%B8%8E%E5%AE%9E%E6%88%98_Jay_Alammar,_Maartey.pdf) | 2024–2025 | **过时/偏应用剔除** | 2 | 1 | 2 | 3 | `mod1,5` | 约 70% 为传统 NLP/应用层且部分框架过时，仅速览 Ch3/Ch12/附录 R1 |

### 2.2 主动挖掘的 10 份 2025–2026 重磅补充总表

| ID | 资料/项目名称 | 年份 | 前沿 | 工程 | 理论 | 实验 | 覆盖模块 | 不可替代的补位价值 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `stanford-cs336` | [Stanford CS336](https://cs336.stanford.edu/) | 2025–2026 | 5 | 5 | 5 | 5 | `mod1,2,3,5` | 从零手写 Transformer + Triton FA2 + DDP/ZeRO-1 + GRPO 完整单元测试作业 |
| `jax-scaling-book` | [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | 2025–2026 | 5 | 5 | 5 | 4 | `mod1,3,4,5` | DeepMind 第一性原理 Roofline、并行通信方程与 Inference Roofline 圣经 |
| `hf-ultrascale-playbook` | [HF Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | 2025 | 5 | 5 | 5 | 4 | `mod2,3,5` | 5D 并行（FSDP/TP/CP/PP/EP）图解 + 通信重叠与千卡实测决策树 |
| `gpu-mode-and-triton-puzzles` | [GPU MODE + Triton-Puzzles-Lite](https://github.com/gpu-mode/lectures) | 2025–2026 | 5 | 5 | 4 | 5 | `mod2` | 一线作者 GPU 底层讲座 + Mac 零显卡可跑的 12 关 Triton 算子闯关 |
| `flash-attention-3-4` | [FlashAttention-3 & FA4](https://github.com/Dao-AILab/flash-attention) | 2025–2026 | 5 | 5 | 5 | 4 | `mod2,4` | Hopper TMA/FP8（FA3）到 Blackwell 非对称扩展/CuTe-DSL（FA4, 2026-03） |
| `nano-vllm-and-mini-sglang` | [mini-sglang](https://github.com/sgl-project/mini-sglang) & [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) | 2025–2026 | 5 | 5 | 4 | 5 | `mod4` | **Mod 4 必做**：1.2K/5K 行极简复现 Paged/Radix/Chunked Prefill/CUDA Graph |
| `vllm-sglang-tech-blogs` | [vLLM V1](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html) & [LMSYS SGLang 博客](https://lmsys.org/blog/) | 2025–2026 | 5 | 5 | 4 | 5 | `mod4` | 工业界双巨头一手架构：vLLM V1 零开销调度、EAGLE-3、96×H100/GB200 PD+EP |
| `flashinfer` | [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | 2025–2026 | 5 | 5 | 5 | 5 | `mod2,4` | vLLM/SGLang 共同内核底座：Cascade Attention、Hopper/Blackwell MLA、FP8/NVFP4 |
| `deepseek-open-infra` | [DeepSeek Open-Infra-Index](https://github.com/deepseek-ai/open-infra-index) | 2025–2026 | 5 | 5 | 5 | 4 | `mod2–5` | 2025–2026 工业前沿源码：`FlashMLA`、`DeepEP`、`DeepGEMM`、`DualPipe` |
| `verl-and-torchtitan` | [verl](https://github.com/verl-project/verl) & [TorchTitan](https://github.com/pytorch/torchtitan) | 2025–2026 | 5 | 5 | 4 | 5 | `mod3,5` | 现代后训练 GRPO/HybridFlow（FSDP2+vLLM/SGLang）与 PyTorch 原生 4D+Float8 标杆 |

---

## 3. 用户提供 8 份资料逐项深度审计

### 3.1 `ai-infra-book` — 《深入理解 AI Infra：量化分析与系统设计》（李博杰 v1.0，本地 PDF）
- **路径与配套仓库**：[AI-Infra-Book.pdf](file:///Users/lin/Desktop/ai-infra/AI-Infra-Book.pdf)（536 页，2026-10 生成） | 仓库：`https://github.com/bojieli/ai-infra-book`
- **裁决**：`精选主干 (keep_core)` | **评分**：前沿 `5` · 工程 `5` · 理论 `5` · 实验 `4`
- **核心优势（基于本地 PDF 原文审读）**：
  - 真正的「AI Infra 领域 Hennessy & Patterson」量化教材：全书 12 章从工作负载出发，把每一层的显存容量、HBM/NVLink/RDMA 带宽、Roofline 拐点、延迟拆解与故障恢复全部落到可复算公式与真实实测（涵盖 `Qwen3-8B` / `Qwen3-235B-A22B`、`DeepSeek-V3/V4/V4.1 Flash`、`RTX PRO 6000 Blackwell 96GB`、`H100/H20`、`GB200 NVL72`、`Ascend 910C/950 UB`、`vLLM 0.23/0.26`、`verl`）。
  - **Mod 4（第 8–9 章）深度惊人**：逐帧推导 Continuous Batching 与 Chunked Prefill 吞吐/TTFT 权衡、PagedAttention/CoW/Prefix Caching、异构卡 PD 分离池配比（如 A100 P 池 + H20 D 池）、AF 分离（KTransformers 异构 MoE）、热点专家复制与分布式 KV 池路由。
  - **Mod 5（第 10 章，尤其是 10.5 节）紧跟 2026 前沿**：不仅讲透 ZeRO 显存生命周期、Zero-Bubble/DualPipe 重叠和 Checkpoint MTBF 数学模型，更系统量化了 **RL 后训练（OPD/GRPO、verl+vLLM 共享显存切换峰值排序 83.3→59.3 GiB、异步策略过期率阈值 `q > 44/60`、MoE Routing Replay 路由重放元数据预算）**。
- **必读章节**：第 1–3 章、第 4–7 章、**第 8–9 章（重点）**、第 10 章。
- **剔除与注意事项**：
  - 第 11 章（Agent 沙箱/任务资源池）与第 12 章（端边云协同/广域网/无线传输）偏离数据中心 GPU Infra 核心主线，首轮可略过。
  - 作者在致谢中坦承 v1.0 为重度借助 AI Agent 调研生成的初稿，仍在持续修订；遇到极前沿模型参数时，结合 `bojieli/ai-infra-book` 脚本与原始论文交叉验证。
  - 本书重系统量化建模而非逐行手写 GPU Kernel，必须与 `aispe` / `hugging-infra` 动手代码库配合。

### 3.2 `aispe` — 《AI Systems Performance Engineering》中英双语站（Chris Fregly）
- **在线站与官方仓库**：`https://aispe.notlate.cn/` | 官方代码：`https://github.com/cfregly/ai-performance-engineering` | 翻译仓库：`https://github.com/notlate-cn/ai-systems-performance-engeering`
- **裁决**：`精选主干 (keep_core)` | **评分**：前沿 `5` · 工程 `5` · 理论 `4` · 实验 `5`
- **核心优势**：
  - O'Reilly 2025 底/2026 千页级硬核实战手册，双语站覆盖全部 20 章，支持中英对照与全文检索。
  - 填补了底层 GPU 调优的实战空白：深入 Hopper/Blackwell 硬件、CUDA 显存合并访问、Micro-Tiling & CUTLASS、Warp Specialization、Persistent Kernel、CUDA Streams & Graphs、`torch.compile`/Inductor、Triton、PyTorch HTA Profiling，直至 Ch 15–19 多节点大规模推理、PD 分离、KV Cache 调优与 175+ 项优化 Checklist。
  - 官方仓库配套 `aisp` CLI 基准测试框架（`python -m cli.aisp bench`），每一章都给出 **baseline vs optimized** 可验证性能对比。
- **必读章节**：Ch 2、Ch 4、**Ch 6–11（Mod 2 核心）**、Ch 13–14、**Ch 15–19（Mod 4 核心）**。
- **剔除与注意事项**：
  - Ch 3（OS/Docker/K8s 调优）、Ch 5（存储 I/O）与 Ch 14 的 XLA/TPU 节在首轮 GPU 算法转 Infra 阶段可跳过。
  - 社区翻译偶有术语细微偏差，跑代码与查 CUDA/PyTorch 选项时以英文原书与官方代码库为准。

### 3.3 `ai-infra-handbook` — 《AI-Infra-Handbook：从大模型到推理优化》（sunxiaohui2025）
- **在线站与仓库**：`https://ai-infra-handbook.sunxiaohui2022.workers.dev/` | `https://github.com/sunxiaohui2025/AI-Infra-Handbook`
- **裁决**：`精选主干 (keep_core)` | **评分**：前沿 `5` · 工程 `4` · 理论 `4` · 实验 `5`
- **核心优势**：
  - 6 章、20 篇、153 讲（Astro + MDX 交互站点），几乎是为「推理优化专项突破」量身定制：涵盖 MLA 及其 TP/DP-Attention 挑战、FP8/FP4 位级查看器、PD 分离交互模拟器（`PDCompare`、`PDRatioGrid`）。
  - **第 5 章推理引擎实践价值极高**：第 16 篇（第 123–131 讲）带你从零手写迷你推理引擎 `miniinfer`（覆盖权重加载、KV Cache、Continuous Batching、Paged KV、Prefix Cache、量化、投机解码与耗时 Profile），第 17 篇直接衔接到 `nano-vllm` 源码精读，第 18 篇通往 vLLM/SGLang。
- **必读章节**：第 2 章第 36–44 讲（现代架构）、第 3 章（单机推理）、第 4 章（分布式推理/PD 分离）、**第 5 章第 16–18 篇（手写 `miniinfer` + `nano-vllm`）**。
- **剔除与注意事项**：
  - 第 1 章数学基础与第 2 章前段神经网络入门对 CS 本硕学习者过于浅显，直接按站内「Infra 快速路线」跳过。
  - 第 6 章「芯模适配与调优」侧重非 CUDA 芯片移植，通用 NVIDIA GPU 路线可延后选读；另本书不覆盖 Mod 5 大规模训练容错与 RL Infra。

### 3.4 `hugging-infra` — 《Hugging-Infra 模型之下》（Datawhale）
- **仓库与文档**：`https://github.com/datawhalechina/hugging-infra` | 新站：`https://hugging-infra.datawhale.cc/`
- **裁决**：`精选主干 (keep_core)` | **评分**：前沿 `4` · 工程 `4` · 理论 `4` · 实验 `5`
- **核心优势**：
  - 面向大模型底层算子与系统的「刷题式（LeetCode 风格）」Notebook 实战仓库，自带答案、单元测试与 Conda GPU 环境配置（`cnb/environment-gpu.yml`）。
  - **Part 03 (`03_Triton_Kernels`)** 与 **Part 04 (`04_CUDA_and_System_Optimization`)** 是中文社区最成体系的算子实战题库，包含 Triton 内存布局、Fused SwiGLU、PagedAttention、量化算子、编译产物（TTIR/PTX）剖析、VRAM 显存池及 `CUDA vs Triton vs PyTorch` 性能横评。
- **必读模块**：Part 01（硬件/访存/通信）、Part 02（PyTorch 推理/量化机制验证）、**Part 03（Triton 算子核心必做）**、**Part 04（CUDA/显存池/性能对比）**、Part 05（综合项目）。
- **剔除与注意事项**：
  - Part 00（Python/PyTorch 张量基础）直接跳过。
  - 多机 RDMA、Blackwell NVFP4、PD 分离与现代 RL（verl）深度有限，需与 `AI-Infra-Book`、`aispe` 及补充仓库衔接。

### 3.5 `llm-internals` — 《大模型原理与架构 / How LLMs Work》（yeasy）
- **在线站与仓库**：`https://yeasy.gitbook.io/llm_internals` | `https://github.com/yeasy/llm_internals`
- **裁决**：`局部精读 (selective)` | **评分**：前沿 `4` · 工程 `3` · 理论 `4` · 实验 `3`
- **核心优势**：结构连贯且持续更新至 2025–2026，对 MLA 潜向量压缩（`10.2_kv_cache.md`）、受限解码（`11.7_constrained_decoding.md`）、调度循环与存算分离（`11.3`/`11.9`）、DeepSeek-V3 MoE（`13.3`/`14.2`）及 NVFP4/SSM（`14.9`）的数学直觉拆解非常清晰。
- **局限与过滤**：配套 `examples/` 为零依赖 CPU 教学脚本，缺乏真实 GPU Kernel/Profiling/集群压测工程深度。**跳过**第 1–4 章基础综述与第 12 章 BERT/Encoder 模型，仅精读第 10、11、14 章查漏概念。

### 3.6 `ai-infra-guide` — 《AIInfraGuide》（caomaolufei）
- **在线站与仓库**：`https://caomaolufei.github.io/AIInfraGuide/guides/ai-infra%E5%AD%A6%E4%B9%A0%E8%B7%AF%E7%BA%BF/` | `https://github.com/caomaolufei/AIInfraGuide`
- **裁决**：`局部精读 (selective)` | **评分**：前沿 `4` · 工程 `3` · 理论 `3` · 实验 `2`
- **核心优势**：3.7k+ Stars 的一线大厂 AI Infra 路线导航与求职面试宝典（180+ 场真题覆盖字节/阿里/腾讯/NVIDIA/独角兽），对 Reduce/GEMM/Softmax/FlashAttention、NCCL/FSDP/3D 并行与 vLLM/PagedAttention/PD 分离的白话总结通俗易懂。
- **局限与过滤**：本质是文档知识库与面试题库，缺少可运行基准套件与严格量化推导。**跳过**模块一前置基础；**切忌先背八股再写代码**，应将其作为主干实战后的能力 Checklist 与面试冲刺自检工具。

### 3.7 `llm-algo-leetcode` — Datawhale 旧文档入口
- **旧链**：`https://datawhalechina.github.io/llm-algo-leetcode/`
- **裁决**：`过时/偏应用剔除 (outdated_or_offtopic)` | **评分**：前沿 `3` · 工程 `3` · 理论 `3` · 实验 `3`
- **核查结论**：该项目已正式**更名为 `datawhalechina/hugging-infra`（《Hugging-Infra 模型之下》）**，原链接为历史旧入口/旧名称。为避免版本落后与同源资料重复学习，直接剔除，全部统一学习最新版 `hugging-infra`。

### 3.8 `hands-on-llms-pdf` — 《图解大模型：生成式 AI 原理与实战》（本地 PDF）
- **路径**：[图解大模型_生成式AI原理与实战_Jay_Alammar,_Maartey.pdf](file:///Users/lin/Desktop/ai-infra/%E5%9B%BE%E8%A7%A3%E5%A4%A7%E6%A8%A1%E5%9E%8B_%E7%94%9F%E6%88%90%E5%BC%8FAI%E5%8E%9F%E7%90%86%E4%B8%8E%E5%AE%9E%E6%88%98_Jay_Alammar,_Maartey.pdf)（409 页，2025-05 中文版，英文原版 2024）
- **裁决**：`过时/偏应用剔除 (outdated_or_offtopic)` | **评分**：前沿 `2` · 工程 `1` · 理论 `2` · 实验 `3`
- **核查结论（基于逐章目录与正文审读）**：
  - 全书 12 章中 **第 4–11 章（p.123–337，占比近 70%）完全是传统 NLP 与 LLM 应用开发**（文本分类 T5、BERTopic、Prompt 工程、LangChain 旧版 Chain/ReAct、语义搜索与 RAG、CLIP/BLIP-2、SBERT/TSDAE、BERT/SetFit NER），示例模型（Phi-3、TinyLlama-1.1B、T5、BLIP-2）与工具链停留在 2023–2024 年，且全书零 Roofline、零 GPU/CUDA/Triton、零分布式并行与推理系统工程。
  - **仅保留 1–2 小时速览**：第 3 章（GQA/KV Cache/RoPE/SwiGLU 图解热身）、第 12 章（LoRA/QLoRA/DPO 调包直观概念）及中文版独有附录 A「图解 DeepSeek-R1」（GRPO/冷启动/蒸馏直观流程图），其余章节全部剔除。

---

## 4. 五大学习模块推荐阅读与分级实验路线图（Mod 1 – Mod 5）

> **硬件分层说明**：
> - `mac`：本地 Apple Silicon / CPU 环境，适合手写架构单元测试、Roofline/调度模拟与 Triton CPU 解释器闯关。
> - `colab`：免费/低成本单卡 GPU（T4 / L4 / A100 16–40GB），适合 Triton 算子实测、FlashInfer、`nano-vllm`/`mini-sglang` 调试与小模型 GRPO。
> - `gpu96`：96GB Blackwell（如 RTX PRO 6000 96GB）/ H100 / 多卡环境，适合生产级 vLLM V1 vs SGLang 压测、FP8/NVFP4/FA3-4、TorchTitan 多卡并行与 `verl` 完整 RL 闭环。

### Mod 1：现代 LLM 架构与量化估算
- **主干精读**：`AI-Infra-Book`（Ch 1–3） + `JAX Scaling Book`（Rooflines 章节） + `AI-Infra-Handbook`（Ch 2 第 36–44 讲） + `llm_internals`（10.2/14.2 节）
- **分级实验**：
  1. `[mac]` [Stanford CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics)：从零手写 BPE、RMSNorm、SwiGLU、RoPE Decoder-only Transformer 并通过全套 `pytest`。
  2. `[mac]` [bojieli/ai-infra-book](https://github.com/bojieli/ai-infra-book)：用脚本复算 Qwen3-8B、Qwen3-235B-A22B、DeepSeek-V3 在不同序列长度与 Batch 下的 FLOPs、KV 字节与 Roofline 拐点。
  3. `[colab]` [hugging-infra Part 02](https://github.com/datawhalechina/hugging-infra)：实测 MHA / GQA / MLA 与 MoE 的显存和延迟曲线。
- **必须戒除的过时习惯**：停留在 Post-LN / 绝对位置编码 / MHA；只看参数量与 FLOPs 却不算 KV 字节与 HBM 带宽；把 2N/6N 稠密公式错套到长上下文与 MoE 上。

### Mod 2：GPU 微架构与算子编译执行
- **主干精读**：`AISPE`（Ch 2, Ch 6–11, Ch 13–14） + `AI-Infra-Book`（Ch 4–5） + `FlashAttention-3/4`（Tri Dao 论文/博客） + `GPU MODE Lectures` + `Modal GPU Glossary`
- **分级实验**：
  1. `[mac]` [Triton-Puzzles-Lite](https://github.com/SiriusNEO/Triton-Puzzles-Lite)：用 `TRITON_INTERPRET=1` 零显卡通关 12 道 Triton 算子核心题。
  2. `[colab]` [hugging-infra Part 03 & 04](https://github.com/datawhalechina/hugging-infra)：编写 Fused SwiGLU、PagedAttention、量化 Triton 核，剖析编译产物并做 CUDA vs Triton vs PyTorch 实测。
  3. `[colab]` [Stanford CS336 Assignment 2](https://github.com/stanford-cs336)：用 Triton 手写 FlashAttention-2 前反向传播。
  4. `[gpu96]` [AISPE Benchmark Harness](https://github.com/cfregly/ai-performance-engineering) + [DeepGEMM](https://github.com/deepseek-ai/open-infra-index)：实测 Warp Specialization、CUDA Graph、FP8 GEMM 与 FA3/FA4 性能。
- **必须戒除的过时习惯**：不看 Nsight Trace 凭直觉写算子；忽视 `torch.compile`/Triton/CuTe-DSL；小 Batch Decode 不开 CUDA Graph 导致 Host Launch 拖垮 GPU；只懂 FA2 分块而不懂 Hopper TMA 与 Blackwell SFU 非对称瓶颈（FA4）。

### Mod 3：分布式并行与高速互联网络
- **主干精读**：`AI-Infra-Book`（Ch 6–7） + `HF Ultra-Scale Playbook`（5D 并行全篇） + `JAX Scaling Book`（Sharding & Parallelism） + `AISPE`（Ch 4） + `DeepSeek DeepEP / DualPipe`
- **分级实验**：
  1. `[mac]` [DeepSeek DualPipe](https://github.com/deepseek-ai/DualPipe) + `AI-Infra-Book` Ch 6–7 计算器：模拟 1F1B vs Interleaved vs Zero-Bubble vs DualPipe 气泡与通信割集带宽。
  2. `[colab]` [Stanford CS336 Assignment 2](https://github.com/stanford-cs336)：手写梯度分桶异步通信 DDP 与 Optimizer State Sharding（ZeRO-1）。
  3. `[gpu96]` [PyTorch TorchTitan](https://github.com/pytorch/torchtitan)：运行 FSDP2 + TP + CP + Float8 All-Gather 配方，实测不同拓扑下的 MFU 缩放。
- **必须戒除的过时习惯**：仍停留在 `DataParallel`/基础 DDP；把高通信频率 TP 跨低速节点切分而非留在机内 NVLink；只算通信总量不算重叠度（Overlap）；忽略 MoE 专家并行 All-to-All 热点负载不均。

### Mod 4：现代推理系统与极致优化【核心重中之重】
- **主干精读**：`AI-Infra-Book`（Ch 8–9） + `AI-Infra-Handbook`（Ch 3–5） + `AISPE`（Ch 15–19） + `vLLM V1 & LMSYS SGLang 官方博客` + `FlashInfer 文档` + `DeepSeek 在线推理架构剖析` + `JAX Scaling Book`（Inference 篇）
- **分级实验**：
  1. `[mac]` [AI-Infra-Handbook `miniinfer`](https://github.com/sunxiaohui2025/AI-Infra-Handbook)：按第 123–131 讲从零手写迷你推理引擎（KV Cache → Continuous Batching → Paged KV → Prefix Cache → 量化 → 投机解码）并玩转站内 PD 分离配比模拟器。
  2. `[colab]` [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（1.2K 行）→ [mini-sglang](https://github.com/sgl-project/mini-sglang)（5K 行）：单卡逐行断点精读并改造 RadixAttention、Chunked Prefill、Overlap Scheduling 与 CUDA Graph。
  3. `[colab]` [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：调用 Python API 实测共享长前缀下 Cascade Attention 与 FP8 KV Cache 的延迟收益。
  4. `[gpu96]` [vLLM V1](https://github.com/vllm-project/vllm) vs [SGLang](https://github.com/sgl-project/sglang)：在 96GB GPU 上压测 Qwen3/DeepSeek 量化模型，系统绘制短对话/长上下文/多轮 Agent 负载下的 **TTFT vs TPOT/Goodput Pareto 曲线**，定量对比 Chunked Prefill、Prefix Caching、FP8/NVFP4 与 EAGLE-3 投机解码。
- **必须戒除的过时习惯**：用 `transformers.generate()` 静态批处理评测推理；只背 2023 年 vLLM V0/朴素 PagedAttention 却不知 vLLM V1 零开销调度、RadixAttention、Chunked Prefill 与 PD 分离；脱离 SLA（TTFT/TPOT/P99）空谈总吞吐；混淆 Decode 带宽受限量化的收益与 Prefill 算力受限量化的需求；忽视高并发下投机解码可能反向降速的拐点。

### Mod 5：现代训练系统与后训练 / RL Infra
- **主干精读**：`AI-Infra-Book`（Ch 10，重点 10.5 节 RL 系统） + `HF Ultra-Scale Playbook` + `verl / HybridFlow 文档` + `TorchTitan` + `AISPE`（Ch 13）
- **分级实验**：
  1. `[mac]` [AI-Infra-Book Ch 10 习题脚本](https://github.com/bojieli/ai-infra-book)：复算 32/48 卡期限预算、最优 Checkpoint 周期公式、共置 RL 显存切换峰值排序（先释训练状态再分 KV）及异步 RL 策略过期率阈值。
  2. `[colab]` [Stanford CS336 Assignment 5](https://github.com/stanford-cs336)：单卡手写推理轨迹 SFT 与数学可验证奖励 GRPO 闭环。
  3. `[gpu96]` [verl](https://github.com/verl-project/verl)：运行 Qwen3/Qwen2.5 小模型（0.5B–1.5B）FSDP2 + vLLM/SGLang Rollout GRPO，Profiling 分析 Rollout 耗时占比（70–80%）、权重同步耗时与训推 logprob 差异。
  4. `[gpu96]` [TorchTitan](https://github.com/pytorch/torchtitan)：运行 FSDP2 + `torch.compile` + Float8 + Selective Checkpointing 预训练配方。
- **必须戒除的过时习惯**：用 4 模型同驻 PPO+Critic 思维理解现代 RL，不知 GRPO/RLVR 已去掉 Critic 并以推理引擎承担 Rollout；忽视 RL 系统中 70–80% 耗时在 Rollout 以及「训推 logprob/MoE 路由漂移」；仍停留在 FSDP1/FP16 LossScaler 而非 FSDP2+BF16/FP8+异步 Checkpoint；误信「分片翻倍则峰值减半」或「Batch 无限放大线性加速」。

---

## 5. 2024 vs 2026 AI Infra 关键技术代际跃迁速查

| 维度 | 2023–2024 经典/过时范式（需迭代） | 2025–2026 现代通用标配（本路线核心） |
| :--- | :--- | :--- |
| **模型架构** | 稠密 Llama-2/3、标准 MHA/GQA、4K–32K 上下文 | 细粒度稀疏 MoE + **MLA 潜向量压缩**、128K–1M 长上下文、原生 MTP（多 Token 预测） |
| **数值精度与算子** | FP16/BF16、手写 Ampere CUDA C++、FlashAttention-2 | **FP8 细粒度块缩放 / Blackwell NVFP4-MXFP4**、Triton / `torch.compile` / **CuTe-DSL**、**FlashAttention-3/4**（TMA/Warp Spec/非对称 SFU 优化）、**FlashInfer** |
| **分布式与互联** | 8 卡单机 DDP/ZeRO/3D 并行、FSDP1 | **FSDP2 (DTensor) + 5D 并行（含 CP Ring Attention、MoE EP `DeepEP`、`DualPipe`）**、NVL72/UB 超节点与 RoCE/IB 高速互联 |
| **推理引擎与服务** | 静态批处理 / vLLM V0、基础 PagedAttention、单机 PD 混部 | **vLLM V1 零开销架构 / SGLang RadixAttention**、**Chunked Prefill**、**PD 分离（异构池配比）与 AF 分离**、大规模 EP MoE Serving、**EAGLE-3 / MTP 投机解码** |
| **后训练与 RL Infra** | 离线 SFT/DPO 或 4 模型同驻 PPO（训练引擎自生成） | **GRPO / RLVR（去 Critic）与多轮 Agent RL**、**HybridFlow (`verl`) 训推分离/共置**（FSDP2/Megatron + vLLM/SGLang 极速权重同步）、异步过期控制与 **MoE Routing Replay 训推一致性** |
