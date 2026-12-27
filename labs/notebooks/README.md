# AI Infra 说明型 Jupyter Notebooks 实验全集（16 份 · Colab Ultra 优先）

一套面向 **2025–2026 现代大模型基础设施（AI Infrastructure）** 的 **16 份单文件独立、预执行可视化、零 TODO 留白** 的说明型实验 Notebook：
- **13 份 Google Colab Ultra (L4 / A100 40GB) 一键直跑**：点击下方 **`Open in Colab`** 徽章即可在云端 GPU 零配置运行，默认采用轻量级真实模型（`Qwen/Qwen2.5-0.5B` / `1.5B`）并在 Colab `#@param` 面板支持一键升配到 `7B` / `14B`！
- **3 份 NVIDIA RTX PRO 6000 (96GB Blackwell, SM120) 专属实验**：面向单卡 96GB 大并发 70B-FP8/NVFP4 推理、单卡 32B QLoRA+`verl` HybridEngine GRPO，以及多卡 NCCL 集合通信互联实测（无 96GB/多卡时同样可在本地/CI 中安全跑通验证与 Roofline 建模路径！）。
- **每份 Notebook 均严格通过 `/tmp/nb_isolated_*` 隔离冷启动验证**：100% 单文件独立（零本地仓库 import）、含 `# ★ 重点 [1/N]` 逐行精讲、Colab `#@param` 零代码消融控制台、内嵌 `matplotlib` 多联图表与自动化 `assert` 数值/物理上界校验！

---

## 一键总索引（全部 16 份 Notebook）

### Module 01: 现代 LLM 架构与 Roofline 量化分析（2 份 · Colab Ultra）

| # | Notebook | 核心内容与实验收获 | 运行入口 |
| :---: | :--- | :--- | :---: |
| 1 | [`01_1_roofline_and_gpu_telemetry.ipynb`](./01_1_roofline_and_gpu_telemetry.ipynb) | Roofline 拐点、Prefill vs Decode 临界批量 $B^*$、**真机 Streaming BW & GEMM 算力打点上 Roofline** + RTX PRO 6000 96GB 单卡 70B FP8 部署矩阵 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb) |
| 2 | [`01_2_modern_llm_blocks_and_mla.ipynb`](./01_2_modern_llm_blocks_and_mla.ipynb) | 手写 RMSNorm / SwiGLU / RoPE（相对位置不变性）/ GQA（增量 KV Cache）/ **DeepSeek MLA 56.89× KV 压缩与矩阵吸收** + 真实 `Qwen2.5-0.5B` 7:1 GQA 架构解剖 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb) |

---

### Module 02: GPU 微架构、FlashAttention-2、Triton 与 CUDA Graph（2 份 · Colab Ultra）

| # | Notebook | 核心内容与实验收获 | 运行入口 |
| :---: | :--- | :--- | :---: |
| 3 | [`02_1_flash_attention_triton_profiler.ipynb`](./02_1_flash_attention_triton_profiler.ipynb) | 分块 Online Softmax **FlashAttention-2（精确 HBM IO 计数 + `< 1e-5` 对拍 SDPA）** + 真实 **Triton Fused RMSNorm/Softmax**（`do_bench` + `PTX` 反汇编）+ Peak VRAM 对比 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_1_flash_attention_triton_profiler.ipynb) |
| 4 | [`02_2_torch_compile_and_cuda_graph.ipynb`](./02_2_torch_compile_and_cuda_graph.ipynb) | Decode 小 Batch **Eager vs `torch.compile(reduce-overhead)` vs 显式 `torch.cuda.CUDAGraph`** + `torch.profiler` 算子下发统计与 Launch-Bubble 瀑布图 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/02_2_torch_compile_and_cuda_graph.ipynb) |

---

### Module 03: 分布式并行与高速互联集合通信（3 份 · 2 Colab + 1 RTX PRO 6000 专属）

| # | Notebook | 核心内容与实验收获 | 运行入口 |
| :---: | :--- | :--- | :---: |
| 5 | [`03_1_tensor_sequence_and_ring_parallel.ipynb`](./03_1_tensor_sequence_and_ring_parallel.ipynb) | Megatron **TP (`Column/RowParallel`)** 前反向梯度 `< 1e-5` 等价 + **Sequence Parallelism** 零额外通信/4× 激活削减 + **RingAttention CP** 在线融合与通信隐藏曲线 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_1_tensor_sequence_and_ring_parallel.ipynb) |
| 6 | [`03_2_pipeline_1f1b_and_zero_fsdp.ipynb`](./03_2_pipeline_1f1b_and_zero_fsdp.ipynb) | **GPipe vs 1F1B vs Interleaved vs DeepSeek DualPipe** 彩绘甘特图与空泡公式 + 真实多步 PyTorch **ZeRO-1/2/3 (FSDP)** `0.00e+00` 等价与 $16\Psi$ 显存分解 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_2_pipeline_1f1b_and_zero_fsdp.ipynb) |
| 7 | [`03_3_nccl_collectives_rtx6000.ipynb`](./03_3_nccl_collectives_rtx6000.ipynb) | **多卡专属**：`AllReduce / AllGather / ReduceScatter / AllToAll` 标准 `BusBW` 实测 + Hockney $\alpha$-$\beta$ 曲线（NVLink vs PCIe Gen5 vs IB NDR；本地自动跑双进程 Gloo） | ![RTX 6000 Exclusive](https://img.shields.io/badge/RTX_PRO_6000_/_Multi--GPU-专属-76B900) · [GitHub](https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_3_nccl_collectives_rtx6000.ipynb) |

---

### Module 04: 现代推理系统与极致优化 [重点专题]（7 份 · 6 Colab + 1 RTX PRO 6000 专属）

| # | Notebook | 核心内容与实验收获 | 运行入口 |
| :---: | :--- | :--- | :---: |
| 8 | [`04_1_batching_and_chunked_prefill.ipynb`](./04_1_batching_and_chunked_prefill.ipynb) | 真实 `Qwen2.5-0.5B` Prefill/Decode 延迟标定 + Static vs Continuous vs **Chunked Prefill** 调度甘特图、P99 ITL 尖峰削减与 Goodput 对比 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_1_batching_and_chunked_prefill.ipynb) |
| 9 | [`04_2_paged_attention_and_radix_cache.ipynb`](./04_2_paged_attention_and_radix_cache.ipynb) | **PagedAttention**（`BlockAllocator`/`BlockTable`/RefCnt/CoW + `< 1e-6` 分块内核）+ 真实 `Qwen2.5` Tokenizer 驱动的 **SGLang RadixAttention** 前缀缓存树与 LRU 驱逐 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_2_paged_attention_and_radix_cache.ipynb) |
| 10 | [`04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb`](./04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb) | **真实 `Qwen2.5-0.5B` 离群激活捕获（3,721× 峰值！）**：手写 Naive W8A8 vs **SmoothQuant**、**W4A16 RTN vs AWQ**（+24 dB！）与 **DeepSeek-V3 块缩放 FP8 E4M3FN** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb) |
| 11 | [`04_4_speculative_decoding_and_mtp.ipynb`](./04_4_speculative_decoding_and_mtp.ipynb) | 严格无损 **Leviathan/Chen 投机采样**（卡方检验分布等价）+ 真实 `Qwen2.5` 概率验证（Colab 支持一键升配 `0.5B -> 1.5B/7B`）+ **DeepSeek-V3 MTP** 加速比曲面 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_4_speculative_decoding_and_mtp.ipynb) |
| 12 | [`04_5_pd_disagg_and_moe_eplb.ipynb`](./04_5_pd_disagg_and_moe_eplb.ipynb) | **Prefill-Decode (PD) 分离**最优 P:D 配比器（RAG vs CoT 配比反转、GQA vs MLA 4.3× KV 传输加速）+ PyTorch `SparseMoELayer` 与 **DeepSeek EPLB** 冗余专家负载均衡 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_5_pd_disagg_and_moe_eplb.ipynb) |
| 13 | [`04_6_vllm_sglang_colab_ablation.ipynb`](./04_6_vllm_sglang_colab_ablation.ipynb) | **独立引擎消融实验室**：在 Colab Ultra L4/A100 上用真实 `vLLM` 一键对比 Prefix Caching / Chunked Prefill / FP8-AWQ / Speculative Decoding（隔离安装防冲突） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_6_vllm_sglang_colab_ablation.ipynb) |
| 14 | [`04_7_rtx_pro_6000_96gb_serving_playbook.ipynb`](./04_7_rtx_pro_6000_96gb_serving_playbook.ipynb) | **96GB 单卡专属**：`Qwen2.5-32B-BF16 / 72B-FP8`、`Llama-3.3-70B-FP8` 与 Blackwell SM120 NVFP4 并发热力图、vLLM V1 vs SGLang 启动器与流式 SSE TTFT/ITL CDF 基准 | ![RTX 6000 Exclusive](https://img.shields.io/badge/RTX_PRO_6000_96GB-专属-76B900) · [GitHub](https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb) |

---

### Module 05: 现代训练系统、PEFT 与 GRPO 强化学习后训练（2 份 · 1 Colab + 1 RTX PRO 6000 专属）

| # | Notebook | 核心内容与实验收获 | 运行入口 |
| :---: | :--- | :--- | :---: |
| 15 | [`05_1_lora_qlora_ckpt_and_grpo_colab.ipynb`](./05_1_lora_qlora_ckpt_and_grpo_colab.ipynb) | 真实 `Qwen2.5-0.5B` 权重 **LoRA 无损 Merge** + **QLoRA NF4**（CosSim > 0.995）+ `saved_tensors_hooks` **8× 激活检查点** + 从零 **DeepSeek GRPO** RL 奖励收敛闭环 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_1_lora_qlora_ckpt_and_grpo_colab.ipynb) |
| 16 | [`05_2_fsdp2_grpo_verl_rtx6000.ipynb`](./05_2_fsdp2_grpo_verl_rtx6000.ipynb) | **96GB 单卡专属**：单卡 32B QLoRA GRPO + `vLLM Sleep Mode` + Zero-Copy Ref HybridEngine 显存时间线（解释为何 Colab 40GB OOM）+ PyTorch 原生 FSDP2 (`fully_shard`) 与 TRL/`verl` 配方 | ![RTX 6000 Exclusive](https://img.shields.io/badge/RTX_PRO_6000_96GB-专属-76B900) · [GitHub](https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/05_2_fsdp2_grpo_verl_rtx6000.ipynb) |

---

## 本地一键隔离冷启动验证（Maintainer / CI）

所有 16 份 Notebook 均可通过统一校验器在完全隔离的 `/tmp/nb_isolated_*` 目录下冷启动全量验证（检查 Schema、零 TODO、零本地导入、`# ★ 重点`、`#@param`、内嵌 PNG 图表与 `assert` 自检）：

```bash
/Users/lin/Desktop/ai-infra/labs/.venv/bin/python \
  /Users/lin/Desktop/ai-infra/labs/tools/validate_notebooks.py \
  /Users/lin/Desktop/ai-infra/labs/notebooks/*.ipynb
```
