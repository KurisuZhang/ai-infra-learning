# Module 4: 现代推理系统与极致优化实战（Inference Optimization Labs）

> **核心重点模块（Focus Track）**：从零手写现代 LLM 推理引擎的五大核心机制（调度器、KV 显存与前缀复用、量化、投机解码与 MTP、PD 分离与 MoE EP 负载均衡），并无缝衔接到 **Colab T4/L4** 与个人 **NVIDIA RTX PRO 6000 (96GB Blackwell, SM120)** 生产压测！

---

## 三级硬件实验路线（3-Tier Hardware Progression）

| 硬件层级 | 环境 | 覆盖实验 | 目标 |
| :--- | :--- | :--- | :--- |
| **Tier 1 (本地 Mac CPU/MPS)** | `/Users/lin/Desktop/ai-infra/labs/.venv` (`Python 3.12 + PyTorch + NumPy + Pytest`) | `lab4_1` ~ `lab4_5` + `test_mod4.py` | 100% 离线可运行、可单步调试、全套数值与统计单元测试验证 |
| **Tier 2 (Colab 免费 GPU)** | Google Colab T4 (16GB) / L4 (24GB) | `colab_inference_quickstart.py` | 实测 `use_cache` KV Cache 加速、4-bit NF4 显存、`torch.compile` CUDA Graph、vLLM APC |
| **Tier 3 (个人 96GB Blackwell)** | **NVIDIA RTX PRO 6000 (96GB, SM120, FP8/FP4)** | `rtx_pro_6000_vllm_sglang_bench.py` | 单卡部署 32B/70B/72B-FP8，系统对比 vLLM V1 vs SGLang 各项优化与 TTFT/ITL/Goodput CSV 压测 |

---

## 快速运行（Tier 1 本地验证）

```bash
# 运行全部 5 个独立实验脚本
/Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/04_inference_opt/lab4_1_continuous_batching_chunked_prefill.py
/Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/04_inference_opt/lab4_2_paged_attention_radix_cache.py
/Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/04_inference_opt/lab4_3_quantization_fp8_w4a16_awq.py
/Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/04_inference_opt/lab4_4_speculative_decoding_mtp.py
/Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/04_inference_opt/lab4_5_pd_disagg_and_moe_serving.py

# 运行完整 Pytest 自动化验证套件（涵盖数值精度、统计等价性、SLA 收益、AST 语法检查）
/Users/lin/Desktop/ai-infra/labs/.venv/bin/pytest labs/04_inference_opt/ -v
```

---

## 实验目录与核心原理拆解

### Lab 4.1 — Serving 调度器对比：`lab4_1_continuous_batching_chunked_prefill.py`
- **实现内容**：基于 Roofline 模型构建离散迭代调度仿真器（默认对齐 Qwen2.5-32B-FP8 @ RTX PRO 6000），在完全相同的混合负载（75% 对话短请求 + 25% 2K–4K 长 RAG 请求）上对比：
  1. **Static Batching**：批内等待 + Prompt/Decode 双向 Padding 浪费 + 队头阻塞（HOL Blocking）。
  2. **Continuous Batching (Orca / vLLM V0)**：迭代级动态进出，消除 Padding，但长 Prompt Prefill 抢占导致正在 Decode 的请求出现严重 **Generation Stall（P99 ITL 尖峰）**。
  3. **Continuous Batching + Chunked Prefill (Sarathi-Serve / vLLM V1)**：固定每步 `token_budget`，Decode 优先占位，剩余预算由 Prefill Chunk 搭便车（Piggybacking），在一次权重读取中摊薄 Prefill 计算，将 P99 ITL 骤降数倍！
- **输出指标**：TTFT (P50/P99)、ITL (P50/P99)、TPOT、Output Throughput (tok/s)、SLA Goodput、Wasted Pad Tokens、以及 `token_budget` 扫描 Pareto 前沿。

### Lab 4.2 — KV 显存管理与前缀复用：`lab4_2_paged_attention_radix_cache.py`
- **Part A — PagedAttention (vLLM)**：
  - 物理块池 `[num_blocks, block_size, n_kv_heads, head_dim]` + `BlockAllocator` 引用计数 + `BlockTable`。
  - 零拷贝 `fork_sequence`（并行采样 / Beam Search）与分支写入时自动触发 **Copy-on-Write (CoW)**。
  - **真实 PyTorch `paged_attention_forward`**：使用块级 Online Softmax 直接在离散物理块上计算 GQA 注意力，无需拷贝拼成连续张量，与 Dense Attention 数值误差 `< 1e-5`！
- **Part B — RadixAttention Prefix Cache (SGLang)**：
  - 压缩基数树（Radix Tree）实现最长公共前缀匹配与动态边分裂（Edge Splitting）。
  - 与 `BlockAllocator` 联动实现零拷贝 KV 块复用、活跃请求路径加锁（`lock_node`/`unlock_node` 防止驱逐在用前缀）与 **LRU 叶子节点级联驱逐**。

### Lab 4.3 — 从零实现现代 LLM 量化：`lab4_3_quantization_fp8_w4a16_awq.py`
- 在包含 2% 40x 激活离群通道（Emergent Outliers）的真实线性投影上对比三大主流方案：
  1. **W8A8 INT8 vs. SmoothQuant**：实现迁移因子 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$，直观看到 SQNR 暴涨 +10~20 dB！
  2. **Group-wise W4A16 (`group_size=128`) RTN vs. AWQ**：通过校准集激活显著性网格搜索（Salience Scaling）保护关键通道权重，在不增加任何比特开销下显著降低测试集 MSE。
  3. **真实位级 OCP FP8 E4M3FN 模拟 + DeepSeek-V3 细粒度分块缩放**：对比 Per-Tensor FP8 与 DeepSeek-V3 的 `1x128` 激活 Tile × `128x128` 权重 Block 缩放。

### Lab 4.4 — 无损投机解码与 MTP：`lab4_4_speculative_decoding_mtp.py`
- **核心算法**：完整实现 Leviathan / Chen 无损投机采样，包含精确接受率 $\min(1, p(x)/q(x))$、精确残差重采样 $\text{norm}(\max(0, p - q))$ 与全接受 Bonus Token 采样。
- **统计等价性检验**：通过大样本单步边缘分布与双 Token 联合序列分布的 **TVD + 精确 Pearson $\chi^2$ p-value** 检验，证明即使 Draft 与 Target 明显失配（$\alpha \approx 0.55$），最终输出分布依然与纯 Target 自回归采样**数学完全等价**！
- **PyTorch 模型与 DeepSeek-V3 MTP**：提供可运行的 `TinyCausalTransformer` 与 `DeepSeekStyleMTPHead`，扫描不同接收率 $\alpha$ 与步长 $K$，对比实测每步验证产出与理论公式 $\frac{1-\alpha^{K+1}}{1-\alpha}$，并对比独立草稿模型 ($c=0.12$) vs MTP Head ($c=0.02$) 的端到端加速比。

### Lab 4.5 — PD 分离与 MoE EP 负载均衡：`lab4_5_pd_disagg_and_moe_serving.py`
- **Part A — Prefill-Decode (PD) Disaggregation (DistServe / Mooncake / Dynamo)**：
  - 对比 Colocated 混部与 Disaggregated ($N_P : N_D$) 集群在 TTFT + TPOT 双重 SLA 下的 Goodput。
  - 量化 NVLink (450 GB/s) vs RDMA IB (45 GB/s) 的 KV 传输延迟，并对比 **GQA (Llama-3.3-70B)** 与 **DeepSeek-V3 MLA** 的 KV 传输压缩收益！
  - 自动求解长 Prompt RAG（偏向 Prefill-heavy）与长推理 CoT（偏向 Decode-heavy）场景下的最优 `P:D` 卡数配比。
- **Part B — PyTorch MoE + EP AllToAll + DeepSeek EPLB**：
  - 实现可运行的 SwiGLU `SparseMoELayer`（数值与逐 Token 参考实现误差 `< 1e-5`）。
  - 在 Zipf 热点路由倾斜下，对比静态 EP 分片与 **DeepSeek-V3 EPLB（冗余热点专家复制 + LPT 均衡装箱）**，验证数值完全等价且显著降低 GPU 负载不均度与尾延迟！

---

## Tier 2 & Tier 3 GPU 实战指南

### Tier 2 — Google Colab (T4 / L4)
```bash
# 本地预览实验流程（无需 GPU）
python labs/04_inference_opt/colab_inference_quickstart.py --dry-run
```
将 `colab_inference_quickstart.py` 复制到 Colab（开启 T4/L4 GPU）按 Cell 运行即可实测 KV Cache、4-bit NF4、`torch.compile` CUDA Graph 与 vLLM Prefix Caching。

### Tier 3 — 个人 NVIDIA RTX PRO 6000 (96GB Blackwell, SM120)
96GB 单卡是学习现代 LLM 推理优化的终极利器——可以单卡免跨卡通信直接跑 **Qwen2.5-32B-FP8（留 ~54GB KV Cache）** 甚至 **Qwen2.5-72B-FP8 / Llama-3.3-70B-FP8**！

```bash
# 1. 本地即可预览 96GB 显存预算 & 所有 vLLM V1 / SGLang 消融启动命令：
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-32b-fp8
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --print-commands --model-preset qwen2.5-72b-fp8

# 2. 在 RTX PRO 6000 服务器上启动任一配置后，运行内置零依赖流式压测并导出 CSV：
python labs/04_inference_opt/rtx_pro_6000_vllm_sglang_bench.py --benchmark \
    --base-url http://127.0.0.1:8000 \
    --model Qwen/Qwen2.5-32B-Instruct-FP8 \
    --label vllm_v1_fp8_chunked1024_apc \
    --concurrency 16 --num-requests 64 --shared-prefix-ratio 0.75 \
    --csv-out rtx_pro_6000_bench.csv
```

---

## 进阶思考题（Recommended Extensions）
1. **Lab 4.1**：在 Chunked Prefill 调度器中加入“最短剩余时间优先（SJF）”对比 FCFS，观察 P50 TTFT 改善与长请求饥饿风险。
2. **Lab 4.2**：给 `RadixPrefixCache` 实现 SGLang 的 **Longest-Prefix-Match (LPM) 调度排序**（优先调度缓存命中率高的等待请求），对比 FCFS 在高并发多轮对话下的缓存命中率提升。
3. **Lab 4.3**：扩展 `simulate_fp8_e4m3fn` 支持 Blackwell 原生 **NVFP4 (E2M1 + FP8 1x16 Micro-Block Scaling)**，对比 W4A16 AWQ 与 FP4 W4A4 的 SQNR。
4. **Lab 4.4**：实现 **Tree-based Speculative Verification（Medusa / EAGLE 风格树状注意力掩码）**，在一次 Target Forward 中并行验证多条草稿分支。
5. **Lab 4.5**：在 PD 分离模拟器中加入 Prefill 节点本地 Prefix Cache 命中率，分析命中率 70% 时最优 `P:D` 配比如何进一步向 Decode 节点倾斜。
