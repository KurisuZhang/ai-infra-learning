# AI Infra Hands-On Labs (2025–2026)

一套面向现代大语言模型基础设施（AI Infrastructure）的**双轨实战实验体系**：
1. **主推学习路径 — 16 份说明型 Jupyter Notebooks ([`labs/notebooks/`](./notebooks/README.md))**：**Google Colab Ultra (L4 / A100 40GB) 优先一键运行（13 份）** + **NVIDIA RTX PRO 6000 96GB Blackwell 专属（3 份）**，全部为 100% 单文件独立、预执行可视化、零 TODO、带 `# ★ 重点` 精讲与 Colab `#@param` 零代码消融面板！
2. **本地快速回归底座 — 模块化 `.py` 实验脚本 + 60 项 `pytest` 自动化数值校验**：在本地 Mac (Apple Silicon CPU/MPS) 秒级验证所有核心公式、注意力内核、并行梯度、推理引擎与 GRPO 算法！

---

## 硬件分层决策表

| 硬件层级 | 目标设备 | 对应实验内容 | 典型定位 |
| :--- | :--- | :--- | :--- |
| **主推：Colab Ultra Native** | **Google Colab L4 (24GB) / A100 (40–80GB) / H100** | **13 份一键 `Open in Colab` Notebook** (`01_1`..`05_1`, 见 [`notebooks/README.md`](./notebooks/README.md)) | 零配置真机 GPU 跑 Triton 核函数 + PTX、CUDA Graph、真实 `Qwen2.5` 离群激活量化与 `vLLM` 消融 |
| **高阶：RTX PRO 6000 专属** | **NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7, SM120, FP8/FP4)** | **3 份 96GB/多卡专属 Notebook** (`03_3`, `04_7`, `05_2`) | 单卡 70B-FP8 / Blackwell SM120 NVFP4 并发服务、单卡 32B QLoRA + `verl` HybridEngine GRPO、多卡 NCCL BusBW |
| **本地回归：Tier 1 Mac** | Apple Silicon Mac (`CPU / MPS`, Python 3.12, `labs/.venv`) | **60 项 `pytest` 单测** + `validate_notebooks.py` `/tmp` 隔离冷启动验证 | 无 GPU 状态下 ~3 秒完成全栈算法数值等价 (`< 1e-5`) 与全部 16 份 Notebook 冷启动回归 |

---

## 快速开始 (Quick Start)

### 方式 A：直接点开 Colab Ultra 一键运行（最推荐！）
前往 **[`labs/notebooks/README.md`](./notebooks/README.md)**，点击任意 Notebook 旁的 **`Open in Colab`** 徽章（托管于 `KurisuZhang/ai-infra-learning` `main` 分支）即可直接运行！

### 方式 B：本地 Mac 一键运行 60 项 `pytest` 回归 + Notebook 隔离冷启动校验

```bash
# 1. 如需从零重建本地虚拟环境:
cd /Users/lin/Desktop/ai-infra/labs
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# 2. 运行全部 5 大模块 60 项自动化单元测试 (~2 秒):
/Users/lin/Desktop/ai-infra/labs/.venv/bin/pytest /Users/lin/Desktop/ai-infra/labs -v

# 3. 在 /tmp 隔离目录冷启动验证全部 16 份说明型 Notebook:
/Users/lin/Desktop/ai-infra/labs/.venv/bin/python \
  /Users/lin/Desktop/ai-infra/labs/tools/validate_notebooks.py \
  /Users/lin/Desktop/ai-infra/labs/notebooks/*.ipynb
```

### 方式 C：RTX PRO 6000 Blackwell (96GB, SM120) 服务器环境

```bash
# Blackwell SM120 需使用 CUDA 12.8+ 版 PyTorch:
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r labs/requirements-gpu.txt
```

---

## 目录结构总览

```text
labs/
├── notebooks/                 # ★ 主推：16 份单文件独立、预执行可视化 .ipynb (13 Colab + 3 RTX PRO 6000)
│   └── README.md              #   完整 16 份 Notebook 一键 Open in Colab 导航表
├── tools/
│   ├── validate_notebooks.py  #   Notebook Linter + /tmp 隔离冷启动 nbclient 校验器
│   └── nb_src/                #   Jupytext py:percent / 生成器源码（保持 notebooks/ 纯净仅含 .ipynb）
├── common/                    # 共享硬件规格 (RTX PRO 6000 96GB / H100 / B200 / A100 / L4 / T4) 与工具
├── 01_llm_quant/              # Mod 1 本地 .py 脚本 + test_mod1.py (10 passed)
├── 02_gpu_kernels/            # Mod 2 本地 .py 脚本 + test_mod2.py (15 passed)
├── 03_distributed/            # Mod 3 本地 .py 脚本 + test_mod3.py (8 passed)
├── 04_inference_opt/          # Mod 4 [推理重点] 本地 .py 脚本 + test_mod4.py (19 passed) + README.md
└── 05_training_rl/            # Mod 5 本地 .py 脚本 + test_mod5.py (8 passed) + RTX 6000 配方手册
```

---

## 本地 `.py` 回归脚本与测试索引（60 项 `pytest` 全通过）

| 模块目录 | 本地 `.py` 实验脚本 | 单元测试 | 对应说明型 Notebook |
| :--- | :--- | :---: | :--- |
| **`01_llm_quant/`** | `lab1_1_roofline_calculator.py`, `lab1_2_modern_transformer_blocks.py` | `test_mod1.py` (10) | `01_1`, `01_2` |
| **`02_gpu_kernels/`** | `lab2_1_online_softmax_flash_attn.py`, `lab2_2_triton_fused_softmax_rmsnorm_gpu.py`, `lab2_3_torch_compile_cuda_graph_gpu.py` | `test_mod2.py` (15) | `02_1`, `02_2` |
| **`03_distributed/`** | `lab3_1_tensor_sequence_parallel_sim.py`, `lab3_2_pipeline_1f1b_and_zero_sim.py`, `lab3_3_nccl_collectives_gpu.py` | `test_mod3.py` (8) | `03_1`, `03_2`, `03_3` (RTX 6000) |
| **`04_inference_opt/`** | `lab4_1`..`lab4_5`, `rtx_pro_6000_vllm_sglang_bench.py`, `colab_inference_quickstart.py` (详见 [`04_inference_opt/README.md`](./04_inference_opt/README.md)) | `test_mod4.py` (19) | `04_1`..`04_6`, `04_7` (RTX 6000) |
| **`05_training_rl/`** | `lab5_1_lora_qlora_and_ckpt.py`, `lab5_2_grpo_rl_post_training.py`, `train_fsdp2_grpo_gpu.py`, `lab5_3_rtx_pro_6000_training_recipe.md` | `test_mod5.py` (8) | `05_1`, `05_2` (RTX 6000) |
