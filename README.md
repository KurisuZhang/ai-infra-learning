# AI Infra Interactive Learning Platform (2025–2026)

一套专为 **CS/ML 背景学习者从经典 DL 跃迁至 2025–2026 现代大模型基础设施（AI Infrastructure）** 打造的**交互式理论 + 可视化模拟器 + Colab Ultra / RTX PRO 6000 实战 Notebook 全栈学习平台**，重点聚焦 **LLM 推理系统与极致优化（Module 4）**。

---

## 仓库全景结构

```text
ai-infra-learning/
├── web/                  # 交互式前端学习平台 (Vite + React + TS + Tailwind + KaTeX)
│   └── src/
│       ├── data/modules/ # 5 大技术模块共 19 节深度课程 (Module 4 推理优化占 7 节!)
│       ├── simulators/   # 10 个零后端实时交互模拟器 (Roofline / FlashAttn / Batching / PagedRadix / Quant / SpecDec / PD+MoE...)
│       └── pages/        # HomePage / LessonPage / PlaygroundHub / LabsGuide / SourceAuditMatrix
├── labs/
│   ├── notebooks/        # ★ 16 份单文件独立、预执行可视化说明型 Jupyter Notebooks
│   │   └── README.md     #   13 份 Colab Ultra 一键 Open in Colab + 3 份 RTX PRO 6000 (96GB) 专属
│   ├── tools/            # Notebook Linter + /tmp 隔离冷启动校验器 & Jupytext py:percent 源码
│   ├── 01_llm_quant/     # Mod 1 本地 .py 回归实验 + test_mod1.py (10 pytest)
│   ├── 02_gpu_kernels/   # Mod 2 本地 .py 回归实验 + test_mod2.py (15 pytest)
│   ├── 03_distributed/   # Mod 3 本地 .py 回归实验 + test_mod3.py (8 pytest)
│   ├── 04_inference_opt/ # Mod 4 [推理重点] 本地 .py 回归实验 + test_mod4.py (19 pytest)
│   └── 05_training_rl/   # Mod 5 本地 .py 回归实验 + test_mod5.py (8 pytest) + RTX 6000 配方
└── docs/
    ├── source-audit.md   # 18 份精选/淘汰 AI-Infra 学习资料全景深度审计报告 (8 份初审 + 10 份 2025-2026 前沿补充)
    └── source-audit.json # 供前端虚拟模块直连加载的结构化审计数据
```

---

## 快速开始 (Quick Start)

### 1. 启动交互式学习网站 (`web/`)

```bash
cd web
npm install
npm run dev
# 浏览器打开 http://localhost:5173
```

核心体验：
- **19 节深度课程 + 10 个实时交互模拟器**（支持亮色纸面 / 暗色护眼双主题、全局 `⌘K` 检索、KaTeX 公式、交互式自测题与进度持久化）。
- **18 份学习资料审计矩阵 (`AuditMatrixPage`)**：多维筛选「精选主干 / 重磅补充 / 局部精读 / 过时剔除」，直达每模块最优阅读与实验路径。

### 2. 一键运行 16 份说明型 Jupyter Notebooks (`labs/notebooks/`)

完整索引与 **`Open in Colab`** 徽章见 **[`labs/notebooks/README.md`](./labs/notebooks/README.md)**：
- **13 份 Google Colab Ultra (L4 / A100 40GB) 原生实验**：点击 `Open in Colab` 即可在云端 GPU 零配置运行（内置 Cell 1 自动硬件探测、不重装 `torch`、真实 `Qwen/Qwen2.5-0.5B` 离群激活与量化验证、Colab `#@param` 零代码消融面板、内嵌 `matplotlib` 多联图与自动 `assert` 校验）。
- **3 份 NVIDIA RTX PRO 6000 (96GB Blackwell, SM120) 专属实验**：
  - [`03_3_nccl_collectives_rtx6000.ipynb`](./labs/notebooks/03_3_nccl_collectives_rtx6000.ipynb) — 多卡 NCCL 集合通信 `BusBW` 实测
  - [`04_7_rtx_pro_6000_96gb_serving_playbook.ipynb`](./labs/notebooks/04_7_rtx_pro_6000_96gb_serving_playbook.ipynb) — 单卡 96GB `70B-FP8 / SM120 NVFP4` 高并发 vLLM V1 / SGLang 实战手册
  - [`05_2_fsdp2_grpo_verl_rtx6000.ipynb`](./labs/notebooks/05_2_fsdp2_grpo_verl_rtx6000.ipynb) — 单卡 96GB `32B QLoRA + vLLM Sleep Mode` 与 `verl` / PyTorch FSDP2 GRPO 配方

### 3. 本地 Mac / CPU 回归测试与隔离冷启动验证 (`labs/`)

```bash
cd labs
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# 1) 运行 5 大模块全部 60 项自动化数值单元测试 (~2 秒)
.venv/bin/pytest -v

# 2) 在 /tmp 隔离目录冷启动验证全部 16 份独立 Notebook
.venv/bin/python tools/validate_notebooks.py notebooks/*.ipynb
```
