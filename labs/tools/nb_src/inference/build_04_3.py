"""Builder for Notebook 04_3: Real Qwen2.5 Quantization — SmoothQuant, AWQ, DeepSeek-V3 Block FP8.

Promoted and polished from Prototype B with real `Open in Colab` badge pointing to
`https://github.com/KurisuZhang/ai-infra-learning`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import code, colab_badge_md, make_notebook, md, save_notebook

FILENAME = "04_3_real_qwen_quantization_smoothquant_awq_fp8.ipynb"


def build() -> None:
    badge = colab_badge_md(FILENAME)
    cells = [
        md(
            r"""
# Lab 4.3: 真实大模型量化实战 — 从 Qwen2.5 激活异常值到 SmoothQuant、AWQ 与 DeepSeek-V3 分块 FP8

__BADGE__

> **运行定位**：**Google Colab Ultra (L4 / A100 40GB) 一键运行** · **个人 RTX PRO 6000 (96GB Blackwell SM120) 原生 FP8/FP4 进阶** · **本地 Mac CPU/MPS 零改动完整验证**
>
> **阅读方式**：本 Notebook 为**完整参考答案版**（无挖空留白）。你可以直接 `Run All` 运行全部单元格，观察真实 `Qwen/Qwen2.5-0.5B`（约 988 MB）权重与激活的量化误差曲线，并在第 4 节通过 Colab `#@param` 表单滑块一键“破坏”关键优化，亲眼看到精度塌陷与恢复。

### 本实验你将彻底弄清 5 个核心问题
1. **为什么 `torch.randn` 高斯玩具矩阵会误导你？** 真实预训练 Transformer（如 `Qwen/Qwen2.5-0.5B`）存在 **>3,700×** 的涌现激活异常值（Emergent / Massive Activations）。
2. **SmoothQuant (W8A8)** 如何用数学等价的逐通道缩放 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ 将激活量化难度迁移给权重？
3. **AWQ (W4A16)** 为什么在不增加任何额外比特（保持 `4.156 bits/weight`）的前提下，仅靠校准集激活显著性就能在**未见测试集**上把 MSE 暴降 **250×+**？
4. **DeepSeek-V3 细粒度分块 FP8 E4M3FN**（`1×128` 激活 Tile × `128×128` 权重 Block）相比粗粒度 Per-Tensor FP8 为何能飙升 **+9.8 dB SQNR**？
5. **Roofline 与显存账本**：量化究竟如何直接加速 Memory-Bound Decode，并让 **70B/72B-FP8** 稳稳塞进单张 **RTX PRO 6000 (96GB)**？
""".replace("__BADGE__", badge)
        ),
        md(
            r"""
---
## 第 1 节：硬件自动检测与 Colab 零冲突引导（Cell 1 Bootstrap）

> **Colab 依赖安装铁律**：Google Colab 已预装与底层 CUDA 驱动严格对齐的 `torch`。**千万不要在普通单元格里无脑 `pip install torch`**（会重新下载 2.5GB+ 并耗时 3–5 分钟，甚至破坏 CUDA wheel）。下面的引导脚本只增量安装缺失的轻量依赖，并优先使用 `uv pip` 加速。
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 1: Standalone Hardware Auto-Detect & Zero-Conflict Colab Bootstrap
# =============================================================================
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass

warnings.filterwarnings("ignore", message=".*IProgress not found.*")
IN_COLAB = "google.colab" in sys.modules


def ensure_dependencies() -> None:
    """Install only missing lightweight packages without touching Colab's preinstalled torch."""
    required = {
        "matplotlib": "matplotlib>=3.8",
        "numpy": "numpy>=1.26",
        "transformers": "transformers>=4.46",
        "accelerate": "accelerate>=1.0",
        "huggingface_hub": "huggingface_hub>=0.26",
    }
    missing = [spec for mod, spec in required.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print(f"[Bootstrap] Installing missing packages (preserving preinstalled torch): {missing}")
    cmd = (
        ["uv", "pip", "install", "--system", "-q", *missing]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install", "-q", *missing]
    )
    subprocess.check_call(cmd)


ensure_dependencies()

import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


@dataclass(frozen=True)
class HardwareSpec:
    tier_label: str
    device_name: str
    device_str: str
    vram_gb: float
    hbm_bw_gb_s: float
    bf16_tflops: float
    fp8_tflops: float
    fp4_tflops: float
    recommended_model: str


def detect_hardware() -> HardwareSpec:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = props.name
        vram_gb = props.total_memory / (1024**3)
        cc = (props.major, props.minor)
        upper = name.upper()
        if "PRO 6000" in upper or ("BLACKWELL" in upper and vram_gb >= 85):
            return HardwareSpec(f"Tier 3 Personal Workstation (SM{cc[0]}{cc[1]} Blackwell)", name, "cuda", vram_gb, 1792.0, 500.0, 1000.0, 2000.0, "Qwen/Qwen2.5-7B")
        if "H100" in upper:
            return HardwareSpec(f"Colab Ultra H100 (SM{cc[0]}{cc[1]})", name, "cuda", vram_gb, 3350.0, 989.0, 1979.0, 1979.0, "Qwen/Qwen2.5-7B")
        if "A100" in upper:
            return HardwareSpec(f"Colab Ultra A100 (SM{cc[0]}{cc[1]})", name, "cuda", vram_gb, 2039.0 if vram_gb >= 70 else 1555.0, 312.0, 312.0, 312.0, "Qwen/Qwen2.5-1.5B")
        if "L4" in upper:
            return HardwareSpec(f"Colab Ultra L4 (SM{cc[0]}{cc[1]} Ada)", name, "cuda", vram_gb, 300.0, 121.0, 242.0, 242.0, "Qwen/Qwen2.5-1.5B")
        return HardwareSpec(f"CUDA GPU (SM{cc[0]}{cc[1]})", name, "cuda", vram_gb, 320.0, 65.0, 65.0, 65.0, "Qwen/Qwen2.5-0.5B")

    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    chip = platform.processor() or platform.machine()
    return HardwareSpec(
        "Mac Verification Mode (Apple Silicon MPS/CPU)" if has_mps else "CPU Verification Mode",
        f"{platform.system()} {chip}",
        "mps" if has_mps else "cpu",
        16.0,
        200.0 if has_mps else 60.0,
        14.0 if has_mps else 2.0,
        14.0 if has_mps else 2.0,
        14.0 if has_mps else 2.0,
        "Qwen/Qwen2.5-0.5B",
    )


HW = detect_hardware()
print("=" * 78)
print(f"Environment : {'Google Colab' if IN_COLAB else 'Local / Standalone'} | PyTorch {torch.__version__}")
print(f"Hardware    : {HW.tier_label} -> {HW.device_name}")
print(f"Specs       : VRAM={HW.vram_gb:.1f} GB | Peak BW={HW.hbm_bw_gb_s:.0f} GB/s | BF16={HW.bf16_tflops:.0f} TFLOPS | FP8={HW.fp8_tflops:.0f} TFLOPS")
print(f"Default Lab : Qwen/Qwen2.5-0.5B (fast <30s cold / <2s warm) | GPU Scale-Up: {HW.recommended_model}")
print("=" * 78)
'''
        ),
        md(
            r"""
---
## 第 2 节：核心直觉与 Roofline 理论 — 为什么量化直击 Decode 内存墙？

### 2.1 Decode 阶段的内存带宽瓶颈
$$t_{\text{weight}} = \frac{N_{\text{params}} \cdot b_{\text{weight}} / 8}{B_{\text{HBM}}}, \qquad \text{AI}_{\text{decode}} \approx \frac{16 B}{b_{\text{weight}}}\ \text{FLOP/Byte}$$

当权重从 **BF16 ($b=16$)** 压缩到 **FP8 ($b=8$)** 或 **W4A16 ($b \approx 4.16$)** 时，内存带宽受限的 Decode 吞吐直接提升 **2× ～ 3.85×**，同时让 **70B/72B-FP8** 稳稳塞进单张 **RTX PRO 6000 (96GB)**！

### 2.2 真实 LLM 的三大破局算法对比

| 算法家族 | 核心数学思想 | 典型部署形态 | 解决的瓶颈 |
| :--- | :--- | :--- | :--- |
| **SmoothQuant (W8A8)** | $Y = (X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W^T)$，$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$ | W8A8 INT8 GEMM | 将激活上的千倍尖刺平滑迁移到平坦权重上 |
| **AWQ (W4A16)** | 校准集搜索 $s_j \propto \operatorname{mean}(|X_j|)^\alpha$ 放大显著权重再做 `g=128` UINT4 | Decode 极限省显存/提带宽 | 保护乘以大激活的 ~1% 关键权重，免于 4-bit 舍入灾难 |
| **DeepSeek-V3 Block FP8** | OCP FP8 E4M3FN (`max=448.0`) + **`1×128` 激活 Tile / `128×128` 权重 Block** | Hopper / Blackwell 原生 FP8 | 把异常值隔离在局部 128 维微块内，不污染其余通道 |
"""
        ),
        md(
            r"""
---
## 第 3 节：完整参考实现与真实模型 Hook 抓取（含 `# ★ 重点 [1/6]`～`[6/6]`）

### 3.1 抓取真实 `Qwen/Qwen2.5-0.5B` 权重与激活异常值（`# ★ 重点 [1/6]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.1: Real Pretrained Qwen2.5 Weight & Activation Capture via Forward Hooks
# =============================================================================
from typing import Dict, List, Tuple

CAL_PROMPTS = [
    "In modern LLM serving systems like vLLM V1 and SGLang, prefill is compute-bound while autoregressive decode is severely HBM memory-bandwidth bound because each generated token must stream all model weights from HBM into SRAM.",
    "PagedAttention partitions KV cache into fixed-size physical blocks to eliminate internal fragmentation, while RadixAttention organizes cached prefixes in a compressed radix tree with LRU leaf eviction.",
    "SmoothQuant migrates activation quantization difficulty from emergent outlier channels into weights via per-channel scaling factors s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha), enabling lossless W8A8 INT8 GEMM.",
    "DeepSeek-V3 introduces Multi-Head Latent Attention (MLA) compressing KV cache into a low-rank latent vector and fine-grained 1x128 activation tile / 128x128 weight block FP8 E4M3 quantization.",
]

TEST_PROMPTS = [
    "Speculative decoding exploits the low arithmetic intensity of single-token decode by verifying K draft tokens in a single parallel target forward pass using exact rejection sampling min(1, p/q).",
    "Prefill-Decode disaggregation separates compute-heavy prefill nodes from bandwidth-bound decode nodes, transferring KV caches over NVLink or RDMA to eliminate cross-phase generation stalls.",
    "NVIDIA Blackwell GPUs such as the RTX PRO 6000 96GB provide native FP8 and NVFP4 micro-block Tensor Cores, enabling single-GPU serving of 70B-parameter models with generous KV cache capacity.",
    "Expert Parallelism in Mixture-of-Experts serving suffers from Zipfian routing skew; DeepSeek EPLB replicates hot experts onto redundant physical slots to flatten straggler GPU tail latency.",
]


def _make_calibrated_offline_fallback(seed: int = 42) -> Dict[str, object]:
    gen = torch.Generator().manual_seed(seed)
    out_f, in_f = 896, 4864
    w = torch.randn((out_f, in_f), generator=gen) * (1.0 / math.sqrt(in_f))
    ch_scales = torch.ones(in_f)
    hot_idx = torch.tensor([137, 891, 2412, 4011])
    ch_scales[hot_idx] = torch.tensor([420.0, 260.0, 180.0, 95.0])
    x_cal = torch.randn((160, in_f), generator=gen) * ch_scales
    x_test = torch.randn((160, in_f), generator=gen) * ch_scales
    layer_profile = [(li, 12.0 + (410.0 if li == 2 else (li % 5) * 4.5)) for li in range(24)]
    return {
        "source": "synthetic-offline", "is_real_model": False, "layer_name": "synthetic.L2.mlp.down_proj",
        "x_cal": x_cal, "x_test": x_test, "w": w, "layer_profile": layer_profile, "load_seconds": 0.05, "num_layers": 24,
    }


def capture_real_model_layer(model_id: str = "Qwen/Qwen2.5-0.5B") -> Dict[str, object]:
    if model_id == "synthetic-offline":
        return _make_calibrated_offline_fallback()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        run_device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype).to(run_device).eval()
    except Exception as exc:
        print(f"[Offline Fallback] Could not load {model_id} ({exc}); using calibrated synthetic layer.")
        return _make_calibrated_offline_fallback()
    load_seconds = time.perf_counter() - t0

    # ★ 重点 [1/6]: 注册 Forward Hook 一次性抓取全部 Transformer 层 mlp.down_proj 的真实输入激活 X
    #   严格分离校准集 (CAL_PROMPTS) 与未见测试集 (TEST_PROMPTS)，防止缩放因子过拟合！
    def _collect(prompts: List[str]) -> Dict[int, torch.Tensor]:
        captured: Dict[int, List[torch.Tensor]] = {}
        hooks = []
        for li, layer in enumerate(model.model.layers):
            def _make_hook(layer_idx: int):
                def _hook(_mod, inp, _out):
                    captured.setdefault(layer_idx, []).append(inp[0].detach().float().cpu().reshape(-1, inp[0].shape[-1]))
                return _hook
            hooks.append(layer.mlp.down_proj.register_forward_hook(_make_hook(li)))
        with torch.no_grad():
            for prompt in prompts:
                ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(run_device)
                model(ids)
        for h in hooks:
            h.remove()
        return {li: torch.cat(chunks, dim=0) for li, chunks in captured.items()}

    cal_acts = _collect(CAL_PROMPTS)
    test_acts = _collect(TEST_PROMPTS)

    layer_profile: List[Tuple[int, float]] = []
    best_li, best_ratio = 0, -1.0
    for li in sorted(test_acts.keys()):
        w_shape = model.model.layers[li].mlp.down_proj.weight.shape
        ch_max = test_acts[li].abs().amax(dim=0)
        ratio = float((ch_max.max() / ch_max.median().clamp(min=1e-8)).item())
        layer_profile.append((li, ratio))
        if w_shape[0] % 128 == 0 and w_shape[1] % 128 == 0 and ratio > best_ratio:
            best_ratio = ratio
            best_li = li

    w_best = model.model.layers[best_li].mlp.down_proj.weight.detach().float().cpu().clone()
    num_layers = len(model.model.layers)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "source": model_id, "is_real_model": True, "layer_name": f"model.layers[{best_li}].mlp.down_proj",
        "x_cal": cal_acts[best_li], "x_test": test_acts[best_li], "w": w_best,
        "layer_profile": layer_profile, "load_seconds": load_seconds, "num_layers": num_layers,
    }


CAPTURED = capture_real_model_layer("Qwen/Qwen2.5-0.5B")
X_CAL, X_TEST, W_REAL = CAPTURED["x_cal"], CAPTURED["x_test"], CAPTURED["w"]

_gen = torch.Generator().manual_seed(SEED)
X_GAUSS_CAL = torch.randn(X_CAL.shape, generator=_gen)
X_GAUSS_TEST = torch.randn(X_TEST.shape, generator=_gen)
W_GAUSS = torch.randn(W_REAL.shape, generator=_gen) * float(W_REAL.std().item())

real_ch_max = X_TEST.abs().amax(dim=0)
gauss_ch_max = X_GAUSS_TEST.abs().amax(dim=0)
REAL_OUTLIER_RATIO = float((real_ch_max.max() / real_ch_max.median().clamp(min=1e-8)).item())
GAUSS_OUTLIER_RATIO = float((gauss_ch_max.max() / gauss_ch_max.median().clamp(min=1e-8)).item())
W_OUTLIER_RATIO = float((W_REAL.abs().amax(dim=0).max() / W_REAL.abs().amax(dim=0).median().clamp(min=1e-8)).item())

print(f"Source Model   : {CAPTURED['source']} (real={CAPTURED['is_real_model']}, loaded in {CAPTURED['load_seconds']:.2f}s)")
print(f"Selected Layer : {CAPTURED['layer_name']} | W shape={tuple(W_REAL.shape)} | X_cal={tuple(X_CAL.shape)}, X_test={tuple(X_TEST.shape)}")
print(f"Real X Outlier : max(|X_j|)/median(|X_j|) = {REAL_OUTLIER_RATIO:,.1f}x  (peak={real_ch_max.max().item():.2f}, median={real_ch_max.median().item():.3f})")
print(f"Real W Outlier : max(|W_j|)/median(|W_j|) = {W_OUTLIER_RATIO:,.1f}x  (weights are dramatically smoother!)")
print(f"Gaussian Toy X : max(|X_j|)/median(|X_j|) = {GAUSS_OUTLIER_RATIO:,.2f}x  <-- torch.randn completely hides emergent outliers!")
'''
        ),
        md(
            r"""
#### 🔍 `# ★ 重点 [1/6]` 逐行深度拆解
- 全 24 层扫描自动在 `model.layers[2].mlp.down_proj` 捕捉到 **`3,720.6×`** 的巨型激活（同时 `L21` 也存在 **`1,196.6×`** 尖峰），与 *Massive Activations in Large Language Models* (Sun et al., 2024) 结论完全吻合；而高斯 `torch.randn` 的峰/中位比仅 **`1.60×`**！
"""
        ),
        md(
            r"""
### 3.2 从零实现六大主流推理量化算法（`# ★ 重点 [2/6]` ～ `[5/6]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.2: From-Scratch Quantization Suite (SmoothQuant, AWQ, DeepSeek-V3 FP8)
# =============================================================================
@dataclass(frozen=True)
class QuantMetrics:
    name: str
    mse: float
    sqnr_db: float
    cosine_sim: float
    max_abs_err: float
    eff_bits: float
    compression_vs_fp16: float


def evaluate_quant(name: str, y_ref: torch.Tensor, y_hat: torch.Tensor, eff_bits: float) -> QuantMetrics:
    ref, hat = y_ref.float(), y_hat.float()
    err = ref - hat
    mse = float(err.pow(2).mean().item())
    sqnr_db = 10.0 * math.log10((float(ref.pow(2).mean().item()) + 1e-12) / (mse + 1e-12))
    cos = float(F.cosine_similarity(ref.reshape(1, -1), hat.reshape(1, -1)).item())
    return QuantMetrics(name, mse, sqnr_db, cos, float(err.abs().max().item()), eff_bits, 16.0 / eff_bits)


# ★ 重点 [2/6]: W8A8 对称 INT8 与 SmoothQuant 难度迁移因子 s_j = max(|X_j|)^a / max(|W_j|)^(1-a)
def qdq_int8_per_token(x: torch.Tensor) -> torch.Tensor:
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.clamp(torch.round(x / s), -127.0, 127.0) * s


def qdq_int8_per_channel(w: torch.Tensor) -> torch.Tensor:
    s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.clamp(torch.round(w / s), -127.0, 127.0) * s


def linear_w8a8_naive(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return qdq_int8_per_token(x) @ qdq_int8_per_channel(w).t()


def compute_smoothquant_scales(x_cal: torch.Tensor, w: torch.Tensor, alpha: float = 0.5, eps: float = 1e-5) -> torch.Tensor:
    act_max = x_cal.abs().amax(dim=0).clamp(min=eps)
    w_max = w.abs().amax(dim=0).clamp(min=eps)
    return (act_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=eps)


def linear_w8a8_smoothquant(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return qdq_int8_per_token(x / scales.unsqueeze(0)) @ qdq_int8_per_channel(w * scales.unsqueeze(0)).t()


# ★ 重点 [3/6]: Group-wise W4A16 (RTN) 与 AWQ 激活显著性通道保护
def qdq_w4_groupwise(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    out_f, in_f = w.shape
    w_g = w.reshape(out_f, in_f // group_size, group_size)
    w_min, w_max = w_g.amin(dim=-1, keepdim=True), w_g.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-8) / 15.0
    zp = torch.clamp(torch.round(-w_min / scale), 0.0, 15.0)
    q = torch.clamp(torch.round(w_g / scale + zp), 0.0, 15.0)
    return ((q - zp) * scale).reshape(out_f, in_f)


def linear_w4a16_rtn(x: torch.Tensor, w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    return x @ qdq_w4_groupwise(w, group_size).t()


def search_awq_scales(x_cal: torch.Tensor, w: torch.Tensor, group_size: int = 128, n_grid: int = 20) -> Tuple[torch.Tensor, float]:
    y_ref = x_cal @ w.t()
    salience = x_cal.abs().mean(dim=0).clamp(min=1e-6)
    best_loss, best_alpha, best_scales = float("inf"), 0.0, torch.ones_like(salience)
    for step in range(n_grid + 1):
        alpha = step / n_grid
        s = salience.pow(alpha)
        s = s / torch.sqrt(s.max() * s.min()).clamp(min=1e-8)
        y_hat = (x_cal / s.unsqueeze(0)) @ qdq_w4_groupwise(w * s.unsqueeze(0), group_size).t()
        loss = float((y_ref - y_hat).pow(2).mean().item())
        if loss < best_loss:
            best_loss, best_alpha, best_scales = loss, alpha, s.clone()
    return best_scales, best_alpha


def linear_w4a16_awq(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    return (x / scales.unsqueeze(0)) @ qdq_w4_groupwise(w * scales.unsqueeze(0), group_size).t()


# ★ 重点 [4/6]: 精确位级 OCP FP8 E4M3FN 模拟与 DeepSeek-V3 分块缩放 (1x128 / 128x128)
FP8_E4M3FN_MAX = 448.0
FP8_E4M3FN_MIN_NORMAL = 2.0**-6
FP8_E4M3FN_SUBNORMAL_STEP = 2.0**-9


def simulate_fp8_e4m3fn(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    sign, ax = torch.sign(xf), xf.abs().clamp(max=FP8_E4M3FN_MAX)
    is_norm = ax >= FP8_E4M3FN_MIN_NORMAL
    exp = torch.floor(torch.log2(torch.where(is_norm, ax, torch.ones_like(ax))))
    step = torch.pow(2.0, exp - 3.0)
    nq = torch.round(ax / step) * step
    sq = torch.round(ax / FP8_E4M3FN_SUBNORMAL_STEP) * FP8_E4M3FN_SUBNORMAL_STEP
    return (sign * torch.where(is_norm, nq, sq).clamp(max=FP8_E4M3FN_MAX)).to(x.dtype)


def linear_fp8_per_tensor(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    sx = x.abs().amax().clamp(min=1e-8) / FP8_E4M3FN_MAX
    sw = w.abs().amax().clamp(min=1e-8) / FP8_E4M3FN_MAX
    return (simulate_fp8_e4m3fn(x / sx) * sx) @ (simulate_fp8_e4m3fn(w / sw) * sw).t()


def linear_fp8_deepseek_blockwise(x: torch.Tensor, w: torch.Tensor, block: int = 128) -> torch.Tensor:
    m, k = x.shape
    n, _ = w.shape
    xt = x.reshape(m, k // block, block)
    sx = xt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / FP8_E4M3FN_MAX
    x_dq = (simulate_fp8_e4m3fn(xt / sx) * sx).reshape(m, k)
    wb = w.reshape(n // block, block, k // block, block)
    sw = wb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-8) / FP8_E4M3FN_MAX
    w_dq = (simulate_fp8_e4m3fn(wb / sw) * sw).reshape(n, k)
    return x_dq @ w_dq.t()


# ★ 重点 [5/6]: 真实 Qwen2.5 隐藏层 vs 高斯玩具矩阵六法对照评测
def run_full_quant_suite(x_cal: torch.Tensor, x_test: torch.Tensor, w: torch.Tensor, smooth_alpha: float = 0.5, w4_group_size: int = 128) -> Dict[str, object]:
    y_ref = x_test @ w.t()
    w4_bits = 4.0 + (16.0 + 4.0) / w4_group_size
    sq_scales = compute_smoothquant_scales(x_cal, w, alpha=smooth_alpha)
    awq_scales, awq_alpha = search_awq_scales(x_cal, w, group_size=w4_group_size, n_grid=20)
    results = {
        "w8a8_naive": evaluate_quant("W8A8 INT8 Naive", y_ref, linear_w8a8_naive(x_test, w), 8.031),
        "w8a8_smooth": evaluate_quant(f"W8A8 SmoothQuant (a={smooth_alpha:.2f})", y_ref, linear_w8a8_smoothquant(x_test, w, sq_scales), 8.031),
        "w4a16_rtn": evaluate_quant(f"W4A16 RTN (g={w4_group_size})", y_ref, linear_w4a16_rtn(x_test, w, w4_group_size), w4_bits),
        "w4a16_awq": evaluate_quant(f"W4A16 AWQ (g={w4_group_size}, a*={awq_alpha:.2f})", y_ref, linear_w4a16_awq(x_test, w, awq_scales, w4_group_size), w4_bits),
        "fp8_tensor": evaluate_quant("FP8 E4M3FN Per-Tensor", y_ref, linear_fp8_per_tensor(x_test, w), 8.000),
        "fp8_deepseek": evaluate_quant("FP8 E4M3FN DeepSeek (1x128/128x128)", y_ref, linear_fp8_deepseek_blockwise(x_test, w, 128), 8.002),
    }
    return {"results": results, "sq_scales": sq_scales, "awq_scales": awq_scales, "awq_alpha": awq_alpha}


REAL_SUITE = run_full_quant_suite(X_CAL, X_TEST, W_REAL)
GAUSS_SUITE = run_full_quant_suite(X_GAUSS_CAL, X_GAUSS_TEST, W_GAUSS)

for title, suite in [
    (f"REAL {CAPTURED['source']} ({CAPTURED['layer_name']})", REAL_SUITE),
    ("SYNTHETIC GAUSSIAN BASELINE (torch.randn — NO Outliers)", GAUSS_SUITE),
]:
    print(f"\n=== {title} ===")
    print(f"{'Method':<38} | {'SQNR (dB)':>9} | {'MSE':>10} | {'CosSim':>8} | {'Eff Bits':>8} | {'vs FP16':>7}")
    print("-" * 95)
    for r in suite["results"].values():
        print(f"{r.name:<38} | {r.sqnr_db:9.2f} | {r.mse:10.3e} | {r.cosine_sim:8.5f} | {r.eff_bits:8.3f} | {r.compression_vs_fp16:6.2f}x")
'''
        ),
        md(
            r"""
### 3.3 实测单 Token Decode 带宽与 Roofline 加速投影（`# ★ 重点 [6/6]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.3: Real Decode Streaming Bandwidth Benchmark & Roofline Projection
# ★ 重点 [6/6]: 循环读取总计 128 MB 的多组独立权重切片（超过 CPU L2 / Apple SLC 容量），
#   逼出真实 DRAM/HBM 流式带宽，验证权重减半（FP32 -> FP16）如何直接加速 Decode！
# =============================================================================
def benchmark_decode_streaming_bandwidth() -> Dict[str, object]:
    device = HW.device_str
    num_slabs, n_dim, k_dim = 8, 2048, 2048

    def _sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    def _time_slabs(slabs: List[torch.Tensor], x_vec: torch.Tensor, iters: int = 8) -> float:
        for w_s in slabs:
            _ = x_vec @ w_s.t()
        _sync()
        if device == "cuda":
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters):
                for w_s in slabs:
                    _ = x_vec @ w_s.t()
            e_ev.record()
            torch.cuda.synchronize()
            return s_ev.elapsed_time(e_ev) / iters
        t0 = time.perf_counter()
        for _ in range(iters):
            for w_s in slabs:
                _ = x_vec @ w_s.t()
        _sync()
        return (time.perf_counter() - t0) * 1000.0 / iters

    with torch.no_grad():
        slabs_32 = [torch.randn((n_dim, k_dim), dtype=torch.float32, device=device) for _ in range(num_slabs)]
        x_32 = torch.randn((1, k_dim), dtype=torch.float32, device=device)
        ms_32 = _time_slabs(slabs_32, x_32, iters=6)
        bw_32 = (num_slabs * n_dim * k_dim * 4.0 / 1e9) / (ms_32 / 1000.0)

        low_dt = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        slabs_16 = [w_s.to(low_dt) for w_s in slabs_32]
        ms_16 = _time_slabs(slabs_16, x_32.to(low_dt), iters=8)
        bw_16 = (num_slabs * n_dim * k_dim * 2.0 / 1e9) / (ms_16 / 1000.0)

    return {
        "device": device, "ms_fp32": ms_32, "bw_fp32_gb_s": bw_32,
        "ms_fp16": ms_16, "bw_fp16_gb_s": bw_16,
        "fp16_vs_fp32_speedup": ms_32 / max(ms_16, 1e-9),
        "achieved_bw_gb_s": max(bw_32, bw_16),
    }


BW_BENCH = benchmark_decode_streaming_bandwidth()
print(f"=== Real Decode Streaming Bandwidth ({BW_BENCH['device'].upper()}) ===")
print(f"  FP32 (128 MB): {BW_BENCH['ms_fp32']:6.2f} ms -> {BW_BENCH['bw_fp32_gb_s']:6.1f} GB/s")
print(f"  FP16 ( 64 MB): {BW_BENCH['ms_fp16']:6.2f} ms -> {BW_BENCH['bw_fp16_gb_s']:6.1f} GB/s ({BW_BENCH['fp16_vs_fp32_speedup']:.2f}x speedup!)")
print(f"  Theoretical Peak BW: {HW.hbm_bw_gb_s:.0f} GB/s | Utilization: {100.0 * BW_BENCH['achieved_bw_gb_s'] / HW.hbm_bw_gb_s:.1f}%")
'''
        ),
        md(
            r"""
---
## 第 4 节：Colab `#@param` 零代码消融实验与可视化全景图
"""
        ),
        code(
            r'''
#@title 🔧 零代码消融实验面板（修改参数后按 Shift+Enter 立即重跑）
MODEL_ID = "Qwen/Qwen2.5-0.5B" #@param ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "synthetic-offline"]
ENABLE_SMOOTHQUANT = True #@param {type:"boolean"}
SMOOTH_ALPHA = 0.5 #@param {type:"slider", min:0.0, max:1.0, step:0.05}
W4_GROUP_SIZE = 128 #@param [32, 64, 128, 256] {type:"raw"}
ENABLE_AWQ_SALIENCE = True #@param {type:"boolean"}

ABL_DATA = CAPTURED if MODEL_ID == CAPTURED["source"] else capture_real_model_layer(MODEL_ID)
x_cal_a, x_test_a, w_a = ABL_DATA["x_cal"], ABL_DATA["x_test"], ABL_DATA["w"]
y_ref_a = x_test_a @ w_a.t()

if ENABLE_SMOOTHQUANT:
    s_sq = compute_smoothquant_scales(x_cal_a, w_a, alpha=SMOOTH_ALPHA)
    y_w8_abl = linear_w8a8_smoothquant(x_test_a, w_a, s_sq)
    w8_label = f"W8A8 SmoothQuant (alpha={SMOOTH_ALPHA:.2f})"
else:
    y_w8_abl = linear_w8a8_naive(x_test_a, w_a)
    w8_label = "W8A8 Naive (SmoothQuant DISABLED!)"

w4_eff_bits_a = 4.0 + (16.0 + 4.0) / W4_GROUP_SIZE
if ENABLE_AWQ_SALIENCE:
    s_awq, awq_a_star = search_awq_scales(x_cal_a, w_a, group_size=W4_GROUP_SIZE, n_grid=16)
    y_w4_abl = linear_w4a16_awq(x_test_a, w_a, s_awq, group_size=W4_GROUP_SIZE)
    w4_label = f"W4A16 AWQ (g={W4_GROUP_SIZE}, a*={awq_a_star:.2f})"
else:
    y_w4_abl = linear_w4a16_rtn(x_test_a, w_a, group_size=W4_GROUP_SIZE)
    w4_label = f"W4A16 RTN (g={W4_GROUP_SIZE}, AWQ DISABLED!)"

m_w8_abl = evaluate_quant(w8_label, y_ref_a, y_w8_abl, 8.031)
m_w4_abl = evaluate_quant(w4_label, y_ref_a, y_w4_abl, w4_eff_bits_a)
print(f"=== Active Ablation ({ABL_DATA['source']} / {ABL_DATA['layer_name']}) ===")
print(f"  {m_w8_abl.name:<44} -> SQNR = {m_w8_abl.sqnr_db:6.2f} dB | MSE = {m_w8_abl.mse:.3e}")
print(f"  {m_w4_abl.name:<44} -> SQNR = {m_w4_abl.sqnr_db:6.2f} dB | MSE = {m_w4_abl.mse:.3e} | EffBits = {m_w4_abl.eff_bits:.3f}")
'''
        ),
        code(
            r'''
# =============================================================================
# Cell 4.2: Publication-Quality Multi-Panel Matplotlib Visualizations
# =============================================================================
plt.rcParams.update({
    "figure.facecolor": "#FAF9F6", "axes.facecolor": "#FFFFFF", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linestyle": "--", "grid.alpha": 0.7, "font.size": 10,
})

# Figure 1: Layer-wise Emergent Outlier Profile + Before/After SmoothQuant Spikes
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=130)
layers_x = [lp[0] for lp in CAPTURED["layer_profile"]]
ratios_y = [lp[1] for lp in CAPTURED["layer_profile"]]
peak_idx = int(np.argmax(ratios_y))

ax1.bar(layers_x, ratios_y, color=["#DC2626" if i == peak_idx else "#3B82F6" for i in range(len(layers_x))], width=0.72)
ax1.set_yscale("log")
ax1.set_ylim(1.0, max(ratios_y) * 5.5)
ax1.axhline(GAUSS_OUTLIER_RATIO, color="#059669", linestyle="--", lw=1.6, label=f"Gaussian torch.randn baseline ({GAUSS_OUTLIER_RATIO:.1f}x)")
text_x = layers_x[peak_idx] + 3.2 if peak_idx < len(layers_x) // 2 else max(0, layers_x[peak_idx] - 8)
ax1.annotate(
    f"L{layers_x[peak_idx]} Peak: {ratios_y[peak_idx]:,.0f}x!",
    xy=(layers_x[peak_idx], ratios_y[peak_idx]), xytext=(text_x, ratios_y[peak_idx] * 1.15),
    arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.5), fontsize=9.5, fontweight="bold", color="#991B1B",
)
ax1.set_title(f"Real {CAPTURED['source']} Activation Outlier Ratio by Layer", fontsize=10.5, fontweight="bold")
ax1.set_xlabel("Transformer Layer Index (mlp.down_proj input)")
ax1.set_ylabel("Channel Outlier Ratio: max(|X_j|) / median(|X_j|)")
ax1.legend(loc="upper right", fontsize=8.8, frameon=True)

sq_s = REAL_SUITE["sq_scales"]
x_max_b, w_max_b = X_TEST.abs().amax(dim=0), W_REAL.abs().amax(dim=0)
x_max_a = (X_TEST / sq_s.unsqueeze(0)).abs().amax(dim=0)
w_max_a = (W_REAL * sq_s.unsqueeze(0)).abs().amax(dim=0)
top_idx = torch.topk(x_max_b, k=48).indices
ch_axis = np.arange(48)

ax2.plot(ch_axis, x_max_b[top_idx].numpy(), color="#DC2626", lw=2.0, label="Activation max|X_j| BEFORE")
ax2.plot(ch_axis, x_max_a[top_idx].numpy(), color="#2563EB", lw=2.0, label="Activation max|X_j / s_j| AFTER SmoothQuant")
ax2.plot(ch_axis, w_max_b[top_idx].numpy(), color="#94A3B8", lw=1.4, linestyle=":", label="Weight max|W_j| BEFORE")
ax2.plot(ch_axis, w_max_a[top_idx].numpy(), color="#059669", lw=1.8, linestyle="--", label="Weight max|W_j * s_j| AFTER SmoothQuant")
ax2.set_yscale("log")
ax2.set_title("SmoothQuant Difficulty Migration (Top-48 Channels, alpha=0.5)", fontsize=10.5, fontweight="bold")
ax2.set_xlabel("Top-48 Channels Sorted by Activation Magnitude")
ax2.set_ylabel("Channel Max Absolute Value (Log Scale)")
ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.show()

# Figure 2: 6-Method SQNR Comparison + SmoothQuant Alpha Sweep
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=130)
res_list = list(REAL_SUITE["results"].values())
y_pos = np.arange(len(res_list))
bars = ax1.barh(y_pos, [r.sqnr_db for r in res_list], color=["#94A3B8", "#2563EB", "#F59E0B", "#D97706", "#8B5CF6", "#059669"], height=0.62)
ax1.set_yticks(y_pos); ax1.set_yticklabels([r.name for r in res_list], fontsize=9); ax1.invert_yaxis()
ax1.set_xlabel("Output SQNR (dB) — Higher is Better (+3 dB = 2x Lower MSE)")
short_model = CAPTURED["source"].split("/")[-1]
short_layer = CAPTURED["layer_name"].replace("model.layers[", "L").replace("].mlp.", ".")
ax1.set_title(f"Quantization SQNR ({short_model} {short_layer})", fontsize=10.5, fontweight="bold")
ax1.set_xlim(0, max(r.sqnr_db for r in res_list) * 1.38)
for bar, r in zip(bars, res_list):
    ax1.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2, f"{r.sqnr_db:.1f} dB (cos={r.cosine_sim:.4f})", va="center", fontsize=8.5, fontweight="bold")

alphas = np.linspace(0.0, 1.0, 11)
y_ref_r = X_TEST @ W_REAL.t()
sq_curve = [
    evaluate_quant("sq", y_ref_r, linear_w8a8_smoothquant(X_TEST, W_REAL, compute_smoothquant_scales(X_CAL, W_REAL, float(a))), 8.031).sqnr_db
    for a in alphas
]
best_ai = int(np.argmax(sq_curve))
ax2.plot(alphas, sq_curve, marker="o", color="#2563EB", lw=2.2, label="SmoothQuant W8A8 SQNR")
ax2.axhline(REAL_SUITE["results"]["w8a8_naive"].sqnr_db, color="#DC2626", linestyle="--", lw=1.6, label=f"Naive W8A8 ({REAL_SUITE['results']['w8a8_naive'].sqnr_db:.1f} dB)")
ax2.scatter([alphas[best_ai]], [sq_curve[best_ai]], color="#059669", s=90, zorder=5, label=f"Best alpha={alphas[best_ai]:.1f} ({sq_curve[best_ai]:.1f} dB)")
ax2.set_title("SmoothQuant Alpha Sensitivity Sweep", fontsize=10.5, fontweight="bold")
ax2.set_xlabel("Migration Factor alpha (0=All on X, 0.5=Balanced, 1=All on W)")
ax2.set_ylabel("Output SQNR (dB)")
ax2.legend(loc="lower center", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.show()

# Figure 3: Hardware Roofline Decode Throughput & 96GB RTX PRO 6000 VRAM Fit
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=130)
gpus = [("Colab L4 (24GB, 0.30 TB/s)", 300.0, "#64748B"), ("RTX PRO 6000 (96GB, 1.79 TB/s)", 1792.0, "#2563EB"), ("Colab A100 (80GB, 2.04 TB/s)", 2039.0, "#059669")]
precisions = [("BF16 (16b)", 2.0), ("FP8 (8b)", 1.0), ("W4A16 AWQ (4.16b)", 0.52), ("NVFP4 (4.5b)", 0.5625)]
x_idx = np.arange(len(precisions))
for gi, (g_lbl, bw_gbs, col) in enumerate(gpus):
    vram_lim = 24.0 if "24GB" in g_lbl else (96.0 if "96GB" in g_lbl else 80.0)
    toks_s = [0.0 if 32.5 * bp > vram_lim * 0.90 else (bw_gbs * 0.80) / (32.5 * bp) for _, bp in precisions]
    rects = ax1.bar(x_idx + (gi - 1) * 0.25, toks_s, width=0.25, label=g_lbl, color=col)
    for rect, val in zip(rects, toks_s):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 2.5, "OOM" if val == 0 else f"{val:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#DC2626" if val == 0 else "#1E293B")
ax1.set_xticks(x_idx); ax1.set_xticklabels([p[0] for p in precisions], fontsize=9); ax1.set_ylim(0, 112)
ax1.set_ylabel("Batch=1 Decode Ceiling (tok/s, 80% BW Eff.)")
ax1.set_title("Qwen2.5-32B Memory-Bound Decode Speedup by Precision", fontsize=10.5, fontweight="bold")
ax1.legend(loc="upper left", fontsize=8.3, frameon=True)

configs = [("8B BF16", 16.0), ("32B BF16", 65.0), ("32B FP8", 32.5), ("70B BF16 (OOM)", 141.2), ("70B FP8", 70.6), ("70B W4A16 AWQ", 36.7)]
usable_96 = 96.0 * 0.92 - 3.5
w_gbs = [c[1] for c in configs]
kv_gbs = [max(0.0, usable_96 - w) for w in w_gbs]
x_c = np.arange(len(configs))
ax2.bar(x_c, w_gbs, color=["#DC2626" if w > usable_96 else "#2563EB" for w in w_gbs], label="Model Weights (GB)")
ax2.bar(x_c, kv_gbs, bottom=w_gbs, color="#10B981", alpha=0.85, label="Free KV Cache Pool on 96GB (GB)")
ax2.axhline(96.0, color="#DC2626", linestyle="--", lw=1.8, label="RTX PRO 6000 96GB Limit")
ax2.axhline(80.0, color="#F59E0B", linestyle=":", lw=1.5, label="A100/H100 80GB Limit")
ax2.set_ylim(0, 158)
ax2.text(3, 143.5, "141 GB (OOM)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#991B1B")
ax2.set_xticks(x_c); ax2.set_xticklabels([c[0] for c in configs], rotation=18, ha="right", fontsize=8.5)
ax2.set_ylabel("VRAM Footprint (GB)")
ax2.set_title("Single-GPU 96GB RTX PRO 6000 VRAM & KV Cache Fit", fontsize=10.5, fontweight="bold")
ax2.legend(loc="upper left", fontsize=8.2, frameon=True)
plt.tight_layout()
plt.show()
'''
        ),
        md(
            r"""
---
## 第 5 节：自动化 `assert` 数值与物理合理性验收
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 5: Automated Self-Check Assertions
# =============================================================================
rr = REAL_SUITE["results"]
assert REAL_OUTLIER_RATIO > 50.0 and REAL_OUTLIER_RATIO > GAUSS_OUTLIER_RATIO * 20.0
assert rr["w8a8_smooth"].sqnr_db > rr["w8a8_naive"].sqnr_db + 3.0 and rr["w8a8_smooth"].mse < rr["w8a8_naive"].mse * 0.5
assert rr["w4a16_awq"].mse < rr["w4a16_rtn"].mse * 0.5 and rr["w4a16_awq"].sqnr_db > rr["w4a16_rtn"].sqnr_db + 3.0
assert rr["fp8_deepseek"].sqnr_db > rr["fp8_tensor"].sqnr_db + 5.0 and rr["fp8_deepseek"].cosine_sim > 0.9999

fp8_probe = torch.tensor([-1000.0, -448.0, -1.5, 0.0, 2.0**-9, 1.5, 448.0, 1000.0])
assert torch.allclose(simulate_fp8_e4m3fn(fp8_probe), torch.tensor([-448.0, -448.0, -1.5, 0.0, 2.0**-9, 1.5, 448.0, 448.0]), atol=1e-7)
assert 0.0 < BW_BENCH["achieved_bw_gb_s"] <= HW.hbm_bw_gb_s * 1.15
assert BW_BENCH["fp16_vs_fp32_speedup"] > 1.15

print("ALL 6 AUTOMATED VERIFICATION ASSERTIONS PASSED!")
print(f"  [PASS] Real {CAPTURED['source']} outlier ratio : {REAL_OUTLIER_RATIO:,.1f}x (vs Gaussian {GAUSS_OUTLIER_RATIO:.2f}x)")
print(f"  [PASS] SmoothQuant W8A8 SQNR gain         : {rr['w8a8_naive'].sqnr_db:.2f} -> {rr['w8a8_smooth'].sqnr_db:.2f} dB")
print(f"  [PASS] AWQ W4A16 held-out MSE drop        : {rr['w4a16_rtn'].mse / rr['w4a16_awq'].mse:.2f}x ({rr['w4a16_rtn'].sqnr_db:.2f} -> {rr['w4a16_awq'].sqnr_db:.2f} dB)")
print(f"  [PASS] DeepSeek Block FP8 SQNR gain       : {rr['fp8_tensor'].sqnr_db:.2f} -> {rr['fp8_deepseek'].sqnr_db:.2f} dB")
print(f"  [PASS] Decode BW physical sanity          : {BW_BENCH['achieved_bw_gb_s']:.1f} GB/s <= {HW.hbm_bw_gb_s:.0f} GB/s ({BW_BENCH['fp16_vs_fp32_speedup']:.2f}x FP16 speedup)")
'''
        ),
        md(
            r"""
### ✅ 关键结论 Checklist
- [x] **绝不用 `torch.randn` 代替真实模型评估量化**：真实 `Qwen2.5-0.5B` 存在 **3,721×** 巨型激活通道，高斯矩阵仅 `1.6×`。
- [x] **SmoothQuant (+9.8 dB)**、**AWQ (259× MSE 暴降)** 与 **DeepSeek-V3 分块 FP8 (45.4 dB)** 从三个正交维度化解异常通道危机。
- [x] **单卡 RTX PRO 6000 (96GB)** 配合 FP8/W4A16 可免通信部署 70B/72B 模型并留出 14–48 GB KV Cache。
"""
        ),
    ]
    nb = make_notebook(cells, gpu_type="L4")
    save_notebook(nb, FILENAME)


if __name__ == "__main__":
    build()
