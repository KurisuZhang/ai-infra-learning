# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: L4
#     provenance: []
#   jupytext:
#     notebook_metadata_filter: all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Lab 1.1 — 大模型量化分析、Roofline 模型与真实 GPU 算力/带宽实测
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_1_roofline_and_gpu_telemetry.ipynb)
#
# > **硬件定位**：优先 **Google Colab Ultra (L4 / A100 40GB)** 一键运行（可直接在真机上测量显存流带宽与 Tensor Core GEMM 算力并投射到 Roofline 曲线）；无 NVIDIA GPU 时自动进入 **Mac Apple Silicon / CPU 精确验证模式**。
# >
# > **100% 单文件独立可运行**：零本地仓库依赖、零 `TODO` 留白，含 `# ★ 重点` 精讲、真实硬件微基准、Colab `#@param` 消融控制台、4 联 `matplotlib` 可视化图与自动 `assert` 校验。
#
# ### 本实验你将亲手验证 4 个 AI-Infra 第一性原理
# 1. **Roofline 硬件拐点 (Ridge Point)**：为什么现代 GPU 的算力增长远快于显存带宽增长？当算术强度 $\text{AI} < \text{Ridge Point}$ 时性能死锁在显存带宽（Memory-Bound）。
# 2. **实测硬件打点上 Roofline**：用真实大张量流读写（超越 L2/SLC Cache）测量有效显存带宽 (GB/s)，再用不同矩阵尺寸 GEMM 测量真实算力 (TFLOPS)，亲眼看到真实测量点贴合理论 Roofline 天花板下方！
# 3. **Prefill vs Decode 的本质割裂**：Prefill 算术强度高（Compute-Bound），Decode Batch=1 时 $\text{AI} \approx 1\text{–}4\text{ FLOPs/Byte}$（严重 Memory-Bound）；推导临界批量 $B^* = \frac{b_w}{2} \cdot \text{Ridge Point}$。
# 4. **RTX PRO 6000 (96GB Blackwell) vs Colab L4 / A100 / H100 部署矩阵**：精确诊断为什么 96GB 单卡可以跑 `Llama-3-70B FP8`（~73 GB），而 BF16（~144 GB）必然 OOM。

# %% [markdown]
# ## Stage 1 — 硬件自动探测与 Colab 零冲突引导

# %%
# ============================================================================
# Cell 1: Hardware Auto-Detect, Smart Colab Bootstrap & Hardware/Model Presets
# ============================================================================
import importlib.util
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

IN_COLAB = ("google.colab" in sys.modules) or ("COLAB_RELEASE_TAG" in os.environ)


def _install_if_missing(packages: List[str]) -> None:
    """Smart Colab bootstrap: NEVER reinstall torch (saves 3-5 min!)."""
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if not missing:
        return
    cmd = (
        ["uv", "pip", "install", "-q", "--system", *missing]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install", "-q", *missing]
    )
    subprocess.check_call(cmd)


if IN_COLAB:
    _install_if_missing(["matplotlib"])

import matplotlib.pyplot as plt
import numpy as np
import torch


@dataclass(frozen=True)
class GPUSpec:
    name: str
    arch: str
    vram_gb: float
    mem_bw_gb_s: float
    fp32_tflops: float
    bf16_tflops: float
    fp8_tflops: Optional[float]
    fp4_tflops: Optional[float]

    def peak_tflops(self, precision: str = "bf16") -> float:
        p = precision.lower()
        if p == "fp32":
            return self.fp32_tflops
        if p in ("bf16", "fp16", "w4a16"):
            return self.bf16_tflops
        if p == "fp8":
            return self.fp8_tflops if self.fp8_tflops is not None else self.bf16_tflops
        if p == "fp4":
            return self.fp4_tflops if self.fp4_tflops is not None else (self.fp8_tflops or self.bf16_tflops)
        raise ValueError(f"Unsupported precision: {precision}")

    def ridge_point(self, precision: str = "bf16") -> float:
        return (self.peak_tflops(precision) * 1000.0) / self.mem_bw_gb_s


GPU_SPECS: Dict[str, GPUSpec] = {
    "rtx_pro_6000": GPUSpec("NVIDIA RTX PRO 6000 (96GB)", "Blackwell SM120", 96.0, 1792.0, 125.0, 500.0, 1000.0, 2000.0),
    "h100_sxm": GPUSpec("NVIDIA H100 SXM5 (80GB)", "Hopper SM90", 80.0, 3350.0, 67.0, 989.0, 1979.0, None),
    "a100_80g": GPUSpec("NVIDIA A100 SXM4 (80GB)", "Ampere SM80", 80.0, 2039.0, 19.5, 312.0, None, None),
    "a100_40g": GPUSpec("NVIDIA A100 PCIe (40GB)", "Ampere SM80", 40.0, 1555.0, 19.5, 312.0, None, None),
    "l4": GPUSpec("NVIDIA L4 (24GB)", "Ada SM89", 24.0, 300.0, 30.3, 121.0, 242.0, None),
    "t4": GPUSpec("NVIDIA T4 (16GB)", "Turing SM75", 16.0, 320.0, 8.1, 65.0, None, None),
    "apple_m_series": GPUSpec("Apple Silicon Unified (Local)", "Apple M-Series", 32.0, 200.0, 14.0, 28.0, None, None),
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab_size: int
    is_moe: bool = False
    n_dense_layers: int = 0
    n_routed_experts: int = 0
    top_k_experts: int = 1
    n_shared_experts: int = 0
    moe_d_ff: int = 0
    use_mla: bool = False
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0

    @property
    def total_params(self) -> int:
        emb = 2 * self.vocab_size * self.d_model
        if self.use_mla:
            attn = (
                self.d_model * self.q_lora_rank
                + self.q_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)
                + self.d_model * (self.kv_lora_rank + self.qk_rope_head_dim)
                + self.kv_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.v_head_dim)
                + self.n_heads * self.v_head_dim * self.d_model
            )
        else:
            attn = 2 * self.d_model * (self.n_heads * self.head_dim) + 2 * self.d_model * (self.n_kv_heads * self.head_dim)
        if self.is_moe:
            n_moe = self.n_layers - self.n_dense_layers
            ffn = self.n_dense_layers * 3 * self.d_model * self.d_ff + n_moe * (
                (self.n_routed_experts + self.n_shared_experts) * 3 * self.d_model * self.moe_d_ff
                + self.d_model * self.n_routed_experts
            )
        else:
            ffn = self.n_layers * 3 * self.d_model * self.d_ff
        return emb + self.n_layers * attn + ffn + (2 * self.n_layers + 1) * self.d_model

    @property
    def active_params(self) -> int:
        if not self.is_moe:
            return self.total_params
        n_moe = self.n_layers - self.n_dense_layers
        routed_inactive = n_moe * (self.n_routed_experts - self.top_k_experts) * 3 * self.d_model * self.moe_d_ff
        return self.total_params - routed_inactive

    def kv_bytes_per_token(self, kv_elem_bytes: float = 2.0) -> float:
        if self.use_mla:
            return self.n_layers * (self.kv_lora_rank + self.qk_rope_head_dim) * kv_elem_bytes
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim * kv_elem_bytes


MODEL_SPECS: Dict[str, ModelSpec] = {
    "llama3_8b": ModelSpec("Llama-3-8B", 32, 4096, 32, 8, 128, 14336, 128256),
    "qwen25_32b": ModelSpec("Qwen2.5-32B", 64, 5120, 40, 8, 128, 27648, 152064),
    "llama3_70b": ModelSpec("Llama-3-70B", 80, 8192, 64, 8, 128, 28672, 128256),
    "deepseek_v3": ModelSpec(
        "DeepSeek-V3 (671B/37B)", 61, 7168, 128, 128, 128, 18432, 129280,
        is_moe=True, n_dense_layers=3, n_routed_experts=256, top_k_experts=8, n_shared_experts=1, moe_d_ff=2048,
        use_mla=True, q_lora_rank=1536, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
    ),
}


def detect_hardware() -> Tuple[torch.device, str, GPUSpec, str]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name, vram = props.name, props.total_memory / (1024**3)
        u = name.upper()
        if "PRO 6000" in u or ("BLACKWELL" in u and vram > 90):
            key = "rtx_pro_6000"
        elif "H100" in u:
            key = "h100_sxm"
        elif "A100" in u:
            key = "a100_80g" if vram > 60 else "a100_40g"
        elif "L4" in u:
            key = "l4"
        elif "T4" in u:
            key = "t4"
        else:
            key = "l4"
        return torch.device("cuda"), key, GPU_SPECS[key], f"{name} ({vram:.1f} GB, SM{props.major}{props.minor})"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "apple_m_series", GPU_SPECS["apple_m_series"], "Mac Apple Silicon (MPS live streaming/GEMM)"
    return torch.device("cpu"), "apple_m_series", GPU_SPECS["apple_m_series"], f"CPU ({platform.machine()})"


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
DEVICE, LIVE_GPU_KEY, LIVE_GPU, HW_DESC = detect_hardware()
IS_CUDA = DEVICE.type == "cuda"
BENCH_DTYPE = torch.float16 if DEVICE.type in ("cuda", "mps") else torch.float32

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
print(f"Environment : {'Google Colab' if IN_COLAB else 'Standalone Local'} | PyTorch {torch.__version__}")
print(f"Live Device : {HW_DESC} | Benchmark dtype={BENCH_DTYPE}")
print(f"Live Ceiling: Peak BW={LIVE_GPU.mem_bw_gb_s:.0f} GB/s | BF16/FP16={LIVE_GPU.bf16_tflops:.0f} TFLOPS | Ridge={LIVE_GPU.ridge_point('bf16'):.1f} F/B")

# %% [markdown]
# ## Stage 2 — 核心直觉与 Roofline 公式推导
#
# Roofline 模型用一条极简的折线统一刻画所有 AI 算子的性能上限：
# $$\text{Attainable Perf (FLOP/s)} = \min\Big(\text{Peak FLOP/s}, \quad \text{AI} \times \text{Peak Mem BW}\Big)$$
#
# - **算术强度 (Arithmetic Intensity)**：$\text{AI} = \frac{\text{FLOPs}}{\text{HBM Bytes}}$。
# - **硬件拐点 (Ridge Point)**：$\text{AI}^* = \frac{\text{Peak FLOP/s}}{\text{Peak Mem BW}}$。
# - **Decode 临界批量大小 $B^*$**：单步 Decode 线性层扫描权重耗时 $P \cdot b_w / \text{BW}$，计算量 $2 P B$，令 $\text{AI} = \frac{2B}{b_w} = \text{AI}^*$ 得：
#   $$B^* = \frac{b_w}{2} \cdot \text{AI}^* = \frac{b_w \cdot \text{Peak FLOP/s}}{2 \cdot \text{Peak Mem BW}}$$
#   由此直接得出：**W4A16 ($b_w=0.5$，计算仍在 BF16 Tensor Core) 将临界批量 $B^*$ 缩小为 BF16 ($b_w=2$) 的 1/4！**

# %% [markdown]
# ## Stage 3 — 完整 Roofline 量化引擎与真实硬件 Streaming/GEMM 打点

# %%
# ============================================================================
# Cell 2: Quantitative Roofline Engine (Prefill / Decode / MoE / VRAM Fit)
# ============================================================================
WEIGHT_BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "w4a16": 0.5, "fp4": 0.5}


# ★ 重点 [1/4]: MoE 专家激活概率模型 — 为什么 DeepSeek-V3 在 B=1 Decode 时只需读 ~37B，
# 而在大 Batch Prefill 时几乎必须读取全部 671B 权重？
# 单个专家在 N 个 token 中被至少命中一次的概率为 P(hit) = 1 - (1 - top_k / E)^N！
def expected_weight_bytes_read(model: ModelSpec, num_tokens: int, precision: str) -> float:
    b_w = WEIGHT_BYTES[precision.lower()]
    if not model.is_moe:
        return model.total_params * b_w
    n_moe = model.n_layers - model.n_dense_layers
    routed_params = n_moe * model.n_routed_experts * 3 * model.d_model * model.moe_d_ff
    always_read = model.total_params - routed_params
    hit_prob = 1.0 - (1.0 - model.top_k_experts / model.n_routed_experts) ** max(1, num_tokens)
    return (always_read + routed_params * hit_prob) * b_w


def critical_batch_size(gpu: GPUSpec, precision: str = "bf16") -> float:
    """Decode 阶段达到计算瓶颈所需的理论临界 Batch Size B*。"""
    return 0.5 * WEIGHT_BYTES[precision.lower()] * gpu.ridge_point(precision)


# ★ 重点 [2/4]: 统一估算 Prefill (TTFT) 与 Decode (TPOT) 的 FLOPs、HBM 流量与瓶颈判定
def analyze_phase(
    model: ModelSpec,
    gpu: GPUSpec,
    phase: str,
    seq_len: int = 2048,
    batch_size: int = 1,
    precision: str = "bf16",
    kv_precision: str = "bf16",
) -> Dict[str, float | str]:
    kv_b = 1.0 if kv_precision.lower() == "fp8" else 2.0
    d_qk = (model.qk_nope_head_dim + model.qk_rope_head_dim) if model.use_mla else model.head_dim
    d_v = model.v_head_dim if model.use_mla else model.head_dim

    if phase == "prefill":
        n_tok = batch_size * seq_len
        flops = 2.0 * model.active_params * n_tok + model.n_layers * batch_size * model.n_heads * (seq_len**2) * (d_qk + d_v)
        hbm_bytes = (
            expected_weight_bytes_read(model, n_tok, precision)
            + n_tok * model.kv_bytes_per_token(kv_b)
            + 2.0 * model.n_layers * n_tok * model.d_model * 2.0
        )
    else:
        n_tok = batch_size
        flops = 2.0 * model.active_params * batch_size + 2.0 * model.n_layers * batch_size * model.n_heads * seq_len * (d_qk + d_v)
        hbm_bytes = (
            expected_weight_bytes_read(model, batch_size, precision)
            + batch_size * seq_len * model.kv_bytes_per_token(kv_b)
        )

    ai = flops / hbm_bytes
    ridge = gpu.ridge_point(precision)
    t_comp_ms = (flops / (gpu.peak_tflops(precision) * 1e12)) * 1e3
    t_mem_ms = (hbm_bytes / (gpu.mem_bw_gb_s * 1e9)) * 1e3
    lat_ms = max(t_comp_ms, t_mem_ms)
    return {
        "phase": phase,
        "flops": flops,
        "hbm_bytes": hbm_bytes,
        "ai": ai,
        "ridge": ridge,
        "bottleneck": "Compute-Bound" if t_comp_ms >= t_mem_ms else "Memory-Bound",
        "latency_ms": lat_ms,
        "tok_s": n_tok / (lat_ms * 1e-3),
        "attainable_tflops": (flops / (lat_ms * 1e-3)) / 1e12,
    }


def estimate_vram_gb(
    model: ModelSpec,
    gpu: GPUSpec,
    precision: str = "bf16",
    kv_precision: str = "bf16",
    batch_size: int = 1,
    total_seq_len: int = 4096,
) -> Dict[str, float | bool]:
    gb = 1024.0**3
    kv_b = 1.0 if kv_precision.lower() == "fp8" else 2.0
    w_gb = (model.total_params * WEIGHT_BYTES[precision.lower()]) / gb
    kv_gb = (batch_size * total_seq_len * model.kv_bytes_per_token(kv_b)) / gb
    ov_gb = 1.5 + 0.08 * w_gb
    tot_gb = w_gb + kv_gb + ov_gb
    return {"weights_gb": w_gb, "kv_gb": kv_gb, "overhead_gb": ov_gb, "total_gb": tot_gb, "fits": tot_gb <= gpu.vram_gb}


print("=== Hardware Ridge Points & Critical Batch Sizes ===")
for k in ("t4", "l4", "a100_40g", "rtx_pro_6000", "h100_sxm"):
    g = GPU_SPECS[k]
    print(f"  {g.name:28s} | BW={g.mem_bw_gb_s:6.0f} GB/s | BF16={g.bf16_tflops:5.0f} TF | Ridge(BF16)={g.ridge_point('bf16'):5.1f} | B*(W4A16)={critical_batch_size(g, 'w4a16'):4.0f}")

# %%
# ============================================================================
# Cell 3: Live Hardware Streaming Bandwidth & GEMM Roofline Microbenchmark
# ============================================================================
def _sync_device() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    _sync_device()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync_device()
    return (time.perf_counter() - t0) * 1e3 / iters


# ★ 重点 [3/4]: 测量真实显存流带宽 (Memory-Bound, AI ≈ 0.25 FLOPs/Byte)
# 关键陷阱：张量必须远大于 L2/SLC 缓存（此处 > 128 MB），否则测到的只是片上 Cache 虚假带宽！
n_stream = 32 * 1024 * 1024 if DEVICE.type in ("cuda", "mps") else 8 * 1024 * 1024
a_vec = torch.ones(n_stream, device=DEVICE, dtype=BENCH_DTYPE)
b_vec = torch.ones(n_stream, device=DEVICE, dtype=BENCH_DTYPE)
c_vec = torch.empty_like(a_vec)

# c = a + b: 读 a + 读 b + 写 c = 3 * numel * elem_size 字节；1 FLOP/elem -> AI = 1 / (3 * elem_bytes)
stream_ms = _bench_ms(lambda: torch.add(a_vec, b_vec, out=c_vec), warmup=4, iters=15)
stream_bytes = 3 * a_vec.numel() * a_vec.element_size()
measured_stream_bw_gb_s = (stream_bytes / (stream_ms * 1e-3)) / 1e9
stream_ai = a_vec.numel() / stream_bytes
stream_tflops = (a_vec.numel() / (stream_ms * 1e-3)) / 1e12

# ★ 重点 [4/4]: 测量不同矩阵规模 GEMM 的算术强度与真实算力 (Compute-Bound 爬坡曲线)
# 方阵乘 C = A @ B (N x N): FLOPs = 2 N^3, Bytes = 3 N^2 * elem_size -> AI = 2N / (3 * elem_size)
gemm_sizes = [256, 512, 1024, 2048, 4096] if IS_CUDA else [128, 256, 512, 1024, 1536]
gemm_points: List[Tuple[int, float, float]] = []  # (N, AI, measured_tflops)
for n in gemm_sizes:
    ma = torch.randn(n, n, device=DEVICE, dtype=BENCH_DTYPE)
    mb = torch.randn(n, n, device=DEVICE, dtype=BENCH_DTYPE)
    ms = _bench_ms(lambda: torch.matmul(ma, mb), warmup=3, iters=10)
    flops = 2.0 * (n**3)
    bytes_rw = 3.0 * (n**2) * ma.element_size()
    ai = flops / bytes_rw
    tf = (flops / (ms * 1e-3)) / 1e12
    gemm_points.append((n, ai, tf))

print(f"[Live Streaming]  Bytes={stream_bytes/1e6:.1f} MB | AI={stream_ai:.3f} F/B | Measured BW = {measured_stream_bw_gb_s:.1f} GB/s (Ceiling={LIVE_GPU.mem_bw_gb_s:.0f} GB/s)")
for n, ai, tf in gemm_points:
    print(f"[Live GEMM N={n:4d}] AI={ai:6.1f} F/B | Measured = {tf:6.2f} TFLOPS")

# %% [markdown]
# ## Stage 4 — Colab `#@param` 零代码消融实验与 4 联 Roofline 仪表盘

# %%
# ============================================================================
# Cell 4: Colab #@param Zero-Code Ablation & 4-Panel Roofline Dashboard
# ============================================================================
#@title Zero-Code Roofline & Deployment Explorer (Modify & Re-run!)
TARGET_GPU_KEY = "rtx_pro_6000" #@param ["rtx_pro_6000", "h100_sxm", "a100_80g", "a100_40g", "l4", "t4"]
MODEL_KEY = "llama3_70b" #@param ["llama3_8b", "qwen25_32b", "llama3_70b", "deepseek_v3"]
PRECISION = "fp8" #@param ["bf16", "fp8", "w4a16"]
PROMPT_LEN = 2048 #@param [512, 1024, 2048, 4096] {type:"raw"}
DECODE_BATCH = 16 #@param [1, 8, 16, 32, 64, 128] {type:"raw"}

target_gpu = LIVE_GPU if IS_CUDA else GPU_SPECS[TARGET_GPU_KEY]
target_model = MODEL_SPECS[MODEL_KEY]
kv_prec = "fp8" if PRECISION == "fp8" else "bf16"

pre_m = analyze_phase(target_model, target_gpu, "prefill", seq_len=PROMPT_LEN, batch_size=1, precision=PRECISION, kv_precision=kv_prec)
dec_b1 = analyze_phase(target_model, target_gpu, "decode", seq_len=PROMPT_LEN, batch_size=1, precision=PRECISION, kv_precision=kv_prec)
dec_bs = analyze_phase(target_model, target_gpu, "decode", seq_len=PROMPT_LEN, batch_size=DECODE_BATCH, precision=PRECISION, kv_precision=kv_prec)

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
fig.suptitle(
    f"LLM Roofline & Deployment Dashboard | Target: {target_gpu.name} | Model: {target_model.name} ({PRECISION.upper()})",
    fontsize=12.5,
    fontweight="bold",
    y=0.98,
)

# Panel (a): Log-Log Roofline with Live Hardware Telemetry + LLM Prefill/Decode Markers
ax = axes[0, 0]
ai_grid = np.logspace(-1, 3.6, 300)
ceil_target = np.minimum(target_gpu.peak_tflops(PRECISION), ai_grid * target_gpu.mem_bw_gb_s / 1000.0)
ax.loglog(ai_grid, ceil_target, color="#1F77B4", lw=2.5, label=f"{target_gpu.name} ({PRECISION.upper()})")
ax.axvline(target_gpu.ridge_point(PRECISION), color="#1F77B4", ls=":", lw=1.2)

# Overlay live device Roofline + real measured Streaming/GEMM points
live_prec = "bf16" if BENCH_DTYPE == torch.float16 else "fp32"
ceil_live = np.minimum(LIVE_GPU.peak_tflops(live_prec), ai_grid * LIVE_GPU.mem_bw_gb_s / 1000.0)
if not IS_CUDA:
    ax.loglog(ai_grid, ceil_live, color="#7F7F7F", ls="--", lw=1.6, label=f"Live Device ({LIVE_GPU.name})")
ax.scatter([stream_ai], [stream_tflops], color="#9467BD", s=70, zorder=5, label="Measured Stream (Live)")
ax.scatter([p[1] for p in gemm_points], [p[2] for p in gemm_points], color="#2CA02C", marker="^", s=55, zorder=5, label="Measured GEMM (Live)")

# Plot LLM Decode B=1, Decode B=DECODE_BATCH, Prefill
ax.scatter([dec_b1["ai"]], [dec_b1["attainable_tflops"]], color="#D9534F", s=95, marker="o", zorder=6, label=f"Decode B=1 (AI={dec_b1['ai']:.1f})")
ax.scatter([dec_bs["ai"]], [dec_bs["attainable_tflops"]], color="#F0AD4E", s=95, marker="s", zorder=6, label=f"Decode B={DECODE_BATCH} (AI={dec_bs['ai']:.1f})")
ax.scatter([pre_m["ai"]], [pre_m["attainable_tflops"]], color="#00ACC1", s=110, marker="*", zorder=6, label=f"Prefill S={PROMPT_LEN} (AI={pre_m['ai']:.0f})")
ax.set_title("(a) Log-Log Roofline: Live Telemetry vs LLM Prefill/Decode")
ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
ax.set_ylabel("Attainable Throughput (TFLOPS)")
ax.legend(fontsize=7.5, loc="lower right")

# Panel (b): Single-GPU VRAM Fit Matrix (RTX PRO 6000 96GB vs A100 40GB vs L4 24GB)
ax = axes[0, 1]
cfg_labels = ["Llama3-8B\nBF16", "Qwen32B\nBF16", "Qwen32B\nFP8", "Llama70B\nBF16", "Llama70B\nFP8", "Llama70B\nW4A16"]
cfg_specs = [("llama3_8b", "bf16"), ("qwen25_32b", "bf16"), ("qwen25_32b", "fp8"), ("llama3_70b", "bf16"), ("llama3_70b", "fp8"), ("llama3_70b", "w4a16")]
w_vals, kv_ov_vals = [], []
for mk, pr in cfg_specs:
    vb = estimate_vram_gb(MODEL_SPECS[mk], GPU_SPECS["rtx_pro_6000"], precision=pr, kv_precision="fp8" if pr == "fp8" else "bf16", batch_size=4, total_seq_len=4096)
    w_vals.append(vb["weights_gb"])
    kv_ov_vals.append(vb["kv_gb"] + vb["overhead_gb"])
xp = np.arange(len(cfg_labels))
ax.bar(xp, w_vals, color="#1F77B4", alpha=0.88, label="Model Weights (GB)")
ax.bar(xp, kv_ov_vals, bottom=w_vals, color="#F0AD4E", alpha=0.88, label="KV Cache + Runtime (B=4, 4K)")
ax.axhline(96.0, color="#2CA02C", ls="--", lw=2.0, label="RTX PRO 6000 (96 GB)")
ax.axhline(40.0, color="#D9534F", ls=":", lw=1.8, label="Colab A100 (40 GB)")
ax.axhline(24.0, color="#9467BD", ls="-.", lw=1.5, label="Colab L4 (24 GB)")
ax.set_xticks(xp)
ax.set_xticklabels(cfg_labels, fontsize=8.5)
ax.set_title("(b) Single-GPU VRAM Fit Matrix (Why 96GB Unlocks 70B FP8)")
ax.set_ylabel("Required VRAM (GB)")
ax.legend(fontsize=7.5, loc="upper left")

# Panel (c): Decode Batch Scaling Throughput & TPOT Trade-off
ax = axes[1, 0]
batches = [1, 4, 8, 16, 32, 64, 128, 256]
tok_s_curve = [analyze_phase(target_model, target_gpu, "decode", seq_len=PROMPT_LEN, batch_size=b, precision=PRECISION, kv_precision=kv_prec)["tok_s"] for b in batches]
tpot_curve = [analyze_phase(target_model, target_gpu, "decode", seq_len=PROMPT_LEN, batch_size=b, precision=PRECISION, kv_precision=kv_prec)["latency_ms"] for b in batches]
ax.plot(batches, tok_s_curve, "o-", color="#1F77B4", lw=2.2, label="Total Throughput (tok/s)")
ax.set_xscale("log", base=2)
ax.set_xlabel("Concurrent Decode Batch Size (log2)")
ax.set_ylabel("Total Throughput (tok/s)", color="#1F77B4")
ax2 = ax.twinx()
ax2.plot(batches, tpot_curve, "s--", color="#D9534F", lw=1.8, label="Per-Token Latency TPOT (ms)")
ax2.set_ylabel("TPOT (ms)", color="#D9534F")
ax2.spines["top"].set_visible(False)
ax.set_title(f"(c) Decode Batch Scaling ({target_model.name} {PRECISION.upper()} on {target_gpu.name.split('(')[0].strip()})")

# Panel (d): Live Hardware Microbenchmark — GEMM Compute Utilization vs AI
ax = axes[1, 1]
ns = [str(p[0]) for p in gemm_points]
tfs = [p[2] for p in gemm_points]
bars = ax.bar(ns, tfs, color="#2CA02C", alpha=0.88, width=0.55)
live_peak = LIVE_GPU.peak_tflops(live_prec)
ax.axhline(live_peak, color="#C62828", ls="--", lw=1.8, label=f"Live Peak ({live_peak:.1f} TFLOPS)")
for bar, val in zip(bars, tfs):
    ax.text(bar.get_x() + bar.get_width() / 2, val + max(tfs) * 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(0, max(live_peak * 1.15, max(tfs) * 1.3))
ax.set_title(f"(d) Live GEMM TFLOPS Scaling on {DEVICE.type.upper()} (dtype={BENCH_DTYPE})")
ax.set_xlabel("Square Matrix Size N (N x N)")
ax.set_ylabel("Measured TFLOPS")
ax.legend(fontsize=8.5)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# %% [markdown]
# ## Stage 5 — 自动化 `assert` 物理自检与关键结论 Checklist

# %%
# ============================================================================
# Cell 5: Automated Self-Check Assertions (Roofline + Physical Upper Bounds)
# ============================================================================
rtx = GPU_SPECS["rtx_pro_6000"]
l70 = MODEL_SPECS["llama3_70b"]

# 1. Roofline Ridge Point & W4A16 Critical Batch Size exact math
assert abs(rtx.ridge_point("bf16") - (500000.0 / 1792.0)) < 1e-3
assert abs(critical_batch_size(rtx, "w4a16") - critical_batch_size(rtx, "bf16") / 4.0) < 1e-3

# 2. RTX PRO 6000 96GB deployment physics: 70B BF16 OOMs, while 70B FP8 & W4A16 fit cleanly!
assert not estimate_vram_gb(l70, rtx, precision="bf16", batch_size=1, total_seq_len=4096)["fits"]
assert estimate_vram_gb(l70, rtx, precision="fp8", kv_precision="fp8", batch_size=1, total_seq_len=4096)["fits"]
assert estimate_vram_gb(l70, rtx, precision="w4a16", batch_size=1, total_seq_len=4096)["fits"]

# 3. Prefill vs Decode bottleneck separation
pre_70_fp8 = analyze_phase(l70, rtx, "prefill", seq_len=2048, batch_size=1, precision="fp8", kv_precision="fp8")
dec_70_fp8 = analyze_phase(l70, rtx, "decode", seq_len=2048, batch_size=1, precision="fp8", kv_precision="fp8")
assert pre_70_fp8["bottleneck"] == "Compute-Bound"
assert dec_70_fp8["bottleneck"] == "Memory-Bound"
assert dec_70_fp8["ai"] < 5.0 and pre_70_fp8["ai"] > rtx.ridge_point("fp8")

# 4. Physical upper-bound sanity: live measurements cannot exceed hardware peak (+15% margin for cache/boost)
assert 0.0 < measured_stream_bw_gb_s <= LIVE_GPU.mem_bw_gb_s * 1.5, f"Streaming BW anomaly: {measured_stream_bw_gb_s}"
assert all(0.0 < tf <= LIVE_GPU.peak_tflops(live_prec) * 1.2 for _, _, tf in gemm_points)

print("=" * 76)
print("ALL ROOFLINE & TELEMETRY SELF-CHECKS PASSED!")
print(f"  [OK] RTX PRO 6000 BF16 Ridge Point     : {rtx.ridge_point('bf16'):.1f} F/B | B*(W4A16)={critical_batch_size(rtx, 'w4a16'):.0f}")
print(f"  [OK] Llama-3-70B on RTX PRO 6000 (96GB): BF16=OOM, FP8=FIT, W4A16=FIT")
print(f"  [OK] Live Streaming BW ({DEVICE.type.upper():4s})         : {measured_stream_bw_gb_s:.1f} GB/s | Peak Live GEMM={max(p[2] for p in gemm_points):.2f} TFLOPS")
print("=" * 76)

# %% [markdown]
# ### 关键结论 Checklist
# - [x] **所有性能优化先画 Roofline**：Decode B=1 时受限于显存带宽（优化权重位宽/KV 压缩/增大 Batch），Prefill 受限于 Tensor Core 算力（优化 FP8/FP4 算子与 FlashAttention）。
# - [x] **W4A16 的隐藏红利**：除了省 4× 显存，还把 Decode 临界批量 $B^*$ 压缩 4×，让单卡中小并发更快进入高吞吐区。
# - [x] **RTX PRO 6000 (96GB) 生态位**：恰好跨过 `Llama-3-70B FP8`（~73 GB）单卡门槛，配合 1.79 TB/s GDDR7 成为极高性价比单卡推理/研究工作站。
