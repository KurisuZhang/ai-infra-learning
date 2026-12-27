"""Lab 4.3: Modern LLM Quantization from Scratch — SmoothQuant W8A8, AWQ W4A16, DeepSeek-V3 Block FP8.

Implements and benchmarks three cornerstone 2024–2026 inference quantization families
on realistic linear projections with emergent LLM activation outliers:
  1. W8A8 Symmetric Per-Channel INT8 vs. SmoothQuant (`s_j = max(|X_j|)^a / max(|W_j|)^(1-a)`)
  2. Group-wise W4A16 (`group_size=128`) RTN vs. AWQ Activation-Salience Channel Scaling
  3. True IEEE/OCP FP8 E4M3FN Simulation — Per-Tensor vs. DeepSeek-V3 Fine-Grained
     Block Scaling (`1x128` activation tiles x `128x128` weight blocks)

Metrics reported: SQNR (dB), MSE, Cosine Similarity, and Effective Bits/Weight (Compression Ratio).

Run standalone:
    python lab4_3_quantization_fp8_w4a16_awq.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import torch
import torch.nn.functional as F


# =============================================================================
# Metrics & Synthetic Outlier Workload Generator
# =============================================================================


@dataclass(frozen=True)
class QuantResult:
    name: str
    mse: float
    sqnr_db: float
    cosine_sim: float
    max_abs_err: float
    effective_weight_bits: float
    compression_vs_fp16: float


def evaluate_quantization(
    name: str,
    y_ref: torch.Tensor,
    y_hat: torch.Tensor,
    effective_weight_bits: float,
) -> QuantResult:
    ref = y_ref.float()
    hat = y_hat.float()
    err = ref - hat
    mse = float(err.pow(2).mean().item())
    sig_power = float(ref.pow(2).mean().item())
    sqnr_db = 10.0 * math.log10((sig_power + 1e-12) / (mse + 1e-12))
    cos = float(F.cosine_similarity(ref.reshape(1, -1), hat.reshape(1, -1)).item())
    max_err = float(err.abs().max().item())
    return QuantResult(
        name=name,
        mse=mse,
        sqnr_db=sqnr_db,
        cosine_sim=cos,
        max_abs_err=max_err,
        effective_weight_bits=effective_weight_bits,
        compression_vs_fp16=16.0 / effective_weight_bits,
    )


def generate_outlier_linear_problem(
    batch_tokens: int = 256,
    in_features: int = 1024,
    out_features: int = 1024,
    outlier_fraction: float = 0.02,
    outlier_scale: float = 40.0,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `(X_cal, X_test, W)` mimicking LLM hidden states with channel outliers.

    In modern LLMs (Dettmers et al., Xiao et al.), ~1-2% of fixed hidden-dimension
    channels persistently exhibit 20x-60x larger magnitudes across tokens, while
    weights remain roughly Gaussian and smooth across channels.
    """
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn((out_features, in_features), generator=gen) * (1.0 / math.sqrt(in_features))

    num_outliers = max(1, int(in_features * outlier_fraction))
    outlier_idx = torch.randperm(in_features, generator=gen)[:num_outliers]
    channel_scales = torch.ones(in_features)
    channel_scales[outlier_idx] = outlier_scale

    x_cal = torch.randn((batch_tokens, in_features), generator=gen) * channel_scales
    x_test = torch.randn((batch_tokens, in_features), generator=gen) * channel_scales
    return x_cal, x_test, w


# =============================================================================
# Algorithm 1: Symmetric Per-Channel W8A8 INT8 + SmoothQuant
# =============================================================================


def quantize_dequantize_int8_per_token(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-token (row-wise) INT8 quantization `[-127, 127]`."""
    max_abs = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0)
    return q * scale


def quantize_dequantize_int8_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel (row-wise) INT8 weight quantization `[-127, 127]`."""
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return q * scale


def linear_w8a8_naive(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Baseline W8A8 INT8 linear layer without outlier smoothing."""
    x_dq = quantize_dequantize_int8_per_token(x)
    w_dq = quantize_dequantize_int8_per_channel(w)
    return x_dq @ w_dq.t()


def compute_smoothquant_scales(
    x_cal: torch.Tensor,
    w: torch.Tensor,
    alpha: float = 0.5,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute SmoothQuant migration vector `s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)`."""
    act_max = x_cal.abs().amax(dim=0).clamp(min=eps)  # [in_features]
    weight_max = w.abs().amax(dim=0).clamp(min=eps)  # [in_features]
    scales = act_max.pow(alpha) / weight_max.pow(1.0 - alpha)
    return scales.clamp(min=eps)


def linear_w8a8_smoothquant(
    x: torch.Tensor,
    w: torch.Tensor,
    smooth_scales: torch.Tensor,
) -> torch.Tensor:
    """SmoothQuant W8A8: migrate quantization difficulty from X into W before INT8."""
    # Exact algebraic equivalence before quantization: (X / s) @ (W * s)^T == X @ W^T
    x_smooth = x / smooth_scales.unsqueeze(0)
    w_smooth = w * smooth_scales.unsqueeze(0)
    x_dq = quantize_dequantize_int8_per_token(x_smooth)
    w_dq = quantize_dequantize_int8_per_channel(w_smooth)
    return x_dq @ w_dq.t()


# =============================================================================
# Algorithm 2: Group-wise W4A16 (RTN) + AWQ Salience Scaling
# =============================================================================


def quantize_dequantize_w4_groupwise(
    w: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Asymmetric group-wise UINT4 `[0, 15]` quantization along `in_features`."""
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by group_size ({group_size}).")

    w_g = w.reshape(out_f, in_f // group_size, group_size)
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-8) / 15.0
    zero_point = torch.clamp(torch.round(-w_min / scale), 0.0, 15.0)

    q = torch.clamp(torch.round(w_g / scale + zero_point), 0.0, 15.0)
    w_dq = (q - zero_point) * scale
    return w_dq.reshape(out_f, in_f)


def linear_w4a16_rtn(
    x: torch.Tensor, w: torch.Tensor, group_size: int = 128
) -> torch.Tensor:
    """Round-to-Nearest (RTN) group-wise W4A16 linear projection."""
    w_dq = quantize_dequantize_w4_groupwise(w, group_size=group_size)
    return x @ w_dq.t()


def search_awq_scales(
    x_cal: torch.Tensor,
    w: torch.Tensor,
    group_size: int = 128,
    n_grid: int = 20,
) -> Tuple[torch.Tensor, float]:
    """AWQ-style activation-salience grid search for optimal per-channel scales `s`.

    Scales salient input channels (high mean |X_j|) UP in W before W4 group quantization
    so rounding error on important weights shrinks dramatically, while dividing X by `s`.
    """
    y_ref = x_cal @ w.t()
    act_salience = x_cal.abs().mean(dim=0).clamp(min=1e-6)  # [in_features]

    best_loss = float("inf")
    best_alpha = 0.0
    best_scales = torch.ones_like(act_salience)

    for step in range(n_grid + 1):
        alpha = step / n_grid
        scales = act_salience.pow(alpha)
        # Geometric normalization keeps dynamic range well-centered (per AWQ paper)
        scales = scales / torch.sqrt(scales.max() * scales.min()).clamp(min=1e-8)

        w_scaled_dq = quantize_dequantize_w4_groupwise(
            w * scales.unsqueeze(0), group_size=group_size
        )
        y_hat = (x_cal / scales.unsqueeze(0)) @ w_scaled_dq.t()
        loss = float((y_ref - y_hat).pow(2).mean().item())
        if loss < best_loss:
            best_loss = loss
            best_alpha = alpha
            best_scales = scales.clone()

    return best_scales, best_alpha


def linear_w4a16_awq(
    x: torch.Tensor,
    w: torch.Tensor,
    awq_scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """AWQ W4A16 inference using calibrated per-channel salience scaling."""
    w_scaled_dq = quantize_dequantize_w4_groupwise(
        w * awq_scales.unsqueeze(0), group_size=group_size
    )
    return (x / awq_scales.unsqueeze(0)) @ w_scaled_dq.t()


# =============================================================================
# Algorithm 3: True IEEE/OCP FP8 E4M3FN Simulation + DeepSeek-V3 Block Scaling
# =============================================================================

FP8_E4M3FN_MAX = 448.0  # Exponent=15 (unbiased +8), mantissa=1.110_2 = 1.75 * 2^8 = 448
FP8_E4M3FN_MIN_NORMAL = 2.0**-6  # 1/64
FP8_E4M3FN_SUBNORMAL_STEP = 2.0**-9  # 1/512


def simulate_fp8_e4m3fn(x: torch.Tensor) -> torch.Tensor:
    """Exact pure-PyTorch bit-level simulation of OCP FP8 E4M3FN (1s, 4e bias=7, 3m).

    Works identically on Mac CPU without requiring Hopper/Blackwell FP8 hardware.
    Supports normal numbers `[2^-6, 448]`, subnormals `[2^-9, 2^-6)`, and sign symmetry.
    """
    x_f = x.float()
    sign = torch.sign(x_f)
    ax = x_f.abs().clamp(max=FP8_E4M3FN_MAX)

    # Normal numbers: 3 mantissa bits -> step = 2^(floor(log2(ax)) - 3)
    is_normal = ax >= FP8_E4M3FN_MIN_NORMAL
    safe_ax = torch.where(is_normal, ax, torch.ones_like(ax))
    exp = torch.floor(torch.log2(safe_ax))
    normal_step = torch.pow(2.0, exp - 3.0)
    normal_q = torch.round(ax / normal_step) * normal_step

    # Subnormal numbers: uniform grid with step 2^-9
    subnormal_q = torch.round(ax / FP8_E4M3FN_SUBNORMAL_STEP) * FP8_E4M3FN_SUBNORMAL_STEP

    q_abs = torch.where(is_normal, normal_q, subnormal_q).clamp(max=FP8_E4M3FN_MAX)
    return (sign * q_abs).to(x.dtype)


def linear_fp8_per_tensor(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Coarse per-tensor FP8 E4M3FN quantization (vulnerable to activation outliers)."""
    sx = x.abs().amax().clamp(min=1e-8) / FP8_E4M3FN_MAX
    sw = w.abs().amax().clamp(min=1e-8) / FP8_E4M3FN_MAX
    x_dq = simulate_fp8_e4m3fn(x / sx) * sx
    w_dq = simulate_fp8_e4m3fn(w / sw) * sw
    return x_dq @ w_dq.t()


def quantize_dequantize_fp8_tile_1x128(
    x: torch.Tensor, block_k: int = 128
) -> torch.Tensor:
    """DeepSeek-V3 activation quantization: fine-grained `1 x block_k` tiles in E4M3FN."""
    m, k = x.shape
    if k % block_k != 0:
        raise ValueError(f"K ({k}) must be divisible by block_k ({block_k}).")
    tiles = x.reshape(m, k // block_k, block_k)
    scales = tiles.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / FP8_E4M3FN_MAX
    tiles_dq = simulate_fp8_e4m3fn(tiles / scales) * scales
    return tiles_dq.reshape(m, k)


def quantize_dequantize_fp8_block_128x128(
    w: torch.Tensor, block_n: int = 128, block_k: int = 128
) -> torch.Tensor:
    """DeepSeek-V3 weight quantization: `block_n x block_k` (128x128) blocks in E4M3FN."""
    n, k = w.shape
    if n % block_n != 0 or k % block_k != 0:
        raise ValueError(f"Weight shape ({n}, {k}) must be divisible by ({block_n}, {block_k}).")
    blocks = w.reshape(n // block_n, block_n, k // block_k, block_k)
    scales = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-8) / FP8_E4M3FN_MAX
    blocks_dq = simulate_fp8_e4m3fn(blocks / scales) * scales
    return blocks_dq.reshape(n, k)


def linear_fp8_deepseek_blockwise(
    x: torch.Tensor, w: torch.Tensor, block_size: int = 128
) -> torch.Tensor:
    """DeepSeek-V3 FP8 GEMM: `1x128` activation tiles x `128x128` weight blocks."""
    x_dq = quantize_dequantize_fp8_tile_1x128(x, block_k=block_size)
    w_dq = quantize_dequantize_fp8_block_128x128(w, block_n=block_size, block_k=block_size)
    return x_dq @ w_dq.t()


def format_quant_table(results: List[QuantResult]) -> str:
    header = (
        f"{'Method':<40} | {'SQNR (dB)':>9} | {'MSE':>10} | "
        f"{'CosSim':>8} | {'Eff Bits':>8} | {'vs FP16':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        lines.append(
            f"{r.name:<40} | {r.sqnr_db:9.2f} | {r.mse:10.3e} | "
            f"{r.cosine_sim:8.5f} | {r.effective_weight_bits:8.3f} | {r.compression_vs_fp16:6.2f}x"
        )
    return "\n".join(lines)


def main() -> None:
    x_cal, x_test, w = generate_outlier_linear_problem(
        batch_tokens=256,
        in_features=1024,
        out_features=1024,
        outlier_fraction=0.005,  # ~5 emergent outlier channels across 1024 (realistic LLM sparsity)
        outlier_scale=50.0,
        seed=42,
    )
    y_ref = x_test @ w.t()

    # 1) W8A8 Naive vs SmoothQuant
    y_w8a8 = linear_w8a8_naive(x_test, w)
    sq_scales = compute_smoothquant_scales(x_cal, w, alpha=0.5)
    y_sq = linear_w8a8_smoothquant(x_test, w, sq_scales)

    # 2) W4A16 RTN vs AWQ (group_size=128 -> 4 bits + 16b scale + 4b zp per 128 weights = 4.156 bits)
    group_size = 128
    w4_eff_bits = 4.0 + (16.0 + 4.0) / group_size
    y_w4_rtn = linear_w4a16_rtn(x_test, w, group_size=group_size)
    awq_scales, best_alpha = search_awq_scales(x_cal, w, group_size=group_size)
    y_w4_awq = linear_w4a16_awq(x_test, w, awq_scales, group_size=group_size)

    # 3) FP8 E4M3FN Per-Tensor vs DeepSeek-V3 Block-wise (128x128 -> 8 + 32/(128*128) = 8.002 bits)
    y_fp8_tensor = linear_fp8_per_tensor(x_test, w)
    y_fp8_ds = linear_fp8_deepseek_blockwise(x_test, w, block_size=128)

    results = [
        evaluate_quantization("W8A8 INT8 Naive (per-tok/per-ch)", y_ref, y_w8a8, 8.031),
        evaluate_quantization("W8A8 INT8 + SmoothQuant (alpha=0.5)", y_ref, y_sq, 8.031),
        evaluate_quantization("W4A16 RTN (group_size=128)", y_ref, y_w4_rtn, w4_eff_bits),
        evaluate_quantization(
            f"W4A16 AWQ (group_size=128, a*={best_alpha:.2f})", y_ref, y_w4_awq, w4_eff_bits
        ),
        evaluate_quantization("FP8 E4M3FN Per-Tensor", y_ref, y_fp8_tensor, 8.000),
        evaluate_quantization("FP8 E4M3FN DeepSeek-V3 (1x128/128x128)", y_ref, y_fp8_ds, 8.002),
    ]

    print("=== Lab 4.3: LLM Quantization Benchmark (1024x1024 Linear, 0.5% 50x Activation Outliers) ===")
    print(format_quant_table(results))

    sq_gain = results[1].sqnr_db - results[0].sqnr_db
    awq_mse_drop = results[2].mse / max(results[3].mse, 1e-12)
    fp8_gain = results[5].sqnr_db - results[4].sqnr_db
    print(
        f"\nKey Insights:\n"
        f"  - SmoothQuant boosts W8A8 SQNR by +{sq_gain:.1f} dB by migrating outlier scale to W.\n"
        f"  - AWQ cuts W4A16 MSE by {awq_mse_drop:.2f}x on held-out activations at identical 4.16 bits/w.\n"
        f"  - DeepSeek-V3 block-wise FP8 boosts SQNR by +{fp8_gain:.1f} dB over per-tensor FP8!"
    )


if __name__ == "__main__":
    main()
