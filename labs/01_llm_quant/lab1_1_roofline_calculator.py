#!/usr/bin/env python3
"""
Lab 1.1: Quantitative LLM Roofline & Back-of-the-Envelope Calculator (Tier 1: Mac CPU)
======================================================================================
本实验实现现代大模型推理的**量化分析 (Back-of-the-Envelope) 与 Roofline 性能建模器**：
1. 精确参数量与 KV Cache 显存计算（覆盖 Dense GQA 与 DeepSeek-V3 MLA + MoE 架构）
2. Prefill (计算密集型) vs Decode (访存密集型) 的 FLOPs、HBM 访存字节数、算术强度 (AI) 计算
3. 硬件拐点 (Ridge Point) 与临界批量大小 (Critical Batch Size B*) 推导
4. 跨硬件 (RTX PRO 6000 96GB Blackwell / H100 / A100 / L4 / T4) 与跨精度 (BF16 / FP8 / W4A16)
   的 TTFT、TPOT、吞吐量与单卡显存可行性评估。

运行方式:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/01_llm_quant/lab1_1_roofline_calculator.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# 确保直接运行脚本时可以导入 labs/common
_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.hardware_specs import (
    GPU_SPECS,
    MODEL_SPECS,
    GPUSpec,
    ModelSpec,
    get_gpu_spec,
    get_model_spec,
)
from common.utils import format_bytes, format_flops, print_table


PRECISION_WEIGHT_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "w4a16": 0.5,
    "fp4": 0.5,
}


def weight_bytes_per_param(precision: str) -> float:
    """返回指定权重精度下每参数占用的平均字节数."""
    p = precision.lower()
    if p not in PRECISION_WEIGHT_BYTES:
        raise ValueError(f"Unsupported precision '{precision}'. Choose from {list(PRECISION_WEIGHT_BYTES)}")
    return PRECISION_WEIGHT_BYTES[p]


def kv_bytes_per_elem(kv_precision: str) -> float:
    """返回 KV Cache 元素字节数 (BF16=2B, FP8=1B)."""
    p = kv_precision.lower()
    if p in ("fp32",):
        return 4.0
    if p in ("bf16", "fp16"):
        return 2.0
    if p in ("fp8", "int8"):
        return 1.0
    raise ValueError(f"Unsupported KV precision '{kv_precision}'")


def expected_moe_weight_bytes(model: ModelSpec, num_tokens: int, precision: str) -> float:
    """估算单次前向中实际需要从 HBM 读取的权重字节数（考虑 MoE 专家激活概率）.

    - Dense 模型：所有权重均须读取一次。
    - MoE 模型：非路由参数（Embedding/Attention/Shared Experts/Dense Layers）必读；
      对于路由专家，每个 Token 独立选择 top_k / E 个专家（理想均匀路由近似），
      经过 N 个 Token 后，单个专家被至少 1 个 Token 命中的概率为：
          P(hit) = 1 - (1 - top_k / n_routed_experts) ^ N
      当 N=1 (Decode Batch=1) 时，仅读取激活专家 (~37B for DeepSeek-V3)；
      当 N 很大 (Prefill 或大 Batch Decode) 时，几乎所有 256 个专家都会被命中读取！
    """
    b_w = weight_bytes_per_param(precision)
    if not model.is_moe:
        return model.total_params * b_w

    n_moe_layers = model.n_layers - model.n_dense_layers
    routed_params = n_moe_layers * model.n_routed_experts * 3 * model.d_model * model.moe_d_ff
    always_read_params = model.total_params - routed_params

    p_not_chosen = 1.0 - (model.top_k_experts / model.n_routed_experts)
    hit_prob = 1.0 - (p_not_chosen ** max(1, num_tokens))
    effective_params = always_read_params + routed_params * hit_prob
    return effective_params * b_w


def attention_head_dims(model: ModelSpec) -> Tuple[int, int]:
    """返回单头 (d_qk, d_v)，统一支持 GQA 与 DeepSeek MLA."""
    if model.use_mla:
        return (model.qk_nope_head_dim + model.qk_rope_head_dim, model.v_head_dim)
    return (model.head_dim, model.head_dim)


@dataclass
class PhaseMetrics:
    """单阶段 (Prefill 或 Decode) 的 Roofline 量化分析结果."""

    phase: str
    model_name: str
    gpu_name: str
    precision: str
    batch_size: int
    seq_len: int
    flops: float
    hbm_bytes: float
    arithmetic_intensity: float
    ridge_point: float
    bottleneck: str  # "Compute-Bound" or "Memory-Bound"
    compute_time_ms: float
    memory_time_ms: float
    latency_ms: float
    throughput_tok_s: float
    critical_batch_size: float


@dataclass
class VRAMBudget:
    """单卡显存占用与可行性检查."""

    weights_gb: float
    kv_cache_gb: float
    runtime_overhead_gb: float
    total_gb: float
    gpu_vram_gb: float
    fits: bool
    headroom_gb: float


def estimate_vram_budget(
    model: ModelSpec,
    gpu: GPUSpec,
    precision: str = "bf16",
    kv_precision: str = "bf16",
    batch_size: int = 1,
    total_seq_len: int = 4096,
    overhead_ratio: float = 0.08,
) -> VRAMBudget:
    """估算单卡静态显存 + KV Cache + 运行时开销 (CUDA Graph/激活缓冲)."""
    gb = 1024.0 ** 3
    weights_gb = (model.total_params * weight_bytes_per_param(precision)) / gb
    kv_bytes = batch_size * total_seq_len * model.kv_cache_bytes_per_token(kv_bytes_per_elem(kv_precision))
    kv_cache_gb = kv_bytes / gb
    # 运行时开销包括 PyTorch/CUDA context (~1.5 GB) + 临时激活/CUDA Graph 缓存
    runtime_overhead_gb = 1.5 + overhead_ratio * weights_gb
    total_gb = weights_gb + kv_cache_gb + runtime_overhead_gb
    headroom_gb = gpu.vram_gb - total_gb
    return VRAMBudget(
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        runtime_overhead_gb=runtime_overhead_gb,
        total_gb=total_gb,
        gpu_vram_gb=gpu.vram_gb,
        fits=total_gb <= gpu.vram_gb,
        headroom_gb=headroom_gb,
    )


def critical_batch_size_decode(gpu: GPUSpec, precision: str = "bf16") -> float:
    """计算 Dense LLM Decode 阶段线性层达到计算瓶颈所需的临界批量大小 B*.

    推导：
        对任意权重矩阵 W，处理 B 个 Decode Token 的矩阵乘：
        - 计算量 FLOPs ≈ 2 * P * B
        - 权重访存 Bytes ≈ P * b_w  (忽略相对较小的激活读写与极短上下文 KV Cache)
        - 算术强度 AI = 2 * B / b_w
        令 AI = RidgePoint，得：
            B* = (b_w / 2) * RidgePoint
    可见：采用 W4A16 (b_w=0.5, 仍用 BF16 Tensor Core) 可将临界 Batch Size 降低 4 倍！
    """
    b_w = weight_bytes_per_param(precision)
    return 0.5 * b_w * gpu.ridge_point(precision)


def analyze_prefill(
    model: ModelSpec,
    gpu: GPUSpec,
    prompt_len: int = 2048,
    batch_size: int = 1,
    precision: str = "bf16",
    kv_precision: str = "bf16",
    compute_eff: float = 1.0,
    mem_eff: float = 1.0,
) -> PhaseMetrics:
    """Roofline Prefill 阶段 (TTFT) 量化分析."""
    n_tokens = batch_size * prompt_len
    d_qk, d_v = attention_head_dims(model)

    # 1. 线性层 FLOPs: 2 * P_active * N_tokens
    linear_flops = 2.0 * model.active_params * n_tokens
    # 2. Causal Self-Attention FLOPs: QK^T 与 PV 经下三角掩码后各减半 -> L * B * H * S^2 * (d_qk + d_v)
    attn_flops = float(model.n_layers * batch_size * model.n_heads * (prompt_len ** 2) * (d_qk + d_v))
    total_flops = linear_flops + attn_flops

    # 3. HBM 访存字节数: 模型权重读取 + KV Cache 写入 (+ 少量激活读写，按 FlashAttention 融合近似忽略 O(S^2) 中间矩阵)
    weight_bytes = expected_moe_weight_bytes(model, n_tokens, precision)
    kv_write_bytes = n_tokens * model.kv_cache_bytes_per_token(kv_bytes_per_elem(kv_precision))
    act_io_bytes = 2.0 * model.n_layers * n_tokens * model.d_model * 2.0  # 残差流读取/写回近似 (BF16)
    total_bytes = weight_bytes + kv_write_bytes + act_io_bytes

    ai = total_flops / total_bytes
    ridge = gpu.ridge_point(precision)

    peak_flops_s = gpu.peak_tflops(precision) * 1e12 * compute_eff
    bw_bytes_s = gpu.mem_bandwidth_gb_s * 1e9 * mem_eff

    compute_ms = (total_flops / peak_flops_s) * 1e3
    memory_ms = (total_bytes / bw_bytes_s) * 1e3
    latency_ms = max(compute_ms, memory_ms)
    bottleneck = "Compute-Bound" if compute_ms >= memory_ms else "Memory-Bound"
    throughput = n_tokens / (latency_ms / 1e3)

    return PhaseMetrics(
        phase="Prefill (TTFT)",
        model_name=model.name,
        gpu_name=gpu.name,
        precision=precision,
        batch_size=batch_size,
        seq_len=prompt_len,
        flops=total_flops,
        hbm_bytes=total_bytes,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        bottleneck=bottleneck,
        compute_time_ms=compute_ms,
        memory_time_ms=memory_ms,
        latency_ms=latency_ms,
        throughput_tok_s=throughput,
        critical_batch_size=critical_batch_size_decode(gpu, precision),
    )


def analyze_decode(
    model: ModelSpec,
    gpu: GPUSpec,
    context_len: int = 2048,
    batch_size: int = 1,
    precision: str = "bf16",
    kv_precision: str = "bf16",
    compute_eff: float = 1.0,
    mem_eff: float = 1.0,
) -> PhaseMetrics:
    """Roofline Decode 单步 (TPOT / ITL) 量化分析."""
    d_qk, d_v = attention_head_dims(model)

    # 1. 线性层 FLOPs: 每步为 batch_size 个新 token 做投影
    linear_flops = 2.0 * model.active_params * batch_size
    # 2. Decode Attention FLOPs: 1 个 query 与历史 context_len 个 K/V 做点积与加权和
    #    QK^T: 2 * S * d_qk, PV: 2 * S * d_v -> 2 * L * B * H * S * (d_qk + d_v)
    attn_flops = 2.0 * model.n_layers * batch_size * model.n_heads * context_len * (d_qk + d_v)
    total_flops = linear_flops + attn_flops

    # 3. HBM 访存字节数: 每生成一个 token 都必须完整扫描一次活跃权重 + 读取全部历史 KV Cache!
    weight_bytes = expected_moe_weight_bytes(model, batch_size, precision)
    kv_read_bytes = batch_size * context_len * model.kv_cache_bytes_per_token(kv_bytes_per_elem(kv_precision))
    total_bytes = weight_bytes + kv_read_bytes

    ai = total_flops / total_bytes
    ridge = gpu.ridge_point(precision)

    peak_flops_s = gpu.peak_tflops(precision) * 1e12 * compute_eff
    bw_bytes_s = gpu.mem_bandwidth_gb_s * 1e9 * mem_eff

    compute_ms = (total_flops / peak_flops_s) * 1e3
    memory_ms = (total_bytes / bw_bytes_s) * 1e3
    latency_ms = max(compute_ms, memory_ms)
    bottleneck = "Compute-Bound" if compute_ms >= memory_ms else "Memory-Bound"
    throughput = batch_size / (latency_ms / 1e3)

    return PhaseMetrics(
        phase="Decode (TPOT)",
        model_name=model.name,
        gpu_name=gpu.name,
        precision=precision,
        batch_size=batch_size,
        seq_len=context_len,
        flops=total_flops,
        hbm_bytes=total_bytes,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        bottleneck=bottleneck,
        compute_time_ms=compute_ms,
        memory_time_ms=memory_ms,
        latency_ms=latency_ms,
        throughput_tok_s=throughput,
        critical_batch_size=critical_batch_size_decode(gpu, precision),
    )


def print_hardware_ridge_table() -> None:
    """打印各代 GPU 的算力、带宽、Roofline 拐点与临界 Batch Size 对比表."""
    rows = []
    for key in ("t4", "l4", "a100_sxm", "rtx_pro_6000", "h100_sxm", "b200_sxm"):
        g = GPU_SPECS[key]
        fp8_str = f"{g.fp8_tflops:.0f}" if g.fp8_tflops else "N/A"
        fp4_str = f"{g.fp4_tflops:.0f}" if g.fp4_tflops else "N/A"
        rows.append([
            g.name,
            f"{g.vram_gb:.0f} GB",
            f"{g.mem_bandwidth_gb_s:.0f} GB/s",
            f"{g.bf16_tflops:.0f}",
            fp8_str,
            fp4_str,
            f"{g.ridge_point('bf16'):.1f}",
            f"{critical_batch_size_decode(g, 'w4a16'):.0f}",
        ])
    print_table(
        headers=[
            "GPU",
            "VRAM",
            "Mem BW",
            "BF16 TFLOPS",
            "FP8 TFLOPS",
            "FP4 TFLOPS",
            "Ridge(BF16)",
            "B*(W4A16)",
        ],
        rows=rows,
        title="1. Hardware Roofline Specifications (Dense Tensor Core Peak)",
    )


def print_model_kv_summary() -> None:
    """打印主流模型参数量与 KV Cache 压缩效率对比 (GQA vs DeepSeek MLA)."""
    rows = []
    for key in ("llama3_8b", "qwen25_32b", "llama3_70b", "deepseek_v3"):
        m = MODEL_SPECS[key]
        kv_bf16 = m.kv_cache_bytes_per_token(2.0)
        kv_32k = kv_bf16 * 32768
        arch_tag = "MLA + MoE" if m.use_mla else f"GQA ({m.n_heads}:{m.n_kv_heads})"
        rows.append([
            m.name,
            arch_tag,
            f"{m.total_params / 1e9:.2f}B",
            f"{m.active_params / 1e9:.2f}B",
            format_bytes(kv_bf16),
            format_bytes(kv_32k),
        ])
    print_table(
        headers=["Model", "Attn / FFN", "Total Params", "Active Params", "KV/tok (BF16)", "KV @ 32K ctx"],
        rows=rows,
        title="2. Modern LLM Parameter & KV Cache Footprint",
    )


def print_rtx_pro_6000_deployment_matrix(prompt_len: int = 2048, batch_size: int = 1) -> None:
    """针对用户的 RTX PRO 6000 96GB 与参考 GPU 打印 Roofline TTFT / TPOT 矩阵."""
    configs = [
        ("llama3_8b", "t4", "w4a16"),
        ("llama3_8b", "l4", "fp8"),
        ("llama3_8b", "rtx_pro_6000", "bf16"),
        ("qwen25_32b", "rtx_pro_6000", "bf16"),
        ("qwen25_32b", "rtx_pro_6000", "fp8"),
        ("llama3_70b", "rtx_pro_6000", "bf16"),
        ("llama3_70b", "rtx_pro_6000", "fp8"),
        ("llama3_70b", "rtx_pro_6000", "w4a16"),
        ("llama3_70b", "h100_sxm", "fp8"),
        ("deepseek_v3", "h100_sxm", "fp8"),
    ]
    rows = []
    for m_key, g_key, prec in configs:
        m = get_model_spec(m_key)
        g = get_gpu_spec(g_key)
        kv_prec = "fp8" if prec == "fp8" else "bf16"
        vram = estimate_vram_budget(m, g, precision=prec, kv_precision=kv_prec, batch_size=batch_size, total_seq_len=prompt_len + 1024)
        pre = analyze_prefill(m, g, prompt_len=prompt_len, batch_size=batch_size, precision=prec, kv_precision=kv_prec)
        dec = analyze_decode(m, g, context_len=prompt_len, batch_size=batch_size, precision=prec, kv_precision=kv_prec)
        fit_str = f"YES ({vram.total_gb:.1f}/{g.vram_gb:.0f}G)" if vram.fits else f"OOM ({vram.total_gb:.1f}/{g.vram_gb:.0f}G)"
        rows.append([
            m.name,
            g.name.replace("NVIDIA ", ""),
            prec.upper(),
            fit_str,
            f"{pre.latency_ms:.1f} ms ({pre.bottleneck[0]})",
            f"{dec.latency_ms:.2f} ms ({dec.bottleneck[0]})",
            f"{dec.throughput_tok_s:.1f} tok/s",
            f"{dec.arithmetic_intensity:.1f} / {dec.ridge_point:.0f}",
        ])
    print_table(
        headers=[
            "Model",
            "GPU",
            "Prec",
            "1-GPU Fit",
            f"Ideal TTFT (S={prompt_len})",
            f"Ideal TPOT (B={batch_size})",
            "Decode Tok/s",
            "Decode AI / Ridge",
        ],
        rows=rows,
        title=f"3. Roofline TTFT & TPOT Matrix (Ideal 100% Eff; C=Compute-Bound, M=Memory-Bound)",
    )


def print_batch_scaling_sweep() -> None:
    """展示 RTX PRO 6000 96GB 运行 Llama-3-70B FP8 时，Batch Size 从 1 增至 512 的瓶颈迁移."""
    m = get_model_spec("llama3_70b")
    g = get_gpu_spec("rtx_pro_6000")
    rows = []
    for bs in (1, 8, 32, 64, 128, 256, 512):
        dec = analyze_decode(m, g, context_len=2048, batch_size=bs, precision="fp8", kv_precision="fp8")
        vram = estimate_vram_budget(m, g, precision="fp8", kv_precision="fp8", batch_size=bs, total_seq_len=2048)
        rows.append([
            bs,
            format_flops(dec.flops),
            format_bytes(dec.hbm_bytes),
            f"{dec.arithmetic_intensity:.1f}",
            dec.bottleneck,
            f"{dec.latency_ms:.2f} ms",
            f"{dec.throughput_tok_s:.0f} tok/s",
            f"{vram.kv_cache_gb:.2f} GB" + (" (OOM!)" if not vram.fits else ""),
        ])
    print_table(
        headers=["Batch", "Decode FLOPs", "HBM Bytes", "AI (F/B)", "Bottleneck", "TPOT", "Total Tok/s", "KV Cache"],
        rows=rows,
        title="4. RTX PRO 6000 (96GB) — Llama-3-70B FP8 Decode Batch Scaling (ctx=2048)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 1.1: Quantitative LLM Roofline Calculator")
    parser.add_argument("--prompt-len", type=int, default=2048, help="Prompt length for Prefill/Decode analysis")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for comparison matrix")
    args = parser.parse_args()

    print_hardware_ridge_table()
    print_model_kv_summary()
    print_rtx_pro_6000_deployment_matrix(prompt_len=args.prompt_len, batch_size=args.batch_size)
    print_batch_scaling_sweep()
    print("\n[Takeaway] 关键洞察:")
    print("  1. Decode B=1 时算术强度极低 (AI ~ 1-2 FLOPs/Byte)，严重受限于显存带宽 (Memory-Bound)；")
    print("  2. RTX PRO 6000 (96GB GDDR7, 1792 GB/s, 原生 FP8/FP4) 可单卡装下 Llama-3-70B FP8 (~77GB)，")
    print("     而 80GB 显卡需要更激进量化；通过 Continuous Batching 增大 Batch 可逼近 Compute-Bound 拐点；")
    print("  3. DeepSeek-V3 MLA 将每 Token KV Cache 压缩至 576 维潜在向量 (~70 KB/tok BF16)，")
    print("     远小于同等 128-head MHA (~4 MB/tok)，直接释放大 Batch 吞吐上限！")


if __name__ == "__main__":
    main()
