#!/usr/bin/env python3
"""
Lab 2.2: Production-Quality Triton GPU Kernels (Tier 2 Colab T4/L4 & Tier 3 RTX PRO 6000)
=========================================================================================
手写三大现代 LLM 核心融合 GPU 算子 (OpenAI Triton)：
1. **Fused RMSNorm Kernel** (`_triton_rmsnorm_fwd_kernel`):
   将平方、行归约均值、倒数平方根与权重缩放融合到单个 Kernel，仅读写 HBM 一次，
   消除 PyTorch Eager 多 Kernel 中间张量写回，逼近 GPU 显存带宽极限 (RTX PRO 6000 ~1.79 TB/s)。
2. **Fused Online Softmax Kernel** (`_triton_online_softmax_fwd_kernel`):
   将整行加载进片上 SRAM 寄存器，单 Kernel 完成数值稳定 Softmax，消除 3-pass HBM 往返。
3. **Tiled FlashAttention-2 Forward Kernel** (`_triton_flash_attn_fwd_kernel`):
   使用 `tl.dot` 调用 Tensor Core，结合 SRAM 分块与 Online Softmax 缩放 (含 Causal Mask)。

跨平台兼容说明：
- 在 CUDA + Triton 环境 (Colab T4/L4 或 RTX PRO 6000 Blackwell) 自动调度真实 Triton Kernel；
- 在无 Triton 的 Mac CPU/MPS 环境自动安全回退到 PyTorch 参考实现，保证代码可导入与单测验证。

运行方式 (GPU 服务器 / Colab):
    python labs/02_gpu_kernels/lab2_2_triton_fused_softmax_rmsnorm_gpu.py --benchmark
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import print_table, seed_everything

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


# ===========================================================================
# Triton Kernels (仅在安装 triton 时编译注册)
# ===========================================================================
if HAS_TRITON:

    @triton.jit
    def _triton_rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        N_COLS: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """单遍融合 RMSNorm Kernel: 每个 Program (CTA) 处理输入矩阵的 1 行."""
        row_idx = tl.program_id(axis=0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS

        x_ptrs = X_ptr + row_idx * stride_x_row + cols
        y_ptrs = Y_ptr + row_idx * stride_y_row + cols

        # 1. 从 HBM 加载整行并转为 FP32 保证规约精度
        x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        # 2. 在片上寄存器/SRAM 内一次完成 RMS 规约与缩放（零中间 HBM 写回！）
        mean_sq = tl.sum(x * x, axis=0) / N_COLS
        rstd = tl.rsqrt(mean_sq + EPS)
        y = x * rstd * w

        # 3. 将融合结果直接写回 HBM
        tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_online_softmax_fwd_kernel(
        X_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        N_COLS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """融合行级 Softmax Kernel: 整行驻留 SRAM，彻底消除多 Pass HBM 访存."""
        row_idx = tl.program_id(axis=0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS

        x_ptrs = X_ptr + row_idx * stride_x_row + cols
        y_ptrs = Y_ptr + row_idx * stride_y_row + cols

        x = tl.load(x_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
        row_max = tl.max(x, axis=0)
        numerator = tl.exp(x - row_max)
        denominator = tl.sum(numerator, axis=0)
        y = numerator / denominator

        tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_flash_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_om,
        stride_od,
        N_CTX,
        SM_SCALE,
        IS_CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """精简教学版 FlashAttention-2 Forward Triton Kernel.

        Grid: (cdiv(N_CTX, BLOCK_M), B * H)
        每个 CTA 独占一个 Q 块 [BLOCK_M, HEAD_DIM]，内层流式遍历 K/V 块并调用 Tensor Core `tl.dot`。
        """
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        # 计算当前 batch*head 偏移（假设输入连续或通过 B*H 扁平化传入）
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n_base = tl.arange(0, BLOCK_N)

        q_ptrs = Q_ptr + pid_bh * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q_mask = offs_m[:, None] < N_CTX
        q = tl.load(q_ptrs, mask=q_mask, other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        # Causal 模式下仅需遍历到当前 Q 块最末行，自动跳过上三角空块！
        end_n = tl.minimum((pid_m + 1) * BLOCK_M, N_CTX) if IS_CAUSAL else N_CTX

        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + offs_n_base
            kv_mask = offs_n[:, None] < N_CTX

            k_ptrs = K_ptr + pid_bh * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + pid_bh * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

            k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
            v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

            # Tensor Core 矩阵乘: [BLOCK_M, D] @ [D, BLOCK_N] -> [BLOCK_M, BLOCK_N]
            qk = tl.dot(q, tl.trans(k)) * SM_SCALE

            # 越界与因果掩码
            col_valid = offs_n[None, :] < N_CTX
            if IS_CAUSAL:
                causal_valid = offs_m[:, None] >= offs_n[None, :]
                qk = tl.where(col_valid & causal_valid, qk, -float("inf"))
            else:
                qk = tl.where(col_valid, qk, -float("inf"))

            # Online Softmax 动态缩放
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        # 延迟归一化并写回 HBM
        out = acc / l_i[:, None]
        o_ptrs = O_ptr + pid_bh * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=q_mask)


# ===========================================================================
# High-Level Wrappers (Triton on CUDA + PyTorch Fallback on Mac CPU/MPS)
# ===========================================================================
def pytorch_rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """PyTorch Eager 多算子参考实现（用于精度对拍与带宽基线）."""
    x_fp32 = x.float()
    rstd = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * rstd).to(x.dtype) * weight


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """自动调度 Triton Fused RMSNorm (CUDA) 或 PyTorch 回退 (CPU/MPS)."""
    if not (HAS_TRITON and x.is_cuda):
        return pytorch_rmsnorm_ref(x, weight, eps)

    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    block_size = triton.next_power_of_2(n_cols)
    num_warps = 4 if block_size <= 2048 else 8
    _triton_rmsnorm_fwd_kernel[(n_rows,)](
        x_2d,
        weight,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        N_COLS=n_cols,
        EPS=eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y_2d.view(orig_shape)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """自动调度 Triton Fused Softmax (CUDA) 或 PyTorch 回退 (CPU/MPS)."""
    if not (HAS_TRITON and x.is_cuda):
        return F.softmax(x.float(), dim=-1).to(x.dtype)

    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    block_size = triton.next_power_of_2(n_cols)
    num_warps = 4 if block_size <= 2048 else 8
    _triton_online_softmax_fwd_kernel[(n_rows,)](
        x_2d,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        N_COLS=n_cols,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y_2d.view(orig_shape)


def triton_flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True) -> torch.Tensor:
    """自动调度 Triton FlashAttention-2 (CUDA) 或 PyTorch SDPA 回退."""
    if not (HAS_TRITON and q.is_cuda):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    bsz, n_heads, n_ctx, head_dim = q.shape
    if head_dim not in (32, 64, 128):
        raise ValueError(f"Triton demo FlashAttention supports head_dim in (32, 64, 128), got {head_dim}")

    q_flat = q.contiguous().view(bsz * n_heads, n_ctx, head_dim)
    k_flat = k.contiguous().view(bsz * n_heads, n_ctx, head_dim)
    v_flat = v.contiguous().view(bsz * n_heads, n_ctx, head_dim)
    o_flat = torch.empty_like(q_flat)

    block_m = 64
    block_n = 64
    grid = (triton.cdiv(n_ctx, block_m), bsz * n_heads)
    _triton_flash_attn_fwd_kernel[grid](
        q_flat,
        k_flat,
        v_flat,
        o_flat,
        0,
        q_flat.stride(0),
        q_flat.stride(1),
        q_flat.stride(2),
        0,
        k_flat.stride(0),
        k_flat.stride(1),
        k_flat.stride(2),
        0,
        v_flat.stride(0),
        v_flat.stride(1),
        v_flat.stride(2),
        0,
        o_flat.stride(0),
        o_flat.stride(1),
        o_flat.stride(2),
        N_CTX=n_ctx,
        SM_SCALE=1.0 / math.sqrt(head_dim),
        IS_CAUSAL=causal,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=4,
        num_stages=2,
    )
    return o_flat.view(bsz, n_heads, n_ctx, head_dim)


# ===========================================================================
# Benchmark Harness (Bandwidth GB/s & Speedup)
# ===========================================================================
def _time_fn(fn, warmup: int = 10, iters: int = 50, is_cuda: bool = False) -> float:
    """返回平均单次耗时 (ms)."""
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters


def run_verification_and_benchmark(do_benchmark: bool = False) -> Tuple[float, float, float]:
    """验证三个算子的精度，并在 --benchmark 模式下输出有效带宽 (GB/s) 对比表."""
    seed_everything(42)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float32

    backend = f"Triton {triton.__version__} on {torch.cuda.get_device_name(0)}" if (HAS_TRITON and use_cuda) else f"PyTorch Fallback on {device}"
    print(f"=== Lab 2.2: Triton Fused Kernels ({backend}, dtype={dtype}) ===")

    # 1. RMSNorm 精度验证
    x = torch.randn(512, 4096, device=device, dtype=dtype)
    w = torch.ones(4096, device=device, dtype=dtype)
    rms_tri = fused_rmsnorm(x, w)
    rms_ref = pytorch_rmsnorm_ref(x, w)
    rms_err = (rms_tri.float() - rms_ref.float()).abs().max().item()

    # 2. Softmax 精度验证
    sm_tri = fused_softmax(x)
    sm_ref = F.softmax(x.float(), dim=-1).to(dtype)
    sm_err = (sm_tri.float() - sm_ref.float()).abs().max().item()

    # 3. FlashAttention-2 精度验证
    q = torch.randn(2, 8, 256, 64, device=device, dtype=dtype)
    k = torch.randn(2, 8, 256, 64, device=device, dtype=dtype)
    v = torch.randn(2, 8, 256, 64, device=device, dtype=dtype)
    fa_tri = triton_flash_attention(q, k, v, causal=True)
    fa_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    fa_err = (fa_tri.float() - fa_ref.float()).abs().max().item()

    print(f"  RMSNorm max abs diff      : {rms_err:.2e}")
    print(f"  Softmax max abs diff      : {sm_err:.2e}")
    print(f"  FlashAttn-2 max abs diff  : {fa_err:.2e}")

    if do_benchmark:
        m, n = (4096, 4096) if use_cuda else (256, 1024)
        xb = torch.randn(m, n, device=device, dtype=dtype)
        wb = torch.ones(n, device=device, dtype=dtype)
        bytes_rw = 2 * xb.numel() * xb.element_size()  # 1 read + 1 write ideal traffic

        t_rms_ref = _time_fn(lambda: pytorch_rmsnorm_ref(xb, wb), is_cuda=use_cuda)
        t_rms_tri = _time_fn(lambda: fused_rmsnorm(xb, wb), is_cuda=use_cuda)
        t_sm_ref = _time_fn(lambda: F.softmax(xb, dim=-1), is_cuda=use_cuda)
        t_sm_tri = _time_fn(lambda: fused_softmax(xb), is_cuda=use_cuda)

        print_table(
            headers=["Kernel", "Ref Latency", "Fused Latency", "Speedup", "Effective BW (Fused)"],
            rows=[
                [
                    f"RMSNorm ({m}x{n})",
                    f"{t_rms_ref:.3f} ms",
                    f"{t_rms_tri:.3f} ms",
                    f"{t_rms_ref / t_rms_tri:.2f}x",
                    f"{(bytes_rw / (t_rms_tri * 1e-3)) / 1e9:.1f} GB/s",
                ],
                [
                    f"Softmax ({m}x{n})",
                    f"{t_sm_ref:.3f} ms",
                    f"{t_sm_tri:.3f} ms",
                    f"{t_sm_ref / t_sm_tri:.2f}x",
                    f"{(bytes_rw / (t_sm_tri * 1e-3)) / 1e9:.1f} GB/s",
                ],
            ],
            title="Memory-Bound Kernel Fusion Benchmark",
        )

    return rms_err, sm_err, fa_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2.2: Triton Fused RMSNorm, Softmax & FlashAttention-2")
    parser.add_argument("--benchmark", action="store_true", help="Run latency and effective HBM bandwidth benchmark")
    args = parser.parse_args()
    run_verification_and_benchmark(do_benchmark=args.benchmark)


if __name__ == "__main__":
    main()
