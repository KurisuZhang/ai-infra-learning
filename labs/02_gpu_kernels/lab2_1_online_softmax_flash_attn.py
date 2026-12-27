#!/usr/bin/env python3
"""
Lab 2.1: Online Softmax & Tiled FlashAttention-2 with Exact HBM IO Counter (Tier 1: Mac CPU)
============================================================================================
本实验从零实现 FlashAttention-2 的核心算法与 HBM/SRAM 访存定量分析：
1. 对比传统 3-pass Safe Softmax 与单遍流式 **Online Softmax** (Milakov & Gimelshein)
2. 实现标准物化注意力 (Standard Materialized Attention, O(N^2) HBM 读写)
3. 实现分块融合 **FlashAttention-2** (外层遍历 Q 块 B_r，内层遍历 K/V 块 B_c，
   在线动态缩放 running max/sum，并将最终除以 l_i 延迟到内层循环结束后！支持 Causal Skip)
4. 内置精确 **HBM IO Byte Counter**，定量验证 FlashAttention-2 彻底消除 O(N^2) 中间矩阵读写，
   且与 PyTorch 原生 `F.scaled_dot_product_attention` 误差 < 1e-5！

运行方式:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/02_gpu_kernels/lab2_1_online_softmax_flash_attn.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import format_bytes, print_table, seed_everything


# ---------------------------------------------------------------------------
# Part 1: Safe Softmax (3-pass) vs Online Softmax (2-pass / tiled 1-pass stats)
# ---------------------------------------------------------------------------
def safe_softmax_3pass(x: torch.Tensor) -> torch.Tensor:
    """传统 Safe Softmax: 需要 3 遍读取/遍历整行向量 (求 max -> 求 sum(exp) -> 归一化)."""
    m = x.max(dim=-1, keepdim=True).values
    exp_x = torch.exp(x - m)
    denom = exp_x.sum(dim=-1, keepdim=True)
    return exp_x / denom


def online_softmax_tiled(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """分块 Online Softmax: 仅需 1 遍流式扫描即可同时算出精确的全局 (m, l)，再做 1 次归一化.

    核心递推公式 (对于第 j 个数据块 x_j):
        m_new = max(m_old, max(x_j))
        l_new = l_old * exp(m_old - m_new) + sum(exp(x_j - m_new))
    这一递推正是 FlashAttention 在 SRAM 中分块计算 Attention 而无需物化整行 S 的数学基石！
    """
    *leading, n = x.shape
    m = torch.full((*leading, 1), float("-inf"), dtype=torch.float32, device=x.device)
    l = torch.zeros((*leading, 1), dtype=torch.float32, device=x.device)

    x_fp32 = x.float()
    for start in range(0, n, block_size):
        block = x_fp32[..., start : start + block_size]
        block_max = block.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, block_max)
        # 当首次遇到非 -inf 值时，m=-inf -> exp(-inf - m_new) = 0，避免 NaN
        scale_old = torch.where(torch.isneginf(m), torch.zeros_like(m), torch.exp(m - m_new))
        l = l * scale_old + torch.exp(block - m_new).sum(dim=-1, keepdim=True)
        m = m_new

    out = torch.exp(x_fp32 - m) / l
    return out.to(x.dtype)


# ---------------------------------------------------------------------------
# Part 2: HBM IO Byte Counter & Standard vs FlashAttention-2
# ---------------------------------------------------------------------------
@dataclass
class IOStats:
    """记录单次 Attention 前向的 HBM 读写流量与片上 SRAM 峰值占用."""

    algorithm: str
    hbm_read_bytes: int
    hbm_write_bytes: int
    sram_peak_bytes: int
    tiles_computed: int = 0
    tiles_skipped_causal: int = 0

    @property
    def total_hbm_bytes(self) -> int:
        return self.hbm_read_bytes + self.hbm_write_bytes


def standard_attention_with_io(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    elem_bytes: int = 2,
) -> Tuple[torch.Tensor, IOStats]:
    """标准物化 Attention (3 个独立非融合算子: QK^T -> Softmax -> PV).

    HBM 访存瓶颈分析 (以 BF16 elem_bytes=2 计):
      1) S = Q @ K^T: 读 Q (Nd), 读 K (Nd), 写 S (N^2)   [O(N^2) HBM 写入!]
      2) P = softmax(S): 读 S (N^2), 写 P (N^2)           [O(N^2) HBM 读写!]
      3) O = P @ V: 读 P (N^2), 读 V (Nd), 写 O (Nd)      [O(N^2) HBM 读取!]
      合计每头每批次 HBM 流量 = (4 N d + 4 N^2) * elem_bytes
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)

    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
    out = torch.matmul(probs, v)

    nd_bytes = bsz * n_heads * seq_len * head_dim * elem_bytes
    n2_bytes = bsz * n_heads * seq_len * seq_len * elem_bytes

    # 读: Q, K, S, P, V -> 3*Nd + 2*N^2; 写: S, P, O -> 1*Nd + 2*N^2
    stats = IOStats(
        algorithm="Standard Materialized",
        hbm_read_bytes=3 * nd_bytes + 2 * n2_bytes,
        hbm_write_bytes=1 * nd_bytes + 2 * n2_bytes,
        sram_peak_bytes=0,  # 非融合算子将完整 N^2 矩阵落盘至 HBM
    )
    return out, stats


def flash_attention_v2_tiled(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_r: int = 32,
    block_c: int = 32,
    causal: bool = True,
    elem_bytes: int = 2,
) -> Tuple[torch.Tensor, IOStats]:
    """从零实现 **FlashAttention-2** 分块在线 Softmax 算法 + 精确 HBM IO 计数.

    相比 FlashAttention-1 的关键改进 (Dao, 2023):
    1. 循环顺序反转：外层遍历 Q 块 (i = 0..T_r-1)，内层遍历 K/V 块 (j = 0..T_c-1)，
       使每个线程块 (CTA) 独立负责一个输出块 O_i，减少对 O_i 的 HBM 重复读写！
    2. 延迟归一化：内层循环只维护未归一化的累加器 O_acc，用 alpha = exp(m_old - m_new)
       缩放旧 O_acc，直到内层循环全部结束后才一次性执行 O_i = O_acc / l_i！
    3. 因果掩码剪枝 (Causal Skip)：当 K 块起始列 j_start >= Q 块结束行 i_end 时，
       整块位于上三角掩码区，直接跳过不从 HBM 加载 K_j/V_j，直接减半计算与访存！
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty_like(q)

    hbm_read = 0
    hbm_write = 0
    tiles_computed = 0
    tiles_skipped = 0
    bh = bsz * n_heads

    # 单个线程块同时驻留片上 SRAM 的数据结构估算 (Q_i, K_j, V_j, S_ij/P_ij, O_acc)
    # 累加器 O_acc 与 S_ij 在真实 GPU 中采用 FP32 (4 bytes)
    sram_peak_bytes = (
        block_r * head_dim * elem_bytes          # Q_i
        + 2 * block_c * head_dim * elem_bytes    # K_j, V_j
        + block_r * block_c * 4                  # S_ij / P_ij (FP32)
        + block_r * head_dim * 4                 # O_acc (FP32)
    )

    for i_start in range(0, seq_len, block_r):
        i_end = min(i_start + block_r, seq_len)
        br = i_end - i_start

        # 从 HBM 加载 Q_i 到片上 SRAM（整个内层循环只加载 1 次！）
        q_i = q[:, :, i_start:i_end, :].float()  # [B, H, br, d]
        hbm_read += bh * br * head_dim * elem_bytes

        # 在片上寄存器/SRAM 初始化 O_acc, m_i, l_i
        o_acc = torch.zeros((bsz, n_heads, br, head_dim), dtype=torch.float32, device=q.device)
        m_i = torch.full((bsz, n_heads, br, 1), float("-inf"), dtype=torch.float32, device=q.device)
        l_i = torch.zeros((bsz, n_heads, br, 1), dtype=torch.float32, device=q.device)

        for j_start in range(0, seq_len, block_c):
            j_end = min(j_start + block_c, seq_len)
            bc = j_end - j_start

            # Causal Skip: 整块严格位于对角线上方 (k_pos > max q_pos)，直接跳过加载与计算！
            if causal and j_start >= i_end:
                tiles_skipped += 1
                continue

            tiles_computed += 1
            # 从 HBM 流式加载 K_j, V_j 到片上 SRAM
            k_j = k[:, :, j_start:j_end, :].float()  # [B, H, bc, d]
            v_j = v[:, :, j_start:j_end, :].float()  # [B, H, bc, d]
            hbm_read += bh * 2 * bc * head_dim * elem_bytes

            # 1) 在 SRAM 内计算分块注意力得分 S_ij: [B, H, br, bc]
            s_ij = torch.matmul(q_i, k_j.transpose(-2, -1)) * scale

            # 仅对跨越对角线的块施加因果掩码
            if causal and j_end > i_start:
                q_idx = torch.arange(i_start, i_end, device=q.device).unsqueeze(1)
                k_idx = torch.arange(j_start, j_end, device=q.device).unsqueeze(0)
                s_ij = s_ij.masked_fill((k_idx > q_idx).unsqueeze(0).unsqueeze(0), float("-inf"))

            # 2) Online Softmax 更新 m_i, l_i 以及重新缩放旧的 o_acc
            m_ij = s_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_ij)

            # 若整行目前全为 -inf (例如特殊掩码)，保护 exp 防止 (-inf) - (-inf) = NaN
            alpha = torch.where(
                torch.isneginf(m_i) | torch.isneginf(m_new),
                torch.zeros_like(m_i),
                torch.exp(m_i - m_new),
            )
            p_tilde = torch.where(
                torch.isneginf(s_ij),
                torch.zeros_like(s_ij),
                torch.exp(s_ij - m_new),
            )

            l_i = l_i * alpha + p_tilde.sum(dim=-1, keepdim=True)
            o_acc = o_acc * alpha + torch.matmul(p_tilde, v_j)
            m_i = m_new

        # 3) 内层循环结束后，仅做 1 次归一化并写回 HBM (O_i + 反向传播所需的 logsumexp L_i)
        o_i = o_acc / l_i.clamp(min=1e-12)
        out[:, :, i_start:i_end, :] = o_i.to(q.dtype)
        hbm_write += bh * br * head_dim * elem_bytes  # 写回 O_i
        hbm_write += bh * br * 4                      # 写回 FP32 logsumexp L_i = m_i + log(l_i)

    stats = IOStats(
        algorithm=f"FlashAttention-2 (Br={block_r}, Bc={block_c})",
        hbm_read_bytes=hbm_read,
        hbm_write_bytes=hbm_write,
        sram_peak_bytes=sram_peak_bytes,
        tiles_computed=tiles_computed,
        tiles_skipped_causal=tiles_skipped,
    )
    return out, stats


def main() -> None:
    seed_everything(42)
    print("=== Lab 2.1: Online Softmax & FlashAttention-2 Exact Equivalence + IO Analysis ===")

    # 1. Online Softmax 验证
    logits = torch.randn(4, 127) * 5.0
    sm_ref = F.softmax(logits, dim=-1)
    sm_3p = safe_softmax_3pass(logits)
    sm_on = online_softmax_tiled(logits, block_size=16)
    print(f"[1] Online Softmax max abs diff vs F.softmax: {(sm_on - sm_ref).abs().max().item():.2e}")
    print(f"    3-pass Softmax max abs diff vs F.softmax: {(sm_3p - sm_ref).abs().max().item():.2e}")

    # 2. FlashAttention-2 数值等价性验证 (非整除序列长度 N=137, causal & non-causal)
    bsz, n_heads, seq_len, head_dim = 2, 4, 137, 64
    q = torch.randn(bsz, n_heads, seq_len, head_dim)
    k = torch.randn(bsz, n_heads, seq_len, head_dim)
    v = torch.randn(bsz, n_heads, seq_len, head_dim)

    for causal in (False, True):
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        fa_out, _ = flash_attention_v2_tiled(q, k, v, block_r=32, block_c=32, causal=causal)
        err = (fa_out - ref).abs().max().item()
        print(f"[2] FlashAttention-2 (N={seq_len}, causal={str(causal):5s}) max abs diff vs SDPA: {err:.2e}")

    # 3. 随着序列长度 N 增长，对比 Standard Attention vs FlashAttention-2 的 HBM 访存字节数
    rows = []
    for n in (128, 256, 512, 1024):
        q_s = torch.randn(1, 8, n, 64)
        k_s = torch.randn(1, 8, n, 64)
        v_s = torch.randn(1, 8, n, 64)
        _, std_io = standard_attention_with_io(q_s, k_s, v_s, causal=True, elem_bytes=2)
        _, fa_io = flash_attention_v2_tiled(q_s, k_s, v_s, block_r=64, block_c=64, causal=True, elem_bytes=2)
        ratio = std_io.total_hbm_bytes / fa_io.total_hbm_bytes
        rows.append([
            n,
            format_bytes(std_io.total_hbm_bytes),
            format_bytes(fa_io.total_hbm_bytes),
            f"{ratio:.2f}x",
            format_bytes(fa_io.sram_peak_bytes),
            f"{fa_io.tiles_computed}/{fa_io.tiles_computed + fa_io.tiles_skipped_causal}",
        ])
    print_table(
        headers=["SeqLen N", "Standard HBM IO", "FlashAttn-2 HBM IO", "IO Reduction", "SRAM/CTA", "Active/Total Tiles"],
        rows=rows,
        title="HBM IO Scaling Comparison (B=1, H=8, d=64, Causal, BF16)",
    )


if __name__ == "__main__":
    main()
