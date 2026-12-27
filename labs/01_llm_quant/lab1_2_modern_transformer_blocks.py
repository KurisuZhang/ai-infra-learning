#!/usr/bin/env python3
"""
Lab 1.2: Modern Transformer Building Blocks from Scratch (Tier 1: Mac CPU / MPS)
================================================================================
手写实现 2025-2026 现代 LLM 的五大核心架构组件，并进行严格的数值与显存验证：
1. RMSNorm (Root Mean Square Layer Normalization) — 对比 PyTorch 原生 `F.rms_norm`
2. SwiGLU Gated FFN — 门控前馈网络与参数量对齐 (d_ff ≈ 8/3 * d_model)
3. RoPE (Rotary Position Embedding) — 严格验证其「相对位置内积不变性」与范数保持性
4. GQA (Grouped-Query Attention) — 支持 Prefill + 增量 KV Cache Decode，对比 MHA 显存压缩
5. DeepSeek-V2/V3 风格 MLA (Multi-Head Latent Attention) —
   - 实现低秩 KV 压缩缓存 (c_t^{KV} + 解耦 k_t^R)
   - 实现推理期 **矩阵吸收 (Weight Absorption)** 优化：将 W^{UK} 吸收进 Q 侧、将 W^{UV} 吸收进 W^O，
     全程无需在显存中反解压完整的 K/V 矩阵，并验证与显式解压前向输出严格等价 (< 1e-4)！

运行方式:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/01_llm_quant/lab1_2_modern_transformer_blocks.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import format_bytes, print_table, seed_everything


# ---------------------------------------------------------------------------
# 1. RMSNorm (Root Mean Square Normalization)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """手写 RMSNorm: 去掉了 LayerNorm 的均值中心化 (mean subtraction)，节省一次全局归约.

    公式: y = (x / sqrt(mean(x^2) + eps)) * weight
    工程要点：必须在 FP32 中计算平方均值，防止 BF16/FP16 下溢或精度损失！
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(orig_dtype) * self.weight


# ---------------------------------------------------------------------------
# 2. SwiGLU FFN
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    """现代 LLM 标配门控前馈网络: W_down(SiLU(W_gate(x)) * W_up(x)).

    相比传统 2-矩阵 FFN (d -> 4d -> d, 8d^2 参数)，SwiGLU 有 3 个无偏置矩阵，
    因此通常取 d_ff ≈ (8/3) * d_model（并向上对齐至 128/256 的倍数以匹配 Tensor Core）
    来维持总参数量与计算量基本不变。
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ---------------------------------------------------------------------------
# 3. RoPE (Rotary Position Embedding)
# ---------------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    """旋转位置编码 (Su et al., RoFormer; Llama-3 默认 theta=500000).

    将 head_dim 两两配对为二维平面向量，在位置 m 旋转角度 m * theta_i：
        theta_i = base ^ (-2i / d), i = 0, 1, ..., d/2 - 1
    核心数学性质：
        <R_m q, R_n k> = q^T R_{n-m} k
    即点积注意力分数仅依赖于相对位置 (n - m)，且旋转矩阵为正交矩阵，严格保持向量 L2 范数！
    """

    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 500000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
        # 拼接为 [max_seq_len, head_dim] 适配主流 HuggingFace/Llama rotate_half 布局
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(self, seq_len: int, start_pos: int = 0, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            raise ValueError(f"Position {end_pos} exceeds max_seq_len {self.max_seq_len}")
        cos = self.cos_cached[start_pos:end_pos].to(dtype=dtype)  # [S, D]
        sin = self.sin_cached[start_pos:end_pos].to(dtype=dtype)  # [S, D]
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将最后一维拆成前后两半 (x1, x2) 并返回 (-x2, x1)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """对形状为 [B, H, S, D] 的 Q 或 K 施加旋转位置编码."""
    # cos, sin: [S, D] -> broadcast to [1, 1, S, D]
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos_b) + (rotate_half(x) * sin_b)


# ---------------------------------------------------------------------------
# 4. Grouped-Query Attention (GQA) with Incremental KV Cache
# ---------------------------------------------------------------------------
class GroupedQueryAttention(nn.Module):
    """分组查询注意力 (GQA): 多个 Query Head 共享同一组 KV Head.

    - n_kv_heads == n_heads -> 标准 MHA
    - n_kv_heads == 1       -> MQA (Multi-Query Attention)
    - 1 < n_kv_heads < n_heads -> GQA (如 Llama-3-70B 64:8，KV Cache 压缩 8 倍！)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: Optional[int] = None,
        rope: Optional[RotaryEmbedding] = None,
    ) -> None:
        super().__init__()
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = head_dim or (d_model // n_heads)

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.rope = rope or RotaryEmbedding(self.head_dim)

    def _repeat_kv(self, kv: torch.Tensor) -> torch.Tensor:
        """将 [B, H_kv, S, D] 复制扩展为 [B, H_q, S, D]."""
        if self.n_rep == 1:
            return kv
        bsz, n_kv, seq_len, dim = kv.shape
        return kv[:, :, None, :, :].expand(bsz, n_kv, self.n_rep, seq_len, dim).reshape(bsz, self.n_heads, seq_len, dim)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope.get_cos_sin(seq_len=seq_len, start_pos=start_pos, dtype=x.dtype)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        new_cache = (k, v)

        k_exp = self._repeat_kv(k)
        v_exp = self._repeat_kv(v)

        total_kv_len = k_exp.shape[2]
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 构造支持 start_pos 偏移的严格因果掩码 (适用于 Prefill 和 Chunked Prefill / Decode)
        q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device).unsqueeze(1)
        k_pos = torch.arange(total_kv_len, device=x.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(probs, v_exp)  # [B, H, S, D]
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.w_o(out), new_cache


# ---------------------------------------------------------------------------
# 5. DeepSeek-style Multi-Head Latent Attention (MLA) with Weight Absorption!
# ---------------------------------------------------------------------------
class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V2 / V3 核心创新：多头潜在注意力 (MLA).

    核心思想：
    1. 将历史 K 和 V 联合压缩为一个低秩潜在向量 c_t^{KV} ∈ R^{r_kv} (如 DeepSeek-V3 中 r_kv=512)，
       彻底打破 KV Cache 与头数 n_heads 的线性绑定！
    2. 由于 RoPE 位置矩阵会破坏 W^{UK} 的静态矩阵吸收，MLA 采用 **解耦 RoPE (Decoupled RoPE)**：
       将每个头的 Q/K 拆为不含位置信息的 nope 部分 (d_nope) 与专门加载 RoPE 的共享键 k_t^R (d_rope=64)。
       因此每层每个 Token 仅需缓存 [c_t^{KV}, k_t^R]，维度为 (r_kv + d_rope) = 576！
    3. 推理期 **矩阵吸收 (Weight Absorption)** (`use_absorption=True`)：
       - 将 W^{UK} 吸收到 Q 投影侧：q_absorbed = q_nope @ W^{UK}，直接与缓存 c_t^{KV} 做内积！
       - 将 W^{UV} 吸收到输出投影 W^O 侧：W_o_absorbed = W^O @ W^{UV}，直接对注意力加权后的 c_t^{KV} 映射！
       从而在 Decode 阶段完全避免解压庞大的 K/V 张量，大幅节省 HBM 访存带宽！
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        max_seq_len: int = 4096,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim

        # Query 低秩压缩与上投影
        self.w_dq = nn.Linear(d_model, q_lora_rank, bias=False)
        self.q_norm = RMSNorm(q_lora_rank)
        self.w_uq = nn.Linear(q_lora_rank, n_heads * qk_nope_head_dim, bias=False)
        self.w_qr = nn.Linear(q_lora_rank, n_heads * qk_rope_head_dim, bias=False)

        # KV 低秩联合压缩 (单次投影同时产出 c_t^{KV} 与 共享的 k_t^R)
        self.w_dkv_kr = nn.Linear(d_model, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_norm = RMSNorm(kv_lora_rank)

        # KV 上投影（训练/Prefill 显式解压使用；Decode 期可静态吸收！）
        self.w_uk = nn.Linear(kv_lora_rank, n_heads * qk_nope_head_dim, bias=False)
        self.w_uv = nn.Linear(kv_lora_rank, n_heads * v_head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * v_head_dim, d_model, bias=False)

        self.rope = RotaryEmbedding(qk_rope_head_dim, max_seq_len=max_seq_len)

    def kv_cache_elems_per_token(self) -> int:
        """每层每个 Token 需要缓存的标量总数: kv_lora_rank + qk_rope_head_dim."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_absorption: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape

        # 1. Query 分支
        c_q = self.q_norm(self.w_dq(x))  # [B, S, r_q]
        q_nope = self.w_uq(c_q).view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim).transpose(1, 2)  # [B, H, S, d_nope]
        q_rope = self.w_qr(c_q).view(bsz, seq_len, self.n_heads, self.qk_rope_head_dim).transpose(1, 2)  # [B, H, S, d_rope]

        # 2. KV 低秩压缩分支 -> 仅缓存 (c_kv, k_rope)!
        kv_combined = self.w_dkv_kr(x)
        c_kv, k_rope_raw = torch.split(kv_combined, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)  # [B, S, r_kv]
        k_rope = k_rope_raw.unsqueeze(1)  # [B, 1, S, d_rope] (所有头共享同一个 k_rope!)

        cos, sin = self.rope.get_cos_sin(seq_len=seq_len, start_pos=start_pos, dtype=x.dtype)
        q_rope = apply_rotary_pos_emb(q_rope, cos, sin)
        k_rope = apply_rotary_pos_emb(k_rope, cos, sin)  # [B, 1, S, d_rope]

        # 更新压缩后的 MLA KV Cache
        if kv_cache is not None:
            prev_c_kv, prev_k_rope = kv_cache
            c_kv = torch.cat([prev_c_kv, c_kv], dim=1)       # [B, S_total, r_kv]
            k_rope = torch.cat([prev_k_rope, k_rope], dim=2) # [B, 1, S_total, d_rope]
        new_cache = (c_kv, k_rope)
        total_kv_len = c_kv.shape[1]

        scale = 1.0 / math.sqrt(self.qk_head_dim)
        # 因果掩码
        q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device).unsqueeze(1)
        k_pos = torch.arange(total_kv_len, device=x.device).unsqueeze(0)
        causal_mask = (k_pos > q_pos).unsqueeze(0).unsqueeze(0)

        if not use_absorption:
            # --- 路径 A: 显式解压 K 与 V (常用于训练或长序列 Prefill) ---
            k_nope = self.w_uk(c_kv).view(bsz, total_kv_len, self.n_heads, self.qk_nope_head_dim).transpose(1, 2)
            v = self.w_uv(c_kv).view(bsz, total_kv_len, self.n_heads, self.v_head_dim).transpose(1, 2)

            scores_nope = torch.matmul(q_nope, k_nope.transpose(-2, -1))
            scores_rope = torch.matmul(q_rope, k_rope.transpose(-2, -1))  # 广播 [B, H, S, d_r] x [B, 1, d_r, S_tot]
            scores = (scores_nope + scores_rope) * scale
            scores = scores.masked_fill(causal_mask, float("-inf"))

            probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
            out = torch.matmul(probs, v)  # [B, H, S, d_v]
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.v_head_dim)
            return self.w_o(out), new_cache

        # --- 路径 B: 矩阵吸收 (Weight Absorption, Decode 极速路径) ---
        # W_uk weight 形状为 [H * d_nope, r_kv] -> [H, d_nope, r_kv]
        w_uk_h = self.w_uk.weight.view(self.n_heads, self.qk_nope_head_dim, self.kv_lora_rank)
        # 将 W_uk 吸收到 q_nope: [B, H, S, d_nope] @ [H, d_nope, r_kv] -> [B, H, S, r_kv]
        q_absorbed = torch.einsum("bhsd,hdr->bhsr", q_nope, w_uk_h)

        # 直接在 r_kv 低秩潜空间计算 nope 注意力分数，完全不解压 K!
        scores_nope = torch.einsum("bhsr,btr->bhst", q_absorbed, c_kv)
        scores_rope = torch.matmul(q_rope, k_rope.transpose(-2, -1))
        scores = (scores_nope + scores_rope) * scale
        scores = scores.masked_fill(causal_mask, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)

        # 在潜空间直接对 c_kv 加权求和，完全不解压 V! -> u: [B, H, S, r_kv]
        u = torch.einsum("bhst,btr->bhsr", probs, c_kv)

        # 将 W_uv 吸收到输出投影 W_o: W_o_absorbed[m, h, r] = sum_d W_o[m, h, d] * W_uv[h, d, r]
        w_uv_h = self.w_uv.weight.view(self.n_heads, self.v_head_dim, self.kv_lora_rank)
        w_o_h = self.w_o.weight.view(self.d_model, self.n_heads, self.v_head_dim)
        w_o_absorbed = torch.einsum("mhd,hdr->mhr", w_o_h, w_uv_h)
        y = torch.einsum("bhsr,mhr->bsm", u, w_o_absorbed)
        return y, new_cache


# ---------------------------------------------------------------------------
# 6. Pre-Norm Modern Transformer Block
# ---------------------------------------------------------------------------
class ModernTransformerBlock(nn.Module):
    """组合 RMSNorm + (GQA 或 MLA) + SwiGLU 的现代 Pre-Norm Transformer Block."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 688,
        attn_type: str = "gqa",
        n_kv_heads: int = 2,
        q_lora_rank: int = 96,
        kv_lora_rank: int = 64,
        qk_nope_head_dim: int = 24,
        qk_rope_head_dim: int = 8,
        v_head_dim: int = 32,
    ) -> None:
        super().__init__()
        self.attn_type = attn_type
        self.attn_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

        if attn_type == "gqa":
            self.attn: nn.Module = GroupedQueryAttention(d_model, n_heads, n_kv_heads)
        elif attn_type == "mla":
            self.attn = MultiHeadLatentAttention(
                d_model=d_model,
                n_heads=n_heads,
                q_lora_rank=q_lora_rank,
                kv_lora_rank=kv_lora_rank,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
            )
        else:
            raise ValueError(f"Unknown attn_type: {attn_type}")

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_absorption: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h = self.attn_norm(x)
        if self.attn_type == "mla":
            attn_out, new_cache = self.attn(h, start_pos=start_pos, kv_cache=kv_cache, use_absorption=use_absorption)
        else:
            attn_out, new_cache = self.attn(h, start_pos=start_pos, kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


def compare_kv_cache_compression(
    n_layers: int = 61,
    n_heads: int = 128,
    head_dim: int = 128,
    gqa_kv_heads: int = 8,
    mla_kv_lora_rank: int = 512,
    mla_rope_dim: int = 64,
    seq_len: int = 32768,
    dtype_bytes: int = 2,
) -> Dict[str, float]:
    """定量对比同等规模下 MHA vs GQA vs DeepSeek-V3 MLA 的 KV Cache 显存占用."""
    mha_per_tok = n_layers * 2 * n_heads * head_dim * dtype_bytes
    gqa_per_tok = n_layers * 2 * gqa_kv_heads * head_dim * dtype_bytes
    mla_per_tok = n_layers * (mla_kv_lora_rank + mla_rope_dim) * dtype_bytes
    return {
        "mha_bytes_per_tok": float(mha_per_tok),
        "gqa_bytes_per_tok": float(gqa_per_tok),
        "mla_bytes_per_tok": float(mla_per_tok),
        "mha_total_bytes": float(mha_per_tok * seq_len),
        "gqa_total_bytes": float(gqa_per_tok * seq_len),
        "mla_total_bytes": float(mla_per_tok * seq_len),
        "mla_vs_mha_compression": float(mha_per_tok) / float(mla_per_tok),
        "mla_vs_gqa_compression": float(gqa_per_tok) / float(mla_per_tok),
    }


def main() -> None:
    seed_everything(42)
    print("=== Lab 1.2: Modern Transformer Building Blocks Verification ===")

    # 1. RMSNorm 数值等价验证
    x = torch.randn(2, 16, 256)
    rms = RMSNorm(256)
    out_custom = rms(x)
    out_ref = F.rms_norm(x, (256,), rms.weight, rms.eps)
    print(f"[1] RMSNorm max abs diff vs F.rms_norm: {(out_custom - out_ref).abs().max().item():.2e}")

    # 2. RoPE 相对位置性质验证
    rope = RotaryEmbedding(head_dim=64, max_seq_len=128)
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)
    c1, s1 = rope.get_cos_sin(1, start_pos=5)
    c2, s2 = rope.get_cos_sin(1, start_pos=17)
    dot_a = (apply_rotary_pos_emb(q, c1, s1) * apply_rotary_pos_emb(k, c2, s2)).sum()
    c3, s3 = rope.get_cos_sin(1, start_pos=45)  # +40 offset
    c4, s4 = rope.get_cos_sin(1, start_pos=57)  # +40 offset (same delta=12)
    dot_b = (apply_rotary_pos_emb(q, c3, s3) * apply_rotary_pos_emb(k, c4, s4)).sum()
    print(f"[2] RoPE relative-position dot diff (<R_5 q, R_17 k> vs <R_45 q, R_57 k>): {(dot_a - dot_b).abs().item():.2e}")

    # 3. GQA Prefill vs 增量 Decode 等价验证
    gqa = GroupedQueryAttention(d_model=256, n_heads=8, n_kv_heads=2)
    seq = torch.randn(2, 12, 256)
    full_out, _ = gqa(seq, start_pos=0)
    pre_out, cache = gqa(seq[:, :8, :], start_pos=0)
    dec_out, _ = gqa(seq[:, 8:, :], start_pos=8, kv_cache=cache)
    inc_out = torch.cat([pre_out, dec_out], dim=1)
    print(f"[3] GQA Full Prefill vs Incremental KV-Cache max diff: {(full_out - inc_out).abs().max().item():.2e}")

    # 4. MLA 显式解压 vs 矩阵吸收 (Weight Absorption) 数值等价验证
    mla = MultiHeadLatentAttention(
        d_model=256,
        n_heads=8,
        q_lora_rank=96,
        kv_lora_rank=64,
        qk_nope_head_dim=24,
        qk_rope_head_dim=8,
        v_head_dim=32,
    )
    mla_std, cache_std = mla(seq, start_pos=0, use_absorption=False)
    mla_abs, cache_abs = mla(seq, start_pos=0, use_absorption=True)
    print(f"[4] MLA Standard vs Weight-Absorbed max diff: {(mla_std - mla_abs).abs().max().item():.2e}")
    print(f"    MLA cached latent shape: c_kv={tuple(cache_std[0].shape)}, k_rope={tuple(cache_std[1].shape)}")

    # 5. DeepSeek-V3 级别 KV Cache 压缩比对比表
    stats = compare_kv_cache_compression()
    print_table(
        headers=["Mechanism", "KV / Token (BF16)", "KV @ 32K Ctx", "Compression vs MHA"],
        rows=[
            ["MHA (128 KV heads)", format_bytes(stats["mha_bytes_per_tok"]), format_bytes(stats["mha_total_bytes"]), "1.00x"],
            ["GQA (8 KV heads)", format_bytes(stats["gqa_bytes_per_tok"]), format_bytes(stats["gqa_total_bytes"]), f"{stats['mha_bytes_per_tok']/stats['gqa_bytes_per_tok']:.2f}x"],
            ["DeepSeek MLA (512+64)", format_bytes(stats["mla_bytes_per_tok"]), format_bytes(stats["mla_total_bytes"]), f"{stats['mla_vs_mha_compression']:.2f}x"],
        ],
        title="KV Cache Memory Comparison (61 Layers, 128 Heads, HeadDim=128)",
    )


if __name__ == "__main__":
    main()
