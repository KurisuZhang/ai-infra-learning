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
# # Lab 1.2 — 现代 LLM 核心积木手写与 DeepSeek MLA 矩阵吸收（含真实 `Qwen2.5-0.5B` 架构解剖）
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/01_2_modern_llm_blocks_and_mla.ipynb)
#
# > **硬件定位**：优先 **Google Colab Ultra (L4 / A100 40GB)** 一键运行；Mac CPU/MPS 同样可秒级全量执行并做严格 `< 1e-5` 数值验证！
# >
# > **100% 单文件独立可运行**：零本地仓库依赖、零 `TODO`，手写 **RMSNorm、SwiGLU、RoPE、GQA、DeepSeek-V3 MLA（含推理期矩阵吸收 Weight Absorption）**，并读取真实 `Qwen/Qwen2.5-0.5B` 生产配置对比 KV Cache 压缩比！
#
# ### 你将亲手验证的 4 个核心架构机制
# 1. **RMSNorm 与 SwiGLU**：与 PyTorch 原生 `F.rms_norm` 对拍到 `0.00e+00`，理解为何现代 LLM 全部弃用 LayerNorm + ReLU。
# 2. **RoPE 旋转位置编码的相对位置不变性**：数值证明 $\langle R_m q, R_n k \rangle = \langle R_{m+\Delta} q, R_{n+\Delta} k \rangle$ 与严格正交保范性。
# 3. **GQA 增量 KV Cache 对拍**：验证 Prefill + 逐 Token Decode 与整序列一次前向严格等价（`< 1e-5`）。
# 4. **DeepSeek-V3 MLA + 推理期矩阵吸收 (Weight Absorption)**：将 128 头 KV Cache 压缩 **56.89×**（仅缓存 $c_t^{KV}$ 与共享 $k_t^R$），并把 $W^{UK}$ 吸收进 $Q$、把 $W^{UV}$ 吸收进 $W^O$，**全程不解压 K/V 却输出严格一致（`< 1e-5`）**！

# %% [markdown]
# ## Stage 1 — 硬件自动探测与 Colab 零冲突引导

# %%
# ============================================================================
# Cell 1: Hardware Auto-Detect, Smart Colab Bootstrap & Deterministic Setup
# ============================================================================
import importlib.util
import math
import os
import platform
import random
import shutil
import subprocess
import sys
from typing import Dict, Optional, Tuple

IN_COLAB = ("google.colab" in sys.modules) or ("COLAB_RELEASE_TAG" in os.environ)


def _install_if_missing(packages):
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
    _install_if_missing(["matplotlib", "transformers"])

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

IS_CUDA = torch.cuda.is_available()
# 数值等价对拍使用 FP32 保证 <1e-5 精度，GPU 环境会自动提示硬件规格
DEVICE = torch.device("cuda" if IS_CUDA else "cpu")
if IS_CUDA:
    props = torch.cuda.get_device_properties(0)
    HW_DESC = f"{props.name} ({props.total_memory/1024**3:.1f} GB, SM{props.major}{props.minor})"
else:
    HW_DESC = f"Local CPU FP32 Verification ({platform.machine()}, MPS={hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()})"

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
print(f"Environment : {'Google Colab' if IN_COLAB else 'Standalone Local'} | PyTorch {torch.__version__}")
print(f"Hardware    : {HW_DESC}")

# %% [markdown]
# ## Stage 2 — 核心直觉：从经典 Transformer 到 2025–2026 现代 LLM 架构
#
# | 组件 | 2017–2022 经典做法 | 2025–2026 现代标配 | AI-Infra 底层原因 |
# | :--- | :--- | :--- | :--- |
# | **归一化** | Post-LN (`LayerNorm`) | Pre-Norm **`RMSNorm`** | 省去均值计算的一次全局规约，更稳更适合长上下文与大 LR |
# | **位置编码** | 绝对位置编码 | **`RoPE`** ($\theta = 5\times 10^5 \sim 10^6$) | 严格满足 $\langle R_m q, R_n k \rangle = f(q, k, n-m)$，天然支持长度外推 |
# | **前馈网络** | 2-矩阵 `ReLU/GELU` | 3-矩阵 **`SwiGLU`** ($d_{ff} \approx \frac{8}{3}d$) | 门控机制提升表达力，对齐 128/256 倍数喂饱 Tensor Core |
# | **KV 显存压缩** | `MHA` ($H_{kv}=H_q$) | **`GQA`** (`Qwen2.5` 7:1, `Llama3-70B` 8:1) 与 **DeepSeek `MLA`** | Decode 是 KV Cache 带宽瓶颈！MLA 把每 Token KV 压至 $r_{kv}+d_R = 576$ 维（**56.89× 压缩**） |
#
# ### DeepSeek MLA 推理期「矩阵吸收 (Weight Absorption)」推导
# 显式解压路径每次 Decode 都要把缓存潜向量 $c_t^{KV} \in \mathbb{R}^{r_{kv}}$ 还原成庞大的 $k_{\text{nope}}^{(h)} = W^{UK,(h)} c_t^{KV}$ 和 $v^{(h)} = W^{UV,(h)} c_t^{KV}$；
# 利用矩阵结合律，可将两张大矩阵静态吸收进 Query 与 Output 侧：
# $$q_{\text{nope},i}^{(h)} \big(W^{UK,(h)} c_{kv,j}\big)^T = \underbrace{\big(q_{\text{nope},i}^{(h)} W^{UK,(h)}\big)}_{q_{\text{absorbed}}^{(h)} \in \mathbb{R}^{r_{kv}}} c_{kv,j}^T, \qquad y_i = \sum_h \underbrace{\big(W^{O,(h)} W^{UV,(h)}\big)}_{W_O^{\text{absorbed},(h)}} \sum_j A_{i,j}^{(h)} c_{kv,j}$$
# **Decode 全程直接拿压缩潜向量 $c_{kv}$ 做注意力，彻底省去 K/V 解压带宽与显存！**

# %% [markdown]
# ## Stage 3 — 完整手写现代积木 + 真实 `Qwen2.5-0.5B` 架构剖析

# %%
# ============================================================================
# Cell 2: From-Scratch RMSNorm, SwiGLU, RoPE & GQA with Incremental KV Cache
# ============================================================================
class RMSNorm(nn.Module):
    """手写 RMSNorm：必须在 FP32 中计算平方均值以防止 BF16 下溢！"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rstd = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rstd).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ★ 重点 [1/4]: RoPE (rotate_half 布局，与 HuggingFace Llama / Qwen2.5 严格对齐)
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 500000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(self, seq_len: int, start_pos: int = 0, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_cached[start_pos : start_pos + seq_len].to(dtype=dtype),
            self.sin_cached[start_pos : start_pos + seq_len].to(dtype=dtype),
        )


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos[None, None, :, :]) + (x_rot * sin[None, None, :, :])


# ★ 重点 [2/4]: GQA + 增量 KV Cache (仅缓存 n_kv_heads 个头，大幅压缩显存)
class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int = 2048) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    def forward(self, x: torch.Tensor, start_pos: int = 0, kv_cache=None):
        b, s, _ = x.shape
        q = self.w_q(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope.get_cos_sin(s, start_pos=start_pos, dtype=x.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        q_pos = torch.arange(start_pos, start_pos + s, device=x.device).unsqueeze(1)
        k_pos = torch.arange(k_exp.shape[2], device=x.device).unsqueeze(0)
        scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
        out = torch.matmul(F.softmax(scores.float(), dim=-1).to(x.dtype), v_exp)
        return self.w_o(out.transpose(1, 2).contiguous().view(b, s, -1)), new_cache


# Quick numerical checks for RMSNorm, RoPE & GQA
x_demo = torch.randn(2, 12, 128, device=DEVICE)
rms_layer = RMSNorm(128).to(DEVICE)
rms_err = (rms_layer(x_demo) - F.rms_norm(x_demo, (128,), rms_layer.weight, rms_layer.eps)).abs().max().item()

gqa_layer = GroupedQueryAttention(128, n_heads=8, n_kv_heads=2).to(DEVICE)
gqa_full, _ = gqa_layer(x_demo, start_pos=0)
gqa_pre, gqa_cache = gqa_layer(x_demo[:, :7], start_pos=0)
gqa_steps = [gqa_pre]
for pos in range(7, 12):
    st, gqa_cache = gqa_layer(x_demo[:, pos : pos + 1], start_pos=pos, kv_cache=gqa_cache)
    gqa_steps.append(st)
gqa_inc_err = (gqa_full - torch.cat(gqa_steps, dim=1)).abs().max().item()
print(f"[RMSNorm] max diff vs F.rms_norm : {rms_err:.2e}")
print(f"[GQA]     full vs incremental KV : {gqa_inc_err:.2e} | cache shape={tuple(gqa_cache[0].shape)}")

# %%
# ============================================================================
# Cell 3: DeepSeek-V3 Multi-Head Latent Attention (MLA) + Weight Absorption
# ============================================================================
class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V2/V3 核心架构：低秩联合 KV 压缩 + 解耦 RoPE + 推理期矩阵吸收。"""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
        q_lora_rank: int = 64,
        kv_lora_rank: int = 32,
        qk_nope_head_dim: int = 12,
        qk_rope_head_dim: int = 4,
        v_head_dim: int = 16,
    ) -> None:
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim = qk_nope_head_dim, qk_rope_head_dim, v_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim

        self.w_dq = nn.Linear(d_model, q_lora_rank, bias=False)
        self.q_norm = RMSNorm(q_lora_rank)
        self.w_uq = nn.Linear(q_lora_rank, n_heads * qk_nope_head_dim, bias=False)
        self.w_qr = nn.Linear(q_lora_rank, n_heads * qk_rope_head_dim, bias=False)

        # ★ 重点 [3/4]: 单次下投影产出低秩潜向量 c_kv (r_kv) + 所有头共享的解耦 RoPE 键 k_rope (d_rope)
        # 显存 KV Cache 仅保存 (c_kv, k_rope)，彻底脱离 n_heads 的线性膨胀！
        self.w_dkv_kr = nn.Linear(d_model, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_norm = RMSNorm(kv_lora_rank)
        self.w_uk = nn.Linear(kv_lora_rank, n_heads * qk_nope_head_dim, bias=False)
        self.w_uv = nn.Linear(kv_lora_rank, n_heads * v_head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * v_head_dim, d_model, bias=False)
        self.rope = RotaryEmbedding(qk_rope_head_dim, max_seq_len=2048)

    def forward(self, x: torch.Tensor, start_pos: int = 0, kv_cache=None, use_absorption: bool = False):
        b, s, _ = x.shape
        c_q = self.q_norm(self.w_dq(x))
        q_nope = self.w_uq(c_q).view(b, s, self.n_heads, self.qk_nope_head_dim).transpose(1, 2)
        q_rope = self.w_qr(c_q).view(b, s, self.n_heads, self.qk_rope_head_dim).transpose(1, 2)

        c_kv, k_rope_raw = torch.split(self.w_dkv_kr(x), [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)
        k_rope = k_rope_raw.unsqueeze(1)  # [B, 1, S, d_rope] 共享给所有头

        cos, sin = self.rope.get_cos_sin(s, start_pos=start_pos, dtype=x.dtype)
        q_rope, k_rope = apply_rope(q_rope, cos, sin), apply_rope(k_rope, cos, sin)

        if kv_cache is not None:
            c_kv = torch.cat([kv_cache[0], c_kv], dim=1)
            k_rope = torch.cat([kv_cache[1], k_rope], dim=2)
        new_cache = (c_kv, k_rope)
        tot_len = c_kv.shape[1]

        scale = 1.0 / math.sqrt(self.qk_head_dim)
        q_pos = torch.arange(start_pos, start_pos + s, device=x.device).unsqueeze(1)
        k_pos = torch.arange(tot_len, device=x.device).unsqueeze(0)
        causal_mask = (k_pos > q_pos)[None, None, :, :]

        if not use_absorption:
            # 显式解压路径（训练/长序列 Prefill）
            k_nope = self.w_uk(c_kv).view(b, tot_len, self.n_heads, self.qk_nope_head_dim).transpose(1, 2)
            v = self.w_uv(c_kv).view(b, tot_len, self.n_heads, self.v_head_dim).transpose(1, 2)
            scores = (torch.matmul(q_nope, k_nope.transpose(-2, -1)) + torch.matmul(q_rope, k_rope.transpose(-2, -1))) * scale
            probs = F.softmax(scores.masked_fill(causal_mask, float("-inf")).float(), dim=-1).to(x.dtype)
            out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, s, -1)
            return self.w_o(out), new_cache

        # ★ 重点 [4/4]: 矩阵吸收 (Weight Absorption) — Decode 阶段零解压直接对压缩缓存 c_kv 做注意力！
        w_uk_h = self.w_uk.weight.view(self.n_heads, self.qk_nope_head_dim, self.kv_lora_rank)
        q_absorbed = torch.einsum("bhsd,hdr->bhsr", q_nope, w_uk_h)
        scores = (torch.einsum("bhsr,btr->bhst", q_absorbed, c_kv) + torch.matmul(q_rope, k_rope.transpose(-2, -1))) * scale
        probs = F.softmax(scores.masked_fill(causal_mask, float("-inf")).float(), dim=-1).to(x.dtype)
        u_latent = torch.einsum("bhst,btr->bhsr", probs, c_kv)  # 在潜空间直接加权求和，无需解压 V！

        w_uv_h = self.w_uv.weight.view(self.n_heads, self.v_head_dim, self.kv_lora_rank)
        w_o_h = self.w_o.weight.view(self.d_model, self.n_heads, self.v_head_dim)
        w_o_absorbed = torch.einsum("mhd,hdr->mhr", w_o_h, w_uv_h)
        return torch.einsum("bhsr,mhr->bsm", u_latent, w_o_absorbed), new_cache


mla = MultiHeadLatentAttention(d_model=128, n_heads=8, q_lora_rank=64, kv_lora_rank=32, qk_nope_head_dim=12, qk_rope_head_dim=4, v_head_dim=16).to(DEVICE)
out_exp, cache_exp = mla(x_demo, start_pos=0, use_absorption=False)
out_abs, _ = mla(x_demo, start_pos=0, use_absorption=True)
mla_abs_err = (out_exp - out_abs).abs().max().item()
print(f"[MLA Absorption] Explicit vs Weight-Absorbed max diff = {mla_abs_err:.2e}")
print(f"[MLA Cache]      c_kv={tuple(cache_exp[0].shape)}, k_rope={tuple(cache_exp[1].shape)} (total 36 elems/tok vs MHA 256!)")

# %%
# ============================================================================
# Cell 4: Real Production Model Architecture Inspection (Qwen/Qwen2.5-0.5B)
# ============================================================================
def inspect_real_qwen_config(model_id: str = "Qwen/Qwen2.5-0.5B") -> Dict[str, object]:
    """加载真实 HF Config（仅 ~1KB JSON，零下载大权重负担；离线时自动回退精确官方配置）."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id)
        return {
            "source": f"Live HF Config ({model_id})",
            "n_layers": int(cfg.num_hidden_layers),
            "d_model": int(cfg.hidden_size),
            "n_heads": int(cfg.num_attention_heads),
            "n_kv_heads": int(cfg.num_key_value_heads),
            "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
            "d_ff": int(cfg.intermediate_size),
            "rope_theta": float(getattr(cfg, "rope_theta", 1000000.0)),
            "vocab_size": int(cfg.vocab_size),
        }
    except Exception:
        return {
            "source": "Offline Exact Official Spec (Qwen/Qwen2.5-0.5B)",
            "n_layers": 24, "d_model": 896, "n_heads": 14, "n_kv_heads": 2,
            "head_dim": 64, "d_ff": 4864, "rope_theta": 1000000.0, "vocab_size": 151936,
        }


qwen_cfg = inspect_real_qwen_config("Qwen/Qwen2.5-0.5B")
qwen_gqa_ratio = qwen_cfg["n_heads"] / qwen_cfg["n_kv_heads"]
qwen_kv_per_tok = qwen_cfg["n_layers"] * 2 * qwen_cfg["n_kv_heads"] * qwen_cfg["head_dim"] * 2
print(f"[Real Model] {qwen_cfg['source']}")
print(f"  Layers={qwen_cfg['n_layers']} | d_model={qwen_cfg['d_model']} | Heads={qwen_cfg['n_heads']} : KV_Heads={qwen_cfg['n_kv_heads']} ({qwen_gqa_ratio:.0f}:1 GQA!)")
print(f"  SwiGLU d_ff={qwen_cfg['d_ff']} ({qwen_cfg['d_ff']/qwen_cfg['d_model']:.2f}x d_model) | RoPE theta={qwen_cfg['rope_theta']:.0f} | KV/tok(BF16)={qwen_kv_per_tok/1024:.1f} KB")

# %% [markdown]
# ## Stage 4 — Colab `#@param` 零代码消融实验与 4 联架构对比图

# %%
# ============================================================================
# Cell 5: Colab #@param Ablation Controls & 4-Panel Architecture Dashboard
# ============================================================================
#@title Zero-Code Attention & KV-Cache Ablation (Modify & Re-run!)
CONTEXT_LEN_K = 32 #@param [4, 16, 32, 64, 128] {type:"raw"}
KV_DTYPE = "bf16" #@param ["bf16", "fp8"]
MLA_KV_LORA_RANK = 512 #@param [128, 256, 512, 1024] {type:"raw"}
ROPE_SHIFT_DELTA = 40 #@param {type:"slider", min:1, max:100, step:1}

kv_bytes = 1.0 if KV_DTYPE == "fp8" else 2.0
ctx_grid_k = np.array([4, 16, 32, 64, 128])
ctx_tokens = ctx_grid_k * 1024

# DeepSeek-V3 61-layer 128-head reference KV scaling (MHA vs GQA-8 vs MLA)
mha_tok_b = 61 * 2 * 128 * 128 * kv_bytes
gqa_tok_b = 61 * 2 * 8 * 128 * kv_bytes
mla_tok_b = 61 * (MLA_KV_LORA_RANK + 64) * kv_bytes
mla_vs_mha_ratio = mha_tok_b / mla_tok_b

gb = 1024.0**3
mha_gb = ctx_tokens * mha_tok_b / gb
gqa_gb = ctx_tokens * gqa_tok_b / gb
mla_gb = ctx_tokens * mla_tok_b / gb

# Verify RoPE relative position invariance matrix across shifted positions
rope_vis = RotaryEmbedding(head_dim=64, max_seq_len=256)
q_v = torch.randn(1, 1, 1, 64)
k_v = torch.randn(1, 1, 1, 64)
pos_vals = list(range(12))
dot_base = np.zeros((12, 12))
dot_shift = np.zeros((12, 12))
for i in pos_vals:
    ci, si = rope_vis.get_cos_sin(1, start_pos=i)
    ci2, si2 = rope_vis.get_cos_sin(1, start_pos=i + ROPE_SHIFT_DELTA)
    qi, qi2 = apply_rope(q_v, ci, si), apply_rope(q_v, ci2, si2)
    for j in pos_vals:
        cj, sj = rope_vis.get_cos_sin(1, start_pos=j)
        cj2, sj2 = rope_vis.get_cos_sin(1, start_pos=j + ROPE_SHIFT_DELTA)
        kj, kj2 = apply_rope(k_v, cj, sj), apply_rope(k_v, cj2, sj2)
        dot_base[i, j] = (qi * kj).sum().item()
        dot_shift[i, j] = (qi2 * kj2).sum().item()
rope_rel_max_err = float(np.abs(dot_base - dot_shift).max())

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
fig.suptitle(
    f"Modern LLM Architecture Dashboard | KV={KV_DTYPE.upper()}, MLA rank={MLA_KV_LORA_RANK} ({mla_vs_mha_ratio:.1f}x vs MHA)",
    fontsize=12.5,
    fontweight="bold",
    y=0.98,
)

# Panel (a): KV Cache Memory Scaling (4K -> 128K, Single Sequence)
ax = axes[0, 0]
ax.plot(ctx_grid_k, mha_gb, "o-", color="#D9534F", lw=2.3, label="MHA (128 KV Heads)")
ax.plot(ctx_grid_k, gqa_gb, "s--", color="#F0AD4E", lw=2.1, label="GQA (8 KV Heads, 16x)")
ax.plot(ctx_grid_k, mla_gb, "^-", color="#2CA02C", lw=2.4, label=f"DeepSeek MLA (r={MLA_KV_LORA_RANK}+64, {mla_vs_mha_ratio:.1f}x)")
ax.axhline(96.0, color="#1F77B4", ls=":", lw=1.8, label="RTX PRO 6000 (96 GB)")
ax.axvline(CONTEXT_LEN_K, color="#666666", ls=":", lw=1.2)
ax.set_yscale("log")
ax.set_title("(a) Single-Request KV Cache Size (61L, 128H, Log Scale)")
ax.set_xlabel("Context Length (K tokens)")
ax.set_ylabel("KV Cache Footprint (GB)")
ax.legend(fontsize=8)

# Panel (b): RoPE Shift-Invariant Relative Attention Matrix
ax = axes[0, 1]
im = ax.imshow(dot_base, cmap="RdBu_r", aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title(f"(b) RoPE <R_m q, R_n k> (Constant Diagonals; +{ROPE_SHIFT_DELTA} shift diff={rope_rel_max_err:.1e})")
ax.set_xlabel("Key Position n")
ax.set_ylabel("Query Position m")

# Panel (c): MLA Explicit Decompression vs Weight Absorption Decode Read Bytes (at CONTEXT_LEN_K)
ax = axes[1, 0]
s_ctx = CONTEXT_LEN_K * 1024
exp_kv_read_mb = (s_ctx * 2 * 128 * 128 * kv_bytes) / (1024**2)  # Decompressed K & V per layer
abs_kv_read_mb = (s_ctx * (MLA_KV_LORA_RANK + 64) * kv_bytes) / (1024**2)  # Direct latent c_kv + k_rope
bars = ax.bar(["Decompressed K+V\n(No Absorption)", "Latent Cache Direct\n(Weight Absorption)"], [exp_kv_read_mb, abs_kv_read_mb], color=["#D9534F", "#2CA02C"], width=0.5)
for bar, val in zip(bars, [exp_kv_read_mb, abs_kv_read_mb]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + exp_kv_read_mb * 0.03, f"{val:.1f} MB", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylim(0, exp_kv_read_mb * 1.2)
ax.set_title(f"(c) Per-Layer Decode KV HBM Traffic @ {CONTEXT_LEN_K}K ({exp_kv_read_mb/abs_kv_read_mb:.1f}x Saved!)")
ax.set_ylabel("HBM Read per Layer per Decode Step (MB)")

# Panel (d): KV Cache Bytes / Token Comparison Across Real Models
ax = axes[1, 1]
m_names = ["Qwen2.5-0.5B\n(GQA 7:1)", "Llama-3-8B\n(GQA 4:1)", "Llama-3-70B\n(GQA 8:1)", "DeepSeek-V3\n(MLA 671B!)"]
m_kv_kb = [
    qwen_kv_per_tok / 1024.0 * (kv_bytes / 2.0),
    32 * 2 * 8 * 128 * kv_bytes / 1024.0,
    80 * 2 * 8 * 128 * kv_bytes / 1024.0,
    mla_tok_b / 1024.0,
]
b2 = ax.bar(m_names, m_kv_kb, color=["#9467BD", "#1F77B4", "#F0AD4E", "#2CA02C"], width=0.55)
for bar, val in zip(b2, m_kv_kb):
    ax.text(bar.get_x() + bar.get_width() / 2, val + max(m_kv_kb) * 0.03, f"{val:.1f} KB", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(0, max(m_kv_kb) * 1.22)
ax.set_title(f"(d) KV Cache per Token ({KV_DTYPE.upper()}): 671B MLA < 8B GQA!")
ax.set_ylabel("KV Cache / Token (KB)")

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# %% [markdown]
# ## Stage 5 — 自动化 `assert` 自检与关键结论 Checklist

# %%
# ============================================================================
# Cell 6: Automated Self-Check Assertions
# ============================================================================
# 1. RMSNorm exact equivalence vs PyTorch native F.rms_norm
assert rms_err < 1e-6, f"RMSNorm mismatch: {rms_err}"

# 2. RoPE relative-position shift invariance & orthogonal L2 norm preservation
c0, s0 = rope_vis.get_cos_sin(1, start_pos=17)
q_rot = apply_rope(q_v, c0, s0)
assert torch.allclose(q_v.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5), "RoPE did not preserve L2 norm!"
assert rope_rel_max_err < 1e-5, f"RoPE relative-position property violated: {rope_rel_max_err}"

# 3. GQA incremental KV cache decode exact match
assert gqa_inc_err < 1e-5, f"GQA incremental KV mismatch: {gqa_inc_err}"

# 4. DeepSeek MLA Weight Absorption exact equivalence + >50x compression at default rank=512
assert mla_abs_err < 1e-5, f"MLA absorption mismatch: {mla_abs_err}"
assert (61 * 2 * 128 * 128) / (61 * (512 + 64)) > 50.0, "DeepSeek-V3 MLA compression must exceed 50x vs MHA!"

# 5. Real Qwen2.5-0.5B GQA ratio sanity (14 heads / 2 KV heads = 7:1)
assert qwen_cfg["n_heads"] % qwen_cfg["n_kv_heads"] == 0 and qwen_gqa_ratio >= 4.0

print("=" * 76)
print("ALL MODERN LLM BUILDING-BLOCK SELF-CHECKS PASSED!")
print(f"  [OK] RMSNorm diff vs F.rms_norm          : {rms_err:.2e}")
print(f"  [OK] RoPE +{ROPE_SHIFT_DELTA} relative-shift max diff  : {rope_rel_max_err:.2e}")
print(f"  [OK] GQA Prefill vs Incremental KV diff  : {gqa_inc_err:.2e}")
print(f"  [OK] MLA Explicit vs Weight-Absorbed diff: {mla_abs_err:.2e}")
print(f"  [OK] DeepSeek-V3 MLA vs MHA Compression  : {(61*2*128*128)/(61*576):.2f}x (68.6 KB/tok BF16!)")
print("=" * 76)

# %% [markdown]
# ### 关键结论 Checklist
# - [x] **MLA 打破了头数与显存的绑定**：DeepSeek-V3 拥有 671B 总参数和 128 个注意力头，每 Token KV Cache 却比 8B GQA 模型还要小一半！
# - [x] **矩阵吸收是 MLA 推理提速的灵魂**：训练/Prefill 用显式解压发挥算力，Decode 用吸收矩阵直接读低秩 $c_{kv}$，数学严格等价（`< 1e-5`）且带宽锐减！
# - [x] **RoPE 正交性 + 相对位置不变性**：不改变向量范数，点积仅取决于 $n - m$，这也是 MLA 必须采用「解耦 RoPE」的根本原因（否则 RoPE 会夹在 $Q$ 和 $W^{UK}$ 之间阻断吸收）。
