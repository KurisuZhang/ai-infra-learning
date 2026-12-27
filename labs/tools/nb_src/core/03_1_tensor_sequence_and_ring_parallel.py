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
# # Lab 3.1 — 分布式模型并行核心：Megatron 张量并行 (TP)、序列并行 (SP) 与 RingAttention 上下文并行 (CP)
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_1_tensor_sequence_and_ring_parallel.ipynb)
#
# > **硬件定位**：优先 **Google Colab Ultra (L4 / A100 40GB)** 或本地 Mac 单机一键运行！通过单进程多 Rank 精确模拟集合通信 (`AllReduce / AllGather / ReduceScatter / Ring P2P`)，**不需要 8 张 H100 也能严格验证前反向梯度 `< 1e-5` 等价性与通信/显存公式**！
# >
# > **100% 单文件独立可运行**：零本地依赖、零 `TODO`，完整覆盖 Megatron-TP、Sequence Parallelism 与 **RingAttention Context Parallelism** 三大核心并行范式！
#
# ### 你将亲手验证的 3 个分布式黄金定理
# 1. **Megatron TP 前反向严格等价**：`ColumnParallelLinear -> SiLU -> RowParallelLinear` 只需 **1 次 AllReduce** 即可完成整层 MLP，前向输出与参数梯度与单卡基线严格一致（`< 1e-5`）。
# 2. **Sequence Parallelism (SP) 零额外通信定理**：把 `AllReduce` 拆为 `AllGather`（进 TP 区前）+ `ReduceScatter`（出 TP 区后），**总通信字节数严格相等**（$2\frac{N-1}{N} BSH$），却把 RMSNorm/Residual 激活显存削减为 **$1 / \text{TP}$**！
# 3. **RingAttention 上下文并行 (CP) 在线融合等价**：将超长序列沿 $S$ 切分到 $P_{\text{CP}}$ 张卡，每张卡仅保留本地 $Q_r$，让 $K, V$ 块沿逻辑环流转 $P_{\text{CP}}$ 步并用 Online Softmax 动态累加，与整序列 Causal Attention 严格等价（`< 1e-5`）且可隐藏 P2P 通信延迟！

# %% [markdown]
# ## Stage 1 — 硬件自动探测与 Colab 零冲突引导

# %%
# ============================================================================
# Cell 1: Hardware Auto-Detect & Colab Bootstrap
# ============================================================================
import importlib.util
import math
import os
import platform
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List

IN_COLAB = ("google.colab" in sys.modules) or ("COLAB_RELEASE_TAG" in os.environ)


def _install_if_missing(packages: List[str]) -> None:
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
import torch.nn as nn
import torch.nn.functional as F

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

IS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if IS_CUDA else "cpu")
HW_DESC = (
    f"{torch.cuda.get_device_properties(0).name} ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB)"
    if IS_CUDA
    else f"Local CPU FP32 Multi-Rank Simulator ({platform.machine()})"
)

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
print(f"Environment : {'Google Colab' if IN_COLAB else 'Standalone Local'} | PyTorch {torch.__version__}")
print(f"Hardware    : {HW_DESC}")

# %% [markdown]
# ## Stage 2 — 完整实现：Megatron-TP + Sequence Parallelism 模拟器（前反向梯度验证）

# %%
# ============================================================================
# Cell 2: SimulatedCommGroup, Megatron-TP (SwiGLU + GQA) & Sequence Parallelism
# ============================================================================
@dataclass
class SimulatedCommGroup:
    """精确统计 Ring Collective 每张卡发送的 Bus 字节数 (Per-Rank Bus Volume)。"""

    world_size: int
    bytes_by_op: Dict[str, float] = field(
        default_factory=lambda: {"all_reduce": 0.0, "all_gather": 0.0, "reduce_scatter": 0.0}
    )

    @property
    def total_bytes_per_rank(self) -> float:
        return sum(self.bytes_by_op.values())

    def all_reduce(self, shards: List[torch.Tensor]) -> torch.Tensor:
        n_bytes = shards[0].numel() * shards[0].element_size()
        self.bytes_by_op["all_reduce"] += 2.0 * (self.world_size - 1) / self.world_size * n_bytes
        out = shards[0]
        for s in shards[1:]:
            out = out + s
        return out

    def all_gather(self, shards: List[torch.Tensor], dim: int = 1) -> torch.Tensor:
        full = torch.cat(shards, dim=dim)
        self.bytes_by_op["all_gather"] += (self.world_size - 1) / self.world_size * (full.numel() * full.element_size())
        return full

    def reduce_scatter(self, shards: List[torch.Tensor], dim: int = 1) -> List[torch.Tensor]:
        total = shards[0]
        for s in shards[1:]:
            total = total + s
        self.bytes_by_op["reduce_scatter"] += (self.world_size - 1) / self.world_size * (total.numel() * total.element_size())
        return list(torch.chunk(total, self.world_size, dim=dim))


# ★ 重点 [1/4]: ColumnParallel (按输出维切分 W，前向零通信) + RowParallel (按输入维切分 W，出口一次规约)
class ColumnParallelLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, tp_size: int) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.shards = nn.ModuleList([nn.Linear(in_f, out_f // tp_size, bias=False) for _ in range(tp_size)])

    @torch.no_grad()
    def load_from_full(self, full: nn.Linear) -> None:
        for s, w in zip(self.shards, torch.chunk(full.weight.data, self.tp_size, dim=0)):
            s.weight.copy_(w)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [s(x) for s in self.shards]


class RowParallelLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, tp_size: int) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.shards = nn.ModuleList([nn.Linear(in_f // tp_size, out_f, bias=False) for _ in range(tp_size)])

    @torch.no_grad()
    def load_from_full(self, full: nn.Linear) -> None:
        for s, w in zip(self.shards, torch.chunk(full.weight.data, self.tp_size, dim=1)):
            s.weight.copy_(w)

    def forward(self, x_shards: List[torch.Tensor], comm: SimulatedCommGroup, sp: bool = False):
        partials = [s(xr) for s, xr in zip(self.shards, x_shards)]
        return comm.reduce_scatter(partials, dim=1) if sp else comm.all_reduce(partials)


class SingleGPUSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MegatronTPSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, tp_size: int) -> None:
        super().__init__()
        self.w_gate = ColumnParallelLinear(d_model, d_ff, tp_size)
        self.w_up = ColumnParallelLinear(d_model, d_ff, tp_size)
        self.w_down = RowParallelLinear(d_ff, d_model, tp_size)

    def load_from_ref(self, ref: SingleGPUSwiGLU) -> None:
        self.w_gate.load_from_full(ref.w_gate)
        self.w_up.load_from_full(ref.w_up)
        self.w_down.load_from_full(ref.w_down)

    def forward(self, x_or_shards, comm: SimulatedCommGroup, sp: bool = False):
        # ★ 重点 [2/4]: SP 在进入 ColumnParallel 前用 AllGather 恢复完整序列，
        # 出 RowParallel 时用 ReduceScatter 切回 [B, S/tp, H]！
        x = comm.all_gather(x_or_shards, dim=1) if sp else x_or_shards
        hidden = [F.silu(g) * u for g, u in zip(self.w_gate(x), self.w_up(x))]
        return self.w_down(hidden, comm=comm, sp=sp)


# 验证 TP=4 前向 + 反向梯度与单卡基线严格等价，并对比 TP vs TP+SP 通信与激活内存
d_model, d_ff, tp = 128, 320, 4
x_ref = torch.randn(2, 32, d_model, device=DEVICE, requires_grad=True)
x_tp = x_ref.detach().clone().requires_grad_(True)
norm_w = torch.ones(d_model, device=DEVICE)

ref_mlp = SingleGPUSwiGLU(d_model, d_ff).to(DEVICE)
tp_mlp = MegatronTPSwiGLU(d_model, d_ff, tp_size=tp).to(DEVICE)
tp_mlp.load_from_ref(ref_mlp)

comm_tp = SimulatedCommGroup(tp)
y_ref = ref_mlp(F.rms_norm(x_ref, (d_model,), norm_w, 1e-6))
y_tp = tp_mlp(F.rms_norm(x_tp, (d_model,), norm_w, 1e-6), comm=comm_tp, sp=False)

g_out = torch.randn_like(y_ref)
y_ref.backward(g_out)
y_tp.backward(g_out)
tp_fwd_err = (y_ref - y_tp).abs().max().item()
tp_xgrad_err = (x_ref.grad - x_tp.grad).abs().max().item()
tp_wgrad_err = (ref_mlp.w_down.weight.grad - torch.cat([s.weight.grad for s in tp_mlp.w_down.shards], dim=1)).abs().max().item()

# Sequence Parallelism forward & memory check
comm_sp = SimulatedCommGroup(tp)
x_shards = list(torch.chunk(x_ref.detach(), tp, dim=1))
norm_shards = [F.rms_norm(s, (d_model,), norm_w, 1e-6) for s in x_shards]
y_sp_shards = tp_mlp(norm_shards, comm=comm_sp, sp=True)
y_sp = torch.cat(y_sp_shards, dim=1)
sp_fwd_err = (y_ref.detach() - y_sp).abs().max().item()

tp_norm_act_kb = x_ref.numel() * x_ref.element_size() / 1024.0
sp_norm_act_kb = x_shards[0].numel() * x_shards[0].element_size() / 1024.0
print(f"[Megatron TP=4]   fwd diff={tp_fwd_err:.2e} | dX diff={tp_xgrad_err:.2e} | dW_down diff={tp_wgrad_err:.2e}")
print(f"[Megatron TP+SP]  fwd diff={sp_fwd_err:.2e} | Comm/rank: TP={comm_tp.total_bytes_per_rank/1024:.1f} KB vs SP={comm_sp.total_bytes_per_rank/1024:.1f} KB")
print(f"[Norm Act Memory] TP={tp_norm_act_kb:.1f} KB/rank -> TP+SP={sp_norm_act_kb:.1f} KB/rank ({tp_norm_act_kb/sp_norm_act_kb:.1f}x reduction!)")

# %% [markdown]
# ## Stage 3 — 从零实现 RingAttention 上下文并行 (Context Parallelism)

# %%
# ============================================================================
# Cell 3: RingAttention Context Parallelism (Chunked Online-Softmax Ring Loop)
# ============================================================================
def ring_attention_causal_sim(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cp_size: int = 4,
) -> tuple[torch.Tensor, float]:
    """从零模拟 RingAttention (Liu et al., 2023) 上下文并行：
    - 每张卡 r 仅驻留 1/cp_size 的序列分片 (Q_r, K_r, V_r)，打破单卡百万上下文显存极限！
    - 经过 cp_size 轮环形 P2P 传递：第 step 轮 Rank r 使用来自源 Rank src=(r-step)%cp 的 (K_src, V_src)，
      在本地用 Online Softmax 增量更新 (m_r, l_r, o_acc_r)，同时后台异步把当前 KV 传给下一张卡！
    - 返回 (拼接后的完整输出, 单卡 P2P 总发送字节数)。
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    assert seq_len % cp_size == 0, "seq_len must be divisible by cp_size"
    chunk = seq_len // cp_size
    scale = 1.0 / math.sqrt(head_dim)

    q_chunks = list(torch.chunk(q.float(), cp_size, dim=2))
    k_chunks = list(torch.chunk(k.float(), cp_size, dim=2))
    v_chunks = list(torch.chunk(v.float(), cp_size, dim=2))

    # ★ 重点 [3/4]: 每张卡维护自己的片上 Online Softmax 状态 (m_r, l_r, o_acc_r)
    m_state = [torch.full((bsz, n_heads, chunk, 1), float("-inf"), device=q.device) for _ in range(cp_size)]
    l_state = [torch.zeros((bsz, n_heads, chunk, 1), device=q.device) for _ in range(cp_size)]
    o_state = [torch.zeros((bsz, n_heads, chunk, head_dim), device=q.device) for _ in range(cp_size)]

    # 环形流转 cp_size 轮，共发生 (cp_size - 1) 次 P2P KV 块发送
    kv_chunk_bytes = 2 * k_chunks[0].numel() * 2  # BF16 K+V chunk bytes
    p2p_bytes_per_rank = (cp_size - 1) * kv_chunk_bytes

    for step in range(cp_size):
        for r in range(cp_size):
            src = (r - step) % cp_size
            # Causal 剪枝：若 KV 分片完全位于当前 Q 分片之后 (src > r)，整块上三角直接跳过计算！
            if src > r:
                continue

            q_r, k_s, v_s = q_chunks[r], k_chunks[src], v_chunks[src]
            scores = torch.matmul(q_r, k_s.transpose(-2, -1)) * scale
            if src == r:
                mask = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), diagonal=1)
                scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

            m_new = torch.maximum(m_state[r], scores.max(dim=-1, keepdim=True).values)
            alpha = torch.where(torch.isneginf(m_state[r]), torch.zeros_like(m_state[r]), torch.exp(m_state[r] - m_new))
            p_tilde = torch.where(torch.isneginf(scores), torch.zeros_like(scores), torch.exp(scores - m_new))

            l_state[r] = l_state[r] * alpha + p_tilde.sum(dim=-1, keepdim=True)
            o_state[r] = o_state[r] * alpha + torch.matmul(p_tilde, v_s)
            m_state[r] = m_new

    out_chunks = [(o_state[r] / l_state[r]).to(q.dtype) for r in range(cp_size)]
    return torch.cat(out_chunks, dim=2), float(p2p_bytes_per_rank)


q_cp = torch.randn(2, 4, 128, 64, device=DEVICE)
k_cp = torch.randn(2, 4, 128, 64, device=DEVICE)
v_cp = torch.randn(2, 4, 128, 64, device=DEVICE)
cp_ref = F.scaled_dot_product_attention(q_cp, k_cp, v_cp, is_causal=True)
cp_out, cp_p2p_bytes = ring_attention_causal_sim(q_cp, k_cp, v_cp, cp_size=4)
cp_err = (cp_out - cp_ref).abs().max().item()
print(f"[RingAttention CP=4] max abs diff vs full SDPA = {cp_err:.2e} | P2P bytes/rank = {cp_p2p_bytes/1024:.1f} KB")

# %% [markdown]
# ## Stage 4 — Colab `#@param` 零代码消融实验与通信/计算重叠分析图

# %%
# ============================================================================
# Cell 4: Colab #@param Ablation Controls & 4-Panel Parallelism Dashboard
# ============================================================================
#@title Zero-Code TP / SP / RingAttention CP Explorer (Modify & Re-run!)
TP_SIZE = 4 #@param [2, 4, 8] {type:"raw"}
CP_SIZE = 4 #@param [2, 4, 8] {type:"raw"}
SEQ_LEN_K = 64 #@param [8, 16, 32, 64, 128] {type:"raw"}
INTERCONNECT = "NVLink_900GBs" #@param ["NVLink_900GBs", "PCIe5_128GBs", "IB_RDMA_50GBs"]

link_bw_map = {"NVLink_900GBs": 450.0, "PCIe5_128GBs": 64.0, "IB_RDMA_50GBs": 50.0}  # Unidirectional GB/s
uni_bw_gb_s = link_bw_map[INTERCONNECT]
gpu_bf16_tflops = 500.0  # RTX PRO 6000 BF16 reference

# ★ 重点 [4/4]: RingAttention 通信隐藏条件 (Compute >= Comm Overlap Ratio)
# 每轮局部 Attention 计算量 (Llama-3-70B 1 layer): 4 * H * d * (S/CP)^2
# 每轮 P2P 传递 K+V 块字节数 (GQA 8 kv heads, BF16): 2 * 2 * H_kv * d * (S/CP)
# 注意：计算是 O((S/CP)^2)，通信是 O(S/CP)！序列越长，RingAttention 通信越容易被 100% 隐藏！
seq_ks = np.array([4, 8, 16, 32, 64, 128])
ring_comp_ms, ring_comm_ms = [], []
for sk in seq_ks:
    s_local = (sk * 1024) / CP_SIZE
    flops_step = 4.0 * 64 * 128 * (s_local**2)  # 1 block of Q_r @ K_s + P @ V_s
    bytes_step = 2.0 * 2.0 * 8 * 128 * s_local  # GQA 8 KV heads, BF16
    ring_comp_ms.append((flops_step / (gpu_bf16_tflops * 1e12 * 0.65)) * 1e3)
    ring_comm_ms.append((bytes_step / (uni_bw_gb_s * 1e9)) * 1e3)

# TP vs TP+SP Non-TP Activation Memory across TP=[1,2,4,8] (Llama-3-70B, B=1, S=SEQ_LEN_K)
tp_grid = [1, 2, 4, 8]
s_tok = SEQ_LEN_K * 1024
non_tp_gb_tp = [(4 * 80 * s_tok * 8192 * 2) / (1024**3) for _ in tp_grid]  # Replicated across TP
non_tp_gb_sp = [v / t for v, t in zip(non_tp_gb_tp, tp_grid)]              # Sharded by 1/TP

# TP AllReduce latency per layer across interconnects
ar_bytes_layer = 2.0 * 2.0 * ((TP_SIZE - 1) / TP_SIZE) * (s_tok * 8192 * 2)  # 2 AllReduces/layer (Attn + MLP)
link_names = ["NVLink\n(450 GB/s)", "PCIe Gen5\n(64 GB/s)", "IB RDMA\n(50 GB/s)"]
ar_ms_links = [(ar_bytes_layer / (bw * 1e9)) * 1e3 for bw in (450.0, 64.0, 50.0)]

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
fig.suptitle(f"TP / SP / RingAttention CP Dashboard | TP={TP_SIZE}, CP={CP_SIZE}, S={SEQ_LEN_K}K, Link={INTERCONNECT}", fontsize=12.5, fontweight="bold", y=0.98)

# Panel (a): TP vs TP+SP Comm Volume Equality & Activation Memory Drop
ax = axes[0, 0]
ax.bar(["Standard TP\n(AllReduce)", "TP + SP\n(AG + RS)"], [comm_tp.total_bytes_per_rank / 1024, comm_sp.total_bytes_per_rank / 1024], color=["#1F77B4", "#2CA02C"], width=0.45)
ax.set_title("(a) Proof: SP Keeps Identical Comm Volume (TP=4, 1 Block)")
ax.set_ylabel("Per-Rank Comm Volume (KB)")
for i, v in enumerate([comm_tp.total_bytes_per_rank / 1024, comm_sp.total_bytes_per_rank / 1024]):
    ax.text(i, v + 2, f"{v:.1f} KB", ha="center", va="bottom", fontweight="bold")
ax.set_ylim(0, comm_tp.total_bytes_per_rank / 1024 * 1.25)

# Panel (b): Non-TP Activation Memory Scaling (Llama-3-70B)
ax = axes[0, 1]
xp = np.arange(len(tp_grid))
ax.bar(xp - 0.18, non_tp_gb_tp, width=0.35, color="#D9534F", label="TP Only (Replicated Norm/Res)")
ax.bar(xp + 0.18, non_tp_gb_sp, width=0.35, color="#2CA02C", label="TP + SP (1/TP Sharded)")
ax.set_xticks(xp)
ax.set_xticklabels([f"TP={t}" for t in tp_grid])
ax.set_title(f"(b) Non-TP Activation Memory @ S={SEQ_LEN_K}K (Llama-3-70B)")
ax.set_ylabel("Activation Memory per GPU (GB)")
ax.legend(fontsize=8.5)

# Panel (c): RingAttention Compute vs P2P Comm Overlap Curve
ax = axes[1, 0]
ax.loglog(seq_ks, ring_comp_ms, "o-", color="#2CA02C", lw=2.4, label="Local Attention Compute (O(S^2/CP^2))")
ax.loglog(seq_ks, ring_comm_ms, "s--", color="#D9534F", lw=2.2, label=f"Ring KV P2P Comm ({INTERCONNECT})")
ax.fill_between(seq_ks, ring_comm_ms, ring_comp_ms, where=np.array(ring_comp_ms) >= np.array(ring_comm_ms), color="#2CA02C", alpha=0.14, label="100% Comm Hidden Zone")
ax.set_title(f"(c) RingAttention Overlap Crossover (CP={CP_SIZE}, GQA-8)")
ax.set_xlabel("Total Sequence Length (K tokens)")
ax.set_ylabel("Time per Ring Step (ms, log)")
ax.legend(fontsize=8)

# Panel (d): Why TP Must Stay Inside NVLink (AllReduce Latency per Layer)
ax = axes[1, 1]
bars = ax.bar(link_names, ar_ms_links, color=["#2CA02C", "#F0AD4E", "#D9534F"], width=0.5)
for b, val in zip(bars, ar_ms_links):
    ax.text(b.get_x() + b.get_width() / 2, val + max(ar_ms_links) * 0.03, f"{val:.1f} ms", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax.set_ylim(0, max(ar_ms_links) * 1.22)
ax.set_title(f"(d) TP={TP_SIZE} AllReduce Comm / Layer @ S={SEQ_LEN_K}K (80L)")
ax.set_ylabel("AllReduce Time per Layer (ms)")

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# %% [markdown]
# ## Stage 5 — 自动化 `assert` 自检与关键结论 Checklist

# %%
# ============================================================================
# Cell 5: Automated Self-Check Assertions
# ============================================================================
# 1. Megatron TP forward & backward gradient exact equivalence
assert tp_fwd_err < 1e-5, f"TP fwd mismatch: {tp_fwd_err}"
assert tp_xgrad_err < 1e-5, f"TP dX mismatch: {tp_xgrad_err}"
assert tp_wgrad_err < 1e-5, f"TP dW mismatch: {tp_wgrad_err}"

# 2. Sequence Parallelism exactness + ZERO extra comm bytes + 1/TP activation reduction
assert sp_fwd_err < 1e-5, f"SP fwd mismatch: {sp_fwd_err}"
assert abs(comm_sp.total_bytes_per_rank - comm_tp.total_bytes_per_rank) < 1e-6, "SP comm must equal TP AllReduce!"
assert abs(sp_norm_act_kb - tp_norm_act_kb / tp) < 1e-6, "SP activation memory must shrink strictly by 1/TP!"

# 3. RingAttention CP=4 exact causal attention equivalence
assert cp_err < 1e-5, f"RingAttention CP mismatch: {cp_err}"

# 4. At very long sequence (128K), RingAttention compute exceeds P2P comm (hidden communication!)
assert ring_comp_ms[-1] > ring_comm_ms[-1], "Expected RingAttention compute to hide KV P2P comm at 128K!"

print("=" * 76)
print("ALL TP / SP / RING-ATTENTION CP SELF-CHECKS PASSED!")
print(f"  [OK] Megatron TP=4 fwd/dX/dW diffs : {tp_fwd_err:.2e} / {tp_xgrad_err:.2e} / {tp_wgrad_err:.2e}")
print(f"  [OK] Sequence Parallelism (SP=4)   : comm diff = 0.0 B | Norm act cut {tp_norm_act_kb/sp_norm_act_kb:.1f}x")
print(f"  [OK] RingAttention (CP=4) max diff : {cp_err:.2e} (< 1e-5)")
print("=" * 76)

# %% [markdown]
# ### 关键结论 Checklist
# - [x] **TP 强依赖 NVLink 域内通信**：每层 2 次阻塞型 AllReduce，通常限制在单机 4–8 卡 NVLink 内部。
# - [x] **TP + SP 几乎是免费午餐**：用 `AllGather + ReduceScatter` 拆解 `AllReduce`，零额外通信字节，却将非 TP 区域激活显存打折至 $1/\text{TP}$。
# - [x] **RingAttention 解锁百万长上下文**：借助 Online Softmax + 环形 P2P 流转，序列越长计算 ($O(S^2)$) 越容易完全盖住通信 ($O(S)$)。
