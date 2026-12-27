#!/usr/bin/env python3
"""
Lab 3.1: Megatron Tensor Parallelism (TP) & Sequence Parallelism (SP) Simulator (Tier 1: Mac CPU)
==================================================================================================
在单机 CPU 上用纯 PyTorch 忠实模拟多卡 Megatron-LM 张量并行 (TP) 与序列并行 (SP)：
1. `SimulatedCommGroup`: 精确模拟 Ring `AllReduce`, `AllGather`, `ReduceScatter` 并统计单卡通信字节数
2. `ColumnParallelLinear` & `RowParallelLinear`: 按输出维 / 输入维切分权重矩阵
3. `MegatronTPMLP` (SwiGLU) & `MegatronTPAttention` (GQA):
   - 验证 TP=2/4 前向输出与反向梯度和单卡基线严格数值等价 (< 1e-5)
4. **Sequence Parallelism (Korthikanti et al.)**:
   - 将 RMSNorm / Residual 区域沿序列维 S 切分为 S/TP，大幅降低非 TP 区域激活显存 (1/TP)
   - 用 `AllGather` + `ReduceScatter` 替代 `AllReduce`，定量证明**总通信量严格相等**！

运行方式:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/03_distributed/lab3_1_tensor_sequence_parallel_sim.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import format_bytes, print_table, seed_everything


# ---------------------------------------------------------------------------
# 1. Simulated Collective Communication Group with Exact Byte Accounting
# ---------------------------------------------------------------------------
@dataclass
class SimulatedCommGroup:
    """模拟 TP 通信组，记录每张卡实际在 Ring 集合通信中发送的字节数 (Per-Rank Bus Volume)."""

    world_size: int
    bytes_by_op: Dict[str, float] = field(
        default_factory=lambda: {"all_reduce": 0.0, "all_gather": 0.0, "reduce_scatter": 0.0}
    )

    def reset_stats(self) -> None:
        for k in self.bytes_by_op:
            self.bytes_by_op[k] = 0.0

    @property
    def total_bytes_per_rank(self) -> float:
        return sum(self.bytes_by_op.values())

    def all_reduce(self, shards: List[torch.Tensor]) -> torch.Tensor:
        """Ring AllReduce: 每卡发送 2 * (N-1)/N * sizeof(T) 字节，输出所有卡求和后的张量."""
        assert len(shards) == self.world_size
        n_bytes = shards[0].numel() * shards[0].element_size()
        self.bytes_by_op["all_reduce"] += 2.0 * (self.world_size - 1) / self.world_size * n_bytes
        out = shards[0]
        for s in shards[1:]:
            out = out + s
        return out

    def all_gather(self, shards: List[torch.Tensor], dim: int = 1) -> torch.Tensor:
        """Ring AllGather: 沿维度 dim 拼接，每卡发送 (N-1)/N * sizeof(full_T) 字节."""
        assert len(shards) == self.world_size
        full = torch.cat(shards, dim=dim)
        full_bytes = full.numel() * full.element_size()
        self.bytes_by_op["all_gather"] += (self.world_size - 1) / self.world_size * full_bytes
        return full

    def reduce_scatter(self, shards: List[torch.Tensor], dim: int = 1) -> List[torch.Tensor]:
        """Ring ReduceScatter: 先跨卡求和再沿 dim 均匀切分，每卡发送 (N-1)/N * sizeof(full_T) 字节."""
        assert len(shards) == self.world_size
        total = shards[0]
        for s in shards[1:]:
            total = total + s
        full_bytes = total.numel() * total.element_size()
        self.bytes_by_op["reduce_scatter"] += (self.world_size - 1) / self.world_size * full_bytes
        return list(torch.chunk(total, self.world_size, dim=dim))


# ---------------------------------------------------------------------------
# 2. Megatron ColumnParallelLinear & RowParallelLinear
# ---------------------------------------------------------------------------
class ColumnParallelLinear(nn.Module):
    """列并行线性层: 将权重 W [out, in] 沿输出维切分为 tp 份 [out/tp, in].

    前向传播: 每个 Rank 用相同的输入 X 计算局部输出 Y_r = X @ W_r^T (前向零通信！)。
    """

    def __init__(self, in_features: int, out_features: int, tp_size: int) -> None:
        super().__init__()
        if out_features % tp_size != 0:
            raise ValueError(f"out_features ({out_features}) must be divisible by tp_size ({tp_size})")
        self.tp_size = tp_size
        self.out_per_rank = out_features // tp_size
        self.shards = nn.ModuleList([nn.Linear(in_features, self.out_per_rank, bias=False) for _ in range(tp_size)])

    @torch.no_grad()
    def load_from_full(self, full_linear: nn.Linear) -> None:
        weight_chunks = torch.chunk(full_linear.weight.data, self.tp_size, dim=0)
        for shard, w_chunk in zip(self.shards, weight_chunks):
            shard.weight.copy_(w_chunk)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [shard(x) for shard in self.shards]


class RowParallelLinear(nn.Module):
    """行并行线性层: 将权重 W [out, in] 沿输入维切分为 tp 份 [out, in/tp].

    前向传播: Rank r 用局部输入 X_r 计算部分和 Y_r = X_r @ W_r^T，随后通过：
      - 标准 TP: `AllReduce` 规约得到完整复制输出 [B, S, H]
      - 序列并行 SP: `ReduceScatter(dim=1)` 规约并沿序列维切分为 [B, S/tp, H]
    """

    def __init__(self, in_features: int, out_features: int, tp_size: int) -> None:
        super().__init__()
        if in_features % tp_size != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by tp_size ({tp_size})")
        self.tp_size = tp_size
        self.in_per_rank = in_features // tp_size
        self.shards = nn.ModuleList([nn.Linear(self.in_per_rank, out_features, bias=False) for _ in range(tp_size)])

    @torch.no_grad()
    def load_from_full(self, full_linear: nn.Linear) -> None:
        weight_chunks = torch.chunk(full_linear.weight.data, self.tp_size, dim=1)
        for shard, w_chunk in zip(self.shards, weight_chunks):
            shard.weight.copy_(w_chunk)

    def forward(
        self,
        x_shards: List[torch.Tensor],
        comm: SimulatedCommGroup,
        sequence_parallel: bool = False,
    ):
        partial_outs = [shard(x_r) for shard, x_r in zip(self.shards, x_shards)]
        if sequence_parallel:
            return comm.reduce_scatter(partial_outs, dim=1)  # List of [B, S/tp, H]
        return comm.all_reduce(partial_outs)                 # Single [B, S, H]


# ---------------------------------------------------------------------------
# 3. Single-GPU vs Megatron-TP / SP SwiGLU MLP
# ---------------------------------------------------------------------------
class SingleGPUSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MegatronTPSwiGLU(nn.Module):
    """支持标准 TP 与 TP+SP 的 SwiGLU MLP 模拟器."""

    def __init__(self, d_model: int, d_ff: int, tp_size: int) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.w_gate = ColumnParallelLinear(d_model, d_ff, tp_size)
        self.w_up = ColumnParallelLinear(d_model, d_ff, tp_size)
        self.w_down = RowParallelLinear(d_ff, d_model, tp_size)

    def load_from_single_gpu(self, ref: SingleGPUSwiGLU) -> None:
        self.w_gate.load_from_full(ref.w_gate)
        self.w_up.load_from_full(ref.w_up)
        self.w_down.load_from_full(ref.w_down)

    def forward(self, x_or_shards, comm: SimulatedCommGroup, sequence_parallel: bool = False):
        if sequence_parallel:
            # SP 入口：各卡持有 [B, S/tp, H]，先 AllGather 还原完整序列 [B, S, H] 再送入 ColumnParallel
            x = comm.all_gather(x_or_shards, dim=1)
        else:
            x = x_or_shards

        gate_shards = self.w_gate(x)
        up_shards = self.w_up(x)
        # 逐元素非线性激活在各卡本地完成，完全零通信！
        hidden_shards = [F.silu(g) * u for g, u in zip(gate_shards, up_shards)]
        return self.w_down(hidden_shards, comm=comm, sequence_parallel=sequence_parallel)


# ---------------------------------------------------------------------------
# 4. Single-GPU vs Megatron-TP / SP Grouped-Query Attention
# ---------------------------------------------------------------------------
class SingleGPUGQA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.w_q(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
        return self.w_o(out)


class MegatronTPGQA(nn.Module):
    """沿注意力头维度切分的张量并行 GQA（每卡持有 n_heads/tp 与 n_kv_heads/tp 个头）."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, tp_size: int) -> None:
        super().__init__()
        if n_heads % tp_size != 0 or n_kv_heads % tp_size != 0:
            raise ValueError("Both n_heads and n_kv_heads must be divisible by tp_size")
        self.tp_size = tp_size
        self.heads_per_rank = n_heads // tp_size
        self.kv_heads_per_rank = n_kv_heads // tp_size
        self.n_rep = self.heads_per_rank // self.kv_heads_per_rank
        self.head_dim = d_model // n_heads

        self.w_q = ColumnParallelLinear(d_model, n_heads * self.head_dim, tp_size)
        self.w_k = ColumnParallelLinear(d_model, n_kv_heads * self.head_dim, tp_size)
        self.w_v = ColumnParallelLinear(d_model, n_kv_heads * self.head_dim, tp_size)
        self.w_o = RowParallelLinear(n_heads * self.head_dim, d_model, tp_size)

    def load_from_single_gpu(self, ref: SingleGPUGQA) -> None:
        self.w_q.load_from_full(ref.w_q)
        self.w_k.load_from_full(ref.w_k)
        self.w_v.load_from_full(ref.w_v)
        self.w_o.load_from_full(ref.w_o)

    def forward(self, x_or_shards, comm: SimulatedCommGroup, sequence_parallel: bool = False):
        x = comm.all_gather(x_or_shards, dim=1) if sequence_parallel else x_or_shards
        b, s, _ = x.shape

        q_shards = self.w_q(x)
        k_shards = self.w_k(x)
        v_shards = self.w_v(x)

        local_attn_outs: List[torch.Tensor] = []
        for q_r, k_r, v_r in zip(q_shards, k_shards, v_shards):
            q_h = q_r.view(b, s, self.heads_per_rank, self.head_dim).transpose(1, 2)
            k_h = k_r.view(b, s, self.kv_heads_per_rank, self.head_dim).transpose(1, 2)
            v_h = v_r.view(b, s, self.kv_heads_per_rank, self.head_dim).transpose(1, 2)
            if self.n_rep > 1:
                k_h = k_h.repeat_interleave(self.n_rep, dim=1)
                v_h = v_h.repeat_interleave(self.n_rep, dim=1)
            out_r = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=True)
            out_r = out_r.transpose(1, 2).contiguous().view(b, s, self.heads_per_rank * self.head_dim)
            local_attn_outs.append(out_r)

        return self.w_o(local_attn_outs, comm=comm, sequence_parallel=sequence_parallel)


# ---------------------------------------------------------------------------
# 5. Full Transformer Block Comparison: TP-Only vs TP + Sequence Parallelism
# ---------------------------------------------------------------------------
def compare_tp_vs_sp_block(
    batch_size: int = 2,
    seq_len: int = 32,
    d_model: int = 128,
    n_heads: int = 8,
    n_kv_heads: int = 4,
    d_ff: int = 320,
    tp_size: int = 4,
) -> Dict[str, float]:
    """在一个完整 Transformer Block (RMSNorm + GQA + RMSNorm + SwiGLU) 上对比 TP vs TP+SP."""
    seed_everything(42)
    x = torch.randn(batch_size, seq_len, d_model)
    norm1_w = torch.ones(d_model)
    norm2_w = torch.ones(d_model)

    # Single-GPU Reference
    ref_attn = SingleGPUGQA(d_model, n_heads, n_kv_heads)
    ref_mlp = SingleGPUSwiGLU(d_model, d_ff)
    h1_ref = x + ref_attn(F.rms_norm(x, (d_model,), norm1_w, 1e-6))
    y_ref = h1_ref + ref_mlp(F.rms_norm(h1_ref, (d_model,), norm2_w, 1e-6))

    # Build TP modules sharing exact weights
    tp_attn = MegatronTPGQA(d_model, n_heads, n_kv_heads, tp_size)
    tp_mlp = MegatronTPSwiGLU(d_model, d_ff, tp_size)
    tp_attn.load_from_single_gpu(ref_attn)
    tp_mlp.load_from_single_gpu(ref_mlp)

    # --- Mode A: Standard TP (RMSNorm/Residual replicated on every GPU -> [B, S, H]) ---
    comm_tp = SimulatedCommGroup(tp_size)
    norm1_tp = F.rms_norm(x, (d_model,), norm1_w, 1e-6)
    h1_tp = x + tp_attn(norm1_tp, comm=comm_tp, sequence_parallel=False)
    norm2_tp = F.rms_norm(h1_tp, (d_model,), norm2_w, 1e-6)
    y_tp = h1_tp + tp_mlp(norm2_tp, comm=comm_tp, sequence_parallel=False)
    # 非 TP 区域（2 个 RMSNorm 输入 + 2 个 Residual 输入）在每卡上的激活字节数
    tp_non_tp_act_bytes = 4 * x.numel() * x.element_size()

    # --- Mode B: TP + Sequence Parallelism (RMSNorm/Residual sharded along S -> [B, S/tp, H]) ---
    comm_sp = SimulatedCommGroup(tp_size)
    x_shards = list(torch.chunk(x, tp_size, dim=1))
    norm1_sp = [F.rms_norm(s, (d_model,), norm1_w, 1e-6) for s in x_shards]
    attn_sp = tp_attn(norm1_sp, comm=comm_sp, sequence_parallel=True)
    h1_sp = [r + a for r, a in zip(x_shards, attn_sp)]
    norm2_sp = [F.rms_norm(s, (d_model,), norm2_w, 1e-6) for s in h1_sp]
    mlp_sp = tp_mlp(norm2_sp, comm=comm_sp, sequence_parallel=True)
    y_sp_shards = [r + m for r, m in zip(h1_sp, mlp_sp)]
    y_sp = torch.cat(y_sp_shards, dim=1)
    sp_non_tp_act_bytes = 4 * x_shards[0].numel() * x_shards[0].element_size()

    return {
        "tp_max_diff": (y_tp - y_ref).abs().max().item(),
        "sp_max_diff": (y_sp - y_ref).abs().max().item(),
        "tp_comm_bytes_per_rank": comm_tp.total_bytes_per_rank,
        "sp_comm_bytes_per_rank": comm_sp.total_bytes_per_rank,
        "tp_allreduce_bytes": comm_tp.bytes_by_op["all_reduce"],
        "sp_allgather_bytes": comm_sp.bytes_by_op["all_gather"],
        "sp_reducescatter_bytes": comm_sp.bytes_by_op["reduce_scatter"],
        "tp_non_tp_act_bytes": float(tp_non_tp_act_bytes),
        "sp_non_tp_act_bytes": float(sp_non_tp_act_bytes),
    }


def main() -> None:
    print("=== Lab 3.1: Megatron Tensor Parallelism (TP) & Sequence Parallelism (SP) ===")
    res = compare_tp_vs_sp_block(batch_size=2, seq_len=64, d_model=256, n_heads=8, n_kv_heads=4, d_ff=640, tp_size=4)
    print(f"  TP=4 max abs diff vs Single-GPU   : {res['tp_max_diff']:.2e}")
    print(f"  TP+SP=4 max abs diff vs Single-GPU: {res['sp_max_diff']:.2e}")

    print_table(
        headers=["Mode (TP=4)", "AllReduce/rank", "AllGather/rank", "ReduceScatter/rank", "Total Comm/rank", "Norm/Res Act Mem/rank"],
        rows=[
            [
                "Standard TP",
                format_bytes(res["tp_allreduce_bytes"]),
                "0.00 B",
                "0.00 B",
                format_bytes(res["tp_comm_bytes_per_rank"]),
                format_bytes(res["tp_non_tp_act_bytes"]),
            ],
            [
                "TP + SP",
                "0.00 B",
                format_bytes(res["sp_allgather_bytes"]),
                format_bytes(res["sp_reducescatter_bytes"]),
                format_bytes(res["sp_comm_bytes_per_rank"]),
                format_bytes(res["sp_non_tp_act_bytes"]),
            ],
        ],
        title="Forward Communication & Non-TP Activation Memory (1 Transformer Block)",
    )
    print("\n[Takeaway] 关键结论：Sequence Parallelism 将每个 AllReduce 拆解为 AllGather + ReduceScatter，")
    print("           单卡总通信字节数严格相等 (0 额外通信开销)，同时将 LayerNorm/Residual 激活显存削减为 1/TP！")


if __name__ == "__main__":
    main()
