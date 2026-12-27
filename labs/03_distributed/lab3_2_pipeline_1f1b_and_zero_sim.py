#!/usr/bin/env python3
"""
Lab 3.2: Pipeline Parallelism (GPipe vs 1F1B vs Interleaved) & ZeRO-1/2/3 Simulator (Tier 1: Mac CPU)
=====================================================================================================
本实验包含分布式训练系统的两大核心主题：
Part 1 — **流水线并行调度器 (Pipeline Parallelism)**:
  - 模拟 GPipe、1F1B (One-Forward-One-Backward) 以及 Interleaved 1F1B (虚拟流水线阶段 v)
  - 精确计算 Bubble Ratio（空泡率）、Peak In-Flight Activations（峰值驻留激活份数）并输出 ASCII 时序图！
Part 2 — **ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) 显存与真实 PyTorch 参数更新等价验证**:
  - 精确推导并验证混合精度 AdamW 训练的 16Ψ 显存拆分公式 (Params 2Ψ + Grads 2Ψ + FP32 Adam 12Ψ)
  - 在纯 PyTorch 中真实模拟多卡分片存储 + AllGather/ReduceScatter + 分片 AdamW 更新，
    严格验证 DDP / ZeRO-1 / ZeRO-2 / ZeRO-3 单步更新后的模型参数与基线完全等价 (< 1e-6)！

运行方式:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/03_distributed/lab3_2_pipeline_1f1b_and_zero_sim.py
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import format_bytes, print_table, seed_everything


# ===========================================================================
# Part 1: Pipeline Parallelism Simulator (GPipe vs 1F1B vs Interleaved 1F1B)
# ===========================================================================
@dataclass
class PipelineScheduleResult:
    name: str
    num_stages: int
    num_microbatches: int
    virtual_chunks: int
    total_cycles: int
    busy_cycles_per_stage: int
    bubble_fraction: float
    analytical_bubble_fraction: float
    peak_inflight_activations: int
    stage_timelines: List[List[str]]


def simulate_gpipe(num_stages: int = 4, num_microbatches: int = 8, t_f: int = 1, t_b: int = 2) -> PipelineScheduleResult:
    """GPipe 调度: 先完成全部 M 个 microbatch 的 Forward，再统一开始全部 Backward.

    缺点: 所有 M 个 microbatch 的中间激活必须全部留在显存中，peak_inflight_activations = M！
    """
    # 记录每个 (stage, mb) 的 (start, end)
    f_end = [[0] * num_microbatches for _ in range(num_stages)]
    b_end = [[0] * num_microbatches for _ in range(num_stages)]
    stage_events: List[List[Tuple[int, int, str]]] = [[] for _ in range(num_stages)]
    stage_free = [0] * num_stages

    # Forward phase
    for m in range(num_microbatches):
        for s in range(num_stages):
            dep = f_end[s - 1][m] if s > 0 else 0
            start = max(stage_free[s], dep)
            end = start + t_f
            f_end[s][m] = end
            stage_free[s] = end
            stage_events[s].append((start, end, f"F{m}"))

    # Backward phase (starts after last forward on last stage)
    global_f_done = f_end[num_stages - 1][num_microbatches - 1]
    for s in range(num_stages):
        stage_free[s] = max(stage_free[s], global_f_done)

    for m in reversed(range(num_microbatches)):
        for s in reversed(range(num_stages)):
            dep = b_end[s + 1][m] if s < num_stages - 1 else global_f_done
            start = max(stage_free[s], dep)
            end = start + t_b
            b_end[s][m] = end
            stage_free[s] = end
            stage_events[s].append((start, end, f"B{m}"))

    total_cycles = max(stage_free)
    busy_cycles = num_microbatches * (t_f + t_b)
    bubble = 1.0 - (busy_cycles / total_cycles)
    analytical = (num_stages - 1) / (num_microbatches + num_stages - 1)

    timelines = _render_timelines(stage_events, total_cycles)
    peak_act = _compute_peak_inflight(stage_events, total_cycles)
    return PipelineScheduleResult(
        name="GPipe",
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        virtual_chunks=1,
        total_cycles=total_cycles,
        busy_cycles_per_stage=busy_cycles,
        bubble_fraction=bubble,
        analytical_bubble_fraction=analytical,
        peak_inflight_activations=peak_act,
        stage_timelines=timelines,
    )


def simulate_1f1b(num_stages: int = 4, num_microbatches: int = 8, t_f: int = 1, t_b: int = 2) -> PipelineScheduleResult:
    """非交错 1F1B (One-Forward-One-Backward) 调度 (PipeDream-Flush / Megatron-LM).

    三个阶段:
      1. Warmup: Stage s 先发射 min(P - s, M) 个 Forward，填满流水线
      2. Steady State (1F1B): 每完成 1 个 Backward 释放一份激活，立即补发 1 个 Forward
      3. Cooldown: 完成剩余所有 Backward
    核心优势: 与 GPipe 拥有相同的理论空泡率 (P-1)/(M+P-1)，但峰值驻留激活从 M 骤降至 <= P！
    """
    p, m_total = num_stages, num_microbatches
    f_ready = [[0] * m_total for _ in range(p)]  # f_ready[s][m] = stage s-1 完成 F_m 的时刻
    b_ready = [[0] * m_total for _ in range(p)]  # b_ready[s][m] = stage s+1 完成 B_m 的时刻
    f_done = [[False] * m_total for _ in range(p)]
    b_done = [[False] * m_total for _ in range(p)]

    stage_free = [0] * p
    stage_events: List[List[Tuple[int, int, str]]] = [[] for _ in range(p)]

    # 按标准 1F1B 为每个 Stage 生成固定执行队列：warmup F -> 交替 (B, F) -> cooldown B
    queues: List[List[Tuple[str, int]]] = []
    for s in range(p):
        warmup = min(p - s, m_total)
        q: List[Tuple[str, int]] = [("F", mb) for mb in range(warmup)]
        next_f = warmup
        next_b = 0
        while next_f < m_total:
            q.append(("B", next_b))
            next_b += 1
            q.append(("F", next_f))
            next_f += 1
        while next_b < m_total:
            q.append(("B", next_b))
            next_b += 1
        queues.append(q)

    ptr = [0] * p
    total_ops = sum(len(q) for q in queues)
    completed = 0

    # 事件驱动拓扑调度：每次选取所有前驱依赖已满足且最早可开工的操作
    while completed < total_ops:
        best_choice = None
        best_start = 10**9
        for s in range(p):
            if ptr[s] >= len(queues[s]):
                continue
            kind, mb = queues[s][ptr[s]]
            if kind == "F":
                if s > 0 and not f_done[s - 1][mb]:
                    continue
                dep = f_ready[s][mb] if s > 0 else 0
            else:
                if not f_done[s][mb]:
                    continue
                if s < p - 1 and not b_done[s + 1][mb]:
                    continue
                dep = max(f_ready[s + 1][mb] if s < p - 1 else 0, b_ready[s][mb] if s < p - 1 else 0)
                # 更精确：本 stage 的 F_mb 必须已完成，且下游 stage 的 B_mb 必须已完成
                dep = max(stage_free[s], b_ready[s][mb] if s < p - 1 else 0)

            start = max(stage_free[s], dep)
            if start < best_start:
                best_start = start
                best_choice = (s, kind, mb, start)

        assert best_choice is not None, "Deadlock detected in 1F1B schedule!"
        s, kind, mb, start = best_choice
        dur = t_f if kind == "F" else t_b
        end = start + dur
        stage_free[s] = end
        stage_events[s].append((start, end, f"{kind}{mb}"))
        if kind == "F":
            f_done[s][mb] = True
            if s + 1 < p:
                f_ready[s + 1][mb] = end
        else:
            b_done[s][mb] = True
            if s - 1 >= 0:
                b_ready[s - 1][mb] = end
        ptr[s] += 1
        completed += 1

    total_cycles = max(stage_free)
    busy_cycles = m_total * (t_f + t_b)
    bubble = 1.0 - (busy_cycles / total_cycles)
    analytical = (p - 1) / (m_total + p - 1)

    return PipelineScheduleResult(
        name="1F1B (Steady-State)",
        num_stages=p,
        num_microbatches=m_total,
        virtual_chunks=1,
        total_cycles=total_cycles,
        busy_cycles_per_stage=busy_cycles,
        bubble_fraction=bubble,
        analytical_bubble_fraction=analytical,
        peak_inflight_activations=_compute_peak_inflight(stage_events, total_cycles),
        stage_timelines=_render_timelines(stage_events, total_cycles),
    )


def analyze_interleaved_1f1b(
    num_stages: int = 4,
    num_microbatches: int = 8,
    virtual_chunks: int = 2,
) -> Dict[str, float]:
    """Interleaved 1F1B (Megatron-LM v2) 量化分析: 每张卡分配 v 个不连续模型块 (Virtual Stages).

    理论效果:
      - 空泡率压缩至 1/v: bubble = (P - 1) / (v * M + P - 1)
      - P2P 通信次数增加 v 倍 (需高速 NVLink / InfiniBand 支撑)
      - 峰值激活内存略微增加至 P * (1 + (v-1)/(v*P)) ≈ P
    """
    p, m, v = num_stages, num_microbatches, virtual_chunks
    bubble_base = (p - 1) / (m + p - 1)
    bubble_interleaved = (p - 1) / (v * m + p - 1)
    return {
        "base_1f1b_bubble": bubble_base,
        "interleaved_bubble": bubble_interleaved,
        "bubble_reduction_factor": bubble_base / bubble_interleaved,
        "p2p_comm_multiplier": float(v),
    }


def _render_timelines(stage_events: List[List[Tuple[int, int, str]]], total_cycles: int) -> List[List[str]]:
    timelines = []
    for events in stage_events:
        line = [".."] * total_cycles
        for start, end, label in events:
            for t in range(start, end):
                line[t] = label
        timelines.append(line)
    return timelines


def _compute_peak_inflight(stage_events: List[List[Tuple[int, int, str]]], total_cycles: int) -> int:
    """统计任意时刻、任意 Stage 上已开始 Forward 且尚未完成 Backward 的最大微批数."""
    peak = 0
    for events in stage_events:
        # 收集每个 mb 的 (f_start, b_end)
        f_starts: Dict[str, int] = {}
        b_ends: Dict[str, int] = {}
        for start, end, label in events:
            mb = label[1:]
            if label.startswith("F"):
                f_starts[mb] = start
            else:
                b_ends[mb] = end
        for t in range(total_cycles):
            inflight = sum(1 for mb in f_starts if f_starts[mb] <= t < b_ends[mb])
            peak = max(peak, inflight)
    return peak


# ===========================================================================
# Part 2: ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) Analytical + Real PyTorch Verifier
# ===========================================================================
@dataclass
class ZeROMemoryReport:
    stage: str
    params_bytes_per_gpu: float
    grads_bytes_per_gpu: float
    opt_bytes_per_gpu: float
    total_bytes_per_gpu: float
    comm_volume_params_multiplier: float  # 每迭代每卡通信量（以参数量 Ψ 计：DDP=2Ψ, ZeRO-3=3Ψ）


def zero_memory_breakdown(num_params: int, dp_size: int) -> List[ZeROMemoryReport]:
    """计算标准混合精度 AdamW 训练 (16Ψ 字节) 下 DDP / ZeRO-1 / ZeRO-2 / ZeRO-3 的单卡静态显存."""
    psi = float(num_params)
    n = float(dp_size)
    return [
        ZeROMemoryReport("DDP (ZeRO-0)", 2 * psi, 2 * psi, 12 * psi, 16 * psi, 2.0),
        ZeROMemoryReport("ZeRO-1 (OS)", 2 * psi, 2 * psi, 12 * psi / n, 4 * psi + 12 * psi / n, 2.0),
        ZeROMemoryReport("ZeRO-2 (OS+G)", 2 * psi, 2 * psi / n, 12 * psi / n, 2 * psi + 14 * psi / n, 2.0),
        ZeROMemoryReport("ZeRO-3 / FSDP", 2 * psi / n, 2 * psi / n, 12 * psi / n, 16 * psi / n, 3.0),
    ]


class TinyMLP(nn.Module):
    def __init__(self, d_in: int = 32, d_hidden: int = 64, d_out: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def _flatten_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.reshape(-1) for p in model.parameters()])


def _flatten_grads(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()])


def _unflatten_into_model(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat[offset : offset + numel].view_as(p))
        offset += numel


def _adamw_step_inplace(
    params: torch.Tensor,
    grads: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    step: int,
    lr: float = 1e-2,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> None:
    """标准解耦权重衰减 AdamW 更新（用于分片与未分片优化器严格数值对拍）."""
    b1, b2 = betas
    params.mul_(1.0 - lr * weight_decay)
    m.mul_(b1).add_(grads, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(grads, grads, value=1.0 - b2)
    m_hat = m / (1.0 - b1 ** step)
    v_hat = v / (1.0 - b2 ** step)
    params.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)


def verify_zero_step_equivalence(dp_size: int = 4, steps: int = 3) -> Dict[str, Dict[str, float]]:
    """在真实 PyTorch 模型上运行 DDP vs ZeRO-1 vs ZeRO-2 vs ZeRO-3 (FSDP) 多步训练，
    验证：
      1) 四者每步更新后的完整参数完全等价 (< 1e-6)
      2) 每张卡实际持久持有的 (param + grad + opt_m + opt_v) 张量字节数严格按 ZeRO 级别递减！
    """
    seed_everything(42)
    base_model = TinyMLP(d_in=32, d_hidden=64, d_out=16)
    flat_init = _flatten_params(base_model)
    total_numel = flat_init.numel()
    # 填充至 dp_size 的整数倍以便均匀分片（真实 DeepSpeed/FSDP 同样做对齐 padding）
    pad = (dp_size - (total_numel % dp_size)) % dp_size
    padded_numel = total_numel + pad
    shard_size = padded_numel // dp_size
    elem_bytes = 4  # FP32 验证

    # 预先生成每步每张卡的训练数据，保证 4 种策略输入完全一致
    batches = [
        [(torch.randn(8, 32), torch.randn(8, 16)) for _ in range(dp_size)]
        for _ in range(steps)
    ]

    def _run_ddp() -> Tuple[torch.Tensor, int]:
        model = copy.deepcopy(base_model)
        p_flat = F.pad(_flatten_params(model), (0, pad))
        m_state = torch.zeros_like(p_flat)
        v_state = torch.zeros_like(p_flat)
        for step_idx, rank_data in enumerate(batches, start=1):
            _unflatten_into_model(model, p_flat[:total_numel])
            avg_grad = torch.zeros_like(p_flat)
            for x_r, y_r in rank_data:
                model.zero_grad()
                loss = F.mse_loss(model(x_r), y_r)
                loss.backward()
                avg_grad += F.pad(_flatten_grads(model), (0, pad)) / dp_size
            _adamw_step_inplace(p_flat, avg_grad, m_state, v_state, step=step_idx)
        # 单卡持久持有：完整 param + 完整 grad + 完整 m + 完整 v
        mem_per_rank = (p_flat.numel() + avg_grad.numel() + m_state.numel() + v_state.numel()) * elem_bytes
        return p_flat[:total_numel], mem_per_rank

    def _run_zero(stage: int) -> Tuple[torch.Tensor, int]:
        assert stage in (1, 2, 3)
        # ZeRO-3 仅在每张卡持久保存参数分片；ZeRO-1/2 每卡保存完整参数
        p_init = F.pad(flat_init.clone(), (0, pad))
        if stage == 3:
            p_shards = [p_init[r * shard_size : (r + 1) * shard_size].clone() for r in range(dp_size)]
        else:
            p_replicas = [p_init.clone() for _ in range(dp_size)]

        # ZeRO-1/2/3 优化器状态 (m, v) 全部按 dp_size 分片！
        m_shards = [torch.zeros(shard_size) for _ in range(dp_size)]
        v_shards = [torch.zeros(shard_size) for _ in range(dp_size)]
        # ZeRO-2/3 梯度仅保留分片；ZeRO-1 保留完整梯度
        grad_storage_numel = padded_numel if stage == 1 else shard_size

        worker_model = copy.deepcopy(base_model)
        for step_idx, rank_data in enumerate(batches, start=1):
            # 1. ZeRO-3 前向/反向前执行 AllGather 重组完整参数
            if stage == 3:
                gathered_p = torch.cat(p_shards, dim=0)
            else:
                gathered_p = p_replicas[0]

            # 2. 各卡本地前向 + 反向计算局部梯度
            local_grads = []
            for x_r, y_r in rank_data:
                _unflatten_into_model(worker_model, gathered_p[:total_numel])
                worker_model.zero_grad()
                loss = F.mse_loss(worker_model(x_r), y_r)
                loss.backward()
                local_grads.append(F.pad(_flatten_grads(worker_model), (0, pad)))

            # 3. 梯度同步: ZeRO-1 用 AllReduce，ZeRO-2/3 用 ReduceScatter (每卡仅留自己负责的 shard!)
            avg_grad_full = sum(local_grads) / dp_size
            grad_shards = [avg_grad_full[r * shard_size : (r + 1) * shard_size] for r in range(dp_size)]

            # 4. 每张卡只对自己负责的那 1/dp_size 参数分片执行 AdamW 更新！
            updated_shards = []
            for r in range(dp_size):
                p_slice = p_shards[r] if stage == 3 else p_replicas[r][r * shard_size : (r + 1) * shard_size].clone()
                _adamw_step_inplace(p_slice, grad_shards[r], m_shards[r], v_shards[r], step=step_idx)
                updated_shards.append(p_slice)

            # 5. ZeRO-1/2 通过 AllGather 同步更新后的完整参数副本；ZeRO-3 直接留在各自 p_shards！
            if stage == 3:
                p_shards = updated_shards
            else:
                new_full = torch.cat(updated_shards, dim=0)
                p_replicas = [new_full.clone() for _ in range(dp_size)]

        final_full = torch.cat(p_shards, dim=0) if stage == 3 else p_replicas[0]
        param_storage_numel = shard_size if stage == 3 else padded_numel
        opt_storage_numel = 2 * shard_size  # m + v
        mem_per_rank = (param_storage_numel + grad_storage_numel + opt_storage_numel) * elem_bytes
        return final_full[:total_numel], mem_per_rank

    ddp_params, ddp_mem = _run_ddp()
    out: Dict[str, Dict[str, float]] = {
        "ddp": {"max_diff": 0.0, "mem_bytes": float(ddp_mem), "mem_ratio": 1.0}
    }
    for stage in (1, 2, 3):
        z_params, z_mem = _run_zero(stage)
        out[f"zero{stage}"] = {
            "max_diff": (z_params - ddp_params).abs().max().item(),
            "mem_bytes": float(z_mem),
            "mem_ratio": z_mem / ddp_mem,
        }
    return out


def main() -> None:
    print("=== Lab 3.2: Pipeline 1F1B & ZeRO-1/2/3 Simulator ===")

    # Part 1: Pipeline Schedule Comparison
    gpipe = simulate_gpipe(num_stages=4, num_microbatches=8, t_f=1, t_b=2)
    f1b = simulate_1f1b(num_stages=4, num_microbatches=8, t_f=1, t_b=2)
    interleaved = analyze_interleaved_1f1b(num_stages=4, num_microbatches=8, virtual_chunks=2)

    print_table(
        headers=["Schedule (P=4, M=8)", "Total Cycles", "Sim Bubble", "Analytical Bubble", "Peak In-Flight Act"],
        rows=[
            [gpipe.name, gpipe.total_cycles, f"{gpipe.bubble_fraction*100:.1f}%", f"{gpipe.analytical_bubble_fraction*100:.1f}%", gpipe.peak_inflight_activations],
            [f1b.name, f1b.total_cycles, f"{f1b.bubble_fraction*100:.1f}%", f"{f1b.analytical_bubble_fraction*100:.1f}%", f1b.peak_inflight_activations],
            ["Interleaved 1F1B (v=2)", "-", "-", f"{interleaved['interleaved_bubble']*100:.1f}%", "~4 (vs 8 GPipe)"],
        ],
        title="1. Pipeline Parallelism Bubble & Activation Memory",
    )

    print("\n--- 1F1B ASCII Schedule Timeline (P=4 Stages, M=8 Microbatches, t_F=1, t_B=2) ---")
    for s, line in enumerate(f1b.stage_timelines):
        print(f"Stage {s}: " + " ".join(f"{cell:>2s}" for cell in line))

    # Part 2: Analytical 70B ZeRO Memory Breakdown (N_d = 8 GPUs)
    reports = zero_memory_breakdown(num_params=70_000_000_000, dp_size=8)
    print_table(
        headers=["Strategy (70B, DP=8)", "Params/GPU", "Grads/GPU", "Opt States/GPU", "Total Static/GPU", "Comm Vol"],
        rows=[
            [
                r.stage,
                format_bytes(r.params_bytes_per_gpu),
                format_bytes(r.grads_bytes_per_gpu),
                format_bytes(r.opt_bytes_per_gpu),
                format_bytes(r.total_bytes_per_gpu),
                f"{r.comm_volume_params_multiplier:.1f}x Ψ",
            ]
            for r in reports
        ],
        title="2. Mixed-Precision AdamW (16Ψ) Memory Breakdown for 70B Model across 8 GPUs",
    )

    # Part 3: Real PyTorch Equivalence Verification
    ver = verify_zero_step_equivalence(dp_size=4, steps=3)
    print_table(
        headers=["PyTorch Sim (DP=4, 3 steps)", "Max Weight Diff vs DDP", "Stored State Bytes/Rank", "Mem vs DDP"],
        rows=[
            [k.upper(), f"{v['max_diff']:.2e}", format_bytes(v["mem_bytes"]), f"{v['mem_ratio']*100:.1f}%"]
            for k, v in ver.items()
        ],
        title="3. Real PyTorch Multi-Step ZeRO Weight Equivalence Verification",
    )


if __name__ == "__main__":
    main()
