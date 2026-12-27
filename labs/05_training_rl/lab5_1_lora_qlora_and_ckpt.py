#!/usr/bin/env python3
"""
Lab 5.1: LoRA, QLoRA (NF4) & Activation Checkpointing from Scratch (Tier 1: Mac CPU)
====================================================================================
本实验从零实现现代大模型高效微调与显存优化三大核心技术：
1. **LoRA (`LoRALinear`)**:
   - 冻结主干权重 W，训练低秩旁路 (alpha/r) * B @ A (A Kaiming 初始化, B 零初始化确保 0 步完全等价)
   - 实现 **权重无损合并 (`merge_weights`) 与拆分 (`unmerge_weights`)**，验证推理期 0 额外延迟且数值严格等价 (< 1e-5)！
2. **QLoRA 4-bit NormalFloat (`NF4`) 量化模拟**:
   - 实现 Dettmers et al. (2023) 的 16 级信息论最优 NF4 分位点码本与分块 absmax 量化/反量化
   - 定量展示 4-bit 主干 + 高精度 LoRA 适配器的显存压缩比与重建余弦相似度 (> 0.995)！
3. **Activation Checkpointing (重计算换显存)**:
   - 使用 `torch.utils.checkpoint.checkpoint` 与 `torch.autograd.graph.saved_tensors_hooks`
     实测每层前向保存的激活字节数锐减，同时验证反向梯度与标准反传严格等价 (< 1e-5)！

运行方式:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/05_training_rl/lab5_1_lora_qlora_and_ckpt.py
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import format_bytes, print_table, seed_everything


# ---------------------------------------------------------------------------
# 1. LoRA Linear Layer with Exact Weight Merge & Unmerge
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """低秩适配线性层: y = x W^T + (alpha / r) * x A^T B^T.

    初始化约定 (Hu et al., 2021):
      - W 冻结 (`requires_grad=False`)
      - A ~ Kaiming Uniform, B = 0 -> 训练初始时刻 delta_W = B @ A = 0，保持预训练模型行为不变！
    推理优化:
      - 调用 `merge_weights()` 将 (alpha/r) * B @ A 折叠进 W，推理期彻底消除低秩旁路开销！
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be > 0")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merged = False

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        # lora_A: [r, in], lora_B: [out, r]
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge_weights(self) -> None:
        """将 LoRA 权重永久合并进主干 W (推理零额外延迟)."""
        if not self.merged:
            self.base.weight.add_(self.delta_weight())
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        """从主干 W 中剥离 LoRA 增量（便于热切换多租户 LoRA 适配器）."""
        if self.merged:
            self.base.weight.sub_(self.delta_weight())
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            # 高效计算顺序: 先降维到 rank (x @ A^T)，再升维到 out (@ B^T)
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            out = out + lora_out
        return out

    def param_stats(self) -> Tuple[int, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


# ---------------------------------------------------------------------------
# 2. QLoRA 4-bit NormalFloat (NF4) Block-Wise Quantization
# ---------------------------------------------------------------------------
# Dettmers et al. (QLoRA, 2023) 针对正态分布权重推导的 16 个最优分位点
NF4_LEVELS = torch.tensor(
    [
        -1.00000000,
        -0.69619280,
        -0.52507305,
        -0.39491749,
        -0.28444138,
        -0.18477343,
        -0.09105004,
        0.00000000,
        0.07958030,
        0.16093020,
        0.24611230,
        0.33791524,
        0.44070983,
        0.56261700,
        0.72295684,
        1.00000000,
    ],
    dtype=torch.float32,
)


def nf4_quantize_blockwise(weight: torch.Tensor, block_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    """将权重张量按 block_size 分块归一化到 [-1, 1] 并映射到 4-bit NF4 索引 (0..15).

    存储开销:
      - 量化权重: 4 bits/param (真实实现将 2 个 4-bit 索引打包进 1 个 uint8)
      - 分块缩放因子 absmax: 每个 block 1 个 FP16/BF16 标量 (2 bytes / 64 = 0.25 bits/param)
      - 合计约 4.25 bits/param (若加 Double Quantization 可进一步降至 ~4.12 bits/param!)
    """
    orig_shape = tuple(weight.shape)
    flat = weight.detach().float().reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))

    blocks = flat.view(-1, block_size)  # [n_blocks, block_size]
    absmax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    normed = blocks / absmax  # [-1, 1]

    levels = NF4_LEVELS.to(weight.device)
    # 找距离每个归一化权重最近的 NF4 分位点索引
    diffs = (normed.unsqueeze(-1) - levels).abs()
    indices = diffs.argmin(dim=-1).to(torch.uint8)  # [n_blocks, block_size], 值域 0..15
    return indices, absmax.squeeze(-1).to(torch.float16), orig_shape


def nf4_dequantize_blockwise(
    indices: torch.Tensor,
    absmax: torch.Tensor,
    orig_shape: Tuple[int, ...],
) -> torch.Tensor:
    """将 NF4 索引与分块 absmax 实时反量化回 FP32/BF16."""
    levels = NF4_LEVELS.to(indices.device)
    deq = levels[indices.long()] * absmax.float().unsqueeze(-1)
    numel = math.prod(orig_shape)
    return deq.reshape(-1)[:numel].view(orig_shape)


class QLoRALinear(nn.Module):
    """模拟 QLoRA 层: 冻结的 4-bit NF4 主干权重 + 可训练的高精度 LoRA 旁路."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0, block_size: int = 64) -> None:
        super().__init__()
        out_f, in_f = base_linear.weight.shape
        self.in_features = in_f
        self.out_features = out_f
        self.rank = rank
        self.scaling = alpha / rank

        indices, absmax, orig_shape = nf4_quantize_blockwise(base_linear.weight, block_size=block_size)
        self.register_buffer("nf4_indices", indices)
        self.register_buffer("nf4_absmax", absmax)
        self._orig_shape = orig_shape
        self.block_size = block_size

        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def storage_bytes_packed(self) -> float:
        """真实打包 4-bit NF4 权重 + FP16 absmax + BF16 LoRA 适配器的字节占用."""
        packed_base = self.nf4_indices.numel() * 0.5
        scales = self.nf4_absmax.numel() * 2.0
        lora = (self.lora_A.numel() + self.lora_B.numel()) * 2.0
        return packed_base + scales + lora

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_deq = nf4_dequantize_blockwise(self.nf4_indices, self.nf4_absmax, self._orig_shape).to(x.dtype)
        base_out = F.linear(x, w_deq)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


# ---------------------------------------------------------------------------
# 3. Activation Checkpointing (Gradient Checkpointing) Memory vs Compute Demo
# ---------------------------------------------------------------------------
class InstrumentedMLPBlock(nn.Module):
    """带前向调用计数的残差 MLP 块，用来直观观测 Activation Checkpointing 的重计算开销."""

    def __init__(self, d_model: int = 128, d_ff: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.fwd_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.fwd_calls += 1
        return x + self.fc2(F.gelu(self.fc1(x)))


class DeepResidualStack(nn.Module):
    def __init__(self, n_layers: int = 8, d_model: int = 128, d_ff: int = 512) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([InstrumentedMLPBlock(d_model, d_ff) for _ in range(n_layers)])

    def reset_counters(self) -> None:
        for b in self.blocks:
            b.fwd_calls = 0

    @property
    def total_fwd_calls(self) -> int:
        return sum(b.fwd_calls for b in self.blocks)

    def forward(self, x: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        for blk in self.blocks:
            if use_checkpoint:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x


def measure_checkpointing_tradeoff(
    n_layers: int = 8,
    batch_size: int = 8,
    seq_len: int = 64,
    d_model: int = 128,
    d_ff: int = 512,
) -> Dict[str, float]:
    """用 `saved_tensors_hooks` 精确测量激活检查点前后的中间激活字节数、前向调用次数与梯度等价性."""
    seed_everything(42)
    model_std = DeepResidualStack(n_layers, d_model, d_ff)
    model_ckpt = copy.deepcopy(model_std)
    x_base = torch.randn(batch_size, seq_len, d_model)

    def _run(model: DeepResidualStack, use_ckpt: bool) -> Tuple[torch.Tensor, int, int]:
        model.zero_grad()
        model.reset_counters()
        param_ptrs = {p.data_ptr() for p in model.parameters()}
        saved_act_bytes = 0
        seen_ids = set()

        def pack_hook(t: torch.Tensor) -> torch.Tensor:
            nonlocal saved_act_bytes
            # 仅统计反向传播保存的中间激活张量，排除模型参数本身
            if t.data_ptr() not in param_ptrs and id(t) not in seen_ids:
                seen_ids.add(id(t))
                saved_act_bytes += t.numel() * t.element_size()
            return t

        def unpack_hook(t: torch.Tensor) -> torch.Tensor:
            return t

        x = x_base.clone().requires_grad_(True)
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            y = model(x, use_checkpoint=use_ckpt)
            loss = y.pow(2).mean()
        loss.backward()
        return x.grad.detach(), saved_act_bytes, model.total_fwd_calls

    grad_std, bytes_std, calls_std = _run(model_std, use_ckpt=False)
    grad_ckpt, bytes_ckpt, calls_ckpt = _run(model_ckpt, use_ckpt=True)

    # 同时对比全部参数梯度
    max_param_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(model_std.parameters(), model_ckpt.parameters())
    )
    return {
        "input_grad_max_diff": (grad_std - grad_ckpt).abs().max().item(),
        "param_grad_max_diff": max_param_grad_diff,
        "saved_act_bytes_std": float(bytes_std),
        "saved_act_bytes_ckpt": float(bytes_ckpt),
        "memory_reduction_ratio": float(bytes_std) / max(1.0, float(bytes_ckpt)),
        "fwd_calls_std": float(calls_std),
        "fwd_calls_ckpt": float(calls_ckpt),
    }


def main() -> None:
    seed_everything(42)
    print("=== Lab 5.1: LoRA, QLoRA (NF4) & Activation Checkpointing ===")

    # 1. LoRA Merge / Unmerge 验证
    lora = LoRALinear(in_features=512, out_features=512, rank=8, alpha=16.0)
    x = torch.randn(4, 16, 512)
    # 模拟训练后非零 lora_B
    with torch.no_grad():
        lora.lora_B.normal_(std=0.05)
    y_unmerged = lora(x)
    lora.merge_weights()
    y_merged = lora(x)
    lora.unmerge_weights()
    y_restored = lora(x)
    trainable, total = lora.param_stats()
    print(f"[1] LoRA trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)")
    print(f"    Max diff (unmerged vs merged)  : {(y_unmerged - y_merged).abs().max().item():.2e}")
    print(f"    Max diff (unmerged vs restored): {(y_unmerged - y_restored).abs().max().item():.2e}")

    # 2. QLoRA NF4 验证
    base_lin = nn.Linear(512, 512, bias=False)
    idx, absmax, shape = nf4_quantize_blockwise(base_lin.weight, block_size=64)
    w_rec = nf4_dequantize_blockwise(idx, absmax, shape)
    cos_sim = F.cosine_similarity(base_lin.weight.reshape(1, -1), w_rec.reshape(1, -1)).item()
    qlora = QLoRALinear(base_lin, rank=8, alpha=16.0, block_size=64)
    fp32_bytes = base_lin.weight.numel() * 4.0
    print(f"[2] QLoRA NF4 reconstruction cosine similarity: {cos_sim:.6f}")
    print(f"    Storage vs FP32 base: {format_bytes(qlora.storage_bytes_packed())} vs {format_bytes(fp32_bytes)} ({fp32_bytes / qlora.storage_bytes_packed():.2f}x smaller)")

    # 3. Activation Checkpointing 验证
    ckpt = measure_checkpointing_tradeoff(n_layers=8)
    print_table(
        headers=["Mode (8-layer MLP)", "Saved Act Bytes", "Fwd Block Calls", "Max Grad Diff"],
        rows=[
            ["Standard Backprop", format_bytes(ckpt["saved_act_bytes_std"]), int(ckpt["fwd_calls_std"]), "0.00e+00"],
            [
                "Activation Checkpointing",
                format_bytes(ckpt["saved_act_bytes_ckpt"]),
                int(ckpt["fwd_calls_ckpt"]),
                f"{max(ckpt['input_grad_max_diff'], ckpt['param_grad_max_diff']):.2e}",
            ],
        ],
        title=f"Activation Checkpointing Trade-off ({ckpt['memory_reduction_ratio']:.2f}x Activation Memory Saved)",
    )


if __name__ == "__main__":
    main()
