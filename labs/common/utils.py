"""
Common Utilities for AI Infra Labs
==================================
随机种子固定、设备选择 (CPU / MPS / CUDA) 以及表格/单位格式化工具。
"""

from __future__ import annotations

import random
from typing import Iterable, List, Optional, Sequence

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证实验严格可复现."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer_gpu: bool = False) -> torch.device:
    """选择计算设备.

    默认 prefer_gpu=False 返回 CPU（保证数值单元测试在 Mac/Linux/CI 上完全确定、无 FP32 精度差异）；
    当 prefer_gpu=True 时优先 CUDA，其次 Apple MPS，最后回退 CPU。
    """
    if not prefer_gpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_bytes(num_bytes: float) -> str:
    """将字节数格式化为人类可读的 B / KB / MB / GB / TB."""
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    val = float(num_bytes)
    for unit in units:
        if abs(val) < 1024.0 or unit == units[-1]:
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} PB"


def format_flops(num_flops: float) -> str:
    """将浮点运算次数格式化为 FLOPs / KFLOPs / MFLOPs / GFLOPs / TFLOPs."""
    units = ["FLOPs", "KFLOPs", "MFLOPs", "GFLOPs", "TFLOPs", "PFLOPs"]
    val = float(num_flops)
    for unit in units:
        if abs(val) < 1000.0 or unit == units[-1]:
            return f"{val:.2f} {unit}"
        val /= 1000.0
    return f"{val:.2f} PFLOPs"


def print_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[object]],
    title: Optional[str] = None,
) -> None:
    """打印对齐美观的纯文本 ASCII 表格，无需额外第三方依赖."""
    str_headers = [str(h) for h in headers]
    str_rows: List[List[str]] = [[str(cell) for cell in row] for row in rows]

    widths = [len(h) for h in str_headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(str_headers, widths)) + " |"

    if title:
        print(f"\n=== {title} ===")
    print(sep)
    print(header_line)
    print(sep)
    for row in str_rows:
        print("| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |")
    print(sep)
