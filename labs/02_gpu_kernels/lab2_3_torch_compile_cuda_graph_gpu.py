#!/usr/bin/env python3
"""
Lab 2.3: Eliminating Launch Overhead with torch.compile & CUDA Graphs (Tier 2/3 GPU)
====================================================================================
为什么 LLM Decode (Batch=1..8) 阶段在算力强大的 RTX PRO 6000 / H100 上常常“跑不满显存带宽”？
答案：**CPU-Side Kernel Launch Overhead (内核启动开销)**！
每次 PyTorch Eager 调用小算子 (RMSNorm, RoPE, SiLU, Add, 细碎 Linear) 都要经历
Python 解释器 -> ATen 分发 -> CUDA Driver 下发 (~5-15 us/kernel)。在 80 层模型中，
上千个微秒级小 Kernel 叠加起来甚至超过 GPU 实际执行时间！

本实验构建一个多层 Decode Block 微基准，定量对比三种执行模式：
1. **Eager Mode**: 逐算子 Python 动态下发
2. **`torch.compile(mode="reduce-overhead")`**: 自动算子融合 (TorchInductor/Triton) + 自动 CUDA Graph Tree
3. **Explicit `torch.cuda.CUDAGraph`**: 静态地址缓冲区 + 完整计算图捕获，单次 CPU `graph.replay()`
   以亚微秒级开销发射整张 Decode 计算图！（vLLM / SGLang Decode 极速推理的核心利器）

运行方式:
    # GPU (Colab T4/L4 或 RTX PRO 6000 96GB):
    python labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py --layers 16 --batch-size 1
    # Mac CPU 冒烟模式 (仅验证模型正确性与 Eager 耗时):
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python labs/02_gpu_kernels/lab2_3_torch_compile_cuda_graph_gpu.py --cpu-demo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

_LABS_ROOT = Path(__file__).resolve().parents[1]
if str(_LABS_ROOT) not in sys.path:
    sys.path.insert(0, str(_LABS_ROOT))

from common.utils import print_table, seed_everything


class MiniDecodeBlock(nn.Module):
    """模拟 LLM Decode 单步中的高频细碎算子链 (RMSNorm -> SwiGLU -> Residual Add)."""

    def __init__(self, d_model: int = 1024, d_ff: int = 2816) -> None:
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(d_model))
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 故意保留 Eager 细碎算子组合，凸显 Launch Overhead 与 Fusion/CUDA Graph 收益
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(x.dtype)
        h = (x * rms) * self.norm_w
        ffn = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x + ffn


class MiniDecodeStack(nn.Module):
    """多层 Decode 堆叠（默认 16 层 ≈ 100+ 独立 CUDA Kernel Launches / step）."""

    def __init__(self, n_layers: int = 16, d_model: int = 1024, d_ff: int = 2816) -> None:
        super().__init__()
        self.layers = nn.ModuleList([MiniDecodeBlock(d_model, d_ff) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def benchmark_cuda_modes(
    model: nn.Module,
    x_sample: torch.Tensor,
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, float]:
    """在 CUDA 设备上严格对比 Eager vs torch.compile vs 手动 CUDA Graph."""
    assert x_sample.is_cuda, "benchmark_cuda_modes requires CUDA tensors"
    results: Dict[str, float] = {}

    def _measure(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / iters

    # 1. PyTorch Eager
    with torch.inference_mode():
        eager_out = model(x_sample)
        results["eager_ms"] = _measure(lambda: model(x_sample))

    # 2. Explicit CUDA Graph Capture & Replay
    # 关键约束：CUDA Graph 捕获期间张量显存地址必须固定 (static_x / static_y)，
    # 且不能有动态控制流或 CPU-GPU 同步！
    static_x = x_sample.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.inference_mode():
        for _ in range(3):
            static_y = model(static_x)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.inference_mode():
        static_y = model(static_x)

    def _run_graph() -> torch.Tensor:
        static_x.copy_(x_sample)
        graph.replay()
        return static_y

    graph_out = _run_graph()
    torch.cuda.synchronize()
    assert torch.allclose(eager_out.float(), graph_out.float(), atol=1e-2, rtol=1e-2), "CUDA Graph output mismatch!"
    results["cuda_graph_ms"] = _measure(_run_graph)

    # 3. torch.compile(mode="reduce-overhead") — 自动融合算子 + CUDAGraph Trees
    compiled_model = torch.compile(model, mode="reduce-overhead")
    with torch.inference_mode():
        # 触发编译预热
        comp_out = compiled_model(x_sample)
        torch.cuda.synchronize()
        assert torch.allclose(eager_out.float(), comp_out.float(), atol=2e-2, rtol=2e-2), "torch.compile mismatch!"
        results["torch_compile_ms"] = _measure(lambda: compiled_model(x_sample))

    return results


def run_cpu_smoke_demo(n_layers: int = 4, d_model: int = 256, d_ff: int = 688) -> Dict[str, float]:
    """无 CUDA 时的 CPU 冒烟演示（验证前向与耗时结构，不触发长时编译）."""
    seed_everything(42)
    model = MiniDecodeStack(n_layers=n_layers, d_model=d_model, d_ff=d_ff).eval()
    x = torch.randn(1, 1, d_model)
    with torch.inference_mode():
        for _ in range(3):
            _ = model(x)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            y = model(x)
        eager_ms = (time.perf_counter() - t0) * 1e3 / iters
    assert y.shape == x.shape and torch.isfinite(y).all()
    return {"eager_cpu_ms": eager_ms}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2.3: torch.compile & CUDA Graph Decode Latency Benchmark")
    parser.add_argument("--layers", type=int, default=16, help="Number of MiniDecodeBlock layers")
    parser.add_argument("--d-model", type=int, default=1024, help="Hidden dimension")
    parser.add_argument("--d-ff", type=int, default=2816, help="SwiGLU intermediate dimension")
    parser.add_argument("--batch-size", type=int, default=1, help="Decode batch size")
    parser.add_argument("--cpu-demo", action="store_true", help="Run lightweight CPU smoke demo")
    args = parser.parse_args()

    seed_everything(42)
    if args.cpu_demo or not torch.cuda.is_available():
        print("=== Lab 2.3: Running CPU Smoke Demo (CUDA not available or --cpu-demo set) ===")
        res = run_cpu_smoke_demo()
        print(f"  CPU Eager (4 layers, d=256) avg step latency: {res['eager_cpu_ms']:.3f} ms")
        print("  Tip: Run on Colab T4/L4 or RTX PRO 6000 (96GB) to benchmark CUDA Graph & torch.compile speedups!")
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"=== Lab 2.3: Decode Launch-Overhead Benchmark on {torch.cuda.get_device_name(0)} ({dtype}) ===")
    model = MiniDecodeStack(args.layers, args.d_model, args.d_ff).to(device=device, dtype=dtype).eval()
    x = torch.randn(args.batch_size, 1, args.d_model, device=device, dtype=dtype)

    res = benchmark_cuda_modes(model, x)
    base = res["eager_ms"]
    print_table(
        headers=["Execution Mode", "Avg Step Latency", "Speedup vs Eager", "Notes"],
        rows=[
            ["PyTorch Eager", f"{res['eager_ms']:.3f} ms", "1.00x", "Python dispatch + per-op CUDA launch overhead"],
            ["Explicit CUDA Graph", f"{res['cuda_graph_ms']:.3f} ms", f"{base / res['cuda_graph_ms']:.2f}x", "Zero CPU launch overhead via static replay"],
            ["torch.compile (reduce-overhead)", f"{res['torch_compile_ms']:.3f} ms", f"{base / res['torch_compile_ms']:.2f}x", "Triton fusion + automatic CUDAGraph trees"],
        ],
        title=f"Decode Latency (Layers={args.layers}, d={args.d_model}, B={args.batch_size})",
    )


if __name__ == "__main__":
    main()
